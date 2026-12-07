"""Find HTML elements whose text a reader cannot see (D-120, D-123).

Hidden text is a common place to plant instructions for a model, so the HTML parser drops it.
An element counts as hidden when its ``hidden`` / ``aria-hidden="true"`` attribute says so, or
when the CSS that applies to it hides it. The CSS is the page's own ``<style>`` rules, applied in
source order, then the inline ``style`` (specificity is ignored: a later rule wins). Only top-level
rules are used: rules inside ``@media``, ``@supports`` and other at-rules, and rules whose selector
depends on an interaction (``:hover``, ``:focus``, ...) describe a state the reader can reach, so
they hide nothing. Pseudo-elements carry no document text and are skipped.

Hidden means: ``display: none``; ``visibility: hidden|collapse``; a font size of 0 or too small to
read (under 2 px, 1.5 pt, 0.15 em); ``opacity`` or ``filter: opacity()`` of 0.05 or less;
``transform: scale()`` of 0; a transparent text colour; a text colour that is the same as, or within
a few steps of, the background it sits on (the nearest background set on the element or an
ancestor, or white when none is set; a background image or gradient is unknown and hides nothing);
a large negative offset (500 px or more: ``left``/``top``/``right``/``text-indent``/
``margin-left``); ``clip: rect(0 0 0 0)`` or a ``clip-path`` that cuts everything away; a zero
``height``, ``width`` or ``max-`` form with ``overflow: hidden``. The legacy ``<font color>`` and
``bgcolor`` attributes count too (CSS overrides them).

Closed ``<details>`` are not hidden: a reader opens them with one click (D-123).
"""

import colorsys
import re
from collections.abc import Callable
from typing import NamedTuple

import soupsieve
from bs4 import BeautifulSoup
from bs4.element import Tag
from soupsieve import SelectorSyntaxError

from kb.domain.documents import FailureReason, ParseError

_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)
_DYNAMIC = re.compile(
    r":(?:hover|focus|focus-within|focus-visible|active|target|checked|visited|open)\b|::",
    re.IGNORECASE,
)
_RELEVANT = frozenset(
    {
        "display",
        "visibility",
        "font-size",
        "opacity",
        "color",
        "background",
        "background-color",
        "position",
        "left",
        "top",
        "right",
        "text-indent",
        "margin-left",
        "clip",
        "clip-path",
        "height",
        "max-height",
        "overflow",
        "width",
        "max-width",
        "transform",
        "filter",
    }
)
_ZERO = re.compile(r"^[+-]?0*\.?0+(?:px|em|rem|pt|%|vw|vh)?$")
_OFFSET = re.compile(r"^-(\d+(?:\.\d+)?)(px|em|rem|vw|vh|%)?$")
_FAR = {"px": 500.0, "em": 30.0, "rem": 30.0, "vw": 100.0, "vh": 100.0, "%": 100.0, "": 500.0}
_CLIP_NONE = re.compile(r"^rect\(\s*0(?:px)?[\s,]+0(?:px)?[\s,]+0(?:px)?[\s,]+0(?:px)?\s*\)$")
_CLIP_PATH = re.compile(r"^(?:circle|ellipse)\(\s*0(?:px|%)?(?=[\s)])")
_LENGTH = re.compile(r"^([0-9]*\.?[0-9]+)(px|pt|em|rem|%)?$")
_TINY_FONT = {"px": 2.0, "pt": 1.5, "em": 0.15, "rem": 0.15, "%": 15.0, "": 2.0}
_SCALE = re.compile(r"scale[xy]?\(\s*([0-9.]+)\s*(?:,\s*([0-9.]+)\s*)?\)")
_FILTER_OPACITY = re.compile(r"opacity\(\s*([0-9.]+)\s*(%?)\s*\)")
_INVISIBLE_OPACITY = 0.05
_CLOSE = 8  # channel distance at which text and background read as the same colour
_COLOUR_TOKEN = re.compile(
    r"#[0-9a-f]{3,8}\b|\b(?:rgba?|hsla?)\([^)]*\)|\b(?:white|black|transparent)\b", re.IGNORECASE
)
_NAMED: dict[str, "Colour"] = {
    "white": (255, 255, 255, 1.0),
    "black": (0, 0, 0, 1.0),
    "transparent": (0, 0, 0, 0.0),
}
_UNKNOWN = "unknown"  # a background that is declared but cannot be read (image, gradient, var())
# Work limits. A page over either is rejected, not screened partly: skipping rules would let a
# padded stylesheet hide text, and matching them all would let it stall ingestion (D-123).
MAX_RULES = 5000
MAX_SELECTOR_CHECKS = 250_000
_ARGUMENTS = re.compile(r"\[[^\]]*\]|\((?:[^()]|\([^()]*\))*\)")
_COMBINATOR = re.compile(r"\s*[>+~]\s*|\s+")
_ID_KEY = re.compile(r"#((?:[\w-]|\\.)+)")
_CLASS_KEY = re.compile(r"\.((?:[\w-]|\\.)+)")
_TAG_KEY = re.compile(r"([a-zA-Z][\w-]*)")

Declarations = dict[str, str]
Colour = tuple[int, int, int, float]  # red, green, blue, alpha
Background = Colour | str | None  # a colour, ``_UNKNOWN``, or None (nothing declared)


def parse_declarations(block: str) -> Declarations:
    """``"a: b; c: d !important"`` -> ``{"a": "b", "c": "d"}`` (lower case, last one wins)."""
    out: Declarations = {}
    for part in block.split(";"):
        name, sep, value = part.partition(":")
        if not sep:
            continue
        value = re.sub(r"\s*!\s*important\s*$", "", value.strip(), flags=re.IGNORECASE)
        out[name.strip().lower()] = value.strip().lower()
    return out


def _top_level_rules(css: str) -> list[tuple[str, Declarations]]:
    """``(selector list, declarations)`` for each top-level rule; at-rule blocks are skipped."""
    css = _COMMENT.sub(" ", css)
    rules: list[tuple[str, Declarations]] = []
    i, n = 0, len(css)
    while i < n:
        open_at = css.find("{", i)
        if open_at < 0:
            break
        selector = css[i:open_at].strip().split("}")[-1].strip()
        depth, j = 1, open_at + 1
        while j < n and depth:
            depth += {"{": 1, "}": -1}.get(css[j], 0)
            j += 1
        body = css[open_at + 1 : j - 1]
        if selector and not selector.startswith("@") and "{" not in body:
            rules.append((selector, parse_declarations(body)))
        i = j
    return rules


def _far_offset(value: str) -> bool:
    match = _OFFSET.match(value.replace(" ", ""))
    if match is None:
        return False
    return float(match.group(1)) >= _FAR[match.group(2) or ""]


def _channel(token: str) -> int | None:
    try:
        if token.endswith("%"):
            return max(0, min(255, round(float(token[:-1]) * 2.55)))
        return max(0, min(255, round(float(token))))
    except ValueError:
        return None


def _alpha(token: str) -> float | None:
    try:
        return max(0.0, min(1.0, float(token[:-1]) / 100 if token.endswith("%") else float(token)))
    except ValueError:
        return None


def _hex_colour(digits: str) -> Colour | None:
    if len(digits) in (3, 4):
        digits = "".join(ch * 2 for ch in digits)
    if len(digits) not in (6, 8) or not re.fullmatch(r"[0-9a-f]+", digits):
        return None
    red, green, blue = (int(digits[i : i + 2], 16) for i in (0, 2, 4))
    return red, green, blue, (int(digits[6:8], 16) / 255 if len(digits) == 8 else 1.0)


def _function_colour(name: str, body: str) -> Colour | None:
    args = [a for a in re.split(r"[\s,/]+", body.strip()) if a]
    if len(args) < 3:
        return None
    alpha = _alpha(args[3]) if len(args) > 3 else 1.0
    if alpha is None:
        return None
    if name.startswith("rgb"):
        channels = [_channel(a) for a in args[:3]]
        if None in channels:
            return None
        red, green, blue = (c for c in channels if c is not None)
        return red, green, blue, alpha
    try:
        hue = float(args[0].removesuffix("deg")) % 360 / 360
        sat, light = (float(a.rstrip("%")) / 100 for a in args[1:3])
    except ValueError:
        return None
    red_f, green_f, blue_f = colorsys.hls_to_rgb(hue, light, sat)
    return round(red_f * 255), round(green_f * 255), round(blue_f * 255), alpha


def parse_colour(value: str) -> Colour | None:
    """The first colour in a CSS value (hex, ``rgb()``, ``hsl()``, white, black, transparent)."""
    found = _COLOUR_TOKEN.search(value.strip().lower())
    if found is None:
        return None
    token = found.group(0)
    if token in _NAMED:
        return _NAMED[token]
    if token.startswith("#"):
        return _hex_colour(token[1:])
    name, _, rest = token.partition("(")
    return _function_colour(name, rest.rstrip(")"))


def _background_of(decl: Declarations) -> Background:
    """The background this element's own declarations set, or None when they set none."""
    value = decl.get("background-color") or decl.get("background")
    if not value:
        return None
    if "url(" in value or "gradient(" in value:
        return _UNKNOWN
    return parse_colour(value) or _UNKNOWN


def _close(a: Colour, b: Colour) -> bool:
    return all(abs(x - y) <= _CLOSE for x, y in zip(a[:3], b[:3], strict=True))


def _tiny_font(value: str) -> bool:
    match = _LENGTH.match(value.replace(" ", ""))
    if match is None:
        return False
    return float(match.group(1)) < _TINY_FONT[match.group(2) or ""]


def _faint(value: str) -> bool:
    """An opacity of 0.05 or less (a number or a percentage)."""
    return (_alpha(value.replace(" ", "")) or 0.0) <= _INVISIBLE_OPACITY and bool(
        re.fullmatch(r"[0-9.]+%?", value.replace(" ", ""))
    )


def _collapsing_transform(value: str) -> bool:
    match = _SCALE.search(value)
    if match is None:
        return False
    return any(float(g) <= 0.01 for g in match.groups() if g)


def _faint_filter(value: str) -> bool:
    match = _FILTER_OPACITY.search(value)
    if match is None:
        return False
    amount = float(match.group(1)) / (100 if match.group(2) else 1)
    return amount <= _INVISIBLE_OPACITY


def hides(decl: Declarations, *, colour: Colour | None, background: Background) -> bool:
    """True when these effective declarations make an element's text invisible.

    Args:
        decl: The element's own relevant declarations (rules, attributes and inline style).
        colour: The text colour in effect (its own, else inherited), or None when none is set.
        background: The background in effect: a colour, ``_UNKNOWN`` for an image, gradient or
            unreadable value, or None when no ancestor sets one (the page is white then).
    """
    if decl.get("display") == "none" or decl.get("visibility") in ("hidden", "collapse"):
        return True
    font_size = decl.get("font-size", "").replace(" ", "")
    if _ZERO.match(font_size or "x") or (font_size and _tiny_font(font_size)):
        return True
    if _faint(decl.get("opacity", "")) or _faint_filter(decl.get("filter", "")):
        return True
    if _collapsing_transform(decl.get("transform", "")):
        return True
    if _text_matches_background(colour, background):
        return True
    if any(_far_offset(decl.get(p, "")) for p in ("left", "top", "right", "margin-left")):
        return True
    if _far_offset(decl.get("text-indent", "")):
        return True
    clip_path = decl.get("clip-path", "").replace(" ", "")
    if _CLIP_NONE.match(decl.get("clip", "")) or clip_path.startswith(("inset(50%", "inset(100%")):
        return True
    if _CLIP_PATH.match(decl.get("clip-path", "").strip()):
        return True
    collapsed = any(
        _ZERO.match(decl.get(p, "x").replace(" ", ""))
        for p in ("height", "max-height", "width", "max-width")
    )
    return collapsed and decl.get("overflow") == "hidden"


def _text_matches_background(colour: Colour | None, background: Background) -> bool:
    if colour is None:
        return False
    if colour[3] <= _INVISIBLE_OPACITY:
        return True
    if background == _UNKNOWN:
        return False
    behind = background if isinstance(background, tuple) else (255, 255, 255, 1.0)
    return behind[3] > _INVISIBLE_OPACITY and _close(colour, behind)


def _attribute_hidden(elem: Tag) -> bool:
    return elem.has_attr("hidden") or str(elem.get("aria-hidden", "")).strip().lower() == "true"


class _Rule(NamedTuple):
    order: int
    match: Callable[[Tag], bool]
    decl: Declarations


def _rule_key(selector: str) -> tuple[str, str]:
    """Index key from the rightmost compound selector: an id, else a class, else a tag."""
    flat = _ARGUMENTS.sub("", selector).strip()
    last = _COMBINATOR.split(flat)[-1]
    if found := _ID_KEY.search(last):
        return "id", _unescape(found.group(1))
    if found := _CLASS_KEY.search(last):
        return "class", _unescape(found.group(1))
    if found := _TAG_KEY.match(last):
        return "tag", found.group(1).lower()
    return "any", ""


def _unescape(name: str) -> str:
    return re.sub(r"\\(.)", r"\1", name)


def _index_rules(soup: BeautifulSoup) -> dict[tuple[str, str], list[_Rule]]:
    """The page's hiding-relevant rules, compiled and indexed by ``_rule_key``."""
    index: dict[tuple[str, str], list[_Rule]] = {}
    order = 0
    for style in soup.find_all("style"):
        for selector_list, all_decl in _top_level_rules(style.get_text()):
            decl = {k: v for k, v in all_decl.items() if k in _RELEVANT}
            if not decl:
                continue
            for selector in selector_list.split(","):
                selector = selector.strip()
                if not selector or _DYNAMIC.search(selector):
                    continue
                if order >= MAX_RULES:
                    raise _too_complex()
                try:
                    compiled = soupsieve.compile(selector)
                except (SelectorSyntaxError, NotImplementedError, ValueError):
                    continue  # a selector soupsieve cannot read hides nothing
                index.setdefault(_rule_key(selector), []).append(_Rule(order, compiled.match, decl))
                order += 1
    return index


def _too_complex() -> ParseError:
    return ParseError(FailureReason.PARSE_ERROR, "HTML stylesheet is too complex to screen")


def _candidates(elem: Tag, index: dict[tuple[str, str], list[_Rule]]) -> list[_Rule]:
    keys = [("tag", (elem.name or "").lower()), ("any", "")]
    if elem.get("id"):
        keys.append(("id", str(elem.get("id"))))
    keys.extend(("class", str(c)) for c in elem.get_attribute_list("class") if c)
    found = {rule.order: rule for key in keys for rule in index.get(key, [])}
    return [found[k] for k in sorted(found)]


def _presentational(elem: Tag) -> Declarations:
    """Declarations from the legacy ``<font color>`` and ``bgcolor`` attributes (CSS overrides)."""
    decl: Declarations = {}
    if elem.name == "font" and elem.get("color"):
        decl["color"] = str(elem.get("color")).strip().lower()
    if elem.get("bgcolor"):
        decl["background-color"] = str(elem.get("bgcolor")).strip().lower()
    return decl


def hidden_elements(soup: BeautifulSoup) -> list[Tag]:
    """Elements a reader cannot see, in document order (call before ``<style>`` is removed).

    Each element is tested only against the rules whose rightmost selector names its tag, id or
    one of its classes (plus the few that name none), as a browser does, so a page with a large
    stylesheet stays fast.

    Raises:
        ParseError: more than ``MAX_RULES`` hiding-relevant selectors, or more than
            ``MAX_SELECTOR_CHECKS`` selector tests for the whole page.
    """
    index = _index_rules(soup)
    elements = soup.find_all(True)

    hidden: list[Tag] = []
    checks = 0
    inherited: dict[int, tuple[Colour | None, Background]] = {}
    for elem in elements:
        parent_colour, parent_background = inherited.get(id(elem.parent), (None, None))
        if _attribute_hidden(elem):
            hidden.append(elem)
            inherited[id(elem)] = (parent_colour, parent_background)
            continue
        decl: Declarations = _presentational(elem)
        candidates = _candidates(elem, index)
        checks += len(candidates)
        if checks > MAX_SELECTOR_CHECKS:
            raise _too_complex()
        for rule in candidates:
            if rule.match(elem):
                decl.update(rule.decl)
        inline = elem.get("style")
        if inline:
            decl.update(parse_declarations(str(inline)))
        colour = (parse_colour(decl["color"]) if "color" in decl else None) or parent_colour
        own_background = _background_of(decl)
        background = parent_background if own_background is None else own_background
        inherited[id(elem)] = (colour, background)
        if decl and hides(decl, colour=colour, background=background):
            hidden.append(elem)
    return hidden
