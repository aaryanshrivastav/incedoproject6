"""Find HTML elements whose text a reader cannot see (D-120, D-123).

Hidden text is a common place to plant instructions for a model, so the HTML parser drops it.
An element counts as hidden when its ``hidden`` / ``aria-hidden="true"`` attribute says so, or
when the CSS that applies to it hides it. The CSS is the page's own ``<style>`` rules, applied in
source order, then the inline ``style`` (specificity is ignored: a later rule wins). Only top-level
rules are used: rules inside ``@media``, ``@supports`` and other at-rules, and rules whose selector
depends on an interaction (``:hover``, ``:focus``, ...) describe a state the reader can reach, so
they hide nothing. Pseudo-elements carry no document text and are skipped.

Hidden means: ``display: none``; ``visibility: hidden|collapse``; ``font-size: 0``;
``opacity: 0``; ``color: transparent``; a text colour equal to the element's own background;
white text on a page that declares no background anywhere; a large negative offset
(``left``/``top``/``right``/``text-indent``/``margin-left``) or ``clip: rect(0 0 0 0)``;
``height`` or ``max-height`` of 0 with ``overflow: hidden``.

Closed ``<details>`` are not hidden: a reader opens them with one click (D-123).
"""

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
    }
)
_ZERO = re.compile(r"^[+-]?0*\.?0+(?:px|em|rem|pt|%|vw|vh)?$")
_OFFSET = re.compile(r"^-(\d+(?:\.\d+)?)(px|em|rem|vw|vh|%)?$")
_FAR = {"px": 999.0, "em": 60.0, "rem": 60.0, "vw": 100.0, "vh": 100.0, "%": 100.0, "": 999.0}
_WHITE = frozenset({"white", "#fff", "#ffffff", "rgb(255,255,255)", "rgba(255,255,255,1)"})
_CLIP_NONE = re.compile(r"^rect\(\s*0(?:px)?[\s,]+0(?:px)?[\s,]+0(?:px)?[\s,]+0(?:px)?\s*\)$")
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


def _same_colour(a: str, b: str) -> bool:
    def norm(c: str) -> str:
        c = c.replace(" ", "")
        if re.fullmatch(r"#[0-9a-f]{3}", c):
            c = "#" + "".join(ch * 2 for ch in c[1:])
        return c

    return bool(a) and norm(a) == norm(b)


def hides(decl: Declarations, *, page_has_background: bool) -> bool:
    """True when these effective declarations make an element's text invisible."""
    if decl.get("display") == "none" or decl.get("visibility") in ("hidden", "collapse"):
        return True
    if _ZERO.match(decl.get("font-size", "x").replace(" ", "")):
        return True
    if _ZERO.match(decl.get("opacity", "x").replace(" ", "")):
        return True
    colour = decl.get("color", "")
    background = decl.get("background-color") or decl.get("background", "")
    if colour == "transparent" or _same_colour(colour, background.split(" ")[0]):
        return True
    if colour.replace(" ", "") in _WHITE and not page_has_background:
        return True
    if any(_far_offset(decl.get(p, "")) for p in ("left", "top", "right", "margin-left")):
        return True
    if _far_offset(decl.get("text-indent", "")):
        return True
    if _CLIP_NONE.match(decl.get("clip", "")) or decl.get("clip-path", "").startswith(
        ("inset(50%", "inset(100%")
    ):
        return True
    collapsed = any(
        _ZERO.match(decl.get(p, "x").replace(" ", "")) for p in ("height", "max-height")
    )
    return collapsed and decl.get("overflow") == "hidden"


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
    page_has_background = any(
        k in ("background", "background-color")
        for rules in index.values()
        for rule in rules
        for k in rule.decl
    ) or any(
        "background" in str(t.get("style", "")).lower() or t.has_attr("bgcolor") for t in elements
    )

    hidden: list[Tag] = []
    checks = 0
    for elem in elements:
        if _attribute_hidden(elem):
            hidden.append(elem)
            continue
        decl: Declarations = {}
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
        if decl and hides(decl, page_has_background=page_has_background):
            hidden.append(elem)
    return hidden
