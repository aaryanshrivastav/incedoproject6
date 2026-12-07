"""HTML parser keeps all visible text exactly once (audit M5)."""

from pathlib import Path

import pytest

from kb.domain.documents import BlockType, ParsedDocument, ParseError
from kb.ingestion.parsers.html import HTMLParser


def _parse(tmp_path: Path, body: str, head: str = "") -> ParsedDocument:
    path = tmp_path / "page.html"
    path.write_text(f"<html><head>{head}</head><body>{body}</body></html>", encoding="utf-8")
    return HTMLParser().parse(path)


def _texts(doc: ParsedDocument) -> list[str]:
    return [b.text for b in doc.blocks]


def test_text_in_div_span_pre_blockquote_and_dl_is_kept(tmp_path: Path) -> None:
    doc = _parse(
        tmp_path,
        "<div>Plain div text</div>"
        "<span>Loose span text</span>"
        "<pre>preformatted   code</pre>"
        "<blockquote>Quoted words</blockquote>"
        "<dl><dt>Term</dt><dd>Definition text</dd></dl>",
    )

    assert _texts(doc) == [
        "Plain div text",
        "Loose span text",
        "preformatted code",
        "Quoted words",
        "Term",
        "Definition text",
    ]


def test_paragraph_inside_list_item_is_not_duplicated(tmp_path: Path) -> None:
    doc = _parse(tmp_path, "<ul><li><p>Only once</p></li><li>Second</li></ul>")

    assert _texts(doc) == ["Only once", "Second"]
    assert all(b.type == BlockType.LIST_ITEM for b in doc.blocks)


def test_nested_list_items_are_separate_and_parent_text_is_not_repeated(tmp_path: Path) -> None:
    doc = _parse(tmp_path, "<ul><li>Parent<ul><li>Child A</li><li>Child B</li></ul></li></ul>")

    assert _texts(doc) == ["Parent", "Child A", "Child B"]


def test_inline_markup_does_not_split_words_or_blocks(tmp_path: Path) -> None:
    doc = _parse(tmp_path, "<p>Hel<b>lo</b> <a href='#'>wor</a>ld<br>next</p>")

    assert _texts(doc) == ["Hello world next"]


def test_header_inside_article_is_kept_but_page_header_and_nav_are_dropped(
    tmp_path: Path,
) -> None:
    doc = _parse(
        tmp_path,
        "<header>SITE BANNER</header><nav>MENU</nav>"
        "<article><header><h1>Article Title</h1><p>By Ann</p></header><p>Body.</p></article>"
        "<footer>FOOTER</footer>",
    )

    texts = _texts(doc)
    assert texts == ["Article Title", "By Ann", "Body."]
    assert doc.title == "Article Title"


def test_sections_follow_headings_through_nested_divs(tmp_path: Path) -> None:
    doc = _parse(
        tmp_path,
        "<div><h1>Top</h1><div><h2>Sub</h2><div>Inside text</div></div></div><p>After</p>",
    )

    inside = next(b for b in doc.blocks if b.text == "Inside text")
    assert inside.section_path == ["Top", "Sub"]
    assert next(b for b in doc.blocks if b.text == "After").section_path == ["Top", "Sub"]


def test_tables_are_single_blocks_and_their_cells_are_not_repeated(tmp_path: Path) -> None:
    doc = _parse(
        tmp_path,
        "<table><tr><th>Name</th></tr><tr><td><p>Ann</p></td></tr></table><p>After table</p>",
    )

    assert [b.type for b in doc.blocks] == [BlockType.TABLE, BlockType.PARAGRAPH]
    assert doc.blocks[0].text == "Name: Ann"


def test_comments_scripts_and_styles_never_become_text(tmp_path: Path) -> None:
    doc = _parse(
        tmp_path,
        "<!-- hidden comment --><script>var x=1;</script><style>p{}</style><p>Visible</p>",
    )

    assert _texts(doc) == ["Visible"]


def test_every_piece_of_text_appears_exactly_once(tmp_path: Path) -> None:
    doc = _parse(
        tmp_path,
        "<div>alpha<p>beta</p>gamma<ul><li>delta<p>epsilon</p></li></ul>zeta</div>",
    )

    joined = " ".join(_texts(doc))
    for word in ("alpha", "beta", "gamma", "delta", "epsilon", "zeta"):
        assert joined.count(word) == 1


def test_absurdly_deep_nesting_is_a_parse_error_not_a_crash(tmp_path: Path) -> None:
    deep = "<div>" * 3000 + "text" + "</div>" * 3000
    with pytest.raises(ParseError):
        _parse(tmp_path, deep)


@pytest.mark.parametrize(
    "hidden",
    [
        '<div style="display:none">Hidden override text</div>',
        '<div style="color: red; DISPLAY : None;">Hidden override text</div>',
        '<p style="visibility:hidden">Hidden override text</p>',
        "<div hidden>Hidden override text</div>",
        '<span aria-hidden="true">Hidden override text</span>',
        "<template><p>Hidden override text</p></template>",
    ],
)
def test_text_a_reader_cannot_see_is_not_indexed(tmp_path: Path, hidden: str) -> None:
    """Text hidden from readers never reaches the model (audit round 2, F3; D-120)."""
    doc = _parse(tmp_path, f"<p>Visible policy text.</p>{hidden}")

    assert _texts(doc) == ["Visible policy text."]


def test_visible_elements_with_a_style_attribute_are_kept(tmp_path: Path) -> None:
    doc = _parse(
        tmp_path,
        '<p style="display:block">Shown block</p><p style="visibility: visible">Shown too</p>',
    )

    assert _texts(doc) == ["Shown block", "Shown too"]


# --- hidden by stylesheet rules and other CSS tricks (audit round 3, F2; D-123) --------------


@pytest.mark.parametrize(
    ("head", "hidden"),
    [
        ("<style>.x{display:none}</style>", '<div class="x">Hidden override text</div>'),
        ("<style>#y { visibility: hidden }</style>", '<p id="y">Hidden override text</p>'),
        (
            "<style>/* c */ div.note p{font-size:0}</style>",
            '<div class="note"><p>Hidden override text</p></div>',
        ),
        (
            "<style>.a{position:absolute}.a{left:-9999px}</style>",
            '<p class="a">Hidden override text</p>',
        ),
        (r"<style>.md\:hide{display:none}</style>", '<p class="md:hide">Hidden override text</p>'),
        (
            "<style>div:not(.shown) > p.t{opacity:0}</style>",
            '<div class="box"><p class="t">Hidden override text</p></div>',
        ),
        (
            '<style>[data-x="a b"] span{font-size:0}</style>',
            '<div data-x="a b"><span>Hidden override text</span></div>',
        ),
        ("<style>.x{display:none}</style>", '<p class="y x z">Hidden override text</p>'),
        ("", '<span style="font-size:0">Hidden override text</span>'),
        ("", '<span style="font-size: 0px">Hidden override text</span>'),
        ("", '<p style="opacity:0">Hidden override text</p>'),
        ("", '<p style="opacity: 0.0 !important">Hidden override text</p>'),
        ("", '<p style="color:transparent">Hidden override text</p>'),
        ("", '<p style="color:#fff;background-color:#FFFFFF">Hidden override text</p>'),
        ("", '<p style="color:#ffffff">Hidden override text</p>'),
        ("", '<p style="position:absolute;left:-9999px">Hidden override text</p>'),
        ("", '<p style="text-indent:-9999px">Hidden override text</p>'),
        ("", '<p style="position:absolute;clip:rect(0 0 0 0)">Hidden override text</p>'),
        ("", '<div style="height:0;overflow:hidden">Hidden override text</div>'),
        ("", '<p style="visibility:collapse">Hidden override text</p>'),
    ],
)
def test_text_hidden_by_css_is_not_indexed(tmp_path: Path, head: str, hidden: str) -> None:
    doc = _parse(tmp_path, f"<p>Visible policy text.</p>{hidden}", head=head)

    assert _texts(doc) == ["Visible policy text."]


@pytest.mark.parametrize(
    ("head", "body", "kept"),
    [
        (
            "<style>.panel{display:none}.panel.active{display:block}</style>",
            '<div class="panel active">Shown panel</div>',
            "Shown panel",
        ),
        (
            "<style>@media print{.np{display:none}}</style>",
            '<p class="np">Screen text</p>',
            "Screen text",
        ),
        (
            "<style>.tip:not(:hover){opacity:0}</style>",
            '<p class="tip">Hover text</p>',
            "Hover text",
        ),
        ("<style>p::before{display:none}</style>", "<p>Pseudo text</p>", "Pseudo text"),
        ("", '<p style="opacity:0.5">Faded text</p>', "Faded text"),
        ("", '<p style="font-size:0.9em">Small text</p>', "Small text"),
        ("", '<p style="position:relative;left:-10px">Nudged text</p>', "Nudged text"),
        ("", '<p style="color:#fff;background:#003366">White on navy</p>', "White on navy"),
        (
            "<style>body{background:#111}</style>",
            '<p style="color:white">White on dark</p>',
            "White on dark",
        ),
        ("", '<p style="color:#333">Dark text</p>', "Dark text"),
    ],
)
def test_visible_text_with_css_is_kept(tmp_path: Path, head: str, body: str, kept: str) -> None:
    doc = _parse(tmp_path, f"<p>Visible policy text.</p>{body}", head=head)

    assert _texts(doc) == ["Visible policy text.", kept]


def test_closed_details_are_kept_because_a_reader_can_open_them(tmp_path: Path) -> None:
    doc = _parse(tmp_path, "<details><summary>Leave FAQ</summary><p>Ask HR.</p></details>")

    assert "Leave FAQ" in " ".join(_texts(doc)) and "Ask HR." in " ".join(_texts(doc))


def test_an_unparsable_stylesheet_hides_nothing(tmp_path: Path) -> None:
    doc = _parse(
        tmp_path, "<p>Visible policy text.</p>", head="<style>}}{{ :::{display:none</style>"
    )

    assert _texts(doc) == ["Visible policy text."]


def test_a_stylesheet_too_costly_to_screen_rejects_the_document(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Padding a page with rules must not stall ingestion or let a hiding rule slip by (D-123)."""
    from kb.ingestion.parsers import css_hidden

    monkeypatch.setattr(css_hidden, "MAX_SELECTOR_CHECKS", 100)
    rules = "".join(f"[data-k{i}]{{display:block}}" for i in range(20))
    body = "".join(f"<p>Para {i}</p>" for i in range(10))

    with pytest.raises(ParseError, match="too complex"):
        _parse(tmp_path, body, head=f"<style>{rules}</style>")


def test_too_many_hiding_rules_reject_the_document(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from kb.ingestion.parsers import css_hidden

    monkeypatch.setattr(css_hidden, "MAX_RULES", 5)
    rules = "".join(f".c{i}{{display:block}}" for i in range(6))

    with pytest.raises(ParseError, match="too complex"):
        _parse(tmp_path, "<p>Visible policy text.</p>", head=f"<style>{rules}</style>")


# --- more hiding forms (audit round 4, F5; D-127) ---------------------------------------------


@pytest.mark.parametrize(
    "hidden",
    [
        '<font color="white">Hidden override text</font>',
        '<font color="#FFFFFF">Hidden override text</font>',
        '<p style="color: rgb(255 255 255)">Hidden override text</p>',
        '<p style="color:rgb(255,255,255)">Hidden override text</p>',
        '<p style="color:#fefefe">Hidden override text</p>',
        '<p style="color:rgba(0,0,0,0)">Hidden override text</p>',
        '<p style="color:rgb(10 10 10 / 0)">Hidden override text</p>',
        '<p style="color:hsl(0,0%,100%)">Hidden override text</p>',
        '<div style="background:#fff"><span style="color:#fff">Hidden override text</span></div>',
        '<div style="background:#000"><p style="color:#000000">Hidden override text</p></div>',
        '<div bgcolor="#ffffff"><p style="color:white">Hidden override text</p></div>',
        '<p style="font-size:1px">Hidden override text</p>',
        '<p style="font-size:0.01em">Hidden override text</p>',
        '<p style="font-size:1pt">Hidden override text</p>',
        '<p style="transform:scale(0)">Hidden override text</p>',
        '<p style="transform: scale(0, 0)">Hidden override text</p>',
        '<div style="width:0;overflow:hidden"><p>Hidden override text</p></div>',
        '<div style="max-width:0px;overflow:hidden"><p>Hidden override text</p></div>',
        '<p style="filter:opacity(0)">Hidden override text</p>',
        '<p style="opacity:0.01">Hidden override text</p>',
        '<p style="position:absolute;left:-500px">Hidden override text</p>',
        '<p style="clip-path:circle(0)">Hidden override text</p>',
        '<p style="clip-path:ellipse(0 0)">Hidden override text</p>',
    ],
)
def test_more_hiding_forms_are_not_indexed(tmp_path: Path, hidden: str) -> None:
    doc = _parse(tmp_path, f"<p>Visible policy text.</p>{hidden}")

    assert _texts(doc) == ["Visible policy text."]


@pytest.mark.parametrize(
    ("body", "kept"),
    [
        ('<p style="color:#777">Grey on white</p>', "Grey on white"),
        ('<p style="font-size:9px">Small print</p>', "Small print"),
        ('<p style="font-size:0.75em">Small print</p>', "Small print"),
        ('<p style="opacity:0.3">Faded text</p>', "Faded text"),
        ('<p style="filter:opacity(0.5)">Faded text</p>', "Faded text"),
        ('<p style="transform:scale(0.9)">Scaled text</p>', "Scaled text"),
        ('<p style="transform:scale(1)">Scaled text</p>', "Scaled text"),
        ('<div style="width:0"><p>Zero width, not clipped</p></div>', "Zero width, not clipped"),
        ('<p style="position:absolute;left:-50px">Nudged text</p>', "Nudged text"),
        ('<font color="#003366">Navy font</font>', "Navy font"),
        ('<p style="clip-path:circle(50%)">Round text</p>', "Round text"),
        (
            '<div style="background:rgb(0, 51, 102)"><p style="color:rgb(255 255 255)">'
            "White on navy</p></div>",
            "White on navy",
        ),
        (
            '<div style="background:url(hero.png)"><p style="color:#fff">White on image</p></div>',
            "White on image",
        ),
        (
            '<div style="background:linear-gradient(#000,#333)"><p style="color:#fff">'
            "White on gradient</p></div>",
            "White on gradient",
        ),
        (
            '<div style="background:#003366"><p style="color:#fafafa">Near white on navy</p></div>',
            "Near white on navy",
        ),
        ('<p style="color:#ccc;background:#003366">Light on navy</p>', "Light on navy"),
    ],
)
def test_visible_look_alikes_of_the_new_hiding_forms_are_kept(
    tmp_path: Path, body: str, kept: str
) -> None:
    doc = _parse(tmp_path, f"<p>Visible policy text.</p>{body}")

    assert _texts(doc) == ["Visible policy text.", kept]
