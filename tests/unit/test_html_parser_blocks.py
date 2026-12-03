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
