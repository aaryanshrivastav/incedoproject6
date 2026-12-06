"""HTML parser using BeautifulSoup and lxml."""

from pathlib import Path

from bs4 import BeautifulSoup
from bs4.element import Comment, NavigableString, Tag

from kb.domain.documents import (
    Block,
    BlockType,
    FailureReason,
    ParsedDocument,
    ParseError,
    TableData,
)
from kb.ingestion.decode import decode_text
from kb.ingestion.normalize import normalize_text
from kb.ingestion.parsers.css_hidden import hidden_elements
from kb.ingestion.tables import serialize_table

_HEADINGS = frozenset({"h1", "h2", "h3", "h4", "h5", "h6"})
# Elements that start a new text block. Everything else (span, a, b, em, code, br, ...) is
# inline and is folded into the text of the block around it.
_BLOCK_TAGS = frozenset(
    {
        "address",
        "article",
        "aside",
        "blockquote",
        "body",
        "caption",
        "dd",
        "details",
        "div",
        "dl",
        "dt",
        "fieldset",
        "figcaption",
        "figure",
        "form",
        "header",
        "hgroup",
        "html",
        "li",
        "main",
        "ol",
        "p",
        "pre",
        "section",
        "summary",
        "table",
        "tbody",
        "td",
        "tfoot",
        "th",
        "thead",
        "tr",
        "ul",
    }
    | _HEADINGS
)


class _BlockWalker:
    """Walks an HTML tree once, in document order, and emits each piece of text exactly once.

    Headings, list items and tables become their own blocks. Any other text, whether in a
    ``p``, ``div``, ``pre``, ``blockquote``, ``dd`` or loose between elements, becomes a
    paragraph. A ``p`` inside an ``li`` belongs to the list item instead of repeating as a
    separate paragraph, and a nested list inside an ``li`` is walked as its own items (audit M5).
    """

    def __init__(self, title: str | None) -> None:
        self.title = title
        self.blocks: list[Block] = []
        self._heading_stack: list[tuple[int, str]] = []

    def _section_path(self) -> list[str]:
        return [title for _, title in self._heading_stack]

    def _emit_text(self, parts: list[str], block_type: BlockType) -> None:
        text = normalize_text("".join(parts))
        parts.clear()
        if text:
            self.blocks.append(Block(type=block_type, text=text, section_path=self._section_path()))

    def _emit_heading(self, elem: Tag) -> None:
        text = normalize_text(elem.get_text())
        if not text:
            return
        level = int(elem.name[1])
        if self.title is None and level == 1:
            self.title = text
        while self._heading_stack and self._heading_stack[-1][0] >= level:
            self._heading_stack.pop()
        self._heading_stack.append((level, text))
        self.blocks.append(
            Block(
                type=BlockType.HEADING,
                text=text,
                level=level,
                section_path=self._section_path(),
            )
        )

    def _emit_table(self, elem: Tag) -> None:
        raw_rows: list[list[str]] = []
        for tr in elem.find_all("tr"):
            cells = [normalize_text(td.get_text()) for td in tr.find_all(["th", "td"])]
            if any(c for c in cells):
                raw_rows.append(cells)
        if not raw_rows:
            return
        headers = raw_rows[0]
        data_rows = raw_rows[1:] if len(raw_rows) > 1 else []
        self.blocks.append(
            Block(
                type=BlockType.TABLE,
                text=serialize_table(headers, data_rows),
                section_path=self._section_path(),
                table=TableData(name=None, header=headers, rows=data_rows),
            )
        )

    def walk(self, node: Tag) -> None:
        """Emit blocks for ``node``'s children, folding loose and inline text into paragraphs."""
        run: list[str] = []
        for child in node.children:
            if isinstance(child, NavigableString):
                if not isinstance(child, Comment):
                    run.append(str(child))
                continue
            if not isinstance(child, Tag):
                continue
            name = (child.name or "").lower()
            if name not in _BLOCK_TAGS:
                run.append(" " if name == "br" else child.get_text())
                continue
            self._emit_text(run, BlockType.PARAGRAPH)
            if name in _HEADINGS:
                self._emit_heading(child)
            elif name == "table":
                self._emit_table(child)
            elif name == "li":
                self._walk_list_item(child)
            else:
                self.walk(child)
        self._emit_text(run, BlockType.PARAGRAPH)

    def _walk_list_item(self, li: Tag) -> None:
        """Emit the item's own text as one LIST_ITEM, then walk any nested blocks."""
        run: list[str] = []
        for child in li.children:
            if isinstance(child, NavigableString):
                if not isinstance(child, Comment):
                    run.append(str(child))
                continue
            if not isinstance(child, Tag):
                continue
            name = (child.name or "").lower()
            if name not in _BLOCK_TAGS or name == "p":
                # inline markup, and a <p> directly inside the item, are part of the item text
                run.append(" " if name == "br" else child.get_text())
                continue
            self._emit_text(run, BlockType.LIST_ITEM)
            if name in _HEADINGS:
                self._emit_heading(child)
            elif name == "table":
                self._emit_table(child)
            elif name == "li":
                self._walk_list_item(child)
            else:
                self.walk(child)
        self._emit_text(run, BlockType.LIST_ITEM)


class HTMLParser:
    """Parser for HTML documents stripping non-content tags and preserving structure."""

    def parse(self, path: Path) -> ParsedDocument:
        """Parse an HTML file into a ParsedDocument."""
        if not path.exists():
            raise ParseError(FailureReason.CORRUPT, f"File not found: {path}")

        raw_bytes = b""
        try:
            raw_bytes = path.read_bytes()
        except OSError as e:
            raise ParseError(FailureReason.CORRUPT, f"Unable to read file: {e}") from e

        if not raw_bytes.strip():
            raise ParseError(FailureReason.EMPTY, "HTML file is empty")

        # Decode content with fallback
        html_str = decode_text(raw_bytes)

        if not html_str:
            raise ParseError(FailureReason.PARSE_ERROR, "Failed to decode HTML content")

        try:
            soup = BeautifulSoup(html_str, "lxml")
        except Exception as e:
            raise ParseError(FailureReason.PARSE_ERROR, f"HTML parsing error: {e}") from e

        # Extract title from <title> tag if present
        title_tag = soup.find("title")
        inferred_title = normalize_text(title_tag.get_text()) if title_tag else None

        # Text a reader cannot see is not indexed: hidden text is a common place to plant
        # instructions for a model (audit round 2 F3, round 3 F2; D-120, D-123). Found before the
        # <style> elements are removed, because their rules decide what is hidden.
        hidden = hidden_elements(soup)

        # Remove non-content elements. A <header> inside <main> or <article> carries the
        # article's own title and byline, so only page-level headers are dropped (audit M5).
        for unwanted in soup(["script", "style", "nav", "footer", "noscript", "svg", "template"]):
            unwanted.decompose()
        for elem in hidden:
            if not elem.decomposed:
                elem.decompose()
        for header in soup.find_all("header"):
            if header.find_parent(["main", "article"]) is None:
                header.decompose()

        # Find body or use whole document
        container = soup.body if soup.body else soup

        walker = _BlockWalker(inferred_title)
        try:
            walker.walk(container)
        except RecursionError as e:
            raise ParseError(FailureReason.PARSE_ERROR, "HTML is nested too deeply") from e
        blocks = walker.blocks
        inferred_title = walker.title

        if not blocks:
            raise ParseError(FailureReason.EMPTY, "HTML document contains no extractable content")

        doc_title = inferred_title or path.stem

        return ParsedDocument(
            title=doc_title,
            blocks=blocks,
            page_count=1,
            used_ocr=False,
            metadata={"source_file": path.name, "format": "html"},
        )
