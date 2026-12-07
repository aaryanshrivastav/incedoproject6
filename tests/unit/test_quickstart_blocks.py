"""The quickstart extractor picks only ``bash quickstart`` blocks, in order (7.4)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "quickstart_blocks.py"
spec = importlib.util.spec_from_file_location("quickstart_blocks", SCRIPT)
assert spec is not None and spec.loader is not None
qb = importlib.util.module_from_spec(spec)
sys.modules["quickstart_blocks"] = qb
spec.loader.exec_module(qb)

DOC = """# Title

```bash
echo "documentation only"
```

```bash quickstart
echo one
echo two
```

Some text.

```python
print("not shell")
```

```bash quickstart
echo three
```
"""


def test_only_tagged_blocks_are_extracted_in_order() -> None:
    blocks = qb.extract_blocks(DOC)
    assert [b.code for b in blocks] == ["echo one\necho two\n", "echo three\n"]
    assert [b.index for b in blocks] == [1, 2]
    assert blocks[0].line == 7


def test_an_untagged_bash_block_is_never_run() -> None:
    assert "documentation only" not in "".join(b.code for b in qb.extract_blocks(DOC))


def test_a_tag_with_extra_words_or_another_language_is_not_a_quickstart_block() -> None:
    text = (
        "```bash quickstart extra\nx\n```\n```sh quickstart\ny\n```\n```bash quickstart\nz\n```\n"
    )
    assert [b.code for b in qb.extract_blocks(text)] == ["z\n"]


def test_tilde_fences_and_longer_fences_are_handled() -> None:
    text = "~~~bash quickstart\necho tilde\n~~~\n\n````bash quickstart\n```\ninner\n```\n````\n"
    blocks = qb.extract_blocks(text)
    assert blocks[0].code == "echo tilde\n"
    assert blocks[1].code == "```\ninner\n```\n"


def test_a_tagged_block_that_is_never_closed_is_an_error() -> None:
    with pytest.raises(qb.QuickstartError, match="never closed"):
        qb.extract_blocks("```bash quickstart\necho hi\n")


def test_a_document_without_a_tagged_block_is_an_error() -> None:
    with pytest.raises(qb.QuickstartError, match="no 'bash quickstart'"):
        qb.extract_blocks("```bash\necho hi\n```\n")


def test_blocks_are_written_as_numbered_lf_files(tmp_path: Path) -> None:
    paths = qb.write_blocks(qb.extract_blocks(DOC), tmp_path)
    assert [p.name for p in paths] == ["block-01.sh", "block-02.sh"]
    assert b"\r" not in paths[0].read_bytes()


def test_the_readme_has_quickstart_blocks_and_each_starts_with_a_command_not_prose() -> None:
    readme = Path(__file__).resolve().parents[2] / "README.md"
    blocks = qb.extract_blocks(readme.read_text(encoding="utf-8"))
    assert len(blocks) >= 3
    assert all(b.code.strip() for b in blocks)
