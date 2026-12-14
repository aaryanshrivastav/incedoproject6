"""Which files seed a guest workspace (D-176). No database."""

from pathlib import Path

from kb.api.guest_samples import sample_files


def test_only_allowed_files_at_the_top_level_are_used_in_name_order(tmp_path: Path) -> None:
    (tmp_path / "b.pdf").write_bytes(b"%PDF")
    (tmp_path / "a.HTML").write_text("<p>x</p>", encoding="utf-8")
    (tmp_path / "run.exe").write_bytes(b"MZ")
    (tmp_path / "nested").mkdir()
    (tmp_path / "nested" / "c.pdf").write_bytes(b"%PDF")

    assert [p.name for p in sample_files(tmp_path, {"pdf", "html"})] == ["a.HTML", "b.pdf"]


def test_a_missing_folder_gives_no_files(tmp_path: Path) -> None:
    assert sample_files(tmp_path / "absent", {"pdf"}) == []
