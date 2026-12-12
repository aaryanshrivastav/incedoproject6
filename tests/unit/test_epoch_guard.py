"""Every code path that can change what a user may see must raise the corpus epoch (D-152).

The answer cache is only as safe as this rule. The test walks the source of ``src/kb`` and finds
each function that writes the ``documents``, ``hub_documents`` or ``chunks`` tables (ORM model
construction, ``update`` / ``delete`` / ``insert`` statements, or raw SQL). Each such function
must call ``bump_epoch`` (or ``bump_epoch_for_document``), directly or through another function
of the same module that does, or be on the explicit, justified allowlist below. A new mutation
that forgets the bump fails here, not in production.
"""

import ast
import re
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src" / "kb"
TABLE_MODELS = {"DocumentModel", "ChunkModel", "HubDocumentModel"}
WRITE_CALLS = {"update", "delete", "insert", "pg_insert"}
BUMPS = {"bump_epoch", "bump_epoch_for_document"}
RAW_SQL = re.compile(
    r"\b(UPDATE|INSERT\s+INTO|DELETE\s+FROM)\s+(public\.)?(documents|hub_documents|chunks)\b",
    re.IGNORECASE,
)

# ``module path relative to src/kb :: function`` -> why a corpus change needs no bump here.
ALLOWLIST: dict[str, str] = {
    "db/repositories.py::DocumentRepository.record_failure": (
        "A failed ingestion attempt is stored with status 'failed'. The access filter only "
        "returns active documents, so it can never appear in an answer; the pipeline links it "
        "to a hub with add_to_hub, which does bump."
    ),
}


def _called_names(node: ast.AST) -> set[str]:
    names: set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            func = sub.func
            if isinstance(func, ast.Name):
                names.add(func.id)
            elif isinstance(func, ast.Attribute):
                names.add(func.attr)
    return names


def _mentions_table(node: ast.AST) -> bool:
    return any(isinstance(n, ast.Name) and n.id in TABLE_MODELS for n in ast.walk(node))


def _column_names() -> set[str]:
    from kb.db.models import ChunkModel, DocumentModel, HubDocumentModel

    names: set[str] = set()
    for model in (DocumentModel, ChunkModel, HubDocumentModel):
        names |= set(model.__table__.columns.keys())
    return names


COLUMNS = _column_names()
# ``UPDATE`` or ``INSERT INTO`` or ``DELETE FROM`` followed by nothing or a placeholder: the table
# name is added at run time (``"UPDATE " + table``, ``f"UPDATE {table}"``), so the plain table
# name scan above cannot see which table it writes.
DYNAMIC_SQL = re.compile(r"^\s*(UPDATE|INSERT\s+INTO|DELETE\s+FROM)\s*(\{.*)?$", re.IGNORECASE)


def _assigns_a_column_of_a_loaded_row(fn: ast.AST) -> bool:
    """True for ``row.acl_tags = ...`` (also ``+=``, ``setattr``) in a function that handles one
    of the three models, e.g. after ``await session.get(DocumentModel, id)``.

    Such a write is flushed by the session as an UPDATE with no ``update()`` call to find.
    """
    if not _mentions_table(fn):
        return False
    for sub in ast.walk(fn):
        targets: list[ast.expr] = []
        if isinstance(sub, ast.Assign):
            targets = list(sub.targets)
        elif isinstance(sub, ast.AugAssign | ast.AnnAssign):
            targets = [sub.target]
        for target in targets:
            if (
                isinstance(target, ast.Attribute)
                and target.attr in COLUMNS
                and not (isinstance(target.value, ast.Name) and target.value.id == "self")
            ):
                return True
        if (
            isinstance(sub, ast.Call)
            and isinstance(sub.func, ast.Name)
            and sub.func.id == "setattr"
        ):
            return True
    return False


def _writes_tables(fn: ast.AST) -> bool:
    if _assigns_a_column_of_a_loaded_row(fn):
        return True
    for sub in ast.walk(fn):
        if isinstance(sub, ast.Call):
            func = sub.func
            name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", "")
            if name in TABLE_MODELS:  # constructing a row to add
                return True
            if name in WRITE_CALLS and _mentions_table(sub):
                return True
        if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
            if RAW_SQL.search(sub.value) or DYNAMIC_SQL.match(sub.value):
                return True
    return False


def _functions(tree: ast.Module) -> list[tuple[str, ast.AsyncFunctionDef | ast.FunctionDef]]:
    found: list[tuple[str, ast.AsyncFunctionDef | ast.FunctionDef]] = []

    def visit(body: list[ast.stmt], prefix: str) -> None:
        for node in body:
            if isinstance(node, ast.ClassDef):
                visit(node.body, f"{prefix}{node.name}.")
            elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                found.append((f"{prefix}{node.name}", node))

    visit(tree.body, "")
    return found


def _mutators() -> list[tuple[str, str, bool]]:
    """``(file, qualified function, bumps)`` for every function that writes the three tables."""
    out: list[tuple[str, str, bool]] = []
    for path in sorted(SRC.rglob("*.py")):
        rel = path.relative_to(SRC).as_posix()
        if rel in ("db/models.py", "db/epoch.py"):
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        funcs = _functions(tree)
        writes = {name for name, fn in funcs if _writes_tables(fn)}
        if not writes:
            continue
        bumping = {name for name, fn in funcs if _called_names(fn) & BUMPS}
        # a function that calls a bumping function of the same module counts (soft_delete)
        changed = True
        while changed:
            changed = False
            for name, fn in funcs:
                if name not in bumping and _called_names(fn) & {n.split(".")[-1] for n in bumping}:
                    bumping.add(name)
                    changed = True
        out.extend((rel, name, name in bumping) for name in sorted(writes))
    return out


def test_the_scan_finds_the_known_mutators() -> None:
    """The scan itself works: it sees the repository and the corpus scan writers."""
    found = {f"{rel}::{name}" for rel, name, _ in _mutators()}
    assert "db/repositories.py::DocumentRepository.update_metadata" in found
    assert "db/repositories.py::ChunkRepository.add_many" in found
    assert "db/repositories.py::DocumentRepository.add_to_hub" in found
    assert "guardrails/scan_corpus.py::scan_corpus" in found or any(
        rel == "guardrails/scan_corpus.py" for rel, _, _ in _mutators()
    )
    assert len(found) >= 8


def test_every_function_that_writes_documents_hub_documents_or_chunks_bumps_the_epoch() -> None:
    missing = [
        f"{rel}::{name}"
        for rel, name, bumps in _mutators()
        if not bumps and f"{rel}::{name}" not in ALLOWLIST
    ]
    assert missing == [], (
        "these functions change documents, hub_documents or chunks without calling bump_epoch "
        f"(add the call in the same transaction, or justify an allowlist entry): {missing}"
    )


def test_the_allowlist_has_no_stale_entries() -> None:
    present = {f"{rel}::{name}" for rel, name, _ in _mutators()}
    assert set(ALLOWLIST) <= present
    assert all(len(reason) > 40 for reason in ALLOWLIST.values())  # a real justification


def test_a_mutation_without_a_bump_is_detected() -> None:
    """The detector flags an unbumped writer (so the guard cannot pass by finding nothing)."""
    src = (
        "async def sneaky(session, doc_id):\n"
        "    await session.execute(update(DocumentModel).where(DocumentModel.id == doc_id)"
        ".values(status='superseded'))\n"
    )
    fn = _functions(ast.parse(src))[0][1]
    assert _writes_tables(fn) and not (_called_names(fn) & BUMPS)


def _detected(src: str) -> bool:
    fn = _functions(ast.parse(src))[0][1]
    return _writes_tables(fn) and not (_called_names(fn) & BUMPS)


def test_an_attribute_write_on_a_loaded_row_is_detected() -> None:
    """Audit phase 7, F6: ``doc.acl_tags = []`` after ``session.get`` slipped past the scan."""
    assert _detected(
        "async def sneaky(session, doc_id):\n"
        "    doc = await session.get(DocumentModel, doc_id)\n"
        "    doc.acl_tags = []\n"
    )
    assert _detected(
        "async def sneaky2(session, doc_id):\n"
        "    doc = await session.get(DocumentModel, doc_id)\n"
        "    doc.status += 'x'\n"
    )
    assert _detected(
        "async def sneaky3(session, doc_id):\n"
        "    doc = await session.get(DocumentModel, doc_id)\n"
        "    setattr(doc, 'scope', 'global')\n"
    )


def test_dynamic_sql_that_builds_the_table_name_is_detected() -> None:
    assert _detected(
        "async def sneaky(session, table):\n"
        "    await session.execute(text('UPDATE ' + table + ' SET status = 1'))\n"
    )
    assert _detected(
        "async def sneaky2(session, table):\n"
        "    await session.execute(text(f'DELETE FROM {table}'))\n"
    )


def test_reading_a_row_or_setting_an_attribute_on_self_is_not_flagged() -> None:
    assert not _detected(
        "async def read_only(session, doc_id):\n"
        "    doc = await session.get(DocumentModel, doc_id)\n"
        "    return doc.acl_tags\n"
    )
    assert not _detected(
        "async def local(self, session):\n"
        "    self.status = 'x'\n"
        "    await session.get(DocumentModel, 1)\n"
    )
