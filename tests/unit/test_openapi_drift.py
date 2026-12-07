"""7.1: web/openapi.json matches the API, so the Web CI drift check cannot be the first to say so.

Web CI regenerates the schema and the TypeScript types and fails on any diff. A changed route
docstring was enough to turn it red. This test catches the same drift in the Python run; the
fix is ``uv run python scripts/export_openapi.py`` then ``npm --prefix web run gen:api``.
"""

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_the_committed_openapi_document_matches_the_api() -> None:
    spec = importlib.util.spec_from_file_location(
        "export_openapi", ROOT / "scripts/export_openapi.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["export_openapi"] = module
    spec.loader.exec_module(module)

    committed = json.loads((ROOT / "web" / "openapi.json").read_text(encoding="utf-8"))
    current = json.loads(json.dumps(module.build_schema(), sort_keys=True))
    assert committed == current, (
        "web/openapi.json is out of date. Run: uv run python scripts/export_openapi.py "
        "&& npm --prefix web run gen:api"
    )
