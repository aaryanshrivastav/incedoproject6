"""Deterministically export the FastAPI OpenAPI schema to web/openapi.json."""

import json
from pathlib import Path

from kb.api.app import create_app
from kb.config import Settings


def main() -> None:
    """Build the FastAPI app with safe export-time settings and write web/openapi.json."""
    settings = Settings(
        DATABASE_URL="postgresql+psycopg://kb:kb@localhost:5433/kb",
        REDIS_URL="redis://localhost:6379/0",
        JWT_SECRET="openapi-export-placeholder-secret-32chars",
        EMBEDDING_DIM=768,
        EMBEDDING_PROVIDER="fake",
        LLM_PROVIDER="fake",
        RERANKER_PROVIDER="fake",
        APP_ENV="local",
    )
    app = create_app(settings)
    schema = app.openapi()

    out_path = Path(__file__).resolve().parent.parent / "web" / "openapi.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(schema, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"Exported OpenAPI schema to {out_path}")


if __name__ == "__main__":
    main()
