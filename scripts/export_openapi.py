"""Deterministically export the FastAPI OpenAPI schema to web/openapi.json."""

import json
from pathlib import Path

from kb.api.app import create_app
from kb.config import Settings


def build_schema() -> dict[str, object]:
    """The OpenAPI document of the app built with safe export-time settings."""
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
    return app.openapi()


def main() -> None:
    """Write the schema to web/openapi.json (``npm run gen:api`` then regenerates the types)."""
    schema = build_schema()
    out_path = Path(__file__).resolve().parent.parent / "web" / "openapi.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(schema, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"Exported OpenAPI schema to {out_path}")


if __name__ == "__main__":
    main()
