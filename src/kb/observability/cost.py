"""Per-model token prices and request cost arithmetic (D-132).

Prices come only from ``config/pricing.json``. A model with no entry, or with a null price, has
cost ``None`` (never 0): the call is counted as unpriced and alerted on. Self-hosted models carry an
explicit ``0.0`` with a source note, because they have no per-token charge (D-006).
"""

import json
import logging
from decimal import Decimal
from pathlib import Path

from pydantic import BaseModel, ConfigDict

logger = logging.getLogger("kb.observability")

_ROOT = Path(__file__).resolve().parent.parent.parent.parent


class ModelPrice(BaseModel):
    """Price of one model in USD per million tokens (None = unknown)."""

    model_config = ConfigDict(frozen=True)

    input_per_mtok: Decimal | None = None
    output_per_mtok: Decimal | None = None
    synthetic: bool = False
    as_of: str = ""
    source_note: str = ""


class PricingTable:
    """Looks up per-model prices and computes call cost with exact decimal arithmetic."""

    def __init__(
        self,
        *,
        version: str,
        currency: str,
        models: dict[str, ModelPrice],
        embedding_models: dict[str, ModelPrice],
    ) -> None:
        self.version = version
        self.currency = currency
        self.models = models
        self.embedding_models = embedding_models
        self._warned: set[str] = set()

    @classmethod
    def empty(cls) -> "PricingTable":
        """A table with no prices: every call is unpriced."""
        return cls(version="none", currency="USD", models={}, embedding_models={})

    @classmethod
    def load(cls, path: str) -> "PricingTable":
        """Read the pricing file; a missing file gives an empty table, a malformed one raises."""
        file = Path(path)
        if not file.is_absolute():
            file = _ROOT / file
        if not file.exists():
            logger.warning("pricing file not found; every model call will be unpriced")
            return cls.empty()
        raw = json.loads(file.read_text(encoding="utf-8"), parse_float=Decimal)

        def _section(name: str) -> dict[str, ModelPrice]:
            return {k: ModelPrice(**v) for k, v in (raw.get(name) or {}).items()}

        return cls(
            version=str(raw["version"]),
            currency=str(raw.get("currency", "USD")),
            models=_section("models"),
            embedding_models=_section("embedding_models"),
        )

    def known_models(self) -> set[str]:
        """Every model ID in the table (used to bound metric labels)."""
        return set(self.models) | set(self.embedding_models)

    def cost(self, model: str, kind: str, tokens_in: int, tokens_out: int) -> Decimal | None:
        """Cost in USD, or None when the model or its price is unknown (embeddings: input only)."""
        price = (self.embedding_models if kind == "embedding" else self.models).get(model)
        if price is None or price.input_per_mtok is None:
            return None
        total = price.input_per_mtok * Decimal(tokens_in)
        if kind != "embedding":
            if price.output_per_mtok is None:
                return None
            total += price.output_per_mtok * Decimal(tokens_out)
        return total / Decimal(1_000_000)

    def note_unpriced(self, model: str) -> None:
        """Log once per model that calls to it have no price."""
        if model not in self._warned:
            self._warned.add(model)
            logger.warning("model %s has no price in the pricing file; its cost is null", model)
