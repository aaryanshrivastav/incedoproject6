"""Local NLI cross-encoder: how strongly a passage entails a sentence (audit phase 5, F10; D-113).

The vendor SDK (sentence-transformers) is imported here only (I6). The model's label order
comes from its config, so any three-way NLI cross-encoder (entailment, neutral,
contradiction) works. The model loads on first use, under a lock, so building the app (and
every test that builds one) does not pay for it; the first grounding check does, once.
"""

import math
import threading
from collections.abc import Sequence
from typing import Any


class NLIScorerError(RuntimeError):
    """The model could not be loaded or has no entailment label."""


class SentenceTransformersNLI:
    """Entailment probabilities from a sentence-transformers ``CrossEncoder`` NLI model."""

    def __init__(self, model_name: str, *, max_length: int = 512, batch_size: int = 16) -> None:
        """Remember the model; it is loaded from the local cache or the hub on first use."""
        self._model_name = model_name
        self._max_length = max_length
        self._batch_size = batch_size
        self._model: Any = None
        self._entailment = -1
        self._lock = threading.Lock()

    @property
    def model_name(self) -> str:
        """The model identifier."""
        return self._model_name

    def load(self) -> None:
        """Load the model now (idempotent, thread-safe).

        Raises:
            NLIScorerError: The package is missing, the model cannot be loaded, or it has no
                ``entailment`` label.
        """
        with self._lock:
            if self._model is not None:
                return
            try:
                from sentence_transformers import CrossEncoder

                model = CrossEncoder(self._model_name, max_length=self._max_length)
            except Exception as exc:  # noqa: BLE001 - any load failure means no grounding check
                reason = type(exc).__name__
                raise NLIScorerError(f"cannot load {self._model_name}: {reason}") from exc
            id2label = getattr(model.model.config, "id2label", {}) or {}
            found = [int(i) for i, name in id2label.items() if str(name).lower() == "entailment"]
            if not found:
                raise NLIScorerError(f"{self._model_name} has no entailment label")
            self._entailment = found[0]
            self._model = model

    def entailment(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        """Probability that each premise entails its hypothesis, in input order (blocking)."""
        if not pairs:
            return []
        self.load()
        logits = self._model.predict(
            list(pairs), batch_size=self._batch_size, show_progress_bar=False
        )
        out: list[float] = []
        for row in logits:
            values = [float(v) for v in row]
            top = max(values)
            exps = [math.exp(v - top) for v in values]
            out.append(exps[self._entailment] / sum(exps))
        return out
