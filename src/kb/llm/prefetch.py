"""Download the models the configuration needs into the Hugging Face cache (7.4, D-157).

``kb models download`` runs this at image build time (``BAKE_MODELS=true``) or on a fresh host, so
the first request does not wait for a download and an air-gapped host can be prepared elsewhere.
Ollama models are not handled here (pull them with ``ollama pull``). The vendor SDK is imported
only inside the default downloader, in this package (invariant I6).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from kb.config import Settings

Downloader = Callable[[str], str]


@dataclass(frozen=True)
class ModelSpec:
    """One Hugging Face model the configuration will load."""

    role: str
    name: str


def planned_models(settings: Settings) -> list[ModelSpec]:
    """The Hugging Face models the settings will load; fake and non-HF providers are skipped."""
    specs: list[ModelSpec] = []
    if settings.EMBEDDING_PROVIDER.strip().lower() == "sentence-transformers":
        specs.append(ModelSpec("embedder", settings.EMBEDDING_MODEL.strip()))
    if settings.RERANKER_PROVIDER.strip().lower() == "sentence-transformers":
        specs.append(ModelSpec("reranker", settings.RERANKER_MODEL.strip()))
    nli = settings.GROUNDING_NLI_MODEL.strip()
    if settings.GROUNDING_CHECK.strip().lower() == "nli" and nli and nli.lower() != "fake":
        specs.append(ModelSpec("grounding-nli", nli))
    return [s for s in specs if s.name]


def _hub_download(name: str) -> str:
    """Fetch ``name`` into the Hugging Face cache and return its local path."""
    from huggingface_hub import snapshot_download

    return str(snapshot_download(repo_id=name))


def prefetch(
    settings: Settings, downloader: Downloader | None = None
) -> list[tuple[ModelSpec, str]]:
    """Download every planned model; returns ``(spec, local path)`` pairs.

    Raises:
        Exception: whatever the downloader raises (network, unknown repo); nothing is swallowed, so
            an image build with ``BAKE_MODELS=true`` fails instead of shipping without a model.
    """
    fetch = downloader or _hub_download
    return [(spec, fetch(spec.name)) for spec in planned_models(settings)]


__all__ = ["ModelSpec", "planned_models", "prefetch"]
