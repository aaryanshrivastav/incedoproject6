"""Unit tests for the unified LLMClient wrapper."""

import pytest

from kb.domain.protocols import TokenUsage
from kb.llm.client import LLMClient
from kb.llm.fakes import FakeLLM


@pytest.mark.asyncio
async def test_llm_client_delegates_and_records_latency() -> None:
    """LLMClient delegates generation to protocol and records execution latency."""
    fake_llm = FakeLLM(default_response="Delegated response", model_name="stub-model")
    client = LLMClient(fake_llm)

    result = await client.generate("test prompt", system_prompt="system")

    assert result.response.content == "Delegated response"
    assert result.response.model == "stub-model"
    assert result.latency_ms >= 0.0

    # Underlying fake recorded the call
    assert len(fake_llm.history) == 1
    assert fake_llm.history[0]["prompt"] == "test prompt"


def test_model_name_is_exposed_publicly() -> None:
    """LLMClient.model_name reports the adapter's model without touching private state."""
    assert LLMClient(FakeLLM(model_name="stub-model")).model_name == "stub-model"


def test_model_name_falls_back_when_adapter_has_none() -> None:
    """An adapter without a model_name attribute reports 'unknown' (behaviour unchanged)."""

    class _NoModelName:
        pass

    client = LLMClient(_NoModelName())  # type: ignore[arg-type]
    assert client.model_name == "unknown"


@pytest.mark.asyncio
async def test_llm_client_streaming_delegation() -> None:
    """LLMClient delegates streaming to protocol."""
    fake_llm = FakeLLM(default_response="word1 word2 word3")
    client = LLMClient(fake_llm)

    chunks: list[str] = []
    usage: list[TokenUsage] = []
    async for chunk in client.stream("stream prompt"):
        if isinstance(chunk, TokenUsage):
            usage.append(chunk)
        else:
            chunks.append(chunk)

    assert "".join(chunks) == "word1 word2 word3"
    # The client passes the adapter's final usage item through untouched.
    assert usage == [TokenUsage(prompt_tokens=2, completion_tokens=3, total_tokens=5)]
