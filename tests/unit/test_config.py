"""Unit tests for configuration loading and validation."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from kb.config import Settings


def test_valid_environment_loads(monkeypatch: pytest.MonkeyPatch) -> None:
    """Settings loads successfully when all required environment variables are set."""
    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://kb:kb@localhost:5432/kb")
    monkeypatch.setenv("REDIS_URL", "redis://localhost:6379/0")
    monkeypatch.setenv("JWT_SECRET", "test-secret-key-12345")
    monkeypatch.setenv("EMBEDDING_DIM", "1536")
    monkeypatch.setenv("APP_ENV", "test")
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")

    settings = Settings(_env_file=None)
    assert settings.DATABASE_URL == "postgresql+psycopg://kb:kb@localhost:5432/kb"
    assert settings.REDIS_URL == "redis://localhost:6379/0"
    assert settings.JWT_SECRET == "test-secret-key-12345"
    assert settings.EMBEDDING_DIM == 1536
    assert settings.APP_ENV == "test"
    assert settings.LOG_LEVEL == "DEBUG"


@pytest.mark.parametrize(
    "missing_var",
    ["DATABASE_URL", "REDIS_URL", "JWT_SECRET", "EMBEDDING_DIM"],
)
def test_missing_required_variable_fails_fast(
    missing_var: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Missing any required variable raises ValidationError naming the missing variable."""
    env_vars = {
        "DATABASE_URL": "postgresql+psycopg://kb:kb@localhost:5432/kb",
        "REDIS_URL": "redis://localhost:6379/0",
        "JWT_SECRET": "secret",
        "EMBEDDING_DIM": "1536",
    }
    del env_vars[missing_var]

    # Clear environment of required variables
    for key in ["DATABASE_URL", "REDIS_URL", "JWT_SECRET", "EMBEDDING_DIM"]:
        monkeypatch.delenv(key, raising=False)

    for k, v in env_vars.items():
        monkeypatch.setenv(k, v)

    with pytest.raises(ValidationError) as exc_info:
        Settings(_env_file=None)

    error_text = str(exc_info.value)
    assert missing_var in error_text, f"Error message should mention {missing_var}: {error_text}"


def test_invalid_embedding_dim_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    """EMBEDDING_DIM <= 0 raises ValidationError."""
    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://kb:kb@localhost:5432/kb")
    monkeypatch.setenv("REDIS_URL", "redis://localhost:6379/0")
    monkeypatch.setenv("JWT_SECRET", "secret")
    monkeypatch.setenv("EMBEDDING_DIM", "0")

    with pytest.raises(ValidationError) as exc_info:
        Settings(_env_file=None)

    assert "EMBEDDING_DIM" in str(exc_info.value)


def _set_required_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://kb:kb@localhost:5432/kb")
    monkeypatch.setenv("REDIS_URL", "redis://localhost:6379/0")
    monkeypatch.setenv("JWT_SECRET", "secret")
    monkeypatch.setenv("EMBEDDING_DIM", "768")


_BUDGET_VARS = (
    "OLLAMA_NUM_CTX",
    "OLLAMA_KEEP_ALIVE",
    "OLLAMA_TIMEOUT_SECONDS",
    "OLLAMA_MAX_TOKENS",
    "QUERY_TIMEOUT_SECONDS",
    "CONTEXT_BUDGET_TOKENS",
    "RERANK_TOP_N",
)


def test_defaults_fit_a_cpu_only_machine(monkeypatch: pytest.MonkeyPatch) -> None:
    """Shipped defaults are sized for CPU inference and fit together (audit C1, M2; D-064)."""
    _set_required_env(monkeypatch)
    for key in _BUDGET_VARS:
        monkeypatch.delenv(key, raising=False)

    settings = Settings(_env_file=None)
    assert settings.OLLAMA_NUM_CTX == 8192
    assert settings.OLLAMA_KEEP_ALIVE == "5m"
    assert settings.OLLAMA_TIMEOUT_SECONDS == 300
    assert settings.OLLAMA_MAX_TOKENS == 1024
    assert settings.QUERY_TIMEOUT_SECONDS == 300
    assert settings.CONTEXT_BUDGET_TOKENS == 1500
    assert settings.RERANK_TOP_N == 5


def test_refusal_min_score_unset_or_empty_means_gating_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No REFUSAL_MIN_SCORE (or an empty one, as in .env.example) means gating is off (M1)."""
    _set_required_env(monkeypatch)
    monkeypatch.delenv("REFUSAL_MIN_SCORE", raising=False)
    assert Settings(_env_file=None).REFUSAL_MIN_SCORE is None

    monkeypatch.setenv("REFUSAL_MIN_SCORE", "")
    assert Settings(_env_file=None).REFUSAL_MIN_SCORE is None


@pytest.mark.parametrize(("raw", "expected"), [("0.0", 0.0), ("0.25", 0.25), ("-1.5", -1.5)])
def test_refusal_min_score_any_number_is_a_real_threshold(
    raw: str, expected: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    """0.0 and negative values load as numbers, so they gate instead of meaning off."""
    _set_required_env(monkeypatch)
    monkeypatch.setenv("REFUSAL_MIN_SCORE", raw)

    assert Settings(_env_file=None).REFUSAL_MIN_SCORE == expected


def test_socket_timeout_shorter_than_query_budget_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    """A socket timeout below the query budget would fire first and lose the 504; refuse it."""
    _set_required_env(monkeypatch)
    monkeypatch.setenv("OLLAMA_TIMEOUT_SECONDS", "120")
    monkeypatch.setenv("QUERY_TIMEOUT_SECONDS", "240")

    with pytest.raises(ValidationError) as exc_info:
        Settings(_env_file=None)

    assert "OLLAMA_TIMEOUT_SECONDS" in str(exc_info.value)


def test_context_that_cannot_fit_num_ctx_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    """Budget + prompt allowance + output cap above OLLAMA_NUM_CTX refuses to start."""
    _set_required_env(monkeypatch)
    monkeypatch.setenv("OLLAMA_NUM_CTX", "4096")
    monkeypatch.setenv("CONTEXT_BUDGET_TOKENS", "3000")
    monkeypatch.setenv("OLLAMA_MAX_TOKENS", "1024")

    with pytest.raises(ValidationError) as exc_info:
        Settings(_env_file=None)

    assert "OLLAMA_NUM_CTX" in str(exc_info.value)


def test_tight_context_fit_logs_a_warning(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A fit above about 85 percent of OLLAMA_NUM_CTX starts, but warns (chars/4 undercounts)."""
    _set_required_env(monkeypatch)
    monkeypatch.setenv("OLLAMA_NUM_CTX", "4096")
    monkeypatch.setenv("CONTEXT_BUDGET_TOKENS", "2000")
    monkeypatch.setenv("OLLAMA_MAX_TOKENS", "600")

    with caplog.at_level("WARNING", logger="kb.config"):
        Settings(_env_file=None)

    assert any("OLLAMA_NUM_CTX" in r.getMessage() for r in caplog.records)


def test_default_fit_logs_no_warning(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The shipped defaults leave room, so no fit warning is logged."""
    _set_required_env(monkeypatch)
    for key in _BUDGET_VARS:
        monkeypatch.delenv(key, raising=False)

    with caplog.at_level("WARNING", logger="kb.config"):
        Settings(_env_file=None)

    assert not [r for r in caplog.records if r.name == "kb.config"]


def test_ollama_settings_load_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """The three Ollama settings are read from environment variables."""
    _set_required_env(monkeypatch)
    monkeypatch.setenv("OLLAMA_NUM_CTX", "8192")
    monkeypatch.setenv("OLLAMA_KEEP_ALIVE", "30m")
    monkeypatch.setenv("OLLAMA_TIMEOUT_SECONDS", "240")
    monkeypatch.setenv("QUERY_TIMEOUT_SECONDS", "240")
    monkeypatch.setenv("OLLAMA_MAX_TOKENS", "2048")

    settings = Settings(_env_file=None)
    assert settings.OLLAMA_NUM_CTX == 8192
    assert settings.OLLAMA_KEEP_ALIVE == "30m"
    assert settings.OLLAMA_TIMEOUT_SECONDS == 240
    assert settings.OLLAMA_MAX_TOKENS == 2048


@pytest.mark.parametrize(
    ("var", "value"),
    [("OLLAMA_NUM_CTX", "100"), ("OLLAMA_TIMEOUT_SECONDS", "0"), ("OLLAMA_MAX_TOKENS", "1")],
)
def test_ollama_out_of_range_values_fail(
    var: str, value: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Values below the minimum raise ValidationError naming the variable."""
    _set_required_env(monkeypatch)
    monkeypatch.setenv(var, value)

    with pytest.raises(ValidationError) as exc_info:
        Settings(_env_file=None)

    assert var in str(exc_info.value)


def test_env_example_covers_all_config_fields() -> None:
    """.env.example must cover every variable defined in Settings."""
    env_example_path = Path(__file__).parents[2] / ".env.example"
    assert env_example_path.exists(), ".env.example must exist"

    example_vars: set[str] = set()
    for line in env_example_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            var_name = line.split("=", 1)[0].strip()
            example_vars.add(var_name)

    settings_fields = set(Settings.model_fields.keys())

    missing_in_example = settings_fields - example_vars
    assert not missing_in_example, (
        f".env.example is missing variables defined in Settings: {missing_in_example}"
    )


def test_refusal_min_vector_similarity_blank_is_off_and_number_gates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Empty REFUSAL_MIN_VECTOR_SIMILARITY means off; a number turns the gate on (D-083)."""
    monkeypatch.delenv("REFUSAL_MIN_VECTOR_SIMILARITY", raising=False)
    assert Settings(_env_file=None).REFUSAL_MIN_VECTOR_SIMILARITY is None

    monkeypatch.setenv("REFUSAL_MIN_VECTOR_SIMILARITY", "")
    assert Settings(_env_file=None).REFUSAL_MIN_VECTOR_SIMILARITY is None

    monkeypatch.setenv("REFUSAL_MIN_VECTOR_SIMILARITY", "0.55")
    assert Settings(_env_file=None).REFUSAL_MIN_VECTOR_SIMILARITY == 0.55
