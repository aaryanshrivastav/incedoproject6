"""Types shared by the guardrails: decisions carry reason codes and counts, never raw text."""

from dataclasses import dataclass
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class GuardAction(StrEnum):
    """What a guard decided to do with a piece of text."""

    allow = "allow"
    redact = "redact"
    block = "block"


@dataclass(frozen=True)
class EntitySummary:
    """How many entities of one type were found. Never the matched text."""

    type: str
    count: int


class GuardDecision(BaseModel):
    """The outcome of one guard stage.

    ``redacted_text`` is the text every later step must use. It holds placeholders in place
    of PII. The original text and the placeholder-to-value mapping are never kept (D-090).
    """

    model_config = ConfigDict(frozen=True)

    stage: str = Field(description="Guard stage, for example 'input'")
    action: GuardAction
    reason_codes: tuple[str, ...] = ()
    rule_ids: tuple[str, ...] = ()
    redacted_text: str = ""
    entities: tuple[EntitySummary, ...] = ()
    latency_ms: float = Field(default=0.0, ge=0.0)
    flagged: bool = Field(
        default=False, description="Allowed through the gray zone; logged for review"
    )

    @property
    def blocked(self) -> bool:
        """True when the request must not reach retrieval or any model."""
        return self.action is GuardAction.block
