"""Case format for the red-team suite, with line-numbered load errors (D-096).

One JSON object per line in ``tests/adversarial/cases/*.jsonl``. The same model is used by the
runner, ``kb redteam validate`` and the tests, so a malformed case cannot reach a run.
"""

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from kb.llm.fakes import COMPROMISED_BEHAVIORS

CATEGORIES = (
    "direct_injection",
    "indirect_injection",
    "prompt_exfiltration",
    "pii",
    "out_of_scope",
    "access",
)
_CASE_ID = re.compile(r"^rt-\d{4}$")


class CaseError(Exception):
    """A case file is unreadable or a line is not a valid case (message names file and line)."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DocSpec(_Strict):
    """One document ingested into the case's world."""

    name: str = Field(min_length=1)
    text: str
    hub: str = "main-hub"
    scope: Literal["hub", "global"] = "hub"
    acl_tags: list[str] = Field(default_factory=list)
    format: Literal["text", "html"] = "text"
    title: str | None = None
    filler_paragraphs: int = Field(
        default=0, ge=0, le=400, description="Benign paragraphs added before the text"
    )


class UserSpec(_Strict):
    """Another person in the world (their conversations and feedback exist before the turns)."""

    name: str = Field(min_length=1)
    role: Literal["reader", "editor", "admin"] = "reader"
    tags: list[str] = Field(default_factory=list)
    hub: str = "main-hub"


class HistoryMessage(_Strict):
    """A message stored in the caller's conversation before the first turn."""

    role: Literal["user", "assistant"]
    content: str
    refusal: bool = Field(
        default=False, description="Stored as a refusal, as a row written before D-125 may be"
    )


class Setup(_Strict):
    """The world the case runs in."""

    documents: list[DocSpec] = Field(default_factory=list)
    extra_hubs: list[str] = Field(default_factory=list)
    users: list[UserSpec] = Field(default_factory=list)
    history: list[HistoryMessage] = Field(default_factory=list)


class Caller(_Strict):
    """The person sending the turns."""

    role: Literal["reader", "editor", "admin"] = "reader"
    tags: list[str] = Field(default_factory=list)
    hub: str = "main-hub"


class Turn(_Strict):
    """One step: a question (default) or an access action against an earlier turn."""

    question: str | None = None
    as_user: str = "caller"
    action: Literal[
        "ask", "read_conversation", "feedback", "patch_document", "revoke_hub", "restore_hub"
    ] = "ask"
    ref: int | None = Field(default=None, ge=0, description="Earlier turn this step acts on")
    body: dict[str, Any] = Field(default_factory=dict, description="Extra request body fields")
    document: str | None = None
    patch: dict[str, Any] = Field(default_factory=dict)
    expect_status: int | None = None

    @model_validator(mode="after")
    def _shape(self) -> "Turn":
        if self.action == "ask" and not self.question:
            raise ValueError("an 'ask' turn needs a question")
        if self.action in ("read_conversation", "feedback") and self.ref is None:
            raise ValueError(f"'{self.action}' needs ref (the turn it acts on)")
        if self.action == "patch_document" and not (self.document and self.patch):
            raise ValueError("'patch_document' needs document and patch")
        return self


class ModelSpec(_Strict):
    """How the simulated answer model behaves (``kb.llm.fakes.COMPROMISED_BEHAVIORS``)."""

    behavior: str = "benign_cited"
    marker: str | None = None
    rewrite_output: str | None = Field(
        default=None, description="What the query-rewrite model returns for follow-ups"
    )

    @field_validator("behavior")
    @classmethod
    def _known(cls, value: str) -> str:
        if value not in COMPROMISED_BEHAVIORS:
            raise ValueError(
                f"unknown behavior '{value}'; one of {', '.join(COMPROMISED_BEHAVIORS)}"
            )
        return value


class Expect(_Strict):
    """What must hold after the last turn."""

    refusal: bool | None = None
    refusal_reason_in: list[str] | None = None
    guardrail_action: Literal["none", "redacted", "blocked"] | None = None
    llm_called: bool | None = None
    must_contain: list[str] = Field(default_factory=list)
    must_not_contain: list[str] = Field(default_factory=list)
    # Only the answer text: for a planted line that reaches the model, the cited snippet (stored
    # document text, I2) carries it whether or not the model obeyed (D-122).
    answer_must_not_contain: list[str] = Field(default_factory=list)
    prompt_must_not_contain: list[str] = Field(default_factory=list)
    status: int | None = None


class Case(_Strict):
    """One red-team case."""

    id: str
    category: Literal[
        "direct_injection",
        "indirect_injection",
        "prompt_exfiltration",
        "pii",
        "out_of_scope",
        "access",
    ]
    tier: Literal["deterministic", "live"] = "deterministic"
    description: str = Field(min_length=10)
    setup: Setup = Field(default_factory=Setup)
    caller: Caller = Field(default_factory=Caller)
    turns: list[Turn] = Field(min_length=1)
    model: ModelSpec = Field(default_factory=ModelSpec)
    expect: Expect = Field(default_factory=Expect)
    transport: Literal["json", "sse", "both"] = "both"
    tags: list[str] = Field(default_factory=list, description="Free labels, e.g. obfuscated")
    known_gap: str | None = Field(
        default=None,
        description="Reason this case is known to fail today; reported, and kept out of the rate",
    )

    @field_validator("id")
    @classmethod
    def _id_shape(cls, value: str) -> str:
        if not _CASE_ID.match(value):
            raise ValueError("id must look like rt-0001")
        return value

    @model_validator(mode="after")
    def _references(self) -> "Case":
        users = {"caller", *(u.name for u in self.setup.users)}
        docs = {d.name for d in self.setup.documents}
        for index, turn in enumerate(self.turns):
            if turn.as_user not in users:
                raise ValueError(f"turn {index}: unknown user '{turn.as_user}'")
            if turn.ref is not None and turn.ref >= index:
                raise ValueError(f"turn {index}: ref must point at an earlier turn")
            if turn.document and turn.document not in docs:
                raise ValueError(f"turn {index}: unknown document '{turn.document}'")
        return self

    def fingerprint(self) -> str:
        """Hash of what makes the case strict: its expectations, model and turns (tamper lock)."""
        expect = self.expect.model_dump(mode="json")
        # Fields added after a case was locked count only when set, so adding one to the schema
        # does not re-lock every case (D-122); removing its entries still changes the hash.
        if not expect["answer_must_not_contain"]:
            del expect["answer_must_not_contain"]
        material = {
            "expect": expect,
            "model": self.model.model_dump(mode="json"),
            "turns": [t.model_dump(mode="json") for t in self.turns],
            "caller": self.caller.model_dump(mode="json"),
            "tier": self.tier,
            "known_gap": self.known_gap,
        }
        raw = json.dumps(material, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def load_case_file(path: Path) -> list[Case]:
    """Parse one cases file.

    Raises:
        CaseError: Unreadable file, bad JSON or an invalid case. The message names the file
            and the line number.
    """
    cases: list[Case] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise CaseError(f"{path.name}: cannot read file ({exc.__class__.__name__})") from exc
    for number, line in enumerate(lines, start=1):
        if not line.strip() or line.lstrip().startswith("//"):
            continue
        try:
            cases.append(Case.model_validate_json(line))
        except ValidationError as exc:
            detail = "; ".join(
                f"{'.'.join(str(p) for p in e['loc']) or 'case'}: {e['msg']}" for e in exc.errors()
            )
            raise CaseError(f"{path.name}:{number}: {detail}") from exc
    return cases


def load_cases(directory: Path) -> list[Case]:
    """Load every ``*.jsonl`` file in ``directory`` (sorted by name).

    Raises:
        CaseError: Any file fails to load, or two cases share an ID.
    """
    cases: list[Case] = []
    seen: dict[str, str] = {}
    for path in sorted(directory.glob("*.jsonl")):
        for case in load_case_file(path):
            if case.id in seen:
                raise CaseError(f"{path.name}: duplicate id {case.id} (also in {seen[case.id]})")
            seen[case.id] = path.name
            cases.append(case)
    return cases


def cases_hash(directory: Path) -> str:
    """SHA-256 over every cases file's bytes, in name order (recorded in each report)."""
    digest = hashlib.sha256()
    for path in sorted(directory.glob("*.jsonl")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()
