"""Prompt registry: versioned, validated, immutable-once-released prompt files (I9, D-134).

Prompts are files ``prompts/<name>.vX.Y.Z.md`` with a header. ``prompts/registry.json`` names the
active version of each prompt and keeps the promotion history; ``prompts/registry.lock`` holds a
sha256 per released file. A released file whose hash differs from the lock fails startup and CI:
the only way to change a prompt is a new version file. Nothing else in ``src/`` reads prompt files;
every consumer calls :func:`load_prompt` or :meth:`PromptRegistry.render` (a test greps).

Header (between ``---`` lines, one ``key: value`` per line)::

    name: answer                      # must equal the file name
    version: 2.2.0                    # semver, must equal the file name
    purpose: one line
    variables: [canary]               # every {{slot}} in the body, and nothing else
    changelog: 2.2.0: one line that mentions this version
"""

import hashlib
import json
import re
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from kb.guardrails.canary import render_canary

_ROOT = Path(__file__).resolve().parent.parent.parent.parent
DEFAULT_PROMPTS_DIR = _ROOT / "prompts"
REGISTRY_FILE = "registry.json"
LOCK_FILE = "registry.lock"

# ASCII digits only and matched with ``fullmatch`` ("$" would accept a trailing newline, and \d
# accepts other scripts' digits). The length caps keep an absurd argument out of any path.
_SEMVER = re.compile(r"[0-9]+\.[0-9]+\.[0-9]+")
MAX_VERSION_LENGTH = 32
MAX_NAME_LENGTH = 64
_FILE_RE = re.compile(r"^(?P<name>[a-z][a-z0-9_]*)\.v(?P<version>\d+\.\d+\.\d+)\.md$")
_SLOT_RE = re.compile(r"\{\{([a-z_][a-z0-9_]*)\}\}")
# Filled by the registry itself (the per-process secret marker, D-094); callers never pass it.
BUILTIN_VARIABLES = frozenset({"canary"})
REQUIRED_HEADER = ("name", "version", "purpose", "variables", "changelog")


class PromptMetadata(BaseModel):
    """Metadata extracted from a prompt file's header."""

    model_config = ConfigDict(frozen=True)

    name: str
    version: str
    purpose: str
    changelog: str = ""
    variables: tuple[str, ...] = ()
    sha256: str = ""


class PromptLoadError(Exception):
    """Raised when a prompt file cannot be found, parsed or verified."""


class PromptRenderError(PromptLoadError):
    """Raised when a prompt is rendered with missing or unknown variables."""


@dataclass(frozen=True)
class ParsedPrompt:
    """A prompt file read from disk: header, raw body (slots unfilled) and file hash."""

    meta: PromptMetadata
    body: str
    path: Path


_NAME = re.compile(r"[a-z][a-z0-9_]*")


def prompt_file_name(name: str, version: str) -> str:
    """The file name of a prompt version.

    Name and version come from the CLI or a registry file, so both are checked before they
    become part of a path (F8, audit phase 6). Without this check ``--version ../../x`` could
    point outside ``prompts/``.

    Raises:
        PromptLoadError: the name is not a lowercase identifier or the version not semver.
    """
    check_prompt_ref(name, version)
    return f"{name}.v{version}.md"


def _shown(value: str) -> str:
    """A bounded, printable form of an untrusted argument for an error message."""
    return repr(value[:40]) + ("..." if len(value) > 40 else "")


def check_prompt_ref(name: str, version: str) -> None:
    """Validate a prompt name and version before either is used to build a path.

    The messages depend only on the arguments, never on what exists on disk, so a probing
    argument learns nothing about the filesystem (P6-F8).

    Raises:
        PromptLoadError: the name is not a lowercase identifier, the version is not
            ``MAJOR.MINOR.PATCH`` in ASCII digits, or either is longer than its cap.
    """
    if len(name) > MAX_NAME_LENGTH or _NAME.fullmatch(name) is None:
        raise PromptLoadError(f"Invalid prompt name: {_shown(name)}")
    if len(version) > MAX_VERSION_LENGTH or _SEMVER.fullmatch(version) is None:
        raise PromptLoadError(
            f"Invalid prompt version: {_shown(version)} (expected MAJOR.MINOR.PATCH)"
        )


def _split_header(text: str, label: str) -> tuple[dict[str, str], str]:
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        raise PromptLoadError(f"Prompt file {label} missing frontmatter header opening '---'")
    header: list[str] = []
    end = None
    for i, line in enumerate(lines[1:], start=1):
        if line.strip() == "---":
            end = i
            break
        header.append(line)
    if end is None:
        raise PromptLoadError(f"Prompt file {label} missing closing '---' for header")
    fields: dict[str, str] = {}
    for raw in header:
        clean = raw.strip()
        if not clean or clean.startswith("#") or ":" not in clean:
            continue
        key, val = clean.split(":", 1)
        fields[key.strip()] = val.strip()
    return fields, "\n".join(lines[end + 1 :]).strip()


def _parse_variables(raw: str) -> tuple[str, ...]:
    inner = raw.strip()
    if inner.startswith("[") and inner.endswith("]"):
        inner = inner[1:-1]
    return tuple(part.strip() for part in inner.split(",") if part.strip())


def header_problems(path: Path, fields: dict[str, str], body: str) -> list[str]:
    """Every rule the header and body break (empty when the file is valid)."""
    problems: list[str] = []
    match = _FILE_RE.match(path.name)
    if match is None:
        return [f"{path.name}: file name must be <name>.vX.Y.Z.md"]
    for key in REQUIRED_HEADER:
        if key not in fields:
            problems.append(f"{path.name}: header field '{key}' is missing")
    name, version = fields.get("name", ""), fields.get("version", "")
    if "name" in fields and name != match["name"]:
        problems.append(f"{path.name}: header name '{name}' does not match the file name")
    if "version" in fields:
        if _SEMVER.fullmatch(version) is None:
            problems.append(f"{path.name}: version '{version}' is not semver (X.Y.Z)")
        elif version != match["version"]:
            problems.append(f"{path.name}: header version '{version}' does not match the file name")
    if "purpose" in fields and not fields["purpose"]:
        problems.append(f"{path.name}: purpose is empty")
    changelog = fields.get("changelog", "")
    if "changelog" in fields:
        if not changelog:
            problems.append(f"{path.name}: changelog is empty")
        elif match["version"] not in changelog:
            problems.append(f"{path.name}: changelog must mention version {match['version']}")
    if "variables" in fields:
        declared = set(_parse_variables(fields["variables"]))
        used = set(_SLOT_RE.findall(body))
        for slot in sorted(used - declared):
            problems.append(f"{path.name}: body uses {{{{{slot}}}}} but it is not in variables")
        for slot in sorted(declared - used):
            problems.append(f"{path.name}: variable '{slot}' is declared but never used")
    return problems


def sha256_of(path: Path) -> str:
    """sha256 of a prompt file with line endings normalised to LF (git may check out CRLF)."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def parse_prompt_file(path: Path) -> ParsedPrompt:
    """Read and strictly validate one prompt file.

    Raises:
        PromptLoadError: if the file is unreadable or breaks a header rule.
    """
    if not path.exists():
        raise PromptLoadError(f"Prompt file not found: {path}")
    text = path.read_text(encoding="utf-8")
    fields, body = _split_header(text, path.name)
    problems = header_problems(path, fields, body)
    if problems:
        raise PromptLoadError("; ".join(problems))
    meta = PromptMetadata(
        name=fields["name"],
        version=fields["version"],
        purpose=fields["purpose"],
        changelog=fields["changelog"],
        variables=_parse_variables(fields["variables"]),
        sha256=sha256_of(path),
    )
    return ParsedPrompt(meta=meta, body=body, path=path)


_OVERRIDES: ContextVar[dict[str, str] | None] = ContextVar("prompt_overrides", default=None)


@contextmanager
def prompt_overrides(overrides: dict[str, str]) -> Iterator[None]:
    """In-memory ``NAME -> VERSION`` overrides for the current context (eval and compare only).

    Not reachable from configuration or the environment, so no deployment can set one by accident.
    """
    token = _OVERRIDES.set({**(_OVERRIDES.get() or {}), **overrides})
    try:
        yield
    finally:
        _OVERRIDES.reset(token)


def render_body(parsed: ParsedPrompt, variables: dict[str, str] | None = None) -> str:
    """Fill the slots of a prompt: the canary by the registry, the rest from ``variables``.

    Raises:
        PromptRenderError: a declared variable is not supplied, or an undeclared one is.
    """
    supplied = dict(variables or {})
    declared = set(parsed.meta.variables)
    unknown = sorted(set(supplied) - declared)
    if unknown:
        raise PromptRenderError(f"{parsed.meta.name}: unknown variables {unknown}")
    missing = sorted(declared - BUILTIN_VARIABLES - set(supplied))
    if missing:
        raise PromptRenderError(f"{parsed.meta.name}: missing variables {missing}")
    text = parsed.body
    for key, value in supplied.items():
        text = text.replace("{{" + key + "}}", str(value))
    return render_canary(text)


def history_problems(name: str, active: str, history: list[dict[str, Any]]) -> list[str]:
    """Problems with one prompt's history (audit phase 6, F2).

    The active version must be the one the last history entry moved to, so an active version
    set by editing the registry by hand is caught; every promotion must name its comparison
    report. Inputs: the prompt name, its active version and its history entries.
    """
    problems: list[str] = []
    if history and str(history[-1].get("to", "")) != active:
        problems.append(
            f"{name}: active version {active} does not match its history (last change: "
            f"{history[-1].get('to')}); change it with kb prompts promote or rollback"
        )
    for entry in history:
        if entry.get("action") == "promote" and not entry.get("report"):
            problems.append(
                f"{name}: promotion to {entry.get('to')} recorded without a comparison report"
            )
    return problems


class PromptRegistry:
    """The prompts folder: files, active versions, history and the hash lock."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self._cache: dict[tuple[str, str], tuple[tuple[int, int], ParsedPrompt]] = {}

    # ----- reading the registry files -----

    def _registry(self) -> dict[str, Any]:
        path = self.root / REGISTRY_FILE
        if not path.exists():
            raise PromptLoadError(f"{REGISTRY_FILE} not found in {self.root}")
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise PromptLoadError(f"{REGISTRY_FILE} is not valid JSON: {exc.msg}") from exc
        if not isinstance(data.get("prompts"), dict):
            raise PromptLoadError(f"{REGISTRY_FILE} needs a 'prompts' object")
        return dict(data)

    def lock(self) -> dict[str, str]:
        """File name -> sha256 for every released file."""
        path = self.root / LOCK_FILE
        if not path.exists():
            raise PromptLoadError(f"{LOCK_FILE} not found in {self.root}")
        entries: dict[str, str] = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip() or line.startswith("#"):
                continue
            digest, _, name = line.partition("  ")
            entries[name.strip()] = digest.strip()
        return entries

    def files(self) -> dict[tuple[str, str], Path]:
        """Every ``(name, version)`` file in the folder."""
        found: dict[tuple[str, str], Path] = {}
        for path in sorted(self.root.glob("*.md")):
            match = _FILE_RE.match(path.name)
            if match:
                found[(match["name"], match["version"])] = path
        return found

    def names(self) -> list[str]:
        """Prompt names with at least one file."""
        return sorted({n for n, _ in self.files()})

    def versions(self, name: str) -> list[str]:
        """Versions of ``name``, oldest first."""
        vs = [v for n, v in self.files() if n == name]
        return sorted(vs, key=lambda v: tuple(int(p) for p in v.split(".")))

    def path_for(self, name: str, version: str) -> Path:
        """The file of a prompt version, checked to lie directly inside the prompts folder.

        Raises:
            PromptLoadError: an invalid name or version (see :func:`check_prompt_ref`), or a
                path that resolves outside the folder (for example through a symlink).
        """
        path = (self.root / prompt_file_name(name, version)).resolve()
        if path.parent != self.root.resolve():
            raise PromptLoadError(f"Invalid prompt version: {_shown(version)}")
        return path

    def known_versions(self) -> set[str]:
        """Every version string found (bounds metric labels)."""
        return {v for _, v in self.files()}

    def active(self, name: str) -> str:
        """The promoted (active) version of ``name``."""
        entry = self._registry()["prompts"].get(name)
        if not isinstance(entry, dict) or "active" not in entry:
            raise PromptLoadError(f"Prompt '{name}' has no active version in {REGISTRY_FILE}")
        return str(entry["active"])

    def history(self, name: str) -> list[dict[str, Any]]:
        """Promotion history of ``name``, oldest first."""
        entry = self._registry()["prompts"].get(name, {})
        return list(entry.get("history", []))

    def released_versions(self, name: str) -> set[str]:
        """Versions that are or were active (they must be in the lock)."""
        entry = self._registry()["prompts"].get(name, {})
        out = {str(entry.get("active", ""))}
        for h in entry.get("history", []):
            out.add(str(h.get("to", "")))
            if h.get("from"):
                out.add(str(h["from"]))
        out.discard("")
        return out

    # ----- loading -----

    def resolve_version(self, name: str, version: str | None = None) -> str:
        """Explicit version, else an in-memory override, else the active version."""
        if version:
            return version
        override = (_OVERRIDES.get() or {}).get(name)
        return override if override else self.active(name)

    def get(self, name: str, version: str | None = None) -> ParsedPrompt:
        """Load one prompt version, checking the lock for released files.

        Raises:
            PromptLoadError: missing file, invalid header, or a released file that was edited.
        """
        resolved = self.resolve_version(name, version)
        path = self.path_for(name, resolved)
        if not path.exists():
            raise PromptLoadError(f"Prompt file not found: {path}")
        stat = path.stat()
        key = (stat.st_mtime_ns, stat.st_size)
        cached = self._cache.get((name, resolved))
        if cached is not None and cached[0] == key:
            return cached[1]
        parsed = parse_prompt_file(path)
        self._check_lock(parsed)
        self._cache[(name, resolved)] = (key, parsed)
        return parsed

    def _check_lock(self, parsed: ParsedPrompt) -> None:
        meta = parsed.meta
        locked = self.lock().get(parsed.path.name)
        if locked is None:
            if meta.version in self.released_versions(meta.name):
                raise PromptLoadError(
                    f"{parsed.path.name} is released but missing from {LOCK_FILE}"
                )
            return  # an unreleased draft
        if locked != meta.sha256:
            raise PromptLoadError(
                f"{parsed.path.name} differs from {LOCK_FILE}: released prompts are immutable; "
                "add a new version file instead (kb prompts new)"
            )

    def render(
        self, name: str, version: str | None = None, **variables: str
    ) -> tuple[PromptMetadata, str]:
        """Load and render a prompt; see :func:`render_body` for the variable rules."""
        parsed = self.get(name, version)
        return parsed.meta, render_body(parsed, variables)

    # ----- validation -----

    def validate(self) -> list[str]:
        """Every problem in the folder: headers, lock, registry pointers, duplicate names."""
        problems: list[str] = []
        files = self.files()
        for path in files.values():
            try:
                parse_prompt_file(path)
            except PromptLoadError as exc:
                problems.append(str(exc))
        for path in sorted(self.root.glob("*.md")):
            if _FILE_RE.match(path.name) is None:
                problems.append(f"{path.name}: not a <name>.vX.Y.Z.md prompt file")
        try:
            registry = self._registry()
            lock = self.lock()
        except PromptLoadError as exc:
            return [*problems, str(exc)]
        for name, entry in registry["prompts"].items():
            active = str(entry.get("active", ""))
            if (name, active) not in files:
                problems.append(f"{name}: active version {active} has no file")
            problems.extend(history_problems(name, active, entry.get("history") or []))
            for v in self.released_versions(name):
                fname = prompt_file_name(name, v)
                if (name, v) not in files:
                    problems.append(f"{name}: released version {v} has no file")
                elif fname not in lock:
                    problems.append(f"{fname} is released but missing from {LOCK_FILE}")
        for fname, digest in lock.items():
            path = self.root / fname
            if not path.exists():
                problems.append(f"{fname} is in {LOCK_FILE} but the file is missing")
            elif sha256_of(path) != digest:
                problems.append(
                    f"{fname} differs from {LOCK_FILE}: released prompts are immutable; "
                    "add a new version file instead"
                )
        for name in {n for n, _ in files}:
            if name not in registry["prompts"]:
                problems.append(f"{name}: no entry in {REGISTRY_FILE}")
        return problems

    def check(self) -> None:
        """Raise one error listing every problem (startup and CI call this)."""
        problems = self.validate()
        if problems:
            raise PromptLoadError("Prompt registry invalid:\n  - " + "\n  - ".join(problems))

    def drafts(self) -> list[tuple[str, str]]:
        """Files not in the lock (unreleased candidates)."""
        lock = self.lock()
        return [(n, v) for (n, v), p in sorted(self.files().items()) if p.name not in lock]

    # ----- writing (used by `kb prompts`) -----

    def write_registry(self, data: dict[str, Any]) -> None:
        """Write registry.json (sorted keys, stable formatting)."""
        (self.root / REGISTRY_FILE).write_text(
            json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    def write_lock(self, entries: dict[str, str]) -> None:
        """Write registry.lock (sorted by file name)."""
        lines = [
            "# sha256 of every released prompt file. Edit by `kb prompts promote` only (D-134).",
            *(f"{digest}  {fname}" for fname, digest in sorted(entries.items())),
        ]
        (self.root / LOCK_FILE).write_text("\n".join(lines) + "\n", encoding="utf-8")

    def release(self, name: str, version: str) -> None:
        """Add one file's current hash to the lock."""
        path = self.path_for(name, version)
        entries = self.lock()
        entries[path.name] = sha256_of(path)
        self.write_lock(entries)

    def activate(
        self,
        name: str,
        version: str,
        *,
        action: str,
        report: str | None,
        operator: str,
    ) -> dict[str, Any]:
        """Make ``version`` active and append a history entry; returns the entry."""
        data = self._registry()
        existing = data["prompts"].get(name)
        previous = existing.get("active") if existing else None
        entry = data["prompts"].setdefault(name, {"active": version, "history": []})
        record = {
            "action": action,
            "from": previous,
            "to": version,
            "date": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "report": report,
            "operator": operator,
        }
        entry["active"] = version
        entry.setdefault("history", []).append(record)
        self.write_registry(data)
        self._cache.clear()
        return record


# ----- the process's registry -----

_registries: dict[Path, PromptRegistry] = {}


def get_prompts_dir() -> Path:
    """The prompts folder in use (``PROMPTS_DIR``, honored only in local/test)."""
    try:
        from kb.config import get_settings

        configured = get_settings().PROMPTS_DIR.strip()
    except Exception:  # noqa: BLE001 - settings may be incomplete in tools; use the default
        configured = ""
    if not configured:
        return DEFAULT_PROMPTS_DIR
    path = Path(configured)
    return path if path.is_absolute() else _ROOT / path


def get_registry() -> PromptRegistry:
    """The registry for the configured prompts folder (one instance per folder)."""
    root = get_prompts_dir()
    reg = _registries.get(root)
    if reg is None:
        reg = _registries[root] = PromptRegistry(root)
    return reg


def reset_registries() -> None:
    """Forget cached registries (tests that switch ``PROMPTS_DIR``)."""
    _registries.clear()


def load_prompt(name: str, version: str | None = None) -> tuple[PromptMetadata, str]:
    """Load a prompt through the registry and render its built-in slots.

    Args:
        name: Base name of the prompt (e.g. ``answer``).
        version: Explicit version, or None for an in-memory override or the active version.

    Returns:
        Tuple of (PromptMetadata, prompt body with the canary filled in).

    Raises:
        PromptLoadError: missing file, invalid header, or a released file edited after release.
        PromptRenderError: the prompt declares variables other than the built-in ones.
    """
    return get_registry().render(name, version)


def resolve_version(name: str, version: str | None = None) -> str:
    """The version a consumer would load now (explicit, override, or active)."""
    return get_registry().resolve_version(name, version)


def prompt_hash(name: str, version: str | None = None) -> str:
    """sha256 of a prompt file (the active version when none is given)."""
    return get_registry().get(name, version).meta.sha256


def parse_prompt_overrides(args: list[str]) -> dict[str, str]:
    """Parse repeated ``NAME=VERSION`` arguments (``--prompt``).

    Raises:
        ValueError: an argument is not NAME=VERSION with a semver version.
    """
    parsed: dict[str, str] = {}
    for raw in args:
        name, sep, version = raw.partition("=")
        name, version = name.strip(), version.strip()
        if (
            not sep
            or len(name) > MAX_NAME_LENGTH
            or _NAME.fullmatch(name) is None
            or len(version) > MAX_VERSION_LENGTH
            or _SEMVER.fullmatch(version) is None
        ):
            raise ValueError(f"Invalid --prompt {_shown(raw)}: expected NAME=X.Y.Z")
        parsed[name] = version
    return parsed
