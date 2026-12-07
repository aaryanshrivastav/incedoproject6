#!/usr/bin/env bash
# Verify the README quickstart from a fresh clone (7.4, D-160).
#
#   scripts/verify_quickstart.sh                 # the committed HEAD (what a user clones)
#   scripts/verify_quickstart.sh --ref v1.0.0    # another ref
#   scripts/verify_quickstart.sh --worktree      # the working tree incl. uncommitted, untracked files
#                                                # (before you commit; never copies .env or ignored files)
#   scripts/verify_quickstart.sh --keep          # keep the temporary clone and containers
#
# What it does: copies the source into a temporary directory (no .env, no build output, no caches),
# extracts the README blocks tagged `bash quickstart` and runs them in one shell in that clone with
# its OWN compose project name, container names and free ports (so containers you already run are
# untouched), then checks /health/ready, asks a question through the CLI, runs the HTTP smoke test,
# and writes a transcript to docs/verification/quickstart-<date>.md. Exit status 0 only if every
# step passed. Needs: bash, git, tar, docker compose, uv, curl, python (any 3).
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODE="ref"
REF="HEAD"
KEEP=0
while [ $# -gt 0 ]; do
  case "$1" in
    --worktree) MODE="worktree" ;;
    --ref) REF="${2:?--ref needs a value}"; shift ;;
    --keep) KEEP=1 ;;
    -h|--help) sed -n '2,16p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done

PY="$(command -v python3 || command -v python || true)"
[ -n "$PY" ] || { echo "python is required to pick free ports and write the transcript" >&2; exit 2; }

WORK="$(mktemp -d)"
CLONE="$WORK/clone"
LOGS="$WORK/logs"
mkdir -p "$CLONE" "$LOGS"
STAMP="$(date -u +%Y-%m-%d)"
TRANSCRIPT="$REPO/docs/verification/quickstart-$STAMP.md"
STATUS="FAIL"
FAILED_STEP="before the quickstart started"

free_port() { "$PY" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])'; }

export COMPOSE_PROJECT_NAME="kbqs$RANDOM"
export KB_PG_PORT="$(free_port)" KB_REDIS_PORT="$(free_port)" KB_API_PORT="$(free_port)"
export KB_PG_CONTAINER="$COMPOSE_PROJECT_NAME-postgres" KB_REDIS_CONTAINER="$COMPOSE_PROJECT_NAME-redis"
export KB_APP_CONTAINER="$COMPOSE_PROJECT_NAME-app"

stop_server() {
  # The API runs in the background of the quickstart shell; find it by its port.
  if command -v pkill >/dev/null 2>&1; then
    pkill -f "kb serve --port $KB_API_PORT" 2>/dev/null || true
  fi
  if command -v netstat >/dev/null 2>&1 && command -v taskkill >/dev/null 2>&1; then
    for pid in $(netstat -ano 2>/dev/null | grep LISTENING | grep ":$KB_API_PORT " | awk '{print $NF}' | sort -u); do
      taskkill //F //T //PID "$pid" >/dev/null 2>&1 || true
    done
  fi
}

cleanup() {
  stop_server
  if [ "$KEEP" = "0" ]; then
    (cd "$CLONE" 2>/dev/null && docker compose down -v --remove-orphans >/dev/null 2>&1) || true
    sleep 1
    rm -rf "$WORK" 2>/dev/null || true
  else
    echo "kept: clone at $CLONE; containers $COMPOSE_PROJECT_NAME-*"
  fi
}
trap cleanup EXIT

echo "== source: $MODE ($([ "$MODE" = ref ] && echo "$REF" || echo "working tree"))"
if [ "$MODE" = "ref" ]; then
  git -C "$REPO" archive "$REF" | tar -x -C "$CLONE" || { echo "git archive failed" >&2; exit 2; }
  COMMIT="$(git -C "$REPO" rev-parse --short "$REF")"
else
  COMMIT="$(git -C "$REPO" rev-parse --short HEAD)+worktree"
  (cd "$REPO" && git ls-files -z --cached --others --exclude-standard | while IFS= read -r -d '' f; do
     [ -f "$f" ] && printf '%s\0' "$f"
   done | tar --null -T - -cf -) | tar -x -C "$CLONE" || { echo "copy failed" >&2; exit 2; }
fi
# A fresh clone has none of these; make sure the copy did not bring them.
rm -rf "$CLONE/.env" "$CLONE/.venv" "$CLONE/web/node_modules" "$CLONE/web/dist" "$CLONE/eval/reports"

echo "== extracting the quickstart blocks"
"$PY" "$CLONE/scripts/quickstart_blocks.py" "$CLONE/README.md" --out "$WORK/blocks" > "$LOGS/blocks.txt" || {
  cat "$LOGS/blocks.txt"; exit 2; }
BLOCKS=("$WORK"/blocks/block-*.sh)
{
  echo "set -euo pipefail"
  for b in "${BLOCKS[@]}"; do
    n="$(basename "$b" .sh | sed 's/block-//')"
    echo "echo '##### BLOCK $n #####'"
    cat "$b"
  done
  echo "echo '##### END #####'"
} > "$WORK/quickstart.sh"

echo "== running ${#BLOCKS[@]} blocks in $CLONE (project $COMPOSE_PROJECT_NAME, api port $KB_API_PORT)"
( cd "$CLONE" && timeout 1800 bash "$WORK/quickstart.sh" ) > "$LOGS/run.log" 2>&1
RUN_RC=$?
tail -n 15 "$LOGS/run.log"
if [ "$RUN_RC" -ne 0 ]; then
  FAILED_STEP="the quickstart blocks (exit $RUN_RC)"
else
  BASE="http://127.0.0.1:$KB_API_PORT"
  FAILED_STEP="/health/ready"
  if curl -fsS "$BASE/health/ready" > "$LOGS/ready.json" 2>&1; then
    FAILED_STEP="kb ask --json"
    if (cd "$CLONE" && uv run kb ask "What percentage of dental expenses does standard employee health coverage pay?" --hub default --json) > "$LOGS/ask.json" 2> "$LOGS/ask.err" \
       && "$PY" - "$LOGS/ask.json" <<'PYCHECK'
import json, sys
text = open(sys.argv[1], encoding="utf-8").read()
data = json.loads(text[text.index("{"):])
assert data["refusal"] is False, "the answer is a refusal"
assert data["citations"], "the answer has no citations"
print("answer cited", len(data["citations"]), "chunk(s)")
PYCHECK
    then
      FAILED_STEP="HTTP smoke test"
      if (cd "$CLONE" && uv run python scripts/smoke_container.py --base-url "$BASE" --no-web --expect-citation --ready-timeout 60) > "$LOGS/smoke.log" 2>&1; then
        STATUS="PASS"; FAILED_STEP=""
      fi
    fi
  fi
fi
echo "== result: $STATUS ${FAILED_STEP:+(failed at: $FAILED_STEP)}"

echo "== writing $TRANSCRIPT"
mkdir -p "$REPO/docs/verification"
"$PY" - "$WORK" "$TRANSCRIPT" "$STATUS" "$FAILED_STEP" "$COMMIT" "$MODE" <<'PYREPORT'
import platform, re, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path

work, out, status, failed, commit, mode = sys.argv[1:7]
work = Path(work)
log = (work / "logs" / "run.log").read_text(encoding="utf-8", errors="replace")


def tool(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout.strip().splitlines()[0]
    except Exception:  # noqa: BLE001 - a missing tool is reported, not fatal
        return "not found"


def redact(text):
    # The generated JWT secret never appears in output, but keep the transcript free of tokens anyway.
    return re.sub(r"(JWT_SECRET=)\S+", r"\1***", text)


def trim(text, head=15, tail=25):
    lines = text.rstrip().splitlines()
    if len(lines) <= head + tail:
        return "\n".join(lines)
    return "\n".join(lines[:head] + [f"... ({len(lines) - head - tail} lines omitted) ..."] + lines[-tail:])


parts = re.split(r"##### (BLOCK \d+|END) #####\n", log)
sections = []
for i in range(1, len(parts) - 1, 2):
    name, body = parts[i], parts[i + 1]
    if name == "END":
        continue
    code = (work / "blocks" / f"block-{int(name.split()[1]):02d}.sh").read_text(encoding="utf-8")
    sections.append(f"### {name.title()}\n\n```bash\n{code.rstrip()}\n```\n\nOutput:\n\n```text\n{redact(trim(body))}\n```\n")

def read(name):
    path = work / "logs" / name
    return redact(path.read_text(encoding="utf-8", errors="replace").strip()) if path.exists() else "(not run)"

doc = f"""# Quickstart verification, {datetime.now(timezone.utc).strftime('%Y-%m-%d')}

Generated by `scripts/verify_quickstart.sh`. Do not edit by hand.

| | |
|---|---|
| Result | **{status}**{(' (failed at: ' + failed + ')') if failed else ''} |
| Source | {mode}, commit `{commit}` |
| Run at | {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} |
| Host | {platform.system()} {platform.release()} |
| Docker | {tool(['docker', '--version'])} |
| Compose | {tool(['docker', 'compose', 'version'])} |
| uv | {tool(['uv', '--version'])} |
| Node | not used (API-only quickstart) |

The source was copied into an empty directory (no `.env`, no `.venv`, no `node_modules`, no `web/dist`, no
`eval/reports`) and run with its own compose project name, container names and free ports, so existing containers
were not touched. Providers are fake. Every block of the README tagged `bash quickstart` was run, in order, in one shell.

{chr(10).join(sections)}
### Checks after the blocks

`/health/ready`:

```text
{read('ready.json')}
```

`kb ask --json` was parsed: not a refusal, at least one citation.

```text
{trim(read('ask.json'), 12, 12)}
```

HTTP smoke test (`scripts/smoke_container.py`):

```text
{read('smoke.log')}
```
"""
Path(out).write_text(doc, encoding="utf-8")
PYREPORT

[ "$STATUS" = "PASS" ]
