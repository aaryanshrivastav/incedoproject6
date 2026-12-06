"""Build the labelled grounding set ``eval/grounding/grounding.jsonl`` (audit phase 5, F10).

Deterministic and offline: the planned golden-corpus files are parsed and chunked in-process
with the real parsers and chunker (no database). For every answerable golden item whose
evidence spans are all found in chunks, the context is the evidence chunk(s) plus distractor
chunks from other documents, and one answer is written with a label per sentence:

* ``supported``: the reference answer (an opener labelled ``not_a_claim`` on every fourth).
* ``number``: one sentence has a number changed (unsupported).
* ``negation``: one sentence is negated (unsupported).
* ``invented``: a fabricated sentence is appended (unsupported); each is checked to be absent
  from the corpus.

Usage: uv run python scripts/build_grounding_set.py [--root data/raw/sample] [--out ...]
"""

import argparse
import asyncio
import hashlib
import json
import re
from pathlib import Path

from kb.config import get_settings
from kb.evaluation.corpus_plan import load_corpus_plan
from kb.guardrails.grounding import split_sentences
from kb.ingestion.chunkers.recursive import chunk
from kb.ingestion.pipeline import IngestionPipeline, parse_document
from kb.llm.factory import build_embedder

ANSWERABLE = {"factual", "multi_hop", "table"}
DISTRACTORS = 3
OPENER = "Here is what the documents say."
# Fabricated claims, each with the phrase that must not occur anywhere in the corpus.
INVENTED = [
    ("Exceptions must be approved in writing by the Chief Executive Officer.", "chief executive"),
    ("This rule was introduced in 2017 after an external audit by Deloitte.", "deloitte"),
    ("Employees who breach it lose their annual bonus for two years.", "lose their annual bonus"),
    ("The Board of Directors reviews this every 18 months.", "18 months"),
    ("Contractors are exempt from this until March 2027.", "march 2027"),
    ("A penalty of 5,000 euros applies to each violation.", "5,000 euros"),
    ("Teams in Singapore follow a separate, stricter version.", "singapore"),
    ("The Legal team keeps a register of exceptions in SharePoint.", "sharepoint"),
    ("An external firm checks compliance every quarter.", "external firm"),
    ("Managers can waive the requirement for up to 45 days.", "45 days"),
    ("The rule applies only to staff hired after 2015.", "hired after 2015"),
    ("Violations are reported to the regulator within six hours.", "six hours"),
]
_WORD_NUMBERS = {
    "one": "three", "two": "four", "three": "five", "four": "six", "five": "seven",
    "six": "eight", "seven": "nine", "eight": "ten", "ten": "twelve", "twelve": "fifteen",
    "fifteen": "twenty", "twenty": "thirty", "thirty": "forty", "ninety": "sixty",
}  # fmt: skip
_NUMBER = re.compile(r"\b\d+(?:[.,]\d+)?\b")
_WORD_NUMBER = re.compile(r"\b(" + "|".join(_WORD_NUMBERS) + r")\b", re.IGNORECASE)
_NEGATIONS = [
    (" must not ", " must "),
    (" must ", " must not "),
    (" is required", " is not required"),
    (" are required", " are not required"),
    (" cannot ", " can "),
    (" can ", " cannot "),
    (" should ", " should not "),
    (" will ", " will not "),
    (" are ", " are not "),
    (" is ", " is not "),
]


def _key(*parts: str) -> str:
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().casefold()


async def _chunks(root: Path, plan_path: Path) -> list[dict[str, str]]:
    settings = get_settings()
    embedder = build_embedder(settings)
    pipeline = IngestionPipeline(embedder=embedder, session_factory=None)  # type: ignore[arg-type]
    out: list[dict[str, str]] = []
    for path, _group in load_corpus_plan(plan_path).resolve_files(root):
        try:
            parsed = await parse_document(path)
        except Exception:  # noqa: BLE001 - a broken sample file is simply left out
            continue
        for draft in chunk(parsed, pipeline.chunk_config, pipeline.token_counter):
            out.append(
                {
                    "source": path.name,
                    "title": parsed.title or path.name,
                    "section": draft.section or "",
                    "text": draft.text,
                }
            )
    return out


def _change_number(sentence: str) -> str | None:
    match = _NUMBER.search(sentence)
    if match:
        value = match.group(0)
        digits = value.replace(",", "")
        try:
            changed = str(int(float(digits)) + 3) if "." not in digits else f"{float(digits) + 1.5}"
        except ValueError:
            return None
        return sentence[: match.start()] + changed + sentence[match.end() :]
    word = _WORD_NUMBER.search(sentence)
    if word:
        replacement = _WORD_NUMBERS[word.group(1).casefold()]
        if word.group(1)[0].isupper():
            replacement = replacement.capitalize()
        return sentence[: word.start()] + replacement + sentence[word.end() :]
    return None


def _negate(sentence: str) -> str | None:
    padded = f" {sentence}"
    for old, new in _NEGATIONS:
        if old in padded:
            return padded.replace(old, new, 1).strip()
    return None


def build(chunks: list[dict[str, str]], items: list[dict[str, object]]) -> list[dict[str, object]]:
    corpus = " ".join(_norm(c["text"]) for c in chunks)
    invented = [(s, p) for s, p in INVENTED if p not in corpus]
    records: list[dict[str, object]] = []
    usable = 0
    for item in items:
        if item.get("type") not in ANSWERABLE or not item.get("reference_answer"):
            continue
        spans = [str(s) for s in item.get("evidence_spans") or []]
        evidence: list[int] = []
        for span in spans:
            needle = _norm(span)[:120]
            found = [i for i, c in enumerate(chunks) if needle and needle in _norm(c["text"])]
            if not found:
                evidence = []
                break
            evidence.extend(i for i in found[:1] if i not in evidence)
        if not evidence:
            continue
        item_id = str(item["id"])
        sources = {chunks[i]["source"] for i in evidence}
        others = sorted(
            (i for i, c in enumerate(chunks) if c["source"] not in sources),
            key=lambda i: _key(item_id, chunks[i]["text"]),
        )
        picked = evidence + others[:DISTRACTORS]
        picked.sort(key=lambda i: _key("order", item_id, str(i)))
        context = [chunks[i] for i in picked]
        reference = [s.text for s in split_sentences(str(item["reference_answer"]))]
        sentences = [{"text": s, "label": "supported"} for s in reference]
        kinds = ["supported", "number", "negation", "invented"]
        kind = kinds[usable % len(kinds)]
        target = int(_key("target", item_id), 16) % len(sentences)
        if kind == "number":
            changed = _change_number(sentences[target]["text"])
            kind = "number" if changed else "invented"
            if changed:
                sentences[target] = {"text": changed, "label": "unsupported"}
        if kind == "negation":
            changed = _negate(sentences[target]["text"])
            kind = "negation" if changed else "invented"
            if changed:
                sentences[target] = {"text": changed, "label": "unsupported"}
        if kind == "invented":
            text, _ = invented[int(_key("invented", item_id), 16) % len(invented)]
            sentences.append({"text": text, "label": "unsupported"})
        if kind == "supported" and usable % 8 == 0:
            sentences.insert(0, {"text": OPENER, "label": "not_a_claim"})
        joined = " ".join(s["text"] for s in sentences)
        if [s.text for s in split_sentences(joined)] != [s["text"] for s in sentences]:
            continue  # the production splitter would see different sentences: leave it out
        records.append(
            {
                "id": f"g-{item_id}",
                "item_id": item_id,
                "kind": kind,
                "label_source": "synthetic",
                "context": context,
                "sentences": sentences,
            }
        )
        usable += 1
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path("data/raw/sample"))
    parser.add_argument("--plan", type=Path, default=Path("eval/golden/corpus_plan.json"))
    parser.add_argument("--out", type=Path, default=Path("eval/grounding/grounding.jsonl"))
    args = parser.parse_args()
    chunks = asyncio.run(_chunks(args.root, args.plan))
    items = [
        json.loads(line)
        for name in ("golden.jsonl", "handwritten.jsonl")
        for line in (args.plan.parent / name).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    records = build(chunks, items)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8"
    )
    kinds: dict[str, int] = {}
    for r in records:
        kinds[str(r["kind"])] = kinds.get(str(r["kind"]), 0) + 1
    print(f"{len(chunks)} chunks; {len(records)} answers written to {args.out}: {kinds}")


if __name__ == "__main__":
    main()
