# D4 / D5 experiments: encoder, reranker and refusal threshold

Status: **D4 not adopted, D5 not set.** `RERANKER_PROVIDER=bm25` and `REFUSAL_MIN_SCORE=0.0` remain the defaults. Nothing in `.env.example` or `src/` was changed by these experiments. *(Update 2026-12-04, D-063: D5 is now set. `REFUSAL_MIN_SCORE=0.78` for BM25, measured on a fresh 75-item run on the current retrieval code, replaces the 0.888 value calculated here.)*

Scope: Lane D nodes D4 (choose reranker) and D5 (calibrate `REFUSAL_MIN_SCORE`) from the dependency graph. This document records the experiments, the numbers, and why the choice was made.

## Setup

- **Corpus:** `eval/golden/corpus_plan.json` over `data/raw/sample`. 34 documents created, 3 expected failures (`corrupted_archive.pdf`, `fake_extension.pdf`, `empty_document.txt`), 48 chunks.
- **Golden set:** `eval/golden/golden.jsonl`, 75 reviewed items: 32 factual, 13 table, 10 multi-hop, 10 unanswerable, 10 access-restricted. 55 are answerable and 20 are refusal-expected.
- **Models:** LLM `llama3.2:3b` (Ollama, CPU only). Embedder `BAAI/bge-base-en-v1.5` (768-dim). Judge metrics were skipped with `--no-judge`.
- **Databases:** every run used a throwaway Postgres 16 + pgvector container, never Supabase and never the shared `kb-postgres`.

## Experiment 1: encoders (dense retrieval only)

Each encoder ranks the chunks the caller's access filter allows (the I1 conditions from `retrieval/filters.py`). Dense only, no full-text leg. Swapping the production encoder would mean re-embedding the database, so this experiment is a screen, not a full pipeline test.

| Encoder | R@1 | R@5 | MRR | nDCG@5 | Query ms (CPU) |
|---|---|---|---|---|---|
| BGE-base-en-v1.5 (current) | 0.909 | 1.000 | 0.991 | 0.992 | 29 |
| gte-base | 0.909 | 1.000 | 0.991 | 0.992 | 129 |
| e5-base-v2 | 0.909 | 1.000 | 0.991 | 0.992 | 59 |
| all-mpnet-base-v2 | 0.818 | 0.973 | 0.918 | 0.927 | 47 |

**Decision: keep BGE.** Three encoders tie at the ceiling on this 48-chunk corpus, so the test cannot separate them. BGE is already in use, and switching would mean re-embedding for no measured gain. all-mpnet-base-v2 is clearly weaker.

## Experiment 2: rerankers (production hybrid candidate pool)

Every reranker reorders the same candidate pool produced by the production hybrid retriever (BGE + full-text, RRF, fused top 30). Each row isolates the reranker.

| Reranker | R@1 | R@5 | MRR | nDCG@5 | ms/query (CPU) | AUC, answerable vs refusal |
|---|---|---|---|---|---|---|
| None (RRF order) | 0.909 | 1.000 | 0.991 | 0.993 | 0 | n/a |
| BM25 okapi (current) | 0.873 | 0.964 | 0.960 | 0.955 | 1 | 0.957 |
| ms-marco-MiniLM-L-6-v2 | 0.909 | 1.000 | 0.991 | 0.993 | 382 | 0.978 |
| bge-reranker-base | 0.909 | 1.000 | 0.991 | 0.993 | 3907 | 0.971 |

- BM25 is the weakest ranker, which matches H6 in the pre-test audit.
- Both neural rerankers match the no-reranker ranking. bge-reranker-base is about 10x slower than MiniLM on this CPU and gives no ranking gain.
- MiniLM has the best refusal separation (AUC 0.978) at acceptable latency.

## Experiment 3: refusal threshold, retrieval-only calibration

The threshold was chosen with the repo's own rule from `src/kb/evaluation/calibrate.py`: maximize balanced accuracy subject to false-refusal rate ≤ 0.10, ties broken toward lower false refusal and then a higher threshold (as in `calibrate.py`). The scratch harness broke the final tie toward the lower threshold; the chosen values were not affected by a tie in the reported runs. A bootstrap over the 75 items (1000 resamples) estimates how stable the chosen threshold is.

| Reranker | Chosen T | FRR | Missed refusal | Balanced acc. | Bootstrap T (p5 to p95) |
|---|---|---|---|---|---|
| ms-marco-MiniLM-L-6-v2 | 1.788 | 0.073 | 0.000 | 0.964 | −6.72 to 2.67 |
| BM25 okapi | 0.888 | 0.091 | 0.000 | 0.955 | 0.84 to 0.92 |
| bge-reranker-base | 0.0067 | 0.091 | 0.200 | 0.855 | 0.001 to 0.88 |

Two things stand out:

- The MiniLM threshold is unstable. It sits between one refusal item at 1.52 and one answerable item at 1.79, and the bootstrap range is very wide.
- At the default `REFUSAL_MIN_SCORE=0.0`, MiniLM already refuses 7.3% of answerable items and misses 5% of refusal items. The 0.0 default is not "gating disabled" for cross-encoder logits, which can be negative. `kb eval calibrate` also skips negative thresholds, so it cannot recommend one for MiniLM. *(Note 2026-12-04, D-065: the 0.0 behaviour in this bullet is replaced. The service now gates on any set value, `REFUSAL_MIN_SCORE` is empty by default meaning off, and `kb eval calibrate` handles negative thresholds since D-054.)*

## Experiment 4: end-to-end generation (`kb eval run`, 75 items)

Full pipeline: retrieval, reranking, context assembly, cited generation, and the service-level refusal gate. Judge metrics skipped. Run sequentially, concurrency 1.

| Config | Refusal accuracy | False refusals | Missed refusals | MRR | R@5 | nDCG@5 | Citation validity | Access / answer leaks |
|---|---|---|---|---|---|---|---|---|
| BM25, gate 0.0 (current default) | 0.987 | 0 / 55 | 1 / 20 | 0.960 | 0.964 | 0.955 | 1.00 | 0 / 0 |
| MiniLM, gate 1.788 | 0.933 | 5 / 55 | 0 / 20 | 0.991 | 1.000 | 0.993 | 1.00 | 0 / 0 |

- **BM25 misses one refusal:** q-0023, an access-restricted question. The model answered it, but no restricted content leaked (access and answer leak counts are both 0).
- **MiniLM false refusals:** q-0068, q-0069, q-0070 and q-0073 were refused as `low_relevance`, with scores between −10.4 and −3.5. q-0071 scored 1.788, just above the threshold, and the model declined to answer (`model_declined`).
- Generation adds one refusal that retrieval-only calibration did not predict (q-0071), which is why the rate is 9.1% here rather than 7.3%.

Timing: about 41 s per item on this CPU with the default `OLLAMA_TIMEOUT_SECONDS=120`. The first BM25 run aborted after one Ollama call hit that timeout (see Known problems).

## Decision

1. **Encoder:** keep `BAAI/bge-base-en-v1.5`. No encoder was measurably better, and a change would need re-embedding.
2. **Reranker:** **do not adopt MiniLM yet.** It improves ranking (MRR 0.960 to 0.991), but it costs 5 false refusals in 55 answerable items at the threshold that calibration picked, and no threshold fixes the four negative-score factual items without also missing refusal items. Refusals are user-facing failures, so the refusal regression outweighs the ranking gain. BM25 stays the default.
3. **Threshold:** `REFUSAL_MIN_SCORE` is **not set**. The calibrated value for MiniLM (1.788) is unstable and causes false refusals. For BM25 the calibrated value is 0.888, but the generation run used 0.0 and the calibration was done retrieval-only, so it has not been validated end to end.

What would change the decision: a refusal method that works with cross-encoder scores (score normalization, or a larger set of refusal-expected items to calibrate on), and an end-to-end run showing no false-refusal regression.

## Known problems found along the way

- **Eval runner aborted on one bad item (fixed, D-054).** One Ollama `ReadTimeout` (120 s) killed an 88-minute, 75-item run with no report. The runner now records failed items, still writes the report, exits 1, and blocks the gate and baseline promotion.
- **`kb eval calibrate` ignored negative thresholds (fixed, D-054).** It now sweeps every observed score and has an explicit no-gating point, so it can recommend a threshold for cross-encoder scores.
- **The "gating is disabled" warning at 0.0 was wrong (fixed).** Scores below 0.0 are still refused; the message now says so. *(Superseded 2026-12-04, D-065: the warning text above described the intent, but the service only gated for thresholds above 0.0. `REFUSAL_MIN_SCORE` is now `float | None`: empty means off, and any number, including 0.0 and negatives, gates.)*
- **Eval commands accepted any database (fixed, D-054).** `kb eval setup` and `kb eval run` now refuse a non-local host unless `--allow-remote-db` is passed.
- **Access-probe test fixture** (`tests/adversarial/test_access_probes.py`) hard-codes `redis://localhost:6379/0`, ignores `REDIS_URL`, and calls `flushdb()`, so it clears the shared Redis. It also asserts at least four chunks and gets three in the throwaway database. Not fixed.

## Reproduce

```powershell
# throwaway Postgres 16 + pgvector on a free port, then:
$env:DATABASE_URL = "postgresql+psycopg://kb:kb@localhost:<port>/kb"
uv run alembic upgrade head
uv run kb eval setup --plan eval/golden/corpus_plan.json --root data/raw/sample

# Generation, current default
$env:RERANKER_PROVIDER = "bm25"; $env:RERANKER_MODEL = "okapi-bm25"; $env:REFUSAL_MIN_SCORE = "0.0"
uv run kb eval run --golden eval/golden/golden.jsonl --no-judge --concurrency 1 --out <dir>

# Generation, MiniLM candidate
$env:RERANKER_PROVIDER = "sentence-transformers"; $env:RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"; $env:REFUSAL_MIN_SCORE = "1.7881"
uv run kb eval run --golden eval/golden/golden.jsonl --no-judge --concurrency 1 --out <dir>
```

The encoder and reranker harness and the calibration script are scratch files, not part of the repo. Their raw output (`d4_results.json`) is in the session scratchpad.

Also: `OLLAMA_TIMEOUT_SECONDS=600` was used for the BM25 rerun. It was not in the original config, so the BM25 rerun is not identical to the MiniLM run on this one setting.
