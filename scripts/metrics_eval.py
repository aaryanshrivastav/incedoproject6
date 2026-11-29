"""Post-Phase-4 metric verification script (OCR CER/WER, chunk stats, retrieval ablations).

Designed to be executed after Phase 4 is complete:
    uv run python scripts/metrics_eval.py
"""

import asyncio
import json
import time
from pathlib import Path

from sqlalchemy import select

from kb.config import get_settings
from kb.db.models import ChunkModel, DocumentModel
from kb.db.session import get_session_factory
from kb.domain.retrieval import ContextConfig, RerankConfig, RetrievalConfig
from kb.evaluation.metrics.ingestion import compute_chunk_token_stats, compute_latency_stats
from kb.evaluation.metrics.ocr import evaluate_ocr_samples
from kb.evaluation.runner import run_evaluation
from kb.generation.generator import Generator
from kb.llm.client import LLMClient
from kb.llm.factory import build_embedder, build_llm, build_reranker
from kb.rag.service import RagService
from kb.retrieval.context import ContextAssembler
from kb.retrieval.hybrid import HybridRetriever
from kb.retrieval.rerank import RerankStage
from kb.retrieval.retriever import Retriever


async def main() -> None:
    """Run OCR, chunking, latency, and rerank/parent-expansion ablation checks."""
    settings = get_settings()
    sf = get_session_factory()
    manifest = json.loads(Path("data/raw/sample/manifest.json").read_text(encoding="utf-8"))

    # 1. Ingestion chunk token distribution + OCR CER/WER on scanned PDFs
    async with sf() as session:
        token_rows = (
            await session.execute(
                select(ChunkModel.token_count).where(ChunkModel.is_active.is_(True))
            )
        ).all()
        token_stats = compute_chunk_token_stats([int(r[0]) for r in token_rows])

        ocr_samples: list[tuple[str, str, str]] = []
        for uri in ("scanned_patent_filing.pdf", "scanned_lease_agreement.pdf"):
            entry = manifest.get(uri, {})
            ref_fact = str(entry.get("planted_fact", ""))
            chunk_rows = (
                await session.execute(
                    select(ChunkModel.text)
                    .join(DocumentModel, DocumentModel.id == ChunkModel.document_id)
                    .where(
                        DocumentModel.source_uri == uri,
                        DocumentModel.status == "active",
                        ChunkModel.is_active.is_(True),
                    )
                )
            ).all()
            ocr_text = "\n".join(str(r[0]) for r in chunk_rows)
            if ref_fact and ocr_text:
                ocr_samples.append((uri, ref_fact, ocr_text))

        ocr_report = evaluate_ocr_samples(ocr_samples)

    print("=== 1. Chunk Token Distribution ===")
    print(token_stats.model_dump_json(indent=2))
    print("\n=== 2. OCR Quality (CER / WER) ===")
    print(ocr_report.model_dump_json(indent=2))

    # 2. Ablation Matrix: rerank off vs on, parent expansion off vs on (no-judge for fast sweep)
    embedder = build_embedder(settings)
    reranker = build_reranker(settings)
    llm = build_llm(settings)
    golden_path = Path("eval/golden/golden.jsonl")
    out_dir = Path("eval/reports/ablations")

    configs = [
        (
            "no_rerank_no_parents",
            RerankConfig(enabled=False, top_n=8),
            ContextConfig(expand_parents=False),
        ),
        (
            "rerank_no_parents",
            RerankConfig(enabled=True, top_n=8),
            ContextConfig(expand_parents=False),
        ),
        (
            "rerank_with_parents",
            RerankConfig(enabled=True, top_n=8),
            ContextConfig(expand_parents=True),
        ),
    ]

    print("\n=== 3. Retrieval & Rerank Ablation Sweep ===")
    for label, rerank_cfg, ctx_cfg in configs:
        ret_cfg = RetrievalConfig(
            vector_k=settings.RETRIEVAL_VECTOR_K,
            fts_k=settings.RETRIEVAL_FTS_K,
            fused_k=settings.RETRIEVAL_FUSED_K,
            rrf_k=settings.RETRIEVAL_RRF_K,
        )
        hybrid = HybridRetriever(sf, embedder, config=ret_cfg)
        retriever = Retriever(hybrid, RerankStage(reranker, config=rerank_cfg))
        assembler = ContextAssembler(config=ctx_cfg, session_factory=sf)
        gen = Generator(LLMClient(llm), on_uncited=settings.ON_UNCITED)
        svc = RagService(retriever, assembler, gen, refusal_min_score=settings.REFUSAL_MIN_SCORE)

        t0 = time.perf_counter()
        report, rdir = await run_evaluation(
            golden_path=golden_path,
            out_dir=out_dir,
            session_factory=sf,
            rag_service=svc,
            settings=settings,
            retrieval_cfg=ret_cfg,
            rerank_cfg=rerank_cfg,
            context_cfg=ctx_cfg,
            refusal_min_score=settings.REFUSAL_MIN_SCORE,
            models={
                "llm": settings.LLM_MODEL,
                "embedder": settings.EMBEDDING_MODEL,
                "reranker": settings.RERANKER_MODEL or settings.RERANKER_PROVIDER,
                "judge": "none",
            },
            judge=None,
            run_preflight=False,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        lat = compute_latency_stats([elapsed_ms / max(1, report.item_count)])
        r5 = report.summary_metrics.get("recall@5")
        mrr_val = report.summary_metrics.get("mrr")
        print(
            f"[{label}] recall@5={r5.mean if r5 else None} "
            f"mrr={mrr_val.mean if mrr_val else None} "
            f"avg_ms_per_item={lat.mean_ms:.1f} report={rdir}"
        )


if __name__ == "__main__":
    asyncio.run(main())
