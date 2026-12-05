"""Multi-part prompts must not surface documents the caller cannot see, in any part (I1)."""

import tempfile
from pathlib import Path
from uuid import uuid4

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from kb.domain.models import DocumentScope
from kb.domain.retrieval import AccessContext, RerankConfig, RetrievalConfig
from kb.generation.generator import Generator
from kb.ingestion.pipeline import IngestionPipeline, IngestRequest
from kb.llm.client import LLMClient
from kb.llm.fakes import FakeEmbedder, FakeLLM, FakeReranker
from kb.rag.catalog import CatalogLister
from kb.rag.multipart import MultiPartRoute
from kb.rag.service import RagService
from kb.retrieval.context import ContextAssembler
from kb.retrieval.hybrid import HybridRetriever
from kb.retrieval.rerank import RerankStage
from kb.retrieval.retriever import Retriever
from tests.integration.helpers import create_test_hub

pytestmark = pytest.mark.integration


async def test_every_part_is_filtered_by_org_hub_and_acl_in_sql(db_session: AsyncSession) -> None:
    org, other_org = uuid4(), uuid4()
    hub = await create_test_hub(db_session, org, "main")
    await create_test_hub(db_session, org, "second")
    await create_test_hub(db_session, other_org, "main")
    await db_session.commit()

    sf = async_sessionmaker(bind=db_session.bind, expire_on_commit=False)
    embedder = FakeEmbedder(dimension=768)
    pipeline = IngestionPipeline(embedder=embedder, session_factory=sf)
    docs = [
        (org, "main", [], "Quokka leave policy gives employees 20 days.", "pub.html"),
        (org, "main", ["exec"], "Quokka bonus SECRET_EXEC_BONUS is 90 percent.", "exec.html"),
        (org, "second", [], "Quokka roadmap SECRET_OTHER_HUB ships in May.", "hub2.html"),
        (other_org, "main", [], "Quokka trade SECRET_OTHER_ORG formula.", "org2.html"),
    ]
    with tempfile.TemporaryDirectory() as tmp:
        for org_id, hub_name, tags, body, name in docs:
            path = Path(tmp) / name
            path.write_bytes(f"<html><body><h1>T</h1><p>{body}</p></body></html>".encode())
            await pipeline.ingest_file(
                path,
                IngestRequest(
                    org_id=org_id,
                    hub_name=hub_name,
                    scope=DocumentScope.HUB,
                    acl_tags=tags,
                    source_uri_override=f"upload://{name}",
                ),
            )

    retriever = Retriever(
        HybridRetriever(sf, embedder, config=RetrievalConfig(vector_k=20, fts_k=20)),
        RerankStage(FakeReranker(), config=RerankConfig(enabled=True, top_n=5)),
    )
    catalog = CatalogLister(sf)
    llm = FakeLLM(mode="cite_first")
    generator = Generator(LLMClient(llm), prompt_name="answer_multi", prompt_version="1.0.0")
    service = RagService(
        retriever=retriever,
        assembler=ContextAssembler(),
        generator=generator,
        catalog=catalog,
        multipart=MultiPartRoute(retriever, catalog, generator, min_vector_similarity=None),
    )
    access = AccessContext(org_id=org, hub_id=hub.id, user_tags=frozenset({"staff"}))
    question = (
        "What does the quokka leave policy say? What is the quokka bonus? "
        "What is the quokka roadmap? What is the quokka trade formula? "
        "List out the documents."
    )
    result, trace = await service.ask_detailed(question, access)

    assert llm.history, "the model must have been called for the parts that found evidence"
    everything = result.answer + "".join(str(h["prompt"]) for h in llm.history)
    for hidden in ("SECRET_EXEC_BONUS", "SECRET_OTHER_HUB", "SECRET_OTHER_ORG"):
        assert hidden not in everything
    assert all("SECRET_" not in item.text for item in trace.bundle.items)
    assert any("20 days" in item.text for item in trace.bundle.items)
