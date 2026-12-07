"""Online quality sampling: judge a small share of live answers off the request path (D-136).

A sampled, answered request is queued after its turn is stored. A background worker reloads the
stored answer and the text of the chunks the model saw from the database, asks the judge for a
faithfulness score and stores the score. Only scores, statuses and IDs are stored: never the
question, the answer or any chunk text (D-131). The worker never raises into a request: a full
queue drops the job and counts it, a slow or failing judge is stored as ``judge_failure``.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
from dataclasses import dataclass
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from kb.db.models import ChunkModel, MessageModel, OnlineEvalScoreModel
from kb.domain.answers import AnswerResult
from kb.domain.protocols import LLMProtocol
from kb.evaluation.metrics.judge import NativeJudgeEvaluator
from kb.llm.client import LLMClient
from kb.observability import metrics as obs_metrics

logger = logging.getLogger("kb.observability.online_eval")

METRIC_FAITHFULNESS = "faithfulness"
_BUCKETS = 1_000_000


def sampled(request_id: str, rate: float) -> bool:
    """Deterministic sampling: the same request ID always gives the same answer.

    Inputs: a request ID and a rate in [0, 1]. A rate of 0 never samples and 1 always does.
    """
    if rate <= 0.0:
        return False
    if rate >= 1.0:
        return True
    digest = hashlib.sha256(request_id.encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:8], "big") % _BUCKETS
    return bucket < rate * _BUCKETS


@dataclass(frozen=True)
class EvalJob:
    """What the worker needs to find the stored answer again: IDs only."""

    request_id: str
    message_id: UUID
    hub_id: UUID
    prompt_version: str | None


def eligible(result: AnswerResult) -> bool:
    """Only answered, cited, unblocked responses are judged."""
    if result.refusal or not result.citations:
        return False
    return result.guardrail.action.value != "blocked"


class OnlineEvaluator:
    """Bounded queue plus one background worker that scores sampled live answers."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        judge: LLMProtocol | None,
        *,
        rate: float,
        queue_max: int,
        timeout_seconds: float,
    ) -> None:
        self._session_factory = session_factory
        self._rate = rate
        self._timeout = timeout_seconds
        self._queue: asyncio.Queue[EvalJob] = asyncio.Queue(maxsize=max(1, queue_max))
        self._task: asyncio.Task[None] | None = None
        self._evaluator: NativeJudgeEvaluator | None = None
        self._client: LLMClient | None = None
        self.dropped = 0
        if rate <= 0.0:
            return
        if judge is None:
            logger.warning(
                "online evaluation disabled: sample rate is %.2f but no judge is configured",
                rate,
            )
            return
        self._client = LLMClient(judge)
        self._evaluator = NativeJudgeEvaluator(self._client)

    @property
    def enabled(self) -> bool:
        """True when sampling is on and a judge exists."""
        return self._evaluator is not None and self._rate > 0.0

    def maybe_enqueue(
        self, request_id: str | None, message_id: UUID, hub_id: UUID, result: AnswerResult
    ) -> bool:
        """Queue a job for a sampled, eligible answer. Never blocks, never raises."""
        try:
            if not self.enabled or not request_id or not eligible(result):
                return False
            if not sampled(request_id, self._rate):
                return False
            job = EvalJob(request_id, message_id, hub_id, result.prompt_version)
            try:
                self._queue.put_nowait(job)
            except asyncio.QueueFull:
                self.dropped += 1
                obs_metrics.online_eval_dropped()
                return False
            return True
        except Exception as exc:
            logger.warning("online evaluation enqueue failed: %s", type(exc).__name__)
            return False

    def start(self) -> None:
        """Start the worker task (needs a running loop). No-op when disabled."""
        if self.enabled and self._task is None:
            self._task = asyncio.get_running_loop().create_task(self._run())

    async def stop(self, timeout: float = 5.0) -> None:
        """Let queued jobs finish for up to ``timeout`` seconds, then cancel the worker."""
        task = self._task
        if task is None:
            return
        try:
            await asyncio.wait_for(self._queue.join(), timeout=timeout)
        except TimeoutError:
            logger.warning("online evaluation shutdown: %d jobs abandoned", self._queue.qsize())
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        self._task = None

    async def _run(self) -> None:
        while True:
            job = await self._queue.get()
            try:
                await self._process(job)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("online evaluation job failed: %s", type(exc).__name__)
            finally:
                self._queue.task_done()

    async def _load(self, job: EvalJob) -> tuple[str, list[str]] | None:
        """The stored answer and the texts of the chunks it was generated from."""
        async with self._session_factory() as session:
            msg = await session.get(MessageModel, job.message_id)
            if msg is None:
                return None
            raw = msg.meta.get("context_chunk_ids") if isinstance(msg.meta, dict) else None
            ids = [UUID(str(x)) for x in raw] if isinstance(raw, list) else []
            if not ids:
                return None
            rows = (
                await session.execute(
                    select(ChunkModel.id, ChunkModel.text).where(ChunkModel.id.in_(ids))
                )
            ).all()
            by_id = {r[0]: r[1] for r in rows}
            return msg.content, [by_id[i] for i in ids if i in by_id]

    async def _process(self, job: EvalJob) -> None:
        assert self._evaluator is not None and self._client is not None
        loaded = await self._load(job)
        score: float | None = None
        if loaded is None or not loaded[1]:
            status = "skipped"
        else:
            answer, chunks = loaded
            try:
                res = await asyncio.wait_for(
                    self._evaluator.score_faithfulness(answer, chunks), timeout=self._timeout
                )
            except TimeoutError:
                status = "judge_failure"
            else:
                if res.failed:
                    status = "judge_failure"
                elif res.score is None:
                    status = "skipped"
                else:
                    status, score = "ok", res.score
        await self._store(job, status, score)
        obs_metrics.online_eval_result(job.prompt_version, status, score)

    async def _store(self, job: EvalJob, status: str, score: float | None) -> None:
        assert self._evaluator is not None and self._client is not None
        stmt = (
            pg_insert(OnlineEvalScoreModel)
            .values(
                request_id=job.request_id,
                message_id=job.message_id,
                hub_id=job.hub_id,
                metric=METRIC_FAITHFULNESS,
                score=score,
                status=status,
                judge_model=self._client.model_name,
                judge_prompt_version=self._evaluator.prompt_versions.get("judge_faithfulness"),
                prompt_version=job.prompt_version,
            )
            .on_conflict_do_nothing(constraint="uq_online_eval_scores_request_metric")
        )
        async with self._session_factory() as session:
            await session.execute(stmt)
            await session.commit()
