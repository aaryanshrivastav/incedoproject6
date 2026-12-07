"""Document listing, upload (multipart streaming), and metadata update endpoints."""

import asyncio
import base64
import json
import logging
import shutil
import tempfile
from datetime import datetime
from pathlib import Path, PurePosixPath
from uuid import UUID

from fastapi import APIRouter, Depends, File, Form, Query, Request, UploadFile
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import and_, func, or_, select, tuple_
from sqlalchemy.exc import DataError, IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from kb.api.auth import AuthContext, get_auth_context
from kb.api.deps import HubAccess, get_db_session, hub_access
from kb.api.errors import ApiError, ErrorCode
from kb.api.quotas import enforce_upload_quota
from kb.api.ratelimit import rate_limit
from kb.config import Settings
from kb.db.models import ChunkModel, DocumentModel, HubDocumentModel, HubModel
from kb.db.repositories import DocumentRepository
from kb.domain.models import DocumentScope
from kb.domain.retrieval import AccessContext
from kb.ingestion.pipeline import IngestionPipeline, IngestRequest, IngestStatus
from kb.observability.tracing import RequestTrace, note, set_attrs
from kb.retrieval.filters import eligible_document_conditions

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/v1",
    tags=["documents"],
    dependencies=[Depends(get_auth_context), Depends(rate_limit("default"))],
)


class DocumentItemResponse(BaseModel):
    """Sanitized document metadata returned by listing and PATCH endpoints."""

    id: str
    title: str
    source_name: str
    scope: str
    version: int
    status: str
    restricted: bool
    acl_tags: list[str] | None = None
    chunk_count: int
    # Set for PDFs only; the document is partial when pages_ingested < pages_total.
    pages_total: int | None = None
    pages_ingested: int | None = None
    created_at: datetime
    updated_at: datetime


class DocumentListResponse(BaseModel):
    """Paginated document listing response."""

    items: list[DocumentItemResponse]
    next_cursor: str | None = None


class DocumentUploadResponse(BaseModel):
    """Result summary for synchronous document upload."""

    status: str
    document_id: str | None = None
    version: int
    chunks_created: int
    reason: str | None = None
    pages_total: int | None = None
    pages_ingested: int | None = None


class DocumentPatchRequest(BaseModel):
    """Metadata-only update payload for scope and/or ACL tags."""

    model_config = ConfigDict(extra="forbid")

    scope: DocumentScope | None = None
    acl_tags: list[str] | None = Field(default=None)


def _extract_source_name(source_uri: str) -> str:
    """Extract only the original filename from any stored source_uri."""
    cleaned = source_uri.replace("\\", "/")
    return PurePosixPath(cleaned).name or "document"


def _encode_cursor(created_at: datetime, doc_id: UUID) -> str:
    payload = json.dumps({"created_at": created_at.isoformat(), "id": str(doc_id)})
    return base64.urlsafe_b64encode(payload.encode("utf-8")).decode("ascii")


def _decode_cursor(cursor: str) -> tuple[datetime, UUID]:
    try:
        raw = base64.urlsafe_b64decode(cursor.encode("ascii")).decode("utf-8")
        obj = json.loads(raw)
        return datetime.fromisoformat(str(obj["created_at"])), UUID(str(obj["id"]))
    except Exception as exc:
        raise ApiError(
            code=ErrorCode.validation_error,
            status_code=422,
            message="Invalid pagination cursor.",
        ) from exc


def _sanitize_upload_filename(raw_name: str | None, allowed_exts: set[str]) -> str:
    """Validate and sanitize uploaded filename to basename only."""
    if not raw_name or "\x00" in raw_name:
        raise ApiError(
            code=ErrorCode.validation_error,
            status_code=422,
            message="Invalid or missing filename.",
        )
    basename = PurePosixPath(raw_name.replace("\\", "/")).name.strip()
    if not basename or basename in (".", "..") or len(basename) > 200:
        raise ApiError(
            code=ErrorCode.validation_error,
            status_code=422,
            message="Invalid filename length or path characters.",
        )
    ext = Path(basename).suffix.lstrip(".").lower()
    if ext not in allowed_exts:
        raise ApiError(
            code=ErrorCode.unsupported_media_type,
            status_code=415,
            message="Unsupported file extension.",
        )
    return basename


def _to_doc_response(
    doc: DocumentModel,
    *,
    chunk_count: int,
    include_acl_tags: bool,
) -> DocumentItemResponse:
    return DocumentItemResponse(
        id=str(doc.id),
        title=doc.title,
        source_name=_extract_source_name(doc.source_uri),
        scope=doc.scope,
        version=doc.version,
        status=doc.status,
        restricted=bool(doc.acl_tags),
        acl_tags=list(doc.acl_tags) if include_acl_tags else None,
        chunk_count=chunk_count,
        pages_total=doc.pages_total,
        pages_ingested=doc.pages_ingested,
        created_at=doc.created_at,
        updated_at=doc.updated_at,
    )


@router.get(
    "/hubs/{hub_id}/documents",
    response_model=DocumentListResponse,
    response_model_exclude_none=True,
)
async def list_hub_documents(
    ha: HubAccess = Depends(hub_access(min_role="reader")),  # noqa: B008
    session: AsyncSession = Depends(get_db_session),  # noqa: B008
    status_filter: str = Query("active", alias="status", pattern="^(active|superseded|failed)$"),
    limit: int = Query(25, ge=1, le=100),
    cursor: str | None = Query(None),
) -> DocumentListResponse:
    """List documents eligible under the shared SQL access filter."""
    conditions = eligible_document_conditions(ha.access, status=status_filter)
    stmt = select(DocumentModel).where(*conditions)

    if cursor is not None:
        c_created, c_id = _decode_cursor(cursor)
        stmt = stmt.where(
            tuple_(DocumentModel.created_at, DocumentModel.id) < tuple_(c_created, c_id)
        )

    stmt = stmt.order_by(DocumentModel.created_at.desc(), DocumentModel.id.desc()).limit(limit + 1)
    rows = list((await session.execute(stmt)).scalars().all())

    has_more = len(rows) > limit
    page_rows = rows[:limit]
    next_cursor = (
        _encode_cursor(page_rows[-1].created_at, page_rows[-1].id)
        if has_more and page_rows
        else None
    )

    chunk_counts: dict[UUID, int] = {}
    if page_rows:
        doc_ids = [d.id for d in page_rows]
        cnt_stmt = (
            select(ChunkModel.document_id, func.count(ChunkModel.id))
            .where(ChunkModel.document_id.in_(doc_ids), ChunkModel.is_active.is_(True))
            .group_by(ChunkModel.document_id)
        )
        for did, cnt in (await session.execute(cnt_stmt)).all():
            chunk_counts[UUID(str(did))] = int(cnt)

    include_tags = ha.auth.has_role("editor")
    items = [
        _to_doc_response(
            doc,
            chunk_count=chunk_counts.get(doc.id, 0),
            include_acl_tags=include_tags,
        )
        for doc in page_rows
    ]
    return DocumentListResponse(items=items, next_cursor=next_cursor)


@router.post(
    "/hubs/{hub_id}/documents",
    response_model=DocumentUploadResponse,
    dependencies=[Depends(rate_limit("upload"))],
)
async def upload_hub_document(
    request: Request,
    file: UploadFile = File(...),  # noqa: B008
    scope: DocumentScope = Form(DocumentScope.HUB),  # noqa: B008
    acl_tags: list[str] = Form(default_factory=list),  # noqa: B008
    ha: HubAccess = Depends(hub_access(min_role="editor")),  # noqa: B008
    session: AsyncSession = Depends(get_db_session),  # noqa: B008
) -> JSONResponse:
    """Upload and synchronously ingest a document into a hub (editor+), traced as one request."""
    rt = RequestTrace.start(
        request_id=getattr(request.state, "request_id", ""),
        route=getattr(request.scope.get("route"), "path", "/v1/hubs/{hub_id}/documents"),
        method=request.method,
        hub_id=str(ha.access.hub_id),
        user_id=ha.auth.user_id,
    )
    try:
        response = await _upload_document(request, file, scope, acl_tags, ha, session)
    except BaseException as exc:
        rt.finish(exc=exc)
        raise
    note(outcome="completed")
    rt.finish(status_code=response.status_code)
    return response


async def _upload_document(
    request: Request,
    file: UploadFile,
    scope: DocumentScope,
    acl_tags: list[str],
    ha: HubAccess,
    session: AsyncSession,
) -> JSONResponse:
    """Validate, store to a temp file, ingest, and shape the response."""
    settings: Settings = request.app.state.settings

    if scope == DocumentScope.GLOBAL and not ha.auth.has_role("admin"):
        raise ApiError(
            code=ErrorCode.forbidden,
            status_code=403,
            message="Admin role is required for global scope.",
        )

    normalized_tags = sorted({t.strip() for t in acl_tags if t.strip()})
    if not ha.auth.has_role("admin") and not set(normalized_tags).issubset(ha.auth.user_tags):
        raise ApiError(
            code=ErrorCode.forbidden,
            status_code=403,
            message="ACL tags must be a subset of your own tags.",
        )

    allowed_exts = {
        ext.strip().lower().lstrip(".")
        for ext in settings.ALLOWED_UPLOAD_EXTENSIONS.split(",")
        if ext.strip()
    }
    sanitized_name = _sanitize_upload_filename(file.filename, allowed_exts)

    # Check Content-Length header upfront before streaming
    cl_raw = request.headers.get("content-length")
    if cl_raw is not None:
        try:
            if int(cl_raw) > settings.MAX_UPLOAD_BYTES + 65_536:
                raise ApiError(
                    code=ErrorCode.payload_too_large,
                    status_code=413,
                    message="Upload exceeds maximum allowed size.",
                )
        except ValueError:
            pass

    hub_name = (
        await session.execute(select(HubModel.name).where(HubModel.id == ha.access.hub_id))
    ).scalar_one()

    tmp_dir = Path(tempfile.mkdtemp(prefix="kb_upload_"))
    try:
        dest_path = tmp_dir / sanitized_name
        total_bytes = 0
        with dest_path.open("wb") as out_fh:
            while True:
                chunk_bytes = await file.read(65_536)
                if not chunk_bytes:
                    break
                total_bytes += len(chunk_bytes)
                if total_bytes > settings.MAX_UPLOAD_BYTES:
                    raise ApiError(
                        code=ErrorCode.payload_too_large,
                        status_code=413,
                        message="Upload exceeds maximum allowed size.",
                    )
                out_fh.write(chunk_bytes)

        # Per-org document and byte quotas (D-154), checked before any parsing or embedding.
        upload_source_uri = f"upload://{ha.access.hub_id}/{sanitized_name}"
        await enforce_upload_quota(
            session, settings, ha.auth, source_uri=upload_source_uri, incoming_bytes=total_bytes
        )

        session_factory: async_sessionmaker[AsyncSession] = request.app.state.session_factory
        embedder = request.app.state.embedder
        pipeline = IngestionPipeline(
            embedder=embedder,
            session_factory=session_factory,
            guard_thresholds=(
                settings.CONTEXT_INJECTION_DROP_THRESHOLD,
                settings.CONTEXT_INJECTION_FLAG_THRESHOLD,
            ),
        )
        ingest_req = IngestRequest(
            org_id=ha.access.org_id,
            hub_name=str(hub_name),
            scope=scope,
            acl_tags=normalized_tags,
            source_uri_override=upload_source_uri,
        )

        try:
            result = await asyncio.wait_for(
                pipeline.ingest_file(dest_path, ingest_req),
                timeout=settings.INGEST_TIMEOUT_SECONDS,
            )
        except TimeoutError as exc:
            raise ApiError(
                code=ErrorCode.timeout,
                status_code=504,
                message="Document ingestion timed out.",
            ) from exc
        except DataError as exc:
            raise ApiError(
                code=ErrorCode.unprocessable_document,
                status_code=422,
                message="Document metadata is too long or invalid.",
            ) from exc
        except IntegrityError as exc:
            raise ApiError(
                code=ErrorCode.conflict,
                status_code=409,
                message="Concurrent upload conflict for this document.",
            ) from exc
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    logger.info(
        "Upload ingestion completed filename_len=%d status=%s",
        len(sanitized_name),
        result.status.value,
    )

    if result.status == IngestStatus.FAILED:
        reason = result.reason or "parse_error"
        if reason.startswith("embed_error"):
            raise ApiError(
                code=ErrorCode.upstream_error,
                status_code=502,
                message="Embedding service failed during ingestion.",
            )
        raise ApiError(
            code=ErrorCode.unprocessable_document,
            status_code=422,
            message=f"Document could not be processed: {reason}",
        )

    set_attrs(chunks=result.chunks_created, pages=result.pages_ingested)
    http_status = 201 if result.status in (IngestStatus.CREATED, IngestStatus.UPDATED) else 200
    body = DocumentUploadResponse(
        status=result.status.value,
        document_id=str(result.document_id) if result.document_id else None,
        version=result.version,
        chunks_created=result.chunks_created,
        reason=result.reason,
        pages_total=result.pages_total,
        pages_ingested=result.pages_ingested,
    )
    return JSONResponse(status_code=http_status, content=body.model_dump(mode="json"))


@router.patch(
    "/documents/{document_id}",
    response_model=DocumentItemResponse,
    response_model_exclude_none=True,
)
async def patch_document_metadata(
    document_id: UUID,
    body: DocumentPatchRequest,
    auth: AuthContext = Depends(get_auth_context),  # noqa: B008
    session: AsyncSession = Depends(get_db_session),  # noqa: B008
) -> DocumentItemResponse:
    """Update document scope or ACL tags in place without re-embedding or new version."""
    is_admin = auth.has_role("admin")

    # The route has no hub in its path, so the caller may act through any hub they belong to
    # (an admin: any hub of their org). The document must pass the shared eligibility
    # predicate (I1: org, active, hub/scope, ACL tags) for one of those hubs AND be linked to
    # that hub, so a global document outside the caller's hubs cannot be edited.
    if is_admin:
        hub_ids: frozenset[UUID] = frozenset(
            (await session.execute(select(HubModel.id).where(HubModel.org_id == auth.org_id)))
            .scalars()
            .all()
        )
    else:
        hub_ids = auth.hub_ids
    if not hub_ids:
        raise ApiError(code=ErrorCode.not_found, status_code=404, message="Document not found.")

    per_hub = [
        and_(
            *eligible_document_conditions(
                AccessContext(org_id=auth.org_id, hub_id=hub_id, user_tags=auth.user_tags),
                status="active",
            ),
            select(1)
            .select_from(HubDocumentModel)
            .where(
                HubDocumentModel.hub_id == hub_id,
                HubDocumentModel.document_id == DocumentModel.id,
            )
            .exists(),
        )
        for hub_id in sorted(hub_ids, key=str)
    ]
    stmt = select(DocumentModel).where(DocumentModel.id == document_id, or_(*per_hub))
    doc = (await session.execute(stmt)).scalar_one_or_none()
    if doc is None:
        raise ApiError(code=ErrorCode.not_found, status_code=404, message="Document not found.")

    if not auth.has_role("editor"):
        raise ApiError(
            code=ErrorCode.forbidden,
            status_code=403,
            message="Editor role is required to update document metadata.",
        )

    if body.scope == DocumentScope.GLOBAL and not is_admin:
        raise ApiError(
            code=ErrorCode.forbidden,
            status_code=403,
            message="Admin role is required for global scope.",
        )

    normalized_tags: list[str] | None = None
    if body.acl_tags is not None:
        normalized_tags = sorted({t.strip() for t in body.acl_tags if t.strip()})
        if not is_admin and not set(normalized_tags).issubset(auth.user_tags):
            raise ApiError(
                code=ErrorCode.forbidden,
                status_code=403,
                message="ACL tags must be a subset of your own tags.",
            )

    repo = DocumentRepository(session)
    updated_doc = await repo.update_metadata(
        document_id=doc.id,
        scope=body.scope.value if body.scope is not None else None,
        acl_tags=normalized_tags,
    )
    await session.commit()
    await session.refresh(updated_doc)

    chunk_cnt = (
        await session.execute(
            select(func.count(ChunkModel.id)).where(
                ChunkModel.document_id == updated_doc.id, ChunkModel.is_active.is_(True)
            )
        )
    ).scalar_one()

    return _to_doc_response(
        updated_doc,
        chunk_count=int(chunk_cnt),
        include_acl_tags=True,
    )


@router.delete(
    "/hubs/{hub_id}/documents/{document_id}",
    status_code=204,
    response_class=Response,
)
async def delete_hub_document(
    document_id: UUID,
    ha: HubAccess = Depends(hub_access(min_role="editor")),  # noqa: B008
    session: AsyncSession = Depends(get_db_session),  # noqa: B008
) -> Response:
    """Soft-delete a document: it stops being retrievable and disappears from listings.

    The document must be visible to the caller through the shared SQL access filter (same
    hub, org and ACL tags), otherwise the answer is the usual 404. Global-scope documents
    need the admin role. Rows are kept (see ``DocumentRepository.soft_delete``).
    """
    stmt = select(DocumentModel).where(
        DocumentModel.id == document_id,
        DocumentModel.status.in_(("active", "failed")),
        *eligible_document_conditions(ha.access, status=None),
    )
    doc = (await session.execute(stmt)).scalar_one_or_none()
    if doc is None:
        raise ApiError(code=ErrorCode.not_found, status_code=404, message="Document not found.")

    if doc.scope == DocumentScope.GLOBAL.value and not ha.auth.has_role("admin"):
        raise ApiError(
            code=ErrorCode.forbidden,
            status_code=403,
            message="Admin role is required to delete a global document.",
        )

    await DocumentRepository(session).soft_delete(doc.id)
    await session.commit()
    logger.info("document soft-deleted: id=%s org=%s", doc.id, ha.access.org_id)
    return Response(status_code=204)
