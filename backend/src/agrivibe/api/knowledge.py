from typing import Annotated

from fastapi import APIRouter, Depends, Form, HTTPException, Request, UploadFile, status

from agrivibe.config import Settings
from agrivibe.db.vectorstore import Category
from agrivibe.dependencies import get_auth_store, get_current_session, get_knowledge_service, get_settings
from agrivibe.models.knowledge import IndexResponse, SearchRequest, SearchResponse
from agrivibe.service.knowledge import KnowledgeService

router = APIRouter(tags=["knowledge"])

Service = Annotated[KnowledgeService, Depends(get_knowledge_service)]


async def _require_session_if_enabled(
    http_request: Request,
    settings: Annotated[Settings, Depends(get_settings)],
) -> None:
    if settings.auth_enabled:
        auth_store = get_auth_store(http_request)
        await get_current_session(http_request, settings, auth_store)


async def _require_document_upload_allowed(
    http_request: Request,
    settings: Annotated[Settings, Depends(get_settings)],
) -> None:
    if settings.auth_enabled:
        auth_store = get_auth_store(http_request)
        await get_current_session(http_request, settings, auth_store)
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Document uploads are disabled when authentication is enabled.",
        )


@router.post("/documents", status_code=201)
def index_document(
    file: UploadFile,
    category: Annotated[Category, Form()],
    service: Service,
    _auth: Annotated[None, Depends(_require_document_upload_allowed)],
) -> IndexResponse:
    """Upload a PDF. It is split into chunks, embedded, and stored in Pinecone."""
    filename = file.filename or ""
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=415, detail="Only PDF files can be indexed.")
    try:
        return service.index_pdf(filename, file.file.read(), category)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@router.post("/search")
def search(
    request: SearchRequest,
    service: Service,
    _auth: Annotated[None, Depends(_require_session_if_enabled)],
) -> SearchResponse:
    """Vector search, then rerank. No chat model involved. Useful for checking what retrieval returns."""
    return service.search(request.query, request.k, request.category, request.rerank)
