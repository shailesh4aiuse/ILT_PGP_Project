import logging
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, UploadFile

from app.config import Settings, get_settings
from app.core.chunking import split_text
from app.core.guardrails import validate_upload
from app.core.loaders import UnsupportedFileTypeError, load_text
from app.core.schemas import DocumentInfo, DocumentListResponse, UploadResponse
from app.core.vectorstore import add_document_chunks, list_documents

logger = logging.getLogger("app.documents")
router = APIRouter(prefix="/api/documents", tags=["documents"])


@router.post("", response_model=UploadResponse)
async def upload_document(
    file: UploadFile,
    settings: Settings = Depends(get_settings),
) -> UploadResponse:
    contents = await file.read()
    validate_upload(file, len(contents), settings)

    upload_dir = Path(settings.upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)
    safe_name = f"{uuid.uuid4()}_{Path(file.filename).name}"
    dest = upload_dir / safe_name
    dest.write_bytes(contents)

    try:
        text = load_text(dest)
    except UnsupportedFileTypeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001 - surface parsing failures as a 422, log details
        logger.exception("Failed to parse uploaded document %s", file.filename)
        raise HTTPException(status_code=422, detail=f"Could not parse document: {exc}") from exc

    chunks = split_text(text, settings.chunk_size, settings.chunk_overlap)
    if not chunks:
        raise HTTPException(status_code=422, detail="No extractable text content found in document.")

    try:
        doc_id, chunk_count = add_document_chunks(file.filename, chunks)
    except Exception as exc:  # noqa: BLE001 - embedding/vector store failures
        logger.exception("Failed to embed/store document %s", file.filename)
        raise HTTPException(status_code=500, detail=f"Failed to index document: {exc}") from exc

    return UploadResponse(doc_id=doc_id, filename=file.filename, chunk_count=chunk_count)


@router.get("", response_model=DocumentListResponse)
async def get_documents() -> DocumentListResponse:
    docs = list_documents()
    return DocumentListResponse(
        documents=[DocumentInfo(doc_id=d["doc_id"], filename=d["filename"], chunk_count=d["chunk_count"]) for d in docs]
    )
