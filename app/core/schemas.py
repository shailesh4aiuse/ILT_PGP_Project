from pydantic import BaseModel, Field


class DocumentInfo(BaseModel):
    doc_id: str
    filename: str
    chunk_count: int


class UploadResponse(BaseModel):
    doc_id: str
    filename: str
    chunk_count: int
    message: str = "Document ingested successfully."


class DocumentListResponse(BaseModel):
    documents: list[DocumentInfo]


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1)
    doc_id: str | None = None


class SourceChunk(BaseModel):
    filename: str
    chunk_index: int
    snippet: str
    score: float


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceChunk]
    grounded: bool


class ErrorResponse(BaseModel):
    error: str
    detail: str
