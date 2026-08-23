"""Chroma-backed vector store: embed and persist chunks, run similarity search."""

import uuid
from dataclasses import dataclass
from functools import lru_cache

from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

from app.config import get_settings
from app.core.chunking import Chunk


@dataclass
class SearchResult:
    text: str
    filename: str
    doc_id: str
    chunk_index: int
    score: float


@lru_cache
def get_vectorstore() -> Chroma:
    settings = get_settings()
    embeddings = OpenAIEmbeddings(
        model=settings.embedding_model,
        api_key=settings.openai_api_key or "unset",
    )
    return Chroma(
        collection_name=settings.chroma_collection,
        embedding_function=embeddings,
        persist_directory=settings.chroma_persist_dir,
    )


def add_document_chunks(filename: str, chunks: list[Chunk]) -> tuple[str, int]:
    if not chunks:
        return "", 0

    doc_id = str(uuid.uuid4())
    store = get_vectorstore()

    ids = [f"{doc_id}::{chunk.chunk_index}" for chunk in chunks]
    texts = [chunk.text for chunk in chunks]
    metadatas = [
        {"doc_id": doc_id, "filename": filename, "chunk_index": chunk.chunk_index}
        for chunk in chunks
    ]

    store.add_texts(texts=texts, metadatas=metadatas, ids=ids)
    return doc_id, len(chunks)


def list_documents() -> list[dict]:
    store = get_vectorstore()
    raw = store.get(include=["metadatas"])
    metadatas = raw.get("metadatas") or []

    docs: dict[str, dict] = {}
    for meta in metadatas:
        doc_id = meta.get("doc_id")
        if not doc_id:
            continue
        entry = docs.setdefault(doc_id, {"doc_id": doc_id, "filename": meta.get("filename"), "chunk_count": 0})
        entry["chunk_count"] += 1
    return list(docs.values())


def similarity_search(query: str, top_k: int, doc_id: str | None = None) -> list[SearchResult]:
    store = get_vectorstore()
    filter_ = {"doc_id": doc_id} if doc_id else None
    results = store.similarity_search_with_relevance_scores(query, k=top_k, filter=filter_)

    return [
        SearchResult(
            text=doc.page_content,
            filename=doc.metadata.get("filename", "unknown"),
            doc_id=doc.metadata.get("doc_id", ""),
            chunk_index=doc.metadata.get("chunk_index", -1),
            score=score,
        )
        for doc, score in results
    ]


def reset_cache() -> None:
    """Test-only helper to drop the cached store between test cases."""
    get_vectorstore.cache_clear()
