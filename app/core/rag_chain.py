"""Retrieval-Augmented Generation: retrieve relevant chunks, ground the LLM answer in them."""

from langchain_openai import ChatOpenAI

from app.config import get_settings
from app.core.schemas import AskResponse, SourceChunk
from app.core.vectorstore import similarity_search

_SYSTEM_PROMPT = """You are an enterprise document assistant. Answer the user's question \
using ONLY the context excerpts provided below. If the context does not contain enough \
information to answer, say clearly that you don't have enough information — never invent facts.

Always cite which source file(s) you used.

Context excerpts:
{context}
"""

_NO_CONTEXT_ANSWER = (
    "I don't have enough information in the ingested documents to answer that question."
)


def _build_context(chunks) -> str:
    parts = []
    for i, chunk in enumerate(chunks, start=1):
        parts.append(f"[{i}] (source: {chunk.filename}, chunk {chunk.chunk_index})\n{chunk.text}")
    return "\n\n".join(parts)


def answer_question(question: str, doc_id: str | None = None) -> AskResponse:
    settings = get_settings()
    results = similarity_search(question, top_k=settings.retrieval_top_k, doc_id=doc_id)

    sources = [
        SourceChunk(
            filename=r.filename,
            chunk_index=r.chunk_index,
            snippet=r.text[:300],
            score=round(r.score, 4),
        )
        for r in results
    ]

    best_score = max((r.score for r in results), default=0.0)
    if not results or best_score < settings.similarity_score_threshold:
        return AskResponse(answer=_NO_CONTEXT_ANSWER, sources=sources, grounded=False)

    llm = ChatOpenAI(model=settings.chat_model, api_key=settings.openai_api_key, temperature=0)
    system = _SYSTEM_PROMPT.format(context=_build_context(results))
    response = llm.invoke([("system", system), ("human", question)])

    return AskResponse(answer=response.content, sources=sources, grounded=True)
