import logging

from fastapi import APIRouter, Depends, HTTPException, Request
from slowapi import Limiter
from slowapi.util import get_remote_address

from app.config import Settings, get_settings
from app.core.agent import agent_answer_question
from app.core.guardrails import validate_question
from app.core.rag_chain import answer_question
from app.core.schemas import AskRequest, AskResponse

logger = logging.getLogger("app.chat")
router = APIRouter(prefix="/api", tags=["chat"])
limiter = Limiter(key_func=get_remote_address)


@router.post("/ask", response_model=AskResponse)
@limiter.limit("20/minute")
async def ask(
    request: Request,
    body: AskRequest,
    settings: Settings = Depends(get_settings),
) -> AskResponse:
    question = validate_question(body.question, settings)
    try:
        return answer_question(question, doc_id=body.doc_id)
    except Exception as exc:  # noqa: BLE001 - LLM/retrieval failures surfaced as 500
        logger.exception("RAG pipeline failed")
        raise HTTPException(status_code=500, detail=f"Failed to generate an answer: {exc}") from exc


@router.post("/agent/ask", response_model=AskResponse)
@limiter.limit("20/minute")
async def agent_ask(
    request: Request,
    body: AskRequest,
    settings: Settings = Depends(get_settings),
) -> AskResponse:
    question = validate_question(body.question, settings)
    try:
        return agent_answer_question(question)
    except Exception as exc:  # noqa: BLE001 - agent/tool failures surfaced as 500
        logger.exception("Agent pipeline failed")
        raise HTTPException(status_code=500, detail=f"Agent failed to generate an answer: {exc}") from exc
