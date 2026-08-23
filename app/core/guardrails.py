"""Input validation and lightweight safety checks shared across API routes."""

import logging
import re
from pathlib import Path

from fastapi import HTTPException, UploadFile

from app.config import Settings

logger = logging.getLogger("app.guardrails")

_INJECTION_PATTERNS = [
    re.compile(r"ignore (all |any |the )*(previous |prior )*instructions", re.IGNORECASE),
    re.compile(r"disregard (your|the) (system|previous) prompt", re.IGNORECASE),
    re.compile(r"you are now (in )?(developer|dan|jailbreak) mode", re.IGNORECASE),
    re.compile(r"reveal (your|the) system prompt", re.IGNORECASE),
]


def validate_upload(file: UploadFile, size_bytes: int, settings: Settings) -> None:
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in settings.allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{suffix}'. Allowed: {', '.join(settings.allowed_extensions)}",
        )

    max_bytes = settings.max_upload_mb * 1024 * 1024
    if size_bytes > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds the {settings.max_upload_mb}MB upload limit.",
        )

    if size_bytes == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")


def validate_question(question: str, settings: Settings) -> str:
    question = question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="Question must not be empty.")
    if len(question) > settings.max_question_chars:
        raise HTTPException(
            status_code=422,
            detail=f"Question exceeds the {settings.max_question_chars} character limit.",
        )

    for pattern in _INJECTION_PATTERNS:
        if pattern.search(question):
            logger.warning("Blocked a question matching a prompt-injection heuristic.")
            raise HTTPException(
                status_code=400,
                detail="Question was rejected by safety filtering.",
            )

    return question
