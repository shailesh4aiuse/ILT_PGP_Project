from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    openai_api_key: str = ""
    chat_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"

    chroma_persist_dir: str = "./chroma_data"
    chroma_collection: str = "enterprise_docs"
    upload_dir: str = "./data/uploads"

    chunk_size: int = 1000
    chunk_overlap: int = 150
    retrieval_top_k: int = 4
    similarity_score_threshold: float = 0.3

    max_upload_mb: int = 20
    max_question_chars: int = 2000

    allowed_extensions: tuple[str, ...] = (".pdf", ".txt", ".csv", ".xlsx", ".xls")


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    Path(settings.chroma_persist_dir).mkdir(parents=True, exist_ok=True)
    Path(settings.upload_dir).mkdir(parents=True, exist_ok=True)
    return settings
