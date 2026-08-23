"""Split raw document text into overlapping chunks suitable for embedding."""

from dataclasses import dataclass

from langchain_text_splitters import RecursiveCharacterTextSplitter


@dataclass
class Chunk:
    text: str
    chunk_index: int


def split_text(text: str, chunk_size: int, chunk_overlap: int) -> list[Chunk]:
    if not text or not text.strip():
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    pieces = splitter.split_text(text)
    return [Chunk(text=piece, chunk_index=i) for i, piece in enumerate(pieces)]
