"""Convert supported enterprise document formats into plain text."""

from pathlib import Path

import pandas as pd
from pypdf import PdfReader


class UnsupportedFileTypeError(ValueError):
    pass


def load_text(file_path: str | Path) -> str:
    path = Path(file_path)
    suffix = path.suffix.lower()

    if suffix == ".pdf":
        return _load_pdf(path)
    if suffix == ".txt":
        return _load_txt(path)
    if suffix == ".csv":
        return _load_csv(path)
    if suffix in (".xlsx", ".xls"):
        return _load_excel(path)

    raise UnsupportedFileTypeError(f"Unsupported file type: {suffix}")


def _load_pdf(path: Path) -> str:
    reader = PdfReader(str(path))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n\n".join(pages).strip()


def _load_txt(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace").strip()


def _load_csv(path: Path) -> str:
    df = pd.read_csv(path)
    return df.to_markdown(index=False)


def _load_excel(path: Path) -> str:
    sheets = pd.read_excel(path, sheet_name=None)
    parts = []
    for sheet_name, df in sheets.items():
        parts.append(f"### Sheet: {sheet_name}\n{df.to_markdown(index=False)}")
    return "\n\n".join(parts)
