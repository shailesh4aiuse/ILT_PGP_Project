import pandas as pd
import pytest

from app.core.loaders import UnsupportedFileTypeError, load_text


def test_load_txt(tmp_path):
    p = tmp_path / "note.txt"
    p.write_text("hello there\nsecond line", encoding="utf-8")
    assert load_text(p) == "hello there\nsecond line"


def test_load_csv(tmp_path):
    p = tmp_path / "data.csv"
    pd.DataFrame({"a": [1, 2], "b": ["x", "y"]}).to_csv(p, index=False)
    text = load_text(p)
    assert "a" in text and "b" in text and "x" in text


def test_load_excel(tmp_path):
    p = tmp_path / "data.xlsx"
    pd.DataFrame({"col": [1, 2, 3]}).to_excel(p, index=False)
    text = load_text(p)
    assert "col" in text


def test_unsupported_extension_raises(tmp_path):
    p = tmp_path / "file.docx"
    p.write_text("irrelevant", encoding="utf-8")
    with pytest.raises(UnsupportedFileTypeError):
        load_text(p)
