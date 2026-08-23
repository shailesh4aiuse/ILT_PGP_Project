from app.core.chunking import split_text


def test_split_empty_text_returns_no_chunks():
    assert split_text("", chunk_size=100, chunk_overlap=10) == []
    assert split_text("   ", chunk_size=100, chunk_overlap=10) == []


def test_split_short_text_returns_single_chunk():
    chunks = split_text("Hello world.", chunk_size=100, chunk_overlap=10)
    assert len(chunks) == 1
    assert chunks[0].chunk_index == 0
    assert chunks[0].text == "Hello world."


def test_split_long_text_produces_multiple_overlapping_chunks():
    text = ("Sentence number %d. " % i for i in range(200))
    long_text = "".join(text)
    chunks = split_text(long_text, chunk_size=200, chunk_overlap=40)

    assert len(chunks) > 1
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    for chunk in chunks:
        assert len(chunk.text) <= 250
