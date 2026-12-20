import pytest

from app.chunking import split_text


def test_empty_string_returns_empty_list():
    assert split_text("") == []


def test_whitespace_only_returns_empty_list():
    assert split_text(" \n\t  ") == []


def test_short_text_is_returned_as_single_chunk():
    text = "short text"
    assert split_text(text, chunk_size=50, overlap=5) == [text]


def test_long_text_is_split_with_overlap():
    text = "abcdefghijklmnopqrstuvwxyz"
    chunks = split_text(text, chunk_size=10, overlap=2)

    assert chunks == ["abcdefghij", "ijklmnopqr", "qrstuvwxyz"]


def test_adjacent_chunks_share_exact_overlap_and_cover_text():
    text = "abcdefghijklmnopqrstuvwxyz01234"
    chunks = split_text(text, chunk_size=10, overlap=3)

    assert all(0 < len(chunk) <= 10 for chunk in chunks)
    assert all(
        chunks[i][-3:] == chunks[i + 1][:3]
        for i in range(len(chunks) - 1)
    )
    assert chunks[0].startswith(text[0])
    assert chunks[-1].endswith(text[-1])


@pytest.mark.parametrize(
    ("chunk_size", "overlap"),
    [(0, 0), (-1, 0), (10, -1), (10, 10), (10, 11)],
)
def test_invalid_parameters_raise_value_error(chunk_size, overlap):
    with pytest.raises(ValueError):
        split_text("abc", chunk_size=chunk_size, overlap=overlap)
