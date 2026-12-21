import pytest

from app.documents import load_document, load_documents


def test_load_txt_document(tmp_path):
    path = tmp_path / "note.txt"
    path.write_text("hello agent-kb", encoding="utf-8")

    assert load_document(path) == {"source": "note.txt", "text": "hello agent-kb"}


def test_load_markdown_document_strips_utf8_bom(tmp_path):
    path = tmp_path / "guide.md"
    path.write_text("\ufeff# 标题\n正文", encoding="utf-8")

    document = load_document(path)

    assert document["source"] == "guide.md"
    assert document["text"] == "# 标题\n正文"


def test_load_document_rejects_unsupported_suffix(tmp_path):
    path = tmp_path / "data.pdf"
    path.write_bytes(b"not really a pdf")

    with pytest.raises(ValueError, match="unsupported file type"):
        load_document(path)


def test_load_document_rejects_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_document(tmp_path / "missing.txt")


def test_load_documents_recursively_filters_and_sorts(tmp_path):
    (tmp_path / "b.md").write_text("B", encoding="utf-8")
    (tmp_path / "a.txt").write_text("A", encoding="utf-8")
    (tmp_path / "image.png").write_bytes(b"ignored")
    (tmp_path / "ignore.pdf").write_bytes(b"ignored")

    nested = tmp_path / "sub"
    nested.mkdir()
    (nested / "c.md").write_text("C", encoding="utf-8")

    documents = load_documents(tmp_path)

    assert documents == [
        {"source": "a.txt", "text": "A"},
        {"source": "b.md", "text": "B"},
        {"source": "sub/c.md", "text": "C"},
    ]


def test_load_documents_rejects_missing_root(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_documents(tmp_path / "missing")


def test_load_documents_rejects_file_as_root(tmp_path):
    path = tmp_path / "note.txt"
    path.write_text("hello", encoding="utf-8")

    with pytest.raises(NotADirectoryError):
        load_documents(path)
