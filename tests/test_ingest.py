from app.ingest import chunk_documents, ingest_directory


def test_chunk_documents_adds_metadata_and_resets_index_per_source():
    documents = [
        {"source": "notes/a.md", "text": "abcdefghijklmnopqrstuvwxyz"},
        {"source": "notes/b.txt", "text": "short text"},
    ]

    chunks = chunk_documents(documents, chunk_size=10, overlap=2)

    assert chunks == [
        {"source": "notes/a.md", "chunk_index": 0, "text": "abcdefghij"},
        {"source": "notes/a.md", "chunk_index": 1, "text": "ijklmnopqr"},
        {"source": "notes/a.md", "chunk_index": 2, "text": "qrstuvwxyz"},
        {"source": "notes/b.txt", "chunk_index": 0, "text": "short text"},
    ]


def test_empty_document_produces_no_chunks():
    documents = [
        {"source": "empty.md", "text": ""},
        {"source": "spaces.txt", "text": "   \n\t"},
    ]

    assert chunk_documents(documents) == []


def test_ingest_directory_runs_load_split_and_metadata_together(tmp_path):
    (tmp_path / "a.md").write_text("abcdefghijklmnopqrst", encoding="utf-8")
    (tmp_path / "b.txt").write_text("hello", encoding="utf-8")
    (tmp_path / "ignored.pdf").write_bytes(b"ignored")

    chunks = ingest_directory(tmp_path, chunk_size=10, overlap=2)

    assert chunks == [
        {"source": "a.md", "chunk_index": 0, "text": "abcdefghij"},
        {"source": "a.md", "chunk_index": 1, "text": "ijklmnopqr"},
        {"source": "a.md", "chunk_index": 2, "text": "qrst"},
        {"source": "b.txt", "chunk_index": 0, "text": "hello"},
    ]
