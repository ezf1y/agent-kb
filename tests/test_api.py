import pytest
from fastapi import HTTPException

from app.main import (
    DocumentInput,
    IngestRequest,
    SearchRequest,
    app,
    health,
    ingest,
    root,
    search,
)
from app.retrieval import BM25Index


@pytest.fixture(autouse=True)
def reset_index():
    app.state.chunks = []
    app.state.index = BM25Index([])
    yield
    app.state.chunks = []
    app.state.index = BM25Index([])


def test_root_and_health():
    assert root()["service"] == "agent-kb"
    assert health() == {"status": "ok", "service": "agent-kb"}


def test_search_before_ingest_returns_empty_results():
    response = search(SearchRequest(query="RAG"))

    assert response.query == "RAG"
    assert response.results == []


def test_ingest_then_search_returns_ranked_sources():
    request = IngestRequest(
        documents=[
            DocumentInput(
                source="python.md",
                text="Python 是一种常用的编程语言，FastAPI 是 Python Web 框架。",
            ),
            DocumentInput(
                source="rag.md",
                text="RAG 使用向量检索查找相关文档，再把上下文交给大模型。",
            ),
            DocumentInput(
                source="vector.md",
                text="向量数据库用于存储向量并执行相似度检索。",
            ),
        ],
        chunk_size=100,
        overlap=10,
    )

    ingested = ingest(request)
    response = search(SearchRequest(query="RAG 如何做向量检索", top_k=2))

    assert ingested.document_count == 3
    assert ingested.chunk_count == 3
    assert len(response.results) == 2
    assert response.results[0].source == "rag.md"
    assert response.results[0].score > 0


def test_ingest_replaces_previous_index():
    ingest(
        IngestRequest(
            documents=[DocumentInput(source="old.md", text="old content")]
        )
    )
    ingest(
        IngestRequest(
            documents=[DocumentInput(source="new.md", text="new content")]
        )
    )

    response = search(SearchRequest(query="old"))

    assert response.results == []


def test_ingest_rejects_overlap_not_smaller_than_chunk_size():
    request = IngestRequest(
        documents=[DocumentInput(source="a.md", text="some text")],
        chunk_size=10,
        overlap=10,
    )

    with pytest.raises(HTTPException) as exc_info:
        ingest(request)

    assert exc_info.value.status_code == 400
