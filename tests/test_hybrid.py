import pytest

from app.hybrid import HybridIndex
from app.main import (
    DocumentInput,
    IngestRequest,
    SearchRequest,
    app,
    ingest,
    search,
)
from app.retrieval import BM25Index


def record(source: str, index: int = 0) -> dict:
    return {"source": source, "chunk_index": index, "text": source, "score": 1.0}


class FakeIndex:
    def __init__(self, results: list[dict]):
        self.results = results
        self.calls: list[tuple[str, int]] = []

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        self.calls.append((query, top_k))
        return self.results[:top_k]


def test_rrf_fuses_rankings_and_preserves_metadata():
    bm25 = FakeIndex([record("A"), record("B"), record("C")])
    embedding = FakeIndex([record("C"), record("A"), record("D")])
    index = HybridIndex(bm25, embedding, rrf_k=1, candidate_k=10)

    results = index.search("query", top_k=3)

    assert [item["source"] for item in results] == ["A", "C", "B"]
    assert results[0]["score"] == pytest.approx(1.0 / 2.0 + 1.0 / 3.0)
    assert results[1]["score"] == pytest.approx(1.0 / 4.0 + 1.0 / 2.0)
    assert bm25.calls == [("query", 10)]
    assert embedding.calls == [("query", 10)]


def test_hybrid_search_works_when_one_retriever_is_empty():
    index = HybridIndex(FakeIndex([]), FakeIndex([record("A")]), rrf_k=60)

    results = index.search("query", top_k=2)

    assert [item["source"] for item in results] == ["A"]
    assert results[0]["score"] > 0


def test_hybrid_validation_and_empty_query():
    with pytest.raises(ValueError):
        HybridIndex(FakeIndex([]), FakeIndex([]), rrf_k=0)
    with pytest.raises(ValueError):
        HybridIndex(FakeIndex([]), FakeIndex([]), candidate_k=0)

    index = HybridIndex(FakeIndex([]), FakeIndex([]))
    with pytest.raises(ValueError):
        index.search("query", top_k=0)
    assert index.search("   ") == []


def test_api_ingest_supports_embedding_and_hybrid_modes(monkeypatch):
    class FakeEmbeddingIndex:
        def __init__(self, chunks, *, local_files_only=False):
            self.chunks = chunks

        def search(self, query, top_k=3):
            return [
                {"source": "rag.md", "chunk_index": 0, "text": "向量检索", "score": 0.9}
            ][:top_k]

    monkeypatch.setattr("app.main.EmbeddingIndex", FakeEmbeddingIndex)
    app.state.chunks = []
    app.state.index = BM25Index([])
    app.state.retriever = "bm25"

    response = ingest(
        IngestRequest(
            documents=[
                DocumentInput(source="rag.md", text="RAG 使用向量检索查找文档。"),
                DocumentInput(source="python.md", text="Python 是编程语言。"),
            ],
            chunk_size=100,
            retriever="hybrid",
        )
    )
    result = search(SearchRequest(query="向量检索", top_k=3))

    assert response.retriever == "hybrid"
    assert result.retriever == "hybrid"
    assert isinstance(app.state.index, HybridIndex)
    assert result.results[0].source == "rag.md"

    app.state.chunks = []
    app.state.index = BM25Index([])
    app.state.retriever = "bm25"
