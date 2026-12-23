import pytest

from app.embedding_retrieval import EmbeddingIndex


def fake_embedder(texts: list[str]):
    vectors = []
    for text in texts:
        if "检索" in text:
            vectors.append([1.0, 0.0])
        elif "烹饪" in text:
            vectors.append([0.0, 1.0])
        else:
            vectors.append([0.5, 0.5])
    return vectors


CHUNKS = [
    {"source": "rag.md", "chunk_index": 0, "text": "向量检索查找文档"},
    {"source": "food.md", "chunk_index": 0, "text": "烹饪需要食材"},
]


def test_embedding_search_ranks_by_cosine_similarity():
    index = EmbeddingIndex(CHUNKS, embedder=fake_embedder)

    results = index.search("检索资料", top_k=2)

    assert results[0]["source"] == "rag.md"
    assert results[0]["score"] == pytest.approx(1.0)
    assert results[1]["source"] == "food.md"
    assert results[1]["score"] == pytest.approx(0.0)


def test_embedding_search_returns_metadata_and_respects_top_k():
    index = EmbeddingIndex(CHUNKS, embedder=fake_embedder)

    results = index.search("检索资料", top_k=1)

    assert len(results) == 1
    assert results[0]["chunk_index"] == 0
    assert "text" in results[0]
    assert "score" in results[0]


def test_embedding_search_handles_empty_query_and_empty_index():
    index = EmbeddingIndex(CHUNKS, embedder=fake_embedder)

    assert index.search("   ") == []
    assert EmbeddingIndex([]).search("检索") == []


def test_embedding_search_rejects_invalid_top_k():
    index = EmbeddingIndex(CHUNKS, embedder=fake_embedder)

    with pytest.raises(ValueError):
        index.search("检索", top_k=0)
