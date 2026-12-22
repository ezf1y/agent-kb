import pytest

from app.retrieval import BM25Index, tokenize


CHUNKS = [
    {
        "source": "python.md",
        "chunk_index": 0,
        "text": "Python 是一种常用的编程语言，FastAPI 是 Python Web 框架。",
    },
    {
        "source": "rag.md",
        "chunk_index": 0,
        "text": "RAG 使用向量检索查找相关文档，再把上下文交给大模型。",
    },
    {
        "source": "vector.md",
        "chunk_index": 0,
        "text": "向量数据库用于存储向量并执行相似度检索。",
    },
]


def test_tokenize_handles_english_numbers_and_chinese_bigrams():
    assert tokenize("RAG 检索增强 2026") == [
        "rag",
        "检索",
        "索增",
        "增强",
        "2026",
    ]


def test_search_ranks_most_relevant_chunk_first():
    index = BM25Index(CHUNKS)

    results = index.search("RAG 如何做向量检索", top_k=2)

    assert results
    assert results[0]["source"] == "rag.md"
    assert results[0]["score"] > 0


def test_search_returns_metadata_and_respects_top_k():
    index = BM25Index(CHUNKS)

    results = index.search("Python", top_k=1)

    assert len(results) == 1
    assert results[0]["source"] == "python.md"
    assert results[0]["chunk_index"] == 0
    assert "text" in results[0]
    assert results[0]["score"] > 0


def test_search_returns_empty_for_empty_or_unmatched_query():
    index = BM25Index(CHUNKS)

    assert index.search("") == []
    assert index.search("完全不存在的词语") == []
    assert BM25Index([]).search("Python") == []


def test_search_rejects_non_positive_top_k():
    index = BM25Index(CHUNKS)

    with pytest.raises(ValueError):
        index.search("Python", top_k=0)


@pytest.mark.parametrize("kwargs", [{"k1": 0}, {"k1": -1}, {"b": -0.1}, {"b": 1.1}])
def test_invalid_bm25_parameters_raise_value_error(kwargs):
    with pytest.raises(ValueError):
        BM25Index(CHUNKS, **kwargs)
