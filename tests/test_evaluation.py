from app.evaluation import evaluate_retrieval
from app.retrieval import BM25Index


def test_evaluation_computes_hit_and_mrr_metrics():
    chunks = [
        {"source": "rag.md", "chunk_index": 0, "text": "RAG 使用向量检索查找文档。"},
        {"source": "bm25.md", "chunk_index": 0, "text": "BM25 是关键词检索算法。"},
    ]
    questions = [
        {
            "id": "q1",
            "question": "RAG 如何检索文档",
            "category": "factual",
            "answerable": True,
            "expected_sources": ["rag.md"],
            "must_include": ["RAG", "检索"],
            "reference_answer": "RAG 使用检索增强生成。",
        },
        {
            "id": "q2",
            "question": "BM25 是什么算法",
            "category": "factual",
            "answerable": True,
            "expected_sources": ["bm25.md"],
        },
        {
            "id": "q3",
            "question": "公司班车路线是什么",
            "category": "unanswerable",
            "answerable": False,
            "expected_sources": [],
        },
    ]

    report = evaluate_retrieval(BM25Index(chunks), questions, top_k=3)

    assert report["metrics"]["answerable_count"] == 2
    assert report["metrics"]["hit_at_1"] == 1.0
    assert report["metrics"]["hit_at_k"] == 1.0
    assert report["metrics"]["mrr_at_k"] == 1.0
    assert report["metrics"]["unanswerable_count"] == 1
    assert any(detail["id"] == "q3" for detail in report["details"])
    first = report["details"][0]
    assert first["reference_answer"] == "RAG 使用检索增强生成。"
    assert first["must_include"] == ["RAG", "检索"]
    assert first["returned_chunks"]
    assert first["returned_chunks"][0]["source"] == "rag.md"
    assert first["returned_chunks"][0]["text"] == "RAG 使用向量检索查找文档。"
    assert first["returned_chunks"][0]["score"] > 0
