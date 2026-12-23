"""Evaluation helpers for retrieval experiments."""

from typing import Any, Protocol


class SearchIndex(Protocol):
    def search(self, query: str, top_k: int = 3) -> list[dict[str, Any]]: ...


def evaluate_retrieval(
    index: SearchIndex,
    questions: list[dict[str, Any]],
    *,
    top_k: int = 3,
) -> dict[str, Any]:
    """Evaluate a retriever against a fixed question set.

    A retrieval hit occurs when any result in the top-k list comes from an
    expected source. For unanswerable questions, we record whether the
    retriever still returned any chunk (a false positive at the retrieval
    stage).
    """
    if top_k <= 0:
        raise ValueError("top_k must be greater than 0")

    answerable = [question for question in questions if question["answerable"]]
    unanswerable = [question for question in questions if not question["answerable"]]

    hit_at_1 = 0
    hit_at_k = 0
    reciprocal_rank_sum = 0.0
    details: list[dict[str, Any]] = []

    def serialize_result(result: dict[str, Any]) -> dict[str, Any]:
        return {
            "source": result["source"],
            "chunk_index": result["chunk_index"],
            "text": result["text"],
            "score": result["score"],
        }

    for question in answerable:
        results = index.search(question["question"], top_k=top_k)
        sources = [result["source"] for result in results]
        expected = set(question["expected_sources"])
        rank = next(
            (position for position, source in enumerate(sources, start=1) if source in expected),
            None,
        )

        if rank == 1:
            hit_at_1 += 1
        if rank is not None:
            hit_at_k += 1
            reciprocal_rank_sum += 1.0 / rank

        details.append(
            {
                "id": question["id"],
                "category": question["category"],
                "question": question["question"],
                "answerable": True,
                "expected_sources": question["expected_sources"],
                "must_include": question.get("must_include", []),
                "reference_answer": question.get("reference_answer", ""),
                "rank": rank,
                "returned_sources": sources,
                "returned_scores": [result["score"] for result in results],
                "returned_chunks": [serialize_result(result) for result in results],
            }
        )

    for question in unanswerable:
        results = index.search(question["question"], top_k=top_k)
        details.append(
            {
                "id": question["id"],
                "category": question["category"],
                "question": question["question"],
                "answerable": False,
                "expected_sources": [],
                "must_include": question.get("must_include", []),
                "reference_answer": question.get("reference_answer", ""),
                "returned_sources": [result["source"] for result in results],
                "returned_scores": [result["score"] for result in results],
                "returned_chunks": [serialize_result(result) for result in results],
                "returned_any": bool(results),
            }
        )

    answerable_count = len(answerable)
    metrics = {
        "answerable_count": answerable_count,
        "hit_at_1": hit_at_1 / answerable_count if answerable_count else 0.0,
        "hit_at_k": hit_at_k / answerable_count if answerable_count else 0.0,
        "mrr_at_k": reciprocal_rank_sum / answerable_count if answerable_count else 0.0,
        "unanswerable_count": len(unanswerable),
        "unanswerable_returned_any": sum(
            1 for detail in details if not detail["answerable"] and detail["returned_any"]
        ),
    }

    return {"metrics": metrics, "details": details}
