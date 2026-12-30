"""Reciprocal Rank Fusion for combining lexical and semantic retrieval."""

from collections import defaultdict
from typing import Any, Protocol


class SearchIndex(Protocol):
    def search(self, query: str, top_k: int = 3) -> list[dict[str, Any]]: ...


class HybridIndex:
    """Combine BM25 and embedding rankings with Reciprocal Rank Fusion."""

    def __init__(
        self,
        bm25_index: SearchIndex,
        embedding_index: SearchIndex,
        *,
        rrf_k: int = 60,
        candidate_k: int = 10,
    ) -> None:
        if rrf_k <= 0:
            raise ValueError("rrf_k must be greater than 0")
        if candidate_k <= 0:
            raise ValueError("candidate_k must be greater than 0")
        self.bm25_index = bm25_index
        self.embedding_index = embedding_index
        self.rrf_k = rrf_k
        self.candidate_k = candidate_k

    def search(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        if top_k <= 0:
            raise ValueError("top_k must be greater than 0")
        if not query.strip():
            return []

        candidate_count = max(top_k, self.candidate_k)
        bm25_results = self.bm25_index.search(query, top_k=candidate_count)
        embedding_results = self.embedding_index.search(query, top_k=candidate_count)

        fused_scores: dict[tuple[str, int], float] = defaultdict(float)
        records: dict[tuple[str, int], dict[str, Any]] = {}
        first_seen: dict[tuple[str, int], int] = {}

        for retriever_results in (bm25_results, embedding_results):
            for rank, result in enumerate(retriever_results, start=1):
                key = (str(result["source"]), int(result["chunk_index"]))
                if key not in first_seen:
                    first_seen[key] = len(first_seen)
                    records[key] = dict(result)
                fused_scores[key] += 1.0 / (self.rrf_k + rank)

        ordered_keys = sorted(
            fused_scores,
            key=lambda key: (-fused_scores[key], first_seen[key]),
        )[:top_k]

        results: list[dict[str, Any]] = []
        for key in ordered_keys:
            record = dict(records[key])
            record["score"] = fused_scores[key]
            results.append(record)
        return results
