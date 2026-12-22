"""A small, dependency-free BM25 baseline for chunk retrieval."""

import math
import re
from collections import Counter
from typing import Any


_TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]+")


def tokenize(text: str) -> list[str]:
    """Tokenize ASCII words/numbers and Chinese character bigrams.

    This is intentionally lightweight: English is lowercased and split on
    punctuation, while a Chinese run becomes overlapping two-character
    tokens. For example, ``"检索增强"`` becomes
    ``["检索", "索增", "增强"]``. A one-character Chinese run is kept as is.
    """
    tokens: list[str] = []
    for match in _TOKEN_PATTERN.findall(text.lower()):
        if match.isascii():
            tokens.append(match)
        elif len(match) == 1:
            tokens.append(match)
        else:
            tokens.extend(match[i : i + 2] for i in range(len(match) - 1))
    return tokens


class BM25Index:
    """In-memory BM25 index over chunk records produced by ``ingest``."""

    def __init__(
        self,
        chunks: list[dict[str, Any]],
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        if k1 <= 0:
            raise ValueError("k1 must be greater than 0")
        if not 0 <= b <= 1:
            raise ValueError("b must be between 0 and 1")

        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self._term_freqs = [
            Counter(tokenize(str(chunk["text"]))) for chunk in chunks
        ]
        self._doc_lengths = [sum(freqs.values()) for freqs in self._term_freqs]
        self._doc_count = len(chunks)
        self._avg_doc_length = (
            sum(self._doc_lengths) / self._doc_count if self._doc_count else 0.0
        )

        self._doc_freq: Counter[str] = Counter()
        for freqs in self._term_freqs:
            self._doc_freq.update(freqs.keys())

    def _idf(self, term: str) -> float:
        df = self._doc_freq.get(term, 0)
        return math.log(
            (self._doc_count - df + 0.5) / (df + 0.5) + 1.0
        )

    def search(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        """Return up to ``top_k`` matching chunks sorted by descending score.

        Results keep the original chunk metadata and add a ``score`` field.
        Ties are resolved by original chunk order. Chunks with score 0 are
        omitted.
        """
        if top_k <= 0:
            raise ValueError("top_k must be greater than 0")
        if not query.strip() or self._doc_count == 0 or self._avg_doc_length == 0:
            return []

        query_terms = Counter(tokenize(query))
        scored: list[tuple[int, float]] = []

        for index, freqs in enumerate(self._term_freqs):
            doc_length = self._doc_lengths[index]
            normalization = 1 - self.b + self.b * (
                doc_length / self._avg_doc_length
            )
            score = 0.0

            for term, query_count in query_terms.items():
                term_frequency = freqs.get(term, 0)
                if term_frequency == 0:
                    continue
                numerator = term_frequency * (self.k1 + 1)
                denominator = term_frequency + self.k1 * normalization
                score += (
                    self._idf(term)
                    * (numerator / denominator)
                    * query_count
                )

            if score > 0:
                scored.append((index, score))

        scored.sort(key=lambda item: (-item[1], item[0]))

        results: list[dict[str, Any]] = []
        for index, score in scored[:top_k]:
            record = dict(self.chunks[index])
            record["score"] = score
            results.append(record)
        return results
