"""Evaluate BM25 + embedding RRF fusion on the fixed question set."""

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.embedding_retrieval import DEFAULT_EMBEDDING_MODEL, EmbeddingIndex  # noqa: E402
from app.evaluation import evaluate_retrieval  # noqa: E402
from app.hybrid import HybridIndex  # noqa: E402
from app.ingest import ingest_directory  # noqa: E402
from app.retrieval import BM25Index  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate hybrid RRF retrieval on the fixed question set.")
    parser.add_argument("--docs", type=Path, default=PROJECT_ROOT / "data" / "docs")
    parser.add_argument("--questions", type=Path, default=PROJECT_ROOT / "eval" / "questions.json")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "eval" / "results" / "hybrid_rrf.json")
    parser.add_argument("--model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--chunk-size", type=int, default=500)
    parser.add_argument("--overlap", type=int, default=50)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--candidate-k", type=int, default=10)
    parser.add_argument("--local-files-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    questions = json.loads(args.questions.read_text(encoding="utf-8"))
    chunks = ingest_directory(args.docs, chunk_size=args.chunk_size, overlap=args.overlap)
    embedding_index = EmbeddingIndex(
        chunks,
        model_name=args.model,
        local_files_only=args.local_files_only,
    )
    index = HybridIndex(
        BM25Index(chunks),
        embedding_index,
        rrf_k=args.rrf_k,
        candidate_k=args.candidate_k,
    )
    result = evaluate_retrieval(index, questions, top_k=args.top_k)
    result["configuration"] = {
        "retriever": "hybrid_rrf",
        "model": args.model,
        "chunk_size": args.chunk_size,
        "overlap": args.overlap,
        "top_k": args.top_k,
        "rrf_k": args.rrf_k,
        "candidate_k": args.candidate_k,
        "chunk_count": len(chunks),
        "question_count": len(questions),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    metrics = result["metrics"]
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"report: {args.output}")


if __name__ == "__main__":
    main()
