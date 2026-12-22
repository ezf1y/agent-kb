"""Run a retrieval evaluation against the fixed agent-kb question set."""

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.evaluation import evaluate_retrieval  # noqa: E402
from app.ingest import ingest_directory  # noqa: E402
from app.retrieval import BM25Index  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate BM25 retrieval on a fixed question set.")
    parser.add_argument("--docs", type=Path, default=PROJECT_ROOT / "data" / "docs")
    parser.add_argument("--questions", type=Path, default=PROJECT_ROOT / "eval" / "questions.json")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "eval" / "results" / "bm25_baseline.json")
    parser.add_argument("--chunk-size", type=int, default=500)
    parser.add_argument("--overlap", type=int, default=50)
    parser.add_argument("--top-k", type=int, default=3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    questions = json.loads(args.questions.read_text(encoding="utf-8"))
    chunks = ingest_directory(args.docs, chunk_size=args.chunk_size, overlap=args.overlap)
    index = BM25Index(chunks)
    result = evaluate_retrieval(index, questions, top_k=args.top_k)
    result["configuration"] = {
        "retriever": "bm25",
        "chunk_size": args.chunk_size,
        "overlap": args.overlap,
        "top_k": args.top_k,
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
