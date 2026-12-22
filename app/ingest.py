"""Build chunk records from loaded documents."""

from pathlib import Path

from app.chunking import split_text
from app.documents import load_documents


def chunk_documents(
    documents: list[dict[str, str]],
    chunk_size: int = 500,
    overlap: int = 50,
) -> list[dict[str, str | int]]:
    """Split each document and attach source and chunk index metadata.

    ``chunk_index`` starts at 0 for each document. Empty or whitespace-only
    documents produce no chunks.
    """
    chunk_records: list[dict[str, str | int]] = []

    for document in documents:
        source = document["source"]
        pieces = split_text(
            document["text"],
            chunk_size=chunk_size,
            overlap=overlap,
        )
        for chunk_index, piece in enumerate(pieces):
            chunk_records.append(
                {
                    "source": source,
                    "chunk_index": chunk_index,
                    "text": piece,
                }
            )

    return chunk_records


def ingest_directory(
    root: str | Path,
    chunk_size: int = 500,
    overlap: int = 50,
) -> list[dict[str, str | int]]:
    """Load supported files from a directory and return chunk records."""
    return chunk_documents(
        load_documents(root),
        chunk_size=chunk_size,
        overlap=overlap,
    )
