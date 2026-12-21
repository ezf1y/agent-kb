"""Load local text documents for the ingestion pipeline."""

from pathlib import Path


SUPPORTED_SUFFIXES = frozenset({".txt", ".md"})


def load_document(path: str | Path) -> dict[str, str]:
    """Read one supported text file and return source and text.

    Args:
        path: Path to a ``.txt`` or ``.md`` file.

    Returns:
        A dictionary with ``source`` (the file name) and ``text``.

    Raises:
        FileNotFoundError: If the path does not exist.
        ValueError: If the path is not a supported regular file.
    """
    file_path = Path(path)

    if not file_path.exists():
        raise FileNotFoundError(f"document not found: {file_path}")
    if not file_path.is_file():
        raise ValueError(f"document path is not a file: {file_path}")
    if file_path.suffix.lower() not in SUPPORTED_SUFFIXES:
        supported = ", ".join(sorted(SUPPORTED_SUFFIXES))
        raise ValueError(
            f"unsupported file type '{file_path.suffix}'; expected one of: {supported}"
        )

    return {
        "source": file_path.name,
        "text": file_path.read_text(encoding="utf-8-sig"),
    }


def load_documents(root: str | Path) -> list[dict[str, str]]:
    """Recursively load supported documents under ``root`` in sorted order.

    Only ``.txt`` and ``.md`` files are loaded. Unsupported files are ignored.
    Each returned ``source`` is relative to ``root`` and uses POSIX separators
    so it is stable across operating systems.

    Args:
        root: Directory containing documents.

    Returns:
        A list of ``{"source": relative_path, "text": text}`` dictionaries.

    Raises:
        FileNotFoundError: If ``root`` does not exist.
        NotADirectoryError: If ``root`` is not a directory.
    """
    root_path = Path(root)

    if not root_path.exists():
        raise FileNotFoundError(f"document directory not found: {root_path}")
    if not root_path.is_dir():
        raise NotADirectoryError(f"document root is not a directory: {root_path}")

    documents: list[dict[str, str]] = []
    for file_path in sorted(root_path.rglob("*")):
        if not file_path.is_file() or file_path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue
        documents.append(
            {
                "source": file_path.relative_to(root_path).as_posix(),
                "text": file_path.read_text(encoding="utf-8-sig"),
            }
        )

    return documents
