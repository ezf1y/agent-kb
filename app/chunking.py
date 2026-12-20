"""Text chunking utilities for the knowledge base pipeline."""


def split_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    """Split text into overlapping chunks of at most ``chunk_size`` characters.

    Args:
        text: Input text to split.
        chunk_size: Maximum number of characters in each chunk.
        overlap: Number of characters shared by adjacent chunks.

    Returns:
        Non-empty text chunks. Empty or whitespace-only input returns ``[]``.

    Raises:
        ValueError: If ``chunk_size <= 0`` or ``overlap`` is outside
            ``[0, chunk_size)``.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must satisfy 0 <= overlap < chunk_size")

    if not text or not text.strip():
        return []

    if len(text) <= chunk_size:
        return [text]

    step = chunk_size - overlap
    chunks: list[str] = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = min(start + chunk_size, text_length)
        chunks.append(text[start:end])
        if end == text_length:
            break
        start += step

    return chunks
