"""Split documents into overlapping chunks for retrieval.

Why chunk? Embedding a whole document dilutes the signal; small chunks let
retrieval return the exact passage that answers a question. Overlap keeps
context that falls on a chunk boundary from being lost.
"""

import re


def chunk_text(text: str, chunk_size_words: int = 180, overlap_words: int = 40) -> list[str]:
    """Word-window chunking that prefers to break at sentence boundaries."""
    if chunk_size_words <= 0:
        raise ValueError("chunk_size_words must be positive")
    overlap_words = max(0, min(overlap_words, chunk_size_words - 1))

    # Headings separated by blank lines become their own sentence.
    normalized = re.sub(r"\n{2,}", ". ", text.strip())
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", normalized) if s.strip()]
    if not sentences:
        return []

    chunks: list[str] = []
    current: list[str] = []
    current_words = 0

    for sentence in sentences:
        words = len(sentence.split())
        # A single very long sentence is hard-split by words.
        if words > chunk_size_words:
            if current:
                chunks.append(" ".join(current))
                current, current_words = [], 0
            tokens = sentence.split()
            step = chunk_size_words - overlap_words
            for start in range(0, len(tokens), step):
                chunks.append(" ".join(tokens[start : start + chunk_size_words]))
                if start + chunk_size_words >= len(tokens):
                    break
            continue

        if current and current_words + words > chunk_size_words:
            chunks.append(" ".join(current))
            # Carry the tail of the previous chunk as overlap context.
            tail = " ".join(current).split()[-overlap_words:] if overlap_words else []
            current = [" ".join(tail)] if tail else []
            current_words = len(tail)

        current.append(sentence)
        current_words += words

    if current:
        chunks.append(" ".join(current))
    return chunks
