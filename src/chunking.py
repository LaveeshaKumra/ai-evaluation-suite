"""Split document text into overlapping word windows."""
from dataclasses import dataclass


@dataclass
class Chunk:
    source: str
    text: str


def chunk_text(text: str, source: str, size_words: int, overlap_words: int) -> list[Chunk]:
    words = text.split()
    if not words:
        return []

    step = max(1, size_words - overlap_words)
    chunks = []
    for start in range(0, len(words), step):
        window = words[start:start + size_words]
        if window:
            chunks.append(Chunk(source, " ".join(window)))
        if start + size_words >= len(words):
            break
    return chunks
