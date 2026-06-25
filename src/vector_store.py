"""In-memory vector store with cosine-similarity search."""
from dataclasses import dataclass

import numpy as np

from src.chunking import Chunk


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float


class VectorStore:
    def __init__(self) -> None:
        self._chunks: list[Chunk] = []
        self._matrix: np.ndarray | None = None

    def add(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        self._chunks = list(chunks)
        matrix = np.array(embeddings, dtype=np.float32)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        # normalize so a dot product equals cosine similarity
        self._matrix = matrix / np.clip(norms, 1e-12, None)

    def search(self, query_embedding: list[float], top_k: int) -> list[RetrievedChunk]:
        if self._matrix is None:
            raise RuntimeError("VectorStore is empty; call add() first")

        q = np.array(query_embedding, dtype=np.float32)
        q = q / np.clip(np.linalg.norm(q), 1e-12, None)

        scores = self._matrix @ q
        top_idx = np.argsort(scores)[::-1][:top_k]
        return [RetrievedChunk(self._chunks[i], float(scores[i])) for i in top_idx]
