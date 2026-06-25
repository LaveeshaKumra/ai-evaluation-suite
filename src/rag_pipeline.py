"""RAG orchestrator: ingest, chunk, embed, retrieve, generate."""
from dataclasses import dataclass, field

from src.config import settings
from src.ingestion import load_documents
from src.chunking import chunk_text, Chunk
from src.embeddings import embed, embed_many
from src.vector_store import VectorStore
from src.generation import generate_answer


@dataclass
class RAGResult:
    question: str
    answer: str
    retrieved_chunks: list[str]
    sources: list[str] = field(default_factory=list)


class RAGPipeline:
    def __init__(self, store: VectorStore) -> None:
        self._store = store

    @classmethod
    def from_knowledge_base(cls) -> "RAGPipeline":
        chunks: list[Chunk] = []
        for doc in load_documents(settings.knowledge_base_dir):
            chunks.extend(chunk_text(
                doc.text, doc.source,
                settings.chunk_size_words, settings.chunk_overlap_words,
            ))

        store = VectorStore()
        store.add(chunks, embed_many([c.text for c in chunks]))
        return cls(store)

    def ask(self, question: str) -> RAGResult:
        retrieved = self._store.search(embed(question), settings.top_k)
        context = [r.chunk.text for r in retrieved]
        return RAGResult(
            question=question,
            answer=generate_answer(question, context),
            retrieved_chunks=context,
            sources=[r.chunk.source for r in retrieved],
        )
