"""Text embeddings via the local Ollama model."""
import ollama

from src.config import settings

_client = ollama.Client(host=settings.ollama_base_url)


def embed(text: str) -> list[float]:
    response = _client.embeddings(model=settings.embedding_model, prompt=text)
    return list(response["embedding"])


def embed_many(texts: list[str]) -> list[list[float]]:
    return [embed(t) for t in texts]
