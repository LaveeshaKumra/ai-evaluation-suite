"""Project settings loaded from .env."""
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    generation_model: str = os.getenv("RAG_GENERATION_MODEL", "llama3.2:latest")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")
    judge_model: str = os.getenv("JUDGE_MODEL", "llama3.2:latest")

    knowledge_base_dir: Path = PROJECT_ROOT / "knowledge_base"

    chunk_size_words: int = 80
    chunk_overlap_words: int = 20
    top_k: int = 3


settings = Settings()
