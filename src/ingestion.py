"""Load documents from the knowledge base."""
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Document:
    source: str
    text: str


def load_documents(knowledge_base_dir: Path) -> list[Document]:
    docs = []
    for path in sorted(knowledge_base_dir.iterdir()):
        if path.suffix.lower() in {".md", ".txt"} and path.is_file():
            text = path.read_text(encoding="utf-8").strip()
            if text:
                docs.append(Document(source=path.name, text=text))
    if not docs:
        raise FileNotFoundError(f"No .md/.txt documents found in {knowledge_base_dir}")
    return docs
