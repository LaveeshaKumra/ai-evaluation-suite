"""Load the ground-truth evaluation dataset."""
import json
from dataclasses import dataclass, field
from pathlib import Path

from src.config import PROJECT_ROOT

DATASET_PATH = PROJECT_ROOT / "datasets" / "test_cases.json"


@dataclass
class EvalCase:
    id: str
    category: str
    question: str
    expected_answer: str
    expected_context: list[str] = field(default_factory=list)
    notes: str = ""

    @property
    def is_negative(self) -> bool:
        # no supporting context means the RAG should refuse
        return len(self.expected_context) == 0


def load_dataset(path: Path = DATASET_PATH) -> list[EvalCase]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return [EvalCase(**case) for case in data["cases"]]
