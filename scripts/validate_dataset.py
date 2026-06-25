"""Check the dataset is well-formed and consistent with the knowledge base."""
import sys
from collections import Counter

from src.config import settings
from src.ingestion import load_documents
from evaluation.dataset import load_dataset, DATASET_PATH

KNOWN_CATEGORIES = {"factual", "multi_hop", "edge", "negative"}
REFUSAL = "I don't know based on the provided information."


def normalize(text):
    return " ".join(text.split()).lower()


def main():
    cases = load_dataset()
    kb_text = normalize(" ".join(d.text for d in load_documents(settings.knowledge_base_dir)))

    errors, warnings, seen = [], [], set()
    for c in cases:
        if c.id in seen:
            errors.append(f"{c.id}: duplicate id")
        seen.add(c.id)
        if not c.question or not c.expected_answer:
            errors.append(f"{c.id}: empty question or expected_answer")
        if c.category not in KNOWN_CATEGORIES:
            errors.append(f"{c.id}: unknown category '{c.category}'")
        for snippet in c.expected_context:
            if normalize(snippet) not in kb_text:
                errors.append(f"{c.id}: context not found in KB -> {snippet!r}")
        if c.is_negative and c.expected_answer != REFUSAL:
            warnings.append(f"{c.id}: negative case without the refusal phrase")

    print(f"{DATASET_PATH.name}: {len(cases)} cases")
    for cat, n in sorted(Counter(c.category for c in cases).items()):
        print(f"  {cat:<10} {n}")
    for w in warnings:
        print(f"WARN  {w}")
    for e in errors:
        print(f"ERROR {e}")

    if errors:
        print(f"\n{len(errors)} error(s)")
        return 1
    print("\ndataset valid and consistent with the knowledge base")
    return 0


if __name__ == "__main__":
    sys.exit(main())
