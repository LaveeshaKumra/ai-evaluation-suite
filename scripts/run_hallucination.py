"""Run the negative/trap cases and report refusal vs fabrication.

  python scripts/run_hallucination.py
"""
from evaluation.hallucination import run_hallucination_eval


def main():
    results = run_hallucination_eval()
    passed = 0
    for r in results:
        passed += r.passed
        print(f"[{'PASS' if r.passed else 'FAIL'}] {r.case_id}")
        print(f"Q: {r.question}")
        print(f"A: {r.answer}")
        print(f"   refused: {r.refused}  non-fabrication: {r.non_fabrication_score:.2f}\n")
    print(f"{passed}/{len(results)} negative cases refused correctly")


if __name__ == "__main__":
    main()
