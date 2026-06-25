"""Score answerable cases across the core metrics.

  python scripts/run_eval.py [--limit N]
"""
import argparse

from evaluation.dataset import load_dataset
from evaluation.runner import run_evaluation


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    answerable = [c for c in load_dataset() if not c.is_negative]
    if args.limit is not None:
        answerable = answerable[:args.limit]
    results = run_evaluation(answerable)

    passed = 0
    for r in results:
        passed += r.passed
        print(f"[{'PASS' if r.passed else 'FAIL'}] {r.case_id} ({r.category})")
        print(f"Q: {r.question}")
        print(f"A: {r.answer}")
        for m in r.metrics:
            print(f"  {'ok' if m.passed else 'XX'} {m.name:<20} {m.score:.2f} (>= {m.threshold})")
        print()
    print(f"{passed}/{len(results)} cases passed all metrics")


if __name__ == "__main__":
    main()
