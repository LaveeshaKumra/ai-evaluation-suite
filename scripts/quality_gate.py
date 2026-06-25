"""Run the full evaluation and apply the quality gate (exit 0 pass / 1 fail).

  python scripts/quality_gate.py [--limit N]
"""
import argparse
import sys

from evaluation.dataset import load_dataset
from evaluation.runner import run_evaluation
from evaluation.hallucination import run_hallucination_eval
from evaluation.quality_gate import evaluate_gate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    cases = load_dataset()
    answerable = [c for c in cases if not c.is_negative]
    if args.limit is not None:
        answerable = answerable[:args.limit]

    decision = evaluate_gate(run_evaluation(answerable), run_hallucination_eval(cases))

    print("Metric means:")
    for name, mean in decision.metric_means.items():
        print(f"  {name:<20} {mean:.2f}")
    print(f"Case pass rate   : {decision.case_pass_rate:.0%}")
    print(f"Negative refusal : {decision.negative_refusal_rate:.0%}")
    for reason in decision.reasons:
        print(f"  - {reason}")
    print(f"GATE: {'PASS' if decision.passed else 'FAIL'}")
    return 0 if decision.passed else 1


if __name__ == "__main__":
    sys.exit(main())
