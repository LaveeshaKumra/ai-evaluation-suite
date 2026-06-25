"""Run the evaluation once and write reports in all formats (exit 0 pass / 1 fail).

  python scripts/generate_reports.py [--limit N]
"""
import argparse
import sys
from datetime import datetime, timezone

from src.config import PROJECT_ROOT
from evaluation.dataset import load_dataset
from evaluation.metrics import load_metric_thresholds
from evaluation.runner import run_evaluation
from evaluation.hallucination import run_hallucination_eval
from evaluation.quality_gate import evaluate_gate
from evaluation.reporting import EvaluationReport, write_reports

REPORTS_DIR = PROJECT_ROOT / "reports"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    cases = load_dataset()
    answerable = [c for c in cases if not c.is_negative]
    if args.limit is not None:
        answerable = answerable[:args.limit]

    case_results = run_evaluation(answerable)
    negative_results = run_hallucination_eval(cases)
    decision = evaluate_gate(case_results, negative_results)

    report = EvaluationReport(
        generated_at=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        gate=decision,
        cases=case_results,
        negatives=negative_results,
        thresholds=load_metric_thresholds(),
    )
    for fmt, path in write_reports(report, REPORTS_DIR).items():
        print(f"{fmt:<9} {path}")
    print(f"GATE: {'PASS' if decision.passed else 'FAIL'}")
    return 0 if decision.passed else 1


if __name__ == "__main__":
    sys.exit(main())
