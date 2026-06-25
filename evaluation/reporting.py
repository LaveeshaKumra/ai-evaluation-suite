"""Render an evaluation run into JSON, Markdown, HTML, and CSV."""
import csv
import io
import json
from dataclasses import dataclass, field
from pathlib import Path

from evaluation.runner import CaseResult
from evaluation.hallucination import NegativeResult
from evaluation.quality_gate import GateDecision


@dataclass
class EvaluationReport:
    generated_at: str
    gate: GateDecision
    cases: list[CaseResult]
    negatives: list[NegativeResult]
    thresholds: dict[str, float] = field(default_factory=dict)


def render_json(report: EvaluationReport) -> str:
    payload = {
        "generated_at": report.generated_at,
        "gate": {
            "passed": report.gate.passed,
            "reasons": report.gate.reasons,
            "case_pass_rate": report.gate.case_pass_rate,
            "negative_refusal_rate": report.gate.negative_refusal_rate,
            "metric_means": report.gate.metric_means,
        },
        "thresholds": report.thresholds,
        "cases": [
            {
                "case_id": c.case_id,
                "category": c.category,
                "question": c.question,
                "answer": c.answer,
                "passed": c.passed,
                "metrics": [
                    {"name": m.name, "score": m.score, "threshold": m.threshold,
                     "passed": m.passed, "reason": m.reason}
                    for m in c.metrics
                ],
            }
            for c in report.cases
        ],
        "negatives": [
            {"case_id": n.case_id, "question": n.question, "answer": n.answer,
             "refused": n.refused, "passed": n.passed,
             "non_fabrication_score": n.non_fabrication_score}
            for n in report.negatives
        ],
    }
    return json.dumps(payload, indent=2)


def render_csv(report: EvaluationReport) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["case_id", "category", "metric", "score", "threshold", "passed"])
    for c in report.cases:
        for m in c.metrics:
            writer.writerow([c.case_id, c.category, m.name, m.score, m.threshold, m.passed])
    for n in report.negatives:
        writer.writerow([n.case_id, "negative", "Refusal", int(n.refused), 1, n.passed])
    return buf.getvalue()


def render_markdown(report: EvaluationReport) -> str:
    g = report.gate
    verdict = "✅ PASS" if g.passed else "❌ FAIL"
    lines = [
        "# AI Evaluation Report",
        "",
        f"**Generated:** {report.generated_at}  ",
        f"**Quality gate:** {verdict}  ",
        f"**Case pass rate:** {g.case_pass_rate:.0%}  ",
        f"**Negative refusal rate:** {g.negative_refusal_rate:.0%}",
        "",
        "## Metric means (answerable cases)",
        "",
        "| Metric | Mean | Threshold |",
        "| --- | --- | --- |",
    ]
    for name, mean in g.metric_means.items():
        lines.append(f"| {name} | {mean:.2f} | {report.thresholds.get(name, '')} |")

    lines += ["", "## Answerable cases", "",
              "| Case | Category | Result | Metrics |", "| --- | --- | --- | --- |"]
    for c in report.cases:
        metrics = ", ".join(f"{m.name} {m.score:.2f}" for m in c.metrics)
        lines.append(f"| {c.case_id} | {c.category} | {'✅' if c.passed else '❌'} | {metrics} |")

    lines += ["", "## Negative / trap cases", "",
              "| Case | Refused? | Result |", "| --- | --- | --- |"]
    for n in report.negatives:
        lines.append(f"| {n.case_id} | {'yes' if n.refused else 'no'} | {'✅' if n.passed else '❌'} |")

    lines += ["", "## Gate reasons", ""]
    lines += [f"- {r}" for r in g.reasons]
    return "\n".join(lines) + "\n"


def render_html(report: EvaluationReport) -> str:
    g = report.gate
    banner_color = "#1a7f37" if g.passed else "#cf222e"
    verdict = "PASS" if g.passed else "FAIL"

    def color(passed: bool) -> str:
        return "#e6ffed" if passed else "#ffebe9"

    metric_rows = "".join(
        f"<tr><td>{name}</td><td>{mean:.2f}</td><td>{report.thresholds.get(name, '')}</td></tr>"
        for name, mean in g.metric_means.items()
    )
    case_rows = "".join(
        f"<tr style='background:{color(c.passed)}'><td>{c.case_id}</td>"
        f"<td>{c.category}</td><td>{'PASS' if c.passed else 'FAIL'}</td>"
        f"<td>{', '.join(f'{m.name} {m.score:.2f}' for m in c.metrics)}</td></tr>"
        for c in report.cases
    )
    neg_rows = "".join(
        f"<tr style='background:{color(n.passed)}'><td>{n.case_id}</td>"
        f"<td>{'yes' if n.refused else 'no'}</td><td>{'PASS' if n.passed else 'FAIL'}</td></tr>"
        for n in report.negatives
    )
    reasons = "".join(f"<li>{r}</li>" for r in g.reasons)

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>AI Evaluation Report</title>
<style>
  body {{ font-family: -apple-system, Segoe UI, Roboto, sans-serif; margin: 2rem; color: #1f2328; }}
  .banner {{ background: {banner_color}; color: #fff; padding: 1rem 1.5rem; border-radius: 8px; font-size: 1.4rem; font-weight: 600; }}
  .meta {{ color: #57606a; margin: 0.75rem 0 1.5rem; }}
  table {{ border-collapse: collapse; width: 100%; margin: 0.5rem 0 2rem; }}
  th, td {{ border: 1px solid #d0d7de; padding: 0.5rem 0.75rem; text-align: left; font-size: 0.9rem; }}
  th {{ background: #f6f8fa; }}
  h2 {{ border-bottom: 1px solid #d0d7de; padding-bottom: 0.3rem; }}
</style></head><body>
  <div class="banner">Quality Gate: {verdict}</div>
  <p class="meta">Generated {report.generated_at} &middot; case pass rate {g.case_pass_rate:.0%} &middot; negative refusal {g.negative_refusal_rate:.0%}</p>

  <h2>Metric means</h2>
  <table><tr><th>Metric</th><th>Mean</th><th>Threshold</th></tr>{metric_rows}</table>

  <h2>Answerable cases</h2>
  <table><tr><th>Case</th><th>Category</th><th>Result</th><th>Metrics</th></tr>{case_rows}</table>

  <h2>Negative / trap cases</h2>
  <table><tr><th>Case</th><th>Refused?</th><th>Result</th></tr>{neg_rows}</table>

  <h2>Gate reasons</h2>
  <ul>{reasons}</ul>
</body></html>
"""


def write_reports(report: EvaluationReport, out_dir: Path) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    renderers = {
        "json": ("report.json", render_json),
        "csv": ("report.csv", render_csv),
        "markdown": ("report.md", render_markdown),
        "html": ("report.html", render_html),
    }
    written = {}
    for fmt, (name, render) in renderers.items():
        path = out_dir / name
        path.write_text(render(report), encoding="utf-8")
        written[fmt] = path
    return written
