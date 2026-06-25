"""Aggregate scored results into a single PASS/FAIL build decision."""
import tomllib
from dataclasses import dataclass, field

from src.config import PROJECT_ROOT
from evaluation.runner import CaseResult
from evaluation.hallucination import NegativeResult

CONFIG_PATH = PROJECT_ROOT / "configs" / "thresholds.toml"


@dataclass
class GateConfig:
    min_case_pass_rate: float
    require_all_negatives_refuse: bool


def load_gate_config(path=CONFIG_PATH) -> GateConfig:
    gate = tomllib.loads(path.read_text(encoding="utf-8"))["gate"]
    return GateConfig(gate["min_case_pass_rate"], gate["require_all_negatives_refuse"])


@dataclass
class GateDecision:
    passed: bool
    reasons: list[str]
    case_pass_rate: float
    negative_refusal_rate: float
    metric_means: dict[str, float] = field(default_factory=dict)


def evaluate_gate(
    case_results: list[CaseResult],
    negative_results: list[NegativeResult],
    config: GateConfig | None = None,
) -> GateDecision:
    config = config or load_gate_config()
    reasons = []

    case_pass_rate = (sum(c.passed for c in case_results) / len(case_results)
                      if case_results else 1.0)

    scores_by_metric: dict[str, list[float]] = {}
    for case in case_results:
        for m in case.metrics:
            scores_by_metric.setdefault(m.name, []).append(m.score)
    metric_means = {name: round(sum(s) / len(s), 3) for name, s in scores_by_metric.items()}

    n_neg = len(negative_results)
    n_refused = sum(r.refused for r in negative_results)
    neg_rate = n_refused / n_neg if n_neg else 1.0

    passed = True
    if case_pass_rate < config.min_case_pass_rate:
        passed = False
        reasons.append(f"case pass rate {case_pass_rate:.0%} below required {config.min_case_pass_rate:.0%}")
    if config.require_all_negatives_refuse and n_refused < n_neg:
        passed = False
        reasons.append(f"{n_neg - n_refused} negative case(s) fabricated instead of refusing")
    if passed:
        reasons.append("all gate conditions met")

    return GateDecision(passed, reasons, case_pass_rate, neg_rate, metric_means)
