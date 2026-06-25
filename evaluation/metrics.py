"""Core RAG-quality metrics, with thresholds from configs/thresholds.toml."""
import tomllib

from deepeval.metrics import (
    AnswerRelevancyMetric,
    FaithfulnessMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
)

from src.config import PROJECT_ROOT
from evaluation.judge import OllamaJudge

CONFIG_PATH = PROJECT_ROOT / "configs" / "thresholds.toml"


def load_metric_thresholds() -> dict[str, float]:
    data = tomllib.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    return data["metric_thresholds"]


def build_core_metrics(judge: OllamaJudge | None = None, thresholds: dict[str, float] | None = None):
    judge = judge or OllamaJudge()
    thresholds = thresholds or load_metric_thresholds()
    common = dict(model=judge, async_mode=False, include_reason=True)
    return [
        AnswerRelevancyMetric(threshold=thresholds["AnswerRelevancy"], **common),
        FaithfulnessMetric(threshold=thresholds["Faithfulness"], **common),
        ContextualPrecisionMetric(threshold=thresholds["ContextualPrecision"], **common),
        ContextualRecallMetric(threshold=thresholds["ContextualRecall"], **common),
    ]
