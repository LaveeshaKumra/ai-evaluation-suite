"""Score dataset cases against the RAG output."""
from dataclasses import dataclass, field

from deepeval.test_case import LLMTestCase

from src.rag_pipeline import RAGPipeline, RAGResult
from evaluation.dataset import EvalCase, load_dataset
from evaluation.metrics import build_core_metrics


@dataclass
class MetricResult:
    name: str
    score: float
    threshold: float
    passed: bool
    reason: str


@dataclass
class CaseResult:
    case_id: str
    category: str
    question: str
    answer: str
    metrics: list[MetricResult] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(m.passed for m in self.metrics)


def to_test_case(case: EvalCase, result: RAGResult) -> LLMTestCase:
    return LLMTestCase(
        input=case.question,
        actual_output=result.answer,
        expected_output=case.expected_answer,
        retrieval_context=result.retrieved_chunks,
        context=case.expected_context or None,
    )


def evaluate_case(case: EvalCase, result: RAGResult, metrics) -> CaseResult:
    test_case = to_test_case(case, result)
    measured = []
    for metric in metrics:
        metric.measure(test_case)
        measured.append(MetricResult(
            name=metric.__class__.__name__.replace("Metric", ""),
            score=round(metric.score, 3),
            threshold=metric.threshold,
            passed=bool(metric.success),
            reason=metric.reason or "",
        ))
    return CaseResult(case.id, case.category, case.question, result.answer, measured)


def run_evaluation(cases: list[EvalCase] | None = None) -> list[CaseResult]:
    cases = cases if cases is not None else load_dataset()
    answerable = [c for c in cases if not c.is_negative]

    pipeline = RAGPipeline.from_knowledge_base()
    metrics = build_core_metrics()

    return [evaluate_case(c, pipeline.ask(c.question), metrics) for c in answerable]
