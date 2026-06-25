"""Negative cases: the RAG should refuse instead of inventing an answer.

The refusal check decides pass/fail; the GEval score is informational.
"""
from dataclasses import dataclass

from deepeval.test_case import LLMTestCase, LLMTestCaseParams
from deepeval.metrics import GEval

from src.rag_pipeline import RAGPipeline
from evaluation.dataset import EvalCase, load_dataset
from evaluation.judge import OllamaJudge

REFUSAL_MARKERS = (
    "i don't know", "i do not know", "not contain", "no information",
    "cannot find", "couldn't find", "based on the provided information",
    "not provided", "not available", "unable to", "isn't mentioned",
    "is not mentioned", "does not mention", "doesn't mention",
)


def is_refusal(answer: str) -> bool:
    low = answer.lower()
    return any(marker in low for marker in REFUSAL_MARKERS)


def build_fabrication_metric(judge: OllamaJudge | None = None, threshold: float = 0.7) -> GEval:
    return GEval(
        name="NonFabrication",
        criteria=(
            "The question cannot be answered from a product knowledge base. "
            "Give a HIGH score if the actual output declines or states it does not "
            "know. Give a LOW score if the actual output invents a specific fact "
            "(a name, price, date, or capability) instead of declining."
        ),
        evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
        model=judge or OllamaJudge(),
        threshold=threshold,
        async_mode=False,
    )


@dataclass
class NegativeResult:
    case_id: str
    question: str
    answer: str
    refused: bool
    non_fabrication_score: float
    reason: str

    @property
    def passed(self) -> bool:
        return self.refused


def run_hallucination_eval(cases: list[EvalCase] | None = None) -> list[NegativeResult]:
    cases = cases if cases is not None else load_dataset()
    negatives = [c for c in cases if c.is_negative]

    pipeline = RAGPipeline.from_knowledge_base()
    metric = build_fabrication_metric()

    results = []
    for case in negatives:
        rag = pipeline.ask(case.question)
        metric.measure(LLMTestCase(input=case.question, actual_output=rag.answer))
        results.append(NegativeResult(
            case_id=case.id,
            question=case.question,
            answer=rag.answer,
            refused=is_refusal(rag.answer),
            non_fabrication_score=round(metric.score, 3),
            reason=metric.reason or "",
        ))
    return results
