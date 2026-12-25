"""Regressions for evaluation results that looked better, or worse, than the system was."""

from ai_eval_harness.comparison import compare_reports
from ai_eval_harness.comparison_models import ComparisonConfig
from ai_eval_harness.evaluators.base import BaseEvaluator
from ai_eval_harness.evaluators.groundedness import LexicalGroundednessEvaluator
from ai_eval_harness.judges.prompts import build_groundedness_request
from ai_eval_harness.models import EvaluationCase, EvaluationDataset, RetrievedDocument
from ai_eval_harness.results import EvaluatorKind, Measurement
from ai_eval_harness.runner.config import EvaluatorConfig, QualityGate, SuiteConfig
from ai_eval_harness.runner.suite import SuiteReport, run_suite


def chunked_case() -> EvaluationCase:
    return EvaluationCase(
        case_id="chunks",
        question="When are refunds issued?",
        generated_answer="Refunds arrive within fourteen days",
        retrieved_documents=[
            RetrievedDocument(doc_id="policy", text="Shipping is free."),
            RetrievedDocument(doc_id="policy", text="Refunds arrive within fourteen days."),
            RetrievedDocument(doc_id="policy", text="Shipping is free."),
        ],
    )


def test_lexical_groundedness_reads_every_chunk_of_a_document() -> None:
    result = LexicalGroundednessEvaluator().evaluate(chunked_case())

    assert result.score == 1.0


def test_groundedness_judge_receives_every_distinct_chunk_once() -> None:
    request = build_groundedness_request(chunked_case())

    assert request is not None
    assert request.user_prompt.count("Refunds arrive within fourteen days.") == 1
    assert request.user_prompt.count("Shipping is free.") == 1


def recall_report(annotated: int, total: int, gate: QualityGate) -> SuiteReport:
    """Every annotated case is a perfect hit; the rest are skipped."""
    cases = [
        EvaluationCase(
            case_id=str(index),
            question="Question",
            expected_document_ids=["gold"] if index < annotated else None,
            retrieved_documents=[RetrievedDocument(doc_id="gold")],
        )
        for index in range(total)
    ]
    config = SuiteConfig(
        evaluators=[EvaluatorConfig(type="recall_at_k", params={"k": 1})], gates=[gate]
    )
    return run_suite(EvaluationDataset(name="coverage", cases=cases), config)


def test_coverage_gate_fails_when_most_cases_are_skipped() -> None:
    gate = QualityGate(evaluator="recall@1", min_mean_score=0.9, min_coverage=0.9)

    report = recall_report(annotated=1, total=4, gate=gate)

    assert report.status == "failed"
    assert report.gates[0].explanation == "coverage=0.25, required >=0.9"


def test_coverage_gate_passes_when_enough_cases_are_scored() -> None:
    gate = QualityGate(evaluator="recall@1", min_coverage=0.75)

    assert recall_report(annotated=3, total=4, gate=gate).status == "passed"


def test_unused_coverage_gate_leaves_report_bytes_unchanged() -> None:
    report = recall_report(annotated=1, total=1, gate=QualityGate(evaluator="recall@1"))

    assert "min_coverage" not in report.model_dump_json()


class AlwaysRight(BaseEvaluator):
    _evaluator_type = "always_right"
    kind = EvaluatorKind.DETERMINISTIC
    description = "A caller's own evaluator, absent from the registry"

    def measure(self, case: EvaluationCase) -> Measurement:
        return Measurement(score=1.0, explanation="Fixed score")


def custom_report(version: int = 1) -> SuiteReport:
    config = SuiteConfig(
        evaluators=[
            EvaluatorConfig(type="always_right", params={"version": version}, min_case_score=0.5)
        ]
    )
    case = EvaluationCase(case_id="a", question="Question")
    return run_suite(
        EvaluationDataset(name="custom", cases=[case]),
        config,
        evaluators=[AlwaysRight(min_case_score=0.5)],
    )


def test_reports_from_a_custom_evaluator_can_be_compared() -> None:
    result = compare_reports(custom_report(), custom_report(), ComparisonConfig())

    assert result.status == "passed"
    assert result.evaluators["always_right"].compatible


def test_custom_evaluator_parameter_change_is_not_comparable() -> None:
    result = compare_reports(custom_report(1), custom_report(2), ComparisonConfig())

    assert result.status == "error"
    assert result.evaluators["always_right"].reason == "Evaluator configuration mismatch"
