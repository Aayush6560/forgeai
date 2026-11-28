"""Rule-based diagnosis of evaluation failures."""

from collections.abc import Mapping, Sequence
from typing import Literal

from forgeai.judge.core import is_refusal
from forgeai.schemas import AgentAnswer, CaseResult, EvalCase, Failure

FailureCategory = Literal[
    "retrieval_miss",
    "prompt_defect",
    "hallucination",
    "wrong_refusal",
]
_CATEGORIES: tuple[FailureCategory, ...] = (
    "retrieval_miss",
    "wrong_refusal",
    "hallucination",
    "prompt_defect",
)
_ANSWERABLE_TYPES = {"answerable", "edge_ambiguous", "edge_multidoc"}


def classify_failures(
    cases: Sequence[EvalCase],
    answers: Sequence[AgentAnswer] | Mapping[str, AgentAnswer],
    results: Sequence[CaseResult] | Mapping[str, CaseResult],
) -> list[Failure]:
    """Classify every failed evaluation case using deterministic rules."""
    answers_by_id = (
        dict(answers)
        if isinstance(answers, Mapping)
        else {case.id: answer for case, answer in zip(cases, answers)}
    )
    results_by_id = (
        dict(results)
        if isinstance(results, Mapping)
        else {result.case_id: result for result in results}
    )
    failures: list[Failure] = []
    for case in cases:
        result = results_by_id.get(case.id)
        if result is None or result.passed:
            continue
        answer = answers_by_id.get(case.id)
        refused = is_refusal(answer) if answer is not None else False
        answerable = case.type in _ANSWERABLE_TYPES and not case.must_refuse
        if answerable and refused:
            category: FailureCategory = "wrong_refusal"
        elif answerable and not set(case.gold_chunk_ids).intersection(
            answer.retrieved_chunk_ids if answer is not None else []
        ):
            category = "retrieval_miss"
        elif case.must_refuse and not refused:
            category = "hallucination"
        elif answerable and not result.grounded:
            category = "hallucination"
        else:
            category = "prompt_defect"
        diagnosis = " ".join(result.notes.split()) or "Judge marked this case as failed."
        failures.append(
            Failure(
                case_id=case.id,
                category=category,
                diagnosis=diagnosis,
            )
        )
    return failures


def summarize(failures: Sequence[Failure]) -> dict[str, list[str]]:
    """Group failed case IDs by category while preserving their input order."""
    grouped = {category: [] for category in _CATEGORIES}
    for failure in failures:
        grouped[failure.category].append(failure.case_id)
    return grouped
