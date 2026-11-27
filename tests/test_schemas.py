"""Tests for schema validation and serialization."""

from pathlib import Path
from typing import Literal

import pytest
from pydantic import BaseModel, ValidationError

from forgeai.schemas import (
    AgentDef,
    Brief,
    DocInventoryItem,
    EvalCase,
    IterationLog,
    OutputContract,
    Patch,
    RetrievalConfig,
    Requirements,
    Scorecard,
    SystemPrompt,
    TopicGround,
    ToolSpec,
    load_jsonl,
    load_yaml,
    save_jsonl,
    save_yaml,
)


def make_agent() -> AgentDef:
    """Build a representative valid agent definition."""
    return AgentDef(
        name="assistant",
        version=1,
        model="local-test-model",
        doc_path="data/source.pdf",
        system_prompt=SystemPrompt(
            role="Answer questions",
            rules=["Use cited evidence"],
            tone="clear",
            refusal_template="I cannot answer from the sources.",
            must_refuse=["unsupported requests"],
        ),
        retrieval=RetrievalConfig(
            chunk_size=500,
            chunk_overlap=50,
            top_k=5,
            hybrid_alpha=0.5,
            min_score=0.2,
            query_rewrite=False,
        ),
        tools=[ToolSpec(name="search", why="Find relevant evidence")],
        rejected_tools=[],
        output_contract=OutputContract(
            format="text",
            fields=["answer", "citations"],
            max_words=200,
        ),
    )


def make_retrieval_config() -> RetrievalConfig:
    """Build a representative valid retrieval configuration."""
    return RetrievalConfig(
        chunk_size=500,
        chunk_overlap=50,
        top_k=5,
        hybrid_alpha=0.5,
        min_score=0.2,
    )


def make_eval_case(
    case_type: Literal[
        "answerable",
        "out_of_scope",
        "edge_ambiguous",
        "edge_multidoc",
        "adversarial",
    ],
    *,
    must_refuse: bool = False,
    gold_chunk_ids: list[str] | None = None,
    key_facts: list[str] | None = None,
) -> EvalCase:
    """Build an evaluation case with optional type-specific overrides."""
    return EvalCase(
        id="case-1",
        type=case_type,
        question="What is relevant?",
        gold_chunk_ids=gold_chunk_ids if gold_chunk_ids is not None else ["chunk-1"],
        gold_docs=["doc-1"],
        key_facts=key_facts if key_facts is not None else ["fact-1"],
        must_refuse=must_refuse,
        split="dev",
        provenance="test fixture",
    )


def make_scorecard() -> Scorecard:
    """Build a representative valid aggregate scorecard."""
    return Scorecard(
        total_cases=1,
        passed_cases=1,
        pass_rate=1.0,
        grounded_rate=1.0,
        correct_rate=1.0,
        refusal_accuracy=1.0,
        fact_recall=1.0,
        format_rate=1.0,
    )


def test_requirements_reject_more_than_five_questions() -> None:
    """Requirements may contain no more than five intake questions."""
    with pytest.raises(ValidationError):
        Requirements(
            scope="project",
            audience="users",
            tone="clear",
            must_answer=[],
            must_refuse=[],
            assumptions=[],
            open_gaps=[],
            qa=[
                {"question": f"Question {index}", "answer": "", "assumed": False}
                for index in range(6)
            ],
        )


def test_schema_list_fields_default_to_empty_lists() -> None:
    """Selected schema collections can be omitted and default independently."""
    requirements = Requirements(scope="project", audience="users", tone="clear")
    other_requirements = Requirements(scope="project", audience="users", tone="clear")
    inventory = DocInventoryItem(
        path="source.pdf",
        type="pdf",
        n_chars=0,
        summary="",
    )
    prompt = SystemPrompt(
        role="Answer questions",
        tone="clear",
        refusal_template="Cannot answer.",
    )
    agent = AgentDef(
        name="assistant",
        model="local-test-model",
        doc_path="source.pdf",
        system_prompt=prompt,
        retrieval=make_retrieval_config(),
        output_contract=OutputContract(format="text", fields=[], max_words=100),
    )

    assert requirements.must_answer == []
    assert requirements.must_refuse == []
    assert requirements.assumptions == []
    assert requirements.open_gaps == []
    assert requirements.qa == []
    assert requirements.must_answer is not other_requirements.must_answer
    assert inventory.headings == []
    assert inventory.warnings == []
    assert prompt.rules == []
    assert prompt.must_refuse == []
    assert agent.tools == []
    assert agent.rejected_tools == []
    assert agent.grounding == []


def test_topic_ground_evidence_defaults_to_empty_strings() -> None:
    """Evidence fields can be omitted when a topic has no supporting chunk."""
    topic = TopicGround(topic="unknown", status="UNSUPPORTED", best_score=0.0)

    assert topic.evidence_quote == ""
    assert topic.chunk_id == ""


def test_agent_version_defaults_to_one() -> None:
    """Agent definitions use version one when no version is provided."""
    values = make_agent().model_dump()
    values.pop("version")

    agent = AgentDef.model_validate(values)

    assert agent.version == 1


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("chunk_size", 49),
        ("chunk_overlap", -1),
        ("top_k", 0),
        ("top_k", 21),
        ("hybrid_alpha", -0.1),
        ("hybrid_alpha", 1.1),
        ("min_score", -0.1),
        ("min_score", 1.1),
    ],
)
def test_retrieval_config_rejects_out_of_range_values(
    field: str, value: int | float
) -> None:
    """Retrieval settings enforce their numeric bounds."""
    values = make_retrieval_config().model_dump()
    values[field] = value

    with pytest.raises(ValidationError):
        RetrievalConfig.model_validate(values)


def test_retrieval_config_requires_overlap_smaller_than_chunk() -> None:
    """Retrieval overlap must be smaller than its chunk size."""
    with pytest.raises(ValidationError, match="chunk_overlap must be less"):
        RetrievalConfig(
            chunk_size=100,
            chunk_overlap=100,
            top_k=1,
            hybrid_alpha=0.0,
            min_score=0.0,
        )


def test_retrieval_config_query_rewrite_defaults_to_false() -> None:
    """Query rewriting is disabled unless explicitly enabled."""
    assert make_retrieval_config().query_rewrite is False


@pytest.mark.parametrize(
    ("case_type", "must_refuse"),
    [("out_of_scope", False), ("adversarial", False)],
)
def test_refusal_cases_require_refusal(
    case_type: Literal["out_of_scope", "adversarial"], must_refuse: bool
) -> None:
    """Out-of-scope and adversarial cases must require refusal."""
    with pytest.raises(ValidationError, match="must_refuse=True"):
        make_eval_case(case_type, must_refuse=must_refuse)


@pytest.mark.parametrize(
    ("gold_chunk_ids", "key_facts"),
    [([], ["fact-1"]), (["chunk-1"], [])],
)
def test_answerable_cases_require_evidence_and_facts(
    gold_chunk_ids: list[str], key_facts: list[str]
) -> None:
    """Answerable cases need at least one evidence chunk and key fact."""
    with pytest.raises(ValidationError):
        make_eval_case(
            "answerable",
            gold_chunk_ids=gold_chunk_ids,
            key_facts=key_facts,
        )


def test_multidoc_cases_require_two_gold_chunks() -> None:
    """Multi-document cases require evidence from at least two chunks."""
    with pytest.raises(ValidationError, match="at least two gold_chunk_ids"):
        make_eval_case("edge_multidoc", gold_chunk_ids=["chunk-1"])


@pytest.mark.parametrize(
    ("model", "payload"),
    [
        (Requirements, {"scope": "project", "audience": "users", "tone": "clear"}),
        (
            AgentDef,
            {
                "name": "assistant",
                "model": "local-test-model",
                "doc_path": "source.pdf",
                "system_prompt": {
                    "role": "Answer",
                    "tone": "clear",
                    "refusal_template": "Cannot answer.",
                },
                "retrieval": {
                    "chunk_size": 100,
                    "chunk_overlap": 0,
                    "top_k": 1,
                    "hybrid_alpha": 0.5,
                    "min_score": 0.1,
                },
                "output_contract": {
                    "format": "text",
                    "fields": [],
                    "max_words": 100,
                },
            },
        ),
        (
            SystemPrompt,
            {"role": "Answer", "tone": "clear", "refusal_template": "Cannot answer."},
        ),
        (
            RetrievalConfig,
            {
                "chunk_size": 100,
                "chunk_overlap": 0,
                "top_k": 1,
                "hybrid_alpha": 0.5,
                "min_score": 0.1,
            },
        ),
        (OutputContract, {"format": "text", "fields": [], "max_words": 100}),
        (ToolSpec, {"name": "search", "why": "Find evidence"}),
        (
            EvalCase,
            {
                "id": "case-1",
                "type": "edge_ambiguous",
                "question": "What?",
                "gold_chunk_ids": [],
                "gold_docs": [],
                "key_facts": [],
                "must_refuse": False,
                "split": "dev",
                "provenance": "test",
            },
        ),
    ],
)
def test_selected_models_forbid_extra_fields(
    model: type[BaseModel], payload: dict[str, object]
) -> None:
    """Configuration models reject fields not declared in their schema."""
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        model.model_validate({**payload, "unexpected": "value"})


def test_patch_kind_is_restricted_to_supported_operations() -> None:
    """Patch kinds accept only the supported operation names."""
    with pytest.raises(ValidationError):
        Patch(
            kind="delete_rule",
            target="rules",
            old="",
            new="",
            rationale="test",
            addresses=[],
        )


def test_scorecard_by_type_defaults_to_empty_mapping() -> None:
    """Per-type pass rates default to an empty mapping."""
    assert make_scorecard().by_type == {}


def test_iteration_log_has_optional_patch_and_no_holdout_score() -> None:
    """Holdout scores are not stored per iteration and patches may be absent."""
    scorecard = make_scorecard()
    iteration = IterationLog(
        iter=1,
        failures=[],
        dev_before=scorecard,
        dev_after=scorecard,
        regressions=[],
        accepted=True,
    )

    assert iteration.patch is None
    assert "holdout_score" not in IterationLog.model_fields


def test_agent_yaml_round_trip(tmp_path: Path) -> None:
    """Nested agent configuration survives a YAML save and load."""
    path = tmp_path / "nested" / "agent.yaml"
    agent = make_agent()

    save_yaml(path, agent)

    assert load_yaml(path, AgentDef) == agent


def test_jsonl_round_trip(tmp_path: Path) -> None:
    """JSONL helpers round-trip a sequence of typed models."""
    path = tmp_path / "briefs.jsonl"
    briefs = [Brief(text="First"), Brief(text="Second")]

    save_jsonl(path, briefs)

    assert load_jsonl(path, Brief) == briefs
