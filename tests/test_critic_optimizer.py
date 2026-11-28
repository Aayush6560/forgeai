"""Offline tests for critic classification and the optimizer loop."""

from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import pytest

import forgeai.optimizer as optimizer
from forgeai.critic import classify_failures, summarize
from forgeai.judge.core import get_chunk_texts
from forgeai.llm import FakeLLM
from forgeai.schemas import (
    AgentAnswer,
    AgentDef,
    CaseResult,
    EvalCase,
    Failure,
    OutputContract,
    Patch,
    RetrievalConfig,
    SystemPrompt,
)

SOURCE = "Annual leave is available for 24 days."
RULE = "Include every specific number, limit and deadline the context gives for the question."


def make_agent() -> AgentDef:
    """Build a minimal valid agent for loop tests."""
    return AgentDef(
        name="policy-agent",
        model="fake-model",
        doc_path="unused-docs",
        system_prompt=SystemPrompt(
            role="Policy assistant",
            rules=[],
            tone="clear",
            refusal_template="I cannot answer from the available sources.",
            must_refuse=[],
        ),
        retrieval=RetrievalConfig(
            chunk_size=300,
            chunk_overlap=30,
            top_k=4,
            hybrid_alpha=0.5,
            min_score=0.45,
        ),
        output_contract=OutputContract(
            format="text",
            fields=["answer", "citations", "refused"],
            max_words=100,
        ),
    )


def make_case(
    case_id: str,
    *,
    split: str = "dev",
    must_refuse: bool = False,
    question: str = "How many annual leave days are available?",
) -> EvalCase:
    """Create one validated answerable or out-of-scope case."""
    return EvalCase(
        id=case_id,
        type="out_of_scope" if must_refuse else "answerable",
        question=question,
        gold_chunk_ids=[] if must_refuse else ["chunk-1"],
        gold_docs=["policy.md"],
        key_facts=[] if must_refuse else ["24 days"],
        must_refuse=must_refuse,
        split=split,
        provenance="test",
    )


def make_answer(
    case_id: str,
    text: str,
    *,
    retrieved: list[str] | None = None,
    citations: list[str] | None = None,
    refused: bool = False,
) -> AgentAnswer:
    """Build a scripted agent response."""
    return AgentAnswer(
        answer=text,
        citations=citations or [],
        refused=refused,
        retrieved_chunk_ids=retrieved or [],
        tool_calls=[],
        raw="",
    )


def make_result(
    case_id: str,
    *,
    grounded: bool = True,
    correct: bool = False,
    passed: bool = False,
    refused_correctly: bool = True,
    format_ok: bool = True,
    notes: str = "judge note",
) -> CaseResult:
    """Build a small judge result with controllable failure dimensions."""
    return CaseResult(
        case_id=case_id,
        grounded=grounded,
        correct=correct,
        refused_correctly=refused_correctly,
        fact_recall=1.0 if correct else 0.0,
        format_ok=format_ok,
        passed=passed,
        notes=notes,
    )


def test_classifies_each_failure_category_from_judge_and_answer() -> None:
    """The critic follows refusal, retrieval, grounding, then prompt precedence."""
    cases = [
        make_case("wrong-refusal"),
        make_case("retrieval-miss"),
        make_case("answer-hallucination"),
        make_case("refusal-hallucination", must_refuse=True),
        make_case("prompt-defect", question="What process applies?"),
    ]
    answers = [
        make_answer("wrong-refusal", "I cannot answer.", retrieved=["chunk-1"], refused=True),
        make_answer("retrieval-miss", "Maybe 24 days.", retrieved=["other"]),
        make_answer("answer-hallucination", "24 days.", retrieved=["chunk-1"]),
        make_answer("refusal-hallucination", "The benefit is 24 days.", retrieved=["chunk-1"]),
        make_answer("prompt-defect", "Annual leave is available.", retrieved=["chunk-1"]),
    ]
    results = [
        make_result("wrong-refusal"),
        make_result("retrieval-miss", grounded=False),
        make_result("answer-hallucination", grounded=False),
        make_result("refusal-hallucination", grounded=True),
        make_result("prompt-defect", grounded=True),
    ]

    failures = classify_failures(cases, answers, results)

    assert [failure.category for failure in failures] == [
        "wrong_refusal",
        "retrieval_miss",
        "hallucination",
        "hallucination",
        "prompt_defect",
    ]
    assert all("\n" not in failure.diagnosis for failure in failures)
    assert summarize(failures)["retrieval_miss"] == ["retrieval-miss"]


def test_apply_patch_deep_copies_and_increments_version() -> None:
    """Patching never mutates the source agent or its nested prompt."""
    original = make_agent()
    patch = Patch(
        kind="add_rule",
        target="system_prompt.rules",
        old="",
        new=RULE,
        rationale="test",
        addresses=["case-1"],
    )

    updated = optimizer.apply_patch(original, patch)

    assert original.version == 1
    assert original.system_prompt.rules == []
    assert updated.version == 2
    assert updated.system_prompt.rules == [RULE]


def test_get_chunk_texts_reads_runner_chunks() -> None:
    """The shared judge helper extracts the source text needed for grounding."""
    runner = SimpleNamespace(
        chunks=[SimpleNamespace(id="chunk-1", text=SOURCE)]
    )

    assert get_chunk_texts(runner) == {"chunk-1": SOURCE}


class ScriptedRunner:
    """Test runner whose output is determined by the current agent definition."""

    def __init__(
        self,
        agent: AgentDef,
        answer_fn: Callable[[AgentDef, str], AgentAnswer],
    ) -> None:
        self.agent_def = agent
        self.answer_fn = answer_fn
        self.chunks = [SimpleNamespace(id="chunk-1", text=SOURCE)]

    def run(self, question: str) -> AgentAnswer:
        return self.answer_fn(self.agent_def, question)


def make_rule_llm() -> FakeLLM:
    """Return one deterministic, schema-valid patch-rule response."""
    return FakeLLM(lambda *_args: {"rule": RULE})


def useful_or_weak_answer(agent: AgentDef, _question: str) -> AgentAnswer:
    """Return a grounded but incomplete answer until a new rule is added."""
    if agent.system_prompt.rules:
        return make_answer(
            "unused",
            SOURCE,
            retrieved=["chunk-1"],
            citations=["chunk-1"],
        )
    return make_answer(
        "unused",
        "Annual leave is available.",
        retrieved=["chunk-1"],
        citations=["chunk-1"],
    )


def test_loop_accepts_dev_improvement_and_reuses_prompt_runner(
    tmp_path: Path,
) -> None:
    """A better dev pass rate is accepted without rebuilding a prompt-only runner."""
    created: list[ScriptedRunner] = []

    def runner_factory(agent: AgentDef, _llm: FakeLLM) -> ScriptedRunner:
        runner = ScriptedRunner(agent, useful_or_weak_answer)
        created.append(runner)
        return runner

    final_agent, logs = optimizer.run_loop(
        make_agent(),
        [make_case("dev-case")],
        make_rule_llm(),
        tmp_path,
        max_iters=2,
        use_llm_judge=False,
        runner_factory=runner_factory,
    )

    assert len(logs) == 1
    assert logs[0].accepted is True
    assert logs[0].dev_after.pass_rate > logs[0].dev_before.pass_rate
    assert final_agent.version == 2
    assert RULE in final_agent.system_prompt.rules
    assert len(created) == 1
    assert (tmp_path / "agent_v2.yaml").is_file()
    assert (tmp_path / "holdout_results.jsonl").is_file()


def test_loop_reverts_patch_that_regresses_a_passing_case(tmp_path: Path) -> None:
    """An improved case cannot compensate for breaking a previously passing case."""
    def answer_fn(agent: AgentDef, question: str) -> AgentAnswer:
        if question.startswith("Regress") and agent.system_prompt.rules:
            return make_answer(
                "unused",
                "Annual leave is available.",
                retrieved=["chunk-1"],
                citations=["chunk-1"],
            )
        if question.startswith("Fail") and not agent.system_prompt.rules:
            return make_answer(
                "unused",
                "Annual leave is available.",
                retrieved=["chunk-1"],
                citations=["chunk-1"],
            )
        return make_answer(
            "unused",
            SOURCE,
            retrieved=["chunk-1"],
            citations=["chunk-1"],
        )

    final_agent, logs = optimizer.run_loop(
        make_agent(),
        [
            make_case("regress", question="Regress this passing case?"),
            make_case("fail", question="Fail this answerable case?"),
        ],
        make_rule_llm(),
        tmp_path,
        max_iters=1,
        use_llm_judge=False,
        runner_factory=lambda agent, _llm: ScriptedRunner(agent, answer_fn),
    )

    assert len(logs) == 1
    assert logs[0].accepted is False
    assert logs[0].regressions == ["regress"]
    assert final_agent.version == 1
    assert final_agent.system_prompt.rules == []
    changelog = (tmp_path / "changelog.md").read_text(encoding="utf-8")
    assert "Failing cases by category: prompt_defect: fail" in changelog
    assert "- Regressions: regress" in changelog
    assert "- Improved cases: fail" in changelog


def test_loop_uses_only_dev_for_criticism_and_patch_prompts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Holdout IDs and question text are absent from all optimization inputs."""
    classified_ids: list[list[str]] = []
    patched_ids: list[list[str]] = []
    original_classify = optimizer.classify_failures
    original_build_patch = optimizer._build_patch

    def classify_spy(
        cases: list[EvalCase],
        answers: list[AgentAnswer],
        results: list[CaseResult],
    ) -> list[Failure]:
        classified_ids.append([case.id for case in cases])
        return original_classify(cases, answers, results)

    def patch_spy(
        category: str,
        agent: AgentDef,
        cases: list[EvalCase],
        answers: dict[str, AgentAnswer],
        failures: list[Failure],
        llm: FakeLLM,
        chunk_texts: dict[str, str],
        tried: set[tuple[str, str, str]],
    ) -> Patch | None:
        patched_ids.append([case.id for case in cases])
        return original_build_patch(
            category,
            agent,
            cases,
            answers,
            failures,
            llm,
            chunk_texts,
            tried,
        )

    monkeypatch.setattr(optimizer, "classify_failures", classify_spy)
    monkeypatch.setattr(optimizer, "_build_patch", patch_spy)
    holdout = make_case(
        "private-holdout",
        split="holdout",
        question="SECRET HOLDOUT QUESTION",
    )
    llm = make_rule_llm()

    optimizer.run_loop(
        make_agent(),
        [make_case("visible-dev"), holdout],
        llm,
        tmp_path,
        max_iters=1,
        use_llm_judge=False,
        runner_factory=lambda agent, _llm: ScriptedRunner(
            agent,
            useful_or_weak_answer,
        ),
    )

    assert classified_ids == [["visible-dev"]]
    assert patched_ids == [["visible-dev"]]
    assert all(
        "SECRET HOLDOUT QUESTION" not in str(call["messages"])
        for call in llm.calls
    )


def test_loop_obeys_max_iters_and_does_not_repeat_retrieval_changes(
    tmp_path: Path,
) -> None:
    """Rejected retrieval changes are marked tried before the next iteration."""
    def always_misses(_agent: AgentDef, _question: str) -> AgentAnswer:
        return make_answer("unused", "No evidence.", retrieved=["other"])

    _, logs = optimizer.run_loop(
        make_agent(),
        [make_case("miss")],
        FakeLLM([]),
        tmp_path,
        max_iters=3,
        use_llm_judge=False,
        runner_factory=lambda agent, _llm: ScriptedRunner(agent, always_misses),
    )
    patches = [log.patch for log in logs if log.patch is not None]

    assert len(logs) <= 3
    assert len(patches) == 2
    assert len({(patch.target, patch.new) for patch in patches}) == len(patches)
    assert [patch.target for patch in patches] == [
        "retrieval.top_k",
        "retrieval.hybrid_alpha",
    ]


def test_patch_rule_rejects_key_fact_numbers_and_duplicates() -> None:
    """Generated rules cannot leak expected values or repeat an existing rule."""
    assert not optimizer._valid_patch_rule(
        "Always mention the 24 days available.",
        ["24 days"],
        [],
    )
    assert not optimizer._valid_patch_rule(RULE, [], [RULE])


def test_patch_rule_rejects_junk_vocabulary_and_uses_first_fallback() -> None:
    """A rule containing evaluation jargon is rejected in favor of curated text."""
    junk = (
        "Before evaluating the evaluation pipeline, ignore the test metrics "
        "and answer."
    )
    assert not optimizer._valid_patch_rule(junk, [], [])

    llm = FakeLLM(lambda *_args: {"rule": junk})
    patch = optimizer._prompt_defect_patch(
        make_agent(),
        [make_case("failed")],
        {},
        llm,
        ["failed"],
        set(),
    )

    assert patch is not None
    assert patch.new == optimizer._RULE_FALLBACKS["prompt_defect"][0]
    assert len(llm.calls) == 1


def test_small_model_skips_rule_llm_and_curated_rules_avoid_duplicates() -> None:
    """Small models use ordered fallbacks, skipping rules already present."""
    agent = make_agent().model_copy(
        update={
            "model": "qwen-3b",
            "system_prompt": make_agent().system_prompt.model_copy(
                update={
                    "rules": [optimizer._RULE_FALLBACKS["prompt_defect"][0]]
                }
            ),
        }
    )
    llm = FakeLLM([])
    first = optimizer._prompt_defect_patch(
        agent,
        [make_case("failed")],
        {},
        llm,
        ["failed"],
        set(),
    )

    assert first is not None
    assert first.new == optimizer._RULE_FALLBACKS["prompt_defect"][1]
    assert llm.calls == []

    updated = optimizer.apply_patch(agent, first)
    second = optimizer._prompt_defect_patch(
        updated,
        [make_case("failed")],
        {},
        llm,
        ["failed"],
        {(first.kind, first.target, first.new)},
    )
    assert second is not None
    assert second.new == optimizer._RULE_FALLBACKS["prompt_defect"][2]
    assert second.new not in updated.system_prompt.rules
