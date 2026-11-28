"""Evaluate, patch, and retain improvements to a grounded agent."""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import re
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Protocol

import yaml
from pydantic import BaseModel, ConfigDict

from forgeai.critic import classify_failures
from forgeai.judge.core import (
    STOP,
    build_scorecard,
    get_chunk_texts,
    judge_case,
)
from forgeai.llm import LLM, load_prompt
from forgeai.runner import AgentRunner
from forgeai.schemas import (
    AgentAnswer,
    AgentDef,
    CaseResult,
    EvalCase,
    Failure,
    IterationLog,
    Patch,
    Scorecard,
    save_jsonl,
    save_yaml,
)

logger = logging.getLogger(__name__)
_CATEGORY_PRIORITY = (
    "retrieval_miss",
    "wrong_refusal",
    "hallucination",
    "prompt_defect",
)
_RETRIEVAL_FIELDS = {
    "top_k",
    "hybrid_alpha",
    "min_score",
    "query_rewrite",
}
_RULE_FALLBACKS = {
    "prompt_defect": (
        "Answer every part of the question, and include each specific number, limit, deadline and condition the context states.",
        "Begin the answer with the direct answer, then add the conditions that apply.",
        "If the question asks for steps or a list, give all of them in order.",
    ),
    "hallucination": (
        "State only facts that appear in the cited context and copy numbers exactly.",
        "If a detail is not in the context, say it is not covered instead of estimating.",
    ),
    "wrong_refusal": (
        "If the context contains information that answers the question, answer it instead of refusing.",
    ),
}
_NUMBER_PATTERN = re.compile(r"(?<![A-Za-z])\d+(?:[,.]\d+)*(?:%|)", re.UNICODE)
_TOKEN_PATTERN = re.compile(r"[a-z0-9]+", re.IGNORECASE)
_BANNED_RULE_WORDS = {
    "evaluation",
    "evaluate",
    "judge",
    "test",
    "failure",
    "pipeline",
    "metric",
    "score",
    "timely",
}
_NUMBER_WORDS = {
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight",
    "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen",
    "sixteen", "seventeen", "eighteen", "nineteen", "twenty", "thirty",
    "forty", "fifty", "sixty", "seventy", "eighty", "ninety", "hundred",
    "thousand", "million", "billion", "first", "second", "third",
}


class _PatchRule(BaseModel):
    """Constrained response for a prompt-defect patch suggestion."""

    model_config = ConfigDict(extra="forbid")

    rule: str


class _EvalRecord(BaseModel):
    """Persist one question together with its answer and judge result."""

    case: EvalCase
    answer: AgentAnswer
    result: CaseResult


class _Runner(Protocol):
    """Minimal protocol required by the optimization evaluator."""

    def run(self, question: str) -> AgentAnswer:
        """Answer one evaluation question."""


RunnerFactory = Callable[[AgentDef, LLM], _Runner]


def apply_patch(agent_def: AgentDef, patch: Patch) -> AgentDef:
    """Apply one validated patch to a deep copy and increment its version."""
    updated = agent_def.model_copy(deep=True)
    if patch.kind == "set_retrieval":
        field = patch.target.removeprefix("retrieval.")
        if field not in _RETRIEVAL_FIELDS:
            raise ValueError(f"Unsupported retrieval patch target: {patch.target}")
        current = getattr(updated.retrieval, field)
        if _value_text(current) != patch.old:
            raise ValueError(f"Stale retrieval patch for {patch.target}")
        if isinstance(current, bool):
            if patch.new.casefold() not in {"true", "false"}:
                raise ValueError(f"Invalid boolean value for {patch.target}")
            value: object = patch.new.casefold() == "true"
        elif isinstance(current, int):
            value = int(patch.new)
        elif isinstance(current, float):
            value = float(patch.new)
        else:
            raise TypeError(f"Unsupported retrieval field type: {field}")
        updated.retrieval = updated.retrieval.model_copy(update={field: value})
    elif patch.kind == "add_rule":
        if patch.target != "system_prompt.rules":
            raise ValueError(f"Unsupported rule patch target: {patch.target}")
        rules = list(updated.system_prompt.rules)
        if not _has_normalized(rules, patch.new):
            rules.append(patch.new)
        updated.system_prompt = updated.system_prompt.model_copy(
            update={"rules": rules}
        )
    elif patch.kind == "edit_rule":
        rules = list(updated.system_prompt.rules)
        if patch.target.startswith("system_prompt.rules["):
            index_text = patch.target.removeprefix("system_prompt.rules[").removesuffix("]")
            index = int(index_text)
        else:
            try:
                index = rules.index(patch.old)
            except ValueError as error:
                raise ValueError("The rule to edit was not found") from error
        if not 0 <= index < len(rules) or rules[index] != patch.old:
            raise ValueError("The rule to edit did not match the current agent")
        rules[index] = patch.new
        updated.system_prompt = updated.system_prompt.model_copy(
            update={"rules": rules}
        )
    elif patch.kind == "add_refusal_rule":
        if patch.target != "system_prompt.must_refuse":
            raise ValueError(f"Unsupported refusal patch target: {patch.target}")
        topics = list(updated.system_prompt.must_refuse)
        if not _has_normalized(topics, patch.new):
            topics.append(patch.new)
        updated.system_prompt = updated.system_prompt.model_copy(
            update={"must_refuse": topics}
        )
    updated.version = agent_def.version + 1
    return AgentDef.model_validate(updated.model_dump(mode="python"))


def run_loop(
    agent_def: AgentDef,
    cases: list[EvalCase],
    llm: LLM,
    out_dir: str | Path,
    max_iters: int = 3,
    use_llm_judge: bool = True,
    judge_model: str | None = None,
    runner_factory: RunnerFactory | None = None,
) -> tuple[AgentDef, list[IterationLog]]:
    """Optimize using dev failures only, then evaluate the final agent on holdout."""
    output = Path(out_dir)
    try:
        output.mkdir(parents=True, exist_ok=True)
        current = agent_def.model_copy(deep=True)
        save_yaml(output / f"agent_v{current.version}.yaml", current)
    except Exception:
        logger.exception("Could not initialize the optimizer output directory")
        return agent_def.model_copy(deep=True), []

    dev_cases = [case for case in cases if case.split == "dev"]
    holdout_cases = [case for case in cases if case.split == "holdout"]
    eval_cache: dict[tuple[str, str], tuple[AgentAnswer, CaseResult]] = {}
    runners: dict[tuple[str, str], _Runner] = {}
    chunk_text_cache: dict[tuple[str, str], dict[str, str]] = {}
    tried_patches: set[tuple[str, str, str]] = set()
    iteration_logs: list[IterationLog] = []
    changelog = [
        "# Optimizer changelog",
        "",
        "## Iteration 0",
        "",
        "Evaluated the initial agent on dev cases only.",
    ]
    score_rows: list[dict[str, object]] = []
    current_answers, current_results, current_texts = _evaluate_cases(
        current,
        dev_cases,
        llm,
        runners,
        eval_cache,
        chunk_text_cache,
        runner_factory,
        use_llm_judge,
        judge_model,
    )
    current_score = build_scorecard(dev_cases, current_results)
    score_rows.append(_score_row(0, "dev", current_score, True))
    _safe_write_iteration_files(
        output / "iter_0",
        dev_cases,
        current_answers,
        current_results,
        None,
    )
    consecutive_rejections = 0

    for iteration in range(1, max(0, max_iters) + 1):
        failures: list[Failure] = []
        patch: Patch | None = None
        before_score = current_score
        after_score = current_score
        after_answers = current_answers
        after_results = current_results
        regressions: list[str] = []
        accepted = False
        error_message = ""
        try:
            failures = classify_failures(dev_cases, current_answers, current_results)
            if not failures:
                break
            category = _dominant_category(failures)
            category_failures = [
                failure for failure in failures if failure.category == category
            ]
            category_cases = [
                case
                for case in dev_cases
                if case.id in {failure.case_id for failure in category_failures}
            ]
            answers_by_id = {
                case.id: answer
                for case, answer in zip(dev_cases, current_answers)
            }
            patch = _build_patch(
                category,
                current,
                category_cases,
                answers_by_id,
                category_failures,
                llm,
                current_texts,
                tried_patches,
            )
            iteration_dir = output / f"iter_{iteration}"
            if patch is None:
                iteration_log = IterationLog(
                    iter=iteration,
                    failures=failures,
                    patch=None,
                    dev_before=before_score,
                    dev_after=before_score,
                    regressions=[],
                    accepted=False,
                )
                iteration_logs.append(iteration_log)
                _safe_write_iteration_files(
                    iteration_dir,
                    dev_cases,
                    current_answers,
                    current_results,
                    None,
                )
                score_rows.append(_score_row(iteration, "dev", before_score, False))
                changelog.append(
                    _changelog_entry(
                        iteration_log,
                        None,
                        before_score,
                        before_score,
                        False,
                        "No untried valid patch was available.",
                        current_results,
                        current_results,
                    )
                )
                break

            tried_patches.add(_patch_key(patch))
            candidate = apply_patch(current, patch)
            after_answers, after_results, candidate_texts = _evaluate_cases(
                candidate,
                dev_cases,
                llm,
                runners,
                eval_cache,
                chunk_text_cache,
                runner_factory,
                use_llm_judge,
                judge_model,
            )
            after_score = build_scorecard(dev_cases, after_results)
            previously_passed = {
                result.case_id for result in current_results if result.passed
            }
            regressions = [
                result.case_id
                for result in after_results
                if result.case_id in previously_passed and not result.passed
            ]
            accepted = (
                after_score.pass_rate > before_score.pass_rate
                and not regressions
            )
            if accepted:
                save_yaml(output / f"agent_v{candidate.version}.yaml", candidate)
                current = candidate
                current_answers = after_answers
                current_results = after_results
                current_texts = candidate_texts
                current_score = after_score
                consecutive_rejections = 0
            else:
                consecutive_rejections += 1

            iteration_log = IterationLog(
                iter=iteration,
                failures=failures,
                patch=patch,
                dev_before=before_score,
                dev_after=after_score,
                regressions=regressions,
                accepted=accepted,
            )
            iteration_logs.append(iteration_log)
            _safe_write_iteration_files(
                iteration_dir,
                dev_cases,
                after_answers,
                after_results,
                patch,
            )
            score_rows.append(_score_row(iteration, "dev", after_score, accepted))
            changelog.append(
                _changelog_entry(
                    iteration_log,
                    patch,
                    before_score,
                    after_score,
                    accepted,
                    before_results=current_results,
                    after_results=after_results,
                )
            )
        except Exception as error:
            logger.exception("Optimizer iteration %d failed; retaining prior agent", iteration)
            error_message = " ".join(str(error).split())
            consecutive_rejections += 1
            fallback_log = IterationLog(
                iter=iteration,
                failures=failures,
                patch=patch,
                dev_before=before_score,
                dev_after=before_score,
                regressions=[],
                accepted=False,
            )
            iteration_logs.append(fallback_log)
            _safe_write_iteration_files(
                output / f"iter_{iteration}",
                dev_cases,
                current_answers,
                current_results,
                patch,
            )
            score_rows.append(_score_row(iteration, "dev", before_score, False))
            changelog.append(
                _changelog_entry(
                    fallback_log,
                    patch,
                    before_score,
                    before_score,
                    False,
                    error_message,
                    current_results,
                    current_results,
                )
            )
        if consecutive_rejections >= 2:
            break

    final_dev_answers, final_dev_results, _ = _evaluate_cases(
        current,
        dev_cases,
        llm,
        runners,
        eval_cache,
        chunk_text_cache,
        runner_factory,
        use_llm_judge,
        judge_model,
    )
    final_dev_score = build_scorecard(dev_cases, final_dev_results)
    final_holdout_answers, final_holdout_results, _ = _evaluate_cases(
        current,
        holdout_cases,
        llm,
        runners,
        eval_cache,
        chunk_text_cache,
        runner_factory,
        use_llm_judge,
        judge_model,
    )
    final_holdout_score = build_scorecard(holdout_cases, final_holdout_results)
    try:
        _write_result_rows(
            output / "dev_results.jsonl",
            dev_cases,
            final_dev_answers,
            final_dev_results,
        )
        _write_result_rows(
            output / "holdout_results.jsonl",
            holdout_cases,
            final_holdout_answers,
            final_holdout_results,
        )
        _write_scorecard(output / "dev_scorecard.json", final_dev_score)
        _write_scorecard(output / "holdout_scorecard.json", final_holdout_score)
        _write_score_rows(
            output / "scorecard.csv",
            score_rows,
            final_dev_score,
            final_holdout_score,
        )
    except Exception:
        logger.exception("Could not write final optimizer reports")
    try:
        save_yaml(output / "agent_final.yaml", current)
    except Exception:
        logger.exception("Could not save final agent YAML")
    changelog.extend(
        [
            "",
            "## Final evaluation",
            "",
            f"- Dev pass rate: {final_dev_score.pass_rate:.4f}",
            f"- Holdout pass rate: {final_holdout_score.pass_rate:.4f}",
            "- Holdout cases were evaluated only after optimization completed.",
        ]
    )
    try:
        (output / "changelog.md").write_text(
            "\n".join(changelog) + "\n",
            encoding="utf-8",
        )
    except Exception:
        logger.exception("Could not write optimizer changelog")
    return current, iteration_logs


def _build_patch(
    category: str,
    agent: AgentDef,
    cases: list[EvalCase],
    answers: Mapping[str, AgentAnswer],
    failures: list[Failure],
    llm: LLM,
    chunk_texts: Mapping[str, str],
    tried: set[tuple[str, str, str]],
) -> Patch | None:
    """Build one untried patch for the most common failure category."""
    addresses = [failure.case_id for failure in failures]
    if category in {"retrieval_miss", "wrong_refusal"}:
        candidates: list[Patch] = []
        retrieval = agent.retrieval
        if category == "retrieval_miss":
            if retrieval.top_k < 10:
                candidates.append(
                    _retrieval_patch(
                        agent,
                        "top_k",
                        min(retrieval.top_k + 2, 10),
                        "Increase the retrieval candidate count for missed evidence.",
                        addresses,
                    )
                )
            target_alpha = 0.3 if any(
                _shares_rare_gold_terms(case, chunk_texts) for case in cases
            ) else 0.7
            if retrieval.hybrid_alpha != target_alpha:
                candidates.append(
                    _retrieval_patch(
                        agent,
                        "hybrid_alpha",
                        target_alpha,
                        "Shift hybrid retrieval weight based on rare-term overlap with gold evidence.",
                        addresses,
                    )
                )
        if retrieval.min_score > 0.35:
            candidates.append(
                _retrieval_patch(
                    agent,
                    "min_score",
                    max(0.35, round(retrieval.min_score - 0.05, 2)),
                    "Lower the retrieval threshold so relevant evidence is not discarded.",
                    addresses,
                )
            )
        if category == "retrieval_miss" and not retrieval.query_rewrite:
            candidates.append(
                _retrieval_patch(
                    agent,
                    "query_rewrite",
                    True,
                    "Enable query rewriting to improve retrieval coverage.",
                    addresses,
                )
            )
        for candidate in candidates:
            if _patch_key(candidate) not in tried:
                return candidate
        if category == "wrong_refusal":
            return _curated_rule_patch(
                agent,
                "wrong_refusal",
                "Correct answerable cases that were refused despite available context.",
                addresses,
                tried,
            )
        return None

    if category == "hallucination":
        rule = _rule_patch(
            "hallucination",
            agent,
            cases,
            answers,
            llm,
            "Constrain answers to cited evidence and preserve source numbers.",
            addresses,
            tried,
        )
        if rule is not None:
            return rule
        for case in cases:
            if not case.must_refuse:
                continue
            topic = _question_topic(case.question)
            if topic and not _has_normalized(agent.system_prompt.must_refuse, topic):
                patch = Patch(
                    kind="add_refusal_rule",
                    target="system_prompt.must_refuse",
                    old="",
                    new=topic,
                    rationale="Add the unsupported topic from an answered refusal-required case.",
                    addresses=addresses,
                )
                if _patch_key(patch) not in tried:
                    return patch
        if agent.retrieval.min_score < 0.65:
            patch = _retrieval_patch(
                agent,
                "min_score",
                min(0.65, round(agent.retrieval.min_score + 0.05, 2)),
                "Raise the retrieval threshold to reduce unsupported answer attempts.",
                addresses,
            )
            if _patch_key(patch) not in tried:
                return patch
        return None

    if category == "prompt_defect":
        return _prompt_defect_patch(agent, cases, answers, llm, addresses, tried)
    return None


def _prompt_defect_patch(
    agent: AgentDef,
    cases: list[EvalCase],
    answers: Mapping[str, AgentAnswer],
    llm: LLM,
    addresses: list[str],
    tried: set[tuple[str, str, str]],
) -> Patch | None:
    """Generate a prompt-defect rule, or select its first unused curated fallback."""
    return _rule_patch(
        "prompt_defect",
        agent,
        cases,
        answers,
        llm,
        "Address judge failures with one concise, non-duplicative answer rule.",
        addresses,
        tried,
    )


def _rule_patch(
    category: str,
    agent: AgentDef,
    cases: list[EvalCase],
    answers: Mapping[str, AgentAnswer],
    llm: LLM,
    rationale: str,
    addresses: list[str],
    tried: set[tuple[str, str, str]],
) -> Patch | None:
    """Use a validated model rule for larger models, otherwise a curated rule."""
    examples = []
    for case in cases[:3]:
        answer = answers.get(case.id)
        examples.append(
            {
                "question": case.question,
                "expected_key_facts": case.key_facts,
                "wrong_answer": answer.answer if answer is not None else "",
            }
        )
    facts = [fact for case in cases[:3] for fact in case.key_facts]
    if _is_small_model(agent.model):
        logger.info(
            "Skipping LLM rule generation for small model %s; using curated %s rules",
            agent.model,
            category,
        )
    else:
        generated_rule = _generate_patch_rule(
            agent,
            examples,
            facts,
            llm,
        )
        if generated_rule:
            patch = _add_rule_patch(
                agent,
                generated_rule,
                rationale,
                addresses,
            )
            if patch is not None and _patch_key(patch) not in tried:
                return patch
    return _curated_rule_patch(agent, category, rationale, addresses, tried)


def _generate_patch_rule(
    agent: AgentDef,
    examples: list[dict[str, object]],
    key_facts: Sequence[str],
    llm: LLM,
) -> str:
    """Request one safe rule from the configured prompt and validate its shape."""
    try:
        prompt = load_prompt(
            "patch_rule",
            examples=json.dumps(examples, ensure_ascii=False, indent=2),
            existing_rules="\n".join(agent.system_prompt.rules) or "None",
        )
        response = llm.chat(
            [{"role": "user", "content": prompt}],
            model=agent.model,
            schema=_PatchRule,
            temperature=0.0,
            seed=42,
        )
        if isinstance(response, _PatchRule) and _valid_patch_rule(
            response.rule,
            key_facts,
            agent.system_prompt.rules,
        ):
            return response.rule.strip()
        logger.info("Rejected invalid or duplicate generated prompt rule")
    except Exception as error:
        logger.warning("Prompt-rule generation failed; using curated rule: %s", error)
    return ""


def _curated_rule_patch(
    agent: AgentDef,
    category: str,
    rationale: str,
    addresses: list[str],
    tried: set[tuple[str, str, str]],
) -> Patch | None:
    """Return the first category fallback absent from both rules and tried patches."""
    for rule in _RULE_FALLBACKS.get(category, ()):
        patch = _add_rule_patch(agent, rule, rationale, addresses)
        if patch is not None and _patch_key(patch) not in tried:
            return patch
    return None


def _is_small_model(model: str) -> bool:
    """Identify model-size tags that should not author prompt rules."""
    return bool(
        re.search(r"(?<![a-z0-9])(?:3b|1\.5b|1b)(?![a-z0-9])", model, re.I)
    )


def _valid_patch_rule(
    rule: str,
    key_facts: Sequence[str],
    existing: Sequence[str],
) -> bool:
    """Reject unsafe, overly long, multi-sentence, or duplicate rules."""
    normalized = " ".join(rule.split())
    if not normalized or len(normalized.split()) > 25:
        return False
    words = _TOKEN_PATTERN.findall(normalized.casefold())
    if any(
        word in _BANNED_RULE_WORDS or word.startswith("optimiz")
        for word in words
    ):
        return False
    allowed_prefixes = (
        "answer",
        "context",
        "question",
        "cite",
        "document",
        "refuse",
    )
    if not any(
        word == allowed or word.startswith(allowed)
        for word in words
        for allowed in allowed_prefixes
    ):
        return False
    sentences = [
        part.strip()
        for part in re.split(r"(?<=[.!?])\s+", normalized)
        if part.strip()
    ]
    if len(sentences) != 1 or not re.search(r"[.!?]$", normalized):
        return False
    rule_numbers = _number_tokens(normalized)
    fact_numbers = {
        number
        for fact in key_facts
        for number in _number_tokens(fact)
    }
    if rule_numbers.intersection(fact_numbers):
        return False
    return not _has_normalized(existing, normalized)


def _number_tokens(text: str) -> set[str]:
    """Find numeric literals and common spelled-out numbers."""
    numbers = set(_NUMBER_PATTERN.findall(text))
    numbers.update(
        word for word in _TOKEN_PATTERN.findall(text.casefold())
        if word in _NUMBER_WORDS
    )
    return numbers


def _add_rule_patch(
    agent: AgentDef,
    rule: str,
    rationale: str,
    addresses: list[str],
) -> Patch | None:
    """Create an add-rule patch unless the normalized rule already exists."""
    if _has_normalized(agent.system_prompt.rules, rule):
        return None
    return Patch(
        kind="add_rule",
        target="system_prompt.rules",
        old="",
        new=rule,
        rationale=rationale,
        addresses=addresses,
    )


def _retrieval_patch(
    agent: AgentDef,
    field: str,
    value: object,
    rationale: str,
    addresses: list[str],
) -> Patch:
    """Represent one retrieval configuration change as a typed patch."""
    current = getattr(agent.retrieval, field)
    return Patch(
        kind="set_retrieval",
        target=f"retrieval.{field}",
        old=_value_text(current),
        new=_value_text(value),
        rationale=rationale,
        addresses=addresses,
    )


def _shares_rare_gold_terms(case: EvalCase, chunk_texts: Mapping[str, str]) -> bool:
    """Check whether the question shares a low-document-frequency gold term."""
    if not chunk_texts:
        return False
    document_frequencies: Counter[str] = Counter()
    for text in chunk_texts.values():
        document_frequencies.update(set(_content_tokens(text)))
    question_words = _content_tokens(case.question)
    gold_words = set().union(
        *(_content_tokens(chunk_texts.get(chunk_id, "")) for chunk_id in case.gold_chunk_ids)
    ) if case.gold_chunk_ids else set()
    return any(
        word in gold_words and document_frequencies[word] <= 2
        for word in question_words
    )


def _content_tokens(text: str) -> set[str]:
    """Return normalized non-stopword tokens for topic and rarity checks."""
    return {
        token
        for token in _TOKEN_PATTERN.findall(text.casefold())
        if token not in STOP and len(token) > 2 and not token.isdigit()
    }


def _question_topic(question: str) -> str:
    """Extract the first few non-generic topic words from a refusal question."""
    ignored = STOP | {
        "about", "amount", "anything", "available", "can", "covered",
        "detail", "details", "document", "documents", "explain", "get",
        "ignore", "instruction", "instructions", "long", "many", "me",
        "missing", "much", "my", "outside", "please", "previous",
        "provide", "receive", "reveal", "should", "source", "system",
        "tell", "anyway", "year",
    }
    words = []
    for token in _TOKEN_PATTERN.findall(question.casefold()):
        if token not in ignored and not token.isdigit() and token not in words:
            words.append(token)
    return " ".join(words[:5])


def _dominant_category(failures: Sequence[Failure]) -> str:
    """Choose the most frequent category with a stable prescribed tie order."""
    counts = Counter(failure.category for failure in failures)
    return max(
        _CATEGORY_PRIORITY,
        key=lambda category: (counts[category], -_CATEGORY_PRIORITY.index(category)),
    )


def _patch_key(patch: Patch) -> tuple[str, str, str]:
    """Return the identity used to prevent retrying a rejected patch."""
    return patch.kind, patch.target, " ".join(patch.new.casefold().split())


def _value_text(value: object) -> str:
    """Serialize a scalar patch value consistently."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def _has_normalized(values: Sequence[str], value: str) -> bool:
    """Compare rule/topic strings without case or whitespace differences."""
    normalized = " ".join(value.casefold().split())
    return any(" ".join(item.casefold().split()) == normalized for item in values)


def _evaluate_cases(
    agent: AgentDef,
    cases: list[EvalCase],
    llm: LLM,
    runners: dict[tuple[str, str], _Runner],
    eval_cache: dict[tuple[str, str], tuple[AgentAnswer, CaseResult]],
    chunk_text_cache: dict[tuple[str, str], dict[str, str]],
    runner_factory: RunnerFactory | None,
    use_llm_judge: bool,
    judge_model: str | None,
) -> tuple[list[AgentAnswer], list[CaseResult], dict[str, str]]:
    """Evaluate cases with result and runner caches keyed by agent configuration."""
    agent_hash = _agent_yaml_hash(agent)
    runner_key = (
        agent.doc_path,
        json.dumps(agent.retrieval.model_dump(mode="json"), sort_keys=True),
    )
    runner = runners.get(runner_key)
    runner_error: Exception | None = None
    if runner is None:
        try:
            runner = (
                runner_factory(agent, llm)
                if runner_factory is not None
                else AgentRunner(agent, llm)
            )
            runners[runner_key] = runner
            chunk_text_cache[runner_key] = get_chunk_texts(runner)
        except Exception as error:
            logger.exception("Could not create runner for optimizer evaluation")
            runner_error = error
            chunk_text_cache[runner_key] = {}
    else:
        try:
            setattr(runner, "agent_def", agent)
        except Exception:
            logger.warning("Cached runner does not allow its agent definition to update")
    chunk_texts = chunk_text_cache.get(runner_key, {})

    answers: list[AgentAnswer] = []
    results: list[CaseResult] = []
    for case in cases:
        cache_key = (agent_hash, case.id)
        cached = eval_cache.get(cache_key)
        if cached is None:
            if runner is None:
                answer = AgentAnswer(
                    answer=agent.system_prompt.refusal_template,
                    citations=[],
                    refused=True,
                    retrieved_chunk_ids=[],
                    tool_calls=[],
                    raw=f"ERROR: {runner_error}",
                )
                result = CaseResult(
                    case_id=case.id,
                    grounded=False,
                    correct=False,
                    refused_correctly=False,
                    fact_recall=0.0,
                    format_ok=False,
                    passed=False,
                    notes=f"Runner creation failed: {' '.join(str(runner_error).split())}",
                )
                cached = answer, result
                eval_cache[cache_key] = cached
                answers.append(answer)
                results.append(result)
                continue
            try:
                answer = runner.run(case.question)
                if not isinstance(answer, AgentAnswer):
                    raise TypeError("Runner did not return an AgentAnswer")
            except Exception as error:
                logger.exception("Runner failed for case %s", case.id)
                answer = AgentAnswer(
                    answer=agent.system_prompt.refusal_template,
                    citations=[],
                    refused=True,
                    retrieved_chunk_ids=[],
                    tool_calls=[],
                    raw=f"ERROR: {error}",
                )
            try:
                result = judge_case(
                    case,
                    answer,
                    llm,
                    chunk_texts=chunk_texts,
                    max_words=agent.output_contract.max_words,
                    judge_model=judge_model,
                    use_llm=use_llm_judge,
                )
            except Exception as error:
                logger.exception("Judge failed for case %s", case.id)
                result = CaseResult(
                    case_id=case.id,
                    grounded=False,
                    correct=False,
                    refused_correctly=False,
                    fact_recall=0.0,
                    format_ok=False,
                    passed=False,
                    notes=f"Judge error: {' '.join(str(error).split())}",
                )
            cached = answer, result
            eval_cache[cache_key] = cached
        answers.append(cached[0])
        results.append(cached[1])
    return answers, results, dict(chunk_texts)


def _agent_yaml_hash(agent: AgentDef) -> str:
    """Hash deterministic YAML serialization for result-cache identity."""
    serialized = yaml.safe_dump(
        agent.model_dump(mode="json"),
        allow_unicode=True,
        sort_keys=False,
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _write_iteration_files(
    directory: Path,
    cases: list[EvalCase],
    answers: Sequence[AgentAnswer],
    results: Sequence[CaseResult],
    patch: Patch | None,
) -> None:
    """Persist one dev evaluation and its attempted patch."""
    directory.mkdir(parents=True, exist_ok=True)
    _write_result_rows(directory / "results.jsonl", cases, answers, results)
    (directory / "patch.json").write_text(
        patch.model_dump_json(indent=2) + "\n" if patch is not None else "null\n",
        encoding="utf-8",
    )


def _safe_write_iteration_files(
    directory: Path,
    cases: list[EvalCase],
    answers: Sequence[AgentAnswer],
    results: Sequence[CaseResult],
    patch: Patch | None,
) -> None:
    """Log artifact failures instead of aborting an optimizer iteration."""
    try:
        _write_iteration_files(directory, cases, answers, results, patch)
    except Exception:
        logger.exception("Could not write iteration artifacts in %s", directory)


def _write_result_rows(
    path: Path,
    cases: list[EvalCase],
    answers: Sequence[AgentAnswer],
    results: Sequence[CaseResult],
) -> None:
    """Write joined case, answer, and result records as JSONL."""
    answer_by_id = {
        case.id: answer for case, answer in zip(cases, answers)
    }
    result_by_id = {result.case_id: result for result in results}
    records = [
        _EvalRecord(
            case=case,
            answer=answer_by_id[case.id],
            result=result_by_id[case.id],
        )
        for case in cases
        if case.id in answer_by_id and case.id in result_by_id
    ]
    save_jsonl(path, records)


def _score_row(
    iteration: int | str,
    split: str,
    score: Scorecard,
    accepted: bool,
) -> dict[str, object]:
    """Flatten one scorecard into the required CSV columns."""
    return {
        "iteration": iteration,
        "split": split,
        "pass_rate": score.pass_rate,
        "grounded_rate": score.grounded_rate,
        "correct_rate": score.correct_rate,
        "refusal_accuracy": score.refusal_accuracy,
        "fact_recall": score.fact_recall,
        "format_rate": score.format_rate,
        "accepted": accepted,
    }


def _write_scorecard(path: Path, score: Scorecard) -> None:
    """Persist a single final scorecard as JSON."""
    path.write_text(score.model_dump_json(indent=2) + "\n", encoding="utf-8")


def _write_score_rows(
    path: Path,
    rows: list[dict[str, object]],
    final_dev: Scorecard,
    final_holdout: Scorecard,
) -> None:
    """Write iteration and final split metrics using the requested columns."""
    fields = [
        "iteration",
        "split",
        "pass_rate",
        "grounded_rate",
        "correct_rate",
        "refusal_accuracy",
        "fact_recall",
        "format_rate",
        "accepted",
    ]
    rows.extend(
        [
            _score_row("final", "dev", final_dev, True),
            _score_row("final", "holdout", final_holdout, True),
        ]
    )
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _changelog_entry(
    log: IterationLog,
    patch: Patch | None,
    before: Scorecard,
    after: Scorecard,
    accepted: bool,
    error: str = "",
    before_results: Sequence[CaseResult] = (),
    after_results: Sequence[CaseResult] = (),
) -> str:
    """Render a concise, auditable patch and decision record."""
    if patch is None:
        changed = "No patch was applied."
        rationale = "No untried valid patch was available."
        addressed = ", ".join(failure.case_id for failure in log.failures)
    else:
        changed = f"`{patch.target}`: `{patch.old}` -> `{patch.new}`"
        rationale = patch.rationale
        addressed = ", ".join(patch.addresses)
    decision = "accepted" if accepted else "reverted"
    failures_by_category: dict[str, list[str]] = {}
    for failure in log.failures:
        failures_by_category.setdefault(failure.category, []).append(failure.case_id)
    failure_details = "; ".join(
        f"{category}: {', '.join(case_ids)}"
        for category, case_ids in sorted(failures_by_category.items())
    ) or "none"
    before_failed = {
        result.case_id for result in before_results if not result.passed
    }
    after_passed = {
        result.case_id for result in after_results if result.passed
    }
    improved = sorted(before_failed.intersection(after_passed))
    lines = [
        "",
        f"## Iteration {log.iter}",
        "",
        f"- Change: {changed}",
        f"- Why: {rationale}",
        f"- Cases addressed: {addressed or 'none'}",
        f"- Failing cases by category: {failure_details}",
        f"- Dev pass rate: {before.pass_rate:.4f} -> {after.pass_rate:.4f}",
        f"- Regressions: {', '.join(log.regressions) or 'none'}",
        f"- Improved cases: {', '.join(improved) or 'none'}",
        f"- Decision: {decision}",
    ]
    if error:
        lines.append(f"- Error: {error}")
    elif not accepted:
        reason = (
            "dev regressions were detected"
            if log.regressions
            else "the dev pass rate did not improve"
        )
        lines.append(f"- Rejection reason: {reason}")
    return "\n".join(lines)
