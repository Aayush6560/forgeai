"""Brief clarification, requirement synthesis, and intake persistence."""

import logging
import math
import re
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel
from rich.console import Console
from rich.prompt import Prompt

from forgeai.llm import LLM, load_prompt
from forgeai.schemas import (
    Brief,
    DocInventoryItem,
    IntakeQuestions,
    QuestionAnswer,
    Requirements,
    TopicGround,
)

logger = logging.getLogger(__name__)
MAX_QUESTIONS = 5
MAX_MUST_ANSWER_TOPICS = 8
MIN_QUESTIONS_BEFORE_FOLLOWUP = 3
QUESTION_SIMILARITY_THRESHOLD = 0.85
DEFAULT_AUTO_ANSWER = (
    "Not specified; assuming the assistant should only use the provided documents."
)
_QUESTION_DOCUMENT_MARKER = re.compile(
    r"\b(?:documents?|provided materials|source materials)\b", re.IGNORECASE
)
_FACT_SEEKING_QUESTION = re.compile(
    r"\b(?:how many|how much|who gets|what is the amount|what is the number)\b",
    re.IGNORECASE,
)
_QUESTION_DECISION_CUE = re.compile(
    r"\b(?:should|would|prefer|choose|include|exclude|cover|handle|answer|"
    r"limit|decline|refuse|escalate|refer|handoff|hand-off|use|serve|allow|"
    r"provide|in scope|out of scope)\b",
    re.IGNORECASE,
)
_QUESTION_DECISION_DIMENSION = re.compile(
    r"\b(?:assistant|scope|audience|tone|decline|refuse|escalate|refer|"
    r"handoff|hand-off|out of scope|in scope|length|words|concise|brief|"
    r"detailed|short|long)\b",
    re.IGNORECASE,
)
_DECISION_AREAS = ("audience", "tone", "escalation/handoff", "response length")
_AUDIENCE_MARKER = re.compile(
    r"\b(?:audience|(?:shore|office|field|remote|all|new|existing)?\s*"
    r"(?:staff|employees|workers|managers|users|customers|clients))\b",
    re.IGNORECASE,
)
_TONE_MARKER = re.compile(
    r"\b(?:tone|style|formal|friendly|casual|conversational|empathetic|"
    r"professional|neutral|warm)\b",
    re.IGNORECASE,
)
_ESCALATION_MARKER = re.compile(
    r"\b(?:escalat\w*|hand[\s-]?off|refer\w*|transfer\w*|contact\s+hr)\b",
    re.IGNORECASE,
)
_RESPONSE_LENGTH_MARKER = re.compile(
    r"\b(?:response length|length|concise|brief|detailed|short|long|"
    r"word limit|words)\b",
    re.IGNORECASE,
)
_DECISION_FRAME = re.compile(
    r"^(?:default|assum(?:e|ing)|decline|refuse|only|use|answer|include|"
    r"exclude|refer|escalate|suggest|limit|keep|prefer|treat|set)\b|"
    r"\b(?:assistant|scope|audience|tone)\b.{0,100}\b"
    r"(?:should|must|default|assume|only|decline|refuse|use|refer|escalate)\b",
    re.IGNORECASE,
)
_FACTUAL_CLAIM = re.compile(
    r"\d|%|\b(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|"
    r"twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|"
    r"twenty|hundred|thousand)\b|"
    r"\b(?:system|software|portal|platform|database|procedure|process|workflow)\b|"
    r"\b(?:policy|documents?)\s+(?:says|states|requires|allows|provides|"
    r"specifies)\b",
    re.IGNORECASE,
)
_REFUSAL_MARKER = re.compile(
    r"\b(?:decline|refuse|not answer|do not answer|don't answer|out of scope|"
    r"exclude|must not|should not handle|not handle)\b",
    re.IGNORECASE,
)
_GENERIC_DOCUMENT_TERMS = {
    "about", "after", "again", "against", "all", "also", "am", "among", "an",
    "and", "any", "are", "around", "as", "assistant", "at", "available", "be",
    "because", "been", "before", "being", "between", "both", "but", "by", "can",
    "company", "cover", "could", "describe", "did", "do", "does", "document",
    "documents", "down", "during", "each", "employee", "employees", "few", "for",
    "from", "further", "had", "has", "have", "having", "here", "how", "information",
    "into", "its", "itself", "just", "more", "most", "nor", "not", "off", "once",
    "only", "other", "out", "over", "own", "policy", "policies", "provided",
    "rule", "rules", "same", "should", "some", "staff", "such", "than", "that",
    "their", "theirs", "them", "then", "there", "these", "they", "this", "those",
    "through", "too", "under", "until", "upon", "very", "was", "were", "what",
    "when", "where", "which", "while", "who", "whom", "why", "will", "with",
    "would", "your",
}
_GENERIC_AUDIENCE_TOPIC_TERMS = {
    "our", "your", "their", "my", "we", "us", "you", "they", "them",
    "employee", "employees", "user", "users", "staff", "team", "teams",
    "company", "companies", "assistant", "assistance", "help", "support",
    "questions", "people", "a", "an", "the", "of", "to", "for", "and",
    "or", "in", "on", "with", "as", "at", "by", "from",
}
_GENERIC_REFUSAL_TERMS = _GENERIC_DOCUMENT_TERMS | {
    "anything", "covered", "outside", "question", "questions", "request",
    "requests", "topic", "topics", "unsupported",
} | _GENERIC_AUDIENCE_TOPIC_TERMS
_PLACEHOLDER_LIST_ITEMS = {"none", "n/a", "nothing"}
_GENERIC_SCOPE_TOPIC_TERMS = _GENERIC_DOCUMENT_TERMS | _GENERIC_AUDIENCE_TOPIC_TERMS | {
    "answer", "answers", "general", "hr", "human", "policy", "policies",
    "question", "questions", "query", "queries", "resource", "resources",
}
_BRIEF_COVERAGE_GENERIC_TERMS = _GENERIC_DOCUMENT_TERMS | _GENERIC_AUDIENCE_TOPIC_TERMS | {
    "answer", "answers", "also", "assistant", "employee", "employees",
    "get", "gets", "got", "help", "include", "including", "need", "people",
    "person", "provide", "receive", "received", "receives", "should", "shore",
    "staff", "tell", "tells", "they", "what", "will", "hr", "human",
    "build", "create", "make", "design", "develop", "generate", "internal", "external", "best", "good",
    "question", "questions",
}
_TOPIC_IMPERATIVE_PREFIX = re.compile(
    r"^(?:look\s+up|find|check|calculate|compute|explain|tell|give|show|list|"
    r"get|answer|help|provide|understand|see|know|identify|estimate)"
    r"(?=\b)(?:\s+|[,;:]\s*|$)",
    re.IGNORECASE,
)
_BRIEF_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
_BRIEF_CLAUSE_SPLIT = re.compile(
    r"\s+and\s+also\s+|\s*,\s*including\s+|\s+also\s+|;",
    re.IGNORECASE,
)
_EXPLICIT_LIST_MARKER = re.compile(r"\b(?:including|such as)\s+([^.;!?]+)", re.I)
_AUDIENCE_CUT_MARKER = re.compile(
    r"\s+(?:seeking|who|that|looking)\b|,",
    re.IGNORECASE,
)
console = Console()
IntakeMode = Literal["interactive", "answers_file", "auto"]


class _DocumentTopicAreas(BaseModel):
    """Topic phrases extracted for one inventory document."""

    path: str
    topics: list[str]


class _IntakeTopicExtraction(BaseModel):
    """Brief topics and per-document subject areas extracted for intake."""

    brief_topics: list[str]
    document_topics: list[_DocumentTopicAreas]


def generate_questions(
    brief: Brief,
    inventory: list[DocInventoryItem],
    llm: LLM,
) -> list[str]:
    """Generate, de-duplicate, and cap high-impact clarification questions."""
    prompt = _question_prompt(
        brief,
        inventory,
        additional_areas=[],
        existing_questions=[],
    )
    result = llm.chat(
        [{"role": "user", "content": prompt}],
        schema=IntakeQuestions,
    )
    questions = _validated_questions(result, inventory)
    questions = _semantic_deduplicate(questions, llm)

    if len(questions) < MIN_QUESTIONS_BEFORE_FOLLOWUP:
        additional_areas = _unanswered_decision_areas(brief, questions)
        if additional_areas and len(questions) < MAX_QUESTIONS:
            followup_prompt = _question_prompt(
                brief,
                inventory,
                additional_areas=additional_areas,
                existing_questions=questions,
            )
            followup_result = llm.chat(
                [{"role": "user", "content": followup_prompt}],
                schema=IntakeQuestions,
            )
            additions = [
                question
                for question in _validated_questions(followup_result, inventory)
                if any(
                    _question_covers_area(question, area)
                    for area in additional_areas
                )
            ]
            questions = _semantic_deduplicate(
                _deduplicate_exact([*questions, *additions])[:MAX_QUESTIONS],
                llm,
            )
    return questions[:MAX_QUESTIONS]


def collect_answers(
    questions: list[str],
    mode: IntakeMode,
    *,
    brief: Brief | None = None,
    inventory: list[DocInventoryItem] | None = None,
    llm: LLM | None = None,
    answers_path: str | Path | None = None,
) -> list[QuestionAnswer]:
    """Collect user answers interactively, from YAML, or with LLM assumptions."""
    questions = questions[:MAX_QUESTIONS]
    if mode == "interactive":
        answers: list[QuestionAnswer] = []
        for index, question in enumerate(questions, start=1):
            console.print(f"[bold]Question {index}/{len(questions)}:[/] {question}")
            answer = Prompt.ask("Your answer", default="").strip()
            answers.append(
                QuestionAnswer(
                    question=question,
                    answer=answer,
                    assumed=not bool(answer),
                )
            )
        return answers

    if mode == "answers_file":
        if answers_path is None:
            raise ValueError("answers_path is required for answers_file mode")
        loaded = yaml.safe_load(Path(answers_path).read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError("answers file must contain a YAML mapping")
        return [
            _answer_from_mapping(loaded, index, question)
            for index, question in enumerate(questions)
        ]

    if mode == "auto":
        if brief is None or inventory is None or llm is None:
            raise ValueError("auto mode requires brief, inventory, and llm")
        results: list[QuestionAnswer] = []
        for question in questions:
            prompt = load_prompt(
                "intake_auto_answer",
                brief=brief.text,
                inventory=_format_inventory(inventory),
                question=question,
            )
            result = llm.chat(
                [{"role": "user", "content": prompt}],
                schema=QuestionAnswer,
            )
            if not isinstance(result, QuestionAnswer):
                raise TypeError("LLM did not return a validated question answer")
            answer = " ".join(result.answer.split())
            if not _is_decision_only(answer):
                logger.warning(
                    "Discarding non-decision auto-answer for question: %s",
                    question,
                )
                answer = DEFAULT_AUTO_ANSWER
            results.append(
                QuestionAnswer(question=question, answer=answer, assumed=True)
            )
        return results

    raise ValueError(f"Unsupported intake mode: {mode}")


def write_requirements(
    brief: Brief,
    inventory: list[DocInventoryItem],
    qa: list[QuestionAnswer],
    llm: LLM,
) -> Requirements:
    """Synthesize requirements and validate their constrained list fields."""
    bounded_qa = qa[:MAX_QUESTIONS]
    try:
        brief_topics, document_topics = _extract_intake_topics(
            brief,
            inventory,
            llm,
        )
    except Exception as error:
        logger.warning(
            "Intake topic extraction failed; applying deterministic brief coverage: %s",
            error,
            exc_info=True,
        )
        brief_topics, document_topics = [], []
    prompt = load_prompt(
        "requirements_write",
        brief=brief.text,
        inventory=_format_inventory(inventory),
        topics=_format_extracted_topics(brief_topics, document_topics),
        qa=yaml.safe_dump(
            [item.model_dump(mode="json") for item in bounded_qa],
            allow_unicode=True,
            sort_keys=False,
        ),
    )
    result = llm.chat(
        [{"role": "user", "content": prompt}],
        schema=Requirements,
    )
    if not isinstance(result, Requirements):
        raise TypeError("LLM did not return validated requirements")

    normalized_requirements = Requirements.model_validate(
        result.model_dump(mode="python")
        | {
            "qa": [item.model_dump(mode="python") for item in bounded_qa],
        }
    )
    return _postprocess_requirements(
        normalized_requirements,
        brief=brief,
        brief_topics=brief_topics,
        document_topics=document_topics,
        inventory=inventory,
    )


def save_requirements(
    req: Requirements,
    out_dir: str | Path,
    grounds: list[TopicGround] | None = None,
) -> None:
    """Save machine-readable JSON and a readable Markdown requirements report."""
    output = Path(out_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "requirements.json").write_text(
        req.model_dump_json(indent=2) + "\n",
        encoding="utf-8",
    )
    sections = [
        "# Requirements",
        "",
        "## Scope",
        req.scope or "Not specified.",
        "",
        "## Audience",
        req.audience or "Not specified.",
        "",
        "## Tone",
        req.tone or "Not specified.",
        "",
        "## Must answer",
        _markdown_list(req.must_answer),
        "",
        "## Must refuse",
        _markdown_list(req.must_refuse),
        "",
        "## Assumptions",
        _markdown_list(req.assumptions),
        "",
        "## Open gaps",
        _markdown_list(req.open_gaps),
        "",
        "## Clarification answers",
        (
            "\n".join(
                f"- **{item.question}** {item.answer or '(assumed default)'}"
                f"{' _(assumed)_' if item.assumed else ''}"
                for item in req.qa
            )
            or "- None"
        ),
        "",
        "## Groundability",
        (
            "\n".join(
                f"- **{ground.topic}** — {ground.status}: "
                f"{_ground_reason(ground)} "
                f"Evidence: {ground.evidence_quote or '(none)'}"
                for ground in grounds
            )
            if grounds
            else "- Not run."
        ),
        "",
    ]
    (output / "requirements.md").write_text("\n".join(sections), encoding="utf-8")


def _ground_reason(ground: TopicGround) -> str:
    """Return a one-line rationale for a topic's groundability status."""
    if ground.reason.strip():
        return " ".join(ground.reason.split())
    defaults = {
        "SUPPORTED": "A retrieved sentence supports this topic.",
        "PARTIAL": "Retrieved evidence supports only part of this topic.",
        "UNSUPPORTED": "No retrieved sentence adequately supports this topic.",
    }
    return defaults[ground.status]


def run_intake(
    brief: Brief,
    inventory: list[DocInventoryItem],
    llm: LLM,
    mode: IntakeMode,
    answers_path: str | Path | None = None,
    out_dir: str | Path | None = None,
) -> Requirements:
    """Run clarification and synthesis, falling back to minimal requirements."""
    qa: list[QuestionAnswer] = []
    try:
        questions = generate_questions(brief, inventory, llm)
        qa = collect_answers(
            questions,
            mode,
            brief=brief,
            inventory=inventory,
            llm=llm,
            answers_path=answers_path,
        )
        requirements = write_requirements(brief, inventory, qa, llm)
    except Exception as error:
        logger.exception("Intake failed; creating minimal fallback requirements")
        requirements = _fallback_requirements(brief, qa, error, inventory)

    if out_dir is not None:
        try:
            save_requirements(requirements, out_dir)
        except OSError:
            logger.exception("Could not save intake requirements to %s", out_dir)
    return requirements


def _format_inventory(inventory: list[DocInventoryItem]) -> str:
    """Render concise document facts for intake prompts."""
    if not inventory:
        return "No documents are available."
    return "\n".join(
        "\n".join(
            [
                f"- Path: {item.path}",
                f"  Type: {item.type}",
                f"  Headings: {', '.join(item.headings) or 'None'}",
                f"  Summary: {item.summary}",
                f"  Warnings: {', '.join(item.warnings) or 'None'}",
            ]
        )
        for item in inventory
    )


def _question_prompt(
    brief: Brief,
    inventory: list[DocInventoryItem],
    *,
    additional_areas: list[str],
    existing_questions: list[str],
) -> str:
    """Build the normal or targeted follow-up question prompt."""
    area_text = (
        "Targeted follow-up only: " + ", ".join(additional_areas)
        if additional_areas
        else "Initial question set; identify highest-impact missing decisions."
    )
    return load_prompt(
        "intake_questions",
        brief=brief.text,
        inventory=_format_inventory(inventory),
        additional_areas=area_text,
        existing_questions=(
            "\n".join(f"- {question}" for question in existing_questions)
            if existing_questions
            else "None"
        ),
    )


def _validated_questions(
    result: object,
    inventory: list[DocInventoryItem],
) -> list[str]:
    """Validate, clean, and filter model-generated assistant-decision questions."""
    if not isinstance(result, IntakeQuestions):
        raise TypeError("LLM did not return validated intake questions")
    valid: list[str] = []
    for candidate in result.questions:
        question = candidate.strip()
        if not question or not _is_intake_decision_question(question, inventory):
            if question:
                logger.info("Discarding non-decision intake question: %s", question)
            continue
        valid.append(question)
    return _deduplicate_exact(valid)[:MAX_QUESTIONS]


def _deduplicate_exact(questions: list[str]) -> list[str]:
    """Remove exact duplicates while keeping the first wording."""
    deduplicated: list[str] = []
    seen: set[str] = set()
    for question in questions:
        normalized = question.casefold()
        if normalized not in seen:
            seen.add(normalized)
            deduplicated.append(question)
    return deduplicated


def _semantic_deduplicate(questions: list[str], llm: LLM) -> list[str]:
    """Drop questions whose embeddings are too similar to an earlier one."""
    if len(questions) < 2:
        return questions
    try:
        vectors = llm.embed(questions)
    except Exception:
        logger.exception("Could not embed intake questions; using exact deduplication")
        return _deduplicate_exact(questions)
    if len(vectors) != len(questions):
        logger.warning("Question embedding count mismatch; using exact deduplication")
        return _deduplicate_exact(questions)

    kept_questions: list[str] = []
    kept_vectors: list[list[float]] = []
    for question, vector in zip(questions, vectors):
        if any(
            _cosine_similarity(vector, previous) > QUESTION_SIMILARITY_THRESHOLD
            for previous in kept_vectors
        ):
            continue
        kept_questions.append(question)
        kept_vectors.append(vector)
    return kept_questions


def _cosine_similarity(left: list[float], right: list[float]) -> float:
    """Compute cosine similarity, treating malformed or zero vectors as dissimilar."""
    if not left or len(left) != len(right):
        return 0.0
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    dot = sum(left_value * right_value for left_value, right_value in zip(left, right))
    return dot / (left_norm * right_norm)


def _unanswered_decision_areas(
    brief: Brief,
    questions: list[str],
) -> list[str]:
    """Find priority decisions not already made in the brief or asked."""
    return [
        area
        for area in _DECISION_AREAS
        if not _question_covers_area(brief.text, area)
        and not any(_question_covers_area(question, area) for question in questions)
    ]


def _question_covers_area(text: str, area: str) -> bool:
    """Recognize whether text covers one of the priority decision areas."""
    if area == "audience":
        return bool(
            _AUDIENCE_MARKER.search(text)
            or re.search(
                r"\b(?:intended users?|who should (?:the )?assistant serve)\b",
                text,
                re.IGNORECASE,
            )
        )
    if area == "tone":
        return bool(_TONE_MARKER.search(text))
    if area == "escalation/handoff":
        return bool(_ESCALATION_MARKER.search(text))
    if area == "response length":
        return bool(_RESPONSE_LENGTH_MARKER.search(text))
    return False


def _extract_intake_topics(
    brief: Brief,
    inventory: list[DocInventoryItem],
    llm: LLM,
) -> tuple[list[str], list[str]]:
    """Extract brief-requested topics separately from document subject areas."""
    prompt = load_prompt(
        "intake_topics",
        brief=brief.text,
        inventory=_format_inventory(inventory),
    )
    result = llm.chat(
        [{"role": "user", "content": prompt}],
        schema=_IntakeTopicExtraction,
    )
    if not isinstance(result, _IntakeTopicExtraction):
        raise TypeError("LLM did not return validated intake topics")

    brief_topics = _clean_topic_phrases(result.brief_topics)
    inventory_paths = {item.path.casefold() for item in inventory}
    document_topics: list[str] = []
    for document in result.document_topics:
        if document.path.casefold() not in inventory_paths:
            logger.info("Ignoring topic extraction for unknown document: %s", document.path)
            continue
        document_topics.extend(_clean_topic_phrases(document.topics))
    return brief_topics, _deduplicate_topics(document_topics)


def _clean_topic_phrases(topics: list[str]) -> list[str]:
    """Normalize extracted noun phrases and enforce the per-topic word limit."""
    cleaned: list[str] = []
    for topic in topics:
        value = " ".join(topic.strip().strip("\"'`“”‘’").split()).rstrip(".,;:")
        if value:
            cleaned.append(" ".join(value.split()[:MAX_MUST_ANSWER_TOPICS]))
    return _deduplicate_topics(cleaned)


def _deduplicate_topics(topics: list[str]) -> list[str]:
    """Keep distinct phrases without collapsing meaningful compound topics."""
    unique: list[str] = []
    seen: set[str] = set()
    for topic in topics:
        normalized = " ".join(topic.casefold().split())
        if topic and normalized not in seen:
            unique.append(topic)
            seen.add(normalized)
    return unique


def _topic_duplicate(left: str, right: str) -> bool:
    """Treat exact or whole-phrase containment as a duplicate topic."""
    normalized_left = " ".join(left.casefold().split())
    normalized_right = " ".join(right.casefold().split())
    return bool(
        normalized_left
        and normalized_right
        and (
            normalized_left == normalized_right
            or normalized_left in normalized_right
            or normalized_right in normalized_left
        )
    )


def _topic_present(topic: str, topics: list[str]) -> bool:
    """Match topic phrases by case-insensitive substring or meaningful token."""
    normalized = topic.casefold()
    topic_tokens = _topic_tokens(topic)
    for existing in topics:
        candidate = existing.casefold()
        if normalized in candidate or candidate in normalized:
            return True
        if topic_tokens and topic_tokens.intersection(_topic_tokens(existing)):
            return True
    return False


def _topic_tokens(topic: str) -> set[str]:
    """Return content-bearing tokens for topic overlap checks."""
    return {
        _coverage_stem(token)
        for token in re.findall(r"[a-z0-9]+", topic.casefold())
        if len(token) > 2 and token not in _BRIEF_COVERAGE_GENERIC_TERMS
    }


def _missing_brief_clause_topics(
    brief: Brief | None,
    topics: list[str],
) -> list[str]:
    """Extract uncovered noun-phrase clauses from the brief deterministically."""
    if brief is None:
        return []
    known_words = set().union(*(_topic_tokens(topic) for topic in topics)) if topics else set()
    additions: list[str] = []
    for sentence in _BRIEF_SENTENCE_SPLIT.split(brief.text):
        for clause in _BRIEF_CLAUSE_SPLIT.split(sentence):
            words = [
                _coverage_stem(token)
                for token in re.findall(r"[a-z0-9]+", clause.casefold())
                if len(token) > 2
                and token not in _BRIEF_COVERAGE_GENERIC_TERMS
            ]
            if not words or known_words.intersection(words):
                continue
            candidate = " ".join(_longest_content_run(clause)[:6])
            if (
                candidate
                and not _is_generic_scope_topic(candidate, "")
                and candidate.casefold()
                not in {item.casefold() for item in additions}
            ):
                additions.append(candidate)
                known_words.update(_topic_tokens(candidate))
    return additions


def _explicit_brief_list_topics(brief: Brief | None) -> list[str]:
    """Extract individual items from explicit brief lists such as 'including X, Y'."""
    if brief is None:
        return []
    topics: list[str] = []
    for match in _EXPLICIT_LIST_MARKER.finditer(brief.text):
        list_text = match.group(1)
        for comma_item in list_text.split(","):
            item = re.sub(r"^\s*and\s+", "", comma_item, flags=re.IGNORECASE)
            protected = re.sub(
                r"\btravel\s+and\s+expenses\b",
                "travel__and__expenses",
                item,
                flags=re.IGNORECASE,
            )
            parts = re.split(r"\s+and\s+", protected, flags=re.IGNORECASE)
            for part in parts:
                value = part.replace("travel__and__expenses", "travel and expenses")
                value = " ".join(value.strip(" \t\r\n,;:-").split())
                if value:
                    topics.append(value.casefold())
    return _deduplicate_topics(topics)


def _longest_content_run(clause: str) -> list[str]:
    """Choose the longest consecutive run of meaningful words in one clause."""
    runs: list[list[str]] = []
    current: list[str] = []
    for token in re.findall(r"[a-z0-9]+", clause.casefold()):
        if len(token) <= 2 or token in _BRIEF_COVERAGE_GENERIC_TERMS:
            if current:
                runs.append(current)
                current = []
            continue
        current.append(_coverage_stem(token))
    if current:
        runs.append(current)
    return max(runs, key=len, default=[])


def _coverage_stem(token: str) -> str:
    """Apply conservative plural stemming without corrupting words like bonus."""
    if token == "bonuses":
        return "bonus"
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith("s") and len(token) > 3 and not token.endswith(
        ("is", "ss", "us")
    ):
        return token[:-1]
    return token


def _merge_final_topics(
    brief_topics: list[str],
    document_topics: list[str],
    other_topics: list[str],
    inventory: list[DocInventoryItem],
) -> list[str]:
    """Merge topics by priority, retaining brief requests and document coverage."""
    tiers = [brief_topics, document_topics, other_topics]
    merged: list[tuple[int, str]] = []
    for tier, topics in enumerate(tiers):
        for topic in topics:
            content = _topic_tokens(topic)
            if not content and not any(
                _normalized_title_phrase(topic) == _normalized_title_phrase(label)
                for item in inventory
                for label in _document_labels(item)
            ):
                continue
            duplicate_index = next(
                (
                    index
                    for index, (_, prior) in enumerate(merged)
                    if _topics_should_merge(content, _topic_tokens(prior))
                ),
                None,
            )
            if duplicate_index is None:
                merged.append((tier, topic))
                continue

            prior_tier, prior_topic = merged[duplicate_index]
            if tier < prior_tier or (
                tier == prior_tier
                and _prefer_merged_topic(topic, prior_topic, tier)
            ):
                merged[duplicate_index] = (tier, topic)

    merged = _drop_redundant_document_labels(merged, inventory)
    brief = [topic for tier, topic in merged if tier == 0]
    documents = [topic for tier, topic in merged if tier == 1]
    other = [topic for tier, topic in merged if tier == 2]

    mandatory_documents: list[str] = []
    for item in inventory:
        if any(_topic_represents_document(topic, item) for topic in brief):
            continue
        matching_document = next(
            (topic for topic in documents if _topic_represents_document(topic, item)),
            None,
        )
        if matching_document is not None:
            matching = matching_document
        elif any(_topic_represents_document(topic, item) for topic in other):
            continue
        else:
            matching = _document_topic_label(item)
            documents.append(matching)
        if matching not in mandatory_documents:
            mandatory_documents.append(matching)

    selected = [*brief, *mandatory_documents]
    for topic in [*documents, *other]:
        if any(_topic_duplicate(topic, existing) for existing in selected):
            continue
        if len(selected) >= MAX_MUST_ANSWER_TOPICS:
            break
        selected.append(topic)

    for item in inventory:
        if any(_topic_represents_document(topic, item) for topic in selected):
            continue
        selected.append(_document_topic_label(item))
    return selected


def _prefer_merged_topic(candidate: str, existing: str, tier: int) -> bool:
    """Keep compound brief requests intact; otherwise prefer a concise phrase."""
    candidate_words = _topic_tokens(candidate)
    existing_words = _topic_tokens(existing)
    if tier == 0:
        if existing_words < candidate_words:
            return True
        if candidate_words < existing_words:
            return False
    return _prefer_shorter_topic(candidate, existing)


def _drop_redundant_document_labels(
    topics: list[tuple[int, str]],
    inventory: list[DocInventoryItem],
) -> list[tuple[int, str]]:
    """Drop exact title/heading labels when another topic covers that document."""
    kept: list[tuple[int, str]] = []
    for tier, topic in topics:
        matching_items = [
            item
            for item in inventory
            if any(
                _normalized_title_phrase(topic) == _normalized_title_phrase(label)
                for label in _document_labels(item)
            )
        ]
        if tier == 0 or not matching_items:
            kept.append((tier, topic))
            continue
        represented_elsewhere = any(
            other != topic and _topic_represents_document(other, item)
            for item in matching_items
            for _, other in topics
        )
        if not represented_elsewhere:
            kept.append((tier, topic))
    return kept


def _document_labels(item: DocInventoryItem) -> list[str]:
    """Return a document's readable title and available headings."""
    path = item.path.replace("\\", "/")
    title = Path(path).stem.replace("_", " ").replace("-", " ")
    return [title, *(heading for heading in item.headings if heading.strip())]


def _document_topic_label(item: DocInventoryItem) -> str:
    """Choose a main heading or filename as the document's fallback topic."""
    headings = [heading.strip() for heading in item.headings if heading.strip()]
    return headings[0] if headings else _document_labels(item)[0]


def _topic_represents_document(topic: str, item: DocInventoryItem) -> bool:
    """Match a topic to a document title or heading by exact name or content word."""
    normalized_topic = _normalized_title_phrase(topic)
    labels = _document_labels(item)
    if any(normalized_topic == _normalized_title_phrase(label) for label in labels):
        return True
    topic_words = _topic_tokens(topic)
    return bool(
        topic_words
        and any(topic_words.intersection(_topic_tokens(label)) for label in labels)
    )


def _is_document_title_topic(topic: str, titles: list[str]) -> bool:
    """Match topics that are only a source file title or inventory heading."""
    return any(
        _normalized_title_phrase(topic) == _normalized_title_phrase(title)
        for title in titles
    )


def _normalized_title_phrase(value: str) -> str:
    """Normalize punctuation and separators while preserving every title word."""
    return " ".join(re.findall(r"[a-z0-9]+", value.casefold()))


def _topics_should_merge(left: set[str], right: set[str]) -> bool:
    """Merge topic sets with Jaccard similarity >= .5 or subset containment."""
    if not left or not right:
        return False
    union = left | right
    jaccard = len(left & right) / len(union)
    return jaccard >= 0.5 or left.issubset(right) or right.issubset(left)


def _prefer_shorter_topic(candidate: str, existing: str) -> bool:
    """Prefer fewer content words, then the shorter phrase, preserving ties."""
    return (len(_topic_tokens(candidate)), len(candidate.split()), len(candidate)) < (
        len(_topic_tokens(existing)),
        len(existing.split()),
        len(existing),
    )


def _normalize_audience(audience: str) -> str:
    """Trim elaboration and cap the audience to four words."""
    value = " ".join(audience.split())
    marker = _AUDIENCE_CUT_MARKER.search(value)
    if marker:
        value = value[: marker.start()]
    value = " ".join(value.strip(" ,").split()[:4])
    return value or "users"


def _format_extracted_topics(
    brief_topics: list[str],
    document_topics: list[str],
) -> str:
    """Render the ordered topic sources supplied to requirements synthesis."""
    return yaml.safe_dump(
        {
            "brief_topics": brief_topics,
            "document_subject_areas": document_topics,
        },
        allow_unicode=True,
        sort_keys=False,
    )


def _is_intake_decision_question(
    question: str,
    inventory: list[DocInventoryItem],
) -> bool:
    """Keep only questions that cite document topics and ask for a decision."""
    if not question.endswith("?"):
        return False
    if _FACT_SEEKING_QUESTION.search(question):
        return False
    if not _QUESTION_DOCUMENT_MARKER.search(question):
        return False
    if not _QUESTION_DECISION_CUE.search(question):
        return False
    if not _QUESTION_DECISION_DIMENSION.search(question):
        return False

    topic_terms = _document_topic_terms(inventory)
    if topic_terms and not any(
        re.search(rf"\b{re.escape(term)}\b", question, re.IGNORECASE)
        for term in topic_terms
    ):
        return False
    return True


def _document_topic_terms(inventory: list[DocInventoryItem]) -> set[str]:
    """Extract specific topic words to ensure questions reference real documents."""
    terms: set[str] = set()
    for item in inventory:
        sources = [Path(item.path).stem, *item.headings, item.summary]
        for source in sources:
            for term in re.findall(r"[a-zA-Z][a-zA-Z'-]{2,}", source.casefold()):
                if term not in _GENERIC_DOCUMENT_TERMS:
                    terms.add(term)
    return terms


def _is_decision_only(text: str) -> bool:
    """Reject auto-generated text that is not a safe decision or default."""
    return bool(text and _DECISION_FRAME.search(text) and not _FACTUAL_CLAIM.search(text))


def _clean_list(
    items: list[str],
    *,
    max_words: int | None = None,
    excluded: set[str] | None = None,
    decisions_only: bool = False,
) -> list[str]:
    """Normalize string-list fields, remove duplicates, and apply constraints."""
    cleaned: list[str] = []
    seen = {value.casefold() for value in (excluded or set())}
    for item in items:
        value = " ".join(item.split())
        if not value:
            continue
        if max_words is not None:
            value = " ".join(value.split()[:max_words])
        normalized = value.casefold()
        if normalized in seen or (decisions_only and not _is_decision_only(value)):
            continue
        seen.add(normalized)
        cleaned.append(value)
    return cleaned


def _postprocess_requirements(
    requirements: Requirements,
    *,
    brief: Brief | None = None,
    brief_topics: list[str] | None = None,
    document_topics: list[str] | None = None,
    inventory: list[DocInventoryItem] | None = None,
) -> Requirements:
    """Enforce compact topics, brief coverage, and decision-only assumptions."""
    generated_topics = _clean_list(
        [
            item
            for item in requirements.must_answer
            if not _is_placeholder_list_item(item)
            and not _is_generic_scope_topic(item, requirements.scope)
            and "?" not in item
            and not re.search(r"\b(?:assistant|agent|bot)\b", item, re.I)
        ],
        max_words=MAX_MUST_ANSWER_TOPICS,
    )
    extracted_brief_topics = _deduplicate_topics(
        [
            topic
            for topic in _clean_topic_phrases(brief_topics or [])
            if not _is_placeholder_list_item(topic)
            and not _is_generic_scope_topic(topic, requirements.scope)
        ]
    )
    extracted_document_topics = _deduplicate_topics(
        [
            topic
            for topic in _clean_topic_phrases(document_topics or [])
            if not _is_placeholder_list_item(topic)
            and not _is_generic_scope_topic(topic, requirements.scope)
        ]
    )
    logger.info(
        "Intake topics after LLM extraction: brief=%s documents=%s other=%s",
        extracted_brief_topics,
        extracted_document_topics,
        generated_topics,
    )
    explicit_list_topics = _explicit_brief_list_topics(brief)
    topic_sources = [
        *extracted_brief_topics,
        *generated_topics,
        *explicit_list_topics,
    ]
    coverage_topics = _missing_brief_clause_topics(brief, topic_sources)
    if coverage_topics:
        logger.warning(
            "Added brief-coverage topics omitted by topic extraction or synthesis: %s",
            ", ".join(coverage_topics),
        )
    brief_priority_topics = _deduplicate_topics(
        [*extracted_brief_topics, *coverage_topics]
    )
    logger.info(
        "Intake topics after brief coverage: %s",
        brief_priority_topics,
    )
    explicit_list_topics = [
        topic
        for topic in explicit_list_topics
        if not _is_placeholder_list_item(topic)
        and not _is_generic_scope_topic(topic, requirements.scope)
    ]
    brief_priority_topics = _deduplicate_topics(
        [*brief_priority_topics, *explicit_list_topics]
    )
    logger.info(
        "Intake topics after list parsing: %s",
        brief_priority_topics,
    )
    logger.info(
        "Re-adding brief-requested topics omitted by synthesis: %s",
        [
            topic
            for topic in brief_priority_topics
            if not _topic_present(topic, generated_topics)
        ],
    )
    must_answer = _merge_final_topics(
        brief_priority_topics,
        extracted_document_topics,
        generated_topics,
        inventory or [],
    )
    logger.info("Intake topics after merge: %s", must_answer)
    must_answer = _deduplicate_topics(
        [
            normalized
            for topic in must_answer
            if (normalized := _strip_leading_topic_imperatives(topic))
        ]
    )
    logger.info("Intake topics after normalization: %s", must_answer)

    must_refuse = [
        item
        for item in _clean_list(
            _supported_refusals(
                [
                    item
                    for item in requirements.must_refuse
                    if not _is_placeholder_list_item(item)
                ],
                brief,
                requirements.qa,
            ),
            max_words=MAX_MUST_ANSWER_TOPICS,
        )
        if not any(_topic_duplicate(item, topic) for topic in must_answer)
        and not _is_generic_scope_topic(item, "")
    ]
    qa_text = {
        text.casefold()
        for item in requirements.qa
        for text in (item.question, item.answer)
        if text.strip()
    }
    assumptions = _clean_list(
        requirements.assumptions,
        excluded=qa_text,
        decisions_only=True,
    )
    open_gaps = _clean_list(requirements.open_gaps)
    logger.info("Final intake topics: %s", must_answer)
    return requirements.model_copy(
        update={
            "audience": _normalize_audience(requirements.audience),
            "must_answer": must_answer,
            "must_refuse": must_refuse,
            "assumptions": assumptions,
            "open_gaps": open_gaps,
        }
    )


def _strip_leading_topic_imperatives(topic: str) -> str:
    """Remove leading action verbs while preserving the requested subject."""
    normalized = topic.strip()
    while True:
        stripped, count = _TOPIC_IMPERATIVE_PREFIX.subn("", normalized, count=1)
        if not count:
            normalized = re.sub(
                r"^(?:their|our|my|your|his|her)\s+",
                "",
                normalized,
                flags=re.IGNORECASE,
            )
            return normalized.strip(" \t,;:-")
        normalized = stripped.strip(" \t,;:-")


def _supported_refusals(
    items: list[str],
    brief: Brief | None,
    qa: list[QuestionAnswer],
) -> list[str]:
    """Keep refusal topics only when explicitly requested or clearly out of scope."""
    sources = ([brief.text] if brief is not None else []) + [
        item.answer for item in qa if item.answer.strip()
    ]
    supported: list[str] = []
    for item in items:
        normalized = item.casefold()
        if _is_generic_scope_topic(item, ""):
            continue
        if "legal advice" in normalized:
            supported.append(item)
            continue
        item_terms = {
            term
            for term in re.findall(r"[a-zA-Z][a-zA-Z'-]{2,}", normalized)
            if term not in _GENERIC_REFUSAL_TERMS
        }
        for source in sources:
            source_normalized = source.casefold()
            if not _REFUSAL_MARKER.search(source_normalized):
                continue
            source_terms = set(
                re.findall(r"[a-zA-Z][a-zA-Z'-]{2,}", source_normalized)
            )
            if item_terms and item_terms.issubset(source_terms):
                supported.append(item)
                break
            if not item_terms and re.search(
                r"\b(?:not covered|outside|beyond|unsupported)\b",
                normalized,
            ):
                supported.append(item)
                break
    return supported


def _is_placeholder_list_item(item: str) -> bool:
    """Recognize empty and model-generated placeholder list values."""
    return not item.strip() or item.strip().casefold() in _PLACEHOLDER_LIST_ITEMS


def _is_generic_scope_topic(topic: str, scope: str) -> bool:
    """Reject the scope itself and generic HR/policy-question catch-all topics."""
    normalized_topic = " ".join(topic.casefold().split())
    normalized_scope = " ".join(scope.casefold().split())
    if normalized_topic == normalized_scope:
        return True
    topic_terms = set(re.findall(r"[a-z0-9]+", normalized_topic))
    specific_terms = topic_terms.difference(_GENERIC_SCOPE_TOPIC_TERMS)
    return not specific_terms


def _answer_from_mapping(
    answers: dict[object, object],
    index: int,
    question: str,
) -> QuestionAnswer:
    """Read an answer by zero-based integer, one-based text index, or question."""
    answer_value: object | None = None
    found = False
    if index in answers:
        answer_value = answers[index]
        found = True
    elif str(index + 1) in answers:
        answer_value = answers[str(index + 1)]
        found = True
    else:
        question_key = question.casefold().strip()
        for key, value in answers.items():
            if isinstance(key, str) and key.casefold().strip() == question_key:
                answer_value = value
                found = True
                break

    answer = "" if answer_value is None else str(answer_value).strip()
    return QuestionAnswer(
        question=question,
        answer=answer,
        assumed=not found or not bool(answer),
    )


def _markdown_list(items: list[str]) -> str:
    """Format requirement strings as a Markdown bullet list."""
    return "\n".join(f"- {item}" for item in items) if items else "- None"


def _fallback_requirements(
    brief: Brief,
    qa: list[QuestionAnswer],
    error: Exception,
    inventory: list[DocInventoryItem] | None = None,
) -> Requirements:
    """Build a minimal deterministic requirements object after an intake failure."""
    return _postprocess_requirements(
        Requirements(
            scope=brief.text,
            audience="Unspecified",
            tone="Clear and neutral",
            must_answer=[],
            must_refuse=[],
            assumptions=[
                "Default: the assistant should use only the brief and provided documents."
            ],
            open_gaps=[
                f"Intake generation failed; deterministic fallback was used: {error}",
                "Audience, tone, answerable topics, and refusal boundaries remain unclear.",
            ],
            qa=qa[:MAX_QUESTIONS],
        ),
        brief=brief,
        inventory=inventory,
    )


