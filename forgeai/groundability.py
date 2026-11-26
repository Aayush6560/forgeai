"""Verify whether document chunks support each requested answer topic."""

import json
import logging
import math
import re
from difflib import SequenceMatcher
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from forgeai.ingest.chunker import Chunk
from forgeai.ingest.index import HybridIndex, ScoredChunk
from forgeai.llm import LLM, load_prompt
from forgeai.schemas import Requirements, TopicGround

logger = logging.getLogger(__name__)
MODERATE_RELEVANCE_THRESHOLD = 0.5


class _ProbeQueries(BaseModel):
    """Search probes generated for one topic."""

    model_config = ConfigDict(extra="forbid")

    queries: list[str]


class _GroundVerification(BaseModel):
    """Model assessment of whether one passage contains topic evidence."""

    model_config = ConfigDict(extra="forbid")

    supported: bool
    partial: bool
    quote: str


class _GroundabilityDebug(BaseModel):
    """Raw verifier verdict and quote-validation result for one candidate chunk."""

    topic: str
    chunk_id: str
    relevance: float | None = None
    supported: bool | None = None
    partial: bool | None = None
    quote: str = ""
    quote_passed: bool = False
    failure_reason: str = ""


def check_groundability(
    requirements: Requirements,
    index: HybridIndex,
    chunks: list[Chunk],
    llm: LLM,
    *,
    debug_out_dir: str | Path | None = None,
) -> tuple[list[TopicGround], Requirements]:
    """Verify all required topics and update requirements with evidence results."""
    grounds: list[TopicGround] = []
    verification_failures: set[str] = set()
    debug_records: list[_GroundabilityDebug] = []
    for topic in requirements.must_answer:
        try:
            ground, verification_failed, topic_debug = _check_topic(
                topic,
                index,
                chunks,
                llm,
            )
        except Exception:
            logger.exception("Could not check groundability for topic %s", topic)
            ground = TopicGround(
                topic=topic,
                status="PARTIAL",
                best_score=0.0,
            )
            verification_failed = True
            topic_debug = [
                _GroundabilityDebug(
                    topic=topic,
                    chunk_id="",
                    failure_reason="Groundability check failed before verification completed.",
                )
            ]
        grounds.append(ground)
        debug_records.extend(topic_debug)
        if verification_failed:
            verification_failures.add(topic.casefold())

    unsupported = {
        ground.topic.casefold()
        for ground in grounds
        if ground.status == "UNSUPPORTED"
    }
    must_answer = [
        topic
        for topic in requirements.must_answer
        if topic.casefold() not in unsupported
    ]
    must_refuse = list(requirements.must_refuse)
    open_gaps = list(requirements.open_gaps)
    for ground in grounds:
        if ground.status == "UNSUPPORTED":
            must_refuse = _append_unique(must_refuse, ground.topic)
            open_gaps = _append_unique(
                open_gaps,
                f"Brief asks for '{ground.topic}' but the documents contain no supporting information",
            )
        elif ground.status == "PARTIAL":
            if ground.topic.casefold() in verification_failures:
                note = (
                    f"Could not verify supporting information for "
                    f"'{ground.topic}' after LLM retries."
                )
            elif ground.evidence_quote:
                note = (
                    f"Only part of '{ground.topic}' is supported by the available documents."
                )
            else:
                note = (
                    f"Only partial supporting information was verified for "
                    f"'{ground.topic}'."
                )
            open_gaps = _append_unique(open_gaps, note)

    updated = requirements.model_copy(
        update={
            "must_answer": must_answer,
            "must_refuse": must_refuse,
            "open_gaps": open_gaps,
        }
    )
    if debug_out_dir is not None:
        try:
            _save_debug_records(debug_records, debug_out_dir)
        except Exception:
            logger.exception(
                "Could not save groundability diagnostics to %s",
                debug_out_dir,
            )
    return grounds, updated


def _check_topic(
    topic: str,
    index: HybridIndex,
    chunks: list[Chunk],
    llm: LLM,
) -> tuple[TopicGround, bool, list[_GroundabilityDebug]]:
    """Search and verify evidence for one topic without propagating LLM errors."""
    verification_failed = False
    debug_records: list[_GroundabilityDebug] = []
    try:
        prompt = load_prompt("ground_probe", topic=topic)
        response = llm.chat(
            [{"role": "user", "content": prompt}],
            schema=_ProbeQueries,
        )
        if not isinstance(response, _ProbeQueries):
            raise TypeError("LLM did not return validated probe queries")
        probes = _unique_queries(topic, response.queries)
    except Exception as error:
        logger.exception("Could not generate search probes for topic %s", topic)
        probes = [topic]
        verification_failed = True
        debug_records.append(
            _GroundabilityDebug(
                topic=topic,
                chunk_id="",
                failure_reason=f"Probe generation failed: {error}",
            )
        )

    available_chunks = {chunk.id: chunk for chunk in chunks}
    best_by_chunk: dict[str, ScoredChunk] = {}
    best_score = 0.0
    for query in probes:
        try:
            results = index.search(
                query,
                top_k=max(3, len(chunks)),
                min_score=0.0,
            )
        except Exception:
            logger.exception("Search failed for groundability probe %r", query)
            verification_failed = True
            debug_records.append(
                _GroundabilityDebug(
                    topic=topic,
                    chunk_id="",
                    failure_reason=f"Search failed for probe {query!r}.",
                )
            )
            continue
        for result in results:
            if result.chunk.id not in available_chunks:
                continue
            best_score = max(best_score, _bounded_score(result.relevance))
            prior = best_by_chunk.get(result.chunk.id)
            if prior is None or result.relevance > prior.relevance:
                best_by_chunk[result.chunk.id] = result

    candidates = sorted(
        best_by_chunk.values(),
        key=lambda result: (-result.relevance, -result.score, result.chunk.id),
    )[:3]
    if not candidates:
        debug_records.append(
            _GroundabilityDebug(
                topic=topic,
                chunk_id="",
                failure_reason="No candidate chunks were returned by search.",
            )
        )
    verified: list[tuple[float, bool, str, str]] = []
    for result in candidates:
        passage = available_chunks[result.chunk.id].text
        try:
            prompt = load_prompt(
                "ground_verify",
                topic=topic,
                passage=passage,
            )
            response = llm.chat(
                [{"role": "user", "content": prompt}],
                schema=_GroundVerification,
            )
            if not isinstance(response, _GroundVerification):
                raise TypeError("LLM did not return validated groundability")
        except Exception as error:
            logger.exception(
                "Could not verify topic %s against chunk %s",
                topic,
                result.chunk.id,
            )
            verification_failed = True
            debug_records.append(
                _GroundabilityDebug(
                    topic=topic,
                    chunk_id=result.chunk.id,
                    relevance=_bounded_score(result.relevance),
                    failure_reason=f"Verifier call failed: {error}",
                )
            )
            continue

        quote = response.quote.strip()
        quote_passed = _contains_verbatim_quote(passage, quote)
        if not quote:
            failure_reason = "Model returned an empty quote."
        elif not quote_passed:
            failure_reason = _quote_failure_reason(passage, quote)
        elif not response.supported and not response.partial:
            failure_reason = "Model verdict did not mark the passage supported or partial."
        else:
            failure_reason = ""
        debug_records.append(
            _GroundabilityDebug(
                topic=topic,
                chunk_id=result.chunk.id,
                relevance=_bounded_score(result.relevance),
                supported=response.supported,
                partial=response.partial,
                quote=response.quote,
                quote_passed=quote_passed,
                failure_reason=failure_reason,
            )
        )
        if (
            (response.supported or response.partial)
            and quote
            and quote_passed
        ):
            verified.append(
                (
                    _bounded_score(result.relevance),
                    response.partial or not response.supported,
                    quote,
                    result.chunk.id,
                )
            )

    if verified:
        full_support = [
            item
            for item in verified
            if not item[1] and item[0] >= MODERATE_RELEVANCE_THRESHOLD
        ]
        if full_support and not verification_failed:
            relevance, _, quote, chunk_id = max(full_support, key=lambda item: item[0])
            status = "SUPPORTED"
        else:
            relevance, _, quote, chunk_id = max(verified, key=lambda item: item[0])
            status = "PARTIAL"
        return (
            TopicGround(
                topic=topic,
                status=status,
                best_score=best_score,
                evidence_quote=quote,
                chunk_id=chunk_id,
            ),
            verification_failed,
            debug_records,
        )

    if verification_failed:
        return (
            TopicGround(
                topic=topic,
                status="PARTIAL",
                best_score=best_score,
            ),
            True,
            debug_records,
        )
    return (
        TopicGround(
            topic=topic,
            status="UNSUPPORTED",
            best_score=best_score,
        ),
        False,
        debug_records,
    )


def _unique_queries(topic: str, queries: list[str]) -> list[str]:
    """Always search the topic itself and keep distinct generated probes."""
    output = [topic]
    seen = {topic.casefold()}
    for query in queries:
        normalized = " ".join(query.split())
        if normalized and normalized.casefold() not in seen:
            output.append(normalized)
            seen.add(normalized.casefold())
    return output[:4]


def _contains_verbatim_quote(passage: str, quote: str) -> bool:
    """Match normalized quotes or a near-exact contiguous run of at least 90%."""
    normalized_passage = _normalize_quote_text(passage)
    normalized_quote = _normalize_quote_text(quote)
    if not normalized_quote:
        return False
    if normalized_quote in normalized_passage:
        return True

    quote_words = normalized_quote.split()
    passage_words = normalized_passage.split()
    if len(quote_words) < 4:
        return False
    match = SequenceMatcher(
        None,
        quote_words,
        passage_words,
        autojunk=False,
    ).find_longest_match()
    return match.size / len(quote_words) >= 0.9


def _normalize_quote_text(text: str) -> str:
    """Remove Markdown markers and punctuation before quote comparison."""
    text = text.casefold()
    text = re.sub(r"(?m)^\s*#{1,6}\s*", "", text)
    text = re.sub(r"(?m)^\s*[-*]\s+", "", text)
    text = text.replace("#", "").replace("*", "")
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    return " ".join(text.split())


def _quote_failure_reason(passage: str, quote: str) -> str:
    """Explain which quote comparison failed for debugging output."""
    normalized_quote = _normalize_quote_text(quote)
    quote_words = normalized_quote.split()
    if len(quote_words) < 4:
        return "Quote under four words did not match after normalization."
    normalized_passage = _normalize_quote_text(passage)
    match = SequenceMatcher(
        None,
        quote_words,
        normalized_passage.split(),
        autojunk=False,
    ).find_longest_match()
    return (
        "Quote failed normalized substring and 90% contiguous-token checks "
        f"({match.size}/{len(quote_words)} words matched)."
    )


def _bounded_score(score: float) -> float:
    """Clamp retrieval scores to the expected relevance range."""
    return min(1.0, max(0.0, float(score)))


def _append_unique(items: list[str], item: str) -> list[str]:
    """Append a non-empty string unless an equivalent item already exists."""
    if item.strip() and item.casefold() not in {value.casefold() for value in items}:
        return [*items, item]
    return items


def save_groundability(grounds: list[TopicGround], out_dir: str | Path) -> None:
    """Write all topic verification results as JSON."""
    output = Path(out_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "groundability.json").write_text(
        json.dumps(
            [ground.model_dump(mode="json") for ground in grounds],
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def _save_debug_records(
    records: list[_GroundabilityDebug],
    out_dir: str | Path,
) -> None:
    """Persist raw chunk-level verifier diagnostics as JSON."""
    output = Path(out_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "groundability_debug.json").write_text(
        json.dumps(
            [record.model_dump(mode="json") for record in records],
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
