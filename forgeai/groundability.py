"""Verify whether document chunks support each requested answer topic."""

import json
import logging
import re
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict

from forgeai.config import VERIFY_MODEL
from forgeai.ingest.chunker import Chunk
from forgeai.ingest.index import HybridIndex, ScoredChunk
from forgeai.llm import LLM, load_prompt
from forgeai.schemas import Requirements, ToolSpec, TopicGround

logger = logging.getLogger(__name__)
CORPUS_UNSUPPORTED_RELEVANCE_THRESHOLD = 0.45
UNSUPPORTED_RELEVANCE_THRESHOLD = 0.55
PARTIAL_RELEVANCE_THRESHOLD = 0.65
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
_WORD_PATTERN = re.compile(r"[a-z0-9]+", re.IGNORECASE)
_KEYWORD_COVERAGE_THRESHOLD = 0.5
_TOPIC_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for",
    "from", "in", "into", "is", "it", "of", "on", "or", "the", "this",
    "to", "with", "question", "questions", "topic", "policy",
    "information", "document", "documents", "answer", "answers", "general",
}
_GENERIC_TOPIC_WORDS = {
    "find", "check", "calculate", "compute", "explain", "tell", "give",
    "show", "list", "get", "answer", "help", "provide", "look", "up",
    "understand", "see", "know", "identify", "estimate", "need", "want",
    "include", "including", "also", "please", "their", "our", "my",
    "your", "his", "her",
    "rule", "rules", "guideline", "guidelines", "requirement", "requirements",
    "procedure", "procedures", "process", "priority", "priorities", "standard", "standards", "detail", "details",
}
_GENERIC_TOPIC_WORDS |= {
    "our", "we", "staff", "employee", "employees", "user", "users", "team",
    "teams", "company", "companies", "assistant", "assistance", "support",
    "questions", "people", "us", "you", "they", "them", "a", "an", "the",
    "of", "to", "for", "and", "or", "in", "on", "with", "as", "at", "by",
    "from",
}
_COMPUTATION_WORD_PATTERN = re.compile(
    r"\b(?:calculate|compute|totals?|sums?|prices?|costs?|estimate|convert)\b",
    re.IGNORECASE,
)


class _ProbeQueries(BaseModel):
    """Search probes generated for one topic."""

    model_config = ConfigDict(extra="forbid")

    queries: list[str]


class _SentenceVerification(BaseModel):
    """Model assessment of whether a sentence contains a concrete topic fact."""

    model_config = ConfigDict(extra="forbid")

    states_something_about_topic: bool


class _GroundabilityDebug(BaseModel):
    """Sentence-level ranking and verifier diagnostics."""

    topic: str
    chunk_id: str
    sentence: str = ""
    relevance: float | None = None
    embedding_similarity: float | None = None
    bm25_score: float | None = None
    states_something_about_topic: bool | None = None
    keyword_overlap: bool = False
    keyword_coverage: float = 0.0
    failure_reason: str = ""


class _SentenceCandidate(BaseModel):
    """A sentence and its combined embedding/BM25 relevance signals."""

    chunk_id: str
    sentence: str
    heading: str
    chunk_relevance: float
    relevance: float
    embedding_similarity: float
    bm25_score: float


def check_groundability(
    requirements: Requirements,
    index: HybridIndex,
    chunks: list[Chunk],
    llm: LLM,
    *,
    selected_tools: Sequence[ToolSpec] = (),
    debug_out_dir: str | Path | None = None,
) -> tuple[list[TopicGround], Requirements]:
    """Verify all required topics and update requirements with evidence results."""
    grounds: list[TopicGround] = []
    verification_failures: set[str] = set()
    debug_records: list[_GroundabilityDebug] = []
    corpus_sources: list[str] = []
    for chunk in chunks:
        corpus_sources.extend((chunk.text, chunk.doc))
        for metadata_key in ("heading", "columns"):
            metadata_value = chunk.metadata.get(metadata_key)
            if metadata_value:
                corpus_sources.append(str(metadata_value))
    corpus_words = (
        set().union(*(_stemmed_words(source) for source in corpus_sources))
        if corpus_sources
        else set()
    )
    for topic in requirements.must_answer:
        if _is_generic_topic(topic) and not is_computation_capability(
            topic, selected_tools
        ):
            continue
        if is_computation_capability(topic, selected_tools):
            grounds.append(
                TopicGround(
                    topic=topic,
                    status="SUPPORTED",
                    best_score=0.0,
                    reason=(
                        "computation capability (needs a calculator tool, not "
                        "document text)"
                    ),
                )
            )
            continue
        try:
            ground, verification_failed, topic_debug = _check_topic(
                topic,
                index,
                chunks,
                llm,
                corpus_words,
            )
        except Exception:
            logger.exception("Could not check groundability for topic %s", topic)
            ground = TopicGround(
                topic=topic,
                status="PARTIAL",
                best_score=0.0,
                reason="Groundability checking failed; kept as PARTIAL conservatively.",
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

    for ground in grounds:
        keywords = _topic_keywords(ground.topic)
        if (
            ground.status == "UNSUPPORTED"
            and keywords
            and keywords.issubset(corpus_words)
        ):
            logger.error(
                "Prevented corpus-supported topic %r from being added to must_refuse",
                ground.topic,
            )
            ground.status = "PARTIAL"
            ground.reason = (
                "All distinctive topic terms occur in the document corpus, but "
                "retrieved evidence was not verified; kept as PARTIAL."
            )

    high_relevance_keyword_matches = [
        ground
        for ground in grounds
        if ground.status in {"UNSUPPORTED", "PARTIAL"}
        and _eligible_for_unreliable_downgrade(
            ground,
            debug_records,
            corpus_words,
        )
    ]
    verifier_unreliable = bool(grounds) and (
        len(high_relevance_keyword_matches) * 2 >= len(grounds)
    )
    if verifier_unreliable:
        logger.warning(
            "Groundability verifier looked unreliable for %d high-relevance "
            "keyword-matched topics",
            len(high_relevance_keyword_matches),
        )
        for ground in high_relevance_keyword_matches:
            if ground.status == "UNSUPPORTED":
                ground.status = "PARTIAL"
                best_record = _best_topic_debug_record(ground.topic, debug_records)
                if best_record is not None:
                    ground.evidence_quote = best_record.sentence
                    ground.chunk_id = best_record.chunk_id
            ground.reason = (
                "A high-relevance sentence contains the topic's key words, but "
                "the verifier appeared unreliable; kept as PARTIAL conservatively."
            )
        for record in debug_records:
            if record.topic.casefold() in {
                ground.topic.casefold() for ground in high_relevance_keyword_matches
            }:
                record.failure_reason = (
                    record.failure_reason
                    or "Downgraded because the verifier looked unreliable."
                )

    unsupported = {
        ground.topic.casefold()
        for ground in grounds
        if ground.status == "UNSUPPORTED"
    }
    must_answer = [
        topic
        for topic in requirements.must_answer
        if topic.casefold() not in unsupported
        and not _is_generic_topic(topic)
    ]
    must_refuse = [
        topic
        for topic in requirements.must_refuse
        if not _is_generic_topic(topic)
        and not is_computation_capability(topic, selected_tools)
    ]
    open_gaps = list(requirements.open_gaps)
    if verifier_unreliable:
        open_gaps = _append_unique(
            open_gaps,
            "groundability verifier looked unreliable; topics were downgraded to PARTIAL",
        )
    for ground in grounds:
        if ground.status == "UNSUPPORTED":
            if not _is_generic_topic(ground.topic):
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
    corpus_words: set[str],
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
        probes = _unique_queries(topic, response.queries, chunks)
    except Exception as error:
        logger.exception("Could not generate search probes for topic %s", topic)
        probes = _unique_queries(topic, [], chunks)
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
    candidate_chunk_ids = {result.chunk.id for result in candidates}
    if not candidates:
        debug_records.append(
            _GroundabilityDebug(
                topic=topic,
                chunk_id="",
                failure_reason="No candidate chunks were returned by search.",
            )
        )

    sentence_candidates = _rank_sentences(topic, probes, candidates, llm)
    if not sentence_candidates and candidate_chunk_ids:
        logger.info(
            "No sentences were ranked in retrieved chunks for topic %s",
            topic,
        )

    judged: list[tuple[float, float, str, str, bool, bool]] = []
    for candidate in sentence_candidates:
        coverage = _topic_keyword_coverage(
            topic,
            f"{candidate.sentence} {candidate.heading}",
        )
        overlap = coverage >= _KEYWORD_COVERAGE_THRESHOLD
        try:
            prompt = load_prompt(
                "ground_verify_sentence",
                topic=topic,
                sentence=candidate.sentence,
            )
            response = llm.chat(
                [{"role": "user", "content": prompt}],
                model=VERIFY_MODEL,
                schema=_SentenceVerification,
            )
            if not isinstance(response, _SentenceVerification):
                raise TypeError("LLM did not return validated sentence verification")
        except Exception as error:
            logger.exception(
                "Could not verify topic %s against sentence in chunk %s",
                topic,
                candidate.chunk_id,
            )
            verification_failed = True
            debug_records.append(
                _GroundabilityDebug(
                    topic=topic,
                    chunk_id=candidate.chunk_id,
                    sentence=candidate.sentence,
                    relevance=candidate.relevance,
                    embedding_similarity=candidate.embedding_similarity,
                    bm25_score=candidate.bm25_score,
                    keyword_overlap=overlap,
                    keyword_coverage=coverage,
                    failure_reason=f"Verifier call failed: {error}",
                )
            )
            continue

        verdict = response.states_something_about_topic
        debug_records.append(
            _GroundabilityDebug(
                topic=topic,
                chunk_id=candidate.chunk_id,
                sentence=candidate.sentence,
                relevance=candidate.relevance,
                embedding_similarity=candidate.embedding_similarity,
                bm25_score=candidate.bm25_score,
                states_something_about_topic=verdict,
                keyword_overlap=overlap,
                keyword_coverage=coverage,
                failure_reason=(
                    "" if verdict else "Verifier answered no."
                ),
            )
        )
        judged.append(
            (
                candidate.relevance,
                candidate.chunk_relevance,
                candidate.sentence,
                candidate.chunk_id,
                verdict,
                overlap,
            )
        )

    topic_keywords = _topic_keywords(topic)
    missing_keywords = topic_keywords - corpus_words
    supported = [
        item
        for item in judged
        if item[4]
        and item[5]
        and item[0] >= UNSUPPORTED_RELEVANCE_THRESHOLD
    ]
    if supported and not missing_keywords:
        _, _, sentence, chunk_id, _, _ = max(
            supported, key=lambda item: item[0]
        )
        return (
            TopicGround(
                topic=topic,
                status="SUPPORTED",
                best_score=best_score,
                reason=(
                    "A sufficiently relevant retrieved sentence states a concrete "
                    "fact and matches the topic's key content words."
                ),
                evidence_quote=sentence,
                chunk_id=chunk_id,
            ),
            verification_failed,
            debug_records,
        )

    ranked_corpus_sentences = sentence_candidates
    if not missing_keywords or verification_failed:
        all_chunk_results = [
            best_by_chunk.get(chunk.id)
            or ScoredChunk(
                chunk=chunk,
                score=0.0,
                relevance=0.0,
                dense_sim=0.0,
                bm25_raw=0.0,
            )
            for chunk in chunks
        ]
        ranked_corpus_sentences = _rank_sentences(
            topic,
            probes,
            all_chunk_results,
            llm,
            top_k=None,
        )

    corpus_keyword_sentences = [
        candidate
        for candidate in ranked_corpus_sentences
        if _topic_keyword_coverage(
            topic,
            f"{candidate.sentence} {candidate.heading}",
        )
        > 0.0
    ]
    best_corpus_sentence = max(
        corpus_keyword_sentences,
        key=lambda item: (
            item.embedding_similarity,
            item.relevance,
            item.chunk_relevance,
        ),
        default=None,
    )
    if not missing_keywords and (
        topic_keywords
        or best_score >= CORPUS_UNSUPPORTED_RELEVANCE_THRESHOLD
        or verification_failed
    ):
        reason = (
            "All distinctive topic terms occur in the full document corpus, but "
            "no retrieved sentence was verified."
        )
        if verification_failed:
            reason = (
                "All distinctive topic terms occur in the full document corpus, "
                "but verification failed; kept as PARTIAL conservatively."
            )
        return (
            TopicGround(
                topic=topic,
                status="PARTIAL",
                best_score=best_score,
                reason=reason,
                evidence_quote=(
                    best_corpus_sentence.sentence
                    if best_corpus_sentence is not None
                    else ""
                ),
                chunk_id=(
                    best_corpus_sentence.chunk_id
                    if best_corpus_sentence is not None
                    else ""
                ),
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
                reason="Evidence could not be retrieved or verified; kept as PARTIAL conservatively.",
                evidence_quote=(
                    best_corpus_sentence.sentence
                    if best_corpus_sentence is not None
                    else ""
                ),
                chunk_id=(
                    best_corpus_sentence.chunk_id
                    if best_corpus_sentence is not None
                    else ""
                ),
            ),
            True,
            debug_records,
        )

    if missing_keywords:
        missing_terms = sorted(missing_keywords)
        if len(missing_terms) == 1:
            reason = (
                f"Term '{missing_terms[0]}' does not occur in any document."
            )
        else:
            reason = (
                f"Terms {', '.join(repr(term) for term in missing_terms)} do not "
                "occur in any document."
            )
        if best_score < CORPUS_UNSUPPORTED_RELEVANCE_THRESHOLD:
            reason += (
                f" Best probe relevance was {best_score:.2f}, below "
                f"{CORPUS_UNSUPPORTED_RELEVANCE_THRESHOLD:.2f}."
            )
    elif best_score < CORPUS_UNSUPPORTED_RELEVANCE_THRESHOLD:
        reason = (
            "No distinctive topic terms were available and best probe relevance "
            f"was below {CORPUS_UNSUPPORTED_RELEVANCE_THRESHOLD:.2f}."
        )
    else:
        reason = "The topic could not be matched to any document evidence."
    return (
        TopicGround(
            topic=topic,
            status="UNSUPPORTED",
            best_score=best_score,
            reason=reason,
        ),
        False,
        debug_records,
    )


def _unique_queries(
    topic: str,
    queries: list[str],
    chunks: list[Chunk],
) -> list[str]:
    """Keep model probes and add deterministic variants based on source labels."""
    output = [topic]
    seen = {topic.casefold()}
    for query in queries:
        normalized = " ".join(query.split())
        if normalized and normalized.casefold() not in seen:
            output.append(normalized)
            seen.add(normalized.casefold())

    keywords = _topic_keywords(topic)
    if len(keywords) == 1:
        for suffix in ("policy", "rules"):
            query = f"{topic} {suffix}"
            if query.casefold() not in seen:
                output.append(query)
                seen.add(query.casefold())

    for chunk in chunks:
        labels = [Path(chunk.doc.replace("\\", "/")).stem]
        heading = str(chunk.metadata.get("heading", "")).strip()
        if heading:
            labels.append(heading)
        for label in labels:
            if not keywords.intersection(_stemmed_words(label)):
                continue
            combined_words = dict.fromkeys(
                [
                    *_WORD_PATTERN.findall(topic.casefold()),
                    *_WORD_PATTERN.findall(label.casefold()),
                ]
            )
            query = " ".join(combined_words)
            if query and query.casefold() not in seen:
                output.append(query)
                seen.add(query.casefold())

    return output


def _best_topic_debug_record(
    topic: str,
    records: list[_GroundabilityDebug],
) -> _GroundabilityDebug | None:
    """Return the highest-ranked sentence diagnostic for a topic."""
    candidates = [
        record
        for record in records
        if record.topic.casefold() == topic.casefold()
        and record.relevance is not None
    ]
    return max(candidates, key=lambda record: record.relevance or 0.0, default=None)


def _eligible_for_unreliable_downgrade(
    ground: TopicGround,
    records: list[_GroundabilityDebug],
    corpus_words: set[str],
) -> bool:
    """Require a negative verdict, high relevance, and corpus keyword evidence."""
    best = _best_topic_debug_record(ground.topic, records)
    keywords = _topic_keywords(ground.topic)
    rejected_relevant_sentence = any(
        record.topic.casefold() == ground.topic.casefold()
        and record.states_something_about_topic is False
        and record.keyword_overlap
        for record in records
    )
    return bool(
        ground.best_score >= PARTIAL_RELEVANCE_THRESHOLD
        and best is not None
        and best.keyword_overlap
        and rejected_relevant_sentence
        and keywords
        and keywords.issubset(corpus_words)
    )


def _rank_sentences(
    topic: str,
    probes: list[str],
    chunks: list[ScoredChunk],
    llm: LLM,
    *,
    top_k: int | None = 3,
) -> list[_SentenceCandidate]:
    """Rank sentences using dense, BM25, and chunk relevance signals."""
    sentence_rows: list[tuple[str, str, str, float]] = []
    for result in chunks:
        heading = str(result.chunk.metadata.get("heading", ""))
        for sentence in _split_sentences(result.chunk.text):
            sentence_rows.append(
                (
                    result.chunk.id,
                    sentence,
                    heading,
                    _bounded_score(result.relevance),
                )
            )
    if not sentence_rows:
        return []

    tokenized_sentences = [_stemmed_tokens(row[1]) for row in sentence_rows]
    query_tokens = [_stemmed_tokens(query) for query in probes]
    bm25_max = [0.0] * len(sentence_rows)
    if any(tokenized_sentences) and any(query_tokens):
        for tokens in query_tokens:
            if not tokens:
                continue
            scores = _positive_bm25_scores(tokens, tokenized_sentences)
            for index, score in enumerate(scores):
                bm25_max[index] = max(bm25_max[index], float(score))
    maximum_bm25 = max(bm25_max, default=0.0)
    normalized_bm25 = [
        score / maximum_bm25 if maximum_bm25 > 0 else 0.0
        for score in bm25_max
    ]

    embedding_similarity = [0.0] * len(sentence_rows)
    try:
        vectors = llm.embed([*probes, *(row[1] for row in sentence_rows)])
        query_vectors = np.asarray(vectors[: len(probes)], dtype=float)
        sentence_vectors = np.asarray(vectors[len(probes) :], dtype=float)
        if (
            len(vectors) != len(probes) + len(sentence_rows)
            or query_vectors.ndim != 2
            or sentence_vectors.ndim != 2
            or query_vectors.shape[1] != sentence_vectors.shape[1]
            or not np.isfinite(query_vectors).all()
            or not np.isfinite(sentence_vectors).all()
        ):
            raise ValueError("Embedding response had inconsistent dimensions")
        query_norms = np.linalg.norm(query_vectors, axis=1)
        sentence_norms = np.linalg.norm(sentence_vectors, axis=1)
        denominator = sentence_norms[:, None] * query_norms[None, :]
        similarities = np.divide(
            sentence_vectors @ query_vectors.T,
            denominator,
            out=np.zeros_like(denominator),
            where=denominator > 0,
        )
        embedding_similarity = np.clip(similarities, 0.0, 1.0).max(axis=1).tolist()
    except Exception:
        logger.exception("Could not embed candidate sentences for topic %s", topic)

    ranked: list[_SentenceCandidate] = []
    for index, (chunk_id, sentence, heading, chunk_relevance) in enumerate(
        sentence_rows
    ):
        dense_score = float(embedding_similarity[index])
        bm25_score = normalized_bm25[index]
        relevance = (
            0.5 * dense_score
            + 0.3 * bm25_score
            + 0.2 * chunk_relevance
        )
        ranked.append(
            _SentenceCandidate(
                chunk_id=chunk_id,
                sentence=sentence,
                heading=heading,
                chunk_relevance=chunk_relevance,
                relevance=relevance,
                embedding_similarity=dense_score,
                bm25_score=bm25_score,
            )
        )
    ranked = sorted(
        ranked,
        key=lambda item: (-item.relevance, -item.chunk_relevance, item.chunk_id),
    )
    return ranked if top_k is None else ranked[:top_k]


def _split_sentences(text: str) -> list[str]:
    """Split chunk text into sentence strings without changing their wording."""
    sentences: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or re.match(r"^#{1,6}\s+", stripped):
            continue
        for sentence in _SENTENCE_SPLIT.split(stripped):
            sentence = sentence.strip()
            if sentence:
                sentences.append(sentence)
    return sentences


def _stemmed_words(text: str) -> set[str]:
    """Return simple stemmed terms for lexical scoring and topic overlap."""
    return set(_stemmed_tokens(text))


def _stemmed_tokens(text: str) -> list[str]:
    """Return stemmed tokens while preserving BM25 term frequencies."""
    words: list[str] = []
    for token in _WORD_PATTERN.findall(text.casefold()):
        if token.endswith("ares") and len(token) > 4:
            token = token[:-1]
        elif token.endswith("ies") and len(token) > 4:
            token = token[:-3] + "y"
        elif token.endswith("ing") and len(token) > 5:
            token = token[:-3]
        elif token.endswith("ed") and len(token) > 4:
            token = token[:-2]
        elif token.endswith("mes") and len(token) > 4:
            token = token[:-1]
        elif token.endswith("es") and len(token) > 4:
            token = token[:-2]
        elif (
            token.endswith("s")
            and len(token) > 3
            and not token.endswith(("is", "ss", "us"))
        ):
            token = token[:-1]
        if token and token not in _TOPIC_STOPWORDS:
            words.append(token)
    return words


def _positive_bm25_scores(
    query: list[str],
    documents: list[list[str]],
) -> list[float]:
    """Score sentences with the same positive-IDF BM25 variant as HybridIndex."""
    document_count = len(documents)
    if not document_count:
        return []
    term_frequencies: list[dict[str, int]] = []
    document_frequency: dict[str, int] = {}
    for document in documents:
        counts: dict[str, int] = {}
        for token in document:
            counts[token] = counts.get(token, 0) + 1
        term_frequencies.append(counts)
        for token in counts:
            document_frequency[token] = document_frequency.get(token, 0) + 1
    average_length = sum(map(len, documents)) / document_count
    if not average_length:
        return [0.0] * document_count
    scores = [0.0] * document_count
    k1 = 1.5
    b = 0.75
    for token in query:
        document_hits = document_frequency.get(token, 0)
        if not document_hits:
            continue
        inverse_frequency = np.log(
            1.0 + (document_count - document_hits + 0.5) / (document_hits + 0.5)
        )
        for index, counts in enumerate(term_frequencies):
            term_frequency = counts.get(token, 0)
            if not term_frequency:
                continue
            normalization = k1 * (
                1.0 - b + b * len(documents[index]) / average_length
            )
            scores[index] += (
                inverse_frequency
                * term_frequency
                * (k1 + 1.0)
                / (term_frequency + normalization)
            )
    return scores


def _topic_keywords(topic: str) -> set[str]:
    """Extract stemmed content words that identify a topic."""
    generic_words = set().union(
        *(_stemmed_words(word) for word in _GENERIC_TOPIC_WORDS)
    )
    return _stemmed_words(topic) - generic_words


def _is_generic_topic(topic: str) -> bool:
    """Return whether a topic contains no distinctive content terms."""
    return not _topic_keywords(topic)


def is_computation_capability(
    topic: str,
    selected_tools: Sequence[ToolSpec],
) -> bool:
    """Require both a computation word and an enabled calculator tool."""
    return (
        any(tool.name == "calculator" for tool in selected_tools)
        and bool(_COMPUTATION_WORD_PATTERN.search(topic))
    )


def _topic_keyword_coverage(topic: str, sentence: str) -> float:
    """Measure how much of a topic's key vocabulary appears in a sentence."""
    keywords = _topic_keywords(topic)
    if not keywords:
        return 0.0
    overlap = keywords & _stemmed_words(sentence)
    return len(overlap) / len(keywords)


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

