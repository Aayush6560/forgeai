"""Offline tests for sentence-level groundability checks."""

import hashlib
import json
import re
from pathlib import Path
from typing import Callable

from forgeai.groundability import check_groundability, save_groundability
import forgeai.groundability as groundability_module
from forgeai.config import GEN_MODEL
from forgeai.ingest.chunker import Chunk
from forgeai.ingest.index import HybridIndex, ScoredChunk
from forgeai.llm import FakeLLM
from forgeai.schemas import Requirements, ToolSpec, TopicGround


def _topic_overlap(topic: str, sentence: str) -> bool:
    """Approximate the verifier with case-insensitive topic-word overlap."""
    ignored = {"a", "an", "and", "for", "of", "the", "policy", "topic"}
    topic_words = {
        token[:-1] if token.endswith("s") else token
        for token in re.findall(r"[a-z0-9]+", topic.casefold())
        if token not in ignored
    }
    sentence_words = {
        token[:-1] if token.endswith("s") else token
        for token in re.findall(r"[a-z0-9]+", sentence.casefold())
    }
    return bool(topic_words & sentence_words)


def _always_no(topic: str, sentence: str) -> bool:
    """Return a negative verifier judgment for any sentence."""
    del topic, sentence
    return False


class GroundFakeLLM(FakeLLM):
    """Fake chat and embedding responses for groundability tests."""

    def __init__(
        self,
        verdict: Callable[[str, str], bool] | None = None,
        *,
        fail_verification: bool = False,
        constant_embeddings: bool = False,
        zero_embeddings: bool = False,
    ) -> None:
        self.verdict = verdict or _topic_overlap
        self.fail_verification = fail_verification
        self.constant_embeddings = constant_embeddings
        self.zero_embeddings = zero_embeddings
        super().__init__(self._respond)

    def _respond(
        self,
        messages: list[dict[str, object]],
        _model: str,
        schema: object,
        _temperature: float,
        _seed: int,
    ) -> dict[str, object]:
        """Return a schema-appropriate probe or boolean sentence judgment."""
        del _model, _temperature, _seed
        prompt = str(messages[0]["content"])
        schema_name = getattr(schema, "__name__", "")
        if schema_name == "_ProbeQueries":
            match = re.search(r"Topic:\s*\n?(.+)", prompt)
            topic = match.group(1).strip() if match else ""
            return {"queries": [topic, f"{topic} details"]}
        if schema_name == "_SentenceVerification":
            if self.fail_verification:
                raise RuntimeError("synthetic verifier failure")
            topic_match = re.search(r"(?m)^Topic:\s*(.+)$", prompt)
            sentence_match = re.search(r"(?m)^Sentence:\s*(.+)$", prompt)
            topic = topic_match.group(1).strip() if topic_match else ""
            sentence = sentence_match.group(1).strip() if sentence_match else ""
            return {
                "states_something_about_topic": self.verdict(topic, sentence)
            }
        raise AssertionError(f"Unexpected schema: {schema_name}")

    def embed(self, texts: list[str], _model: str | None = None) -> list[list[float]]:
        """Create stable word-feature vectors with useful lexical similarity."""
        del _model
        if self.zero_embeddings:
            return [[0.0] * 128 for _ in texts]
        if self.constant_embeddings:
            return [[1.0] + [0.0] * 127 for _ in texts]
        vectors = []
        for text in texts:
            vector = [0.0] * 128
            for token in re.findall(r"[a-z0-9]+", text.casefold()):
                slot = int.from_bytes(
                    hashlib.sha256(token.encode("utf-8")).digest()[:2],
                    "big",
                ) % len(vector)
                vector[slot] += 1.0
            vectors.append(vector)
        return vectors


def make_chunk(text: str, chunk_id: str = "policy.md#1") -> Chunk:
    """Create one synthetic source passage."""
    return Chunk(
        id=chunk_id,
        doc="policy.md",
        text=text,
        metadata={"type": "md"},
    )


def make_index(
    chunks: list[Chunk],
    relevances: list[float],
) -> HybridIndex:
    """Build a local index and replace retrieval with stable synthetic results."""
    index = HybridIndex(chunks, FakeLLM([]))
    results = [
        ScoredChunk(
            chunk=chunk,
            score=0.5,
            relevance=relevance,
            dense_sim=relevance,
            bm25_raw=1.0,
        )
        for chunk, relevance in zip(chunks, relevances)
    ]
    search_requests: list[tuple[str, int, float]] = []

    def search(query: str, top_k: int, min_score: float = 0.0) -> list[ScoredChunk]:
        search_requests.append((query, top_k, min_score))
        return results[:top_k]

    index.search = search
    index.search_requests = search_requests
    return index


def make_requirements(*topics: str) -> Requirements:
    """Create requirements for the requested subjects."""
    return Requirements(
        scope="Answer questions about company policy.",
        audience="Employees",
        tone="Clear",
        must_answer=list(topics),
    )


def test_concrete_sentence_is_supported_verbatim() -> None:
    """A yes verdict with topic-word overlap supports its exact sentence."""
    sentence = (
        "Employees receive 20 days of annual leave entitlement each year."
    )
    chunk = make_chunk(sentence)

    grounds, updated = check_groundability(
        make_requirements("annual leave entitlement"),
        make_index([chunk], [0.9]),
        [chunk],
        GroundFakeLLM(),
    )

    assert grounds[0].status == "SUPPORTED"
    assert grounds[0].evidence_quote == sentence
    assert grounds[0].chunk_id == chunk.id
    assert updated.must_answer == ["annual leave entitlement"]
    assert updated.must_refuse == []


def test_high_relevance_but_no_verdict_is_partial() -> None:
    """A relevant sentence rejected by a conservative verifier stays in scope."""
    chunk = make_chunk("Employees receive 24 days of paid annual leave.")

    grounds, updated = check_groundability(
        make_requirements("annual leave"),
        make_index([chunk], [0.9]),
        [chunk],
        GroundFakeLLM(_always_no),
    )

    assert grounds[0].status == "PARTIAL"
    assert grounds[0].evidence_quote == chunk.text
    assert updated.must_answer == ["annual leave"]
    assert updated.must_refuse == []


def test_keyword_in_unretrieved_chunk_prevents_false_unsupported() -> None:
    """Corpus-wide keyword evidence keeps a missed one-word topic in scope."""
    unrelated = make_chunk("Managers review requests each week.", "other#1")
    leave = make_chunk("Employees can request leave through a manager.", "leave#1")
    leave.doc = "Leave_Policy.pdf"
    index = make_index([unrelated, leave], [0.95, 0.9])
    index.search = lambda _query, _top_k, min_score=0.0: [
        ScoredChunk(
            chunk=unrelated,
            score=0.9,
            relevance=0.9,
            dense_sim=0.9,
            bm25_raw=1.0,
        )
    ]

    grounds, updated = check_groundability(
        make_requirements("leave"),
        index,
        [unrelated, leave],
        GroundFakeLLM(_always_no),
    )

    assert grounds[0].status == "PARTIAL"
    assert grounds[0].evidence_quote == leave.text
    assert updated.must_answer == ["leave"]
    assert "leave" not in updated.must_refuse


def test_absent_one_word_topic_is_unsupported_even_with_high_relevance() -> None:
    """High retrieval relevance cannot override a missing corpus keyword."""
    chunk = make_chunk("Employees receive 24 days of paid annual leave.")

    grounds, updated = check_groundability(
        make_requirements("bonus"),
        make_index([chunk], [0.95]),
        [chunk],
        GroundFakeLLM(_always_no),
    )

    assert grounds[0].status == "UNSUPPORTED"
    assert grounds[0].reason == "Term 'bonus' does not occur in any document."
    assert updated.must_answer == []
    assert updated.must_refuse == ["bonus"]


def test_filename_heading_and_csv_columns_count_as_corpus_vocabulary() -> None:
    """Source labels keep terms found outside the extracted chunk body in scope."""
    catalog = make_chunk(
        "item: SP-1; unit_price: 10; quantity: 4",
        "spares_catalogue.csv#1",
    )
    catalog.doc = "spares_catalogue.csv"
    catalog.metadata = {
        "type": "csv",
        "columns": "Part Number, Description, Unit Price, Stock",
    }
    terms = make_chunk(
        "General conditions apply to all suppliers.",
        "supplier_terms.pdf#1",
    )
    terms.doc = "supplier_terms.pdf"
    terms.metadata = {
        "type": "pdf",
        "heading": "Supplier Payment and Delivery Terms",
    }
    chunks = [catalog, terms]

    grounds, updated = check_groundability(
        make_requirements(
            "credit rating",
            "order totals",
            "spare parts",
            "supplier payment terms",
        ),
        make_index(chunks, [0.2, 0.2]),
        chunks,
        GroundFakeLLM(_always_no),
        selected_tools=[ToolSpec(name="calculator", why="test")],
    )

    by_topic = {ground.topic: ground for ground in grounds}
    assert by_topic["credit rating"].status == "UNSUPPORTED"
    assert by_topic["order totals"].status == "SUPPORTED"
    assert by_topic["order totals"].reason == (
        "computation capability (needs a calculator tool, not document text)"
    )
    assert by_topic["spare parts"].status != "UNSUPPORTED"
    assert by_topic["supplier payment terms"].status != "UNSUPPORTED"
    assert "order totals" not in updated.must_refuse
    assert "credit rating" in updated.must_refuse


def test_stemmed_topic_terms_match_stemmed_corpus_terms() -> None:
    """Plural and singular forms use equivalent corpus-wide stemmed terms."""
    for topic, text in (
        ("password policies", "Password policy details are documented."),
        ("response times", "The response time is recorded."),
        ("response times", "Response times are recorded."),
    ):
        chunk = make_chunk(text)
        grounds, _ = check_groundability(
            make_requirements(topic),
            make_index([chunk], [0.1]),
            [chunk],
            GroundFakeLLM(_always_no),
        )
        assert grounds[0].status != "UNSUPPORTED"

    chunk = make_chunk("Employees receive annual leave.")
    grounds, updated = check_groundability(
        make_requirements("employee bonus"),
        make_index([chunk], [0.1]),
        [chunk],
        GroundFakeLLM(_always_no),
    )

    assert grounds[0].status == "UNSUPPORTED"
    assert updated.must_refuse == ["employee bonus"]


def test_generic_topics_are_not_grounded_and_computation_needs_calculator() -> None:
    """Audience filler is discarded; computations require an enabled calculator."""
    chunk = make_chunk("General helpdesk information is available.")
    grounds, updated = check_groundability(
        make_requirements("our", "staff assistance", "order totals"),
        make_index([chunk], [0.1]),
        [chunk],
        GroundFakeLLM(_always_no),
    )

    assert [ground.topic for ground in grounds] == ["order totals"]
    assert grounds[0].status == "UNSUPPORTED"
    assert updated.must_refuse == ["order totals"]
    assert "our" not in updated.must_answer
    assert "staff assistance" not in updated.must_refuse

    calculator_grounds, calculator_requirements = check_groundability(
        make_requirements("order totals"),
        make_index([chunk], [0.1]),
        [chunk],
        GroundFakeLLM(_always_no),
        selected_tools=[ToolSpec(name="calculator", why="matched computation")],
    )

    assert calculator_grounds[0].status == "SUPPORTED"
    assert calculator_grounds[0].reason == (
        "computation capability (needs a calculator tool, not document text)"
    )
    assert calculator_requirements.must_refuse == []


def test_corpus_keyword_guard_prevents_refusal_and_logs_error(
    monkeypatch,
    caplog,
) -> None:
    """A faulty unsupported result cannot refuse a topic present in the corpus."""
    chunk = make_chunk("Employees can request leave through a manager.")

    def false_unsupported(topic, _index, _chunks, _llm, _corpus_words):
        return (
            TopicGround(
                topic=topic,
                status="UNSUPPORTED",
                best_score=0.9,
                reason="Synthetic false negative.",
            ),
            False,
            [],
        )

    monkeypatch.setattr(
        groundability_module,
        "_check_topic",
        false_unsupported,
    )
    caplog.set_level("ERROR", logger="forgeai.groundability")

    grounds, updated = check_groundability(
        make_requirements("leave"),
        make_index([chunk], [0.9]),
        [chunk],
        GroundFakeLLM(),
    )

    assert grounds[0].status == "PARTIAL"
    assert updated.must_refuse == []
    assert "Prevented corpus-supported topic" in caplog.text


def test_low_relevance_absent_topic_moves_to_refusal() -> None:
    """An absent topic with low retrieval and sentence scores is unsupported."""
    chunk = make_chunk("Employees receive annual leave each year.")

    grounds, updated = check_groundability(
        make_requirements("individual bonus amounts"),
        make_index([chunk], [0.05]),
        [chunk],
        GroundFakeLLM(_always_no),
    )

    assert grounds[0].status == "UNSUPPORTED"
    assert grounds[0].evidence_quote == ""
    assert grounds[0].chunk_id == ""
    assert updated.must_answer == []
    assert updated.must_refuse == ["individual bonus amounts"]
    assert any("no supporting information" in gap for gap in updated.open_gaps)


def test_missing_bonus_keyword_stays_unsupported_at_high_embedding_relevance() -> None:
    """A shared generic word cannot outweigh the absent distinctive bonus term."""
    chunks = [
        make_chunk("Employees receive 24 days of paid annual leave.", "leave#1"),
        make_chunk(
            "The meal allowance amount is 35 units; receipts are needed above 50.",
            "travel#1",
        ),
        make_chunk("Gifts valued over 100 must be declared.", "conduct#1"),
    ]
    grounds, updated = check_groundability(
        make_requirements("individual bonus amount"),
        make_index(chunks, [0.95, 0.9, 0.85]),
        chunks,
        GroundFakeLLM(constant_embeddings=True),
    )

    assert grounds[0].status == "UNSUPPORTED"
    assert grounds[0].best_score >= 0.65
    assert "bonus" in grounds[0].reason
    assert updated.must_refuse == ["individual bonus amount"]


def test_unreliable_guard_does_not_downgrade_topics_without_keyword_overlap(
    caplog,
) -> None:
    """High retrieval scores alone cannot trigger the verifier downgrade."""
    chunks = [
        make_chunk("Employees may submit approved forms.", "policy.md#1"),
        make_chunk("Managers review requests each week.", "policy.md#2"),
    ]
    grounds, updated = check_groundability(
        make_requirements("bonus amount", "stock options"),
        make_index(chunks, [0.9, 0.8]),
        chunks,
        GroundFakeLLM(_always_no),
    )

    assert [ground.status for ground in grounds] == ["UNSUPPORTED", "UNSUPPORTED"]
    assert updated.must_answer == []
    assert updated.must_refuse == ["bonus amount", "stock options"]
    assert not any("verifier looked unreliable" in gap.casefold() for gap in updated.open_gaps)
    assert "looked unreliable" not in caplog.text


def test_unreliable_guard_downgrades_only_high_relevance_keyword_matches(
    caplog,
) -> None:
    """The verifier guard downgrades false negatives only with keyword evidence."""
    chunks = [
        make_chunk("Leave may be requested through a manager.", "leave#1"),
        make_chunk("Travel may be booked through the portal.", "travel#1"),
    ]
    grounds, updated = check_groundability(
        make_requirements("leave", "travel"),
        make_index(chunks, [0.9, 0.8]),
        chunks,
        GroundFakeLLM(_always_no, zero_embeddings=True),
    )

    assert [ground.status for ground in grounds] == ["PARTIAL", "PARTIAL"]
    assert updated.must_refuse == []
    assert any("verifier looked unreliable" in gap.casefold() for gap in updated.open_gaps)
    assert "looked unreliable" in caplog.text


def test_debug_record_is_per_sentence_and_retains_verdict(tmp_path: Path) -> None:
    """Diagnostics identify the exact sentence and the boolean judgment."""
    sentence = "Employees receive 24 days of paid annual leave."
    chunk = make_chunk(sentence)

    check_groundability(
        make_requirements("annual leave"),
        make_index([chunk], [0.9]),
        [chunk],
        GroundFakeLLM(),
        debug_out_dir=tmp_path,
    )

    records = json.loads(
        (tmp_path / "groundability_debug.json").read_text(encoding="utf-8")
    )
    record = next(row for row in records if row["chunk_id"] == chunk.id)
    assert record["sentence"] == sentence
    assert record["states_something_about_topic"] is True
    assert record["keyword_overlap"] is True
    assert record["relevance"] >= 0.65
    assert "quote" not in record


def test_verifier_failure_is_conservatively_partial() -> None:
    """A failed yes/no call does not turn a topic into a refusal."""
    chunk = make_chunk("Employees receive annual leave each year.")

    grounds, updated = check_groundability(
        make_requirements("annual leave"),
        make_index([chunk], [0.8]),
        [chunk],
        GroundFakeLLM(fail_verification=True),
    )

    assert grounds[0].status == "PARTIAL"
    assert updated.must_answer == ["annual leave"]
    assert updated.must_refuse == []
    assert any("could not verify" in gap.casefold() for gap in updated.open_gaps)


def test_probe_always_includes_topic_text() -> None:
    """The literal topic is used as a retrieval probe regardless of model output."""
    chunk = make_chunk("Employees receive annual leave each year.")
    chunk.doc = "Leave_Policy.pdf"
    chunk.metadata["heading"] = "Annual Leave Rules"
    index = make_index([chunk], [0.8])

    check_groundability(
        make_requirements("leave"),
        index,
        [chunk],
        GroundFakeLLM(),
    )

    queries = [query for query, _, _ in index.search_requests]
    assert "leave" in queries
    assert "leave policy" in queries
    assert "leave rules" in queries
    assert "leave annual rules" in queries
    assert all(min_score == 0.0 for _, _, min_score in index.search_requests)
    assert all(top_k >= 1 for _, top_k, _ in index.search_requests)


def test_verify_model_is_used_only_for_sentence_verification(
    monkeypatch,
) -> None:
    """Probe generation uses the default model; yes/no checks use override."""
    monkeypatch.setattr(groundability_module, "VERIFY_MODEL", "verify-specialist")
    chunk = make_chunk("Employees receive annual leave each year.")
    llm = GroundFakeLLM()

    check_groundability(
        make_requirements("annual leave"),
        make_index([chunk], [0.9]),
        [chunk],
        llm,
    )

    chat_calls = [call for call in llm.calls if "messages" in call]
    assert chat_calls[0]["model"] == GEN_MODEL
    assert all(call["model"] == "verify-specialist" for call in chat_calls[1:])


def test_save_groundability_writes_json(tmp_path: Path) -> None:
    """Groundability results persist as a JSON list."""
    save_groundability(
        [TopicGround(topic="annual leave", status="UNSUPPORTED", best_score=0.1)],
        tmp_path,
    )

    assert (tmp_path / "groundability.json").is_file()
