"""Offline tests for groundability search and evidence verification."""

import json
from pathlib import Path

from forgeai.groundability import check_groundability, save_groundability
from forgeai.ingest.chunker import Chunk
from forgeai.ingest.index import HybridIndex, ScoredChunk
from forgeai.llm import FakeLLM
from forgeai.schemas import Requirements, TopicGround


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
    """Build a local index and replace search with stable synthetic results."""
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


def make_requirements(topic: str) -> Requirements:
    """Create requirements with one subject to check."""
    return Requirements(
        scope="Answer questions about company policy.",
        audience="Employees",
        tone="Clear",
        must_answer=[topic],
    )


def test_supporting_sentence_is_verified() -> None:
    """A verbatim quote from a high-relevance passage supports the topic."""
    passage = "Employees receive 20 days of annual leave each year."
    chunk = make_chunk(passage)
    llm = FakeLLM(
        [
            {"queries": ["annual leave entitlement", "days of leave"]},
            {
                "supported": True,
                "partial": False,
                "quote": "EMPLOYEES receive 20 days of annual leave each year.",
            },
        ]
    )

    grounds, updated = check_groundability(
        make_requirements("annual leave entitlement"),
        make_index([chunk], [0.9]),
        [chunk],
        llm,
    )

    assert grounds[0].status == "SUPPORTED"
    assert grounds[0].evidence_quote == "EMPLOYEES receive 20 days of annual leave each year."
    assert grounds[0].chunk_id == chunk.id
    assert updated.must_answer == ["annual leave entitlement"]
    assert updated.must_refuse == []


def test_scratch_policy_topics_are_classified_from_their_sentences() -> None:
    """Scratch leave/travel facts are supported while bonus amounts are absent."""
    leave_text = (
        "Employees receive 24 days of paid annual leave. "
        "Unused leave up to 5 days carries over."
    )
    travel_text = (
        "Flights over 6 hours may be booked in premium economy "
        "with manager approval."
    )
    leave_chunk = make_chunk(leave_text, "policy.md#1")
    travel_chunk = make_chunk(travel_text, "policy.md#2")
    llm = FakeLLM(
        [
            {"queries": ["annual leave days", "paid leave days"]},
            {
                "supported": True,
                "partial": False,
                "quote": "Employees receive 24 days of paid annual leave.",
            },
            {"supported": False, "partial": False, "quote": ""},
            {"queries": ["travel policy flights", "premium economy"]},
            {"supported": False, "partial": False, "quote": ""},
            {
                "supported": True,
                "partial": False,
                "quote": "Flights over 6 hours may be booked in premium economy with manager approval.",
            },
            {"queries": ["individual bonus", "bonus amount per person"]},
            {"supported": False, "partial": False, "quote": ""},
            {"supported": False, "partial": False, "quote": ""},
        ]
    )
    requirements = Requirements(
        scope="HR policy questions",
        audience="Shore staff",
        tone="Clear",
        must_answer=["leave policy", "travel policy", "bonus amount"],
    )

    index = make_index([leave_chunk, travel_chunk], [0.9, 0.8])
    grounds, updated = check_groundability(
        requirements,
        index,
        [leave_chunk, travel_chunk],
        llm,
    )

    assert any(query == "leave policy" for query, _, _ in index.search_requests)
    assert all(min_score == 0.0 for _, _, min_score in index.search_requests)
    assert all(top_k >= 2 for _, top_k, _ in index.search_requests)
    assert [ground.status for ground in grounds] == [
        "SUPPORTED",
        "SUPPORTED",
        "UNSUPPORTED",
    ]
    assert grounds[0].evidence_quote == (
        "Employees receive 24 days of paid annual leave."
    )
    assert grounds[1].evidence_quote == (
        "Flights over 6 hours may be booked in premium economy "
        "with manager approval."
    )
    assert updated.must_answer == ["leave policy", "travel policy"]
    assert updated.must_refuse == ["bonus amount"]


def test_quote_without_final_period_is_accepted() -> None:
    """Punctuation normalization allows the model to omit a sentence period."""
    passage = "Employees receive 24 days of paid annual leave."
    chunk = make_chunk(passage)
    llm = FakeLLM(
        [
            {"queries": ["annual leave"]},
            {
                "supported": True,
                "partial": False,
                "quote": "Employees receive 24 days of paid annual leave",
            },
        ]
    )

    grounds, _ = check_groundability(
        make_requirements("leave policy"),
        make_index([chunk], [0.9]),
        [chunk],
        llm,
    )

    assert grounds[0].status == "SUPPORTED"
    assert grounds[0].evidence_quote == (
        "Employees receive 24 days of paid annual leave"
    )


def test_quote_with_ninety_percent_contiguous_word_match_is_accepted() -> None:
    """The fallback matcher tolerates a small mismatch in a long quote."""
    passage = (
        "Employees receive 24 days of paid annual leave each year under the "
        "current company leave policy for eligible full time staff."
    )
    approximate_quote = passage.replace("staff.", "workers.")
    chunk = make_chunk(passage)
    llm = FakeLLM(
        [
            {"queries": ["annual leave policy"]},
            {
                "supported": True,
                "partial": False,
                "quote": approximate_quote,
            },
        ]
    )

    grounds, _ = check_groundability(
        make_requirements("leave policy"),
        make_index([chunk], [0.9]),
        [chunk],
        llm,
    )

    assert grounds[0].status == "SUPPORTED"
    assert grounds[0].evidence_quote == approximate_quote


def test_absent_topic_moves_to_refusal_with_gap() -> None:
    """A topic with no verified quote is refused and gets an explanatory gap."""
    chunk = make_chunk("Employees receive annual leave each year.")
    topic = "individual bonus amounts"
    llm = FakeLLM(
        [
            {"queries": ["bonus amount", "employee bonus"]},
            {"supported": False, "partial": False, "quote": ""},
        ]
    )

    grounds, updated = check_groundability(
        make_requirements(topic),
        make_index([chunk], [0.05]),
        [chunk],
        llm,
    )

    assert grounds[0].status == "UNSUPPORTED"
    assert grounds[0].evidence_quote == ""
    assert grounds[0].chunk_id == ""
    assert updated.must_answer == []
    assert updated.must_refuse == [topic]
    assert (
        f"Brief asks for '{topic}' but the documents contain no supporting information"
        in updated.open_gaps
    )


def test_fabricated_quote_is_rejected() -> None:
    """A plausible but absent model quote is not treated as evidence."""
    chunk = make_chunk("The travel policy requires receipts for expenses.")
    llm = FakeLLM(
        [
            {"queries": ["expense receipts", "travel reimbursement"]},
            {
                "supported": True,
                "partial": False,
                "quote": "Bonus payments are based on annual salary.",
            },
        ]
    )

    grounds, updated = check_groundability(
        make_requirements("travel expense receipts"),
        make_index([chunk], [0.95]),
        [chunk],
        llm,
    )

    assert grounds[0].status == "UNSUPPORTED"
    assert grounds[0].evidence_quote == ""
    assert updated.must_refuse == ["travel expense receipts"]


def test_quote_debug_explains_fabricated_quote_rejection(tmp_path: Path) -> None:
    """Debug JSON retains the raw verdict and the quote mismatch explanation."""
    passage = "Employees receive 24 days of paid annual leave."
    chunk = make_chunk(passage)
    llm = FakeLLM(
        [
            {"queries": ["annual leave"]},
            {
                "supported": True,
                "partial": False,
                "quote": "Employees receive a 40% bonus.",
            },
        ]
    )

    check_groundability(
        make_requirements("leave policy"),
        make_index([chunk], [0.9]),
        [chunk],
        llm,
        debug_out_dir=tmp_path,
    )

    debug_rows = json.loads(
        (tmp_path / "groundability_debug.json").read_text(encoding="utf-8")
    )
    record = next(row for row in debug_rows if row["chunk_id"] == chunk.id)
    assert record["supported"] is True
    assert record["partial"] is False
    assert record["quote"] == "Employees receive a 40% bonus."
    assert record["quote_passed"] is False
    assert "failed normalized substring" in record["failure_reason"]


def test_llm_failure_is_conservatively_partial() -> None:
    """LLM errors do not raise and are noted as an unverifiable partial result."""
    chunk = make_chunk("Employees receive annual leave each year.")

    grounds, updated = check_groundability(
        make_requirements("annual leave"),
        make_index([chunk], [0.8]),
        [chunk],
        FakeLLM([]),
    )

    assert grounds[0].status == "PARTIAL"
    assert any("could not verify" in gap.casefold() for gap in updated.open_gaps)
    assert updated.must_answer == ["annual leave"]


def test_partial_verdict_stays_in_must_answer() -> None:
    """A verified partial passage yields PARTIAL and an explanatory gap."""
    passage = "Employees may request leave through their manager."
    chunk = make_chunk(passage)
    llm = FakeLLM(
        [
            {"queries": ["leave request", "manager leave approval"]},
            {
                "supported": False,
                "partial": True,
                "quote": passage,
            },
        ]
    )

    grounds, updated = check_groundability(
        make_requirements("leave eligibility and duration"),
        make_index([chunk], [0.85]),
        [chunk],
        llm,
    )

    assert grounds[0].status == "PARTIAL"
    assert grounds[0].evidence_quote == passage
    assert updated.must_answer == ["leave eligibility and duration"]
    assert any("only part" in gap.casefold() for gap in updated.open_gaps)


def test_full_supporting_chunk_wins_over_higher_ranked_partial_chunk() -> None:
    """Any sufficiently relevant full quote supports the topic."""
    partial_chunk = make_chunk(
        "Employees may request leave through their manager.",
        "policy.md#1",
    )
    full_text = "Employees receive 20 days of annual leave each year."
    full_chunk = make_chunk(full_text, "policy.md#2")
    llm = FakeLLM(
        [
            {"queries": ["annual leave entitlement", "days of leave"]},
            {
                "supported": False,
                "partial": True,
                "quote": "Employees may request leave through their manager.",
            },
            {
                "supported": True,
                "partial": False,
                "quote": full_text,
            },
        ]
    )

    grounds, _ = check_groundability(
        make_requirements("annual leave entitlement"),
        make_index([partial_chunk, full_chunk], [0.95, 0.8]),
        [partial_chunk, full_chunk],
        llm,
    )

    assert grounds[0].status == "SUPPORTED"
    assert grounds[0].chunk_id == full_chunk.id
    assert grounds[0].evidence_quote == full_text


def test_save_groundability_writes_json(tmp_path: Path) -> None:
    """Groundability results persist as a JSON list."""
    save_groundability(
        [
            TopicGround(
                topic="annual leave",
                status="UNSUPPORTED",
                best_score=0.1,
            ),
        ],
        tmp_path,
    )

    assert (tmp_path / "groundability.json").is_file()
