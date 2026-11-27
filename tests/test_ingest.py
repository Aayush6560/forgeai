"""Offline tests for document ingestion, chunking, and hybrid search."""

import hashlib
import re
from pathlib import Path

import pandas as pd
import pytest
from pypdf import PdfWriter

from forgeai.ingest import (
    Chunk,
    Document,
    HybridIndex,
    build_inventory,
    chunk_documents,
    load_folder,
)
from forgeai.llm import FakeLLM


class DeterministicFakeLLM(FakeLLM):
    """Fake model with hashed word embeddings and inspectable batches."""

    def __init__(self) -> None:
        super().__init__(lambda messages, model, schema, temperature, seed: "Summary")
        self.embedding_batches: list[list[str]] = []

    def embed(self, texts: list[str], model: str | None = None) -> list[list[float]]:
        self.embedding_batches.append(list(texts))
        return [_hashed_embedding(text) for text in texts]


class ControlledEmbeddingLLM(FakeLLM):
    """Fake model returning explicitly assigned vectors for relevance tests."""

    def __init__(self, vectors: dict[str, list[float]]) -> None:
        super().__init__(lambda messages, model, schema, temperature, seed: "unused")
        self.vectors = vectors

    def embed(self, texts: list[str], model: str | None = None) -> list[list[float]]:
        return [self.vectors[text] for text in texts]


def _hashed_embedding(text: str, dimensions: int = 128) -> list[float]:
    """Hash ordinary alphabetic words while omitting model-like part numbers."""
    vector = [0.0] * dimensions
    for token in re.findall(r"[a-z]{3,}", text.lower()):
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        index = int.from_bytes(digest[:4], "big") % dimensions
        vector[index] += 1.0
    return vector


def test_chunk_ids_are_stable_across_runs() -> None:
    """Identical documents and settings yield identical chunk identifiers."""
    docs = [
        Document(
            path="manual.md",
            type="md",
            text=(
                "# Overview\nFirst sentence. Second sentence. Third sentence. "
                "Fourth sentence.\n\n# Details\nAnother section follows."
            ),
        )
    ]

    first = chunk_documents(docs, chunk_size=6, chunk_overlap=2)
    second = chunk_documents(docs, chunk_size=6, chunk_overlap=2)

    assert [chunk.id for chunk in first] == [chunk.id for chunk in second]
    assert all(chunk.id.startswith("manual.md#") for chunk in first)


def test_chunk_size_is_respected_even_for_long_headings() -> None:
    """Oversized headings are split rather than making oversized chunks."""
    doc = Document(
        path="long-heading.md",
        type="md",
        text="# One two three four five six\nBody sentence follows.",
    )

    chunks = chunk_documents([doc], chunk_size=4, chunk_overlap=1)

    assert chunks
    assert all(len(chunk.text.split()) <= 4 for chunk in chunks)


def test_empty_and_scanned_pdfs_produce_warnings(tmp_path: Path) -> None:
    """Empty and image-only PDFs are retained as warning-bearing documents."""
    empty_pdf = tmp_path / "empty.pdf"
    empty_pdf.write_bytes(b"")
    scanned_pdf = tmp_path / "scanned.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=72, height=72)
    with scanned_pdf.open("wb") as file:
        writer.write(file)

    documents = load_folder(tmp_path)

    assert len(documents) == 2
    assert any("empty" in warning.lower() for warning in documents[0].warnings)
    assert any(
        "no extractable text" in warning.lower()
        for warning in documents[1].warnings
    )


def test_loader_handles_non_utf8_and_filename_spaces(tmp_path: Path) -> None:
    """Text decoding falls back safely and filenames with spaces are flagged."""
    source = tmp_path / "notes with spaces.txt"
    source.write_bytes(b"caf\xe9")

    documents = load_folder(tmp_path)

    assert documents[0].text == "café"
    assert any("Latin-1" in warning for warning in documents[0].warnings)
    assert any("spaces" in warning for warning in documents[0].warnings)


def test_loader_warns_and_skips_metadata_files(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Brief and trap metadata are logged and excluded from source documents."""
    (tmp_path / "policy.md").write_text("Policy text.", encoding="utf-8")
    (tmp_path / "TRAPS.md").write_text("Unanswerable topics.", encoding="utf-8")
    (tmp_path / "brief.txt").write_text("A user brief.", encoding="utf-8")

    with caplog.at_level("WARNING"):
        documents = load_folder(tmp_path)

    assert [document.path for document in documents] == ["policy.md"]
    assert "TRAPS.md" in caplog.text
    assert "brief.txt" in caplog.text


def test_each_csv_row_becomes_one_named_chunk(tmp_path: Path) -> None:
    """Tabular chunking emits one filename-prefixed chunk per source row."""
    source = tmp_path / "parts list.csv"
    source.write_text("part,description\nZX-1,Valve\nZX-2,Pump\n", encoding="utf-8")
    documents = load_folder(tmp_path)

    chunks = chunk_documents(documents)

    assert len(chunks) == 2
    assert chunks[0].id == "parts list.csv#1"
    assert chunks[0].text.startswith("parts list.csv:")
    assert "part: ZX-1" in chunks[0].text
    assert "description: Valve" in chunks[0].text


def test_xlsx_loads_columns_and_chunks_one_row_each(tmp_path: Path) -> None:
    """XLSX files expose headers and become one chunk per spreadsheet row."""
    source = tmp_path / "inventory.xlsx"
    pd.DataFrame([{"part": "ZX-1"}, {"part": "ZX-2"}]).to_excel(
        source,
        index=False,
    )

    documents = load_folder(tmp_path)
    chunks = chunk_documents(documents)

    assert documents[0].columns == ["part"]
    assert len(chunks) == 2
    assert chunks[1].text == "inventory.xlsx: part: ZX-2"


def test_inventory_uses_only_five_csv_sample_rows() -> None:
    """CSV summary prompts contain headers and at most five records."""
    doc = Document(
        path="table.csv",
        type="csv",
        text="",
        columns=["item", "value"],
        rows=[[f"row-{index}", str(index)] for index in range(1, 8)],
    )
    llm = DeterministicFakeLLM()

    inventory = build_inventory([doc], llm)

    prompt = llm.calls[0]["messages"][0]["content"]
    assert "Columns: item, value" in prompt
    assert "row-5" in prompt
    assert "row-6" not in prompt
    assert inventory[0].n_chars > 0
    assert inventory[0].summary == "Summary"


def test_inventory_summary_falls_back_to_first_300_characters() -> None:
    """Failed summary requests use the deterministic document excerpt."""
    text = "x" * 400
    doc = Document(path="long.txt", type="txt", text=text)
    llm = FakeLLM([])

    inventory = build_inventory([doc], llm)

    assert inventory[0].summary == text[:300]


def test_inventory_summary_prompt_is_limited_to_6000_characters() -> None:
    """Long document text is capped before it is sent for summarization."""
    doc = Document(path="long.txt", type="txt", text="x" * 8_000)
    llm = DeterministicFakeLLM()

    build_inventory([doc], llm)

    prompt = llm.calls[0]["messages"][0]["content"]
    assert "x" * 6_000 in prompt
    assert "x" * 6_001 not in prompt


def _part_number_chunks() -> list[Chunk]:
    """Provide one generic item and one exact part-number match."""
    return [
        Chunk(
            id="generic.txt#1",
            doc="generic.txt",
            text="General maintenance guidance for common equipment.",
            metadata={},
        ),
        Chunk(
            id="parts.txt#1",
            doc="parts.txt",
            text="The replacement part number is ZX-400.",
            metadata={},
        ),
        Chunk(
            id="archive.txt#1",
            doc="archive.txt",
            text="Archived equipment notes and service history.",
            metadata={},
        ),
    ]


def test_bm25_finds_exact_part_number_that_dense_only_misses() -> None:
    """Lexical search preserves exact part identifiers absent from dense vectors."""
    chunks = _part_number_chunks()
    llm = DeterministicFakeLLM()
    bm25_index = HybridIndex(chunks, llm, hybrid_alpha=0.0)
    dense_index = HybridIndex(chunks, llm, hybrid_alpha=1.0)

    bm25_result = bm25_index.search("ZX-400", top_k=1)
    dense_result = dense_index.search("ZX-400", top_k=1)

    assert bm25_result[0].chunk.id == "parts.txt#1"
    assert dense_result[0].chunk.id == "generic.txt#1"


def test_hybrid_alpha_endpoints_select_one_ranker() -> None:
    """Fusion alpha zero and one reproduce lexical and dense ordering."""
    chunks = _part_number_chunks()
    llm = DeterministicFakeLLM()
    bm25_index = HybridIndex(chunks, llm, hybrid_alpha=0.0)
    dense_index = HybridIndex(chunks, llm, hybrid_alpha=1.0)

    assert bm25_index.search("ZX-400", top_k=2)[0].chunk.id == "parts.txt#1"
    assert dense_index.search("ZX-400", top_k=2)[0].chunk.id == "generic.txt#1"


def test_index_save_load_reuses_embeddings(tmp_path: Path) -> None:
    """Saved indexes round-trip chunks without recomputing document vectors."""
    chunks = _part_number_chunks()
    llm = DeterministicFakeLLM()
    index = HybridIndex(chunks, llm, hybrid_alpha=0.25, batch_size=1)
    original_batch_count = len(llm.embedding_batches)
    index.save(tmp_path / "saved-index")

    loaded = HybridIndex.load(tmp_path / "saved-index", llm)

    assert len(llm.embedding_batches) == original_batch_count
    assert loaded.chunks == chunks
    assert loaded.hybrid_alpha == 0.25
    assert loaded.search("ZX-400", top_k=2) == index.search("ZX-400", top_k=2)


def test_search_min_score_filters_low_ranked_results() -> None:
    """A minimum score excludes results below the absolute relevance threshold."""
    chunks = [
        Chunk(id=f"doc-{i}#1", doc=f"doc-{i}", text=text, metadata={})
        for i, text in enumerate(
            ["Exact ZX-400 part", "Generic maintenance", "Other unrelated content"],
            start=1,
        )
    ]
    index = HybridIndex(chunks, DeterministicFakeLLM(), hybrid_alpha=0.0)

    results = index.search("ZX-400", top_k=3, min_score=0.05)

    assert len(results) == 1
    assert results[0].chunk.id == "doc-1#1"
    assert results[0].relevance == 0.05
    assert 0.0 <= results[0].score <= 1.0
    assert 0.0 <= results[0].dense_sim <= 1.0
    assert isinstance(results[0].bm25_raw, float)


def _controlled_relevance_index() -> HybridIndex:
    """Build an index where relevance and unrelated query vectors are distinct."""
    chunks = [
        Chunk(
            id="leave-policy#1",
            doc="leave-policy",
            text="Annual vacation days policy.",
            metadata={},
        ),
        Chunk(
            id="weather#1",
            doc="weather",
            text="Weather forecast conditions.",
            metadata={},
        ),
        Chunk(
            id="travel#1",
            doc="travel",
            text="Premium economy travel guidance.",
            metadata={},
        ),
    ]
    llm = ControlledEmbeddingLLM(
        {
            "Annual vacation days policy.": [1.0, 0.0, 0.0],
            "Weather forecast conditions.": [0.0, 0.0, 1.0],
            "Premium economy travel guidance.": [0.0, 0.0, 0.0],
            "how many vacation days do I get?": [0.8, 0.6, 0.0],
            "what is the capital of France?": [0.0, 1.0, 0.0],
        }
    )
    return HybridIndex(chunks, llm, hybrid_alpha=1.0)


def test_unrelated_query_has_lower_absolute_relevance() -> None:
    """Relevance reflects absolute query/chunk similarity, not result-set rank."""
    index = _controlled_relevance_index()
    relevant = index.search("how many vacation days do I get?", top_k=3)
    unrelated = index.search("what is the capital of France?", top_k=3)

    assert max(result.relevance for result in relevant) >= 0.8
    assert max(result.relevance for result in unrelated) < 0.2


def test_min_score_removes_results_for_unrelated_query() -> None:
    """The relevance threshold removes chunks with weak absolute similarity."""
    index = _controlled_relevance_index()

    assert index.search(
        "what is the capital of France?",
        top_k=3,
        min_score=0.2,
    ) == []


def test_top_result_relevance_is_not_forced_to_one() -> None:
    """The top-ranked match retains its cosine-derived, sub-one relevance."""
    results = _controlled_relevance_index().search(
        "how many vacation days do I get?",
        top_k=3,
    )

    assert results[0].chunk.id == "leave-policy#1"
    assert results[0].dense_sim == 0.8
    assert results[0].relevance == pytest.approx(0.85)
    assert results[0].relevance < 1.0


def test_premium_economy_has_positive_bm25_in_two_chunk_corpus() -> None:
    """Positive IDF keeps exact lexical matches useful in tiny corpora."""
    chunks = [
        Chunk(
            id="travel#1",
            doc="travel",
            text="Premium economy seats require approval.",
            metadata={},
        ),
        Chunk(
            id="leave#1",
            doc="leave",
            text="Annual vacation days are paid.",
            metadata={},
        ),
    ]
    llm = ControlledEmbeddingLLM(
        {
            "Premium economy seats require approval.": [1.0, 0.0],
            "Annual vacation days are paid.": [0.0, 1.0],
            "PREMIUM, economy!": [1.0, 0.0],
        }
    )
    index = HybridIndex(chunks, llm, hybrid_alpha=0.0)

    results = index.search("PREMIUM, economy!", top_k=2)

    assert results[0].chunk.id == "travel#1"
    assert results[0].bm25_raw > 0.0


def test_query_without_matching_terms_gets_no_relevance_bonus() -> None:
    """Dense relevance is unchanged when there are no exact lexical terms."""
    chunks = [
        Chunk(
            id="leave#1",
            doc="leave",
            text="Annual vacation policy.",
            metadata={},
        ),
        Chunk(
            id="travel#1",
            doc="travel",
            text="Premium economy flights.",
            metadata={},
        ),
    ]
    llm = ControlledEmbeddingLLM(
        {
            "Annual vacation policy.": [0.615, 0.7887, 0.0],
            "Premium economy flights.": [0.0, 0.0, 1.0],
            "capital of France": [1.0, 0.0, 0.0],
        }
    )
    index = HybridIndex(chunks, llm)

    result = index.search("capital of France", top_k=2)[0]

    assert 0.6 < result.dense_sim < 0.63
    assert result.relevance == result.dense_sim


def test_stopword_only_overlap_gets_no_relevance_bonus() -> None:
    """Shared English stopwords do not trigger the lexical relevance bonus."""
    chunks = [
        Chunk(
            id="leave#1",
            doc="leave",
            text="How do you get there?",
            metadata={},
        ),
        Chunk(
            id="travel#1",
            doc="travel",
            text="Premium economy flights.",
            metadata={},
        ),
    ]
    llm = ControlledEmbeddingLLM(
        {
            "How do you get there?": [0.615, 0.7887, 0.0],
            "Premium economy flights.": [0.0, 0.0, 1.0],
            "how do I get?": [1.0, 0.0, 0.0],
        }
    )
    index = HybridIndex(chunks, llm)

    result = index.search("how do I get?", top_k=2)[0]

    assert 0.6 < result.dense_sim < 0.63
    assert result.relevance == result.dense_sim


def test_empty_hybrid_index_returns_no_results() -> None:
    """Constructing or searching an empty index does not fail."""
    index = HybridIndex([], DeterministicFakeLLM())

    assert index.search("anything", top_k=5) == []
