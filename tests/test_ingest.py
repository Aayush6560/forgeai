"""Offline tests for document ingestion, chunking, and hybrid search."""

import hashlib
import re
from pathlib import Path

import pandas as pd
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
    """A minimum score excludes weaker reciprocal-rank results."""
    chunks = [
        Chunk(id=f"doc-{i}#1", doc=f"doc-{i}", text=text, metadata={})
        for i, text in enumerate(
            ["Exact ZX-400 part", "Generic maintenance", "Other unrelated content"],
            start=1,
        )
    ]
    index = HybridIndex(chunks, DeterministicFakeLLM(), hybrid_alpha=0.0)

    results = index.search("ZX-400", top_k=3, min_score=0.75)

    assert len(results) == 1
    assert results[0].chunk.id == "doc-1#1"
    assert 0.0 <= results[0].score <= 1.0


def test_empty_hybrid_index_returns_no_results() -> None:
    """Constructing or searching an empty index does not fail."""
    index = HybridIndex([], DeterministicFakeLLM())

    assert index.search("anything", top_k=5) == []
