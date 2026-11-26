"""Stable heading-aware chunking for prose and tabular documents."""

import re
from pathlib import Path
from typing import TypeAlias

from pydantic import BaseModel, ConfigDict

from forgeai.ingest.loaders import Document

MetadataValue: TypeAlias = str | int | float | bool | None
HEADING_PATTERN = re.compile(r"^\s{0,3}(#{1,6})\s+(.+?)\s*#*\s*$")
SENTENCE_PATTERN = re.compile(r"(?<=[.!?])\s+")


class Chunk(BaseModel):
    """A stable document excerpt and its source metadata."""

    model_config = ConfigDict(extra="forbid")

    id: str
    doc: str
    text: str
    metadata: dict[str, MetadataValue]


def chunk_documents(
    docs: list[Document],
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> list[Chunk]:
    """Split prose by headings and sentences, and tabular data by row."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be at least one word")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be non-negative and smaller than chunk_size")

    chunks: list[Chunk] = []
    for doc in docs:
        doc_chunks = (
            _chunk_table(doc)
            if doc.type.lower() in {"csv", "xlsx"}
            else _chunk_prose(doc, chunk_size, chunk_overlap)
        )
        chunks.extend(doc_chunks)
    return chunks


def _chunk_table(doc: Document) -> list[Chunk]:
    """Represent each table row as one named, source-addressable chunk."""
    file_name = doc.file_path or Path(doc.path).name
    name = Path(file_name).name
    chunks: list[Chunk] = []
    for row_number, row in enumerate(doc.rows, start=1):
        body = "; ".join(
            f"{column}: {value}"
            for column, value in zip(doc.columns, row)
        )
        chunks.append(
            Chunk(
                id=f"{doc.path}#{row_number}",
                doc=doc.path,
                text=f"{name}: {body}",
                metadata={
                    "row": row_number,
                    "columns": ", ".join(doc.columns),
                    "type": doc.type,
                },
            )
        )
    return chunks


def _chunk_prose(doc: Document, chunk_size: int, chunk_overlap: int) -> list[Chunk]:
    """Chunk prose within Markdown heading sections and preserve sentence units."""
    output: list[Chunk] = []
    chunk_number = 1
    for heading, body in _heading_sections(doc.text):
        heading_words = _word_count(heading)
        units = _sentence_units(body)
        if heading_words >= chunk_size:
            units = _split_oversized_units([heading], chunk_size) + units
            metadata_heading = heading
            heading = ""
            capacity = chunk_size
            units = _split_oversized_units(units, chunk_size)
        else:
            metadata_heading = heading
            capacity = chunk_size - heading_words
        if not units and heading:
            units = [heading]
            heading = ""
            capacity = chunk_size
        else:
            units = _split_oversized_units(units, capacity)

        if not units:
            continue
        body_chunks = _pack_units(units, capacity, chunk_overlap)
        for body_text in body_chunks:
            text = "\n".join(part for part in (heading, body_text) if part).strip()
            if not text:
                continue
            output.append(
                Chunk(
                    id=f"{doc.path}#{chunk_number}",
                    doc=doc.path,
                    text=text,
                    metadata={
                        "type": doc.type,
                        "heading": metadata_heading,
                    },
                )
            )
            chunk_number += 1
    return output


def _heading_sections(text: str) -> list[tuple[str, str]]:
    """Split text at Markdown headings while retaining each heading as context."""
    sections: list[tuple[str, str]] = []
    current_heading = ""
    current_lines: list[str] = []
    for line in text.splitlines():
        match = HEADING_PATTERN.match(line)
        if match:
            if current_heading or current_lines:
                sections.append((current_heading, "\n".join(current_lines).strip()))
            current_heading = match.group(0).strip()
            current_lines = []
        else:
            current_lines.append(line)
    if current_heading or current_lines:
        sections.append((current_heading, "\n".join(current_lines).strip()))
    return sections


def _sentence_units(text: str) -> list[str]:
    """Split paragraphs into sentence units without breaking sentence text."""
    units: list[str] = []
    paragraphs = re.split(r"\n\s*\n", text)
    for paragraph in paragraphs:
        normalized = " ".join(line.strip() for line in paragraph.splitlines()).strip()
        if normalized:
            units.extend(
                sentence.strip()
                for sentence in SENTENCE_PATTERN.split(normalized)
                if sentence.strip()
            )
    return units


def _split_oversized_units(units: list[str], limit: int) -> list[str]:
    """Split only sentences longer than a full chunk, at word boundaries."""
    split_units: list[str] = []
    for unit in units:
        words = unit.split()
        if len(words) <= limit:
            split_units.append(unit)
        else:
            split_units.extend(
                " ".join(words[start : start + limit])
                for start in range(0, len(words), limit)
            )
    return split_units


def _pack_units(units: list[str], limit: int, overlap: int) -> list[str]:
    """Pack sentence units and carry whole-sentence overlap where it fits."""
    chunks: list[str] = []
    start = 0
    while start < len(units):
        end = start
        word_total = 0
        while end < len(units):
            unit_size = _word_count(units[end])
            if end > start and word_total + unit_size > limit:
                break
            word_total += unit_size
            end += 1
            if word_total >= limit:
                break
        chunks.append(" ".join(units[start:end]))
        if end >= len(units):
            break
        next_start = end
        overlap_words = 0
        while next_start - 1 > start:
            candidate_words = _word_count(units[next_start - 1])
            if overlap_words + candidate_words > overlap:
                break
            overlap_words += candidate_words
            next_start -= 1
        start = next_start if next_start < end else end
    return chunks


def _word_count(text: str) -> int:
    """Count whitespace-separated words consistently throughout chunking."""
    return len(text.split())
