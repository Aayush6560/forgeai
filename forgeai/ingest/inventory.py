"""Deterministic document inventory generation with LLM-written summaries."""

import logging
import re

from forgeai.ingest.loaders import Document
from forgeai.llm import LLM, load_prompt
from forgeai.schemas import DocInventoryItem

logger = logging.getLogger(__name__)
SUMMARY_INPUT_LIMIT = 12_000
CSV_SAMPLE_ROWS = 5


def build_inventory(docs: list[Document], llm: LLM) -> list[DocInventoryItem]:
    """Create metadata for each document, falling back when summary calls fail."""
    inventory: list[DocInventoryItem] = []
    for doc in docs:
        content = _inventory_content(doc)
        summary = _summarize(doc, content, llm)
        headings = _extract_headings(doc.text)
        inventory.append(
            DocInventoryItem(
                path=doc.path,
                type=doc.type,
                n_chars=len(content),
                headings=headings,
                summary=summary,
                warnings=list(doc.warnings),
            )
        )
    return inventory


def _inventory_content(doc: Document) -> str:
    """Prepare document text, restricting tabular context to five sample rows."""
    if doc.type.lower() in {"csv", "xlsx"}:
        lines = [f"Columns: {', '.join(doc.columns)}"]
        for row in doc.rows[:CSV_SAMPLE_ROWS]:
            lines.append(
                "; ".join(
                    f"{column}: {value}"
                    for column, value in zip(doc.columns, row)
                )
            )
        return "\n".join(lines)
    return doc.text


def _summarize(doc: Document, content: str, llm: LLM) -> str:
    """Request a brief summary, using a deterministic excerpt on failure."""
    excerpt = content[:SUMMARY_INPUT_LIMIT]
    try:
        prompt = load_prompt("doc_summary", content=excerpt)
        response = llm.chat([{"role": "user", "content": prompt}])
        if isinstance(response, str) and response.strip():
            return response.strip()
        logger.warning("Empty summary response for %s; using excerpt fallback", doc.path)
    except Exception:
        logger.exception("Could not summarize document %s; using excerpt fallback", doc.path)
    return excerpt[:300]


def _extract_headings(text: str) -> list[str]:
    """Extract Markdown-style headings without requiring model inference."""
    return [
        match.group(1).strip()
        for line in text.splitlines()
        if (match := re.match(r"^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$", line))
    ]
