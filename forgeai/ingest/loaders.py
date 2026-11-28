"""Resilient readers for supported source document formats."""

import logging
import re
from io import StringIO
from pathlib import Path

import pandas as pd
from pydantic import BaseModel, Field
from pypdf import PdfReader
from docx import Document as WordDocument

logger = logging.getLogger(__name__)
SUPPORTED_TYPES = {".pdf", ".docx", ".md", ".txt", ".csv", ".xlsx"}


class Document(BaseModel):
    """Loaded document content and any issues encountered while reading it."""

    path: str
    type: str
    text: str
    warnings: list[str] = Field(default_factory=list)
    columns: list[str] = Field(default_factory=list)
    rows: list[list[str]] = Field(default_factory=list)
    file_path: str | None = None


def load_folder(path: str | Path) -> list[Document]:
    """Recursively load supported files, retaining failures as warnings."""
    root = Path(path)
    try:
        if not root.is_dir():
            logger.warning("Document folder is missing or not a directory: %s", root)
            return []
        files = sorted((item for item in root.rglob("*") if item.is_file()), key=str)
    except OSError:
        logger.exception("Could not enumerate document folder %s", root)
        return []

    documents: list[Document] = []
    for file_path in files:
        if file_path.name.casefold() in {"brief.txt", "traps.md"}:
            logger.warning(
                "Ignoring metadata file outside the document corpus: %s",
                file_path,
            )
            continue
        relative_path = _relative_path(root, file_path)
        extension = file_path.suffix.lower()
        warning_list: list[str] = []
        if " " in file_path.name:
            warning_list.append("Filename contains spaces")
        if extension not in SUPPORTED_TYPES:
            documents.append(
                Document(
                    path=relative_path,
                    type=extension.lstrip(".") or "unknown",
                    text="",
                    warnings=warning_list + ["Unsupported file type; file was skipped"],
                )
            )
            continue

        try:
            if file_path.stat().st_size == 0:
                warning_list.append("File is empty")
                documents.append(
                    _document_for_empty(relative_path, extension, warning_list)
                )
                continue
            if extension in {".md", ".txt"}:
                documents.append(
                    _load_text_file(file_path, relative_path, extension, warning_list)
                )
            elif extension == ".pdf":
                documents.append(
                    _load_pdf(file_path, relative_path, warning_list)
                )
            elif extension == ".docx":
                documents.append(
                    _load_docx(file_path, relative_path, warning_list)
                )
            elif extension in {".csv", ".xlsx"}:
                documents.append(
                    _load_table(file_path, relative_path, extension, warning_list)
                )
        except Exception as error:
            logger.exception("Could not load document %s", file_path)
            warning_list.append(f"Could not read file: {error}")
            documents.append(
                _document_for_empty(relative_path, extension, warning_list)
            )
    return documents


def _relative_path(root: Path, file_path: Path) -> str:
    """Return a stable folder-relative path when possible."""
    try:
        return file_path.relative_to(root).as_posix()
    except ValueError:
        return file_path.name


def _document_for_empty(path: str, extension: str, warnings: list[str]) -> Document:
    """Construct a flagged document without attempting to parse it."""
    return Document(
        path=path,
        type=extension.lstrip("."),
        text="",
        warnings=warnings,
        file_path=path if extension in {".csv", ".xlsx"} else None,
    )


def _load_text_file(
    file_path: Path,
    relative_path: str,
    extension: str,
    warnings: list[str],
) -> Document:
    """Decode a text file as UTF-8, falling back to Latin-1."""
    raw = file_path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        warnings.append("File is not UTF-8; decoded with Latin-1 replacement")
        text = raw.decode("latin-1", errors="replace")
    if not text.strip():
        warnings.append("File contains no extractable text")
    return Document(
        path=relative_path,
        type=extension.lstrip("."),
        text=text,
        warnings=warnings,
    )


def _load_pdf(file_path: Path, relative_path: str, warnings: list[str]) -> Document:
    """Extract text from each page of a PDF, flagging image-only documents."""
    reader = PdfReader(str(file_path))
    text = "\n\n".join(page.extract_text() or "" for page in reader.pages).strip()
    if not text:
        warnings.append("PDF contains no extractable text; it may be scanned")
    return Document(
        path=relative_path,
        type="pdf",
        text=text,
        warnings=warnings,
    )


def _load_docx(file_path: Path, relative_path: str, warnings: list[str]) -> Document:
    """Extract paragraph text while retaining Word heading levels."""
    word_document = WordDocument(str(file_path))
    paragraphs: list[str] = []
    for paragraph in word_document.paragraphs:
        text = paragraph.text.strip()
        if not text:
            continue
        style_name = paragraph.style.name if paragraph.style else ""
        heading_match = re.search(r"(\d+)$", style_name)
        if style_name.lower().startswith("heading") and heading_match:
            text = f"{'#' * min(int(heading_match.group(1)), 6)} {text}"
        paragraphs.append(text)
    text = "\n\n".join(paragraphs)
    if not text:
        warnings.append("DOCX contains no extractable text")
    return Document(
        path=relative_path,
        type="docx",
        text=text,
        warnings=warnings,
    )


def _load_table(
    file_path: Path,
    relative_path: str,
    extension: str,
    warnings: list[str],
) -> Document:
    """Read CSV or first-sheet XLSX data as string-valued rows."""
    if extension == ".csv":
        raw = file_path.read_bytes()
        try:
            source = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            source = raw.decode("latin-1", errors="replace")
            warnings.append("File is not UTF-8; decoded with Latin-1 replacement")
        frame = pd.read_csv(StringIO(source), dtype=object, keep_default_na=False)
    else:
        frame = pd.read_excel(file_path, sheet_name=0, dtype=object).fillna("")
    columns = [str(column) for column in frame.columns]
    rows = [
        ["" if _is_missing(value) else str(value) for value in row]
        for row in frame.itertuples(index=False, name=None)
    ]
    if not columns:
        warnings.append("Tabular file contains no columns")
    return Document(
        path=relative_path,
        type=extension.lstrip("."),
        text="",
        warnings=warnings,
        columns=columns,
        rows=rows,
        file_path=relative_path,
    )


def _is_missing(value: object) -> bool:
    """Recognize scalar pandas missing values without ambiguous array truth."""
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False

