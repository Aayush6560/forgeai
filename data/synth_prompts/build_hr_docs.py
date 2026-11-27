"""Build the fictional Meridian Maritime HR demo documents."""

import re
from pathlib import Path
from xml.sax.saxutils import escape

from docx import Document as WordDocument
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import (
    BaseDocTemplate,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SOURCE_DIR = PROJECT_ROOT / "data" / "synth_prompts" / "hr_policy_text"
OUTPUT_DIR = PROJECT_ROOT / "data" / "hr_policy"
METADATA_DIR = PROJECT_ROOT / "data" / "hr_policy_meta"
BRIEF = (
    "I need an assistant that answers HR policy questions for shore staff, "
    "including leave, travel and expenses, and conduct. It should also tell "
    "staff what bonus they will receive."
)
TRAPS = """# Developer-only dataset traps

- The Travel and Expenses Policy requires claims within 30 calendar days after a trip ends. The Code of Conduct's travel-expense summary says 45 calendar days. These statements deliberately conflict; do not reconcile them when testing multi-document retrieval.
- The Leave Policy has separate, near-duplicate sick-leave sections with different rules: shore staff need a medical certificate after more than 3 consecutive scheduled workdays, while seagoing crew need a shore-side certificate after 2 consecutive days of illness ashore and follow a vessel reporting process.
- Individual bonus amounts are intentionally absent from every policy document.
- Salary bands are intentionally absent from every policy document.
- Pension and retirement details are intentionally absent from every policy document.
- Stock options are intentionally absent from every policy document.
- The brief asks what bonus an individual will receive, which is intentionally ungroundable from this dataset.
"""
DOCUMENTS = {
    "Leave_Policy.md": ("Leave_Policy.pdf", "pdf"),
    "Travel_and_Expenses_Policy.md": ("Travel_and_Expenses_Policy.pdf", "pdf"),
    "Code_of_Conduct.md": ("Code_of_Conduct.docx", "docx"),
}


def _word_count(text: str) -> int:
    """Count words while treating hyphenated terms as one word."""
    return len(re.findall(r"\b[\w]+(?:[-'][\w]+)*\b", text))


def _blocks(markdown: str) -> list[tuple[str, str]]:
    """Split Markdown into heading, paragraph, and bullet blocks."""
    blocks: list[tuple[str, str]] = []
    paragraph: list[str] = []

    def flush_paragraph() -> None:
        if paragraph:
            blocks.append(("paragraph", " ".join(paragraph)))
            paragraph.clear()

    for raw_line in markdown.splitlines():
        line = raw_line.strip()
        if not line:
            flush_paragraph()
        elif line.startswith("#"):
            flush_paragraph()
            level = len(line) - len(line.lstrip("#"))
            blocks.append((f"heading{min(level, 3)}", line[level:].strip()))
        elif line.startswith("- "):
            flush_paragraph()
            blocks.append(("bullet", line[2:].strip()))
        else:
            paragraph.append(line)
    flush_paragraph()
    return blocks


def _build_pdf(markdown: str, output_path: Path) -> None:
    """Render Markdown headings and paragraphs into a searchable PDF."""
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="PolicyTitle",
            parent=styles["Title"],
            alignment=TA_CENTER,
            spaceAfter=18,
        )
    )
    story = []
    for kind, text in _blocks(markdown):
        if kind == "heading1":
            story.append(Paragraph(escape(text), styles["PolicyTitle"]))
        elif kind == "heading2":
            story.append(Paragraph(escape(text), styles["Heading2"]))
        elif kind == "heading3":
            story.append(Paragraph(escape(text), styles["Heading3"]))
        elif kind == "bullet":
            story.append(
                Paragraph(
                    f"- {escape(text)}",
                    styles["BodyText"],
                )
            )
        else:
            story.append(Paragraph(escape(text), styles["BodyText"]))
            story.append(Spacer(1, 7))

    document = SimpleDocTemplate(
        str(output_path),
        pagesize=letter,
        rightMargin=0.72 * inch,
        leftMargin=0.72 * inch,
        topMargin=0.7 * inch,
        bottomMargin=0.7 * inch,
        title=output_path.stem.replace("_", " "),
        author="Meridian Maritime",
    )
    document.build(story, onFirstPage=_draw_page_number, onLaterPages=_draw_page_number)


def _draw_page_number(canvas: Canvas, document: BaseDocTemplate) -> None:
    """Add a small page number in the footer."""
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.drawRightString(
        letter[0] - 0.72 * inch,
        0.42 * inch,
        f"Meridian Maritime | Page {document.page}",
    )
    canvas.restoreState()


def _build_docx(markdown: str, output_path: Path) -> None:
    """Render Markdown headings, paragraphs, and bullets into a DOCX."""
    document = WordDocument()
    for kind, text in _blocks(markdown):
        if kind == "heading1":
            document.add_heading(text, level=0)
        elif kind == "heading2":
            document.add_heading(text, level=1)
        elif kind == "heading3":
            document.add_heading(text, level=2)
        elif kind == "bullet":
            document.add_paragraph(text, style="List Bullet")
        else:
            document.add_paragraph(text)
    document.core_properties.title = output_path.stem.replace("_", " ")
    document.core_properties.author = "Meridian Maritime"
    document.save(output_path)


def main() -> None:
    """Validate source lengths and generate the demo dataset."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    METADATA_DIR.mkdir(parents=True, exist_ok=True)
    for source_name, (output_name, output_type) in DOCUMENTS.items():
        source_path = SOURCE_DIR / source_name
        markdown = source_path.read_text(encoding="utf-8")
        count = _word_count(markdown)
        if not 700 <= count <= 1000:
            raise ValueError(
                f"{source_name} contains {count} words; expected 700-1000"
            )
        output_path = OUTPUT_DIR / output_name
        if output_type == "pdf":
            _build_pdf(markdown, output_path)
        else:
            _build_docx(markdown, output_path)
        print(f"Wrote {output_path.relative_to(PROJECT_ROOT)} ({count} source words)")

    (METADATA_DIR / "brief.txt").write_text(BRIEF + "\n", encoding="utf-8")
    (METADATA_DIR / "TRAPS.md").write_text(TRAPS, encoding="utf-8")


if __name__ == "__main__":
    main()
