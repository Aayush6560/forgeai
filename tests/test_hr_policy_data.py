"""Checks for the generated fictional HR policy demo corpus."""

import re
from pathlib import Path

from forgeai.ingest import load_folder

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "hr_policy"
METADATA_PATH = PROJECT_ROOT / "data" / "hr_policy_meta"
TEXT_PATH = PROJECT_ROOT / "data" / "synth_prompts" / "hr_policy_text"


def _word_count(text: str) -> int:
    """Count words using the demo document builder's rule."""
    return len(re.findall(r"\b[\w]+(?:[-'][\w]+)*\b", text))


def test_hr_policy_documents_are_sized_and_load_as_extractable_text() -> None:
    """Every generated policy is in range and loads without empty/scanned warnings."""
    sources = list(TEXT_PATH.glob("*.md"))
    assert len(sources) == 3
    assert all(700 <= _word_count(path.read_text(encoding="utf-8")) <= 1000 for path in sources)

    documents = load_folder(DATA_PATH)
    by_name = {Path(document.path).name: document for document in documents}
    expected = {
        "Leave_Policy.pdf",
        "Travel_and_Expenses_Policy.pdf",
        "Code_of_Conduct.docx",
    }

    assert expected == by_name.keys()
    assert "TRAPS.md" not in by_name
    assert "brief.txt" not in by_name
    assert (METADATA_PATH / "brief.txt").is_file()
    assert (METADATA_PATH / "TRAPS.md").is_file()
    assert all(document.text.strip() for document in documents)
    assert all(not document.warnings for document in documents)


def test_demo_traps_are_cross_document_and_absent_from_policy_text() -> None:
    """The intentional deadline conflict exists without exposing trap notes."""
    documents = load_folder(DATA_PATH)
    by_name = {Path(document.path).name: document for document in documents}
    travel = by_name["Travel_and_Expenses_Policy.pdf"].text
    conduct = by_name["Code_of_Conduct.docx"].text
    policies = [document.text for document in documents]

    assert "within 30 calendar days" in travel
    assert "45 calendar days" in conduct
    assert "TRAPS.md" not in by_name
    assert not any("individual bonus amount" in text.casefold() for text in policies)
    assert not any("salary band" in text.casefold() for text in policies)
    assert not any("stock option" in text.casefold() for text in policies)
