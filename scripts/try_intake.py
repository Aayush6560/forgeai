"""Build a document inventory and try the intake workflow on scratch data."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from forgeai.ingest import load_folder
from forgeai.ingest.inventory import build_inventory
from forgeai.intake import run_intake
from forgeai.llm import LLM
from forgeai.schemas import Brief


def main() -> None:
    """Run auto-mode intake and print the questions and final requirements."""
    data_path = PROJECT_ROOT / "data" / "scratch"
    output_path = PROJECT_ROOT / "runs" / "scratch_intake"
    brief = Brief(
        text=(
            "I need an assistant that answers HR policy questions for shore staff, "
            "including how much bonus each person will get"
        )
    )

    documents = load_folder(data_path)
    with LLM() as llm:
        inventory = build_inventory(documents, llm)
        requirements = run_intake(
            brief,
            inventory,
            llm,
            mode="auto",
            out_dir=output_path,
        )

    print("Generated questions:")
    if requirements.qa:
        for index, item in enumerate(requirements.qa, start=1):
            print(f"{index}. {item.question}")
    else:
        print("(none generated)")

    requirements_path = output_path / "requirements.md"
    print("\nFinal requirements.md:")
    if requirements_path.is_file():
        print(requirements_path.read_text(encoding="utf-8"))
    else:
        print(f"Requirements file was not created: {requirements_path}")


if __name__ == "__main__":
    main()
