"""Run intake and document-groundability checks on the scratch collection."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from forgeai.groundability import check_groundability, save_groundability
from forgeai.ingest import chunk_documents, load_folder
from forgeai.ingest.inventory import build_inventory
from forgeai.ingest.index import HybridIndex
from forgeai.intake import run_intake, save_requirements
from forgeai.llm import LLM
from forgeai.schemas import Brief


def main() -> None:
    """Run real-model intake and print the verified topic results."""
    data_path = PROJECT_ROOT / "data" / "scratch"
    output_path = PROJECT_ROOT / "runs" / "scratch_groundability"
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
        )
        chunks = chunk_documents(documents)
        index = HybridIndex(chunks, llm)
        grounds, requirements = check_groundability(
            requirements,
            index,
            chunks,
            llm,
            debug_out_dir=output_path,
        )

    save_groundability(grounds, output_path)
    save_requirements(requirements, output_path, grounds)

    debug_path = output_path / "groundability_debug.json"
    print("Groundability debug output:")
    print(debug_path.read_text(encoding="utf-8"))

    print("Groundability:")
    for ground in grounds:
        print(
            f"- {ground.topic}: {ground.status} "
            f"(score {ground.best_score:.3f})"
        )
        if ground.evidence_quote:
            print(f'  "{ground.evidence_quote}"')

    report_path = output_path / "requirements.md"
    print("\nFinal requirements.md:")
    print(report_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
