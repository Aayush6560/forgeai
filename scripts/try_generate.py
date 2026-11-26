"""Run intake, groundability, and agent generation on scratch documents."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from forgeai.generator import generate_agent, save_agent
from forgeai.groundability import check_groundability
from forgeai.ingest import chunk_documents, load_folder
from forgeai.ingest.index import HybridIndex
from forgeai.ingest.inventory import build_inventory
from forgeai.intake import run_intake
from forgeai.llm import LLM
from forgeai.schemas import Brief


def main() -> None:
    """Generate and print an agent definition using the real local LLM."""
    data_path = PROJECT_ROOT / "data" / "scratch"
    output_dir = PROJECT_ROOT / "runs" / "scratch_gen"
    agent_path = output_dir / "agent_v0.yaml"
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
            debug_out_dir=output_dir,
        )
        agent = generate_agent(
            brief,
            requirements,
            grounds,
            inventory,
            data_path,
            llm,
        )

    save_agent(agent, agent_path)
    print(agent_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
