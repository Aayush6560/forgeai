"""Run intake, groundability, and agent generation on scratch documents."""

import argparse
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
from forgeai.intake import run_intake, save_requirements
from forgeai.llm import LLM
from forgeai.schemas import Brief

DEFAULT_DOCS = PROJECT_ROOT / "data" / "scratch"
DEFAULT_OUTPUT = PROJECT_ROOT / "runs" / "scratch_gen"
DEFAULT_BRIEF = (
    "I need an assistant that answers HR policy questions for shore staff, "
    "including how much bonus each person will get"
)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse input paths for the demo pipeline."""
    parser = argparse.ArgumentParser(
        description="Run intake, groundability, and agent generation."
    )
    parser.add_argument(
        "--docs",
        type=Path,
        default=DEFAULT_DOCS,
        metavar="FOLDER",
        help="Source document folder (default: data/scratch).",
    )
    parser.add_argument(
        "--brief",
        type=Path,
        metavar="FILE",
        help="UTF-8 brief file (default: the original scratch bonus brief).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUTPUT,
        metavar="DIR",
        help="Output directory (default: runs/scratch_gen).",
    )
    parser.add_argument("--intake-mode", choices=["auto", "interactive"], default="auto", help="auto answers clarifying questions with model assumptions; interactive asks you (max 5).")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Generate and print an agent definition using the real local LLM."""
    args = _parse_args(argv)
    data_path = args.docs.expanduser().resolve()
    output_dir = args.out.expanduser().resolve()
    brief_text = (
        args.brief.expanduser().read_text(encoding="utf-8").strip()
        if args.brief is not None
        else DEFAULT_BRIEF
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    agent_path = output_dir / "agent_v0.yaml"
    brief = Brief(text=brief_text)

    documents = load_folder(data_path)
    with LLM() as llm:
        inventory = build_inventory(documents, llm)
        requirements = run_intake(
            brief,
            inventory,
            llm,
            mode=args.intake_mode,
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

    save_requirements(requirements, output_dir, grounds)
    save_agent(agent, agent_path)
    print(agent_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()

