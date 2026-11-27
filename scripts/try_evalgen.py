"""Generate and preview an evaluation set for the HR policy demo agent."""

import argparse
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from forgeai.evalgen import generate_evalset, save_evalset
from forgeai.generator import load_agent
from forgeai.llm import LLM
from forgeai.runner import AgentRunner
from forgeai.schemas import AgentDef, Requirements

DEFAULT_AGENT = PROJECT_ROOT / "runs" / "hr_policy" / "agent_v0.yaml"
DEFAULT_OUTPUT = PROJECT_ROOT / "runs" / "hr_policy" / "evalset.jsonl"


def _requirements_from_agent(agent: AgentDef) -> Requirements:
    """Reconstruct generation context when intake artifacts are unavailable."""
    audience_match = re.search(
        r"An assistant for (.+?) that answers",
        agent.system_prompt.role,
        re.IGNORECASE,
    )
    return Requirements(
        scope=agent.system_prompt.role,
        audience=audience_match.group(1) if audience_match else "users",
        tone=agent.system_prompt.tone,
        must_answer=[
            ground.topic
            for ground in agent.grounding
            if ground.status in {"SUPPORTED", "PARTIAL"}
        ],
        must_refuse=list(agent.system_prompt.must_refuse),
    )


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse input and output paths for the demo command."""
    parser = argparse.ArgumentParser(
        description="Generate an evaluation set for the HR policy demo."
    )
    parser.add_argument(
        "--agent",
        type=Path,
        default=DEFAULT_AGENT,
        help="Agent YAML path (default: runs/hr_policy/agent_v0.yaml).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Output JSONL path or directory.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-target", type=int, default=28)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Build the runner index, generate cases, and print a short preview."""
    args = _parse_args(argv)
    agent_path = args.agent.expanduser().resolve()
    output_path = args.out.expanduser()
    agent = load_agent(agent_path)
    requirements_path = agent_path.parent / "requirements.json"
    requirements = (
        Requirements.model_validate_json(
            requirements_path.read_text(encoding="utf-8")
        )
        if requirements_path.is_file()
        else _requirements_from_agent(agent)
    )

    with LLM() as llm:
        runner = AgentRunner(agent, llm, agent_yaml_path=agent_path)
        if runner.index is None:
            raise RuntimeError("The agent runner did not initialize a retrieval index")
        cases = generate_evalset(
            agent,
            requirements,
            agent.grounding,
            runner.chunks,
            runner.index,
            llm,
            n_target=args.n_target,
            seed=args.seed,
        )
    save_evalset(cases, output_path)

    summary_path = (
        output_path
        if output_path.suffix.casefold() == ".jsonl"
        else output_path / "evalset.jsonl"
    ).parent / "evalset_summary.md"
    print(summary_path.read_text(encoding="utf-8"))
    print("## Sample cases")
    for case in cases[:5]:
        print(case.model_dump_json())


if __name__ == "__main__":
    main()
