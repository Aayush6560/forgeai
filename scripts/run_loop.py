"""Optimize an agent against an eval set. Usage:
python scripts/run_loop.py --agent runs/hr_policy/agent_v0.yaml --evalset runs/hr_policy/evalset.jsonl --out runs/hr_policy/optimized"""

import argparse
from pathlib import Path

from forgeai.judge.core import wilson
from forgeai.llm import LLM
from forgeai.optimizer import run_loop
from forgeai.runner import AgentRunner
from forgeai.schemas import AgentDef, EvalCase, Scorecard, load_jsonl, load_yaml


def main() -> None:
    """Load an agent and evaluation set, then report final dev and holdout rates."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent", required=True)
    parser.add_argument("--evalset", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-iters", type=int, default=3)
    args = parser.parse_args()

    llm = LLM()
    agent = load_yaml(args.agent, AgentDef)
    cases = load_jsonl(args.evalset, EvalCase)

    def runner_factory(current: AgentDef, client: LLM) -> AgentRunner:
        return AgentRunner(current, client, agent_yaml_path=args.agent)

    run_loop(
        agent,
        cases,
        llm,
        args.out,
        max_iters=args.max_iters,
        runner_factory=runner_factory,
    )
    output = Path(args.out)
    dev = Scorecard.model_validate_json(
        (output / "dev_scorecard.json").read_text(encoding="utf-8")
    )
    holdout = Scorecard.model_validate_json(
        (output / "holdout_scorecard.json").read_text(encoding="utf-8")
    )
    print(f"Changelog: {output / 'changelog.md'}")
    for label, score in (("Dev", dev), ("Holdout", holdout)):
        low, high = wilson(score.passed_cases, score.total_cases)
        print(
            f"{label}: {score.passed_cases}/{score.total_cases} = "
            f"{score.pass_rate:.0%} (95% CI {low:.0%}-{high:.0%})"
        )


if __name__ == "__main__":
    main()
