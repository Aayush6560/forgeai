"""Run an agent on an eval set and judge it. Usage:
python scripts/run_eval.py --agent runs/hr_policy/agent_v0.yaml --evalset runs/hr_policy/evalset.jsonl --split dev"""
import argparse
import json
import time

from forgeai.judge.core import (
    build_scorecard,
    get_chunk_texts,
    judge_case,
    run_calibration,
    wilson,
)
from forgeai.llm import LLM
from forgeai.runner import AgentRunner
from forgeai.schemas import AgentDef, EvalCase, load_jsonl, load_yaml

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", required=True)
    ap.add_argument("--evalset", required=True)
    ap.add_argument("--split", default="dev", choices=["dev", "holdout", "all"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="")
    ap.add_argument("--no-llm-judge", action="store_true")
    ap.add_argument("--calibrate", action="store_true")
    a = ap.parse_args()

    llm = LLM()
    agent = load_yaml(a.agent, AgentDef)
    runner = AgentRunner(agent, llm, agent_yaml_path=a.agent)
    texts = get_chunk_texts(runner)
    cases = load_jsonl(a.evalset, EvalCase)

    if a.calibrate:
        acc, rows = run_calibration(cases, texts, llm, use_llm=not a.no_llm_judge)
        for r in rows:
            print(("OK  " if r["correct"] else "MISS"), r["kind"], "|", r["case"], "|", r["notes"][:90])
        print(f"\nJUDGE CALIBRATION ACCURACY: {acc:.0%} over {len(rows)} known cases")
        return

    if a.split != "all":
        cases = [c for c in cases if c.split == a.split]
    if a.limit:
        cases = cases[: a.limit]
    results, log = [], []
    for i, c in enumerate(cases, 1):
        t0 = time.time()
        ans = runner.run(c.question)
        res = judge_case(c, ans, llm, chunk_texts=texts, max_words=agent.output_contract.max_words,
                         use_llm=not a.no_llm_judge)
        results.append(res)
        log.append({"case": c.model_dump(), "answer": ans.model_dump(), "result": res.model_dump()})
        print(f"[{i}/{len(cases)}] {c.id:8} {'PASS' if res.passed else 'FAIL'} ({time.time() - t0:.0f}s) {res.notes[:100]}")
    sc = build_scorecard(cases, results)
    lo, hi = wilson(sc.passed_cases, sc.total_cases)
    print(f"\nPASS {sc.passed_cases}/{sc.total_cases} = {sc.pass_rate:.0%} (95% CI {lo:.0%}-{hi:.0%})")
    print(f"grounded {sc.grounded_rate:.0%} | correct {sc.correct_rate:.0%} | refusal accuracy "
          f"{sc.refusal_accuracy:.0%} | fact recall {sc.fact_recall:.0%} | format {sc.format_rate:.0%}")
    print("by type:", {k: f"{v:.0%}" for k, v in sc.by_type.items()})
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            for row in log:
                f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()