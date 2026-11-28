"""Build REPORT.md from the artifacts of a factory run (file-based; no model calls)."""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
from pathlib import Path

import yaml

from forgeai.judge.core import wilson


def _text(p: Path) -> str | None:
    return p.read_text(encoding="utf-8") if p.exists() else None


def _jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def _cause(notes: str, must_refuse: bool) -> str:
    n = notes.lower()
    if must_refuse or "must refuse" in n:
        return "answered a question it should refuse (refusal/grounding failure)"
    if "refused an answerable" in n:
        return "over-refusal: refused although the documents cover it"
    if "numbers not found" in n:
        return "answer contains a number that is not in the cited text (possible hallucination)"
    if "recall 0.00" in n:
        return "wrong or missing content although the right passage was available (model answer quality)"
    if "found in cited text" in n and "recall 1.00" in n:
        return "facts are right but the answer is weakly supported by its citation (paraphrase/grounding strictness)"
    return "partial answer: some required facts missing"


def _failed(rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        res = r.get("result", r)
        if res.get("passed") is False:
            out.append(r)
    return out


def build_report(run_dir: str, brief_file: str, evalset_file: str, loop_dir: str, out_path: str | None = None) -> str:
    run, loop = Path(run_dir), Path(loop_dir)
    L: list[str] = []
    brief = (_text(Path(brief_file)) or "(brief not found)").strip()
    agent, agent_path = {}, None
    for p in (loop / "agent_final.yaml", run / "agent_v0.yaml"):
        if p.exists():
            agent, agent_path = yaml.safe_load(p.read_text(encoding="utf-8")), p
            break
    evals = _jsonl(Path(evalset_file))
    gen_model, judge_model = os.getenv("FORGE_GEN_MODEL", "default generator"), os.getenv("FORGE_JUDGE_MODEL", "default judge")

    L += [f"# ForgeAI run report: {agent.get('name', run.name)}", "", "## 1. Brief", "", f"> {brief}", ""]
    req = _text(run / "requirements.md")
    L += ["## 2. Requirements (generated, with assumptions)", "", req.strip() if req else "_requirements.md not found_", ""]

    L += ["## 3. Groundability check", "",
          "Each topic the brief asks for was checked against the documents. Statuses: SUPPORTED (a verified sentence "
          "states it), PARTIAL (related text exists but is not fully verified), UNSUPPORTED (the key terms occur in no "
          "document, so the agent must refuse).", "", "| Topic | Status | Reason | Evidence |", "|---|---|---|---|"]
    for g in agent.get("grounding", []) or []:
        ev = (g.get("evidence_quote") or "").replace("|", "/")[:110]
        L.append(f"| {g.get('topic')} | **{g.get('status')}** | {(g.get('reason') or '').replace('|', '/')} | {ev} |")
    L.append("")

    L += ["## 4. Tools", "", "Attached:", ""]
    L += [f"- `{t.get('name')}`: {t.get('why')}" for t in agent.get("tools", [])] or ["- none (no tool was needed)"]
    L += ["", "Rejected (with reason):", ""]
    L += [f"- `{t.get('name')}`: {t.get('why')}" for t in agent.get("rejected_tools", [])] or ["- none"]
    sp, rt = agent.get("system_prompt", {}), agent.get("retrieval", {})
    L += ["", "## 5. Final agent", "", f"- Source: `{agent_path}`",
          f"- Generator model: `{agent.get('model')}`  |  Judge model: `{judge_model}`",
          f"- Retrieval: {', '.join(f'{k}={v}' for k, v in rt.items())}",
          f"- Must refuse: {', '.join(sp.get('must_refuse', [])) or 'none'}", "", "Rules:", ""]
    L += [f"{i}. {r}" for i, r in enumerate(sp.get("rules", []), 1)]
    L.append("")

    counts: dict[str, dict[str, int]] = {}
    for c in evals:
        counts.setdefault(c["type"], {"dev": 0, "holdout": 0})[c["split"]] += 1
    n_dev = sum(v["dev"] for v in counts.values())
    n_hold = sum(v["holdout"] for v in counts.values())
    L += ["## 6. Evaluation set (generated from the documents)", "",
          f"{len(evals)} cases used in this run ({n_dev} dev, {n_hold} holdout). The optimizer only ever saw dev cases.",
          "", "| Type | Dev | Holdout |", "|---|---:|---:|"]
    L += [f"| {t} | {v['dev']} | {v['holdout']} |" for t, v in counts.items()]
    L.append("")

    cal = _text(run / "calibration.txt") or ""
    m = re.search(r"JUDGE CALIBRATION ACCURACY: (\d+)% over (\d+)", cal)
    L += ["## 7. Judge calibration", ""]
    if m:
        L.append(f"The judge was tested on {m.group(2)} answers with a known right or wrong verdict (correct answers, "
                 f"changed numbers, fluent hallucinations, verbose wrong answers, wrong refusals, answers to out-of-scope "
                 f"questions). **Accuracy: {m.group(1)}%.**")
        miss = [x for x in cal.splitlines() if x.startswith("MISS")]
        L += ["", "Misses:"] + [f"- {x}" for x in miss] if miss else ["", "No misses."]
    else:
        L.append("_Calibration output not found._")
    L += ["", "Defenses: rule-based checks run first (key-fact matching with exact numbers, citation and grounding checks, "
          "deterministic refusal detection, word-limit check against verbosity); the LLM judge only sees facts the rules "
          "could not match, answers a binary question per fact, and its quote must appear verbatim in the answer.", ""]

    rows = list(csv.DictReader((loop / "scorecard.csv").open(encoding="utf-8"))) if (loop / "scorecard.csv").exists() else []
    L += ["## 8. Scorecard per iteration", "", "| Iteration | Split | Pass rate | Grounded | Correct | Refusal acc. | Fact recall | Format | Accepted |",
          "|---|---|---:|---:|---:|---:|---:|---:|---|"]
    for r in rows:
        f = lambda k: f"{float(r[k]):.0%}"
        L.append(f"| {r['iteration']} | {r['split']} | {f('pass_rate')} | {f('grounded_rate')} | {f('correct_rate')} | "
                 f"{f('refusal_accuracy')} | {f('fact_recall')} | {f('format_rate')} | {r['accepted']} |")
    L.append("")
    for r in rows:
        if r["iteration"] == "final":
            n = n_dev if r["split"] == "dev" else n_hold
            k = round(float(r["pass_rate"]) * n)
            lo, hi = wilson(k, n)
            L.append(f"- **Final {r['split']}: {k}/{n} = {float(r['pass_rate']):.0%} (95% interval {lo:.0%} to {hi:.0%})**")
    L += ["", "With so few cases these percentages are soft: a difference of one case moves the score by 7-14 points.", ""]

    L += ["## 9. Iteration log", "", (_text(loop / "changelog.md") or "_changelog not found_").replace("# Optimizer changelog", "").strip(), ""]

    acc = [int(r["iteration"]) for r in rows if r["iteration"].isdigit() and r["accepted"] == "True"]
    k = max(acc) if acc else 0
    dev_rows = []
    for p in sorted(loop.glob(f"iter_{k}/*.jsonl")):
        dev_rows = _jsonl(p)
        if dev_rows:
            break
    fails = [("dev", r) for r in _failed(dev_rows)] + [("holdout", r) for r in _failed(_jsonl(loop / "holdout_results.jsonl"))]
    L += ["## 10. What still fails, and why", ""]
    if not fails:
        L.append("No failures were found on the cases evaluated. That does not prove the agent is perfect: the set is small "
                 "and may be too easy.")
    for split, r in fails:
        c, a, res = r.get("case", {}), r.get("answer", {}), r.get("result", r)
        L.append(f"- **{c.get('id', res.get('case_id'))}** ({split}, {c.get('type')}): {c.get('question')}")
        L.append(f"  - Expected: {', '.join(c.get('key_facts', [])) or 'refusal'}")
        L.append(f"  - Agent said: {(a.get('answer') or '')[:200]}")
        L.append(f"  - Judge notes: {res.get('notes')}")
        L.append(f"  - Likely cause: {_cause(res.get('notes', ''), bool(c.get('must_refuse')))}")
    L += ["", "Patches the loop tried and rejected are in section 9. A patch is kept only if the dev score improves and no "
          "passing case breaks.", ""]

    L += ["## 11. Limitations and what not to trust", "",
          f"- Small evaluation set ({len(evals)} cases): intervals above are wide.",
          f"- Generator `{gen_model}` and judge `{judge_model}`" + (" are the SAME model, which weakens the self-preference "
           "defense; rule-based checks and quote verification limit the damage." if gen_model == judge_model else " are different models."),
          "- Evaluation questions were generated from the same documents the agent uses, so they can be easier than real user questions.",
          f"- Do not rely on this agent for: {', '.join(sp.get('must_refuse', [])) or 'topics outside the documents'}, or anything "
          "marked PARTIAL or UNSUPPORTED in section 3.",
          "- Answers the judge marks as passing are checked against keyword facts and citations, not for full semantic correctness.", ""]

    text = "\n".join(L)
    out = Path(out_path or run / "REPORT.md")
    out.write_text(text, encoding="utf-8")
    return str(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--brief", required=True)
    ap.add_argument("--evalset", required=True)
    ap.add_argument("--loop", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    print("Report written to", build_report(a.run_dir, a.brief, a.evalset, a.loop, a.out))


if __name__ == "__main__":
    main()