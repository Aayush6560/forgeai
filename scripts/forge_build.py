"""End-to-end factory run: python scripts/forge_build.py --brief-file B --docs D --out O
(or --brief-text "..."). Stages run as subprocesses; a failing stage never prevents the report."""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

PY = sys.executable
ENV = {**os.environ, "PYTHONPATH": "."}


def stage(name: str, cmd: list[str], log: Path) -> bool:
    print(f"\n=== {name} ===", flush=True)
    t0 = time.time()
    with log.open("w", encoding="utf-8") as f:
        p = subprocess.Popen(cmd, env=ENV, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, encoding="utf-8", errors="replace")
        for line in p.stdout:
            print(line, end="", flush=True)
            f.write(line)
        p.wait()
    ok = p.returncode == 0
    print(f"--- {name}: {'ok' if ok else 'FAILED'} in {time.time() - t0:.0f}s", flush=True)
    return ok


def subset(src: Path, dst: Path, slow: int) -> None:
    rows = [json.loads(x) for x in src.read_text(encoding="utf-8").splitlines() if x.strip()]
    keep = []
    for split, frac in (("dev", 0.7), ("holdout", 0.3)):
        s = [r for r in rows if r["split"] == split]
        fast = [r for r in s if r["must_refuse"]][: 6 if split == "dev" else 3]
        heavy = [r for r in s if not r["must_refuse"]][: max(1, round(slow * frac))]
        keep += heavy + fast
    dst.write_text("\n".join(json.dumps(r) for r in keep) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", required=True)
    ap.add_argument("--out", required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--brief-file")
    g.add_argument("--brief-text")
    ap.add_argument("--n-target", type=int, default=28)
    ap.add_argument("--max-iters", type=int, default=3)
    ap.add_argument("--slow-cases", type=int, default=10, help="answerable-type cases to evaluate (0 = all)")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    brief = out / "brief.txt"
    if a.brief_text:
        brief.write_text(a.brief_text, encoding="utf-8")
    else:
        brief.write_text(Path(a.brief_file).read_text(encoding="utf-8"), encoding="utf-8")
    t_all = time.time()

    ok = stage("1-3 intake, groundability, agent generation",
               [PY, "scripts/try_generate.py", "--docs", a.docs, "--brief", str(brief), "--out", str(out)],
               out / "log_generate.txt")
    agent = out / "agent_v0.yaml"
    evalset = out / "evalset.jsonl"
    if ok and agent.exists():
        stage("4 eval generation", [PY, "scripts/try_evalgen.py", "--agent", str(agent), "--out", str(out),
                                    "--n-target", str(a.n_target)], out / "log_evalgen.txt")
        if evalset.exists():
            stage("4b finalize eval set (adds CSV and multi-document cases)",
                  [PY, "-m", "forgeai.evalfinalize", "--evalset", str(evalset), "--docs", a.docs],
                  out / "log_finalize.txt")
    run_set = evalset
    if evalset.exists() and a.slow_cases:
        run_set = out / "evalset_run.jsonl"
        subset(evalset, run_set, a.slow_cases)
    if agent.exists() and run_set.exists():
        stage("5 judge calibration", [PY, "scripts/run_eval.py", "--agent", str(agent), "--evalset", str(run_set),
                                      "--calibrate"], out / "calibration.txt")
        stage("6 critic-optimizer loop", [PY, "scripts/run_loop.py", "--agent", str(agent), "--evalset", str(run_set),
                                          "--out", str(out / "loop"), "--max-iters", str(a.max_iters)],
              out / "log_loop.txt")
    else:
        print("Skipping evaluation: missing agent definition or eval set (see logs in", out, ")")
    stage("7 report", [PY, "-m", "forgeai.report", "--run-dir", str(out), "--brief", str(brief),
                       "--evalset", str(run_set), "--loop", str(out / "loop")], out / "log_report.txt")
    print(f"\nDone in {(time.time() - t_all) / 60:.1f} min. Report: {out / 'REPORT.md'}")


if __name__ == "__main__":
    main()