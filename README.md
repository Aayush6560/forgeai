# ForgeAI: the agent that builds agents

Give ForgeAI a one-paragraph brief and a folder of documents. It interviews you (at most 5 questions), checks which parts of the brief the documents can actually support, builds a grounded agent, generates an eval set, judges the agent, improves it in a bounded critic-optimizer loop, and writes an honest report. The resulting agent runs in a generic chat runner.

## Run it

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -e .
ollama pull qwen2.5:3b-instruct; ollama pull nomic-embed-text
$env:FORGE_GEN_MODEL = "qwen2.5:3b-instruct"; $env:FORGE_VERIFY_MODEL = "qwen2.5:3b-instruct"; $env:FORGE_JUDGE_MODEL = "qwen2.5:3b-instruct"
$env:PYTHONPATH = "."

# build an agent end to end (unattended)
python scripts/forge_build.py --brief-file brief.txt --docs path\to\docs --out runs\my_run

# chat with the generated agent
python -m forgeai.cli chat runs\my_run\agent_v0.yaml --trace

python -m pytest
```

Models are configurable with `FORGE_GEN_MODEL`, `FORGE_JUDGE_MODEL`, `FORGE_VERIFY_MODEL`. Keep `FORGE_MAX_TOKENS` at 700 or more, or structured JSON gets truncated.

## Run the API

```powershell
$env:FORGE_API_TOKEN = "change-me"; python -m uvicorn forgeai.api:app --port 8000
```

```powershell
curl.exe -X POST http://127.0.0.1:8000/chat `
  -H "Authorization: Bearer change-me" `
  -H "Content-Type: application/json" `
  --data-raw '{"question":"What does the supplier policy say?"}'
```

## Pipeline

brief + docs -> intake -> groundability guard -> agent generation (tool selection) -> eval generation -> judge -> critic-optimizer loop (max 3) -> report

| Requirement | Where |
|---|---|
| Intake, at most 5 questions | `forgeai/intake.py` |
| Groundability guard | `forgeai/groundability.py` |
| Agent generator and tool selection | `forgeai/generator.py`, `forgeai/tools/` |
| Eval set of 20 or more cases | `forgeai/evalgen.py`, `forgeai/evalfinalize.py` |
| Judge with bias defenses | `forgeai/judge/core.py` |
| Critic-optimizer loop, logged changes | `forgeai/critic.py`, `forgeai/optimizer.py` |
| Honest report | `forgeai/report.py` |
| Generic chat runner | `forgeai/runner.py`, `forgeai/cli.py` |
| Demos with all artifacts | `runs/demo_hr_policy/`, `runs/demo_ship_spares/` |

## Design decisions

- **Code decides, the model assists.** The role, grounding rules and refusal template are built in code. Tools are attached only when evidence in the documents and a trigger phrase in the brief both support them.
- **Groundability never trusts one model answer.** A topic is marked unsupported only if a distinctive term appears in no document. The model alone cannot make the agent refuse a topic.
- **Eval cases are verified.** Code picks the source sentence. Key facts must appear verbatim in the source and not in the question. An oracle round trip checks that the gold chunk really answers the question. CSV lookup and calculation cases are built directly from table rows.
- **Dev and holdout split.** The optimizer sees only dev cases. Holdout is scored once, after the loop.
- **Judge defenses.** Deterministic fact matching comes first. The LLM is asked only a narrow binary question per unmatched fact and must quote evidence. Grounding and word-limit checks are separate. A calibration suite of known right, wrong and mutated answers is run before every evaluation. Wilson confidence intervals are reported.
- **Optimizer.** Patches are typed. A patch is accepted only if dev improves with no regressions, otherwise it is reverted. Every attempt is logged in `changelog.md`.

## Demos

- **HR policy**: see `runs/demo_hr_policy/REPORT.md`.
- **Ship spares** (CSV catalogue plus supplier PDFs): `csv_lookup` and `calculator` were selected, and the guard flagged legal advice and supplier credit ratings as not supported by the documents. Dev 9/13 (69%, 95% CI 42-87%), holdout 6/6 (95% CI 61-100%). Both optimizer patches were tried and reverted because neither improved dev.

## Limitations

- Developed on a 3B model on a CPU laptop. Eval subsets are small (13 dev, 6 holdout in demo B), so confidence intervals are wide. Treat the pass rates as indicative, not precise.
- A 3B model fails some answerable and multi-document cases. The report lists them rather than hiding them.
- The optimizer's rule changes come from a curated rule library because the 3B model wrote poor rules. It rarely finds an improvement on small sets.
- The HR demo was produced before the final generality fixes (tool-argument handling, CSV eval cases). Demo B was produced after them.
- No web API or database layer yet.
