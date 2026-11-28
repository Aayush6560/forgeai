# ForgeAI: the agent that builds agents

Give ForgeAI a one-paragraph brief and a folder of documents. It interviews you (at most 5 questions), checks which parts of the brief the documents can actually support, builds a grounded agent, generates an eval set, judges the agent, improves it in a bounded critic-optimizer loop, and writes an honest report. The resulting agent runs in a generic chat runner.

It runs fully locally: Ollama for the models, no cloud API. Development used a 3B model on a CPU laptop.

## Run it

Prerequisites: Python 3.11 or newer, [Ollama](https://ollama.com), Windows PowerShell shown below.

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -e .
ollama pull qwen2.5:3b-instruct; ollama pull nomic-embed-text
$env:FORGE_GEN_MODEL = "qwen2.5:3b-instruct"; $env:FORGE_VERIFY_MODEL = "qwen2.5:3b-instruct"; $env:FORGE_JUDGE_MODEL = "qwen2.5:3b-instruct"
$env:PYTHONPATH = "."

# build an agent end to end, unattended
python scripts/forge_build.py --brief-file brief.txt --docs path\to\docs --out runs\my_run

# chat with the generated agent
python -m forgeai.cli chat runs\my_run\agent_v0.yaml --trace

# tests (no Ollama needed)
python -m pytest -q
```

Reproduce the unseen-brief demo:

```powershell
python scripts/forge_build.py --brief-file data\it_helpdesk_meta\brief.txt --docs data\it_helpdesk --out runs\it_helpdesk_rerun
```

Models are configurable with `FORGE_GEN_MODEL`, `FORGE_JUDGE_MODEL` and `FORGE_VERIFY_MODEL`. The built-in defaults are larger models, so set the variables above unless you have pulled them. `FORGE_MAX_TOKENS` defaults to 700. Lower values truncate structured JSON.

## Pipeline

```
brief + docs
  -> intake (<=5 questions, requirements)
  -> groundability guard (what can the docs support?)
  -> agent generation (prompt, retrieval config, tool selection, output contract)
  -> eval generation (>=20 cases, dev/holdout split)
  -> judge (deterministic checks + narrow LLM checks)
  -> critic-optimizer loop (max 3 iterations, every change logged)
  -> honest report
```

| Requirement | Where |
|---|---|
| Intake, at most 5 questions | `forgeai/intake.py` |
| Groundability guard | `forgeai/groundability.py` |
| Agent generator and tool selection | `forgeai/generator.py`, `forgeai/tools/` |
| Eval set of 20 or more cases | `forgeai/evalgen.py`, `forgeai/evalfinalize.py` |
| Generation prompts (committed) | `prompts/` |
| Judge with bias defenses | `forgeai/judge/core.py` |
| Critic-optimizer loop, logged changes | `forgeai/critic.py`, `forgeai/optimizer.py` |
| Honest report | `forgeai/report.py` |
| Generic chat runner | `forgeai/runner.py`, `forgeai/cli.py` |
| One-command pipeline | `scripts/forge_build.py` |
| Three demos with all artifacts | `runs/demo_hr_policy/`, `runs/demo_ship_spares/`, `runs/demo_it_helpdesk/` |
| Optional HTTP API (bearer token) | `forgeai/api/` |

Tool registry: `csv_lookup`, `calculator`, `current_date`, `http_api`. The generator attaches a tool only when the documents provide evidence for it and the brief contains a trigger. Rejected tools are recorded with a reason in the agent definition.

## Design decisions

- **Code decides, the model assists.** The role, grounding rules and refusal template are built in code. A model-written refusal is accepted only if it passes validation, for example it may not invent a contact such as "HR" that the requirements never mention.
- **Groundability never trusts one model answer.** Checks run at sentence level. A topic is UNSUPPORTED only if its distinctive terms appear in no document. Generic words such as "rules" or "process" are ignored. Everything else is PARTIAL, where the agent answers only what the documents state and says what is missing.
- **Eval cases are verified.** Code picks the source sentence and the model writes the question. Key facts must appear verbatim in the source and not in the question. An oracle round trip checks that the gold chunk really answers the question. CSV lookup and calculation cases are built directly from table rows. Multi-document, ambiguous and adversarial cases are added deterministically.
- **Dev and holdout split.** The optimizer sees only dev cases. Holdout is scored after the loop.
- **Judge defenses.** Deterministic fact matching comes first. The LLM is asked only a narrow binary question per unmatched fact and must quote evidence. Refusal detection, grounding and a word-limit verbosity check are separate. A calibration suite of known right, wrong and mutated answers runs before every evaluation. Wilson confidence intervals are reported.
- **Optimizer.** Patches are typed. A patch is accepted only if dev improves with no regressions, otherwise it is reverted. Every attempt is logged in `loop/changelog.md`. A curated rule library backs up the weak 3B model.

## Demos

Each demo folder holds the agent definition, the generated eval set and its summary, calibration output, groundability debug data, per-iteration results, `loop/changelog.md`, run logs and `REPORT.md`.

- **HR policy** (policy documents): see `runs/demo_hr_policy/REPORT.md`.
- **Ship spares** (CSV catalogue plus supplier PDFs, synthesized by `scripts/make_ship_spares.py`): `csv_lookup` and `calculator` were selected, and the guard flagged legal advice and supplier credit ratings as not supported by the documents. Dev 9/13 (69%, 95% CI 42-87%), holdout 6/6 (95% CI 61-100%). Both optimizer patches were tried and reverted because neither improved dev.
- **IT helpdesk** (unseen brief, text documents): built unattended in about 7 minutes after the fixes listed below. The eval set has 23 cases: 4 answerable, 2 ambiguous, 1 multi-document, 12 out-of-scope and 4 adversarial. The agent answered from the documents, for example password length, VPN approval and ticket response times, and refused employment-law and antivirus-recommendation questions. The loop ran on a 16-case subset with dev 11/11 (95% CI 74-100%) and holdout 5/5 (95% CI 57-100%). The corpus is tiny and over half the cases test refusals, so treat this as a smoke test of generality, not a quality measurement. No tools were attached, which is correct because the brief needs none.

## Rehearsal on an unseen brief: what it found

Running the factory on a brief it had never seen exposed real defects, which were fixed and are covered by the 203-test suite:

- The guard marked "password rules" and "ticket priorities" UNSUPPORTED because the literal words "rules" and "priorities" were not in the documents, so the agent wrongly refused answerable questions. Generic words are now ignored.
- The model wrote "please contact HR" for an IT brief. Validation now rejects an HR contact the requirements never mention.
- Verbs and adjectives from the brief ("build", "internal") became must-refuse topics and junk eval cases.
- A byte-order mark in a text file leaked into evidence quotes. Documents are now decoded as `utf-8-sig`.
- With few chunks, eval generation tried only two sentences per chunk and produced no answerable cases. It now tries more.

## Limitations

- Development used a 3B model on a CPU laptop (about 45 s per case), so eval subsets are small and the confidence intervals are wide. Treat pass rates as indicative, not precise.
- A 3B model fails some answerable and multi-document cases. Reports list them instead of hiding them.
- The optimizer's rule changes come from a curated rule library because the 3B model wrote poor rules. It rarely finds an improvement on small sets, and a high baseline score leaves it nothing to fix.
- Small corpora yield few answerable cases because many generated questions fail oracle validation. Refusal cases can dominate the set, which inflates pass rates.
- Groundability is lexical and sentence-based. It can miss paraphrases and may keep a topic PARTIAL when the evidence is weak. This is the deliberate safe direction, because PARTIAL makes the agent state what is missing.
- Some generated names and questions are awkward, for example the agent name comes from the first topic and some out-of-scope questions read like "What is my X?".
- The HR demo was produced before the final generality fixes (tool-argument handling, CSV eval cases, groundability and refusal fixes). The ship-spares demo predates the groundability and refusal fixes. The IT helpdesk demo was produced after them.
- No database layer. The HTTP API is a thin bearer-token wrapper over the chat runner.

## Development note

AI coding assistants (GitHub Copilot and Claude) were used during development. The design decisions, test runs and the fixes found by the rehearsal were reviewed and verified by the author.