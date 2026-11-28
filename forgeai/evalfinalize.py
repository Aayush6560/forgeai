"""Post-process an evalset: drop fragment key facts, add deterministic multi-document and CSV cases."""
import argparse
import csv
import json
import random
import re
from pathlib import Path

from forgeai.schemas import EvalCase, load_jsonl, save_jsonl

FUNCTION_WORDS = {"a", "an", "the", "of", "and", "or", "to", "in", "on", "for", "with",
                  "by", "at", "as", "if", "that", "which", "is", "are", "be"}


def _source_sentence(case: EvalCase) -> str:
    try:
        return json.loads(case.provenance).get("source_sentence", "")
    except (ValueError, TypeError):
        return ""


def is_fragment(fact: str, sentence: str) -> bool:
    if re.search(r"\d", fact) and re.findall(r"[A-Za-z0-9']+", fact)[-1].lower() not in FUNCTION_WORDS:
        return False
    words = re.findall(r"[A-Za-z0-9']+", fact)
    if not words or words[-1].lower() in FUNCTION_WORDS or words[0].lower() in FUNCTION_WORDS - {"the"}:
        return True
    if sentence:
        idx = sentence.lower().find(fact.lower())
        if idx >= 0:
            rest = sentence[idx + len(fact):].lstrip()
            if rest[:1] in {",", ";"}:
                return True
    return False


def clean_key_facts(cases: list[EvalCase]) -> tuple[list[EvalCase], list[str]]:
    kept, log = [], []
    for c in cases:
        if c.type not in {"answerable", "edge_ambiguous", "edge_multidoc"}:
            kept.append(c)
            continue
        sentence = _source_sentence(c)
        facts = [f for f in c.key_facts if not is_fragment(f, sentence)]
        if len(facts) != len(c.key_facts):
            log.append(f"{c.id}: removed fragment key facts {set(c.key_facts) - set(facts)}")
        if not facts:
            log.append(f"{c.id}: dropped (no valid key facts left)")
            continue
        kept.append(c.model_copy(update={"key_facts": facts}))
    return kept, log


def _lower_first(s: str) -> str:
    return s[:1].lower() + s[1:]


def add_multidoc(cases: list[EvalCase], target: int, seed: int) -> list[EvalCase]:
    existing = [c for c in cases if c.type == "edge_multidoc"]
    need = target - len(existing)
    if need <= 0:
        return cases
    pool = [c for c in cases if c.type == "answerable" and c.key_facts and len(c.gold_docs) == 1]
    rng = random.Random(seed)
    rng.shuffle(pool)
    new, used = [], set()
    for i, a in enumerate(pool):
        if len(new) >= need:
            break
        for b in pool[i + 1:]:
            if a.id in used or b.id in used or a.gold_docs[0] == b.gold_docs[0]:
                continue
            q = f"{a.question.rstrip('?')}, and also {_lower_first(b.question)}"
            facts = list(dict.fromkeys(a.key_facts[:2] + b.key_facts[:2]))
            new.append(EvalCase(
                id=f"md-{len(existing) + len(new) + 1:03d}", type="edge_multidoc", question=q,
                gold_chunk_ids=a.gold_chunk_ids + b.gold_chunk_ids,
                gold_docs=[a.gold_docs[0], b.gold_docs[0]], key_facts=facts, must_refuse=False,
                split="holdout" if (len(existing) + len(new)) % 3 == 2 else "dev",
                provenance=f"deterministic composition of {a.id} + {b.id}"))
            used.update({a.id, b.id})
            break
    return cases + new


def _find(cols, *keys):
    for c in cols:
        if any(k in c.lower() for k in keys):
            return c
    return None


def add_csv_cases(cases: list[EvalCase], docs: str, seed: int = 42, n_lookup: int = 4, n_calc: int = 3):
    """Build lookup and calculation questions straight from CSV rows (exact, verifiable key facts)."""
    cases = [c for c in cases if not c.id.startswith("csv-")]
    rng = random.Random(seed)
    new: list[EvalCase] = []
    for f in sorted(Path(docs).rglob("*.csv")):
        with f.open(encoding="utf-8-sig", newline="") as fh:
            rows = list(csv.DictReader(fh))
        if not rows:
            continue
        cols = list(rows[0])
        idc, pc = _find(cols, "part", "sku", "code", "id"), _find(cols, "price", "cost")
        sc, lc = _find(cols, "stock", "qty", "quantity"), _find(cols, "lead")
        if not idc:
            continue
        makers = []
        if pc:
            makers.append(lambda r: (f"What is the unit price of part {r[idc]}?", [r[pc]]))
        if sc:
            makers.append(lambda r: (f"How many units of part {r[idc]} are in stock?", [r[sc]]))
        if lc:
            makers.append(lambda r: (f"What is the lead time in days for part {r[idc]}?", [r[lc]]))
        order = list(range(len(rows)))
        rng.shuffle(order)
        picks = [(i, makers[k % len(makers)](rows[i])) for k, i in enumerate(order[:n_lookup])] if makers else []
        if pc:
            for i in order[n_lookup:n_lookup + n_calc]:
                qty = rng.choice([3, 5, 12, 20])
                total = round(float(rows[i][pc]) * qty, 2)
                picks.append((i, (f"What is the total price of {qty} units of part {rows[i][idc]} at the catalogue unit price?",
                                  [f"{total:.2f}"])))
        for i, (q, facts) in picks:
            n = len(new)
            new.append(EvalCase(
                id=f"csv-{n + 1:03d}", type="answerable", question=q, gold_chunk_ids=[f"{f.name}#{i + 1}"],
                gold_docs=[f.name], key_facts=facts, must_refuse=False, split="holdout" if n % 3 == 2 else "dev",
                provenance=f"deterministic from {f.name} row {i + 1}"))
    return cases + new


def finalize(cases: list[EvalCase], seed: int = 42, multidoc_target: int = 3, docs: str | None = None):
    cases, log = clean_key_facts(cases)
    cases = add_multidoc(cases, multidoc_target, seed)
    if docs:
        before = len(cases)
        cases = add_csv_cases(cases, docs, seed)
        log.append(f"added {len(cases) - before} deterministic CSV cases")
    return cases, log


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--evalset", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--docs", default=None)
    a = ap.parse_args()
    cases, log = finalize(load_jsonl(a.evalset, EvalCase), a.seed, docs=a.docs)
    save_jsonl(a.evalset, cases)
    for line in log:
        print(line)
    counts: dict[str, int] = {}
    for c in cases:
        counts[c.type] = counts.get(c.type, 0) + 1
    print(counts, "total", len(cases))


if __name__ == "__main__":
    main()