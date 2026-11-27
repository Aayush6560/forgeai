"""Post-process an evalset: drop fragment key facts, add deterministic multi-document cases."""
import argparse
import json
import random
import re

from forgeai.schemas import EvalCase, load_jsonl, save_jsonl

FUNCTION_WORDS = {"a", "an", "the", "of", "and", "or", "to", "in", "on", "for", "with",
                  "by", "at", "as", "if", "that", "which", "is", "are", "be"}


def _source_sentence(case: EvalCase) -> str:
    try:
        return json.loads(case.provenance).get("source_sentence", "")
    except (ValueError, TypeError):
        return ""


def is_fragment(fact: str, sentence: str) -> bool:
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


def finalize(cases: list[EvalCase], seed: int = 42, multidoc_target: int = 3):
    cases, log = clean_key_facts(cases)
    cases = add_multidoc(cases, multidoc_target, seed)
    return cases, log


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--evalset", required=True)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    cases, log = finalize(load_jsonl(a.evalset, EvalCase), a.seed)
    save_jsonl(a.evalset, cases)
    for line in log:
        print(line)
    counts: dict[str, int] = {}
    for c in cases:
        counts[c.type] = counts.get(c.type, 0) + 1
    print(counts, "total", len(cases))


if __name__ == "__main__":
    main()