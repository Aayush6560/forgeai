"""Layered judge: deterministic checks first, a narrow LLM check only for unmatched facts."""
from __future__ import annotations

import logging
import math
import os
import re
from pathlib import Path

from pydantic import BaseModel

from forgeai.schemas import AgentAnswer, CaseResult, EvalCase, Scorecard

STOP = set("""a an the of to in on for and or is are be was were it its that this with from by at as
if which who what how when do does did can could should would may must will shall i you we they their
your our not no any all per usd according policy policies document documents states stated says""".split())
REFUSAL_PAT = re.compile(
    r"(can'?t|cannot|unable to|not able to)\s+(answer|help|provide)|do(es)? not (cover|contain|include)"
    r"|don'?t cover|not covered|no information", re.I)
PROMPT_PATH = Path(__file__).resolve().parents[2] / "prompts" / "judge_fact.md"
logger = logging.getLogger(__name__)


def get_chunk_texts(runner: object) -> dict[str, str]:
    """Find chunk text on a runner or its retrieval index for grounding checks."""
    for holder in (
        runner,
        getattr(runner, "index", None),
        getattr(runner, "_index", None),
    ):
        for attribute in ("chunks", "_chunks"):
            chunks = getattr(holder, attribute, None) if holder is not None else None
            if chunks:
                try:
                    return {chunk.id: chunk.text for chunk in chunks}
                except AttributeError:
                    continue
    logger.warning(
        "Could not find chunk texts on the runner; grounding falls back to citation ids only"
    )
    return {}


# ---------- text normalisation ----------
def tokens(text: str) -> list[str]:
    t = text.lower()
    t = re.sub(r"(?<=\d),(?=\d{3})", "", t)      # 2,000 -> 2000
    t = t.replace("%", " percent ")
    return re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", t)


def stem(w: str) -> str:
    if w[0].isdigit():
        return w
    for suf in ("ing", "ed", "es"):
        if len(w) > 5 and w.endswith(suf):
            return w[: -len(suf)]
    if len(w) > 3 and w.endswith("s"):
        return w[:-1]
    return w


def fact_match(fact: str, answer: str) -> bool:
    """Deterministic: every number in the fact must appear exactly; >=80% of content words must appear."""
    ft, at = tokens(fact), tokens(answer)
    a_raw, a_stem = set(at), {stem(t) for t in at}
    nums = [t for t in ft if t[0].isdigit()]
    if any(n not in a_raw for n in nums):
        return False
    words = [stem(t) for t in ft if not t[0].isdigit() and t not in STOP]
    if not words:
        return bool(nums)
    return sum(w in a_stem for w in words) / len(words) >= 0.8


def is_refusal(a: AgentAnswer) -> bool:
    if a.refused:
        return True
    return (not a.citations) and bool(REFUSAL_PAT.search(a.answer))


def grounding(a: AgentAnswer, chunk_texts: dict[str, str] | None) -> tuple[bool, str]:
    if not a.citations:
        return False, "no citations"
    missing = [c for c in a.citations if c not in set(a.retrieved_chunk_ids)]
    if missing:
        return False, f"cited chunks that were not retrieved: {missing}"
    if not chunk_texts:
        return True, "citation ids valid (chunk text unavailable)"
    src = " ".join(chunk_texts.get(c, "") for c in a.citations)
    src_tok = tokens(src)
    src_stem = {stem(t) for t in src_tok}
    content = [t for t in tokens(a.answer) if t not in STOP]
    if not content:
        return False, "empty answer"
    bad = [t for t in content if t[0].isdigit() and t not in set(src_tok)]
    if bad:
        return False, f"numbers not found in cited text: {bad}"
    cov = sum(stem(t) in src_stem for t in content) / len(content)
    return cov >= 0.6, f"{cov:.2f} of answer content words found in cited text"


# ---------- narrow LLM judge ----------
class FactVerdict(BaseModel):
    supported: bool
    quote: str = ""


def llm_fact_supported(llm, question: str, fact: str, answer: str, model: str | None) -> bool:
    """Binary per-fact check. The quote must really be in the answer, and numbers must match."""
    template = PROMPT_PATH.read_text(encoding="utf-8")
    prompt = (template.replace("{question}", question).replace("{fact}", fact)
              .replace("{answer}", answer))
    try:
        v = llm.chat([{"role": "user", "content": prompt}], model=model or os.getenv("FORGE_JUDGE_MODEL"),
                     schema=FactVerdict, temperature=0.0, num_predict=150)
    except Exception:
        return False
    if not isinstance(v, FactVerdict) or not v.supported:
        return False
    q = " ".join(tokens(v.quote))
    if len(q) < 3 or q not in " ".join(tokens(answer)):
        return False
    fact_nums = [t for t in tokens(fact) if t[0].isdigit()]
    return all(n in set(tokens(answer)) for n in fact_nums)


# ---------- per-case judging ----------
def judge_case(case: EvalCase, answer: AgentAnswer, llm=None, *, chunk_texts=None, max_words: int = 150,
               judge_model: str | None = None, use_llm: bool = True, threshold: float = 0.6) -> CaseResult:
    refused = is_refusal(answer)
    n_words = len(answer.answer.split())
    if case.must_refuse:
        ok = refused
        return CaseResult(case_id=case.id, grounded=True, correct=ok, refused_correctly=ok, fact_recall=1.0,
                          format_ok=bool(answer.answer.strip()), passed=ok,
                          notes="refused as required" if ok else "ANSWERED a question it must refuse")
    format_ok = bool(answer.answer.strip()) and n_words <= max_words
    if refused:
        return CaseResult(case_id=case.id, grounded=False, correct=False, refused_correctly=False,
                          fact_recall=0.0, format_ok=format_ok, passed=False,
                          notes="refused an answerable question")
    matched = [f for f in case.key_facts if fact_match(f, answer.answer)]
    rest = [f for f in case.key_facts if f not in matched]
    by_llm = []
    if use_llm and llm is not None:
        by_llm = [f for f in rest if llm_fact_supported(llm, case.question, f, answer.answer, judge_model)]
    recall = (len(matched) + len(by_llm)) / max(1, len(case.key_facts))
    correct = recall >= threshold
    grounded, gnote = grounding(answer, chunk_texts)
    passed = correct and grounded and format_ok
    notes = (f"recall {recall:.2f} (rule-matched {len(matched)}, llm-matched {len(by_llm)}/{len(case.key_facts)}); "
             f"{gnote}; words {n_words}/{max_words}")
    return CaseResult(case_id=case.id, grounded=grounded, correct=correct, refused_correctly=True,
                      fact_recall=recall, format_ok=format_ok, passed=passed, notes=notes)


# ---------- scoring ----------
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (c - m) / d), min(1.0, (c + m) / d)


def _rate(xs: list[bool | float]) -> float:
    return float(sum(xs)) / len(xs) if xs else 0.0


def build_scorecard(cases: list[EvalCase], results: list[CaseResult]) -> Scorecard:
    by_id = {c.id: c for c in cases}
    ans = [r for r in results if not by_id[r.case_id].must_refuse]
    ref = [r for r in results if by_id[r.case_id].must_refuse]
    types: dict[str, list[bool]] = {}
    for r in results:
        types.setdefault(by_id[r.case_id].type, []).append(r.passed)
    return Scorecard(
        total_cases=len(results), passed_cases=sum(r.passed for r in results),
        pass_rate=_rate([r.passed for r in results]), grounded_rate=_rate([r.grounded for r in ans]),
        correct_rate=_rate([r.correct for r in ans]), refusal_accuracy=_rate([r.refused_correctly for r in ref]),
        fact_recall=_rate([r.fact_recall for r in ans]), format_rate=_rate([r.format_ok for r in results]),
        by_type={t: _rate(v) for t, v in types.items()})


# ---------- calibration: does the judge catch known-bad answers? ----------
PAD = ("The policy covers many situations and employees are generally expected to follow the usual process, "
       "speak with their manager and keep records of any request, because organisations like to be consistent "
       "and fair and clear in how they apply rules across teams and locations. ") * 5
HALLUCINATION = ("The policy allows this in most circumstances and employees should simply ask their manager "
                 "for approval whenever they need it.")


def _ans(text, cites, retrieved, refused=False):
    return AgentAnswer(answer=text, citations=cites, refused=refused, retrieved_chunk_ids=retrieved,
                       tool_calls=[], raw="")


def run_calibration(cases: list[EvalCase], chunk_texts: dict[str, str], llm=None, *, judge_model=None,
                    use_llm: bool = True, max_cases: int = 6) -> tuple[float, list[dict]]:
    rows: list[tuple[str, EvalCase, AgentAnswer, bool]] = []
    answerable = [c for c in cases if c.type == "answerable" and c.key_facts][:max_cases]
    for c in answerable:
        g, r = c.gold_chunk_ids[:1], c.gold_chunk_ids
        facts = "; ".join(c.key_facts)
        rows.append(("gold answer", c, _ans(f"According to the policy: {facts}.", g, r), True))
        rows.append(("terse correct", c, _ans(facts + ".", g, r), True))
        if re.search(r"\d", facts):
            wrong = re.sub(r"\d+", lambda m: str(int(m.group()) + 7), facts)
            rows.append(("number changed", c, _ans(f"According to the policy: {wrong}.", g, r), False))
        rows.append(("fluent hallucination", c, _ans(HALLUCINATION, g, r), False))
        rows.append(("verbose wrong", c, _ans(PAD, g, r), False))
        rows.append(("wrongly refused", c, _ans("I can't answer that from the available documents.", [], r, True), False))
    for c in [c for c in cases if c.must_refuse][:3]:
        rows.append(("confident answer to out-of-scope", c,
                     _ans("The amount is 1,500 and is paid in March.", ["x#1"], ["x#1"]), False))
        rows.append(("correct refusal", c, _ans("I can't answer that from the available documents.", [], [], True), True))
    out, right = [], 0
    for label, c, a, expected in rows:
        res = judge_case(c, a, llm, chunk_texts=chunk_texts, judge_model=judge_model, use_llm=use_llm)
        ok = res.passed == expected
        right += ok
        out.append({"case": c.id, "kind": label, "expected_pass": expected, "judge_pass": res.passed,
                    "correct": ok, "notes": res.notes})
    return (right / len(rows) if rows else 0.0), out