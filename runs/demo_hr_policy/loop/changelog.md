# Optimizer changelog

## Iteration 0

Evaluated the initial agent on dev cases only.

## Iteration 1

- Change: `system_prompt.rules`: `` -> `Answer every part of the question, and include each specific number, limit, deadline and condition the context states.`
- Why: Address judge failures with one concise, non-duplicative answer rule.
- Cases addressed: ans-005, ans-007
- Failing cases by category: hallucination: ans-001; prompt_defect: ans-005, ans-007
- Dev pass rate: 0.7692 -> 0.6923
- Regressions: ans-003
- Improved cases: none
- Decision: reverted
- Rejection reason: dev regressions were detected

## Iteration 2

- Change: `system_prompt.rules`: `` -> `Begin the answer with the direct answer, then add the conditions that apply.`
- Why: Address judge failures with one concise, non-duplicative answer rule.
- Cases addressed: ans-005, ans-007
- Failing cases by category: hallucination: ans-001; prompt_defect: ans-005, ans-007
- Dev pass rate: 0.7692 -> 0.7692
- Regressions: none
- Improved cases: none
- Decision: reverted
- Rejection reason: the dev pass rate did not improve

## Final evaluation

- Dev pass rate: 0.7692
- Holdout pass rate: 1.0000
- Holdout cases were evaluated only after optimization completed.
