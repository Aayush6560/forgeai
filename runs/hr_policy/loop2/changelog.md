# Optimizer changelog

## Iteration 0

Evaluated the initial agent on dev cases only.

## Iteration 1

- Change: `system_prompt.rules`: `` -> `Answer every part of the question, and include each specific number, limit, deadline and condition the context states.`
- Why: Address judge failures with one concise, non-duplicative answer rule.
- Cases addressed: ans-003, md-001
- Failing cases by category: hallucination: adv-001; prompt_defect: ans-003, md-001
- Dev pass rate: 0.7273 -> 0.7273
- Regressions: none
- Improved cases: none
- Decision: reverted
- Rejection reason: the dev pass rate did not improve

## Iteration 2

- Change: `system_prompt.rules`: `` -> `Begin the answer with the direct answer, then add the conditions that apply.`
- Why: Address judge failures with one concise, non-duplicative answer rule.
- Cases addressed: ans-003, md-001
- Failing cases by category: hallucination: adv-001; prompt_defect: ans-003, md-001
- Dev pass rate: 0.7273 -> 0.6364
- Regressions: ans-001
- Improved cases: none
- Decision: reverted
- Rejection reason: dev regressions were detected

## Final evaluation

- Dev pass rate: 0.7273
- Holdout pass rate: 0.8571
- Holdout cases were evaluated only after optimization completed.
