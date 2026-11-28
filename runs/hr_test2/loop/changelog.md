# Optimizer changelog

## Iteration 0

Evaluated the initial agent on dev cases only.

## Iteration 1

- Change: `system_prompt.rules`: `` -> `Answer every part of the question, and include each specific number, limit, deadline and condition the context states.`
- Why: Address judge failures with one concise, non-duplicative answer rule.
- Cases addressed: ans-003
- Failing cases by category: prompt_defect: ans-003
- Dev pass rate: 0.9231 -> 0.9231
- Regressions: none
- Improved cases: none
- Decision: reverted
- Rejection reason: the dev pass rate did not improve

## Iteration 2

- Change: `system_prompt.rules`: `` -> `Begin the answer with the direct answer, then add the conditions that apply.`
- Why: Address judge failures with one concise, non-duplicative answer rule.
- Cases addressed: ans-003
- Failing cases by category: prompt_defect: ans-003
- Dev pass rate: 0.9231 -> 0.9231
- Regressions: none
- Improved cases: none
- Decision: reverted
- Rejection reason: the dev pass rate did not improve

## Final evaluation

- Dev pass rate: 0.9231
- Holdout pass rate: 0.8333
- Holdout cases were evaluated only after optimization completed.
