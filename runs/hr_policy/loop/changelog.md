# Optimizer changelog

## Iteration 0

Evaluated the initial agent on dev cases only.

## Iteration 1

- Change: `system_prompt.rules`: `` -> `Ensure all evaluations are conducted in a timely and accurate manner to prevent failures.`
- Why: Address judge failures with one concise, non-duplicative answer rule.
- Cases addressed: ans-003, md-001
- Dev pass rate: 0.7273 -> 0.6364
- Regressions: ans-001
- Decision: reverted
- Rejection reason: dev regressions were detected

## Iteration 2

- Change: `system_prompt.rules`: `` -> `Include every specific number, limit and deadline the context gives for the question.`
- Why: Use the deterministic fallback after rejecting the generated rule.
- Cases addressed: ans-003, md-001
- Dev pass rate: 0.7273 -> 0.7273
- Regressions: ans-001
- Decision: reverted
- Rejection reason: dev regressions were detected

## Final evaluation

- Dev pass rate: 0.7273
- Holdout pass rate: 0.8571
- Holdout cases were evaluated only after optimization completed.
