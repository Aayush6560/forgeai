# Optimizer changelog

## Iteration 0

Evaluated the initial agent on dev cases only.

## Iteration 1

- Change: `system_prompt.rules`: `` -> `State only facts that appear in the cited context and copy numbers exactly.`
- Why: Constrain answers to cited evidence and preserve source numbers.
- Cases addressed: ans-001, amb-001, md-001, md-002
- Failing cases by category: hallucination: ans-001, amb-001, md-001, md-002
- Dev pass rate: 0.6923 -> 0.6923
- Regressions: none
- Improved cases: none
- Decision: reverted
- Rejection reason: the dev pass rate did not improve

## Iteration 2

- Change: `system_prompt.rules`: `` -> `If a detail is not in the context, say it is not covered instead of estimating.`
- Why: Constrain answers to cited evidence and preserve source numbers.
- Cases addressed: ans-001, amb-001, md-001, md-002
- Failing cases by category: hallucination: ans-001, amb-001, md-001, md-002
- Dev pass rate: 0.6923 -> 0.6923
- Regressions: none
- Improved cases: none
- Decision: reverted
- Rejection reason: the dev pass rate did not improve

## Final evaluation

- Dev pass rate: 0.6923
- Holdout pass rate: 1.0000
- Holdout cases were evaluated only after optimization completed.
