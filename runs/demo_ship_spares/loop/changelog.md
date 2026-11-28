# Optimizer changelog

## Iteration 0

Evaluated the initial agent on dev cases only.

## Iteration 1

- Change: `system_prompt.rules`: `` -> `State only facts that appear in the cited context and copy numbers exactly.`
- Why: Constrain answers to cited evidence and preserve source numbers.
- Cases addressed: ans-001, ans-003, ans-004, amb-001, amb-002, md-001
- Failing cases by category: hallucination: ans-001, ans-003, ans-004, amb-001, amb-002, md-001
- Dev pass rate: 0.5385 -> 0.6154
- Regressions: ans-002
- Improved cases: amb-001, ans-004
- Decision: reverted
- Rejection reason: dev regressions were detected

## Iteration 2

- Change: `system_prompt.rules`: `` -> `If a detail is not in the context, say it is not covered instead of estimating.`
- Why: Constrain answers to cited evidence and preserve source numbers.
- Cases addressed: ans-001, ans-003, ans-004, amb-001, amb-002, md-001
- Failing cases by category: hallucination: ans-001, ans-003, ans-004, amb-001, amb-002, md-001
- Dev pass rate: 0.5385 -> 0.6154
- Regressions: ans-002
- Improved cases: amb-001, ans-004
- Decision: reverted
- Rejection reason: dev regressions were detected

## Final evaluation

- Dev pass rate: 0.5385
- Holdout pass rate: 0.6667
- Holdout cases were evaluated only after optimization completed.
