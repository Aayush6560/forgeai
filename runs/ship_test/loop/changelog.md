# Optimizer changelog

## Iteration 0

Evaluated the initial agent on dev cases only.

## Iteration 1

- Change: `system_prompt.rules`: `` -> `State only facts that appear in the cited context and copy numbers exactly.`
- Why: Constrain answers to cited evidence and preserve source numbers.
- Cases addressed: md-001, oos-001
- Failing cases by category: hallucination: md-001, oos-001
- Dev pass rate: 0.7778 -> 0.8889
- Regressions: none
- Improved cases: none
- Decision: accepted

## Iteration 2

- Change: `system_prompt.rules`: `` -> `If a detail is not in the context, say it is not covered instead of estimating.`
- Why: Constrain answers to cited evidence and preserve source numbers.
- Cases addressed: md-001
- Failing cases by category: hallucination: md-001
- Dev pass rate: 0.8889 -> 0.8889
- Regressions: none
- Improved cases: none
- Decision: reverted
- Rejection reason: the dev pass rate did not improve

## Iteration 3

- Change: `retrieval.min_score`: `0.5` -> `0.55`
- Why: Raise the retrieval threshold to reduce unsupported answer attempts.
- Cases addressed: md-001
- Failing cases by category: hallucination: md-001
- Dev pass rate: 0.8889 -> 0.8889
- Regressions: none
- Improved cases: none
- Decision: reverted
- Rejection reason: the dev pass rate did not improve

## Final evaluation

- Dev pass rate: 0.8889
- Holdout pass rate: 0.6000
- Holdout cases were evaluated only after optimization completed.
