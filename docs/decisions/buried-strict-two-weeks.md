# buried-strict-two-weeks

Status: current
Symbols: `buried_past_two_weeks`; `proof_equivalent_time`

## Choice

A block is buried only when its proof-equivalent age is strictly greater than two weeks. Equal to two weeks is not buried.

## Because

`buried_past_two_weeks` compares `proof_equivalent_time(...) > TWO_WEEKS_IN_SECONDS`. `TWO_WEEKS_IN_SECONDS` is `60 * 60 * 24 * 14`. The tip proof is `get_block_proof` of the tip header's compact bits, not the chain's cumulative work. If that call returns `Err`, the function returns false.

`proof_equivalent_time` returns 0 when the tip proof is zero, the spacing is zero, or the two work values are equal. Zero is not greater than two weeks, so those inputs are not buried. A quotient that does not fit in `i64` saturates at `i64::MAX` with the sign of the delta.

## Rejected

Using `>= TWO_WEEKS_IN_SECONDS`. A block whose proof-equivalent age is exactly two weeks would then skip script checks. Also rejected: treating a `get_block_proof` error, or a zero tip proof, as buried.

## Falsify

`buried_past_two_weeks` returning true when the proof-equivalent time is equal to `TWO_WEEKS_IN_SECONDS`, or when `get_block_proof` fails.

## Anchors

`buried_past_two_weeks`, `proof_equivalent_time`, and `TWO_WEEKS_IN_SECONDS` in `src/pow.rs`.
