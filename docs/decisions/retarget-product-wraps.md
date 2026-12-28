# retarget-product-wraps

Status: current
Symbols: `U256::wrapping_mul_u64`; `retarget_bits`; `get_next_work_required_internal`

## Choice

The retarget product keeps the low 256 bits. A carry out of the high limb is discarded.

## Because

`wrapping_mul_u64` multiplies each limb by the timespan in `u128` and stores only the low 64 bits. The last carry is not written back. `retarget_bits` and `get_next_work_required_internal` both divide that wrapped product by the period timespan.

`checked_mul_u64` returns `None` when the same carry is non-zero. It is unused. Both retarget paths call `wrapping_mul_u64`. A product that does not fit in 256 bits still yields a target. The following division and the proof-of-work limit clamp run on the wrapped value.

## Rejected

Switching the retarget to `checked_mul_u64` and failing the block when the product overflows. Also rejected: saturating at the all-ones `U256`. Either result is a different target whenever the high limb would have been non-zero.

## Falsify

`retarget_bits` or `get_next_work_required_internal` calling `checked_mul_u64`, or `wrapping_mul_u64` folding the final carry into the result.

## Anchors

`U256::wrapping_mul_u64` and `U256::checked_mul_u64` in `src/pow.rs`. The calls in `retarget_bits` and `get_next_work_required_internal` in the same file.
