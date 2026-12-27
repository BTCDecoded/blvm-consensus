# retarget-zero-target

Status: current
Symbols: `retarget_bits`

## Choice

`retarget_bits` returns `Ok(0)` when the previous target is zero, or when the adjusted target is zero. It does not return an error.

## Because

`expand_target` of a zero mantissa is a zero `U256`. `retarget_bits` returns `Ok(0)` in that case, before the multiply. After `wrapping_mul_u64` and `div_u64`, a zero quotient also returns `Ok(0)`.

`required_bits` wraps that in `Ok(Some(0))`. Connect then requires the header bits to equal 0. `proof_hash_meets_target` rejects a zero target, so the header still fails proof of work. The failure is a bits mismatch, then a proof-of-work failure, not an error from the retarget itself.

`get_next_work_required` is the other helper. It returns `Err` for a zero previous target and for a zero quotient. Connect does not call it.

## Rejected

Making `retarget_bits` return `Err` for a zero target so it matches `get_next_work_required`. Also rejected: substituting the previous bits or the proof-of-work limit when the expanded target is zero.

## Falsify

`retarget_bits` returning `Err` for a zero previous target, or returning a non-zero compact value when the adjusted target is zero.

## Anchors

The two `Ok(0)` returns in `retarget_bits` in `src/pow.rs`. `get_next_work_required_internal` in the same file returns `Err` for those cases.
