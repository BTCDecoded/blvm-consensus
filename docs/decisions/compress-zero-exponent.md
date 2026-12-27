# compress-zero-exponent

Status: current
Symbols: `compress_target`

## Choice

Compressing a zero target returns `0x1d000000`. It does not return compact 0.

## Because

The early return uses exponent `0x1d` and a zero mantissa. `expand_target` of that encoding is a zero `U256`, because a zero mantissa returns zero before the shift. The compact value itself is not 0.

`retarget_bits` does not reach this return. A zero previous target or a zero quotient returns `Ok(0)` first, and connect compares the header bits to that 0. `get_next_work_required_internal` returns an error instead of compressing a zero target. `compress_target` is the encoding for a caller that does pass a zero `U256`.

## Rejected

Returning `Ok(0)` from `compress_target`. Compact 0 and `0x1d000000` both expand to zero, but they are different `nBits`. A difficulty check that compares compact bits would not treat them as the same requirement.

## Falsify

`compress_target` of a zero `U256` returning `Ok(0)`, or returning any compact value whose mantissa is not zero.

## Anchors

The zero return in `compress_target` in `src/pow.rs`. `expand_target` in the same file returns zero for a zero mantissa.
