# compact-mantissa-23

Status: current
Symbols: `expand_target`; `proof_hash_meets_target`

## Choice

The compact target uses a 23-bit mantissa. A set sign bit is not proof of work.

## Because

`expand_target` takes the mantissa as `bits & 0x007fffff`. The next bit, `0x00800000`, is the sign bit in Bitcoin's compact encoding, not another magnitude bit. The exponent is `bits >> 24`. A non-zero mantissa that does not fit in 256 bits after the shift is an error. A zero mantissa is a zero target.

`proof_hash_meets_target` returns false when `bits & 0x00800000 != 0`, before expansion. A zero target is also false. Otherwise the hash must be less than or equal to the expanded target.

## Rejected

Masking the mantissa with `0x00ffffff`, which pulls the sign bit into the magnitude. Also rejected: treating a negative compact encoding as a large positive target. Either change accepts a header the network rejects, or rejects one it accepts.

## Falsify

`expand_target` using a 24-bit mask, or `proof_hash_meets_target` returning true for a compact value with bit `0x00800000` set.

## Anchors

`expand_target` and `proof_hash_meets_target` in `src/pow.rs`.
