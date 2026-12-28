# div-u64-zero-is-max

Status: current
Symbols: `U256::div_u64`

## Choice

`div_u64` of a zero divisor returns the all-ones `U256`. It does not return zero, and it does not panic.

## Because

The function is integer division of a 256-bit value by a `u64`. A positive divisor walks the four limbs from high to low. A zero divisor returns `U256([u64::MAX; 4])` before that loop. Callers treat the result as a target, not as a `Result`.

`retarget_bits` divides the wrapped product by the period timespan. If that timespan were zero, the quotient would be the maximum `U256`. The next line returns `limit_bits` when the quotient is greater than the expanded proof-of-work limit, which the maximum is. A zero quotient, by contrast, returns compact 0.

## Rejected

Panicking on a zero divisor, or returning zero. A panic aborts the retarget. A zero quotient becomes compact 0, which no header can satisfy as proof of work. The maximum quotient is clamped to the limit instead.

## Falsify

`div_u64(0)` returning anything other than `U256([u64::MAX; 4])`, including an error or a zero `U256`.

## Anchors

`U256::div_u64` in `src/pow.rs`. The call in `retarget_bits` in the same file.
