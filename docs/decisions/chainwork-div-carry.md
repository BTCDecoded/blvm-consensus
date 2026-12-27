# chainwork-div-carry

Status: current
Symbols: `U256::div`; `U256::shl`

## Choice

`U256::div` saves bit 255 before it shifts the remainder. `shl` does not keep that bit.

## Because

`shl` writes only the four limbs. A one-bit shift of limb 3 drops bit 255, and there is no fifth limb to receive it. `div` reads `remainder.bit(255)` first, then calls `shl(1)` and brings in the next bit of the dividend.

A set carry means the full remainder is 2^256 plus the value still in the limbs. The loop treats that as greater than any 256-bit divisor: it subtracts the divisor and sets the quotient bit. `sub` drops its final borrow, so the 2^256 place does not stay in the remainder.

A zero divisor returns zero before this loop. That is a different function from `div_u64`, which returns the all-ones value.

## Rejected

Deleting the carry and shifting only. The high bit would vanish, and a remainder at or above 2^255 would compare too small. Also rejected: making `div` return the all-ones `U256` for a zero divisor so it matches `div_u64`.

## Falsify

`div` shifting the remainder before reading bit 255, or `shl(1)` preserving bit 255 inside the 256-bit value.

## Anchors

`U256::div` and `U256::shl` in `src/pow.rs`.
