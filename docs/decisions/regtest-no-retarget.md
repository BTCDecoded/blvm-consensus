# regtest-no-retarget

Status: current
Symbols: `pow_params`; `required_bits`

## Choice

Regtest does not retarget. On a difficulty boundary the required bits are the parent’s bits.

## Because

`pow_params` sets `no_retargeting` only for regtest. `required_bits` returns `Ok(Some(parent_bits))` when that flag is set, before it reads the period’s first header or calls `retarget_bits`. The stored timespan, one day, is not the divisor on that path.

The regtest interval is 144, and `allow_min_difficulty` is set. Off a boundary, a late block can still use the regtest proof-of-work limit `0x207fffff`, and the walk back from a limit-difficulty header stops at a multiple of 144. The one-day timespan does not change that.

## Rejected

Clearing `no_retargeting` and retargeting every 144 blocks with the one-day timespan. Also rejected: using the mainnet interval of `DIFFICULTY_ADJUSTMENT_INTERVAL` as the regtest walk boundary.

## Falsify

A regtest boundary block whose required bits come from `retarget_bits`, or a regtest `pow_params` with `no_retargeting` clear.

## Anchors

The regtest arm of `pow_params` and the `no_retargeting` return in `required_bits`, both in `src/pow.rs`.
