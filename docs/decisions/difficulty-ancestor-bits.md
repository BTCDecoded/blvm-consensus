# difficulty-ancestor-bits

Status: current
Symbols: `difficulty_ancestor`; `custom_signet_next_required_bits`

## Choice

Header bits are checked against the retarget only when `difficulty_ancestor` is set. `Ok(None)` from that retarget is not a failure.

## Because

Connect calls `custom_signet_next_required_bits` with `signet_target_spacing`. For a network other than signet, that function forces the spacing argument to `None`, which keeps the 600-second rule. On signet, a spacing that divides the two-week timespan changes the retarget length.

`Ok(Some(required))` passes only when `header.bits` equals `required`. A mismatch is invalid. `Ok(None)` (height 0, no parent) does not reject. `Err` is invalid. The BIP94 testnet4 timewarp check sits inside this same `Some` and does not run when the ancestor callback is absent.

## Rejected

Calling the check on every block, including when no ancestor callback was given. Also rejected: treating `Ok(None)` as a bits failure, and dropping the signet spacing so every network uses `next_required_bits` unchanged.

## Falsify

A block rejected for bits when `difficulty_ancestor` is `None`, or a height-0 `Ok(None)` that is rejected, or a signet block whose spacing was ignored.

## Anchors

The `difficulty_ancestor` match in `src/block/connect.rs`. `custom_signet_next_required_bits` in `src/pow.rs`.
