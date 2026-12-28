# assume-valid-skip

Status: current
Symbols: `assume_valid_skips_signatures`

## Choice

Script checks skip only when every gate is true: the height is below the configured assume-valid height, chainwork is known and at least the minimum, an assume-valid hash is set, this block is on that chain, and the best header is more than two weeks of proof-equivalent time ahead.

## Because

`assume_valid_skips_signatures` returns the conjunction of those flags. It does not store a skip bit, and it does not measure chainwork or time itself. The caller sets `chainwork_ok` only when `best_header_chainwork` is present and at least `nMinimumChainWork`. An unknown best header is not enough. Without the production feature the skip is false.

The witness-commitment check does not read `skip_signatures`. A block that skips scripts still fails a bad commitment. Signature-operation accounting still uses the block script-flag mask.

## Rejected

Skipping every block below the configured height. Height alone is not the skip. Also rejected: treating the assume-valid block as a checkpoint. A block at that height with a different hash is still validated.

## Falsify

A skip when any of the five flags is false, or a witness-commitment failure that is ignored because scripts were skipped.

## Anchors

`assume_valid_skips_signatures` and the `skip_signatures` call in `src/block/connect.rs`. The witness-commitment check in the same file does not consult `skip_signatures`.
