# signet-pow-limit

Status: current
Symbols: `pow_params`; `template_bits`; `header_for_genesis_coinbase`

## Choice

Signet’s proof-of-work ceiling is compact `0x1e0377ae`. It is not `MAX_TARGET`.

## Because

`pow_params` stores that value as signet `limit_bits`. A retarget that expands above it is clamped back to `0x1e0377ae`. Mainnet, testnet, and testnet4 use `MAX_TARGET` (`0x1d00ffff`) for the same field.

The signet genesis header is built with bits `0x1e0377ae`. At height 0, `template_bits` returns that same compact value. Signet does retarget: `no_retargeting` is false, and `allow_min_difficulty` is false, so a block off the boundary inherits its parent rather than this ceiling.

## Rejected

Using `MAX_TARGET` as the signet ceiling so every network shares one limit. The genesis header, the height-0 template, and the retarget clamp would then disagree.

## Falsify

Signet `limit_bits` equal to `MAX_TARGET`, or a signet genesis header whose bits are not `0x1e0377ae`.

## Anchors

The signet arm of `pow_params` in `src/pow.rs`. `template_bits` in `src/mining.rs`. `header_for_genesis_coinbase` in `src/block/header.rs`.
