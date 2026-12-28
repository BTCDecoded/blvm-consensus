# taproot-unknown-height

Status: current
Symbols: `taproot_active_at_height`

## Choice

An unknown block height makes `taproot_active_at_height` return true.

## Because

The function maps `Some(height)` through `height >= taproot_activation_height(network)`. `None` is `unwrap_or(true)`, not false.

The script verifiers that call it return `None` when this function is false, and that `None` skips the P2TR path. With no height, the path still runs. A known height uses the network activation: mainnet and testnet read their constants, signet and testnet4 use 1, and regtest uses 0.

## Rejected

Returning false when the height is missing. The P2TR verifier would then return `None` and skip Taproot checks for a 34-byte version-1 witness program.

## Falsify

`taproot_active_at_height(None, _)` returning false, or a caller treating that false as a successful Taproot verification.

## Anchors

`taproot_active_at_height` in `src/activation.rs`. The `None`-skip in `src/script/mod.rs` and `src/script/templates.rs`.
