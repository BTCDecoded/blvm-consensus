# hashcover-regtest-height-one

Status: current
Symbols: `default_hashcover_activation`; `ForkActivationTable::from_network_and_bip54_override`

## Choice

Hashcover is active from height 1 on regtest. Every other network stores it as disabled.

## Because

`default_hashcover_activation` reads `HASHCOVER_ACTIVATION_REGTEST`, which is 1, and returns `Some(1)`. Mainnet and testnet read constants that are `u64::MAX`. Signet and testnet4 use `u64::MAX` in the match. A `u64::MAX` height becomes `None`.

The table stores `None` as `u64::MAX`. `is_hashcover_active` is false while the stored height is `u64::MAX`, and otherwise requires `height >=` that value. On regtest, height 0 fails that comparison. Height 1 passes. Hashstone is stored as `u64::MAX`, so it does not turn Hashcover on by itself at genesis.

## Rejected

Using height 0 on regtest, which would apply Hashcover to the genesis block. Also rejected: storing `u64::MAX` on regtest so it matches mainnet. A block at height 1 or later would then skip the Hashcover flags.

## Falsify

`default_hashcover_activation(Network::Regtest)` returning `None` or `Some(0)`, or the same call returning `Some` for mainnet, testnet, signet, or testnet4.

## Anchors

`default_hashcover_activation` and the `hashcover` assignment in `from_network_and_bip54_override` in `src/activation.rs`. `HASHCOVER_ACTIVATION_REGTEST` in `blvm-primitives` `src/constants.rs`.
