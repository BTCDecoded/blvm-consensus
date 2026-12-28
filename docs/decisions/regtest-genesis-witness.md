# regtest-genesis-witness

Status: current
Symbols: `ForkActivationTable::from_network_and_bip54_override`; `ForkActivationTable::is_fork_active`

## Choice

On regtest, BIP147, SegWit, and Taproot are active at height 0. BIP34, BIP66, BIP65, and BIP112 are not.

## Because

The regtest arm stores `0` for `bip147`, `segwit`, and `taproot`. `is_fork_active` for those forks is `height >=` the stored height, with no `u64::MAX` test, so height 0 is active.

BIP34, BIP66, BIP65, and BIP112 come from their regtest constants, which are 1. Height 0 fails `height >= 1`. The regtest test checks those four and does not check the three zeros. Signet and testnet4 store 1 for BIP147, SegWit, and Taproot, so their genesis blocks are exempt.

## Rejected

Changing the three regtest zeros to 1 so every buried deployment skips the genesis block. The genesis block would then be outside SegWit, NULLDUMMY, and Taproot.

## Falsify

`is_fork_active(ForkId::SegWit, 0)` false on a regtest table, or `is_fork_active(ForkId::Bip34, 0)` true.

## Anchors

The regtest arm of `from_network_and_bip54_override` and `is_fork_active` in `src/activation.rs`.
