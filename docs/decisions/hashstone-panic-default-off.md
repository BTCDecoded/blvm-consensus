# hashstone-panic-default-off

Status: current
Symbols: `default_hashstone_activation`; `default_panic_activation`; `ForkActivationTable::from_network_and_bip54_override`

## Choice

Hashstone, PANIC, and Delving P2MR start disabled on every network, including regtest.

## Because

`default_hashstone_activation` and `default_panic_activation` ignore the network and return `None`. `from_network_and_bip54_override` does not call them. It stores `hashstone` and `panic` as `u64::MAX`, and stores `p2mr_delving` as `u64::MAX` when that field is compiled in. `with_hashstone_activation(None)` and `with_panic_activation(None)` write the same sentinel.

`is_hashstone_active` and `is_panic_active` are false while the stored height is `u64::MAX`. An operator height is what turns either one on. Hashcover is the exception: regtest enables it at height 1 without an operator height.

## Rejected

Returning `Some(0)` on regtest from either default function, or storing 0 in the table. P-521 tapscript or PANIC would then apply to the genesis block. Also rejected: inferring a regtest height from the Hashcover default. That default is 1, and these fields do not read it.

## Falsify

Either default function returning `Some`, or a fresh `ForkActivationTable::from_network` whose `hashstone` or `panic` field is not `u64::MAX`.

## Anchors

`default_hashstone_activation`, `default_panic_activation`, and the `hashstone` and `panic` fields in `from_network_and_bip54_override` in `src/activation.rs`.
