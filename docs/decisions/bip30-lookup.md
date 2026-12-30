# bip30-lookup

Status: current
Symbols: `check_bip30_ref`; `connect_block_inner_ref`; `ibd_utxo_lookup`

## Choice

When there is no `bip30_index` and `ibd_utxo_lookup` is set, BIP30 also asks the lookup for each outpoint the block creates.

## Because

A caller that validates through `ibd_utxo_lookup` can pass an empty or partial scratch set. Scanning only that set accepted a duplicate txid whose live coin was behind the lookup. A repeated transaction has the same outputs, so probing `(txid, vout)` for each of them finds any live coin of that txid.

The probe sits after the same gates as the scan: BIP30 activation, the two exempt historical blocks, and the skip window. The scratch scan still runs. A supplied index remains the only source, because the node's IBD workers pass an empty index and enforce BIP30 in height order elsewhere.

Plain `connect_block` has no lookup. Its `utxo_set` must be the full set, or the spent coins plus any live coins at the block's own created outpoints.

## Rejected

Probing the lookup when an index is supplied. That would override the index and add per-output reads on the IBD path. Also rejected: replacing the scratch scan with the probe, which would drop collisions the scan already found.

## Falsify

A live coin behind `ibd_utxo_lookup` at a created outpoint that passes with no index outside the exempt cases, a probe that runs while an index is supplied, or an exempt historical block rejected by the probe.

## Anchors

`check_bip30_ref` in `src/bip_validation.rs`. The `bip30_lookup` argument in `connect_block_inner_ref` in `src/block/connect.rs`. Tests in `tests/bip30_lookup.rs` and `src/bip_validation_tests.rs`.
