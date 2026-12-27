# spec-txid-map

Status: current
Symbols: `compute_block_tx_ids_spec`

## Choice

The spec-lock transaction-id function is a direct map of `calculate_tx_id` over the block's transactions. It does not call the production hasher.

## Because

`compute_block_tx_ids_spec` is `block.transactions.iter().map(calculate_tx_id).collect()`. The body has no `rayon`, no output buffer parameter, and no `cfg`. The spec-lock translator reads that body. `compute_block_tx_ids_into` is the production path: it clears a caller buffer and, in production, uses a thread-local scratch vector. Tests check that the two results match. Sharing the body would put that buffer and the `cfg` into the translated function.

The attribute on this function is `ComputeMerkleRoot`. The translated body is the map, not the production loop.

## Rejected

Implementing the spec function as a call to `compute_block_tx_ids_into`, or giving it a `&mut Vec` and a production `cfg`, so there is only one hasher.

## Falsify

A `rayon` use, a `cfg`, or a call to `compute_tx_id_with_pool` inside `compute_block_tx_ids_spec`.

## Anchors

`compute_block_tx_ids_spec` in `src/block/mod.rs`. The production hasher is `compute_block_tx_ids_into` in the same file.
