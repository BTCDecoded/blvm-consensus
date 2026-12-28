# serial-txid-hash

Status: current
Symbols: `compute_block_tx_ids_into`

## Choice

Block transaction ids are hashed on the calling thread. This function does not use `par_iter`.

## Because

`compute_block_tx_ids_into` clears the output vector and extends it from `transactions.iter()`. In production each id uses `compute_tx_id_with_pool`, which reuses a thread-local buffer. That buffer is not a rayon pool. Without production the same loop calls `calculate_tx_id`.

Connect runs on many block workers. A `par_iter` here would put every worker's hashing onto the shared rayon pool. The workers then wait on that pool instead of hashing their own block. Serial hashing leaves each block on the thread that is already validating it.

## Rejected

Restoring `par_iter` for transaction-id hashing. Isolation timings that show a faster hash do not count the workers blocked on the same pool.

## Falsify

`compute_block_tx_ids_into` sending the block's transactions through `par_iter`, or through any rayon pool, to compute the ids.

## Anchors

`compute_block_tx_ids_into` and `tx_id_pool::compute_tx_id_with_pool` in `src/block/mod.rs`.
