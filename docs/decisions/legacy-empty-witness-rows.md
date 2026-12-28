# legacy-empty-witness-rows

Status: current
Symbols: `witness_row_fallback`

## Choice

An empty witness matrix on a non-empty block becomes one row per transaction, with one `Witness::new()` per input. A non-empty matrix whose length is not the transaction count is rejected and is not padded.

## Because

Callers that have no witness data pass an empty matrix. Weight, script checks, and the witness commitment all read a row per transaction. Leaving the matrix empty makes that length zero while the block has transactions. The fallback is built only when `witnesses.is_empty()` and the block has transactions. Each row is `vec![Witness::new(); tx.inputs.len()]`.

The length check runs first. A non-empty matrix of the wrong length returns invalid and does not reach the fallback.

## Rejected

Treating an empty matrix as zero rows for the rest of connect. Also rejected: padding or truncating a non-empty matrix so its length matches the block.

## Falsify

A non-empty block with an empty witness matrix that is connected with `witnesses.len() != tx_count`, or a wrong-length non-empty matrix that is expanded instead of rejected.

## Anchors

`witness_row_fallback` in `connect_block_inner` in `src/block/connect.rs`.
