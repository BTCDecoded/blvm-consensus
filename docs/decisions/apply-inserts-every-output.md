# apply-inserts-every-output

Status: current
Symbols: `apply_transaction`; `apply_transaction_with_id`

## Choice

Applying a transaction inserts every output. A script that begins with `OP_RETURN`, or a script longer than 10,000 bytes, is still an entry in the set.

## Because

Both `apply_transaction_with_id` and `apply_transaction_with_id_ref` loop over every output, reject a value outside `0..=MAX_MONEY`, and insert the outpoint. There is no script filter. The owned path and the reference path do the same insert.

The Orange Paper's set leaves those two kinds of output out. This set does not. Spends, BIP30 counts, and the post-apply size check all see the inserted entries. Dropping them would make a later spend of a long script miss, and it would change the output count the size check expects.

## Rejected

Skipping an output whose script begins with `OP_RETURN`, or whose script is longer than 10,000 bytes, so the set matches that paper definition.

## Falsify

An output with a non-negative value at most `MAX_MONEY` that this function does not insert, or a filter on the script bytes before `utxo_set.insert`.

## Anchors

The output loops in `apply_transaction_with_id` and `apply_transaction_with_id_ref` in `src/block/apply.rs`.
