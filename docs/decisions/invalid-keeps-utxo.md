# invalid-keeps-utxo

Status: current
Symbols: `invalid_block_result`

## Choice

An invalid block returns the same UTXO set it was given, an empty undo log, and no overlay delta.

## Because

`invalid_block_result` moves `utxo_set` into the `Ok` tuple unchanged. The undo log is `BlockUndoLog::new()`. The delta is `None`. Call sites pass the connect argument, not a set that this function cleared.

Validation reads through an overlay. That overlay does not write the base set. The apply loop, which does write the set, runs only after these returns. Replacing the set with an empty one would drop the caller's chain state on a verdict that did not spend or create coins.

## Rejected

Returning an empty set, or a partial undo, with `ValidationResult::Invalid`. The caller would have to clone before every check, or it would lose coins that the block never spent.

## Falsify

A call that passes a set already mutated by this connect, or an invalid result whose undo log or delta is not empty.

## Anchors

`invalid_block_result` in `src/block/connect.rs`.
