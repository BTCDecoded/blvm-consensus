# legacy-sighash-slot-fill

Status: current
Symbols: `try_batch_precompute_sighashes_ibd`

## Choice

A transaction with fewer than two inputs, or a prevout-script slice whose length is not the input count, gets every slot `None`. A mixed transaction still fills the slots that are plain P2PKH `SIGHASH_ALL`.

## Because

Each input is eligible only when the prevout script is the 25-byte P2PKH template, `parse_p2pkh_script_sig` returns a non-empty signature, and the sighash byte is `0x01` or legacy `0x00` with the anyone-can-pay bit clear.

When every input is eligible, the function calls `compute_sighashes_batch_ref` and stores each digest. When any input is not, it does not drop the rest. Eligible slots are filled with `compute_legacy_sighash_nocache_ref`. The others stay `None`.

A one-input transaction returns before that loop. The worker computes that sighash itself. Precomputing it here would serialize the common case on the connect thread.

## Rejected

Refusing the whole transaction when one input is not eligible. That was the all-or-nothing miss. Also rejected: running the midstate batch on a mixed transaction, and precomputing the one-input case in this function.

## Falsify

A one-input transaction, or a prevout slice of the wrong length, that returns any `Some`. Or a mixed transaction whose eligible P2PKH `SIGHASH_ALL` slot stays `None`.

## Anchors

`try_batch_precompute_sighashes_ibd` in `src/block/connect.rs`.
