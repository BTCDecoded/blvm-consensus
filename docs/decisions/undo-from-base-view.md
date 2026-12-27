# undo-from-base-view

Status: current
Symbols: `undo_log_from_overlay`

## Choice

A spent coin that the base view cannot return is an error. The function does not return a log with that spend missing.

## Because

IBD validates against an overlay. The scratch UTXO set is not where those spent coins live. `undo_log_from_overlay` reads each deletion from `base`. `base.get` returning nothing is `Err`. Additions are not written in that case.

An addition records `previous_utxo` only when `base` already has that outpoint. A new output keeps `previous_utxo: None`. A later disconnect restores the spent coin from `previous_utxo`. A log that omitted the spend would still be a successful disconnect and would restore nothing for that coin.

## Rejected

Skipping a deletion the base view does not contain, and returning the rest of the log. Also rejected: treating a missing addition as an error. Created outputs are not in the base view.

## Falsify

A deletion missing from `base` that still produces `Ok`, or an addition that is dropped because `base` does not already hold it.

## Anchors

`undo_log_from_overlay` in `src/block/script_cache.rs`. The IBD call in `src/block/connect.rs` passes `ibd_utxo_lookup` when set, otherwise the scratch set.
