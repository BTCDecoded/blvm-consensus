# batch-sig-order

Status: current
Symbols: `connect_block` signature collectors; `EcdsaSignatureCollector::collect_with_index`

## Choice

Batch rows store `ecdsa_index_base + input_idx`. That stored index is the script order.

## Because

`collect_with_index` writes the caller's `global_index` into the SoA slot. Slot order is `next_slot.fetch_add`. The mutex on `EcdsaSoAStorage::inner` serializes that write. It does not define script order. `connect.rs` and `checkqueue.rs` pass `ecdsa_index_base + input_idx`.

`new_with_capacity_mode` writes the mutex-backed SoA in both modes. `serial_ibd` is stored and unused. A call-site note that the collector is lock-free when single-threaded is stale.

## Rejected

Per-thread collectors. The old comment attributes a false invalid signature at block 164676 to that split. Packing the index as `(base << 16) | sub` is also rejected: that expression is not in the crate. `ecdsa_sub_counters` is allocated and copied onto the check context. Nothing in `src` reads those atomics. They are not the ordering mechanism, and this pass does not delete them.

## Falsify

A batch result keyed by slot order, or by a shifted sub-counter, that still matches script order under parallel script verification. Or a read of `ecdsa_sub_counters` that actually builds the index.

## Anchors

`EcdsaSignatureCollector::collect_with_index`, `EcdsaSoAStorage`, `new_with_capacity_mode` in `src/ecdsa_batch.rs`. `ecdsa_index_base` in `src/block/connect.rs` and `src/checkqueue.rs`.
