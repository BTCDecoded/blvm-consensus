# strict-connect-context

Status: current
Symbols: `BlockValidationContext::strict`; `StrictConnectInputs`

## Choice

Callers outside the node build their context with `BlockValidationContext::strict`. It always sets `time_context`, `difficulty_ancestor`, and `sequence_prev_mtp`, and returns an error when a required input is unusable.

## Because

The older constructors leave those three fields `None`. Without `time_context`, connect skips the median-time and future-time checks. Without `difficulty_ancestor`, it skips the required-bits and BIP94 checks. Without `sequence_prev_mtp`, it rejects a valid block that has a time-based relative lock. The node fills the fields in by hand. An outside caller has no signal that it must.

`StrictConnectInputs` has no `Default`, so each optional field is stated. The constructor refuses a zero `network_time`, and above height 0 a zero `median_time_past` or a missing parent in `difficulty_ancestor`. It refuses a missing `bip54_boundary` wherever `check_bip54_timewarp` would fail without one. The context is built with every field named, so a new field stops compilation until this constructor handles it.

Connect still leaves the parent hash check to the caller through `validate_prev_block_hash`.

## Rejected

Making the older constructors strict, or making connect reject an absent field. Tests and existing callers rely on that behavior, which `difficulty-ancestor-bits` records. Also rejected: filling the context with struct update syntax, which would give a new field a silent default.

## Falsify

A context from `strict` with any of the three fields `None`, an `Ok` for a refused input, or a change in what the older constructors return.

## Anchors

`BlockValidationContext::strict` and `StrictConnectInputs` in `src/block/mod.rs`. Tests in `tests/strict_connect_context.rs`.
