# strict-connect-context

Status: current
Symbols: `BlockValidationContext::strict`; `StrictConnectInputs`; `ConsensusError::ContextUnavailable`

## Choice

Callers outside the node build their context with `BlockValidationContext::strict`. It always sets `time_context`, `difficulty_ancestor`, and `sequence_prev_mtp`, and returns an error when a required input is unusable. With that context, a lookup that returns `None` during connect is `Err(ConsensusError::ContextUnavailable)`.

## Because

The older constructors leave those three fields `None`. Without `time_context`, connect skips the median-time and future-time checks. Without `difficulty_ancestor`, it skips the required-bits and BIP94 checks. Without `sequence_prev_mtp`, it rejects a valid block that has a time-based relative lock. The node fills the fields in by hand. An outside caller has no signal that it must.

`StrictConnectInputs` has no `Default`, so each optional field is stated. The constructor refuses a zero `network_time`, and above height 0 a zero `median_time_past` or a missing parent in `difficulty_ancestor`. It refuses a missing `bip54_boundary` wherever `check_bip54_timewarp` would fail without one. The context is built with every field named, so a new field stops compilation until this constructor handles it.

A lookup that has no answer is a local failure. The header may be missing from storage or the read may have failed, and neither shows that the block breaks a rule. So a strict context reports it as its own error variant in `connect_block` and every IBD variant. This covers the parent, the first block of a retarget period, each step of a min-difficulty walk, the BIP94 parent read, and the median time for a relative lock. The constructor uses the same variant for a missing parent. The caller leaves the block unmarked and may try again. Wrong bits and an unelapsed lock remain `ValidationResult::Invalid`.

Connect records the missed height where the lookup returns `None`. Contexts from the older constructors keep returning `ValidationResult::Invalid` with the earlier text, because the node matches on that text.

Connect still leaves the parent hash check to the caller through `validate_prev_block_hash`.

## Rejected

Making the older constructors strict, or making connect reject an absent field. Tests and existing callers rely on that behavior, which `difficulty-ancestor-bits` records. Also rejected: filling the context with struct update syntax, which would give a new field a silent default. Also rejected: recognizing a lookup miss by its message text, and changing the result for every context.

## Falsify

A context from `strict` with any of the three fields `None`, an `Ok` for a refused input, or a change in what the older constructors return. A lookup miss under `strict` that yields a verdict, a real rule failure under `strict` that yields `ContextUnavailable`, or a changed result or message for a miss under an older constructor.

## Anchors

`BlockValidationContext::strict` and `StrictConnectInputs` in `src/block/mod.rs`. `strict_lookups` in `connect_block_inner_ref` and `missing_mtp` in `enforce_relative_locks` in `src/block/connect.rs`. Tests in `tests/strict_connect_context.rs`.
