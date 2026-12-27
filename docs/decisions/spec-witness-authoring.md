# spec-witness-authoring

Status: current
Symbols: `spec_witnesses`; `_verify_f_*` witness functions

## Choice

A witness states the formula inline. It does not call the production function.

## Because

Piecewise shifts use `match` with a literal right-hand side. Loops, iterators, and calls on types outside the translator whitelist do not translate. The module is `pub(crate)` with no `cfg` in `lib.rs`, so it compiles into the library. Its only `crate::` import is `constants`. No call site uses `spec_witnesses::`.

Two doc comments in `economic.rs` name `_verify_f_total_supply_non_neg` and `_verify_f_issued_supply_below_cap`. The translator limits are the authoring rules in the module header. This record is not a line audit of every witness body.

## Rejected

Calling the production function from the witness. Variable-RHS shifts. Treating the module as compiled out of release builds. Reconstructing the other proof tracks inside this crate.

## Falsify

A `spec_witnesses::` call from production code, a `cfg` that drops the module from the library build, or a witness body that the translator accepts while it calls a non-whitelisted function or uses a variable shift.

## Anchors

`src/spec_witnesses.rs` module header. `pub(crate) mod spec_witnesses` in `src/lib.rs`. Doc comments in `src/economic.rs`.
