# p2sh-multisig-witness-gate

Status: current
Symbols: `witness_blocks_legacy`; `try_verify_p2sh_multisig_fast_path`

## Choice

The P2SH-multisig fast path runs only when `SCRIPT_VERIFY_WITNESS` is clear, or the witness stack is null.

## Because

`try_verify_p2sh_multisig_fast_path` does not take a witness. A template match returns `Some`, and the caller returns that result immediately. A non-empty witness on a spend that is not a witness program is rejected later: `accepts_witness` is false and the function returns `Ok(false)`.

If the fast path returned first, a multisig-shaped redeem plus a witness would succeed before that reject.

## Rejected

Calling the fast path whenever the redeem matches, and treating `None` as the only way to miss. The fast path cannot see the witness, so a later reject does not run after `Some`.

## Falsify

The fast path returns `None` for every non-null witness, or it rejects that witness itself before returning `Some(Ok(true))`.

## Anchors

`witness_blocks_legacy` and the `accepts_witness` check in `src/script/mod.rs`. `try_verify_p2sh_multisig_fast_path` in the same file.
