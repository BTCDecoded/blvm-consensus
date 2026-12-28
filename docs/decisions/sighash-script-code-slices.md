# sighash-script-code-slices

Status: current
Symbols: `calculate_transaction_sighash_with_script_code`; `calculate_transaction_sighash_single_input`

## Choice

When `script_code` is `Some`, legacy sighash does not require `prevout_values` or `prevout_script_pubkeys` to have one entry per input.

## Because

The length check runs only when `script_code` is `None`. The preimage writes that script on the signing input and an empty script on every other input. It does not read prevout amounts. `build_preimage_2in1out_sighash_all` names the value slice `_prevout_values`. The general builder indexes `prevout_script_pubkeys` only in the `None` arm.

The production `calculate_transaction_sighash_single_input` passes `&[]` and `&[]` with `Some(script_for_signing)`. Without the skip, that call would return `InvalidPrevoutsCount` before hashing. Callers would have to allocate a script reference and a value for every input, including the ones whose script is empty in the preimage.

## Rejected

Checking the slice lengths on every call, including when `script_code` is `Some`. Also rejected: reading `prevout_values[input_index]` into the legacy preimage. Those amounts are not part of the legacy digest.

## Falsify

A length error when `script_code` is `Some`, or a preimage path that indexes `prevout_script_pubkeys` while `script_code` is `Some`.

## Anchors

The length check in `calculate_transaction_sighash_with_script_code` in `src/transaction_hash.rs`. The empty-slice call in `calculate_transaction_sighash_single_input` in the same file.
