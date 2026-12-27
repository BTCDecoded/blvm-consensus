# p2pkh-two-push-gate

Status: current
Symbols: `parse_p2pkh_script_sig`

## Choice

The block P2PKH fast path runs only when `parse_p2pkh_script_sig` returns `Some`. Any other `scriptSig` stays on the interpreter path.

## Because

The parser accepts exactly two data pushes that consume the whole `scriptSig`: the signature, then the pubkey. A third push, a short script, `OP_0`, or a numeric opcode makes it return `None`. `parse_one_data_push` rejects `OP_0` and numerics.

The connect check is the condition of the fast-path branch. A `None` does not return false from that branch. The input continues to the later arms and the interpreter. A script such as `OP_0`, then a signature, then a pubkey, is not this template, and the interpreter is what accepts or rejects it.

## Rejected

Returning invalid from the fast path when the scriptPubKey is the 25-byte P2PKH template but the `scriptSig` is not exactly two data pushes.

## Falsify

A `scriptSig` for which `parse_p2pkh_script_sig` returns `None` and this arm still verifies it, or a `Some` that falls through to the interpreter.

## Anchors

The P2PKH branch in `src/block/connect.rs`. `parse_p2pkh_script_sig` in `src/script/mod.rs`.
