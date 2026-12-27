# ibd-nested-p2wpkh-arm

Status: current
Symbols: `p2wpkh_ibd_arm_enabled`; nested P2WPKH branch in connect

## Choice

The IBD nested-P2WPKH arm runs only for a 23-byte `scriptSig` of the form push-22, `OP_0`, `PUSH_20`, and a 20-byte program, with a witness of length 2. Anything else falls through.

## Because

P2WSH-in-P2SH also uses a witness of length 2. This arm does not treat that length as the claim. The `scriptSig` must be exactly 23 bytes: byte 0 is 22, byte 1 is `OP_0`, byte 2 is `PUSH_20`. The witness must be non-empty and have length 2. Only then does the arm call `verify_p2wpkh_in_p2sh_inline_ref` and return.

The scriptPubKey must be the 23-byte P2SH template, SegWit must be active, and `SCRIPT_VERIFY_P2SH` must be set. `BLVM_P2WPKH_IBD_ARM=0` turns the arm off. A miss does not return false from this branch.

## Rejected

Claiming every P2SH input whose witness has length 2, or returning invalid when the `scriptSig` is not that 23-byte program. The full script path still has to see a nested P2WSH spend.

## Falsify

A `scriptSig` that is not those 23 bytes, or a witness whose length is not 2, and this arm still calls `verify_p2wpkh_in_p2sh_inline_ref`.

## Anchors

The nested P2WPKH branch and `p2wpkh_ibd_arm_enabled` in `src/block/connect.rs`.
