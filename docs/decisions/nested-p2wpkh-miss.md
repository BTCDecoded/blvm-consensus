# nested-p2wpkh-miss

Status: current
Symbols: `try_verify_p2wpkh_in_p2sh_fast_path`

## Choice

This fast path returns `None` unless the only `scriptSig` push is a 22-byte v0 program (`OP_0`, then `PUSH_20_BYTES`). Witness length 2 is not that claim.

## Because

P2WSH-in-P2SH also uses a witness of length 2. `None` means the caller keeps going and runs the full P2SH and witness path. `Ok(false)` means this template matched and the spend failed.

`single_data_push` requires the push to be the whole `scriptSig`. After the 22-byte shape matches, a non-canonical encoding of that push returns `Some(Ok(false))`. That is a real failure, not a miss.

## Rejected

Treating `witness.len() == 2` as nested P2WPKH and returning `Ok(false)` when the redeem is not the 22-byte program. The test `nested_p2wsh_not_claimed_as_p2wpkh_in_p2sh` records that miss: mainnet height 497110, transaction 330, returned `Ok(false)` instead of `None`.

## Falsify

A redeem that is not a 22-byte v0 program and is still verified here, or a canonical 22-byte nested P2WPKH that returns `None`.

## Anchors

`try_verify_p2wpkh_in_p2sh_fast_path`, `single_data_push`, and `redeem_push_is_canonical` in `src/script/mod.rs`. Test `nested_p2wsh_not_claimed_as_p2wpkh_in_p2sh` in the same file.
