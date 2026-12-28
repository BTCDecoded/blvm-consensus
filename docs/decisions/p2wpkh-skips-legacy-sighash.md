# p2wpkh-skips-legacy-sighash

Status: current
Symbols: native P2WPKH IBD arm; `try_batch_precompute_sighashes_ibd`

## Choice

The native P2WPKH IBD arm does not read the legacy P2PKH sighash table. It passes `None` as the precomputed sighash.

## Because

`try_batch_precompute_sighashes_ibd` fills slots for plain P2PKH `SIGHASH_ALL` (byte `0x01` or legacy `0x00`). That hash is the legacy digest. P2WPKH verifies a BIP143 digest. The arm still passes `ctx.bip143` into `verify_p2wpkh_inline_ref`, and it sets the separate precomputed-sighash argument to `None`.

The two tables share an input index. A later edit can pass the legacy slot into the BIP143 verifier because the index matches. The sighash does not.

## Rejected

Using `precomputed_sighashes[ecdsa_index_base + input_idx]` as the P2WPKH sighash. A legacy digest would accept an invalid witness signature or reject a valid one.

## Falsify

The native arm passing a `Some` taken from `try_batch_precompute_sighashes_ibd` into `verify_p2wpkh_inline_ref`.

## Anchors

The native P2WPKH branch in `src/block/connect.rs`, where `pre_sighash` is `None`. `try_batch_precompute_sighashes_ibd` in the same file.
