# Decisions

| Slug | Choice | Symbols |
|------|--------|---------|
| batch-sig-order | Batch results stay in script order | `connect_block` collectors, `ecdsa_index_base + input_idx` |
| spec-witness-authoring | A witness states the formula inline | `spec_witnesses` |
| nested-p2wpkh-miss | Nested P2WPKH is claimed only for a 22-byte v0 redeem | `try_verify_p2wpkh_in_p2sh_fast_path` |
| p2sh-multisig-witness-gate | The multisig fast path does not run on a non-null witness | `witness_blocks_legacy` |
| bip30-repeat-removal | A BIP30 repeat removes every old output of that txid | `take_outputs_for_txid` |
| apply-inserts-every-output | Apply inserts every output, including `OP_RETURN` and long scripts | `apply_transaction` |
| ibd-serial-script-checks | Script checks stay on the caller unless IBD collect is opted in | `use_serial_path` |
| undo-from-base-view | A spent coin missing from the base view is an error | `undo_log_from_overlay` |
| assume-valid-skip | Script skip needs every assume-valid gate, not height alone | `assume_valid_skips_signatures` |
| legacy-empty-witness-rows | An empty witness matrix expands to one empty stack per input | `witness_row_fallback` |
| invalid-keeps-utxo | An invalid block returns the same UTXO set | `invalid_block_result` |
| p2pkh-two-push-gate | The P2PKH fast path requires exactly two data pushes | `parse_p2pkh_script_sig` |
| difficulty-ancestor-bits | Bits are checked only when an ancestor callback is set | `difficulty_ancestor` |
| ibd-nested-p2wpkh-arm | The IBD nested arm requires a 23-byte P2WPKH redeem | nested P2WPKH branch in connect |
| p2wpkh-skips-legacy-sighash | Native P2WPKH does not use the legacy sighash table | native P2WPKH IBD arm |
| block-script-flags-not-paper | The block mask replaces on exception; it is not the per-tx paper function | `get_block_script_verify_flags_core` |
| legacy-sighash-slot-fill | One-input precompute is empty; a mixed tx still fills eligible slots | `try_batch_precompute_sighashes_ibd` |
| serial-txid-hash | Transaction ids are hashed on the calling thread | `compute_block_tx_ids_into` |
| spec-txid-map | The spec-lock txid function maps `calculate_tx_id` directly | `compute_block_tx_ids_spec` |
| sighash-undefined-is-all | Any sighash base other than NONE or SINGLE signs all outputs | `SighashType::is_all` |
| sighash-midstate-cap | The midstate cache defaults to 4,096 entries per thread | `DEFAULT_SIGHASH_MIDSTATE_CACHE_SIZE` |
| sighash-final-cache-cap | The final sighash cache defaults to 4,096 entries per thread | `DEFAULT_SIGHASH_CACHE_SIZE` |
| sighash-script-code-slices | A provided script code allows empty prevout slices | `calculate_transaction_sighash_with_script_code` |
| retarget-period-timespan | Retarget divides by the full period, not the measured interval count | `retarget_bits` |
| min-difficulty-walk | A min-difficulty block is not the inherited difficulty | `required_bits` |
| compact-mantissa-23 | Compact targets use a 23-bit mantissa; the sign bit is not work | `expand_target` |
| retarget-zero-target | A zero retarget result is `Ok(0)`, not an error | `retarget_bits` |
| buried-strict-two-weeks | Buried means strictly more than two weeks of proof-equivalent time | `buried_past_two_weeks` |
| div-u64-zero-is-max | Dividing by zero returns the all-ones `U256` | `U256::div_u64` |
| retarget-product-wraps | The retarget product keeps only the low 256 bits | `U256::wrapping_mul_u64` |
| chainwork-div-carry | Chainwork division saves bit 255 before the shift | `U256::div` |
| compress-zero-exponent | A zero target compresses to `0x1d000000` | `compress_target` |
| difficulty-display-floor | Displayed difficulty is at least 1 | `difficulty_from_bits` |
| regtest-no-retarget | Regtest returns the parent bits on a difficulty boundary | `pow_params` |
| signet-pow-limit | Signet’s proof-of-work ceiling is `0x1e0377ae` | `pow_params` |
| taproot-unknown-height | An unknown height still runs Taproot verification | `taproot_active_at_height` |
| hashstone-enables-hashcover | Hashstone turns on P2MR and leaf 0xc2; it does not set CHECKSHRINCS | `hashstone_script_flags` |
| regtest-genesis-witness | Regtest SegWit, BIP147, and Taproot are active at height 0 | `ForkActivationTable` |
| hashcover-regtest-height-one | Regtest Hashcover starts at height 1; other networks stay disabled | `default_hashcover_activation` |
| hashstone-panic-default-off | Hashstone, PANIC, and Delving P2MR start disabled | `default_hashstone_activation` |
| strict-connect-context | The strict constructor always sets the chain-dependent checks | `BlockValidationContext::strict` |
| bip30-lookup | With no index, BIP30 also probes the UTXO lookup | `check_bip30_ref` |
