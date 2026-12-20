//! Official Hashcover (BIP 360 P2MR + `bip-checkshrincs` + SHRINCS v0.2.0) test vectors.
//!
//! Covers:
//! 1. All 41 official SHRINCS verifier vectors (`tests/test_data/hashcover/shrincs_vectors.json`)
//! 2. All 104 official P2MR + `OP_CHECKSHRINCS*` script asset vectors (`tests/test_data/hashcover/pq_script_assets.json`)
//! 3. Relay/discourage flag semantics (`SCRIPT_VERIFY_DISCOURAGE_UPGRADABLE_PUBKEYTYPE`,
//!    `SCRIPT_VERIFY_DISCOURAGE_UPGRADABLE_TAPROOT_VERSION`, `SCRIPT_VERIFY_DISCOURAGE_UPGRADABLE_WITNESS_PROGRAM`)
//! 4. Block script flag activation gating (`ForkActivationTable::with_hashcover_activation`)
//! 5. Witness v2 P2MR sigop cost == 0

use blvm_consensus::activation::{ForkActivationTable, IsForkActive};
use blvm_consensus::block::{get_block_script_verify_flags_core, hashcover_script_flags};
use blvm_consensus::opcodes::{OP_1, PUSH_32_BYTES};
use blvm_consensus::script::flags::*;
use blvm_consensus::script::verify_script_with_context_full;
use blvm_consensus::serialization::transaction::deserialize_transaction;
use blvm_consensus::serialization::varint::decode_varint;
use blvm_consensus::shrincs;
use blvm_consensus::sigop::get_transaction_sigop_cost;
use blvm_consensus::taproot::{
    P2MR_SCRIPT_PREFIX, TAPROOT_ANNEX_TAG, TAPROOT_LEAF_MASK, TAPROOT_LEAF_VERSION_TAPSCRIPT,
};
use blvm_consensus::types::{
    ByteString, Network, OutPoint, Transaction, TransactionInput, TransactionOutput, UTXO, UtxoSet,
};
use serde::Deserialize;
use std::sync::Arc;

#[derive(Deserialize)]
struct ShrincsVector {
    pubkey: String,
    msg: String,
    ctx: String,
    sig: String,
    valid: bool,
    comment: String,
}

#[test]
fn official_shrincs_vectors_all_41() {
    let raw = include_str!("test_data/hashcover/shrincs_vectors.json");
    let vectors: Vec<ShrincsVector> =
        serde_json::from_str(raw).expect("parse shrincs_vectors.json");
    assert_eq!(vectors.len(), 41, "expected 41 SHRINCS test vectors");

    for (idx, v) in vectors.iter().enumerate() {
        let pk_bytes = hex::decode(&v.pubkey).expect("decode pubkey hex");
        let msg = hex::decode(&v.msg).expect("decode msg hex");
        let ctx = hex::decode(&v.ctx).expect("decode ctx hex");
        let sig = hex::decode(&v.sig).expect("decode sig hex");

        let actual = if pk_bytes.len() == 48 {
            let mut pk = [0u8; 48];
            pk.copy_from_slice(&pk_bytes);
            shrincs::verify(&msg, &sig, &ctx, &pk)
        } else {
            false
        };
        assert_eq!(
            actual, v.valid,
            "SHRINCS vector #{idx} failed ({}): expected {}, got {}",
            v.comment, v.valid, actual
        );
        // Cached verifier must return the exact same verdict on cold and warm lookups.
        let cached_cold = shrincs::verify_cached(&msg, &sig, &ctx, &pk_bytes);
        let cached_warm = shrincs::verify_cached(&msg, &sig, &ctx, &pk_bytes);
        assert_eq!(
            cached_cold, v.valid,
            "cached cold mismatch on vector #{idx}"
        );
        assert_eq!(
            cached_warm, v.valid,
            "cached warm mismatch on vector #{idx}"
        );
    }
}

#[derive(Deserialize)]
struct WitnessInput {
    #[serde(rename = "scriptSig")]
    script_sig: String,
    witness: Vec<String>,
}

#[derive(Deserialize)]
struct PqScriptAsset {
    tx: String,
    prevouts: Vec<String>,
    index: usize,
    flags: String,
    comment: String,
    success: Option<WitnessInput>,
    failure: Option<WitnessInput>,
}

fn parse_core_script_flags(flags_str: &str) -> u32 {
    let mut mask = 0u32;
    for tok in flags_str
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        mask |= match tok {
            "P2SH" => SCRIPT_VERIFY_P2SH,
            "STRICTENC" => SCRIPT_VERIFY_STRICTENC,
            "DERSIG" => SCRIPT_VERIFY_DERSIG,
            "LOW_S" => SCRIPT_VERIFY_LOW_S,
            "NULLDUMMY" => SCRIPT_VERIFY_NULLDUMMY,
            "SIGPUSHONLY" => SCRIPT_VERIFY_SIGPUSHONLY,
            "MINIMALDATA" => SCRIPT_VERIFY_MINIMALDATA,
            "DISCOURAGE_UPGRADABLE_NOPS" => SCRIPT_VERIFY_DISCOURAGE_UPGRADABLE_NOPS,
            "CLEANSTACK" => SCRIPT_VERIFY_CLEANSTACK,
            "CHECKLOCKTIMEVERIFY" => SCRIPT_VERIFY_CHECKLOCKTIMEVERIFY,
            "CHECKSEQUENCEVERIFY" => SCRIPT_VERIFY_CHECKSEQUENCEVERIFY,
            "WITNESS" => SCRIPT_VERIFY_WITNESS,
            "DISCOURAGE_UPGRADABLE_WITNESS_PROGRAM" => {
                SCRIPT_VERIFY_DISCOURAGE_UPGRADABLE_WITNESS_PROGRAM
            }
            "MINIMALIF" => SCRIPT_VERIFY_MINIMALIF,
            "NULLFAIL" => SCRIPT_VERIFY_NULLFAIL,
            "WITNESS_PUBKEYTYPE" => SCRIPT_VERIFY_WITNESS_PUBKEYTYPE,
            "CONST_SCRIPTCODE" => SCRIPT_VERIFY_CONST_SCRIPTCODE,
            "TAPROOT" => SCRIPT_VERIFY_TAPROOT,
            "DISCOURAGE_UPGRADABLE_TAPROOT_VERSION" => {
                SCRIPT_VERIFY_DISCOURAGE_UPGRADABLE_TAPROOT_VERSION
            }
            "DISCOURAGE_OP_SUCCESS" => SCRIPT_VERIFY_DISCOURAGE_OP_SUCCESS,
            "DISCOURAGE_UPGRADABLE_PUBKEYTYPE" => SCRIPT_VERIFY_DISCOURAGE_UPGRADABLE_PUBKEYTYPE,
            "P2MR" => SCRIPT_VERIFY_P2MR,
            "CHECKSHRINCS" => SCRIPT_VERIFY_CHECKSHRINCS,
            other => panic!("unmapped Core script flag: {other}"),
        };
    }
    mask
}

fn decode_prevout(hex_str: &str) -> (i64, ByteString) {
    let bytes = hex::decode(hex_str).expect("decode prevout hex");
    assert!(bytes.len() >= 9, "prevout too short");
    let value = i64::from_le_bytes(bytes[0..8].try_into().unwrap());
    let (spk_len, varint_len) = decode_varint(&bytes[8..]).expect("decode prevout script len");
    let start = 8 + varint_len;
    let end = start + spk_len as usize;
    assert_eq!(end, bytes.len(), "prevout trailing bytes");
    (value, bytes[start..end].to_vec())
}

fn run_pq_asset(asset: &PqScriptAsset, input: &WitnessInput, extra_flags: u32) -> bool {
    let tx_bytes = hex::decode(&asset.tx).expect("decode tx hex");
    let mut tx = deserialize_transaction(&tx_bytes).expect("deserialize tx");

    let script_sig = hex::decode(&input.script_sig).expect("decode scriptSig hex");
    let witness: Vec<ByteString> = input
        .witness
        .iter()
        .map(|w| hex::decode(w).expect("decode witness item hex"))
        .collect();

    tx.inputs[asset.index].script_sig = script_sig.clone();

    let prevouts: Vec<(i64, ByteString)> =
        asset.prevouts.iter().map(|p| decode_prevout(p)).collect();
    let prevout_values: Vec<i64> = prevouts.iter().map(|(v, _)| *v).collect();
    let prevout_spks: Vec<&[u8]> = prevouts.iter().map(|(_, s)| s.as_slice()).collect();
    let script_pubkey = &prevouts[asset.index].1;

    let flags = parse_core_script_flags(&asset.flags) | extra_flags;

    let result = verify_script_with_context_full(
        &script_sig,
        script_pubkey,
        Some(&witness),
        flags,
        &tx,
        asset.index,
        &prevout_values,
        &prevout_spks,
        Some(1_000_000),
        None,
        Network::Regtest,
        blvm_consensus::script::SigVersion::Base,
        #[cfg(feature = "production")]
        None,
        None,
        #[cfg(feature = "production")]
        None,
        #[cfg(feature = "production")]
        None,
        #[cfg(feature = "production")]
        None,
        #[cfg(all(feature = "production", feature = "blvm-secp256k1"))]
        None,
    );

    matches!(result, Ok(true))
}

#[test]
fn official_pq_script_assets_all_104() {
    let raw = include_str!("test_data/hashcover/pq_script_assets.json");
    let assets: Vec<PqScriptAsset> =
        serde_json::from_str(raw).expect("parse pq_script_assets.json");
    assert_eq!(assets.len(), 104, "expected 104 PQ script asset vectors");

    for (idx, asset) in assets.iter().enumerate() {
        if let Some(ref s) = asset.success {
            let ok = run_pq_asset(asset, s, 0);
            assert!(
                ok,
                "pq_script_assets #{idx} expected SUCCESS but failed: {} (flags={})",
                asset.comment, asset.flags
            );
        }
        if let Some(ref f) = asset.failure {
            let ok = run_pq_asset(asset, f, 0);
            assert!(
                !ok,
                "pq_script_assets #{idx} expected FAILURE but succeeded: {} (flags={})",
                asset.comment, asset.flags
            );
        }
    }

    // Explicit relay/discourage policy checks on upgradable vectors:
    // #3: p2mr/future leaf version 0xc2 must fail under DISCOURAGE_UPGRADABLE_TAPROOT_VERSION
    assert!(
        !run_pq_asset(
            &assets[3],
            assets[3].success.as_ref().unwrap(),
            SCRIPT_VERIFY_DISCOURAGE_UPGRADABLE_TAPROOT_VERSION
        ),
        "p2mr leaf 0xc2 must be discouraged under DISCOURAGE_UPGRADABLE_TAPROOT_VERSION"
    );
    // #42: unknown 49-byte key must fail under DISCOURAGE_UPGRADABLE_PUBKEYTYPE
    assert!(
        !run_pq_asset(
            &assets[42],
            assets[42].success.as_ref().unwrap(),
            SCRIPT_VERIFY_DISCOURAGE_UPGRADABLE_PUBKEYTYPE
        ),
        "unknown SHRINCS key type must be discouraged under DISCOURAGE_UPGRADABLE_PUBKEYTYPE"
    );
    // #0: P2MR spend without SCRIPT_VERIFY_P2MR is an upgradable v2 witness program:
    // succeeds without DISCOURAGE_UPGRADABLE_WITNESS_PROGRAM, fails with it.
    let mut pre_activation = PqScriptAsset {
        tx: assets[0].tx.clone(),
        prevouts: assets[0].prevouts.clone(),
        index: assets[0].index,
        flags: "P2SH,DERSIG,CHECKLOCKTIMEVERIFY,CHECKSEQUENCEVERIFY,WITNESS,NULLDUMMY,TAPROOT"
            .to_string(),
        comment: "pre-activation p2mr".to_string(),
        success: None,
        failure: None,
    };
    let v0_input = assets[0].success.as_ref().unwrap();
    assert!(
        run_pq_asset(&pre_activation, v0_input, 0),
        "pre-activation P2MR output must remain anyone-can-spend without DISCOURAGE_UPGRADABLE_WITNESS_PROGRAM"
    );
    assert!(
        !run_pq_asset(
            &pre_activation,
            v0_input,
            SCRIPT_VERIFY_DISCOURAGE_UPGRADABLE_WITNESS_PROGRAM
        ),
        "pre-activation P2MR output must be rejected under DISCOURAGE_UPGRADABLE_WITNESS_PROGRAM"
    );
    pre_activation.flags = assets[0].flags.clone();
}

#[test]
fn hashcover_activation_gating_network_defaults() {
    for net in [
        Network::Mainnet,
        Network::Testnet,
        Network::Testnet4,
        Network::Signet,
    ] {
        let table = ForkActivationTable::from_network(net);
        assert_eq!(table.hashcover, u64::MAX, "default disabled on {net:?}");
        assert!(!table.is_hashcover_active(0));
        assert!(!table.is_hashcover_active(10_000_000));
        assert_eq!(hashcover_script_flags(10_000_000, &table), 0);
        let zero_hash = [0u8; 32];
        let block_flags = get_block_script_verify_flags_core(&zero_hash, 1_000_000, &table, net);
        assert_eq!(block_flags & SCRIPT_VERIFY_P2MR, 0);
        assert_eq!(block_flags & SCRIPT_VERIFY_CHECKSHRINCS, 0);
    }

    // Regtest defaults active from height 1 (matching bitcoin-hashcover/bitcoin).
    let zero_hash = [0u8; 32];
    let regtest_default = ForkActivationTable::from_network(Network::Regtest);
    assert_eq!(regtest_default.hashcover, 1);
    assert!(!regtest_default.is_hashcover_active(0));
    assert!(regtest_default.is_hashcover_active(1));
    assert_eq!(hashcover_script_flags(0, &regtest_default), 0);
    assert_eq!(
        hashcover_script_flags(1, &regtest_default),
        SCRIPT_VERIFY_P2MR | SCRIPT_VERIFY_CHECKSHRINCS
    );

    // Explicit disable on Regtest via `with_hashcover_activation(None)`.
    let regtest_disabled =
        ForkActivationTable::from_network(Network::Regtest).with_hashcover_activation(None);
    assert_eq!(regtest_disabled.hashcover, u64::MAX);
    assert!(!regtest_disabled.is_hashcover_active(1));

    // Explicit activation at height 500
    let active =
        ForkActivationTable::from_network(Network::Regtest).with_hashcover_activation(Some(500));
    assert!(!active.is_hashcover_active(499));
    assert!(active.is_hashcover_active(500));
    assert_eq!(hashcover_script_flags(499, &active), 0);
    assert_eq!(
        hashcover_script_flags(500, &active),
        SCRIPT_VERIFY_P2MR | SCRIPT_VERIFY_CHECKSHRINCS
    );
    let flags_499 = get_block_script_verify_flags_core(&zero_hash, 499, &active, Network::Regtest);
    let flags_500 = get_block_script_verify_flags_core(&zero_hash, 500, &active, Network::Regtest);
    assert_eq!(
        flags_499 & (SCRIPT_VERIFY_P2MR | SCRIPT_VERIFY_CHECKSHRINCS),
        0
    );
    assert_eq!(
        flags_500 & (SCRIPT_VERIFY_P2MR | SCRIPT_VERIFY_CHECKSHRINCS),
        SCRIPT_VERIFY_P2MR | SCRIPT_VERIFY_CHECKSHRINCS
    );
}

#[test]
fn p2mr_witness_v2_contributes_zero_sigops() {
    let mut spk = vec![P2MR_SCRIPT_PREFIX, PUSH_32_BYTES];
    spk.extend_from_slice(&[0xab; 32]);

    let prevout = OutPoint {
        hash: [0x11; 32],
        index: 0,
    };
    let mut utxos = UtxoSet::default();
    utxos.insert(
        prevout,
        Arc::new(UTXO {
            value: 100_000,
            script_pubkey: spk.clone().into(),
            height: 1,
            is_coinbase: false,
        }),
    );

    let tx = Transaction {
        version: 2,
        inputs: vec![TransactionInput {
            prevout,
            script_sig: vec![],
            sequence: 0xffff_ffff,
        }]
        .into(),
        outputs: vec![TransactionOutput {
            value: 99_000,
            script_pubkey: spk,
        }]
        .into(),
        lock_time: 0,
    };
    let witnesses = vec![vec![OP_1], vec![0xc1]];
    let flags = SCRIPT_VERIFY_P2SH
        | SCRIPT_VERIFY_WITNESS
        | SCRIPT_VERIFY_TAPROOT
        | SCRIPT_VERIFY_P2MR
        | SCRIPT_VERIFY_CHECKSHRINCS;
    let cost =
        get_transaction_sigop_cost(&tx, &utxos, Some(&witnesses), flags).expect("sigop cost");
    assert_eq!(cost, 0, "P2MR witness v2 must contribute 0 sigops");
}

#[test]
fn connect_block_p2mr_shrincs_end_to_end() {
    use blvm_consensus::block::{BlockValidationContext, connect_block};
    use blvm_consensus::mining::{append_witness_commitment_from_nested, calculate_merkle_root};
    use blvm_consensus::pow::check_proof_of_work;
    use blvm_consensus::segwit::Witness;
    use blvm_consensus::types::{Block, BlockHeader, ValidationResult};

    let raw = include_str!("test_data/hashcover/pq_script_assets.json");
    let assets: Vec<PqScriptAsset> =
        serde_json::from_str(raw).expect("parse pq_script_assets.json");

    // Helper: build a valid Regtest block at `height` containing coinbase + `spend_tx`
    // with BIP141 witness commitment and valid Regtest PoW (`0x207fffff`).
    let build_block = |height: u64,
                       spend_tx: Transaction,
                       spend_witness: Witness|
     -> (Block, Vec<Vec<Witness>>) {
        // BIP34 coinbase height push (height 100 = 0x01 0x64) + padding so scriptSig >= 2 bytes
        let h_bytes = vec![0x01, height as u8, 0x00, 0x00];
        let mut coinbase = Transaction {
            version: 2,
            inputs: vec![TransactionInput {
                prevout: OutPoint {
                    hash: [0u8; 32],
                    index: 0xffff_ffff,
                },
                script_sig: h_bytes,
                sequence: 0xffff_ffff,
            }]
            .into(),
            outputs: vec![TransactionOutput {
                value: 50_0000_0000,
                script_pubkey: vec![OP_1],
            }]
            .into(),
            lock_time: 0,
        };
        let mut txs = vec![coinbase.clone(), spend_tx];
        let witnesses: Vec<Vec<Witness>> = vec![vec![vec![vec![0u8; 32]]], vec![spend_witness]];
        append_witness_commitment_from_nested(&mut coinbase, &mut txs, Some(&witnesses))
            .expect("append witness commitment");
        let mut block = Block {
            header: BlockHeader {
                version: 0x2000_0000,
                prev_block_hash: [0x11; 32],
                merkle_root: calculate_merkle_root(&txs).expect("merkle root"),
                timestamp: 1_700_000_000,
                bits: 0x207f_ffff,
                nonce: 0,
            },
            transactions: txs.into(),
        };
        while !check_proof_of_work(&block.header).unwrap_or(false) {
            block.header.nonce = block.header.nonce.wrapping_add(1);
        }
        (block, witnesses)
    };

    // Exercise both stateful (#14) and stateless 5,777-byte (#15) P2MR SHRINCS spends through connect_block.
    for vec_idx in [14usize, 15usize] {
        let asset = &assets[vec_idx];
        let success_in = asset.success.as_ref().expect("success input");
        let tx_bytes = hex::decode(&asset.tx).expect("decode tx");
        let mut tx = deserialize_transaction(&tx_bytes).expect("deserialize tx");
        tx.inputs[asset.index].script_sig = hex::decode(&success_in.script_sig).unwrap();
        let valid_wit: Witness = success_in
            .witness
            .iter()
            .map(|w| hex::decode(w).unwrap())
            .collect();

        let mut utxo_set = UtxoSet::default();
        for (i, prev_hex) in asset.prevouts.iter().enumerate() {
            let (value, spk) = decode_prevout(prev_hex);
            utxo_set.insert(
                tx.inputs[i].prevout,
                Arc::new(UTXO {
                    value,
                    script_pubkey: spk.into(),
                    height: 1,
                    is_coinbase: false,
                }),
            );
        }

        let height = 100u64;
        let ctx_active = BlockValidationContext::for_network(Network::Regtest)
            .with_hashcover_activation(Some(height));
        let ctx_inactive = BlockValidationContext::for_network(Network::Regtest)
            .with_hashcover_activation(Some(height + 1));

        // 1. Valid P2MR + SHRINCS spend confirms when Hashcover is active.
        let (valid_block, valid_wits) = build_block(height, tx.clone(), valid_wit.clone());
        let (res_ok, updated_utxos, _) = connect_block(
            &valid_block,
            &valid_wits,
            utxo_set.clone(),
            height,
            &ctx_active,
        )
        .expect("connect_block valid");
        assert!(
            matches!(res_ok, ValidationResult::Valid),
            "vector #{vec_idx} ({}) must confirm via connect_block when active, got {res_ok:?}",
            asset.comment
        );
        assert!(
            !updated_utxos.contains_key(&tx.inputs[asset.index].prevout),
            "spent P2MR prevout must be removed from UTXO set"
        );

        // 2. Bit-flipped SHRINCS signature is rejected when Hashcover is active.
        let mut bad_wit = valid_wit.clone();
        // First witness stack item is the SHRINCS signature; flip a byte inside its payload.
        bad_wit[0][10] ^= 0xff;
        let (bad_block, bad_wits) = build_block(height, tx.clone(), bad_wit);
        let (res_bad, _, _) =
            connect_block(&bad_block, &bad_wits, utxo_set.clone(), height, &ctx_active)
                .expect("connect_block invalid");
        assert!(
            matches!(res_bad, ValidationResult::Invalid(_)),
            "vector #{vec_idx} bit-flipped SHRINCS sig must be rejected when active, got {res_bad:?}"
        );

        // 3. Same bit-flipped block confirms when Hashcover is inactive (unencumbered witness v2).
        let (res_inactive, _, _) =
            connect_block(&bad_block, &bad_wits, utxo_set, height, &ctx_inactive)
                .expect("connect_block inactive");
        assert!(
            matches!(res_inactive, ValidationResult::Valid),
            "vector #{vec_idx} bit-flipped P2MR spend must confirm before activation, got {res_inactive:?}"
        );
    }
}

#[test]
fn official_s1_p2mr_spending_vectors_both_profiles() {
    use blvm_consensus::serialization::transaction::deserialize_transaction_with_witness;

    #[derive(Deserialize)]
    struct SpendingFile {
        #[serde(rename = "scriptPathSpending")]
        script_path_spending: Vec<SpendingGroup>,
        #[serde(rename = "invalidSpending")]
        invalid_spending: Vec<InvalidSpend>,
    }

    #[derive(Deserialize)]
    struct SpendingGroup {
        given: GroupGiven,
        #[serde(rename = "inputSpending")]
        input_spending: Vec<InputSpend>,
    }

    #[derive(Deserialize)]
    struct GroupGiven {
        #[serde(rename = "rawUnsignedTx")]
        raw_unsigned_tx: String,
        #[serde(rename = "utxosSpent")]
        utxos_spent: Vec<UtxoEntry>,
    }

    #[derive(Deserialize)]
    struct UtxoEntry {
        #[serde(rename = "scriptPubKey")]
        script_pubkey: String,
        #[serde(rename = "amountSats")]
        amount_sats: i64,
    }

    #[derive(Deserialize)]
    struct InputSpend {
        given: InputGiven,
        expected: InputExpected,
        comment: String,
    }

    #[derive(Deserialize)]
    struct InputGiven {
        #[serde(rename = "txinIndex")]
        txin_index: usize,
    }

    #[derive(Deserialize)]
    struct InputExpected {
        witness: Vec<String>,
    }

    #[derive(Deserialize)]
    struct InvalidSpend {
        id: String,
        given: InvalidGiven,
        comment: String,
    }

    #[derive(Deserialize)]
    struct InvalidGiven {
        #[serde(rename = "rawTx")]
        raw_tx: String,
        #[serde(rename = "utxoSpent")]
        utxo_spent: UtxoEntry,
    }

    let raw = include_str!("test_data/hashcover/p2mr_spending.json");
    let file: SpendingFile = serde_json::from_str(raw).expect("parse p2mr_spending.json");

    let consensus_flags = SCRIPT_VERIFY_P2SH
        | SCRIPT_VERIFY_DERSIG
        | SCRIPT_VERIFY_CHECKLOCKTIMEVERIFY
        | SCRIPT_VERIFY_CHECKSEQUENCEVERIFY
        | SCRIPT_VERIFY_WITNESS
        | SCRIPT_VERIFY_NULLDUMMY
        | SCRIPT_VERIFY_TAPROOT
        | SCRIPT_VERIFY_P2MR
        | SCRIPT_VERIFY_CHECKSHRINCS;

    let discourage_flags = consensus_flags
        | SCRIPT_VERIFY_DISCOURAGE_UPGRADABLE_WITNESS_PROGRAM
        | SCRIPT_VERIFY_DISCOURAGE_UPGRADABLE_TAPROOT_VERSION
        | SCRIPT_VERIFY_DISCOURAGE_UPGRADABLE_PUBKEYTYPE
        | SCRIPT_VERIFY_DISCOURAGE_OP_SUCCESS;

    let mut valid_checked = 0usize;
    let mut unknown_leaf_checked = 0usize;

    for (gi, group) in file.script_path_spending.iter().enumerate() {
        let tx_bytes = hex::decode(&group.given.raw_unsigned_tx).expect("decode unsigned tx");
        let tx = deserialize_transaction(&tx_bytes).expect("deserialize unsigned tx");
        let prevout_values: Vec<i64> = group
            .given
            .utxos_spent
            .iter()
            .map(|u| u.amount_sats)
            .collect();
        let prevout_spk_bufs: Vec<ByteString> = group
            .given
            .utxos_spent
            .iter()
            .map(|u| hex::decode(&u.script_pubkey).expect("decode spk"))
            .collect();
        let prevout_spks: Vec<&[u8]> = prevout_spk_bufs.iter().map(Vec::as_slice).collect();

        for inp in &group.input_spending {
            let idx = inp.given.txin_index;
            let witness: Vec<ByteString> = inp
                .expected
                .witness
                .iter()
                .map(|w| hex::decode(w).expect("decode witness item"))
                .collect();
            let cb_idx = if witness
                .last()
                .is_some_and(|w| w.first() == Some(&TAPROOT_ANNEX_TAG))
            {
                witness.len() - 2
            } else {
                witness.len() - 1
            };
            let leaf_version = witness[cb_idx][0] & TAPROOT_LEAF_MASK;
            let is_unknown_leaf = leaf_version != TAPROOT_LEAF_VERSION_TAPSCRIPT;

            let eval = |flags: u32| -> bool {
                matches!(
                    verify_script_with_context_full(
                        &tx.inputs[idx].script_sig,
                        prevout_spks[idx],
                        Some(&witness),
                        flags,
                        &tx,
                        idx,
                        &prevout_values,
                        &prevout_spks,
                        Some(1_000_000),
                        None,
                        Network::Regtest,
                        blvm_consensus::script::SigVersion::Base,
                        #[cfg(feature = "production")]
                        None,
                        None,
                        #[cfg(feature = "production")]
                        None,
                        #[cfg(feature = "production")]
                        None,
                        #[cfg(feature = "production")]
                        None,
                        #[cfg(all(feature = "production", feature = "blvm-secp256k1"))]
                        None,
                    ),
                    Ok(true)
                )
            };

            assert!(
                eval(consensus_flags),
                "S1 valid spend group {gi} txin {idx} failed under consensus flags ({})",
                inp.comment
            );
            let ok_discourage = eval(discourage_flags);
            if is_unknown_leaf {
                assert!(
                    !ok_discourage,
                    "S1 unknown-leaf spend group {gi} txin {idx} must fail under discourage flags ({})",
                    inp.comment
                );
                unknown_leaf_checked += 1;
            } else {
                assert!(
                    ok_discourage,
                    "S1 0xc0 spend group {gi} txin {idx} must pass under discourage flags ({})",
                    inp.comment
                );
            }
            valid_checked += 1;
        }
    }
    assert_eq!(valid_checked, 12, "expected 12 valid S1 spends");
    assert_eq!(unknown_leaf_checked, 2, "expected 2 unknown-leaf S1 spends");

    assert_eq!(
        file.invalid_spending.len(),
        11,
        "expected 11 invalid S1 spends"
    );
    for inv in &file.invalid_spending {
        let tx_bytes = hex::decode(&inv.given.raw_tx).expect("decode invalid rawTx");
        let (tx, witnesses, consumed) =
            deserialize_transaction_with_witness(&tx_bytes).expect("deserialize invalid tx");
        assert_eq!(consumed, tx_bytes.len());
        let spk = hex::decode(&inv.given.utxo_spent.script_pubkey).expect("decode spk");
        let prevout_values = [inv.given.utxo_spent.amount_sats];
        let prevout_spks = [spk.as_slice()];
        let witness = witnesses.first();

        for (label, flags) in [
            ("consensus", consensus_flags),
            ("discourage", discourage_flags),
        ] {
            let ok = matches!(
                verify_script_with_context_full(
                    &tx.inputs[0].script_sig,
                    &spk,
                    witness,
                    flags,
                    &tx,
                    0,
                    &prevout_values,
                    &prevout_spks,
                    Some(1_000_000),
                    None,
                    Network::Regtest,
                    blvm_consensus::script::SigVersion::Base,
                    #[cfg(feature = "production")]
                    None,
                    None,
                    #[cfg(feature = "production")]
                    None,
                    #[cfg(feature = "production")]
                    None,
                    #[cfg(feature = "production")]
                    None,
                    #[cfg(all(feature = "production", feature = "blvm-secp256k1"))]
                    None,
                ),
                Ok(true)
            );
            assert!(
                !ok,
                "S1 invalid spend {} must fail under {label} flags ({})",
                inv.id, inv.comment
            );
        }
    }
}

#[test]
fn official_s1_p2mr_construction_merkle_roots() {
    use blvm_consensus::taproot::parse_p2mr_script_path_witness;

    fn collect_leaves(node: &serde_json::Value, out: &mut Vec<(usize, Vec<u8>)>) {
        if let Some(arr) = node.as_array() {
            for item in arr {
                collect_leaves(item, out);
            }
        } else if let Some(obj) = node.as_object() {
            if let (Some(id), Some(script_hex)) = (
                obj.get("id").and_then(|v| v.as_u64()),
                obj.get("script").and_then(|v| v.as_str()),
            ) {
                out.push((
                    id as usize,
                    hex::decode(script_hex).expect("leaf script hex"),
                ));
            }
        }
    }

    let mut total_leaves_verified = 0usize;
    for (name, raw) in [
        (
            "p2mr_construction.json",
            include_str!("test_data/hashcover/p2mr_construction.json"),
        ),
        (
            "p2mr_pqc_construction.json",
            include_str!("test_data/hashcover/p2mr_pqc_construction.json"),
        ),
    ] {
        let doc: serde_json::Value = serde_json::from_str(raw).expect("parse construction json");
        let vectors = doc["test_vectors"].as_array().expect("test_vectors array");
        for v in vectors {
            let expected = &v["expected"];
            if expected.get("error").is_some() {
                continue;
            }
            let spk =
                hex::decode(expected["scriptPubKey"].as_str().expect("spk")).expect("spk hex");
            assert!(
                blvm_consensus::witness::is_p2mr_witness_program(&spk),
                "{name}: {} must be a valid witness v2 P2MR scriptPubKey",
                v["id"]
            );
            let mut merkle_root = [0u8; 32];
            merkle_root.copy_from_slice(&spk[2..34]);

            let mut leaves = Vec::new();
            collect_leaves(&v["given"]["scriptTree"], &mut leaves);
            let cbs = expected["scriptPathControlBlocks"]
                .as_array()
                .expect("scriptPathControlBlocks");
            assert_eq!(leaves.len(), cbs.len(), "{name}: {}", v["id"]);

            for (leaf_id, script) in leaves {
                let cb = hex::decode(cbs[leaf_id].as_str().expect("cb hex")).expect("cb bytes");
                let witness_body = vec![script, cb];
                let parsed = parse_p2mr_script_path_witness(&witness_body, &merkle_root)
                    .expect("parse_p2mr_script_path_witness");
                assert!(
                    parsed.is_some(),
                    "{name}: {} leaf {leaf_id} failed Merkle proof verification",
                    v["id"]
                );
                total_leaves_verified += 1;
            }
        }
    }
    assert!(
        total_leaves_verified >= 15,
        "expected >= 15 S1 construction leaves verified, got {total_leaves_verified}"
    );
}

#[test]
fn shrincs_depth_boundary_s2_vs_s2_0_2_0() {
    // Documents F-001 (S2 e31cdfe 32-bit FXMSS index max 4615 vs S2-0.2.0 7bfbd44 64-bit max 4619).
    // BLVM implements S2-0.2.0 (matching R1, R2, R3):
    //   D = 255 - indicator, index_bytes = ceil(min(D, 64) / 8)
    //   S = 1 + 16 + index_bytes + 2 + 512 + 16 * D
    let expected = [
        (255u8, 5777usize), // stateless
        (254u8, 548usize),  // D=1, index_bytes=1
        (247u8, 660usize),  // D=8, index_bytes=1
        (246u8, 677usize),  // D=9, index_bytes=2
        (223u8, 1047usize), // D=32, index_bytes=4 (last identical depth with S2 32-bit)
        (222u8, 1064usize), // D=33, index_bytes=5 (S2 32-bit would give 1063!)
        (191u8, 1563usize), // D=64, index_bytes=8 (S2 32-bit would give 1559!)
        (0u8, 4619usize),   // D=255, index_bytes=8 (S2 32-bit would give 4615!)
    ];
    for (indicator, expected_len) in expected {
        assert_eq!(
            shrincs::signature_size(indicator),
            expected_len,
            "SHRINCS signature_size({indicator}) mismatch"
        );
    }
}
