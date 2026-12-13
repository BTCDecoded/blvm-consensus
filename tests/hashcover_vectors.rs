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
use blvm_consensus::script::flags::*;
use blvm_consensus::script::verify_script_with_context_full;
use blvm_consensus::serialization::transaction::deserialize_transaction;
use blvm_consensus::serialization::varint::decode_varint;
use blvm_consensus::shrincs;
use blvm_consensus::sigop::get_transaction_sigop_cost;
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
    let mut spk = vec![0x52, 0x20];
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
    let witnesses = vec![vec![0x51], vec![0xc1]];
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
                script_pubkey: vec![0x51],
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
