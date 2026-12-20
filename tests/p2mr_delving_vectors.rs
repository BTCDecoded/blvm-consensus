//! Official Delving Bitcoin P2MR (`0xc2` PQC, `0xc4` ECC / P-521, Tripwire) test vectors.
//!
//! Source: R1 (`shrincsnet/bitcoin-dev` `52785a92f5cb`, `src/test/data/`).
//! Covers:
//! 1. All 64 P-521 x-only Schnorr vectors (`p521_schnorr_vectors.json`)
//! 2. All hybrid secp256k1+P-521+SHRINCS vectors (`p2mr_hybrid_secp256k1_vectors.json`)
//! 3. All 152 P2MR Delving script & Tripwire vectors (`p2mr_script_vectors.json`)

#![cfg(feature = "p2mr-delving")]

use blvm_consensus::opcodes::PUSH_32_BYTES;
use blvm_consensus::p2mr_delving::{
    P2MR_LEAF_ECC, P2MR_TRIPWIRE_NUMS_KEY, tripwire_marker_outpoint, tripwire_script,
};
use blvm_consensus::p521;
use blvm_consensus::script::flags::*;
use blvm_consensus::script::verify_script_with_context_full;
use blvm_consensus::serialization::transaction::deserialize_transaction_with_witness;
use blvm_consensus::serialization::varint::decode_varint;
use blvm_consensus::taproot::P2MR_SCRIPT_PREFIX;
use blvm_consensus::types::{ByteString, Network};
use serde::Deserialize;

const CONSENSUS_FLAGS: u32 = SCRIPT_VERIFY_P2SH
    | SCRIPT_VERIFY_DERSIG
    | SCRIPT_VERIFY_CHECKLOCKTIMEVERIFY
    | SCRIPT_VERIFY_CHECKSEQUENCEVERIFY
    | SCRIPT_VERIFY_WITNESS
    | SCRIPT_VERIFY_NULLDUMMY
    | SCRIPT_VERIFY_TAPROOT;

const STANDARD_FLAGS: u32 = CONSENSUS_FLAGS
    | SCRIPT_VERIFY_STRICTENC
    | SCRIPT_VERIFY_MINIMALDATA
    | SCRIPT_VERIFY_DISCOURAGE_UPGRADABLE_NOPS
    | SCRIPT_VERIFY_CLEANSTACK
    | SCRIPT_VERIFY_MINIMALIF
    | SCRIPT_VERIFY_NULLFAIL
    | SCRIPT_VERIFY_LOW_S
    | SCRIPT_VERIFY_WITNESS_PUBKEYTYPE
    | SCRIPT_VERIFY_DISCOURAGE_UPGRADABLE_WITNESS_PROGRAM
    | SCRIPT_VERIFY_DISCOURAGE_OP_SUCCESS
    | SCRIPT_VERIFY_DISCOURAGE_UPGRADABLE_TAPROOT_VERSION
    | SCRIPT_VERIFY_DISCOURAGE_UPGRADABLE_PUBKEYTYPE
    | SCRIPT_VERIFY_CONST_SCRIPTCODE;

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

fn eval_tx_input0(tx_hex: &str, prevout_hexes: &[&str], input_index: usize, flags: u32) -> bool {
    let tx_bytes = hex::decode(tx_hex).expect("decode tx hex");
    let (tx, witnesses, consumed) =
        deserialize_transaction_with_witness(&tx_bytes).expect("deserialize tx with witness");
    assert_eq!(consumed, tx_bytes.len(), "trailing tx bytes");

    let prevouts: Vec<(i64, ByteString)> =
        prevout_hexes.iter().map(|p| decode_prevout(p)).collect();
    let prevout_values: Vec<i64> = prevouts.iter().map(|(v, _)| *v).collect();
    let prevout_spks: Vec<&[u8]> = prevouts.iter().map(|(_, s)| s.as_slice()).collect();
    let script_pubkey = &prevouts[input_index].1;
    let script_sig = &tx.inputs[input_index].script_sig;
    let witness = witnesses.get(input_index);

    let result = verify_script_with_context_full(
        script_sig,
        script_pubkey,
        witness,
        flags,
        &tx,
        input_index,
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

#[derive(Deserialize)]
struct P521Vector {
    pubkey: String,
    msg: String,
    sig: String,
    valid: bool,
    comment: String,
}

#[test]
fn official_p521_schnorr_vectors_all_64() {
    let raw = include_str!("test_data/p2mr_delving/p521_schnorr_vectors.json");
    let vectors: Vec<P521Vector> =
        serde_json::from_str(raw).expect("parse p521_schnorr_vectors.json");
    assert_eq!(vectors.len(), 64, "expected 64 P-521 Schnorr vectors");

    for (idx, v) in vectors.iter().enumerate() {
        let pk = hex::decode(&v.pubkey).expect("pubkey hex");
        let msg = hex::decode(&v.msg).expect("msg hex");
        let sig = hex::decode(&v.sig).expect("sig hex");
        let ok = p521::verify_schnorr(&msg, &sig, &pk);
        assert_eq!(
            ok, v.valid,
            "P-521 vector #{idx} failed ({}): expected {}, got {}",
            v.comment, v.valid, ok
        );
    }
}

#[derive(Deserialize)]
struct HybridFile {
    vectors: Vec<HybridVector>,
}

#[derive(Deserialize)]
struct HybridVector {
    comment: String,
    leaf_version: u8,
    tx: String,
    prevouts: Vec<String>,
    input_index: usize,
    error: Option<String>,
}

#[test]
fn official_p2mr_hybrid_secp256k1_vectors() {
    let raw = include_str!("test_data/p2mr_delving/p2mr_hybrid_secp256k1_vectors.json");
    let file: HybridFile =
        serde_json::from_str(raw).expect("parse p2mr_hybrid_secp256k1_vectors.json");
    assert!(!file.vectors.is_empty());

    for (idx, v) in file.vectors.iter().enumerate() {
        let prevouts: Vec<&str> = v.prevouts.iter().map(String::as_str).collect();
        let expected_ok = v.error.is_none();

        let ok_consensus = eval_tx_input0(
            &v.tx,
            &prevouts,
            v.input_index,
            CONSENSUS_FLAGS | SCRIPT_VERIFY_P2MR_DELVING,
        );
        assert_eq!(
            ok_consensus, expected_ok,
            "hybrid vector #{idx} consensus mismatch ({}): error={:?}, got {}",
            v.comment, v.error, ok_consensus
        );

        let ok_standard = eval_tx_input0(
            &v.tx,
            &prevouts,
            v.input_index,
            STANDARD_FLAGS | SCRIPT_VERIFY_P2MR_DELVING,
        );
        assert_eq!(
            ok_standard, expected_ok,
            "hybrid vector #{idx} standard mismatch ({}): error={:?}, got {}",
            v.comment, v.error, ok_standard
        );

        let ok_disabled = eval_tx_input0(
            &v.tx,
            &prevouts,
            v.input_index,
            CONSENSUS_FLAGS | SCRIPT_VERIFY_P2MR_DELVING | SCRIPT_VERIFY_P2MR_ECC_DISABLED,
        );
        let expected_disabled = if v.leaf_version == P2MR_LEAF_ECC {
            false
        } else {
            expected_ok
        };
        assert_eq!(
            ok_disabled, expected_disabled,
            "hybrid vector #{idx} ECC-disabled mismatch ({}): got {}",
            v.comment, ok_disabled
        );
    }
}

#[derive(Deserialize)]
struct P2mrScriptVector {
    comment: String,
    tx: String,
    prevout: String,
    error: Option<String>,
    standard_error: Option<String>,
    ecc: bool,
}

#[test]
fn official_p2mr_script_vectors_all_152() {
    let raw = include_str!("test_data/p2mr_delving/p2mr_script_vectors.json");
    let vectors: Vec<P2mrScriptVector> =
        serde_json::from_str(raw).expect("parse p2mr_script_vectors.json");
    assert_eq!(vectors.len(), 152, "expected 152 P2MR script vectors");

    let mut valid_count = 0usize;
    let mut ecc_count = 0usize;

    for (idx, v) in vectors.iter().enumerate() {
        let prevouts = [v.prevout.as_str()];
        let expected_consensus = v.error.is_none();
        let expected_standard = v.standard_error.is_none();
        if expected_consensus {
            valid_count += 1;
        }
        if v.ecc {
            ecc_count += 1;
        }

        // Pre-activation: witness v2 is anyone-can-spend in consensus, discouraged in standard.
        assert!(
            eval_tx_input0(&v.tx, &prevouts, 0, CONSENSUS_FLAGS),
            "vector #{idx} pre-activation consensus should succeed ({})",
            v.comment
        );
        assert!(
            !eval_tx_input0(&v.tx, &prevouts, 0, STANDARD_FLAGS),
            "vector #{idx} pre-activation standard should fail ({})",
            v.comment
        );
        // ECC_DISABLED without P2MR_DELVING does nothing.
        assert!(
            eval_tx_input0(
                &v.tx,
                &prevouts,
                0,
                CONSENSUS_FLAGS | SCRIPT_VERIFY_P2MR_ECC_DISABLED
            ),
            "vector #{idx} pre-activation ECC_DISABLED should be no-op ({})",
            v.comment
        );

        // Active Delving P2MR (consensus).
        let ok_consensus = eval_tx_input0(
            &v.tx,
            &prevouts,
            0,
            CONSENSUS_FLAGS | SCRIPT_VERIFY_P2MR_DELVING,
        );
        assert_eq!(
            ok_consensus, expected_consensus,
            "vector #{idx} consensus mismatch ({}): expected error={:?}, got ok={}",
            v.comment, v.error, ok_consensus
        );

        // Active Delving P2MR (standard).
        let ok_standard = eval_tx_input0(
            &v.tx,
            &prevouts,
            0,
            STANDARD_FLAGS | SCRIPT_VERIFY_P2MR_DELVING,
        );
        assert_eq!(
            ok_standard, expected_standard,
            "vector #{idx} standard mismatch ({}): expected standard_error={:?}, got ok={}",
            v.comment, v.standard_error, ok_standard
        );

        // After Tripwire: ECC leaf fails, everything else unchanged.
        let ok_disabled = eval_tx_input0(
            &v.tx,
            &prevouts,
            0,
            CONSENSUS_FLAGS | SCRIPT_VERIFY_P2MR_DELVING | SCRIPT_VERIFY_P2MR_ECC_DISABLED,
        );
        let expected_disabled = if v.ecc { false } else { expected_consensus };
        assert_eq!(
            ok_disabled, expected_disabled,
            "vector #{idx} Tripwire ECC_DISABLED mismatch ({}): ecc={}, got ok={}",
            v.comment, v.ecc, ok_disabled
        );
    }

    assert!(valid_count >= 25);
    assert!(ecc_count >= 20);
}

#[test]
fn tripwire_nums_key_and_script_sanity() {
    assert!(p521::is_valid_pubkey(&P2MR_TRIPWIRE_NUMS_KEY));
    let spk = tripwire_script(&P2MR_TRIPWIRE_NUMS_KEY);
    assert_eq!(spk.len(), 34);
    assert_eq!(spk[0], P2MR_SCRIPT_PREFIX);
    assert_eq!(spk[1], PUSH_32_BYTES);
    let marker = tripwire_marker_outpoint();
    assert_eq!(marker.index, 0);
}
