//! Hashstone (BIP360 + bip-tapscript-c2 / bip-p521-schnorr) test vectors.
//!
//! Covers:
//! 1. Official packed66 Schnorr vectors (`tests/test_data/hashstone/p521_schnorr_vectors.csv`)
//! 2. All 200 official tapscript-c2 spends (`tests/test_data/hashstone/tapscript_c2_vectors.json`)
//! 3. Activation gating: Hashstone stays off until configured, and enables P2MR plus leaf 0xc2
//!
//! Full differential runs against the reference node are out of scope for this machine.

//! Hashstone (BIP360 + bip-tapscript-c2 / bip-p521-schnorr) test vectors.
use blvm_consensus::activation::{ForkActivationTable, IsForkActive};
use blvm_consensus::block::{
    get_block_script_verify_flags_core, hashcover_script_flags, hashstone_script_flags,
};
use blvm_consensus::error::{ConsensusError, ScriptErrorCode};
use blvm_consensus::p521;
use blvm_consensus::script::flags::*;
use blvm_consensus::script::verify_script_with_context_full;
use blvm_consensus::serialization::transaction::deserialize_transaction;
use blvm_consensus::serialization::varint::decode_varint;
use blvm_consensus::types::{ByteString, Network, Transaction};
use serde::Deserialize;

fn parse_csv_line(line: &str) -> Vec<String> {
    let mut fields = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '"' => {
                if in_quotes && chars.peek() == Some(&'"') {
                    cur.push('"');
                    chars.next();
                } else {
                    in_quotes = !in_quotes;
                }
            }
            ',' if !in_quotes => {
                fields.push(std::mem::take(&mut cur));
            }
            _ => cur.push(c),
        }
    }
    fields.push(cur);
    fields
}

#[test]
fn official_p521_schnorr_vectors() {
    let raw = include_str!("test_data/hashstone/p521_schnorr_vectors.csv");
    let mut rows = raw.lines();
    let header = rows.next().expect("csv header");
    assert!(
        header.starts_with("index,secret key,public key"),
        "unexpected csv header: {header}"
    );

    let mut count = 0usize;
    for line in rows {
        if line.trim().is_empty() {
            continue;
        }
        let fields = parse_csv_line(line);
        assert!(
            fields.len() >= 8,
            "csv row {count} has {} fields",
            fields.len()
        );
        let pubkey = hex::decode(&fields[2]).expect("decode pubkey");
        let message = hex::decode(&fields[4]).expect("decode message");
        let signature = hex::decode(&fields[5]).expect("decode signature");
        let expect_valid = fields[6].eq_ignore_ascii_case("TRUE");
        let actual = p521::verify_packed66_schnorr(&message, &signature, &pubkey);
        assert_eq!(
            actual, expect_valid,
            "schnorr vector #{count} ({}) expected {expect_valid}, got {actual}",
            fields[7]
        );
        // The Delving x-only SHA-512 verifier must not accept Hashstone signatures.
        if expect_valid {
            assert!(
                !p521::verify_schnorr(&message, &signature, &pubkey),
                "Delving verifier accepted Hashstone vector #{count}"
            );
        }
        count += 1;
    }
    assert_eq!(count, 19, "expected 19 schnorr vectors");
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
            "P521" => SCRIPT_VERIFY_P521,
            "TAPSCRIPT_C2" => SCRIPT_VERIFY_TAPSCRIPT_C2,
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

fn run_pq_asset_result(
    asset: &PqScriptAsset,
    input: &WitnessInput,
    extra_flags: u32,
) -> blvm_consensus::error::Result<bool> {
    let tx_bytes = hex::decode(&asset.tx).expect("decode tx hex");
    let mut tx: Transaction = deserialize_transaction(&tx_bytes).expect("deserialize tx");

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

    verify_script_with_context_full(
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
    )
}

fn run_pq_asset(asset: &PqScriptAsset, input: &WitnessInput, extra_flags: u32) -> bool {
    matches!(run_pq_asset_result(asset, input, extra_flags), Ok(true))
}

fn script_error_code(result: &blvm_consensus::error::Result<bool>) -> Option<ScriptErrorCode> {
    match result {
        Err(ConsensusError::ScriptErrorWithCode { code, .. }) => Some(*code),
        _ => None,
    }
}

#[test]
fn official_tapscript_c2_vectors_all_200() {
    let raw = include_str!("test_data/hashstone/tapscript_c2_vectors.json");
    let assets: Vec<PqScriptAsset> =
        serde_json::from_str(raw).expect("parse hashstone tapscript_c2_vectors.json");
    assert_eq!(assets.len(), 200, "expected 200 tapscript-c2 vectors");

    let p521 = assets
        .iter()
        .filter(|a| a.comment.starts_with("p521/"))
        .count();
    assert_eq!(p521, 50, "expected 50 p521/ script assets");

    for (idx, asset) in assets.iter().enumerate() {
        if let Some(ref s) = asset.success {
            let ok = run_pq_asset(asset, s, 0);
            assert!(
                ok,
                "tapscript_c2 #{idx} expected SUCCESS but failed: {} (flags={})",
                asset.comment, asset.flags
            );
        }
        if let Some(ref f) = asset.failure {
            let ok = run_pq_asset(asset, f, 0);
            assert!(
                !ok,
                "tapscript_c2 #{idx} expected FAILURE but succeeded: {} (flags={})",
                asset.comment, asset.flags
            );
        }
    }
}

#[test]
fn pq_script_asset_aborts_return_script_error_codes() {
    let raw = include_str!("test_data/hashstone/pq_script_assets.json");
    let assets: Vec<PqScriptAsset> =
        serde_json::from_str(raw).expect("parse hashstone pq_script_assets.json");
    let by_comment = |comment: &str| {
        assets
            .iter()
            .find(|asset| asset.comment == comment)
            .unwrap_or_else(|| panic!("missing vector {comment}"))
    };

    let invalid_sig = by_comment("p2mr/secp: secp256k1 key, invalid signature");
    let invalid_sig_result = run_pq_asset_result(
        invalid_sig,
        invalid_sig.failure.as_ref().expect("failure witness"),
        0,
    );
    assert_eq!(
        script_error_code(&invalid_sig_result),
        Some(ScriptErrorCode::ChecksigVerify),
        "invalid tapscript CHECKSIG must report ChecksigVerify, got {invalid_sig_result:?}"
    );

    let empty_sig = by_comment("p2mr/secp: secp256k1 key, empty signature leaves false");
    let empty_sig_result = run_pq_asset_result(
        empty_sig,
        empty_sig.failure.as_ref().expect("failure witness"),
        0,
    );
    assert!(
        matches!(empty_sig_result, Ok(false)),
        "empty CHECKSIG signature is EVAL_FALSE, got {empty_sig_result:?}"
    );

    let bad_control = by_comment("p2mr/secp: lowest bit of the control byte unset");
    let bad_control_result = run_pq_asset_result(
        bad_control,
        bad_control.failure.as_ref().expect("failure witness"),
        0,
    );
    assert_eq!(
        script_error_code(&bad_control_result),
        Some(ScriptErrorCode::WitnessProgramMismatch),
        "bad P2MR control block must report WitnessProgramMismatch, got {bad_control_result:?}"
    );

    let short_witness = by_comment("p2mr/short: one element");
    let short_witness_result = run_pq_asset_result(
        short_witness,
        short_witness.failure.as_ref().expect("failure witness"),
        0,
    );
    assert_eq!(
        script_error_code(&short_witness_result),
        Some(ScriptErrorCode::WitnessProgramMismatch),
        "short P2MR witness must report WitnessProgramMismatch, got {short_witness_result:?}"
    );

    let c2_raw = include_str!("test_data/hashstone/tapscript_c2_vectors.json");
    let c2_assets: Vec<PqScriptAsset> =
        serde_json::from_str(c2_raw).expect("parse hashstone tapscript_c2_vectors.json");
    let p521_invalid = c2_assets
        .iter()
        .find(|asset| {
            asset.comment == "p521/tapscript: invalid non-empty signature fails the script"
        })
        .expect("missing c2 P-521 invalid-signature vector");
    let p521_invalid_result = run_pq_asset_result(
        p521_invalid,
        p521_invalid.failure.as_ref().expect("failure witness"),
        0,
    );
    assert_eq!(
        script_error_code(&p521_invalid_result),
        Some(ScriptErrorCode::ChecksigVerify),
        "invalid P-521 signature must report ChecksigVerify, got {p521_invalid_result:?}"
    );
}

#[test]
fn hashstone_activation_gating_network_defaults() {
    for net in [
        Network::Mainnet,
        Network::Testnet,
        Network::Testnet4,
        Network::Signet,
        Network::Regtest,
    ] {
        let table = ForkActivationTable::from_network(net);
        assert_eq!(
            table.hashstone,
            u64::MAX,
            "Hashstone default disabled on {net:?}"
        );
        assert!(!table.is_hashstone_active(0));
        assert!(!table.is_hashstone_active(10_000_000));
        assert_eq!(hashstone_script_flags(10_000_000, &table), 0);
        let zero_hash = [0u8; 32];
        let block_flags = get_block_script_verify_flags_core(&zero_hash, 1_000_000, &table, net);
        assert_eq!(block_flags & SCRIPT_VERIFY_TAPSCRIPT_C2, 0);
    }

    // Hashcover on regtest does not enable leaf 0xc2.
    let regtest = ForkActivationTable::from_network(Network::Regtest);
    assert!(regtest.is_hashcover_active(1));
    assert!(!regtest.is_hashstone_active(1));
    assert_eq!(
        hashcover_script_flags(1, &regtest),
        SCRIPT_VERIFY_P2MR | SCRIPT_VERIFY_CHECKSHRINCS
    );
    assert_eq!(hashstone_script_flags(1, &regtest), 0);

    // Hashstone enables P2MR and leaf 0xc2. It does not enable Hashcover CHECKSHRINCS.
    let active =
        ForkActivationTable::from_network(Network::Mainnet).with_hashstone_activation(Some(500));
    assert!(!active.is_hashstone_active(499));
    assert!(active.is_hashstone_active(500));
    assert!(!active.is_hashcover_active(499));
    assert!(!active.is_hashcover_active(500));
    assert_eq!(hashstone_script_flags(499, &active), 0);
    assert_eq!(
        hashstone_script_flags(500, &active),
        SCRIPT_VERIFY_P2MR | SCRIPT_VERIFY_TAPSCRIPT_C2
    );
    assert_eq!(hashcover_script_flags(500, &active), 0);
    let zero_hash = [0u8; 32];
    let flags_500 = get_block_script_verify_flags_core(&zero_hash, 500, &active, Network::Mainnet);
    assert_eq!(
        flags_500 & (SCRIPT_VERIFY_P2MR | SCRIPT_VERIFY_CHECKSHRINCS | SCRIPT_VERIFY_TAPSCRIPT_C2),
        SCRIPT_VERIFY_P2MR | SCRIPT_VERIFY_TAPSCRIPT_C2
    );
}
