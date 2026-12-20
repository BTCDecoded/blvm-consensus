//! CHECKSIGMUX leaf `0xc2` and PANIC flag `0x03` unit vectors.
//!
//! Cases follow R4 `test/chain/script_connect.cpp` (lock `64c5e405`) and S9/S10.
//! Full differential against R4 stays on the other machine.

use blvm_consensus::activation::IsForkActive;
use blvm_consensus::csmux::{FLAG_SCHNORR, FLAG_SHRINCS, LEAF_VERSION_CSMUX};
use blvm_consensus::opcodes::{
    OP_0, OP_1, OP_2, OP_2DUP, OP_7, OP_CHECKMULTISIG, OP_CHECKMULTISIGVERIFY, OP_CHECKSHRINCS,
    OP_CHECKSIG, OP_CHECKSIGADD, OP_CHECKSIGVERIFY, OP_DROP, OP_EQUAL, OP_NOP, OP_PUSHDATA2,
    OP_RESERVED, PUSH_1_BYTE, PUSH_32_BYTES,
};
use blvm_consensus::script::flags::*;
use blvm_consensus::script::verify_script_with_context_full;
use blvm_consensus::taproot::{
    P2MR_SCRIPT_PREFIX, SIGHASH_ALL, SIGHASH_DEFAULT, TAPROOT_CONTROL_PARITY,
    TAPROOT_KEY_VERSION_SCHNORR, TAPROOT_LEAF_VERSION_TAPSCRIPT, TAPROOT_SCRIPT_PREFIX,
    compute_script_merkle_root, compute_taproot_signature_hash,
    compute_tapscript_signature_hash_with_key_version, witness_stack_serialize_size,
};
use blvm_consensus::types::{
    ByteString, Network, OutPoint, Transaction, TransactionInput, TransactionOutput, Witness,
};
use secp256k1::{Keypair, Message, Scalar, Secp256k1, SecretKey};

const PREVOUT_VALUE: i64 = 100_000;
const BASE_FLAGS: u32 =
    SCRIPT_VERIFY_P2SH | SCRIPT_VERIFY_WITNESS | SCRIPT_VERIFY_TAPROOT | SCRIPT_VERIFY_NULLDUMMY;

const CSMUX_FLAGS: u32 = BASE_FLAGS | SCRIPT_VERIFY_CSMUX;
const P2MR_CSMUX_FLAGS: u32 = CSMUX_FLAGS | SCRIPT_VERIFY_P2MR;
const PANIC_FLAGS: u32 = P2MR_CSMUX_FLAGS | SCRIPT_VERIFY_PANIC;

fn dummy_tx() -> Transaction {
    Transaction {
        version: 2,
        inputs: vec![TransactionInput {
            prevout: OutPoint {
                hash: [0x11; 32],
                index: 0,
            },
            script_sig: vec![],
            sequence: 0xffff_ffff,
        }]
        .into(),
        outputs: vec![TransactionOutput {
            value: 50_000,
            script_pubkey: vec![OP_1],
        }]
        .into(),
        lock_time: 0,
    }
}

fn eval(spk: &[u8], witness: &Witness, flags: u32, tx: &Transaction) -> bool {
    let script_sig = Vec::new();
    let script_pubkey = spk.to_vec();
    verify_script_with_context_full(
        &script_sig,
        &script_pubkey,
        Some(witness),
        flags,
        tx,
        0,
        &[PREVOUT_VALUE],
        &[&script_pubkey],
        Some(1),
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
    .unwrap_or(false)
}

fn p2mr_spk(root: &[u8; 32]) -> Vec<u8> {
    let mut spk = vec![P2MR_SCRIPT_PREFIX, PUSH_32_BYTES];
    spk.extend_from_slice(root);
    spk
}

fn p2mr_spend(leaf_ver: u8, script: &[u8], args: Vec<ByteString>) -> (Vec<u8>, Witness) {
    p2mr_spend_with_proof(leaf_ver, script, args, &[])
}

fn p2mr_spend_with_proof(
    leaf_ver: u8,
    script: &[u8],
    args: Vec<ByteString>,
    proof: &[[u8; 32]],
) -> (Vec<u8>, Witness) {
    let root = compute_script_merkle_root(&script.to_vec(), proof, leaf_ver).expect("p2mr root");
    let mut root_bytes = [0u8; 32];
    root_bytes.copy_from_slice(&root);
    let mut witness = args;
    witness.push(script.to_vec());
    let mut control = vec![leaf_ver | TAPROOT_CONTROL_PARITY];
    for hash in proof {
        control.extend_from_slice(hash);
    }
    witness.push(control);
    (p2mr_spk(&root_bytes), witness)
}

fn p2tr_spend(leaf_ver: u8, script: &[u8], args: Vec<ByteString>) -> (Vec<u8>, Witness) {
    let internal_key: [u8; 32] = [
        0x79, 0xbe, 0x66, 0x7e, 0xf9, 0xdc, 0xbb, 0xac, 0x55, 0xa0, 0x62, 0x95, 0xce, 0x87, 0x0b,
        0x07, 0x02, 0x9b, 0xfc, 0xdb, 0x2d, 0xce, 0x28, 0xd9, 0x59, 0xf2, 0x81, 0x5b, 0x16, 0xf8,
        0x17, 0x98,
    ];
    let merkle_root =
        compute_script_merkle_root(&script.to_vec(), &[], leaf_ver).expect("p2tr root");
    let (output_key, parity) = blvm_consensus::secp256k1_backend::taproot_output_key_with_parity(
        &internal_key,
        &merkle_root,
    )
    .expect("tweak");
    let mut spk = vec![TAPROOT_SCRIPT_PREFIX, PUSH_32_BYTES];
    spk.extend_from_slice(&output_key);
    let mut control = vec![leaf_ver | parity];
    control.extend_from_slice(&internal_key);
    let mut witness = args;
    witness.push(script.to_vec());
    witness.push(control);
    (spk, witness)
}

fn checksig_leaf(pubkey: &[u8]) -> Vec<u8> {
    let mut script = Vec::with_capacity(2 + pubkey.len());
    script.push(pubkey.len() as u8);
    script.extend_from_slice(pubkey);
    script.push(OP_CHECKSIG);
    script
}

fn leaf_keypair() -> Keypair {
    let secp = Secp256k1::new();
    let secret = SecretKey::from_slice(&[0x42; 32]).expect("secret");
    Keypair::from_secret_key(&secp, &secret)
}

fn leaf_xonly() -> [u8; 32] {
    leaf_keypair().x_only_public_key().0.serialize()
}

fn schnorr_pubkey() -> Vec<u8> {
    let mut pk = vec![FLAG_SCHNORR];
    pk.extend_from_slice(&leaf_xonly());
    pk
}

fn hex_bytes(hex: &str) -> Vec<u8> {
    (0..hex.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).expect("hex"))
        .collect()
}

#[derive(serde::Deserialize)]
struct ShrincsSignedFixtures {
    pubkey: String,
    p2mr_all: String,
    p2mr_default: String,
    p2mr_kv0: String,
    p2tr_all: String,
    p2mr_twice: String,
    combined_opcode: String,
    combined_flag: String,
    p2mr_budget_within: String,
    p2mr_budget_over: String,
}

fn shrincs_fixtures() -> ShrincsSignedFixtures {
    serde_json::from_str(include_str!("test_data/panic/shrincs_signed.json"))
        .expect("shrincs_signed.json")
}

fn shrincs_pubkey() -> Vec<u8> {
    hex_bytes(&shrincs_fixtures().pubkey)
}

fn shrincs_csmux_leaf() -> Vec<u8> {
    let mut pk = vec![FLAG_SHRINCS];
    pk.extend_from_slice(&shrincs_pubkey());
    checksig_leaf(&pk)
}

fn shrincs_endorse(sig_hex: &str, sighash: u8) -> Vec<u8> {
    let mut sig = hex_bytes(sig_hex);
    sig.push(sighash);
    sig
}

fn hashcover_opcode_leaf() -> Vec<u8> {
    let pk = shrincs_pubkey();
    let mut leaf = vec![pk.len() as u8];
    leaf.extend_from_slice(&pk);
    leaf.push(OP_CHECKSHRINCS);
    leaf
}

fn many_checksig_leaf(checks: usize) -> Vec<u8> {
    let mut leaf = Vec::new();
    for i in 0..checks {
        if i + 1 != checks {
            leaf.push(OP_2DUP);
            leaf.push(OP_CHECKSIGVERIFY);
        } else {
            leaf.push(OP_CHECKSIG);
        }
    }
    leaf
}

fn tap_tweak_hash(internal: &[u8; 32], merkle_root: &[u8; 32]) -> [u8; 32] {
    use sha2::{Digest, Sha256};
    let tag = Sha256::digest(b"TapTweak");
    let mut hasher = Sha256::new();
    hasher.update(tag);
    hasher.update(tag);
    hasher.update(internal);
    hasher.update(merkle_root);
    hasher.finalize().into()
}

fn sign_csmux(
    tx: &Transaction,
    spk: &[u8],
    script: &[u8],
    sighash_type: u8,
    key_version: u8,
) -> Vec<u8> {
    let sighash = compute_tapscript_signature_hash_with_key_version(
        tx,
        0,
        &[PREVOUT_VALUE],
        &[spk],
        script,
        LEAF_VERSION_CSMUX,
        0xffff_ffff,
        sighash_type,
        None,
        key_version,
    )
    .expect("csmux sighash");
    let msg = Message::from_digest_slice(&sighash).expect("32-byte sighash");
    let secp = Secp256k1::new();
    let mut sig = secp
        .sign_schnorr_no_aux_rand(&msg, &leaf_keypair())
        .as_ref()
        .to_vec();
    sig.push(sighash_type);
    sig
}

#[test]
fn panic_stays_off_on_default_networks() {
    use blvm_consensus::activation::{ForkActivationTable, default_panic_activation};
    use blvm_consensus::types::Network;
    for net in [
        Network::Mainnet,
        Network::Testnet,
        Network::Regtest,
        Network::Signet,
        Network::Testnet4,
    ] {
        assert_eq!(default_panic_activation(net), None, "{net:?}");
        let table = ForkActivationTable::from_network(net);
        assert!(!table.is_panic_active(1), "{net:?}");
        assert!(!table.is_panic_active(1_000_000), "{net:?}");
    }
}

#[test]
fn taproot_csmux_leaf_csmux_off_succeeds() {
    let tx = dummy_tx();
    let (spk, wit) = p2tr_spend(LEAF_VERSION_CSMUX, &[OP_0], vec![]);
    assert!(eval(&spk, &wit, BASE_FLAGS, &tx));
}

#[test]
fn taproot_csmux_leaf_false_fails() {
    let tx = dummy_tx();
    let (spk, wit) = p2tr_spend(LEAF_VERSION_CSMUX, &[OP_0], vec![]);
    assert!(!eval(&spk, &wit, CSMUX_FLAGS, &tx));
}

#[test]
fn taproot_csmux_leaf_true_succeeds() {
    let tx = dummy_tx();
    let (spk, wit) = p2tr_spend(LEAF_VERSION_CSMUX, &[OP_1], vec![]);
    assert!(eval(&spk, &wit, CSMUX_FLAGS, &tx));
}

#[test]
fn taproot_csmux_reserved_flag_succeeds() {
    let tx = dummy_tx();
    let leaf = checksig_leaf(&[0x42]);
    let (spk, wit) = p2tr_spend(LEAF_VERSION_CSMUX, &leaf, vec![vec![0x01]]);
    assert!(eval(&spk, &wit, CSMUX_FLAGS, &tx));
}

#[test]
fn taproot_csmux_reserved_flag_empty_signature_fails() {
    let tx = dummy_tx();
    let leaf = checksig_leaf(&[0x42]);
    let (spk, wit) = p2tr_spend(LEAF_VERSION_CSMUX, &leaf, vec![vec![]]);
    assert!(!eval(&spk, &wit, CSMUX_FLAGS, &tx));
}

#[test]
fn taproot_csmux_empty_key_fails() {
    let tx = dummy_tx();
    let leaf = vec![OP_0, OP_CHECKSIG];
    let (spk, wit) = p2tr_spend(LEAF_VERSION_CSMUX, &leaf, vec![vec![0x01]]);
    assert!(!eval(&spk, &wit, CSMUX_FLAGS, &tx));
}

#[test]
fn taproot_csmux_xonly_key_is_reserved() {
    let tx = dummy_tx();
    let mut leaf = vec![PUSH_32_BYTES];
    leaf.extend_from_slice(&[0x42; 32]);
    leaf.push(OP_CHECKSIG);
    let (spk, wit) = p2tr_spend(LEAF_VERSION_CSMUX, &leaf, vec![vec![0x01]]);
    assert!(eval(&spk, &wit, CSMUX_FLAGS, &tx));
}

#[test]
fn taproot_csmux_element_of_6000_succeeds() {
    let tx = dummy_tx();
    let (spk, wit) = p2tr_spend(LEAF_VERSION_CSMUX, &[OP_DROP, OP_1], vec![vec![0x42; 6000]]);
    assert!(eval(&spk, &wit, CSMUX_FLAGS, &tx));
}

#[test]
fn taproot_csmux_element_above_6000_fails() {
    let tx = dummy_tx();
    let (spk, wit) = p2tr_spend(LEAF_VERSION_CSMUX, &[OP_DROP, OP_1], vec![vec![0x42; 6001]]);
    assert!(!eval(&spk, &wit, CSMUX_FLAGS, &tx));
}

#[test]
fn merkle_root_csmux_off_succeeds() {
    let tx = dummy_tx();
    let (spk, wit) = p2mr_spend(LEAF_VERSION_CSMUX, &[OP_0], vec![]);
    assert!(eval(&spk, &wit, BASE_FLAGS | SCRIPT_VERIFY_P2MR, &tx));
}

#[test]
fn merkle_root_csmux_false_fails() {
    let tx = dummy_tx();
    let (spk, wit) = p2mr_spend(LEAF_VERSION_CSMUX, &[OP_0], vec![]);
    assert!(!eval(&spk, &wit, P2MR_CSMUX_FLAGS, &tx));
}

#[test]
fn merkle_root_csmux_without_p2mr_stays_unencumbered() {
    let tx = dummy_tx();
    let (spk, wit) = p2mr_spend(LEAF_VERSION_CSMUX, &[OP_0], vec![]);
    assert!(eval(&spk, &wit, CSMUX_FLAGS, &tx));
}

#[test]
fn merkle_root_schnorr_signed_succeeds() {
    let tx = dummy_tx();
    let leaf = checksig_leaf(&schnorr_pubkey());
    let (spk, _) = p2mr_spend(LEAF_VERSION_CSMUX, &leaf, vec![]);
    let sig = sign_csmux(&tx, &spk, &leaf, SIGHASH_ALL, FLAG_SCHNORR);
    let (_, wit) = p2mr_spend(LEAF_VERSION_CSMUX, &leaf, vec![sig]);
    assert!(eval(&spk, &wit, P2MR_CSMUX_FLAGS, &tx));
}

#[test]
fn merkle_root_schnorr_default_sighash_fails() {
    let tx = dummy_tx();
    let leaf = checksig_leaf(&schnorr_pubkey());
    let (spk, _) = p2mr_spend(LEAF_VERSION_CSMUX, &leaf, vec![]);
    let mut sig = sign_csmux(&tx, &spk, &leaf, SIGHASH_ALL, FLAG_SCHNORR);
    *sig.last_mut().unwrap() = SIGHASH_DEFAULT;
    let (_, wit) = p2mr_spend(LEAF_VERSION_CSMUX, &leaf, vec![sig]);
    assert!(!eval(&spk, &wit, P2MR_CSMUX_FLAGS, &tx));
}

#[test]
fn merkle_root_schnorr_64_byte_signature_fails() {
    let tx = dummy_tx();
    let leaf = checksig_leaf(&schnorr_pubkey());
    let (spk, _) = p2mr_spend(LEAF_VERSION_CSMUX, &leaf, vec![]);
    let mut sig = sign_csmux(&tx, &spk, &leaf, SIGHASH_ALL, FLAG_SCHNORR);
    sig.pop();
    let (_, wit) = p2mr_spend(LEAF_VERSION_CSMUX, &leaf, vec![sig]);
    assert!(!eval(&spk, &wit, P2MR_CSMUX_FLAGS, &tx));
}

#[test]
fn merkle_root_schnorr_wrong_key_version_fails() {
    let tx = dummy_tx();
    let leaf = checksig_leaf(&schnorr_pubkey());
    let (spk, _) = p2mr_spend(LEAF_VERSION_CSMUX, &leaf, vec![]);
    let sig = sign_csmux(&tx, &spk, &leaf, SIGHASH_ALL, TAPROOT_KEY_VERSION_SCHNORR);
    let (_, wit) = p2mr_spend(LEAF_VERSION_CSMUX, &leaf, vec![sig]);
    assert!(!eval(&spk, &wit, P2MR_CSMUX_FLAGS, &tx));
}

#[test]
fn merkle_root_schnorr_compressed_key_fails() {
    let tx = dummy_tx();
    let mut pk = vec![FLAG_SCHNORR];
    pk.extend_from_slice(&[0x02; 33]);
    let leaf = checksig_leaf(&pk);
    let (spk, wit) = p2mr_spend(LEAF_VERSION_CSMUX, &leaf, vec![vec![0x42, SIGHASH_ALL]]);
    assert!(!eval(&spk, &wit, P2MR_CSMUX_FLAGS, &tx));
}

#[test]
fn merkle_root_shrincs_flag_panic_off_is_reserved() {
    let tx = dummy_tx();
    let mut pk = vec![FLAG_SHRINCS];
    pk.extend_from_slice(&[0x42; 48]);
    let leaf = checksig_leaf(&pk);
    let (spk, wit) = p2mr_spend(LEAF_VERSION_CSMUX, &leaf, vec![vec![0x42, SIGHASH_ALL]]);
    assert!(eval(&spk, &wit, P2MR_CSMUX_FLAGS, &tx));
}

#[test]
fn merkle_root_shrincs_invalid_signature_fails() {
    let tx = dummy_tx();
    let mut pk = vec![FLAG_SHRINCS];
    pk.extend_from_slice(&[0x42; 48]);
    let leaf = checksig_leaf(&pk);
    let (spk, wit) = p2mr_spend(LEAF_VERSION_CSMUX, &leaf, vec![vec![0x42, SIGHASH_ALL]]);
    assert!(!eval(&spk, &wit, PANIC_FLAGS, &tx));
}

#[test]
fn merkle_root_shrincs_short_key_fails() {
    let tx = dummy_tx();
    let mut pk = vec![FLAG_SHRINCS];
    pk.extend_from_slice(&[0x42; 32]);
    let leaf = checksig_leaf(&pk);
    let (spk, wit) = p2mr_spend(LEAF_VERSION_CSMUX, &leaf, vec![vec![0x42, SIGHASH_ALL]]);
    assert!(!eval(&spk, &wit, PANIC_FLAGS, &tx));
}

#[test]
fn merkle_root_panic_reserved_flag_still_succeeds() {
    let tx = dummy_tx();
    let leaf = checksig_leaf(&[0x42]);
    let (spk, wit) = p2mr_spend(LEAF_VERSION_CSMUX, &leaf, vec![vec![0x01]]);
    assert!(eval(&spk, &wit, PANIC_FLAGS, &tx));
}

#[test]
fn taproot_shrincs_invalid_signature_fails() {
    let tx = dummy_tx();
    let mut pk = vec![FLAG_SHRINCS];
    pk.extend_from_slice(&[0x42; 48]);
    let leaf = checksig_leaf(&pk);
    let (spk, wit) = p2tr_spend(LEAF_VERSION_CSMUX, &leaf, vec![vec![0x42, SIGHASH_ALL]]);
    assert!(!eval(
        &spk,
        &wit,
        BASE_FLAGS | SCRIPT_VERIFY_CSMUX | SCRIPT_VERIFY_PANIC,
        &tx
    ));
}

#[test]
fn tapscript_leaf_ignores_csmux_flag_bytes() {
    let tx = dummy_tx();
    let leaf = checksig_leaf(&schnorr_pubkey());
    let (spk, wit) = p2mr_spend(TAPROOT_LEAF_VERSION_TAPSCRIPT, &leaf, vec![vec![0x01]]);
    // 33-byte key is an unknown BIP342 pubkey type: non-empty sig succeeds.
    assert!(eval(
        &spk,
        &wit,
        P2MR_CSMUX_FLAGS | SCRIPT_VERIFY_CHECKSHRINCS,
        &tx
    ));
}

#[test]
fn csmux_checksigverify_and_add_reserved_flag() {
    let tx = dummy_tx();
    let mut verify = vec![PUSH_1_BYTE, 0x42, OP_CHECKSIGVERIFY, OP_1];
    let (spk, wit) = p2mr_spend(LEAF_VERSION_CSMUX, &verify, vec![vec![0x01]]);
    assert!(eval(&spk, &wit, P2MR_CSMUX_FLAGS, &tx));

    verify = vec![OP_0, PUSH_1_BYTE, 0x42, OP_CHECKSIGADD];
    let (spk, wit) = p2mr_spend(LEAF_VERSION_CSMUX, &verify, vec![vec![0x01]]);
    assert!(eval(&spk, &wit, P2MR_CSMUX_FLAGS, &tx));
}

#[test]
fn csmux_disables_checkmultisig() {
    let tx = dummy_tx();
    let leaf = vec![OP_2, OP_2, OP_CHECKMULTISIG];
    let (spk, wit) = p2mr_spend(LEAF_VERSION_CSMUX, &leaf, vec![]);
    assert!(!eval(&spk, &wit, P2MR_CSMUX_FLAGS, &tx));
}

#[test]
fn taproot_csmux_verify_and_add_reserved_and_empty() {
    let tx = dummy_tx();
    let verify = vec![PUSH_1_BYTE, 0x42, OP_CHECKSIGVERIFY, OP_1];
    let (spk, wit) = p2tr_spend(LEAF_VERSION_CSMUX, &verify, vec![vec![0x01]]);
    assert!(eval(&spk, &wit, CSMUX_FLAGS, &tx));
    let (spk, wit) = p2tr_spend(LEAF_VERSION_CSMUX, &verify, vec![vec![]]);
    assert!(!eval(&spk, &wit, CSMUX_FLAGS, &tx));

    let add = vec![OP_0, PUSH_1_BYTE, 0x42, OP_CHECKSIGADD];
    let (spk, wit) = p2tr_spend(LEAF_VERSION_CSMUX, &add, vec![vec![0x01]]);
    assert!(eval(&spk, &wit, CSMUX_FLAGS, &tx));
    let (spk, wit) = p2tr_spend(LEAF_VERSION_CSMUX, &add, vec![vec![]]);
    assert!(!eval(&spk, &wit, CSMUX_FLAGS, &tx));
}

#[test]
fn tapscript_xonly_key_still_requires_schnorr() {
    let tx = dummy_tx();
    let mut leaf = vec![PUSH_32_BYTES];
    leaf.extend_from_slice(&[0x42; 32]);
    leaf.push(OP_CHECKSIG);
    let (spk, wit) = p2tr_spend(TAPROOT_LEAF_VERSION_TAPSCRIPT, &leaf, vec![vec![0x01]]);
    assert!(!eval(&spk, &wit, CSMUX_FLAGS, &tx));
}

#[test]
fn tapscript_keeps_520_limit_when_csmux_active() {
    let tx = dummy_tx();
    let (spk, wit) = p2tr_spend(
        TAPROOT_LEAF_VERSION_TAPSCRIPT,
        &[OP_DROP, OP_1],
        vec![vec![0x42; 521]],
    );
    assert!(!eval(&spk, &wit, CSMUX_FLAGS, &tx));

    let mut push = vec![OP_PUSHDATA2, 0x09, 0x02];
    push.extend_from_slice(&[0x42; 521]);
    push.extend_from_slice(&[OP_DROP, OP_1]);
    let (spk, wit) = p2tr_spend(TAPROOT_LEAF_VERSION_TAPSCRIPT, &push, vec![]);
    assert!(!eval(&spk, &wit, CSMUX_FLAGS, &tx));
}

#[test]
fn csmux_push_above_520_succeeds() {
    let tx = dummy_tx();
    let mut leaf = vec![OP_PUSHDATA2, 0x09, 0x02];
    leaf.extend_from_slice(&[0x42; 521]);
    leaf.extend_from_slice(&[OP_DROP, OP_1]);
    let (spk, wit) = p2tr_spend(LEAF_VERSION_CSMUX, &leaf, vec![]);
    assert!(eval(&spk, &wit, CSMUX_FLAGS, &tx));
}

#[test]
fn merkle_root_csmux_reserved_empty_and_element_6000() {
    let tx = dummy_tx();
    let leaf = checksig_leaf(&[0x42]);
    let (spk, wit) = p2mr_spend(LEAF_VERSION_CSMUX, &leaf, vec![vec![0x01]]);
    assert!(eval(&spk, &wit, P2MR_CSMUX_FLAGS, &tx));
    let (spk, wit) = p2mr_spend(LEAF_VERSION_CSMUX, &leaf, vec![vec![]]);
    assert!(!eval(&spk, &wit, P2MR_CSMUX_FLAGS, &tx));

    let (spk, wit) = p2mr_spend(LEAF_VERSION_CSMUX, &[OP_DROP, OP_1], vec![vec![0x42; 6000]]);
    assert!(eval(&spk, &wit, P2MR_CSMUX_FLAGS, &tx));
}

#[test]
fn merkle_root_schnorr_other_leaf_empty_sig_and_taproot_invalid() {
    let tx = dummy_tx();
    let leaf = checksig_leaf(&schnorr_pubkey());
    let (spk, _) = p2mr_spend(LEAF_VERSION_CSMUX, &leaf, vec![]);
    let sig = sign_csmux(&tx, &spk, &leaf, SIGHASH_ALL, FLAG_SCHNORR);

    let mut other = leaf.clone();
    other.push(OP_NOP);
    let (other_spk, other_wit) = p2mr_spend(LEAF_VERSION_CSMUX, &other, vec![sig]);
    assert!(!eval(&other_spk, &other_wit, P2MR_CSMUX_FLAGS, &tx));

    let (spk, wit) = p2mr_spend(LEAF_VERSION_CSMUX, &leaf, vec![vec![]]);
    assert!(!eval(&spk, &wit, P2MR_CSMUX_FLAGS, &tx));

    let mut bad = vec![0x42; 64];
    bad.push(SIGHASH_ALL);
    let (spk, wit) = p2tr_spend(LEAF_VERSION_CSMUX, &leaf, vec![bad]);
    assert!(!eval(&spk, &wit, CSMUX_FLAGS, &tx));
}

#[test]
fn merkle_root_shrincs_flag_edge_cases() {
    let tx = dummy_tx();
    let mut pk = vec![FLAG_SHRINCS];
    pk.extend_from_slice(&[0x42; 48]);
    let leaf = checksig_leaf(&pk);

    let (spk, wit) = p2mr_spend(LEAF_VERSION_CSMUX, &leaf, vec![vec![0x42, SIGHASH_ALL]]);
    assert!(eval(
        &spk,
        &wit,
        BASE_FLAGS | SCRIPT_VERIFY_P2MR | SCRIPT_VERIFY_PANIC,
        &tx
    ));

    let (spk, wit) = p2mr_spend(
        TAPROOT_LEAF_VERSION_TAPSCRIPT,
        &leaf,
        vec![vec![0x42, SIGHASH_ALL]],
    );
    assert!(eval(&spk, &wit, PANIC_FLAGS, &tx));

    let (spk, wit) = p2mr_spend(LEAF_VERSION_CSMUX, &leaf, vec![vec![]]);
    assert!(!eval(&spk, &wit, PANIC_FLAGS, &tx));

    let (spk, wit) = p2mr_spend(LEAF_VERSION_CSMUX, &leaf, vec![vec![0x42, SIGHASH_DEFAULT]]);
    assert!(!eval(&spk, &wit, PANIC_FLAGS, &tx));

    let (spk, wit) = p2mr_spend(LEAF_VERSION_CSMUX, &leaf, vec![vec![0x42, 0x04]]);
    assert!(!eval(&spk, &wit, PANIC_FLAGS, &tx));

    let flag_only = checksig_leaf(&[FLAG_SHRINCS]);
    let (spk, wit) = p2mr_spend(
        LEAF_VERSION_CSMUX,
        &flag_only,
        vec![vec![0x42, SIGHASH_ALL]],
    );
    assert!(!eval(&spk, &wit, PANIC_FLAGS, &tx));

    let (spk, wit) = p2tr_spend(LEAF_VERSION_CSMUX, &leaf, vec![vec![0x42, SIGHASH_ALL]]);
    assert!(!eval(
        &spk,
        &wit,
        BASE_FLAGS | SCRIPT_VERIFY_CSMUX | SCRIPT_VERIFY_PANIC,
        &tx
    ));
}

#[test]
fn csmux_stack_limit_stays_1000() {
    let tx = dummy_tx();
    let args_1000: Vec<ByteString> = (0..1000).map(|_| vec![0x01]).collect();
    let mut drop_to_one = vec![OP_DROP; 999];
    let (spk, wit) = p2mr_spend(LEAF_VERSION_CSMUX, &drop_to_one, args_1000.clone());
    assert!(eval(&spk, &wit, P2MR_CSMUX_FLAGS, &tx));

    drop_to_one.insert(0, OP_1);
    let (spk, wit) = p2mr_spend(LEAF_VERSION_CSMUX, &drop_to_one, args_1000);
    assert!(!eval(&spk, &wit, P2MR_CSMUX_FLAGS, &tx));
}

#[test]
fn csmux_op_success_still_succeeds() {
    let tx = dummy_tx();
    let (spk, wit) = p2mr_spend(LEAF_VERSION_CSMUX, &[OP_RESERVED, OP_0], vec![]);
    assert!(eval(&spk, &wit, P2MR_CSMUX_FLAGS, &tx));
}

#[test]
fn csmux_disables_checkmultisigverify() {
    let tx = dummy_tx();
    let leaf = vec![OP_2, OP_2, OP_CHECKMULTISIGVERIFY, OP_1];
    let (spk, wit) = p2mr_spend(LEAF_VERSION_CSMUX, &leaf, vec![]);
    assert!(!eval(&spk, &wit, P2MR_CSMUX_FLAGS, &tx));
}

#[test]
fn taproot_key_path_still_spends_when_tree_has_csmux_leaf() {
    let tx = dummy_tx();
    let (spk, _) = p2tr_spend(LEAF_VERSION_CSMUX, &[OP_1], vec![]);
    // One 64-byte item is a key-path spend. An invalid signature must fail
    // key-path validation rather than being treated as a script-path stack.
    let wit = vec![vec![0x11; 64]];
    assert!(!eval(&spk, &wit, CSMUX_FLAGS, &tx));

    let leaf = [OP_1];
    let merkle_root =
        compute_script_merkle_root(&leaf.to_vec(), &[], LEAF_VERSION_CSMUX).expect("root");
    let internal = [
        0x79, 0xbe, 0x66, 0x7e, 0xf9, 0xdc, 0xbb, 0xac, 0x55, 0xa0, 0x62, 0x95, 0xce, 0x87, 0x0b,
        0x07, 0x02, 0x9b, 0xfc, 0xdb, 0x2d, 0xce, 0x28, 0xd9, 0x59, 0xf2, 0x81, 0x5b, 0x16, 0xf8,
        0x17, 0x98,
    ];
    let (_, parity) =
        blvm_consensus::secp256k1_backend::taproot_output_key_with_parity(&internal, &merkle_root)
            .expect("tweak");
    let mut secret = [0u8; 32];
    secret[31] = 1;
    let secp = Secp256k1::new();
    let mut sk = SecretKey::from_slice(&secret).expect("generator secret");
    let tweak = tap_tweak_hash(&internal, &merkle_root);
    sk = sk
        .add_tweak(&Scalar::from_be_bytes(tweak).expect("tweak scalar"))
        .expect("tweaked secret");
    if parity == 1 {
        sk = sk.negate();
    }
    let sighash =
        compute_taproot_signature_hash(&tx, 0, &[PREVOUT_VALUE], &[&spk], SIGHASH_DEFAULT, None)
            .expect("key-path sighash");
    let msg = Message::from_digest_slice(&sighash).expect("32-byte sighash");
    let sig = secp
        .sign_schnorr_no_aux_rand(&msg, &Keypair::from_secret_key(&secp, &sk))
        .as_ref()
        .to_vec();
    assert!(eval(&spk, &vec![sig], CSMUX_FLAGS, &tx));
}

#[test]
fn combined_hashcover_and_csmux_leaves_share_one_p2mr_output() {
    let opcode_leaf = vec![OP_1];
    let flag_leaf = checksig_leaf(&[0x42]);
    let opcode_hash = blvm_consensus::secp256k1_backend::tap_leaf_hash(
        TAPROOT_LEAF_VERSION_TAPSCRIPT,
        &opcode_leaf,
    );
    let flag_hash =
        blvm_consensus::secp256k1_backend::tap_leaf_hash(LEAF_VERSION_CSMUX, &flag_leaf);
    let (spk_a, _) = p2mr_spend_with_proof(
        TAPROOT_LEAF_VERSION_TAPSCRIPT,
        &opcode_leaf,
        vec![],
        &[flag_hash],
    );
    let (spk_b, _) = p2mr_spend_with_proof(LEAF_VERSION_CSMUX, &flag_leaf, vec![], &[opcode_hash]);
    assert_eq!(spk_a, spk_b);
}

/// Delving `0xc2` and CHECKSIGMUX `0xc2` share a leaf version. When both flags
/// are set, Delving wins so SHRINCSnet stays correct. Logged as F-005.
#[cfg(feature = "p2mr-delving")]
#[test]
fn delving_wins_over_csmux_on_p2mr_leaf_c2() {
    let tx = dummy_tx();
    let leaf = checksig_leaf(&schnorr_pubkey());
    // Depth 0: CHECKSIGMUX executes and rejects a 64-byte signature. Delving
    // keeps the depth-0 anyone-can-spend path, so the same spend succeeds.
    let (spk, wit) = p2mr_spend(LEAF_VERSION_CSMUX, &leaf, vec![vec![0x11; 64]]);
    assert!(!eval(&spk, &wit, PANIC_FLAGS, &tx));
    assert!(eval(
        &spk,
        &wit,
        PANIC_FLAGS | SCRIPT_VERIFY_P2MR_DELVING,
        &tx
    ));

    // Depth 1: Delving executes. SHRINCS key `0x01 || 48 bytes` with a
    // too-short signature fails Delving. CHECKSIGMUX treats `0x01` as reserved
    // and succeeds on a non-empty signature.
    let sibling = blvm_consensus::secp256k1_backend::tap_leaf_hash(LEAF_VERSION_CSMUX, &[OP_1]);
    let mut shrincs_pk = vec![blvm_consensus::p2mr_delving::P2MR_PQC_KEY_SHRINCS];
    shrincs_pk.extend_from_slice(&[0x42; 48]);
    let leaf = checksig_leaf(&shrincs_pk);
    let (spk, wit) =
        p2mr_spend_with_proof(LEAF_VERSION_CSMUX, &leaf, vec![vec![0x11; 8]], &[sibling]);
    assert!(eval(&spk, &wit, PANIC_FLAGS, &tx));
    assert!(!eval(
        &spk,
        &wit,
        PANIC_FLAGS | SCRIPT_VERIFY_P2MR_DELVING,
        &tx
    ));
}

#[test]
fn merkle_root_shrincs_flag_signed_succeeds() {
    let tx = dummy_tx();
    let fixtures = shrincs_fixtures();
    let leaf = shrincs_csmux_leaf();
    let (spk, wit) = p2mr_spend(
        LEAF_VERSION_CSMUX,
        &leaf,
        vec![shrincs_endorse(&fixtures.p2mr_all, SIGHASH_ALL)],
    );
    assert!(eval(&spk, &wit, PANIC_FLAGS, &tx));
}

#[test]
fn merkle_root_shrincs_flag_signed_default_sighash_fails() {
    let tx = dummy_tx();
    let fixtures = shrincs_fixtures();
    let leaf = shrincs_csmux_leaf();
    let (spk, wit) = p2mr_spend(
        LEAF_VERSION_CSMUX,
        &leaf,
        vec![shrincs_endorse(&fixtures.p2mr_default, SIGHASH_DEFAULT)],
    );
    assert!(!eval(&spk, &wit, PANIC_FLAGS, &tx));
}

#[test]
fn merkle_root_shrincs_flag_signed_other_leaf_fails() {
    let tx = dummy_tx();
    let fixtures = shrincs_fixtures();
    let leaf = shrincs_csmux_leaf();
    let mut other = leaf.clone();
    other.push(OP_NOP);
    let (spk, wit) = p2mr_spend(
        LEAF_VERSION_CSMUX,
        &other,
        vec![shrincs_endorse(&fixtures.p2mr_all, SIGHASH_ALL)],
    );
    assert!(!eval(&spk, &wit, PANIC_FLAGS, &tx));
}

#[test]
fn merkle_root_shrincs_flag_signed_tapscript_key_version_fails() {
    let tx = dummy_tx();
    let fixtures = shrincs_fixtures();
    let leaf = shrincs_csmux_leaf();
    let (spk, wit) = p2mr_spend(
        LEAF_VERSION_CSMUX,
        &leaf,
        vec![shrincs_endorse(&fixtures.p2mr_kv0, SIGHASH_ALL)],
    );
    assert!(!eval(&spk, &wit, PANIC_FLAGS, &tx));
}

#[test]
fn taproot_shrincs_flag_signed_succeeds() {
    let tx = dummy_tx();
    let fixtures = shrincs_fixtures();
    let leaf = shrincs_csmux_leaf();
    let (spk, wit) = p2tr_spend(
        LEAF_VERSION_CSMUX,
        &leaf,
        vec![shrincs_endorse(&fixtures.p2tr_all, SIGHASH_ALL)],
    );
    assert!(eval(
        &spk,
        &wit,
        BASE_FLAGS | SCRIPT_VERIFY_CSMUX | SCRIPT_VERIFY_PANIC,
        &tx
    ));
}

#[test]
fn merkle_root_shrincs_flag_signed_twice_succeeds() {
    let tx = dummy_tx();
    let fixtures = shrincs_fixtures();
    let pk = shrincs_pubkey();
    let mut key = vec![
        (1 + blvm_consensus::constants::SHRINCS_PUBKEY_SIZE) as u8,
        FLAG_SHRINCS,
    ];
    key.extend_from_slice(&pk);
    key.push(OP_CHECKSIGVERIFY);
    let mut leaf = key.clone();
    leaf.extend_from_slice(&key);
    leaf.push(OP_1);
    let endorse = shrincs_endorse(&fixtures.p2mr_twice, SIGHASH_ALL);
    let (spk, wit) = p2mr_spend(LEAF_VERSION_CSMUX, &leaf, vec![endorse.clone(), endorse]);
    assert!(eval(&spk, &wit, PANIC_FLAGS, &tx));
}

#[test]
fn merkle_root_checkshrincs_csmux_leaf_succeeds() {
    let tx = dummy_tx();
    let leaf = hashcover_opcode_leaf();
    let (spk, wit) = p2mr_spend(LEAF_VERSION_CSMUX, &leaf, vec![vec![0x42]]);
    assert!(eval(
        &spk,
        &wit,
        PANIC_FLAGS | SCRIPT_VERIFY_CHECKSHRINCS,
        &tx
    ));
}

#[test]
fn merkle_root_combined_tree_signed_leaves() {
    let tx = dummy_tx();
    let fixtures = shrincs_fixtures();
    let opcode_leaf = hashcover_opcode_leaf();
    let flag_leaf = shrincs_csmux_leaf();
    let opcode_hash = blvm_consensus::secp256k1_backend::tap_leaf_hash(
        TAPROOT_LEAF_VERSION_TAPSCRIPT,
        &opcode_leaf,
    );
    let flag_hash =
        blvm_consensus::secp256k1_backend::tap_leaf_hash(LEAF_VERSION_CSMUX, &flag_leaf);
    let combined = PANIC_FLAGS | SCRIPT_VERIFY_CHECKSHRINCS;

    let (spk, wit) = p2mr_spend_with_proof(
        TAPROOT_LEAF_VERSION_TAPSCRIPT,
        &opcode_leaf,
        vec![hex_bytes(&fixtures.combined_opcode)],
        &[flag_hash],
    );
    assert!(eval(&spk, &wit, combined, &tx));

    let (spk, wit) = p2mr_spend_with_proof(
        LEAF_VERSION_CSMUX,
        &flag_leaf,
        vec![shrincs_endorse(&fixtures.combined_flag, SIGHASH_ALL)],
        &[opcode_hash],
    );
    assert!(eval(&spk, &wit, combined, &tx));

    let mut flag_sig_with_hash_all = hex_bytes(&fixtures.combined_flag);
    flag_sig_with_hash_all.push(SIGHASH_ALL);
    let (spk, wit) = p2mr_spend_with_proof(
        TAPROOT_LEAF_VERSION_TAPSCRIPT,
        &opcode_leaf,
        vec![flag_sig_with_hash_all],
        &[flag_hash],
    );
    assert!(!eval(&spk, &wit, combined, &tx));
}

#[test]
fn csmux_reserved_flag_does_not_debit_budget() {
    let tx = dummy_tx();
    let mut checks = 1usize;
    let (spk, wit) = loop {
        let leaf = many_checksig_leaf(checks);
        let spend = p2mr_spend(LEAF_VERSION_CSMUX, &leaf, vec![vec![0x01], vec![0x42]]);
        if checks as i64 * 50 > witness_stack_serialize_size(&spend.1) + 50 {
            break spend;
        }
        checks += 1;
    };
    assert!(eval(&spk, &wit, P2MR_CSMUX_FLAGS, &tx));
}

#[test]
fn csmux_schnorr_budget_exhausted_fails() {
    let tx = dummy_tx();
    let pk = schnorr_pubkey();
    let mut checks = 1usize;
    let (spk, wit) = loop {
        let leaf = many_checksig_leaf(checks);
        let (spk, _) = p2mr_spend(LEAF_VERSION_CSMUX, &leaf, vec![]);
        let sig = sign_csmux(&tx, &spk, &leaf, SIGHASH_ALL, FLAG_SCHNORR);
        let spend = p2mr_spend(LEAF_VERSION_CSMUX, &leaf, vec![sig, pk.clone()]);
        if checks as i64 * 50 > witness_stack_serialize_size(&spend.1) + 50 {
            break spend;
        }
        checks += 1;
    };
    assert!(!eval(&spk, &wit, P2MR_CSMUX_FLAGS, &tx));
}

#[test]
fn csmux_schnorr_within_budget_succeeds() {
    let tx = dummy_tx();
    let pk = schnorr_pubkey();
    let leaf = many_checksig_leaf(1);
    let (spk, _) = p2mr_spend(LEAF_VERSION_CSMUX, &leaf, vec![]);
    let sig = sign_csmux(&tx, &spk, &leaf, SIGHASH_ALL, FLAG_SCHNORR);
    let (_, wit) = p2mr_spend(LEAF_VERSION_CSMUX, &leaf, vec![sig, pk]);
    assert!(eval(&spk, &wit, P2MR_CSMUX_FLAGS, &tx));
}

#[test]
fn csmux_checksigadd_empty_signature_leaves_counter() {
    let tx = dummy_tx();
    // Witness already holds the empty signature. CHECKSIGADD pops pubkey, n, sig.
    let leaf = vec![OP_7, PUSH_1_BYTE, 0x42, OP_CHECKSIGADD, OP_7, OP_EQUAL];
    let (spk, wit) = p2mr_spend(LEAF_VERSION_CSMUX, &leaf, vec![vec![]]);
    assert!(eval(&spk, &wit, P2MR_CSMUX_FLAGS, &tx));
}

fn shrincs_budget_spend(checks: usize, sig_hex: &str) -> (Vec<u8>, Witness) {
    let mut pk = vec![FLAG_SHRINCS];
    pk.extend_from_slice(&shrincs_pubkey());
    let leaf = many_checksig_leaf(checks);
    p2mr_spend(
        LEAF_VERSION_CSMUX,
        &leaf,
        vec![shrincs_endorse(sig_hex, SIGHASH_ALL), pk],
    )
}

#[test]
fn panic_shrincs_stateless_budget_within_succeeds() {
    let tx = dummy_tx();
    let fixtures = shrincs_fixtures();
    let (spk, wit) = shrincs_budget_spend(7, &fixtures.p2mr_budget_within);
    assert!(7 * 750 <= witness_stack_serialize_size(&wit) + 50);
    assert!(eval(&spk, &wit, PANIC_FLAGS, &tx));
}

#[test]
fn panic_shrincs_stateless_budget_exhausted_fails() {
    let tx = dummy_tx();
    let fixtures = shrincs_fixtures();
    let (spk, wit) = shrincs_budget_spend(8, &fixtures.p2mr_budget_over);
    assert!(8 * 750 > witness_stack_serialize_size(&wit) + 50);
    assert!(!eval(&spk, &wit, PANIC_FLAGS, &tx));
}
