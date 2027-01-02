//! Encoding failures abort when the standardness flags are set.
//! Block flags leave WITNESS_PUBKEYTYPE / LOW_S / STRICTENC unset.

#![cfg(feature = "production")]

use blvm_consensus::ecdsa_batch::EcdsaSignatureCollector;
use blvm_consensus::error::{ConsensusError, ScriptErrorCode};
use blvm_consensus::opcodes::{
    OP_0, OP_1, OP_2, OP_CHECKMULTISIG, OP_CHECKSIG, OP_DUP, OP_EQUALVERIFY, OP_HASH160, OP_NOT,
};
use blvm_consensus::script::flags::{
    SCRIPT_VERIFY_DERSIG, SCRIPT_VERIFY_LOW_S, SCRIPT_VERIFY_NULLDUMMY, SCRIPT_VERIFY_NULLFAIL,
    SCRIPT_VERIFY_P2SH, SCRIPT_VERIFY_STRICTENC, SCRIPT_VERIFY_WITNESS,
    SCRIPT_VERIFY_WITNESS_PUBKEYTYPE,
};
use blvm_consensus::script::{SigVersion, disable_fast_paths, verify_script_with_context_full};
use blvm_consensus::transaction_hash::calculate_bip143_sighash;
use blvm_consensus::types::{Network, OutPoint, Transaction, TransactionInput, TransactionOutput};
use ripemd::Ripemd160;
use secp256k1::{Message, PublicKey, Secp256k1, SecretKey};
use sha2::{Digest, Sha256};

const VALUE: i64 = 10_000;
const HEIGHT: u64 = 800_000;

const BLOCK_FLAGS: u32 =
    SCRIPT_VERIFY_P2SH | SCRIPT_VERIFY_WITNESS | SCRIPT_VERIFY_DERSIG | SCRIPT_VERIFY_NULLDUMMY;
const MEMPOOL_FLAGS: u32 = BLOCK_FLAGS
    | SCRIPT_VERIFY_WITNESS_PUBKEYTYPE
    | SCRIPT_VERIFY_LOW_S
    | SCRIPT_VERIFY_STRICTENC
    | SCRIPT_VERIFY_NULLFAIL;

fn spend_tx() -> Transaction {
    Transaction {
        version: 2,
        inputs: vec![TransactionInput {
            prevout: OutPoint {
                hash: [0x11; 32],
                index: 0,
            },
            script_sig: vec![].into(),
            sequence: 0xffff_ffff,
        }]
        .into(),
        outputs: vec![TransactionOutput {
            value: 9_000,
            script_pubkey: vec![OP_1].into(),
        }]
        .into(),
        lock_time: 0,
    }
}

fn verify(
    tx: &Transaction,
    script_pubkey: &[u8],
    witness: &Vec<Vec<u8>>,
    flags: u32,
    interpreter_only: bool,
    collector: Option<(&EcdsaSignatureCollector, usize)>,
) -> blvm_consensus::error::Result<bool> {
    verify_full(
        tx,
        script_pubkey,
        Some(witness),
        flags,
        interpreter_only,
        collector,
    )
}

fn verify_full(
    tx: &Transaction,
    script_pubkey: &[u8],
    witness: Option<&Vec<Vec<u8>>>,
    flags: u32,
    interpreter_only: bool,
    collector: Option<(&EcdsaSignatureCollector, usize)>,
) -> blvm_consensus::error::Result<bool> {
    disable_fast_paths(interpreter_only);
    let values = [VALUE];
    let scripts = [script_pubkey];
    let result = verify_script_with_context_full(
        &tx.inputs[0].script_sig,
        script_pubkey,
        witness,
        flags,
        tx,
        0,
        &values,
        &scripts,
        Some(HEIGHT),
        None,
        Network::Mainnet,
        SigVersion::Base,
        None,
        None,
        None,
        None,
        None,
        #[cfg(all(feature = "production", feature = "blvm-secp256k1"))]
        collector,
    );
    disable_fast_paths(false);
    result
}

fn uncompressed_g() -> Vec<u8> {
    let secp = Secp256k1::new();
    let secret = SecretKey::from_slice(&[
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 1,
    ])
    .unwrap();
    PublicKey::from_secret_key(&secp, &secret)
        .serialize_uncompressed()
        .to_vec()
}

fn p2wsh_empty_multisig() -> (Transaction, Vec<u8>, Vec<Vec<u8>>) {
    let pk = uncompressed_g();
    let mut witness_script = vec![OP_1, 65];
    witness_script.extend_from_slice(&pk);
    witness_script.extend_from_slice(&[OP_1, OP_CHECKMULTISIG, OP_NOT]);
    let hash = Sha256::digest(&witness_script);
    let mut script_pubkey = vec![OP_0, 0x20];
    script_pubkey.extend_from_slice(&hash);
    // dummy, empty signature, witness script
    let witness = vec![vec![], vec![], witness_script];
    (spend_tx(), script_pubkey, witness)
}

fn empty_uncompressed_p2wpkh() -> (Transaction, Vec<u8>, Vec<Vec<u8>>) {
    let pk = uncompressed_g();
    let hash160: [u8; 20] = Ripemd160::digest(Sha256::digest(&pk)).into();
    let mut script_pubkey = vec![OP_0, 0x14];
    script_pubkey.extend_from_slice(&hash160);
    (spend_tx(), script_pubkey, vec![vec![], pk])
}

fn signed_uncompressed_p2wpkh() -> (Transaction, Vec<u8>, Vec<Vec<u8>>) {
    let secp = Secp256k1::new();
    let secret = SecretKey::from_slice(&[0x22; 32]).unwrap();
    let pubkey = PublicKey::from_secret_key(&secp, &secret).serialize_uncompressed();
    let hash160: [u8; 20] = Ripemd160::digest(Sha256::digest(pubkey)).into();
    let mut script_pubkey = vec![OP_0, 0x14];
    script_pubkey.extend_from_slice(&hash160);
    let tx = spend_tx();
    let mut scriptcode = vec![0x76, 0xa9, 0x14];
    scriptcode.extend_from_slice(&hash160);
    scriptcode.extend_from_slice(&[0x88, 0xac]);
    let sighash = calculate_bip143_sighash(&tx, 0, &scriptcode, VALUE, 0x01, None).unwrap();
    let msg = Message::from_digest_slice(&sighash).unwrap();
    let mut sig = secp.sign_ecdsa(&msg, &secret).serialize_der().to_vec();
    sig.push(0x01);
    (tx, script_pubkey, vec![sig, pubkey.to_vec()])
}

fn is_witness_pubkeytype(result: &blvm_consensus::error::Result<bool>) -> bool {
    matches!(
        result,
        Err(ConsensusError::ScriptErrorWithCode {
            code: ScriptErrorCode::WitnessPubkeyType,
            ..
        })
    )
}

fn is_pubkeytype(result: &blvm_consensus::error::Result<bool>) -> bool {
    matches!(
        result,
        Err(ConsensusError::ScriptErrorWithCode {
            code: ScriptErrorCode::PubkeyType,
            ..
        })
    )
}

fn is_high_s(result: &blvm_consensus::error::Result<bool>) -> bool {
    matches!(
        result,
        Err(ConsensusError::ScriptErrorWithCode {
            code: ScriptErrorCode::SigHighS,
            ..
        })
    )
}

fn hash160(data: &[u8]) -> [u8; 20] {
    Ripemd160::digest(Sha256::digest(data)).into()
}

fn secret(byte: u8) -> SecretKey {
    SecretKey::from_slice(&[byte; 32]).unwrap()
}

fn spend_tx_with_script_sig(script_sig: Vec<u8>) -> Transaction {
    let mut tx = spend_tx();
    tx.inputs[0].script_sig = script_sig.into();
    tx
}

fn push(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(1 + data.len());
    out.push(data.len() as u8);
    out.extend_from_slice(data);
    out
}

fn half_order() -> [u8; 32] {
    [
        0x7f, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
        0xff, 0x5d, 0x57, 0x6e, 0x73, 0x57, 0xa4, 0x50, 0x1d, 0xdf, 0xe9, 0x2f, 0x46, 0x68, 0x1b,
        0x20, 0xa0,
    ]
}

fn curve_order() -> [u8; 32] {
    [
        0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
        0xfe, 0xba, 0xae, 0xdc, 0xe6, 0xaf, 0x48, 0xa0, 0x3b, 0xbf, 0xd2, 0x5e, 0x8c, 0xd0, 0x36,
        0x41, 0x41,
    ]
}

fn sub_from_order(s: &[u8; 32]) -> [u8; 32] {
    let order = curve_order();
    let mut out = [0u8; 32];
    let mut borrow = 0i16;
    for i in (0..32).rev() {
        let mut v = order[i] as i16 - s[i] as i16 - borrow;
        if v < 0 {
            v += 256;
            borrow = 1;
        } else {
            borrow = 0;
        }
        out[i] = v as u8;
    }
    out
}

#[test]
fn empty_p2wsh_checkmultisig_aborts_on_uncompressed_key() {
    let (tx, spk, witness) = p2wsh_empty_multisig();
    for interpreter_only in [false, true] {
        let mempool = verify(&tx, &spk, &witness, MEMPOOL_FLAGS, interpreter_only, None);
        assert!(
            is_witness_pubkeytype(&mempool),
            "mempool flags must abort, interpreter_only={interpreter_only}: {mempool:?}"
        );
        let block = verify(&tx, &spk, &witness, BLOCK_FLAGS, interpreter_only, None);
        assert_eq!(
            block.unwrap(),
            true,
            "block flags keep the uncompressed key, interpreter_only={interpreter_only}"
        );
    }
}

#[test]
fn empty_uncompressed_p2wpkh_aborts_on_mempool_flags() {
    let (tx, spk, witness) = empty_uncompressed_p2wpkh();
    for interpreter_only in [false, true] {
        let mempool = verify(&tx, &spk, &witness, MEMPOOL_FLAGS, interpreter_only, None);
        assert!(
            is_witness_pubkeytype(&mempool),
            "empty uncompressed P2WPKH must abort, interpreter_only={interpreter_only}: {mempool:?}"
        );
        let block = verify(&tx, &spk, &witness, BLOCK_FLAGS, interpreter_only, None);
        assert_eq!(
            block.unwrap(),
            false,
            "block flags keep the empty-sig spend false, interpreter_only={interpreter_only}"
        );
    }

    let secp = Secp256k1::new();
    let secret = SecretKey::from_slice(&[
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 1,
    ])
    .unwrap();
    let compressed = PublicKey::from_secret_key(&secp, &secret)
        .serialize()
        .to_vec();
    let hash160: [u8; 20] = Ripemd160::digest(Sha256::digest(&compressed)).into();
    let mut script_pubkey = vec![OP_0, 0x14];
    script_pubkey.extend_from_slice(&hash160);
    let compressed_empty = verify(
        &spend_tx(),
        &script_pubkey,
        &vec![vec![], compressed],
        MEMPOOL_FLAGS,
        false,
        None,
    );
    assert_eq!(
        compressed_empty.unwrap(),
        false,
        "empty compressed P2WPKH stays a failed spend"
    );
}

#[test]
fn uncompressed_p2wpkh_is_valid_on_block_flags_and_aborts_on_mempool_flags() {
    let (tx, spk, witness) = signed_uncompressed_p2wpkh();
    for interpreter_only in [false, true] {
        let block = verify(&tx, &spk, &witness, BLOCK_FLAGS, interpreter_only, None);
        assert_eq!(block.unwrap(), true, "interpreter_only={interpreter_only}");
        let mempool = verify(&tx, &spk, &witness, MEMPOOL_FLAGS, interpreter_only, None);
        assert!(
            is_witness_pubkeytype(&mempool),
            "mempool flags must abort uncompressed P2WPKH, interpreter_only={interpreter_only}: {mempool:?}"
        );
    }
}

#[cfg(feature = "blvm-secp256k1")]
#[test]
fn collect_path_aborts_uncompressed_p2wpkh_under_mempool_flags() {
    let (tx, spk, witness) = signed_uncompressed_p2wpkh();
    let collector = EcdsaSignatureCollector::new_with_capacity(4);
    let mempool = verify(
        &tx,
        &spk,
        &witness,
        MEMPOOL_FLAGS,
        false,
        Some((&collector, 0)),
    );
    assert!(
        is_witness_pubkeytype(&mempool),
        "collect+mempool flags must abort before compressing the key: {mempool:?}"
    );
}

#[test]
fn empty_uncompressed_p2wsh_checksig_aborts_on_mempool_flags() {
    let pk = uncompressed_g();
    let mut witness_script = vec![OP_DUP, OP_HASH160, 0x14];
    witness_script.extend_from_slice(&hash160(&pk));
    witness_script.extend_from_slice(&[OP_EQUALVERIFY, OP_CHECKSIG]);
    let mut script_pubkey = vec![OP_0, 0x20];
    script_pubkey.extend_from_slice(&Sha256::digest(&witness_script));
    let witness = vec![vec![], pk, witness_script];
    let tx = spend_tx();
    for interpreter_only in [false, true] {
        let mempool = verify(
            &tx,
            &script_pubkey,
            &witness,
            MEMPOOL_FLAGS,
            interpreter_only,
            None,
        );
        assert!(
            is_witness_pubkeytype(&mempool),
            "empty uncompressed P2WSH CHECKSIG must abort, interpreter_only={interpreter_only}: {mempool:?}"
        );
    }
}

#[test]
fn checkmultisig_evaluates_the_last_script_key_first() {
    let secp = Secp256k1::new();
    let sk1 = secret(0x21);
    let sk2 = secret(0x22);
    let pk1 = PublicKey::from_secret_key(&secp, &sk1).serialize();
    let pk2 = PublicKey::from_secret_key(&secp, &sk2).serialize_uncompressed();
    let mut witness_script = vec![OP_1, 33];
    witness_script.extend_from_slice(&pk1);
    witness_script.push(65);
    witness_script.extend_from_slice(&pk2);
    witness_script.extend_from_slice(&[OP_2, OP_CHECKMULTISIG]);
    let mut script_pubkey = vec![OP_0, 0x20];
    script_pubkey.extend_from_slice(&Sha256::digest(&witness_script));
    let tx = spend_tx();
    let sighash = calculate_bip143_sighash(&tx, 0, &witness_script, VALUE, 0x01, None).unwrap();
    let msg = Message::from_digest_slice(&sighash).unwrap();
    let mut sig = secp.sign_ecdsa(&msg, &sk1).serialize_der().to_vec();
    sig.push(0x01);
    let witness = vec![vec![], sig, witness_script];
    for interpreter_only in [false, true] {
        let mempool = verify(
            &tx,
            &script_pubkey,
            &witness,
            MEMPOOL_FLAGS,
            interpreter_only,
            None,
        );
        assert!(
            is_witness_pubkeytype(&mempool),
            "1-of-2 must abort on the uncompressed last key before the matching first key, interpreter_only={interpreter_only}: {mempool:?}"
        );
    }
}

#[cfg(feature = "blvm-secp256k1")]
#[test]
fn collect_checkmultisig_aborts_on_the_uncompressed_last_key() {
    let secp = Secp256k1::new();
    let sk1 = secret(0x21);
    let sk2 = secret(0x22);
    let pk1 = PublicKey::from_secret_key(&secp, &sk1).serialize();
    let pk2 = PublicKey::from_secret_key(&secp, &sk2).serialize_uncompressed();
    let mut witness_script = vec![OP_1, 33];
    witness_script.extend_from_slice(&pk1);
    witness_script.push(65);
    witness_script.extend_from_slice(&pk2);
    witness_script.extend_from_slice(&[OP_2, OP_CHECKMULTISIG]);
    let mut script_pubkey = vec![OP_0, 0x20];
    script_pubkey.extend_from_slice(&Sha256::digest(&witness_script));
    let tx = spend_tx();
    let sighash = calculate_bip143_sighash(&tx, 0, &witness_script, VALUE, 0x01, None).unwrap();
    let msg = Message::from_digest_slice(&sighash).unwrap();
    let mut sig = secp.sign_ecdsa(&msg, &sk1).serialize_der().to_vec();
    sig.push(0x01);
    let witness = vec![vec![], sig, witness_script];
    let collector = EcdsaSignatureCollector::new_with_capacity(8);
    let collected = verify(
        &tx,
        &script_pubkey,
        &witness,
        MEMPOOL_FLAGS,
        false,
        Some((&collector, 0)),
    );
    assert_eq!(
        collected.unwrap(),
        true,
        "collect defers CHECKMULTISIG until batch resolve"
    );
    let resolved = collector.verify_batch();
    assert!(
        matches!(
            &resolved,
            Err(ConsensusError::ScriptErrorWithCode {
                code: ScriptErrorCode::WitnessPubkeyType,
                ..
            })
        ),
        "resolve must abort the uncompressed last key: {resolved:?}"
    );
}

#[test]
fn high_s_p2wpkh_aborts_under_low_s() {
    let secp = Secp256k1::new();
    let sk = secret(0x33);
    let pk = PublicKey::from_secret_key(&secp, &sk).serialize();
    let mut script_pubkey = vec![OP_0, 0x14];
    script_pubkey.extend_from_slice(&hash160(&pk));
    let mut scriptcode = vec![OP_DUP, OP_HASH160, 0x14];
    scriptcode.extend_from_slice(&hash160(&pk));
    scriptcode.extend_from_slice(&[OP_EQUALVERIFY, OP_CHECKSIG]);
    let tx = spend_tx();
    let sighash = calculate_bip143_sighash(&tx, 0, &scriptcode, VALUE, 0x01, None).unwrap();
    let msg = Message::from_digest_slice(&sighash).unwrap();
    let mut compact = secp.sign_ecdsa(&msg, &sk).serialize_compact();
    let mut s = [0u8; 32];
    s.copy_from_slice(&compact[32..]);
    if s <= half_order() {
        compact[32..].copy_from_slice(&sub_from_order(&s));
    }
    let high = secp256k1::ecdsa::Signature::from_compact(&compact).unwrap();
    let mut der = high.serialize_der().to_vec();
    der.push(0x01);
    let witness = vec![der, pk.to_vec()];
    for interpreter_only in [false, true] {
        let mempool = verify(
            &tx,
            &script_pubkey,
            &witness,
            MEMPOOL_FLAGS,
            interpreter_only,
            None,
        );
        assert!(
            is_high_s(&mempool),
            "LOW_S must abort high-S P2WPKH, interpreter_only={interpreter_only}: {mempool:?}"
        );
        let block = verify(
            &tx,
            &script_pubkey,
            &witness,
            BLOCK_FLAGS,
            interpreter_only,
            None,
        );
        assert_eq!(
            block.unwrap(),
            true,
            "block flags keep high-S valid, interpreter_only={interpreter_only}"
        );
    }
}

#[test]
fn thirty_two_byte_p2pkh_key_aborts_under_strictenc() {
    let pk = vec![0x11u8; 32];
    let mut script_pubkey = vec![OP_DUP, OP_HASH160, 0x14];
    script_pubkey.extend_from_slice(&hash160(&pk));
    script_pubkey.extend_from_slice(&[OP_EQUALVERIFY, OP_CHECKSIG]);
    let mut script_sig = vec![0x00];
    script_sig.extend(push(&pk));
    let tx = spend_tx_with_script_sig(script_sig);
    for interpreter_only in [false, true] {
        let mempool = verify_full(
            &tx,
            &script_pubkey,
            None,
            MEMPOOL_FLAGS,
            interpreter_only,
            None,
        );
        assert!(
            is_pubkeytype(&mempool),
            "STRICTENC must abort a 32-byte P2PKH key, interpreter_only={interpreter_only}: {mempool:?}"
        );
    }
}

#[test]
fn thirty_two_byte_p2wsh_checksig_not_aborts_under_mempool_flags() {
    let pk = vec![0x11u8; 32];
    let mut witness_script = vec![OP_DUP, OP_HASH160, 0x14];
    witness_script.extend_from_slice(&hash160(&pk));
    witness_script.extend_from_slice(&[OP_EQUALVERIFY, OP_CHECKSIG, OP_NOT]);
    let mut script_pubkey = vec![OP_0, 0x20];
    script_pubkey.extend_from_slice(&Sha256::digest(&witness_script));
    let witness = vec![vec![], pk, witness_script];
    let tx = spend_tx();
    for interpreter_only in [false, true] {
        let mempool = verify(
            &tx,
            &script_pubkey,
            &witness,
            MEMPOOL_FLAGS,
            interpreter_only,
            None,
        );
        assert!(
            is_pubkeytype(&mempool) || is_witness_pubkeytype(&mempool),
            "P2WSH CHECKSIG OP_NOT must abort a 32-byte key, interpreter_only={interpreter_only}: {mempool:?}"
        );
    }
}
