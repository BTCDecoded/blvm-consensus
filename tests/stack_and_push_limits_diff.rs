//! Multisig stack peak and P2SH push-size limits against libbitcoinconsensus.
//!
//! A 1-of-1 P2SH spend with 998 scriptSig pushes peaks at 1000 and is accepted.
//! 999 pushes peak at 1001 and are rejected. Bare 997 is accepted; bare 998 is
//! rejected. A 521-byte P2SH signature is rejected before BIP66 lax DER.

use bitcoin_hashes::{Hash as _, hash160};
use bitcoinconsensus::{Error, Utxo, verify_with_flags};
use blvm_consensus::block::{BlockValidationContext, connect_block, connect_block_ibd};
use blvm_consensus::economic::get_block_subsidy;
use blvm_consensus::mining::calculate_merkle_root;
use blvm_consensus::opcodes::{
    OP_0, OP_1, OP_CHECKMULTISIG, OP_CHECKSIG, OP_DUP, OP_EQUAL, OP_EQUALVERIFY, OP_HASH160,
    PUSH_20_BYTES, PUSH_33_BYTES,
};
use blvm_consensus::pow::meet_regtest_proof_of_work;
use blvm_consensus::script::flags::{
    SCRIPT_VERIFY_DERSIG, SCRIPT_VERIFY_P2SH, SCRIPT_VERIFY_TAPROOT, SCRIPT_VERIFY_WITNESS,
};
use blvm_consensus::script::{SigVersion, verify_script_with_context_full};
use blvm_consensus::serialization::transaction::serialize_transaction;
use blvm_consensus::transaction_hash::{SighashType, calculate_transaction_sighash_single_input};
use blvm_consensus::types::{
    Block, BlockHeader, Network, OutPoint, Transaction, TransactionInput, TransactionOutput, UTXO,
    UtxoSet, ValidationResult,
};
use secp256k1::{Message, PublicKey, Secp256k1, SecretKey};
use std::sync::Arc;

const HEIGHT_NOW: u64 = 800_000;
const HEIGHT_PRE66: u64 = 200_000;
const CONNECT_HEIGHT: u64 = 200_000;
const FLAGS_NOW: u32 =
    SCRIPT_VERIFY_P2SH | SCRIPT_VERIFY_WITNESS | SCRIPT_VERIFY_TAPROOT | SCRIPT_VERIFY_DERSIG;
const FLAGS_PRE66: u32 = SCRIPT_VERIFY_P2SH | SCRIPT_VERIFY_WITNESS | SCRIPT_VERIFY_TAPROOT;

fn push_data(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    if data.len() < 76 {
        out.push(data.len() as u8);
    } else if data.len() <= 255 {
        out.push(0x4c);
        out.push(data.len() as u8);
    } else {
        out.push(0x4d);
        out.extend_from_slice(&(data.len() as u16).to_le_bytes());
    }
    out.extend_from_slice(data);
    out
}

fn keys() -> (Secp256k1<secp256k1::All>, SecretKey, Vec<u8>) {
    let secp = Secp256k1::new();
    let sk = SecretKey::from_slice(&[0x11u8; 32]).expect("secret");
    let pk = PublicKey::from_secret_key(&secp, &sk).serialize().to_vec();
    (secp, sk, pk)
}

fn sign(secp: &Secp256k1<secp256k1::All>, sk: &SecretKey, sighash: [u8; 32]) -> Vec<u8> {
    let mut sig = secp
        .sign_ecdsa(&Message::from_digest(sighash), sk)
        .serialize_der()
        .to_vec();
    sig.push(0x01);
    sig
}

fn p2sh_spk(redeem: &[u8]) -> Vec<u8> {
    let hash = hash160::Hash::hash(redeem);
    let mut spk = vec![OP_HASH160, PUSH_20_BYTES];
    spk.extend_from_slice(hash.as_ref());
    spk.push(OP_EQUAL);
    spk
}

fn spend_tx(script_sig: Vec<u8>, prev: OutPoint, value: i64) -> Transaction {
    Transaction {
        version: 1,
        inputs: vec![TransactionInput {
            prevout: prev,
            script_sig: script_sig.into(),
            sequence: 0xffff_ffff,
        }]
        .into(),
        outputs: vec![TransactionOutput {
            value,
            script_pubkey: vec![OP_1],
        }]
        .into(),
        lock_time: 0,
    }
}

fn library_accepts(tx: &Transaction, script_pubkey: &[u8], value: u64, flags: u32) -> bool {
    let raw = serialize_transaction(tx);
    let spent = [Utxo {
        script_pubkey: script_pubkey.as_ptr(),
        script_pubkey_len: script_pubkey.len() as u32,
        value: value as i64,
    }];
    match verify_with_flags(script_pubkey, value, &raw, Some(&spent), 0, flags) {
        Ok(()) => true,
        Err(Error::ERR_SCRIPT) => false,
        Err(err) => panic!("script library api error: {err}"),
    }
}

fn blvm_accepts(
    tx: &Transaction,
    script_pubkey: &[u8],
    value: i64,
    flags: u32,
    height: u64,
) -> bool {
    let prevout_values = [value];
    let prevouts: [&[u8]; 1] = [script_pubkey];
    matches!(
        verify_script_with_context_full(
            &tx.inputs[0].script_sig,
            script_pubkey,
            None,
            flags,
            tx,
            0,
            &prevout_values,
            &prevouts,
            Some(height),
            None,
            Network::Mainnet,
            SigVersion::Base,
            None,
            None,
            None,
            None,
            None,
            None,
        ),
        Ok(true)
    )
}

fn both_agree(
    tx: &Transaction,
    script_pubkey: &[u8],
    value: i64,
    flags: u32,
    height: u64,
    expect_accept: bool,
) {
    let ours = blvm_accepts(tx, script_pubkey, value, flags, height);
    let theirs = library_accepts(tx, script_pubkey, value as u64, flags);
    assert_eq!(ours, theirs, "blvm={ours} library={theirs}");
    assert_eq!(ours, expect_accept);
}

fn redeem_1of1(pk: &[u8]) -> Vec<u8> {
    let mut redeem = vec![OP_1, PUSH_33_BYTES];
    redeem.extend_from_slice(pk);
    redeem.extend_from_slice(&[OP_1, OP_CHECKMULTISIG]);
    redeem
}

fn p2sh_multisig_sig(extra_zeros: usize, sig: &[u8], redeem: &[u8]) -> Vec<u8> {
    let mut script_sig = vec![OP_0; extra_zeros];
    script_sig.push(OP_0);
    script_sig.extend(push_data(sig));
    script_sig.extend(push_data(redeem));
    script_sig
}

fn bare_multisig_sig(extra_zeros: usize, sig: &[u8]) -> Vec<u8> {
    let mut script_sig = vec![OP_0; extra_zeros];
    script_sig.push(OP_0);
    script_sig.extend(push_data(sig));
    script_sig
}

#[test]
fn p2sh_and_bare_multisig_stack_peak_matches_libbitcoinconsensus() {
    let (secp, sk, pk) = keys();
    let redeem = redeem_1of1(&pk);
    let spk = p2sh_spk(&redeem);
    let prev = OutPoint {
        hash: [1u8; 32],
        index: 0,
    };
    let unsigned = spend_tx(Vec::new(), prev, 0);
    let sighash = calculate_transaction_sighash_single_input(
        &unsigned,
        0,
        &redeem,
        0,
        SighashType::ALL,
        None,
    )
    .expect("sighash");
    let sig = sign(&secp, &sk, sighash);

    both_agree(
        &spend_tx(p2sh_multisig_sig(0, &sig, &redeem), prev, 0),
        &spk,
        0,
        FLAGS_NOW,
        HEIGHT_NOW,
        true,
    );
    both_agree(
        &spend_tx(p2sh_multisig_sig(995, &sig, &redeem), prev, 0),
        &spk,
        0,
        FLAGS_NOW,
        HEIGHT_NOW,
        true,
    );
    both_agree(
        &spend_tx(p2sh_multisig_sig(996, &sig, &redeem), prev, 0),
        &spk,
        0,
        FLAGS_NOW,
        HEIGHT_NOW,
        false,
    );
    both_agree(
        &spend_tx(bare_multisig_sig(0, &sig), prev, 0),
        &redeem,
        0,
        FLAGS_NOW,
        HEIGHT_NOW,
        true,
    );
    both_agree(
        &spend_tx(bare_multisig_sig(995, &sig), prev, 0),
        &redeem,
        0,
        FLAGS_NOW,
        HEIGHT_NOW,
        true,
    );
    both_agree(
        &spend_tx(bare_multisig_sig(996, &sig), prev, 0),
        &redeem,
        0,
        FLAGS_NOW,
        HEIGHT_NOW,
        false,
    );
}

fn pad_sig_to_521(sig: &[u8]) -> Vec<u8> {
    let mut padded = sig[..sig.len() - 1].to_vec();
    padded.resize(520, 0x00);
    padded.push(0x01);
    assert_eq!(padded.len(), 521);
    padded
}

#[test]
fn p2sh_521_byte_signature_matches_libbitcoinconsensus() {
    let (secp, sk, pk) = keys();
    let prev = OutPoint {
        hash: [1u8; 32],
        index: 0,
    };

    let pkh = hash160::Hash::hash(&pk);
    let mut redeem_pkh = vec![OP_DUP, OP_HASH160, PUSH_20_BYTES];
    redeem_pkh.extend_from_slice(pkh.as_ref());
    redeem_pkh.extend_from_slice(&[OP_EQUALVERIFY, OP_CHECKSIG]);
    let spk_pkh = p2sh_spk(&redeem_pkh);
    let unsigned = spend_tx(Vec::new(), prev, 0);
    let sighash = calculate_transaction_sighash_single_input(
        &unsigned,
        0,
        &redeem_pkh,
        0,
        SighashType::ALL,
        None,
    )
    .expect("sighash");
    let sig = sign(&secp, &sk, sighash);

    let mut control = Vec::new();
    control.extend(push_data(&sig));
    control.extend(push_data(&pk));
    control.extend(push_data(&redeem_pkh));
    both_agree(
        &spend_tx(control, prev, 0),
        &spk_pkh,
        0,
        FLAGS_PRE66,
        HEIGHT_PRE66,
        true,
    );

    let fat = pad_sig_to_521(&sig);
    let mut fat_pkh = Vec::new();
    fat_pkh.extend(push_data(&fat));
    fat_pkh.extend(push_data(&pk));
    fat_pkh.extend(push_data(&redeem_pkh));
    both_agree(
        &spend_tx(fat_pkh.clone(), prev, 0),
        &spk_pkh,
        0,
        FLAGS_PRE66,
        HEIGHT_PRE66,
        false,
    );
    both_agree(
        &spend_tx(fat_pkh, prev, 0),
        &spk_pkh,
        0,
        FLAGS_PRE66 | SCRIPT_VERIFY_DERSIG,
        HEIGHT_PRE66,
        false,
    );

    let mut redeem_pk = vec![PUSH_33_BYTES];
    redeem_pk.extend_from_slice(&pk);
    redeem_pk.push(OP_CHECKSIG);
    let spk_pk = p2sh_spk(&redeem_pk);
    let sighash = calculate_transaction_sighash_single_input(
        &unsigned,
        0,
        &redeem_pk,
        0,
        SighashType::ALL,
        None,
    )
    .expect("sighash");
    let sig = sign(&secp, &sk, sighash);
    let fat = pad_sig_to_521(&sig);
    let mut fat_pk = Vec::new();
    fat_pk.extend(push_data(&fat));
    fat_pk.extend(push_data(&redeem_pk));
    both_agree(
        &spend_tx(fat_pk, prev, 0),
        &spk_pk,
        0,
        FLAGS_PRE66,
        HEIGHT_PRE66,
        false,
    );
}

fn connect_accepts(spk: &[u8], redeem: &[u8], script_sig: Vec<u8>) -> (bool, bool) {
    let height = CONNECT_HEIGHT;
    let value = 10_000i64;
    let prev = OutPoint {
        hash: [0x51; 32],
        index: 0,
    };
    let mut set = UtxoSet::default();
    set.insert(
        prev,
        Arc::new(UTXO {
            value,
            script_pubkey: spk.to_vec().into(),
            height: 1,
            is_coinbase: false,
        }),
    );
    let spend = spend_tx(script_sig, prev, value);
    let coinbase = Transaction {
        version: 1,
        inputs: vec![TransactionInput {
            prevout: OutPoint {
                hash: [0; 32],
                index: 0xffff_ffff,
            },
            script_sig: vec![OP_1, 0x07].into(),
            sequence: 0xffff_ffff,
        }]
        .into(),
        outputs: vec![TransactionOutput {
            value: get_block_subsidy(height),
            script_pubkey: vec![OP_1],
        }]
        .into(),
        lock_time: 0,
    };
    let txs = vec![coinbase, spend];
    let merkle_root = calculate_merkle_root(&txs).expect("merkle");
    let mut block = Block {
        header: BlockHeader {
            version: 1,
            prev_block_hash: [0; 32],
            merkle_root,
            timestamp: 1_300_000_000,
            bits: 0x207fffff,
            nonce: 0,
        },
        transactions: txs.into(),
    };
    meet_regtest_proof_of_work(&mut block.header);
    let witnesses: Vec<Vec<Vec<Vec<u8>>>> = block
        .transactions
        .iter()
        .map(|t| vec![Vec::new(); t.inputs.len()])
        .collect();
    let ctx = BlockValidationContext::for_network(Network::Mainnet);
    let live = connect_block(&block, witnesses.as_slice(), set.clone(), height, &ctx)
        .expect("connect_block");
    let ibd = connect_block_ibd(
        &block,
        witnesses.as_slice(),
        set,
        height,
        &ctx,
        None,
        None,
        Some(Arc::new(block.clone())),
        None,
        None,
    )
    .expect("connect_block_ibd");
    let _ = redeem;
    (
        matches!(live.0, ValidationResult::Valid),
        matches!(ibd.0, ValidationResult::Valid),
    )
}

#[test]
fn connect_rejects_multisig_stack_overflow_and_521_byte_p2sh_sig() {
    let (secp, sk, pk) = keys();
    let redeem = redeem_1of1(&pk);
    let spk = p2sh_spk(&redeem);
    let value = 10_000i64;
    let prev = OutPoint {
        hash: [0x51; 32],
        index: 0,
    };
    let unsigned = spend_tx(Vec::new(), prev, value);
    let sighash = calculate_transaction_sighash_single_input(
        &unsigned,
        0,
        &redeem,
        value,
        SighashType::ALL,
        None,
    )
    .expect("sighash");
    let sig = sign(&secp, &sk, sighash);

    let (live, ibd) = connect_accepts(&spk, &redeem, p2sh_multisig_sig(0, &sig, &redeem));
    assert!(live && ibd, "control P2SH spend must connect");
    let (live, ibd) = connect_accepts(&spk, &redeem, p2sh_multisig_sig(996, &sig, &redeem));
    assert!(!live && !ibd, "P2SH 999-push spend must fail connect");
    let (live, ibd) = connect_accepts(&redeem, &redeem, bare_multisig_sig(0, &sig));
    assert!(live && ibd, "control bare spend must connect");
    let (live, ibd) = connect_accepts(&redeem, &redeem, bare_multisig_sig(996, &sig));
    assert!(!live && !ibd, "bare 998-push spend must fail connect");

    let pkh = hash160::Hash::hash(&pk);
    let mut redeem_pkh = vec![OP_DUP, OP_HASH160, PUSH_20_BYTES];
    redeem_pkh.extend_from_slice(pkh.as_ref());
    redeem_pkh.extend_from_slice(&[OP_EQUALVERIFY, OP_CHECKSIG]);
    let spk_pkh = p2sh_spk(&redeem_pkh);
    let sighash = calculate_transaction_sighash_single_input(
        &unsigned,
        0,
        &redeem_pkh,
        value,
        SighashType::ALL,
        None,
    )
    .expect("sighash");
    let sig = sign(&secp, &sk, sighash);
    let mut control = Vec::new();
    control.extend(push_data(&sig));
    control.extend(push_data(&pk));
    control.extend(push_data(&redeem_pkh));
    let (live, ibd) = connect_accepts(&spk_pkh, &redeem_pkh, control);
    assert!(live && ibd, "control P2SH-P2PKH spend must connect");
    let fat = pad_sig_to_521(&sig);
    let mut fat_sig = Vec::new();
    fat_sig.extend(push_data(&fat));
    fat_sig.extend(push_data(&pk));
    fat_sig.extend(push_data(&redeem_pkh));
    let (live, ibd) = connect_accepts(&spk_pkh, &redeem_pkh, fat_sig);
    assert!(!live && !ibd, "521-byte P2SH-P2PKH spend must fail connect");
}
