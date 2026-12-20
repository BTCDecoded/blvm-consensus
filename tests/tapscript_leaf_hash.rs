//! BIP342 tapleaf hash: computed once per input, as Core does (`execdata.m_tapleaf_hash`),
//! not once per signature check. Signatures are made with the public
//! `compute_tapscript_signature_hash`, so these tests also pin the interpreter's sighash to it.

#![cfg(feature = "production")]

use blvm_consensus::TAPROOT_ACTIVATION_MAINNET;
use blvm_consensus::opcodes::{
    OP_0, OP_1, OP_2, OP_2DROP, OP_2DUP, OP_CHECKSIG, OP_CHECKSIGADD, OP_CHECKSIGVERIFY,
    OP_CODESEPARATOR, OP_DROP, OP_ELSE, OP_ENDIF, OP_IF, OP_NUMEQUAL, OP_PUSHDATA2, PUSH_32_BYTES,
};
use blvm_consensus::script::flags::{SCRIPT_VERIFY_TAPROOT, SCRIPT_VERIFY_WITNESS};
use blvm_consensus::script::{SigVersion, disable_fast_paths, verify_script_with_context_full};
use blvm_consensus::taproot::{
    TAPROOT_LEAF_VERSION_TAPSCRIPT, compute_script_merkle_root, compute_tapscript_signature_hash,
};
use blvm_consensus::types::{Network, OutPoint, Transaction, TransactionInput, TransactionOutput};
use secp256k1::{Keypair, Message, Secp256k1, SecretKey};

const PREVOUT_VALUE: i64 = 10_000;

fn leaf_keypair() -> Keypair {
    let secp = Secp256k1::new();
    let secret_key = SecretKey::from_slice(&[0x42; 32]).expect("leaf secret");
    Keypair::from_secret_key(&secp, &secret_key)
}

fn leaf_pubkey() -> [u8; 32] {
    leaf_keypair().x_only_public_key().0.serialize()
}

fn push_pubkey(script: &mut Vec<u8>, pubkey: &[u8; 32]) {
    script.push(PUSH_32_BYTES);
    script.extend_from_slice(pubkey);
}

/// A one-leaf P2TR output committing to `tapscript`, the spending tx, and the control block.
fn script_path_output(tapscript: &[u8]) -> (Transaction, Vec<u8>, Vec<u8>) {
    let internal_key: [u8; 32] = [
        0x79, 0xbe, 0x66, 0x7e, 0xf9, 0xdc, 0xbb, 0xac, 0x55, 0xa0, 0x62, 0x95, 0xce, 0x87, 0x0b,
        0x07, 0x02, 0x9b, 0xfc, 0xdb, 0x2d, 0xce, 0x28, 0xd9, 0x59, 0xf2, 0x81, 0x5b, 0x16, 0xf8,
        0x17, 0x98,
    ];
    let merkle_root =
        compute_script_merkle_root(&tapscript.to_vec(), &[], TAPROOT_LEAF_VERSION_TAPSCRIPT)
            .expect("root");
    let (output_key, parity) = blvm_consensus::secp256k1_backend::taproot_output_key_with_parity(
        &internal_key,
        &merkle_root,
    )
    .expect("tweak");
    let mut script_pubkey = vec![OP_1, PUSH_32_BYTES];
    script_pubkey.extend_from_slice(&output_key);
    let mut control_block = vec![TAPROOT_LEAF_VERSION_TAPSCRIPT | parity];
    control_block.extend_from_slice(&internal_key);

    let tx = Transaction {
        version: 2,
        inputs: vec![TransactionInput {
            prevout: OutPoint {
                hash: [0x71; 32],
                index: 0,
            },
            script_sig: vec![],
            sequence: 0xffff_ffff,
        }]
        .into(),
        outputs: vec![TransactionOutput {
            value: 9_000,
            script_pubkey: vec![OP_1],
        }]
        .into(),
        lock_time: 0,
    };
    (tx, script_pubkey, control_block)
}

/// Schnorr signature (SIGHASH_DEFAULT) over the BIP342 sighash for `codesep_pos`.
fn sign(tx: &Transaction, script_pubkey: &[u8], tapscript: &[u8], codesep_pos: u32) -> Vec<u8> {
    let sighash = compute_tapscript_signature_hash(
        tx,
        0,
        &[PREVOUT_VALUE],
        &[script_pubkey],
        tapscript,
        TAPROOT_LEAF_VERSION_TAPSCRIPT,
        codesep_pos,
        0x00,
        None,
    )
    .expect("tapscript sighash");
    let msg = Message::from_digest_slice(&sighash).expect("32-byte sighash");
    let secp = Secp256k1::new();
    secp.sign_schnorr_no_aux_rand(&msg, &leaf_keypair())
        .as_ref()
        .to_vec()
}

/// Verify through the full interpreter (fast paths off).
/// Script aborts reject the spend, matching block connect.
fn verify(tx: &Transaction, script_pubkey: &[u8], witness: &Vec<Vec<u8>>) -> bool {
    disable_fast_paths(true);
    let result = verify_script_with_context_full(
        &tx.inputs[0].script_sig,
        script_pubkey,
        Some(witness),
        SCRIPT_VERIFY_WITNESS | SCRIPT_VERIFY_TAPROOT,
        tx,
        0,
        &[PREVOUT_VALUE],
        &[script_pubkey],
        Some(TAPROOT_ACTIVATION_MAINNET),
        None,
        Network::Mainnet,
        SigVersion::Base,
        None,
        None,
        None,
        None,
        None,
        #[cfg(feature = "blvm-secp256k1")]
        None,
    );
    disable_fast_paths(false);
    match result {
        Ok(ok) => ok,
        Err(blvm_consensus::error::ConsensusError::ScriptErrorWithCode { .. })
        | Err(blvm_consensus::error::ConsensusError::ScriptExecution(_)) => false,
        Err(err) => panic!("verify: {err}"),
    }
}

#[test]
fn tapscript_checksig_uses_leaf_hash_of_whole_script() {
    let pubkey = leaf_pubkey();
    let mut tapscript = Vec::new();
    push_pubkey(&mut tapscript, &pubkey);
    tapscript.push(OP_CHECKSIG);
    let (tx, script_pubkey, control_block) = script_path_output(&tapscript);
    let sig = sign(&tx, &script_pubkey, &tapscript, 0xffff_ffff);
    assert!(verify(
        &tx,
        &script_pubkey,
        &vec![sig, tapscript, control_block]
    ));
}

#[test]
fn tapscript_codeseparator_changes_codesep_pos_not_leaf_hash() {
    // Opcode positions: 0 CODESEP, 1 push, 2 CHECKSIGVERIFY, 3 CODESEP, 4 push, 5 CHECKSIG.
    let pubkey = leaf_pubkey();
    let mut tapscript = vec![OP_CODESEPARATOR];
    push_pubkey(&mut tapscript, &pubkey);
    tapscript.extend([OP_CHECKSIGVERIFY, OP_CODESEPARATOR]);
    push_pubkey(&mut tapscript, &pubkey);
    tapscript.push(OP_CHECKSIG);
    let (tx, script_pubkey, control_block) = script_path_output(&tapscript);

    let first_sig = sign(&tx, &script_pubkey, &tapscript, 0);
    let second_sig = sign(&tx, &script_pubkey, &tapscript, 3);
    let witness = vec![
        second_sig.clone(),
        first_sig.clone(),
        tapscript.clone(),
        control_block.clone(),
    ];
    assert!(verify(&tx, &script_pubkey, &witness));

    // Swapped signatures commit to the wrong codesep_pos and must fail.
    let swapped = vec![first_sig, second_sig, tapscript, control_block];
    assert!(!verify(&tx, &script_pubkey, &swapped));
}

#[test]
fn tapscript_checksigadd_uses_leaf_hash_of_whole_script() {
    // <pk> CHECKSIG <pk> CHECKSIGADD 2 NUMEQUAL
    let pubkey = leaf_pubkey();
    let mut tapscript = Vec::new();
    push_pubkey(&mut tapscript, &pubkey);
    tapscript.push(OP_CHECKSIG);
    push_pubkey(&mut tapscript, &pubkey);
    tapscript.extend([OP_CHECKSIGADD, OP_2, OP_NUMEQUAL]);
    let (tx, script_pubkey, control_block) = script_path_output(&tapscript);
    let sig = sign(&tx, &script_pubkey, &tapscript, 0xffff_ffff);
    assert!(verify(
        &tx,
        &script_pubkey,
        &vec![sig.clone(), sig, tapscript, control_block]
    ));
}

/// A tapscript of about `target_bytes`: 520-byte pushes that pay validation weight, each
/// followed by ten `OP_2DUP OP_CHECKSIGVERIFY` over the same `<sig> <pubkey>` from the witness.
fn many_checksigverify_spend(target_bytes: usize) -> (Transaction, Vec<u8>, Vec<Vec<u8>>, usize) {
    const CHECKS_PER_CHUNK: usize = 10;
    let mut tapscript = Vec::with_capacity(target_bytes + 1024);
    let mut checks = 0;
    while tapscript.len() < target_bytes {
        tapscript.push(OP_PUSHDATA2);
        tapscript.extend_from_slice(&520u16.to_le_bytes());
        tapscript.extend_from_slice(&[0u8; 520]);
        tapscript.push(OP_DROP);
        for _ in 0..CHECKS_PER_CHUNK {
            tapscript.extend([OP_2DUP, OP_CHECKSIGVERIFY]);
        }
        checks += CHECKS_PER_CHUNK;
    }
    tapscript.extend([OP_2DROP, OP_1]);
    let (tx, script_pubkey, control_block) = script_path_output(&tapscript);
    let sig = sign(&tx, &script_pubkey, &tapscript, 0xffff_ffff);
    let witness = vec![sig, leaf_pubkey().to_vec(), tapscript, control_block];
    (tx, script_pubkey, witness, checks)
}

fn assert_many_checks_verify_within(target_bytes: usize, bound_secs: f64) {
    let (tx, script_pubkey, witness, checks) = many_checksigverify_spend(target_bytes);
    let start = std::time::Instant::now();
    assert!(verify(&tx, &script_pubkey, &witness));
    let elapsed = start.elapsed().as_secs_f64();
    eprintln!(
        "tapscript {} bytes, {checks} signature checks: {elapsed:.2} s",
        witness[2].len()
    );
    assert!(
        elapsed < bound_secs,
        "{checks} checks took {elapsed:.2} s (bound {bound_secs} s): leaf hash recomputed per check?"
    );
}

/// Before the fix this took about 11.6 s (quadratic in script size). Release-only bound.
#[test]
#[ignore = "timing; run with --release -- --ignored"]
fn tapscript_1mb_of_checksigverify_is_linear() {
    assert_many_checks_verify_within(1_000_000, 3.0);
}

/// A full block's worth of script; before the fix this took about 176 s.
#[test]
#[ignore = "timing; run with --release -- --ignored"]
fn tapscript_full_block_of_checksigverify_is_linear() {
    assert_many_checks_verify_within(3_950_000, 10.0);
}

#[test]
fn tapscript_many_codeseparators_is_linear_and_tracks_exact_opcode_pos() {
    let pubkey = leaf_pubkey();
    let count: u32 = 50_000;
    let mut tapscript = Vec::with_capacity(count as usize + 64);
    // Mix a false branch with pushdata + OP_CODESEPARATOR to verify opcode_pos counts
    // skipped opcodes identically to BIP 342 while only executed OP_CODESEPARATORs update codesep_pos.
    tapscript.push(OP_0); // pos 0
    tapscript.push(OP_IF); // pos 1
    tapscript.push(0x02); // pos 2 (2-byte push)
    tapscript.extend_from_slice(&[0xaa, 0xbb]);
    tapscript.push(OP_CODESEPARATOR); // pos 3 (not executed)
    tapscript.push(OP_ENDIF); // pos 4
    let prefix_opcodes: u32 = 5;

    tapscript.extend(std::iter::repeat_n(OP_CODESEPARATOR, count as usize));
    let last_codesep_pos = prefix_opcodes + count - 1;
    push_pubkey(&mut tapscript, &pubkey);
    tapscript.push(OP_CHECKSIG);

    let (tx, spk, cb) = script_path_output(&tapscript);
    let sig_ok = sign(&tx, &spk, &tapscript, last_codesep_pos);
    let sig_wrong_pos = sign(&tx, &spk, &tapscript, last_codesep_pos - 1);

    let wit_ok = vec![sig_ok, tapscript.clone(), cb.clone()];
    let started = std::time::Instant::now();
    assert!(verify(&tx, &spk, &wit_ok));
    let elapsed = started.elapsed();
    assert!(
        elapsed.as_secs_f64() < 2.0,
        "50k OP_CODESEPARATOR tapscript took {:.3}s (quadratic regression)",
        elapsed.as_secs_f64()
    );
    let wit_wrong = vec![sig_wrong_pos, tapscript, cb];
    assert!(!verify(&tx, &spk, &wit_wrong));
}

#[test]
fn tapscript_deeply_nested_if_ladder_is_linear() {
    let depth = 50_000usize;
    let mut tapscript = Vec::with_capacity(depth * 3 + 16);
    for _ in 0..depth {
        tapscript.push(OP_1);
        tapscript.push(OP_IF);
    }
    // Inner OP_ELSE false branch followed by true outcome to verify false_count tracking.
    tapscript.push(OP_1);
    tapscript.push(OP_ELSE);
    tapscript.push(OP_0);
    tapscript.extend(std::iter::repeat_n(OP_ENDIF, depth));

    let (tx, spk, cb) = script_path_output(&tapscript);
    let wit = vec![tapscript, cb];
    let started = std::time::Instant::now();
    assert!(verify(&tx, &spk, &wit));
    let elapsed = started.elapsed();
    assert!(
        elapsed.as_secs_f64() < 2.0,
        "50k nested OP_IF/OP_ENDIF tapscript took {:.3}s (quadratic regression)",
        elapsed.as_secs_f64()
    );
}

#[test]
fn tapscript_many_outputs_single_input_reuses_bip341_precompute() {
    let pubkey = leaf_pubkey();
    let checks = 200usize;
    let mut tapscript = Vec::with_capacity(checks * 38 + 4_100);
    // Pad witness size so BIP342 validation weight (50 + witness_size) covers 200 * 50 = 10_000.
    for _ in 0..8 {
        tapscript.push(OP_PUSHDATA2);
        tapscript.extend_from_slice(&500u16.to_le_bytes());
        tapscript.resize(tapscript.len() + 500, 0xee);
        tapscript.push(OP_DROP);
    }
    // Keep stack tiny: start with [sig], duplicate before each CHECKSIGVERIFY.
    for _ in 0..checks {
        tapscript.push(blvm_consensus::opcodes::OP_DUP);
        push_pubkey(&mut tapscript, &pubkey);
        tapscript.push(OP_CHECKSIGVERIFY);
    }
    tapscript.push(OP_DROP);
    tapscript.push(OP_1);

    let (mut tx, spk, cb) = script_path_output(&tapscript);
    tx.outputs = (0..5_000u32)
        .map(|i| TransactionOutput {
            value: 1,
            script_pubkey: vec![OP_1, 0x04, i as u8, (i >> 8) as u8, 0, 0],
        })
        .collect();
    let sig = sign(&tx, &spk, &tapscript, 0xffff_ffff);
    let wit = vec![sig, tapscript, cb];

    let started = std::time::Instant::now();
    assert!(verify(&tx, &spk, &wit));
    let elapsed = started.elapsed();
    assert!(
        elapsed.as_secs_f64() < 3.0,
        "5k-output 200-sigop single-input tapscript took {:.3}s (BIP341 cache regression)",
        elapsed.as_secs_f64()
    );
}
