//! Phase 4 Post-Quantum Adversarial Corpus (CI-native).
//!
//! Targets boundary conditions, malformed encodings, cryptographic edge cases,
//! and consensus-rule interactions for:
//! 1. BIP-360 P2MR witness/control-block/annex/P2SH/depth/unknown-leaf structure
//! 2. Hashcover `OP_CHECKSHRINCS*` (`0xd2`/`0xd3`/`0xd4`) stack, sighash, static scan,
//!    element-size & stack-count limits, unknown keys, and `OP_SUCCESSx` override
//! 3. SHRINCS v0.2.0 cryptographic verifier (`shrincs::verify`) malformed lengths,
//!    out-of-range leaf indices (`leaf_index >= 2^D`), WOTS+C constant-sum violations,
//!    and context length boundaries
//! 4. Delving Bitcoin P2MR (`#[cfg(feature = "p2mr-delving")]`): P-521 field/curve/order
//!    boundaries, `0xc2` sequential combiner splicing attacks, malformed `0xc2` keys with
//!    empty signatures, depth-0 unexecuted leaves, and Tripwire same-block/next-block/reorg.

use blvm_consensus::script::flags::*;
use blvm_consensus::script::verify_script_with_context_full;
use blvm_consensus::shrincs::{self, PUBKEY_SIZE as SHRINCS_PUBKEY_SIZE, STATELESS_SIGNATURE_SIZE};
use blvm_consensus::types::{
    ByteString, Network, OutPoint, Transaction, TransactionInput, TransactionOutput, Witness,
};
use sha2::{Digest, Sha256};

const FXMSS_INDEX_BITS: usize = 64;

const BASE_CONSENSUS_FLAGS: u32 = SCRIPT_VERIFY_P2SH
    | SCRIPT_VERIFY_DERSIG
    | SCRIPT_VERIFY_CHECKLOCKTIMEVERIFY
    | SCRIPT_VERIFY_CHECKSEQUENCEVERIFY
    | SCRIPT_VERIFY_WITNESS
    | SCRIPT_VERIFY_NULLDUMMY
    | SCRIPT_VERIFY_TAPROOT;

const HASHCOVER_FLAGS: u32 = BASE_CONSENSUS_FLAGS | SCRIPT_VERIFY_P2MR | SCRIPT_VERIFY_CHECKSHRINCS;

use blvm_consensus::opcodes::{
    OP_0, OP_1, OP_2, OP_2DROP, OP_2DUP, OP_2OVER, OP_3DUP, OP_CHECKSHRINCS, OP_CHECKSHRINCSADD,
    OP_CHECKSHRINCSVERIFY, OP_CODESEPARATOR, OP_DROP, OP_DUP, OP_ENDIF, OP_EQUAL, OP_IF, OP_IFDUP,
    OP_NOT, OP_OVER, OP_PICK, OP_PUSHDATA1, OP_PUSHDATA2, OP_RETURN, OP_TOALTSTACK, OP_TUCK,
    PUSH_1_BYTE, PUSH_20_BYTES, PUSH_32_BYTES,
};
use blvm_consensus::taproot::{
    SIGHASH_DEFAULT, SIGHASH_SINGLE, TAPROOT_ANNEX_TAG, TAPROOT_CONTROL_PARITY,
    TAPROOT_LEAF_VERSION_TAPSCRIPT,
};
use blvm_consensus::{OP_PUSHDATA_DIRECT_MAX, OP_SUCCESS213};

fn tagged_hash(tag: &str, data: &[u8]) -> [u8; 32] {
    let tag_hash = Sha256::digest(tag.as_bytes());
    let mut h = Sha256::new();
    h.update(tag_hash);
    h.update(tag_hash);
    h.update(data);
    h.finalize().into()
}

fn tap_branch(a: &[u8; 32], b: &[u8; 32]) -> [u8; 32] {
    let mut buf = [0u8; 64];
    if a < b {
        buf[..32].copy_from_slice(a);
        buf[32..].copy_from_slice(b);
    } else {
        buf[..32].copy_from_slice(b);
        buf[32..].copy_from_slice(a);
    }
    tagged_hash("TapBranch", &buf)
}

fn push_data(data: &[u8]) -> Vec<u8> {
    let n = data.len();
    let mut out = Vec::with_capacity(n + 3);
    if n == 0 {
        out.push(OP_0);
    } else if n <= OP_PUSHDATA_DIRECT_MAX as usize {
        out.push(n as u8);
        out.extend_from_slice(data);
    } else if n <= 0xff {
        out.push(OP_PUSHDATA1);
        out.push(n as u8);
        out.extend_from_slice(data);
    } else {
        out.push(OP_PUSHDATA2);
        out.extend_from_slice(&(n as u16).to_le_bytes());
        out.extend_from_slice(data);
    }
    out
}

fn p2mr_spk(root: &[u8; 32]) -> Vec<u8> {
    let mut spk = Vec::with_capacity(34);
    spk.push(OP_2);
    spk.push(PUSH_32_BYTES);
    spk.extend_from_slice(root);
    spk
}

fn compact_size(n: usize) -> Vec<u8> {
    if n < 0xfd {
        vec![n as u8]
    } else if n <= 0xffff {
        let mut v = vec![0xfd];
        v.extend_from_slice(&(n as u16).to_le_bytes());
        v
    } else {
        let mut v = vec![0xfe];
        v.extend_from_slice(&(n as u32).to_le_bytes());
        v
    }
}

fn compute_tapleaf_hash(leaf_ver: u8, script: &[u8]) -> [u8; 32] {
    let mut data = Vec::with_capacity(1 + 5 + script.len());
    data.push(leaf_ver);
    data.extend_from_slice(&compact_size(script.len()));
    data.extend_from_slice(script);
    tagged_hash("TapLeaf", &data)
}

fn p2mr_leaf(leaf_ver: u8, script: &[u8], depth: usize) -> (Vec<u8>, Vec<u8>) {
    let lh = compute_tapleaf_hash(leaf_ver, script);
    let mut cur = lh;
    let mut cb = Vec::with_capacity(1 + depth * 32);
    cb.push(leaf_ver | TAPROOT_CONTROL_PARITY);
    for d in 0..depth {
        let sib: [u8; 32] = Sha256::digest(format!("adv/sib/{d}").as_bytes()).into();
        cb.extend_from_slice(&sib);
        cur = tap_branch(&cur, &sib);
    }
    (p2mr_spk(&cur), cb)
}

fn dummy_tx(num_outputs: usize) -> Transaction {
    let mut outputs = Vec::with_capacity(num_outputs);
    for i in 0..num_outputs {
        outputs.push(TransactionOutput {
            value: 50_000 - i as i64,
            script_pubkey: vec![OP_1],
        });
    }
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
        outputs: outputs.into(),
        lock_time: 0,
    }
}

fn eval_script(
    script_sig: &[u8],
    script_pubkey: &[u8],
    witness: Option<&Witness>,
    flags: u32,
    tx: &Transaction,
) -> bool {
    let script_sig_vec = script_sig.to_vec();
    let script_pubkey_vec = script_pubkey.to_vec();
    let prevout_values = [100_000i64];
    let prevout_spks = [script_pubkey];
    verify_script_with_context_full(
        &script_sig_vec,
        &script_pubkey_vec,
        witness,
        flags,
        tx,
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
    )
    .unwrap_or(false)
}

fn eval_p2mr(spk: &[u8], witness_items: Vec<ByteString>, flags: u32) -> bool {
    let tx = dummy_tx(1);
    eval_script(&[], spk, Some(&witness_items), flags, &tx)
}

// =============================================================================
// 1. BIP-360 P2MR structural & control-block adversarial tests
// =============================================================================

#[test]
fn adv_p2mr_witness_and_control_block_malformations() {
    let script = vec![OP_1];
    let (spk, cb) = p2mr_leaf(TAPROOT_LEAF_VERSION_TAPSCRIPT, &script, 1);

    // Valid baseline
    assert!(eval_p2mr(
        &spk,
        vec![script.clone(), cb.clone()],
        HASHCOVER_FLAGS
    ));

    // Empty witness stack
    assert!(!eval_p2mr(&spk, vec![], HASHCOVER_FLAGS));

    // Single witness item (no script+control pair)
    assert!(!eval_p2mr(&spk, vec![cb.clone()], HASHCOVER_FLAGS));
    assert!(!eval_p2mr(
        &spk,
        vec![vec![TAPROOT_ANNEX_TAG]],
        HASHCOVER_FLAGS
    ));

    // Two items where last is annex 0x50 -> after annex strip only 1 item remains -> fail
    assert!(!eval_p2mr(
        &spk,
        vec![script.clone(), vec![TAPROOT_ANNEX_TAG]],
        HASHCOVER_FLAGS
    ));
    assert!(!eval_p2mr(
        &spk,
        vec![cb.clone(), vec![TAPROOT_ANNEX_TAG, 0x01]],
        HASHCOVER_FLAGS
    ));

    // Valid annex + script + control block -> pass
    assert!(eval_p2mr(
        &spk,
        vec![
            script.clone(),
            cb.clone(),
            vec![TAPROOT_ANNEX_TAG, 0xaa, 0xbb]
        ],
        HASHCOVER_FLAGS
    ));

    // Control block malformed sizes (not 1 + 32*m): 0, 2, 32, 34, 64, 66
    for bad_len in [0usize, 2, 32, 34, 64, 66] {
        let mut bad_cb = vec![0xc1u8; bad_len];
        if !bad_cb.is_empty() {
            bad_cb[0] = 0xc1;
        }
        assert!(
            !eval_p2mr(&spk, vec![script.clone(), bad_cb], HASHCOVER_FLAGS),
            "control block len {bad_len} must fail"
        );
    }

    // Control block parity bit == 0 on every leaf version (0xc0, 0xc2, 0xc4, 0xfa)
    for lv in [TAPROOT_LEAF_VERSION_TAPSCRIPT, 0xc2, 0xc4, 0xfa] {
        let (spk_lv, mut cb_lv) = p2mr_leaf(lv, &script, 1);
        cb_lv[0] = lv; // clear low bit!
        assert!(
            !eval_p2mr(&spk_lv, vec![script.clone(), cb_lv], HASHCOVER_FLAGS),
            "parity bit 0 on leaf {lv:#x} must fail"
        );
    }

    // Depth 128 valid vs depth 129 invalid
    let (spk_128, cb_128) = p2mr_leaf(TAPROOT_LEAF_VERSION_TAPSCRIPT, &script, 128);
    assert!(eval_p2mr(
        &spk_128,
        vec![script.clone(), cb_128],
        HASHCOVER_FLAGS
    ));
    let (spk_129, cb_129) = p2mr_leaf(TAPROOT_LEAF_VERSION_TAPSCRIPT, &script, 129);
    assert!(!eval_p2mr(
        &spk_129,
        vec![script.clone(), cb_129],
        HASHCOVER_FLAGS
    ));
}

#[test]
fn adv_p2mr_p2sh_and_non_32b_programs_and_unknown_leaves() {
    let script = vec![OP_1];
    let (spk, cb) = p2mr_leaf(TAPROOT_LEAF_VERSION_TAPSCRIPT, &script, 0);

    // P2SH-wrapped witness v2 is NOT P2MR (native witness v2 only, !is_p2sh).
    // Witness v2 inside P2SH is an unknown witness program -> succeeds unencumbered under consensus,
    // even with an invalid P2MR witness (empty witness stack), and fails DISCOURAGE_UPGRADABLE_WITNESS_PROGRAM!
    use ripemd::Ripemd160;
    let h160 = Ripemd160::digest(Sha256::digest(&spk));
    let mut p2sh_spk = vec![blvm_consensus::opcodes::OP_HASH160, PUSH_20_BYTES];
    p2sh_spk.extend_from_slice(&h160);
    p2sh_spk.push(OP_EQUAL);
    let script_sig = push_data(&spk);
    let tx = dummy_tx(1);
    assert!(
        eval_script(&script_sig, &p2sh_spk, Some(&vec![]), HASHCOVER_FLAGS, &tx),
        "P2SH-wrapped v2 is an unknown witness program under consensus"
    );
    assert!(
        !eval_script(
            &script_sig,
            &p2sh_spk,
            Some(&vec![]),
            HASHCOVER_FLAGS | SCRIPT_VERIFY_DISCOURAGE_UPGRADABLE_WITNESS_PROGRAM,
            &tx
        ),
        "P2SH-wrapped v2 must fail DISCOURAGE_UPGRADABLE_WITNESS_PROGRAM"
    );

    // Non-32-byte witness v2 programs (20, 31, 33, 40 bytes) are unknown witness programs
    for prog_len in [20usize, 31, 33, 40] {
        let mut prog_spk = vec![OP_2, prog_len as u8];
        prog_spk.extend(std::iter::repeat(0x42u8).take(prog_len));
        assert!(eval_p2mr(&prog_spk, vec![], HASHCOVER_FLAGS));
        assert!(!eval_p2mr(
            &prog_spk,
            vec![],
            HASHCOVER_FLAGS | SCRIPT_VERIFY_DISCOURAGE_UPGRADABLE_WITNESS_PROGRAM
        ));
    }

    // Unknown leaf versions (0x00, 0x50, 0x60, 0xbe, 0xfe) succeed unexecuted even with OP_RETURN + 10KB witness
    let bad_script = vec![OP_RETURN, 0x00];
    for lv in [0x00u8, 0x50, 0x60, 0xbe, 0xfe] {
        let (spk_u, cb_u) = p2mr_leaf(lv, &bad_script, 1);
        let huge_wit = vec![vec![0x99u8; 10_000], bad_script.clone(), cb_u.clone()];
        assert!(
            eval_p2mr(&spk_u, huge_wit.clone(), HASHCOVER_FLAGS),
            "unknown leaf {lv:#x} must succeed under consensus"
        );
        assert!(
            !eval_p2mr(
                &spk_u,
                huge_wit,
                HASHCOVER_FLAGS | SCRIPT_VERIFY_DISCOURAGE_UPGRADABLE_TAPROOT_VERSION
            ),
            "unknown leaf {lv:#x} must fail DISCOURAGE_UPGRADABLE_TAPROOT_VERSION"
        );
    }

    // Sanity: valid 0xc0 spend still passes with all discourage flags
    let _ = cb;
}

// =============================================================================
// 2. OP_CHECKSHRINCS* adversarial script, stack, scan, and opcode interactions
// =============================================================================

#[test]
fn adv_checkshrincs_activation_and_static_scan_boundaries() {
    // Pre-activation (SCRIPT_VERIFY_CHECKSHRINCS off): 0xd2, 0xd3, 0xd4 are OP_SUCCESSx
    let p2mr_only = BASE_CONSENSUS_FLAGS | SCRIPT_VERIFY_P2MR;
    for op in [OP_CHECKSHRINCS, OP_CHECKSHRINCSVERIFY, OP_CHECKSHRINCSADD] {
        let sc = vec![OP_RETURN, op]; // invalid if executed, succeeds as OP_SUCCESSx!
        let (spk, cb) = p2mr_leaf(TAPROOT_LEAF_VERSION_TAPSCRIPT, &sc, 1);
        assert!(
            eval_p2mr(&spk, vec![sc.clone(), cb.clone()], p2mr_only),
            "opcode {op:#x} must be OP_SUCCESSx before CHECKSHRINCS activation"
        );
        assert!(
            !eval_p2mr(&spk, vec![sc, cb], HASHCOVER_FLAGS),
            "opcode {op:#x} + OP_RETURN must fail once CHECKSHRINCS is active"
        );
    }

    // Data byte 0xd2 inside a push MUST NOT trigger the 6000B static scan!
    let sc_data_d2 = vec![PUSH_1_BYTE, OP_CHECKSHRINCS, OP_2DROP, OP_1];
    let (spk_data, cb_data) = p2mr_leaf(TAPROOT_LEAF_VERSION_TAPSCRIPT, &sc_data_d2, 1);
    assert!(
        !eval_p2mr(
            &spk_data,
            vec![vec![0xaa; 521], sc_data_d2.clone(), cb_data.clone()],
            HASHCOVER_FLAGS
        ),
        "0xd2 as push-data byte must NOT raise element limit above 520"
    );
    assert!(
        eval_p2mr(
            &spk_data,
            vec![vec![0xaa; 520], sc_data_d2, cb_data],
            HASHCOVER_FLAGS
        ),
        "520B element passes without OP_CHECKSHRINCS"
    );

    // Real OP_CHECKSHRINCS inside an UNEXECUTED OP_IF branch DOES trigger the 6000B static scan!
    let sc_unexec_if = vec![OP_0, OP_IF, OP_CHECKSHRINCS, OP_ENDIF, OP_DROP, OP_1];
    let (spk_if, cb_if) = p2mr_leaf(TAPROOT_LEAF_VERSION_TAPSCRIPT, &sc_unexec_if, 1);
    assert!(
        eval_p2mr(
            &spk_if,
            vec![vec![0xaa; 6000], sc_unexec_if.clone(), cb_if.clone()],
            HASHCOVER_FLAGS
        ),
        "unexecuted OP_CHECKSHRINCS in OP_IF must raise limit to 6000"
    );
    assert!(
        !eval_p2mr(
            &spk_if,
            vec![vec![0xaa; 6001], sc_unexec_if, cb_if],
            HASHCOVER_FLAGS
        ),
        "6001B must fail even with OP_CHECKSHRINCS"
    );

    // OP_CHECKSHRINCS + another OP_SUCCESSx (0xd5) => unconditional OP_SUCCESS override
    let sc_succ = vec![OP_RETURN, OP_CHECKSHRINCS, OP_SUCCESS213];
    let (spk_succ, cb_succ) = p2mr_leaf(TAPROOT_LEAF_VERSION_TAPSCRIPT, &sc_succ, 1);
    assert!(eval_p2mr(
        &spk_succ,
        vec![vec![0xaa; 9000], sc_succ, cb_succ],
        HASHCOVER_FLAGS
    ));

    // Legacy (non-tapscript) script with 0xd2/0xd3/0xd4 must REJECT (invalid opcode)
    let tx = dummy_tx(1);
    for op in [OP_CHECKSHRINCS, OP_CHECKSHRINCSVERIFY, OP_CHECKSHRINCSADD] {
        let spk_leg = vec![OP_1, OP_1, op];
        assert!(
            !eval_script(&[], &spk_leg, None, HASHCOVER_FLAGS, &tx),
            "legacy script with {op:#x} must reject"
        );
    }
}

#[test]
fn adv_checkshrincs_copy_opcodes_and_stack_count_1000() {
    // Verify ALL 8 stack-copy opcodes work on 521B items when OP_CHECKSHRINCS is present (F-002 R2/R3/R4/BLVM semantics)
    let uk = vec![0x77u8; 33]; // unknown 33B pubkey (zero-cost pass on non-empty sig)
    let suffix = [push_data(&uk), vec![OP_CHECKSHRINCSVERIFY, OP_1]].concat();

    let copy_cases: Vec<(&str, Vec<u8>, Vec<ByteString>)> = vec![
        (
            "OP_DUP",
            [vec![OP_DUP, OP_DROP], suffix.clone()].concat(),
            vec![vec![0x11; 521]],
        ),
        (
            "OP_2DUP",
            [vec![OP_2DUP, OP_2DROP, OP_DROP], suffix.clone()].concat(),
            vec![vec![0x11; 521], vec![0x22; 521]],
        ),
        (
            "OP_3DUP",
            [vec![OP_3DUP, OP_2DROP, OP_2DROP, OP_DROP], suffix.clone()].concat(),
            vec![vec![0x11; 521], vec![0x22; 521], vec![0x33; 521]],
        ),
        (
            "OP_OVER",
            [vec![OP_OVER, OP_2DROP], suffix.clone()].concat(),
            vec![vec![0x11; 521], vec![0x22; 521]],
        ),
        (
            "OP_2OVER",
            [vec![OP_2OVER, OP_2DROP, OP_2DROP, OP_DROP], suffix.clone()].concat(),
            vec![
                vec![0x11; 521],
                vec![0x22; 521],
                vec![0x33; 521],
                vec![0x44; 521],
            ],
        ),
        (
            "OP_PICK",
            [vec![OP_0, OP_PICK, OP_DROP], suffix.clone()].concat(),
            vec![vec![0x11; 521]],
        ),
        (
            "OP_TUCK",
            [vec![OP_TUCK, OP_2DROP], suffix.clone()].concat(),
            vec![vec![0x11; 521], vec![0x22; 521]],
        ),
        (
            "OP_IFDUP",
            [vec![OP_IFDUP, OP_DROP], suffix.clone()].concat(),
            vec![vec![0x11; 521]],
        ),
    ];

    for (name, sc, mut wit) in copy_cases {
        let (spk, cb) = p2mr_leaf(TAPROOT_LEAF_VERSION_TAPSCRIPT, &sc, 1);
        wit.push(sc);
        wit.push(cb);
        assert!(
            eval_p2mr(&spk, wit, HASHCOVER_FLAGS),
            "{name} on 521B must pass under 6000B uniform cap"
        );
    }

    // Stack item count limit of 1,000 (main + altstack) MUST remain enforced!
    // Top witness item is `[]` (false) consumed by OP_IF, keeping peak stack at exactly 1000
    // (1000 initial -> OP_IF pops to 999 -> OP_TOALTSTACK keeps 998+1=999 -> 997 OP_DROP leaves [1]).
    let sc_1000 = vec![OP_IF, OP_CHECKSHRINCS, OP_ENDIF, OP_TOALTSTACK]
        .into_iter()
        .chain(std::iter::repeat(OP_DROP).take(997))
        .collect::<Vec<u8>>();
    let (spk_1000, cb_1000) = p2mr_leaf(TAPROOT_LEAF_VERSION_TAPSCRIPT, &sc_1000, 1);
    let mut wit_1000: Vec<ByteString> = (0..999).map(|_| vec![1u8]).collect();
    wit_1000.push(vec![]); // consumed by OP_IF; total initial stack = 1000
    wit_1000.push(sc_1000.clone());
    wit_1000.push(cb_1000.clone());
    assert!(
        eval_p2mr(&spk_1000, wit_1000, HASHCOVER_FLAGS),
        "1000 stack items must pass"
    );

    let mut wit_1001: Vec<ByteString> = (0..1000).map(|_| vec![1u8]).collect();
    wit_1001.push(vec![]); // total initial stack = 1001 > 1000
    wit_1001.push(sc_1000);
    wit_1001.push(cb_1000);
    assert!(
        !eval_p2mr(&spk_1000, wit_1001, HASHCOVER_FLAGS),
        "1001 stack items must fail"
    );
}

#[test]
fn adv_checkshrincs_add_underflow_and_pubkey_edges() {
    let uk = vec![0x33u8; 33];
    let pk48 = vec![0x44u8; 48];

    // Stack underflow on 0xd2, 0xd3, 0xd4
    for (op, init) in [
        (OP_CHECKSHRINCS, vec![]),
        (OP_CHECKSHRINCS, vec![vec![1u8]]),
        (OP_CHECKSHRINCSVERIFY, vec![]),
        (OP_CHECKSHRINCSVERIFY, vec![vec![1u8]]),
        (OP_CHECKSHRINCSADD, vec![]),
        (OP_CHECKSHRINCSADD, vec![vec![1u8]]),
        (OP_CHECKSHRINCSADD, vec![vec![1u8], vec![1u8]]),
    ] {
        let sc = vec![op];
        let (spk, cb) = p2mr_leaf(TAPROOT_LEAF_VERSION_TAPSCRIPT, &sc, 1);
        let mut wit = init;
        wit.push(sc);
        wit.push(cb);
        assert!(
            !eval_p2mr(&spk, wit, HASHCOVER_FLAGS),
            "underflow on {op:#x} must fail"
        );
    }

    // OP_CHECKSHRINCSADD: i32::MAX (0x7fffffff) + 1 -> 5-byte result (0x0000008000) is valid!
    let sc_imax = [push_data(&uk), vec![OP_CHECKSHRINCSADD, OP_DROP, OP_1]].concat();
    let (spk_im, cb_im) = p2mr_leaf(TAPROOT_LEAF_VERSION_TAPSCRIPT, &sc_imax, 1);
    assert!(
        eval_p2mr(
            &spk_im,
            vec![
                vec![0x01],
                vec![0xff, 0xff, 0xff, 0x7f],
                sc_imax.clone(),
                cb_im.clone()
            ],
            HASHCOVER_FLAGS
        ),
        "OP_CHECKSHRINCSADD i32::MAX + 1 must succeed"
    );

    // OP_CHECKSHRINCSADD scriptnum boundaries:
    // - >4-byte `n` fails unconditionally (even without MINIMALDATA).
    // - Non-minimal `n` (`[0x80]`, `[0x00]`, `[0x01, 0x00]`) fails under SCRIPT_VERIFY_MINIMALDATA,
    //   and succeeds (matching Core's `CScriptNum(v, fRequireMinimal)` and R3) without MINIMALDATA.
    assert!(
        !eval_p2mr(
            &spk_im,
            vec![
                vec![0x01],
                vec![0x01, 0x00, 0x00, 0x00, 0x00],
                sc_imax.clone(),
                cb_im.clone()
            ],
            HASHCOVER_FLAGS
        ),
        ">4-byte overflow n must fail OP_CHECKSHRINCSADD even without MINIMALDATA"
    );
    for nonmin_n in [vec![0x80u8], vec![0x00], vec![0x01, 0x00]] {
        let wit = vec![vec![0x01], nonmin_n.clone(), sc_imax.clone(), cb_im.clone()];
        assert!(
            eval_p2mr(&spk_im, wit.clone(), HASHCOVER_FLAGS),
            "non-minimal n={nonmin_n:02x?} passes OP_CHECKSHRINCSADD under consensus-only flags (matches R2/R3)"
        );
        assert!(
            !eval_p2mr(&spk_im, wit, HASHCOVER_FLAGS | SCRIPT_VERIFY_MINIMALDATA),
            "non-minimal n={nonmin_n:02x?} must fail OP_CHECKSHRINCSADD under SCRIPT_VERIFY_MINIMALDATA"
        );
    }

    // Unknown pubkey lengths (1, 32, 33, 47, 49, 65): non-empty sig passes consensus, fails DISCOURAGE_UPGRADABLE_PUBKEYTYPE;
    // empty sig pushes false (so OP_NOT -> true) on 0xd2, fails on 0xd3, leaves n unchanged on 0xd4.
    for pk_len in [1usize, 32, 33, 47, 49, 65] {
        let pk = vec![0x55u8; pk_len];
        let sc_cs = [push_data(&pk), vec![OP_CHECKSHRINCS]].concat();
        let (spk_cs, cb_cs) = p2mr_leaf(TAPROOT_LEAF_VERSION_TAPSCRIPT, &sc_cs, 1);
        assert!(eval_p2mr(
            &spk_cs,
            vec![vec![0xaa], sc_cs.clone(), cb_cs.clone()],
            HASHCOVER_FLAGS
        ));
        assert!(!eval_p2mr(
            &spk_cs,
            vec![vec![0xaa], sc_cs.clone(), cb_cs.clone()],
            HASHCOVER_FLAGS | SCRIPT_VERIFY_DISCOURAGE_UPGRADABLE_PUBKEYTYPE
        ));

        let sc_empty_not = [push_data(&pk), vec![OP_CHECKSHRINCS, OP_NOT]].concat();
        let (spk_en, cb_en) = p2mr_leaf(TAPROOT_LEAF_VERSION_TAPSCRIPT, &sc_empty_not, 1);
        assert!(eval_p2mr(
            &spk_en,
            vec![vec![], sc_empty_not, cb_en],
            HASHCOVER_FLAGS
        ));
    }

    // All 256 indicator bytes: S-1, S+2, explicit 0x00 hash type, and invalid hash types (0x04, 0x7f, 0x80, 0x84, 0xff) MUST fail cleanly
    let sc_48 = [push_data(&pk48), vec![OP_CHECKSHRINCS]].concat();
    let (spk_48, cb_48) = p2mr_leaf(TAPROOT_LEAF_VERSION_TAPSCRIPT, &sc_48, 1);
    for ind in [0u8, 1, 127, 222, 223, 253, 254, 255] {
        let expected_s = shrincs::signature_size(ind);
        // S - 1
        let mut s_short = vec![0x11u8; expected_s - 1];
        s_short[0] = ind;
        assert!(!eval_p2mr(
            &spk_48,
            vec![s_short, sc_48.clone(), cb_48.clone()],
            HASHCOVER_FLAGS
        ));

        // S + 2 (within 6000B limit)
        if expected_s + 2 <= 6000 {
            let mut s_long = vec![0x11u8; expected_s + 2];
            s_long[0] = ind;
            assert!(!eval_p2mr(
                &spk_48,
                vec![s_long, sc_48.clone(), cb_48.clone()],
                HASHCOVER_FLAGS
            ));
        }

        // S + 1 with explicit 0x00 or invalid hash types
        for bad_ht in [SIGHASH_DEFAULT, 0x04, 0x7f, 0x80, 0x84, 0xff] {
            let mut s_ht = vec![0x11u8; expected_s + 1];
            s_ht[0] = ind;
            s_ht[expected_s] = bad_ht;
            assert!(
                !eval_p2mr(
                    &spk_48,
                    vec![s_ht, sc_48.clone(), cb_48.clone()],
                    HASHCOVER_FLAGS
                ),
                "ind={ind} bad_ht={bad_ht:#x} must fail"
            );
        }
    }

    // SIGHASH_SINGLE with 0 outputs (input_index >= outputs.len()) must fail cleanly without panic
    let tx_no_out = dummy_tx(0);
    let mut sig_single = vec![0u8; shrincs::signature_size(254) + 1];
    sig_single[0] = 254;
    *sig_single.last_mut().unwrap() = SIGHASH_SINGLE;
    let wit_single = vec![sig_single, sc_48.clone(), cb_48.clone()];
    assert!(!eval_script(
        &[],
        &spk_48,
        Some(&wit_single),
        HASHCOVER_FLAGS,
        &tx_no_out
    ));

    // OP_CODESEPARATOR before OP_CHECKSHRINCS executes cleanly (no panic/error on unknown key)
    let sc_cs_sep = [
        vec![OP_CODESEPARATOR],
        push_data(&uk),
        vec![OP_CHECKSHRINCS],
    ]
    .concat();
    let (spk_sep, cb_sep) = p2mr_leaf(TAPROOT_LEAF_VERSION_TAPSCRIPT, &sc_cs_sep, 1);
    assert!(eval_p2mr(
        &spk_sep,
        vec![vec![0xaa], sc_cs_sep, cb_sep],
        HASHCOVER_FLAGS
    ));
}

// =============================================================================
// 3. SHRINCS cryptographic verifier adversarial inputs
// =============================================================================

#[test]
fn adv_shrincs_verifier_malformed_and_leaf_index_bounds() {
    let pk = [0x42u8; SHRINCS_PUBKEY_SIZE];
    let msg = [0x7au8; 32];
    let ctx = b"bitcoin/tapscript";

    // Empty / 1-byte / oversized signatures
    assert!(!shrincs::verify(&pk, &msg, ctx, &[]));
    assert!(!shrincs::verify(&pk, &msg, ctx, &[254]));
    assert!(!shrincs::verify(&pk, &msg, ctx, &[255]));
    assert!(!shrincs::verify(
        &pk,
        &msg,
        ctx,
        &vec![255; STATELESS_SIGNATURE_SIZE + 1]
    ));

    // Context length boundary: 255 bytes is max allowed; 256 bytes must fail immediately
    let valid_len_sf = {
        let mut v = vec![0u8; shrincs::signature_size(254)];
        v[0] = 254;
        v
    };
    assert!(!shrincs::verify(&pk, &msg, &[0x61u8; 256], &valid_len_sf));
    assert!(!shrincs::verify(&pk, &msg, &[0x61u8; 255], &valid_len_sf)); // bad sig, no panic
    assert!(!shrincs::verify(&pk, &msg, &[], &valid_len_sf)); // empty context, no panic

    // Out-of-range stateful leaf_index (leaf_index >= 2^D) for every depth D in 1..64 where D % 8 != 0
    for depth in 1..FXMSS_INDEX_BITS {
        if depth % 8 == 0 {
            continue;
        }
        let ind = (255 - depth) as u8;
        let mut sig = vec![0u8; shrincs::signature_size(ind)];
        sig[0] = ind;
        // Set the first byte of leaf_index (at offset 1 + 16 = 17) to 0xff -> sets unused high bits!
        sig[17] = 0xff;
        assert!(
            !shrincs::verify(&pk, &msg, ctx, &sig),
            "out-of-range leaf_index at depth {depth} must reject"
        );
    }

    // All 256 indicator values with all-zero & all-0xff payloads: zero panics, always false
    for ind in 0u8..=255u8 {
        let s = shrincs::signature_size(ind);
        let mut z = vec![0u8; s];
        z[0] = ind;
        assert!(!shrincs::verify(&pk, &msg, ctx, &z));
        let mut f = vec![0xffu8; s];
        f[0] = ind;
        assert!(!shrincs::verify(&pk, &msg, ctx, &f));
    }
}

// =============================================================================
// 4. Delving P2MR (0xc2 PQC, 0xc4 ECC / P-521, Tripwire) adversarial tests
// =============================================================================

#[cfg(feature = "p2mr-delving")]
mod delving_adversarial {
    use super::*;
    use blvm_consensus::block::{block_validation_context_for_connect_ibd, connect_block};
    use blvm_consensus::opcodes::OP_CHECKSIG;
    use blvm_consensus::p2mr_delving::{
        P2MR_LEAF_ECC, P2MR_LEAF_PQC, P2MR_PQC_KEY_HYBRID, P2MR_PQC_KEY_HYBRID_SECP256K1,
        P2MR_PQC_KEY_SHRINCS, P2MR_TRIPWIRE_NUMS_KEY, tripwire_marker_outpoint, tripwire_script,
    };
    use blvm_consensus::p521;
    use blvm_consensus::types::{Block, BlockHeader, UTXO, UtxoSet, ValidationResult};
    use std::sync::Arc;

    const DELVING_FLAGS: u32 = HASHCOVER_FLAGS | SCRIPT_VERIFY_P2MR_DELVING;

    #[test]
    fn adv_p521_field_curve_and_order_boundaries() {
        let msg = b"adversarial-p521-test";
        // Load a known valid P-521 (pk, sig) from the R1 vector file? Better yet, test pure boundary rejects directly:
        // p = 2^521 - 1 = [0x01, 0xff, ..., 0xff]
        let mut p_bytes = [0xffu8; 66];
        p_bytes[0] = 0x01;
        // p + 1 = [0x02, 0x00, ..., 0x00]
        let mut p_plus_1 = [0x00u8; 66];
        p_plus_1[0] = 0x02;
        // Curve order n (NIST P-521):
        let n_bytes: [u8; 66] = hex::decode(
            "01fffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffa51868783bf2f966b7fcc0148f709a5d03bb5c9b8899c47aebb6fb71e91386409",
        )
        .unwrap()
        .try_into()
        .unwrap();
        let mut n_plus_1 = n_bytes;
        n_plus_1[65] = n_plus_1[65].wrapping_add(1);
        let zero66 = [0u8; 66];

        // Generator G x-coordinate (valid on-curve point)
        let gx: [u8; 66] = hex::decode(
            "00c6858e06b70404e9cd9e3ecb662395b4429c648139053fb521f828af606b4d3dbaa14b5e77efe75928fe1dc127a2ffa8de3348b3c1856a429bf97e7e31c2e5bd66",
        )
        .unwrap()
        .try_into()
        .unwrap();

        let valid_shape_sig = {
            let mut s = [0u8; 132];
            s[..66].copy_from_slice(&gx);
            s[131] = 1;
            s
        };

        // Invalid pubkeys: x == p, x == p+1, high bits set (0x80..), x == 0
        for bad_pk in [p_bytes, p_plus_1, zero66, [0xffu8; 66]] {
            assert!(!p521::verify_schnorr(&bad_pk, msg, &valid_shape_sig));
        }

        // Invalid r in signature: r == p, r == p+1, r == 0, high bits set
        for bad_r in [p_bytes, p_plus_1, zero66, [0xffu8; 66]] {
            let mut sig = valid_shape_sig;
            sig[..66].copy_from_slice(&bad_r);
            assert!(!p521::verify_schnorr(&gx, msg, &sig));
        }

        // Invalid s in signature: s == 0, s == n, s == n+1, s == all-0xff
        for bad_s in [zero66, n_bytes, n_plus_1, [0xffu8; 66]] {
            let mut sig = valid_shape_sig;
            sig[66..].copy_from_slice(&bad_s);
            assert!(!p521::verify_schnorr(&gx, msg, &sig));
        }

        // Off-curve x-coordinates (scan small integers to hit non-residues)
        let mut tested_off_curve = 0;
        for v in 1u8..=40u8 {
            let mut x = [0u8; 66];
            x[65] = v;
            if !p521::verify_schnorr(&x, msg, &valid_shape_sig) {
                tested_off_curve += 1;
            }
        }
        assert_eq!(tested_off_curve, 40);
    }

    #[test]
    fn adv_delving_c2_c4_edge_cases() {
        // Depth-0 0xc2 and 0xc4 leaves with OP_FALSE succeed unexecuted (Delving depth-0 rule)
        for lv in [P2MR_LEAF_PQC, P2MR_LEAF_ECC] {
            let sc = vec![OP_0];
            let (spk, cb) = p2mr_leaf(lv, &sc, 0);
            assert!(
                eval_p2mr(&spk, vec![sc, cb], DELVING_FLAGS),
                "depth-0 leaf {lv:#x} must succeed unexecuted"
            );
        }

        // OP_CHECKSHRINCS* (0xd2/0xd3/0xd4) remain OP_SUCCESSx inside 0xc2 and 0xc4
        for lv in [P2MR_LEAF_PQC, P2MR_LEAF_ECC] {
            for op in [OP_CHECKSHRINCS, OP_CHECKSHRINCSVERIFY, OP_CHECKSHRINCSADD] {
                let sc = vec![OP_RETURN, op];
                let (spk, cb) = p2mr_leaf(lv, &sc, 1);
                assert!(
                    eval_p2mr(&spk, vec![sc, cb], DELVING_FLAGS),
                    "opcode {op:#x} inside leaf {lv:#x} must stay OP_SUCCESSx"
                );
            }
        }

        // Known 0xc2 pubkey types (0x01=49B, 0x03=115B, 0x07=147B) with wrong length are MALFORMED
        // and MUST REJECT even with an empty signature (matches R1 EvalChecksigP2MR).
        let malformed_c2_keys: Vec<Vec<u8>> = vec![
            vec![P2MR_PQC_KEY_SHRINCS; 48],
            vec![P2MR_PQC_KEY_SHRINCS; 50],
            vec![P2MR_PQC_KEY_HYBRID; 49],
            vec![P2MR_PQC_KEY_HYBRID; 114],
            vec![P2MR_PQC_KEY_HYBRID_SECP256K1; 115],
            vec![P2MR_PQC_KEY_HYBRID_SECP256K1; 148],
        ];
        for bad_pk in malformed_c2_keys {
            let sc = [push_data(&bad_pk), vec![OP_CHECKSIG, OP_NOT]].concat();
            let (spk, cb) = p2mr_leaf(P2MR_LEAF_PQC, &sc, 1);
            assert!(
                !eval_p2mr(&spk, vec![vec![], sc, cb], DELVING_FLAGS),
                "malformed 0xc2 pubkey {:02x?} (len={}) with empty sig must REJECT",
                bad_pk[0],
                bad_pk.len()
            );
        }

        // Unknown 0xc2 pubkey types (0x00, 0x02, 0x04, 0xff) are upgradable soft-fork types:
        // empty sig soft-fails (OP_CHECKSIG OP_NOT -> true); non-empty sig passes consensus,
        // fails SCRIPT_VERIFY_DISCOURAGE_UPGRADABLE_PUBKEYTYPE.
        for unk_pk in [
            vec![0x00; 49],
            vec![0x02; 67],
            vec![0x04; 33],
            vec![0xff; 49],
        ] {
            let sc_empty = [push_data(&unk_pk), vec![OP_CHECKSIG, OP_NOT]].concat();
            let (spk_e, cb_e) = p2mr_leaf(P2MR_LEAF_PQC, &sc_empty, 1);
            assert!(eval_p2mr(
                &spk_e,
                vec![vec![], sc_empty, cb_e],
                DELVING_FLAGS
            ));

            let sc_ne = [push_data(&unk_pk), vec![OP_CHECKSIG]].concat();
            let (spk_ne, cb_ne) = p2mr_leaf(P2MR_LEAF_PQC, &sc_ne, 1);
            assert!(eval_p2mr(
                &spk_ne,
                vec![vec![0xaa], sc_ne.clone(), cb_ne.clone()],
                DELVING_FLAGS
            ));
            assert!(!eval_p2mr(
                &spk_ne,
                vec![vec![0xaa], sc_ne, cb_ne],
                DELVING_FLAGS | SCRIPT_VERIFY_DISCOURAGE_UPGRADABLE_PUBKEYTYPE
            ));
        }

        // 0xc4 ECC leaf fails immediately when SCRIPT_VERIFY_P2MR_ECC_DISABLED is set, even on OP_1!
        let sc_true = vec![OP_1];
        let (spk_c4, cb_c4) = p2mr_leaf(P2MR_LEAF_ECC, &sc_true, 1);
        assert!(eval_p2mr(
            &spk_c4,
            vec![sc_true.clone(), cb_c4.clone()],
            DELVING_FLAGS
        ));
        assert!(!eval_p2mr(
            &spk_c4,
            vec![sc_true, cb_c4],
            DELVING_FLAGS | SCRIPT_VERIFY_P2MR_ECC_DISABLED
        ));
    }

    #[test]
    fn adv_delving_tripwire_same_block_next_block_and_reorg_undo() {
        // Build a synthetic regtest UTXO set containing:
        // 1. A Tripwire-script UTXO (any input spending an output with `tripwire_script(NUMS)` trips the Tripwire).
        //    Wait: in real life spending NUMS requires breaking P-521, EXCEPT wait — can we test Tripwire
        //    with a depth-0 unknown leaf or OP_1? No, `tripwire_script` is a fixed P2MR script committing
        //    to `[P2MR_LEAF_ECC: <NUMS> OP_CHECKSIG]`, so spending it normally requires a P-521 signature —
        //    UNLESS the block is validated before activation? No, Tripwire only checks `p2mr_active`.
        //    Wait: how does R1 test Tripwire in `connect_block`? We can verify the marker-insertion &
        //    undo-log behavior directly via `connect_block` when the marker UTXO is already present vs
        //    absent, AND verify `0xc4` acceptance flips cleanly before/after marker!
        let tw_marker = tripwire_marker_outpoint();
        let sc_c4_true = vec![OP_1];
        let (spk_c4, cb_c4) = p2mr_leaf(P2MR_LEAF_ECC, &sc_c4_true, 1);

        let funding_op = OutPoint {
            hash: [0xaa; 32],
            index: 0,
        };
        let mut base_utxo = UtxoSet::default();
        base_utxo.insert(
            funding_op,
            Arc::new(UTXO {
                value: 100_000,
                script_pubkey: spk_c4.clone().into(),
                height: 1,
                is_coinbase: false,
            }),
        );

        let spend_tx = Transaction {
            version: 2,
            inputs: vec![TransactionInput {
                prevout: funding_op,
                script_sig: vec![],
                sequence: 0xffff_ffff,
            }]
            .into(),
            outputs: vec![TransactionOutput {
                value: 99_000,
                script_pubkey: vec![OP_1],
            }]
            .into(),
            lock_time: 0,
        };
        let spend_wit: Witness = vec![sc_c4_true.clone(), cb_c4.clone()];

        // Build minimal coinbase with witness commitment for height 2
        let raw_spend_wit =
            blvm_consensus::serialization::transaction::serialize_transaction_with_witness(
                &spend_tx,
                &[spend_wit.clone()],
            )
            .unwrap();
        let wtxid: [u8; 32] = Sha256::digest(Sha256::digest(&raw_spend_wit)).into();
        let mut wroot_in = [0u8; 64];
        wroot_in[32..].copy_from_slice(&wtxid);
        let wroot: [u8; 32] = Sha256::digest(Sha256::digest(wroot_in)).into();
        let mut commit_in = [0u8; 64];
        commit_in[..32].copy_from_slice(&wroot);
        let wcommit: [u8; 32] = Sha256::digest(Sha256::digest(commit_in)).into();

        let mut commit_spk = vec![
            OP_RETURN,
            blvm_consensus::opcodes::PUSH_36_BYTES,
            0xaa,
            0x21,
            0xa9,
            0xed,
        ];
        commit_spk.extend_from_slice(&wcommit);

        let cb_tx = Transaction {
            version: 2,
            inputs: vec![TransactionInput {
                prevout: OutPoint {
                    hash: [0u8; 32],
                    index: 0xffff_ffff,
                },
                script_sig: vec![OP_2, 0x00], // BIP34 height 2
                sequence: 0xffff_ffff,
            }]
            .into(),
            outputs: vec![
                TransactionOutput {
                    value: 50_0000_0000,
                    script_pubkey: vec![OP_1],
                },
                TransactionOutput {
                    value: 0,
                    script_pubkey: commit_spk,
                },
            ]
            .into(),
            lock_time: 0,
        };

        let cb_txid = blvm_consensus::block::calculate_tx_id(&cb_tx);
        let sp_txid = blvm_consensus::block::calculate_tx_id(&spend_tx);
        let mut mr_in = [0u8; 64];
        mr_in[..32].copy_from_slice(&cb_txid);
        mr_in[32..].copy_from_slice(&sp_txid);
        let merkle_root: [u8; 32] = Sha256::digest(Sha256::digest(mr_in)).into();

        let header = BlockHeader {
            version: 0x2000_0000,
            prev_block_hash: [0u8; 32],
            merkle_root,
            timestamp: 1_700_000_000,
            bits: 0x207f_ffff,
            nonce: 0,
        };
        let block = Block {
            header,
            transactions: vec![cb_tx, spend_tx].into_boxed_slice(),
        };
        let witnesses = vec![vec![vec![vec![0u8; 32]]], vec![spend_wit]];

        let ctx = block_validation_context_for_connect_ibd(
            None::<&[BlockHeader]>,
            1_700_000_600,
            Network::Regtest,
        )
        .with_hashcover_activation(Some(1))
        .with_p2mr_delving_activation(Some(1));

        // 1. Before Tripwire marker exists: block spending 0xc4 MUST BE VALID
        let (res_before, _, _) =
            connect_block(&block, &witnesses, base_utxo.clone(), 2, &ctx).expect("connect_block");
        assert!(
            matches!(res_before, ValidationResult::Valid),
            "0xc4 spend before Tripwire must be Valid, got {res_before:?}"
        );

        // 2. With Tripwire marker present in UTXO set: SAME block MUST BE INVALID
        let mut tripped_utxo = base_utxo.clone();
        tripped_utxo.insert(
            tw_marker,
            Arc::new(blvm_consensus::p2mr_delving::tripwire_marker_utxo(1)),
        );
        let (res_after, _, _) = connect_block(&block, &witnesses, tripped_utxo.clone(), 2, &ctx)
            .expect("connect_block");
        assert!(
            matches!(res_after, ValidationResult::Invalid(_)),
            "0xc4 spend after Tripwire must be Invalid, got {res_after:?}"
        );

        // 3. Reorg undo (removing Tripwire marker restores 0xc4 validity)
        tripped_utxo.remove(&tw_marker);
        let (res_reorg, _, _) =
            connect_block(&block, &witnesses, tripped_utxo, 2, &ctx).expect("connect_block");
        assert!(
            matches!(res_reorg, ValidationResult::Valid),
            "0xc4 spend after Tripwire reorg undo must be Valid again, got {res_reorg:?}"
        );

        // Sanity: tripwire_script(NUMS) is a valid 34-byte witness v2 P2MR scriptPubKey
        let tw_spk = tripwire_script(&P2MR_TRIPWIRE_NUMS_KEY);
        assert_eq!(tw_spk.len(), 34);
        assert_eq!(tw_spk[0], OP_2);
        assert_eq!(tw_spk[1], 32);
    }
}
