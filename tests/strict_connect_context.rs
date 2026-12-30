//! `BlockValidationContext::strict` and the public `disconnect_block`, as an
//! outside caller uses them.

use blvm_consensus::bip_validation::encode_bip34_coinbase_script;
use blvm_consensus::bip113::get_median_time_past;
use blvm_consensus::block::{
    BlockValidationContext, StrictConnectInputs, calculate_tx_id, connect_block, genesis_block,
};
use blvm_consensus::constants::MAX_FUTURE_BLOCK_TIME;
use blvm_consensus::mining::calculate_merkle_root;
use blvm_consensus::reorganization::disconnect_block;
use blvm_consensus::segwit::Witness;
use blvm_consensus::types::{Bip54BoundaryTimestamps, Network};
use blvm_consensus::{
    Block, BlockHeader, OutPoint, Transaction, TransactionInput, TransactionOutput, UTXO, UtxoSet,
    ValidationResult,
};
use std::sync::Arc;

const MTP: u64 = 1_700_000_000;
const NOW: u64 = MTP + 600;
const REGTEST_BITS: u64 = 0x207f_ffff;

fn inputs(network: Network, height: u64, bits: u64) -> StrictConnectInputs {
    StrictConnectInputs {
        height,
        network,
        network_time: NOW,
        median_time_past: MTP,
        difficulty_ancestor: Arc::new(move |h| (h < height).then_some((bits, MTP))),
        sequence_prev_mtp: Arc::new(move |h| (h < height).then_some(MTP)),
        bip34_hash_matches: false,
        signet_challenge: None,
        bip54_activation_override: None,
        bip54_boundary: None,
    }
}

fn regtest(height: u64) -> StrictConnectInputs {
    inputs(Network::Regtest, height, REGTEST_BITS)
}

fn strict(inputs: StrictConnectInputs) -> BlockValidationContext {
    BlockValidationContext::strict(inputs).expect("strict context")
}

fn assert_refused(inputs: StrictConnectInputs, needle: &str) {
    match BlockValidationContext::strict(inputs) {
        Ok(_) => panic!("strict context accepted inputs without {needle}"),
        Err(err) => assert!(err.to_string().contains(needle), "unexpected error: {err}"),
    }
}

fn coinbase(height: u64) -> Transaction {
    Transaction {
        version: 1,
        inputs: vec![TransactionInput {
            prevout: OutPoint {
                hash: [0; 32],
                index: 0xffff_ffff,
            },
            script_sig: encode_bip34_coinbase_script(height).into(),
            sequence: 0xffff_ffff,
        }]
        .into(),
        outputs: vec![TransactionOutput {
            value: 5_000_000_000,
            script_pubkey: vec![0x51].into(),
        }]
        .into(),
        lock_time: 0,
    }
}

fn spend(prevout: OutPoint, values: &[i64]) -> Transaction {
    Transaction {
        version: 1,
        inputs: vec![TransactionInput {
            prevout,
            script_sig: vec![0x51].into(),
            sequence: 0xffff_ffff,
        }]
        .into(),
        outputs: values
            .iter()
            .map(|&value| TransactionOutput {
                value,
                script_pubkey: vec![0x51].into(),
            })
            .collect::<Vec<_>>()
            .into(),
        lock_time: 0,
    }
}

fn block(txs: Vec<Transaction>, timestamp: u64) -> Block {
    let mut block = Block {
        header: BlockHeader {
            version: 4,
            prev_block_hash: [1; 32],
            merkle_root: calculate_merkle_root(&txs).unwrap(),
            timestamp,
            bits: REGTEST_BITS,
            nonce: 0,
        },
        transactions: txs.into(),
    };
    blvm_consensus::pow::meet_regtest_proof_of_work(&mut block.header);
    block
}

fn witnesses(block: &Block) -> Vec<Vec<Witness>> {
    block
        .transactions
        .iter()
        .map(|t| vec![Vec::new(); t.inputs.len()])
        .collect()
}

fn connect(block: &Block, height: u64, ctx: &BlockValidationContext) -> ValidationResult {
    connect_block(block, &witnesses(block), UtxoSet::default(), height, ctx)
        .unwrap()
        .0
}

fn assert_valid(result: ValidationResult) {
    assert!(matches!(result, ValidationResult::Valid), "{result:?}");
}

fn assert_invalid(result: ValidationResult, needle: &str) {
    match result {
        ValidationResult::Invalid(reason) => {
            assert!(reason.contains(needle), "unexpected reject: {reason}")
        }
        ValidationResult::Valid => panic!("block was accepted, expected {needle}"),
    }
}

#[test]
fn zero_network_time_is_refused() {
    for height in [0, 20] {
        let mut i = regtest(height);
        i.network_time = 0;
        assert_refused(i, "network_time");
    }
}

#[test]
fn zero_median_time_past_is_refused() {
    let mut i = regtest(20);
    i.median_time_past = 0;
    assert_refused(i, "median_time_past");
}

#[test]
fn missing_parent_ancestor_is_refused() {
    let mut i = regtest(20);
    i.difficulty_ancestor = Arc::new(|h| (h < 19).then_some((REGTEST_BITS, MTP)));
    assert_refused(i, "difficulty_ancestor");
}

#[test]
fn missing_bip54_boundary_is_refused_where_needed() {
    for height in [2015, 2016, 4031, 4032] {
        let mut i = regtest(height);
        i.bip54_activation_override = Some(1);
        assert_refused(i, "bip54_boundary");

        let mut i = regtest(height);
        i.bip54_activation_override = Some(1);
        i.bip54_boundary = Some(Bip54BoundaryTimestamps {
            timestamp_n_minus_1: MTP,
            timestamp_n_minus_2015: MTP - 1000,
        });
        assert!(strict(i).bip54_boundary.is_some());

        // Inactive BIP54 needs no boundary.
        strict(regtest(height));
    }
    let mut i = regtest(2017);
    i.bip54_activation_override = Some(1);
    strict(i);
}

#[test]
fn every_input_reaches_the_context() {
    let mut i = inputs(Network::Mainnet, 300_000, 0x1d00_ffff);
    i.bip34_hash_matches = true;
    i.signet_challenge = Some(vec![0x51]);
    let ctx = strict(i);
    let time = ctx.time_context.expect("time context");
    assert_eq!((time.network_time, time.median_time_past), (NOW, MTP));
    assert_eq!(ctx.network_time, NOW);
    assert_eq!(ctx.network, Network::Mainnet);
    assert!(ctx.difficulty_ancestor.is_some());
    assert!(ctx.sequence_prev_mtp.is_some());
    assert!(ctx.bip34_hash_matches);
    assert_eq!(ctx.signet_challenge, Some(vec![0x51]));
}

#[test]
fn height_zero_needs_no_history() {
    for network in [Network::Mainnet, Network::Regtest] {
        let mut i = inputs(network, 0, REGTEST_BITS);
        i.median_time_past = 0;
        assert_valid(connect(&genesis_block(network), 0, &strict(i)));
    }
}

#[test]
fn height_below_eleven_uses_the_short_window() {
    let height = 5;
    let mut header = genesis_block(Network::Regtest).header.clone();
    let window: Vec<BlockHeader> = (0..height)
        .map(|n| {
            header.timestamp = MTP + n * 10;
            header.clone()
        })
        .collect();
    let mtp = get_median_time_past(&window);
    assert_eq!(mtp, MTP + 20);
    let mut i = regtest(height);
    i.median_time_past = mtp;
    let ctx = strict(i);
    assert_valid(connect(
        &block(vec![coinbase(height)], mtp + 1),
        height,
        &ctx,
    ));
    assert_invalid(
        connect(&block(vec![coinbase(height)], mtp), height, &ctx),
        "Invalid block header",
    );
}

#[test]
fn mainnet_rejects_regtest_bits() {
    let ctx = strict(inputs(Network::Mainnet, 100, 0x1d00_ffff));
    let b = block(vec![coinbase(100)], MTP + 1);
    assert_eq!(b.header.bits, 0x207f_ffff);
    assert_invalid(connect(&b, 100, &ctx), "required work");
}

#[test]
fn timestamp_at_or_below_median_time_past_is_rejected() {
    let ctx = strict(regtest(20));
    for ts in [MTP - 1, MTP] {
        assert_invalid(
            connect(&block(vec![coinbase(20)], ts), 20, &ctx),
            "Invalid block header",
        );
    }
    assert_valid(connect(&block(vec![coinbase(20)], MTP + 1), 20, &ctx));
}

#[test]
fn timestamp_past_future_limit_is_rejected() {
    let ctx = strict(regtest(20));
    let limit = NOW + MAX_FUTURE_BLOCK_TIME;
    assert_valid(connect(&block(vec![coinbase(20)], limit), 20, &ctx));
    assert_invalid(
        connect(&block(vec![coinbase(20)], limit + 1), 20, &ctx),
        "Invalid block header",
    );
}

fn round_trip(block: &Block, height: u64, before: UtxoSet) -> UtxoSet {
    let ctx = strict(regtest(height));
    let (result, after, undo) =
        connect_block(block, &witnesses(block), before.clone(), height, &ctx).unwrap();
    assert_valid(result);
    assert_ne!(after, before);
    let restored = disconnect_block(block, &undo, after.clone(), height).unwrap();
    assert_eq!(restored, before);
    after
}

fn funded(prevout: OutPoint) -> UtxoSet {
    let coin = Arc::new(UTXO {
        value: 10_000,
        script_pubkey: vec![0x51].into(),
        height: 1,
        is_coinbase: false,
    });
    let mut set = UtxoSet::default();
    set.insert(prevout, Arc::clone(&coin));
    set.insert(
        OutPoint {
            hash: [0x99; 32],
            index: 3,
        },
        coin,
    );
    set
}

#[test]
fn connect_then_disconnect_restores_the_set() {
    let prevout = OutPoint {
        hash: [0x42; 32],
        index: 0,
    };
    let b = block(vec![coinbase(20), spend(prevout, &[9_000])], MTP + 1);
    round_trip(&b, 20, funded(prevout));
}

#[test]
fn connect_then_disconnect_restores_after_same_block_spend() {
    let prevout = OutPoint {
        hash: [0x42; 32],
        index: 0,
    };
    let parent = spend(prevout, &[6_000, 3_000]);
    let inner = OutPoint {
        hash: calculate_tx_id(&parent),
        index: 1,
    };
    let child = spend(inner, &[2_500]);
    let b = block(vec![coinbase(20), parent, child], MTP + 1);
    let after = round_trip(&b, 20, funded(prevout));
    assert!(!after.contains_key(&inner));
}

// Lookup failures.

type Outcome = blvm_consensus::error::Result<ValidationResult>;

const MAINNET_BITS: u64 = 0x1d00_ffff;

/// `connect_block` and every IBD variant on the same inputs.
fn connect_every_way(
    block: &Block,
    utxos: &UtxoSet,
    height: u64,
    ctx: &BlockValidationContext,
) -> Vec<Outcome> {
    use blvm_consensus::block::{
        connect_block_ibd, connect_block_ibd_flat, connect_block_ibd_flat_with_undo,
        connect_block_ibd_with_undo,
    };
    let w = witnesses(block);
    let wire =
        blvm_consensus::serialization::block::serialize_block_with_witnesses(block, &w, true);
    let flat = Arc::new(blvm_primitives::FlatBlock::parse(Arc::from(wire)).unwrap());
    let shared = || Some(Arc::new(block.clone()));
    vec![
        connect_block(block, &w, utxos.clone(), height, ctx).map(|r| r.0),
        connect_block_ibd(
            block,
            &w,
            utxos.clone(),
            height,
            ctx,
            None,
            None,
            shared(),
            None,
            None,
        )
        .map(|r| r.0),
        connect_block_ibd_with_undo(
            block,
            &w,
            UtxoSet::default(),
            height,
            ctx,
            None,
            None,
            shared(),
            None,
            None,
            Some(utxos),
            false,
            false,
        )
        .map(|r| r.0),
        connect_block_ibd_flat_with_undo(
            &flat,
            UtxoSet::default(),
            height,
            ctx,
            None,
            None,
            None,
            Some(utxos),
            false,
            false,
        )
        .map(|r| r.0),
        connect_block_ibd_flat(
            &flat,
            UtxoSet::default(),
            height,
            ctx,
            None,
            None,
            None,
            Some(utxos),
            false,
            false,
        )
        .map(|r| r.0),
    ]
}

fn legacy(inputs: StrictConnectInputs) -> BlockValidationContext {
    let mut ctx = BlockValidationContext::from_time_context_and_network(
        Some(blvm_consensus::types::TimeContext {
            network_time: inputs.network_time,
            median_time_past: inputs.median_time_past,
        }),
        inputs.network,
        None,
    );
    ctx.difficulty_ancestor = Some(inputs.difficulty_ancestor);
    ctx.sequence_prev_mtp = Some(inputs.sequence_prev_mtp);
    ctx
}

struct MissCase {
    inputs: StrictConnectInputs,
    block: Block,
    utxos: UtxoSet,
    legacy_text: String,
}

fn ancestor_miss(network: Network, height: u64, bits: u64, missing: u64) -> MissCase {
    let mut i = inputs(network, height, bits);
    i.difficulty_ancestor = Arc::new(move |h| (h != missing).then_some((bits, MTP)));
    let mut b = block(vec![coinbase(height)], MTP + 1);
    b.header.bits = bits;
    MissCase {
        inputs: i,
        block: b,
        utxos: UtxoSet::default(),
        legacy_text: format!(
            "Difficulty check failed: Invalid proof of work: missing ancestor header at height {missing} for difficulty"
        ),
    }
}

fn parent_miss() -> MissCase {
    ancestor_miss(Network::Regtest, 20, REGTEST_BITS, 19)
}

fn retarget_miss() -> MissCase {
    ancestor_miss(Network::Mainnet, 4032, MAINNET_BITS, 2016)
}

fn walk_miss() -> MissCase {
    ancestor_miss(Network::Testnet, 100, MAINNET_BITS, 95)
}

fn lock_time_miss() -> MissCase {
    let prevout = OutPoint {
        hash: [0x42; 32],
        index: 0,
    };
    let mut tx = spend(prevout, &[9_000]);
    tx.version = 2;
    let mut ins = tx.inputs.to_vec();
    ins[0].sequence = 0x0040_0000;
    tx.inputs = ins.into();
    let mut i = regtest(20);
    i.sequence_prev_mtp = Arc::new(|_| None);
    MissCase {
        inputs: i,
        block: block(vec![coinbase(20), tx], MTP + 1),
        utxos: funded(prevout),
        legacy_text: "relative lock time unavailable for transaction 1".into(),
    }
}

fn assert_unavailable(case: MissCase) {
    let height = case.inputs.height;
    // The constructor itself needs the parent, so the lookup fails afterwards.
    let mut i = case.inputs.clone();
    i.difficulty_ancestor = Arc::new(|_| Some((MAINNET_BITS, MTP)));
    let mut ctx = strict(i);
    ctx.difficulty_ancestor = Some(case.inputs.difficulty_ancestor);
    for outcome in connect_every_way(&case.block, &case.utxos, height, &ctx) {
        assert!(
            matches!(
                outcome,
                Err(blvm_consensus::ConsensusError::ContextUnavailable(_))
            ),
            "{outcome:?}"
        );
    }
}

#[test]
fn strict_parent_miss_is_an_error() {
    assert_unavailable(parent_miss());
}

#[test]
fn strict_retarget_miss_is_an_error() {
    assert_unavailable(retarget_miss());
}

#[test]
fn strict_min_difficulty_walk_miss_is_an_error() {
    assert_unavailable(walk_miss());
}

#[test]
fn strict_lock_time_miss_is_an_error() {
    assert_unavailable(lock_time_miss());
}

#[test]
fn strict_bip94_parent_miss_is_an_error() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let case = ancestor_miss(Network::Testnet4, 4032, MAINNET_BITS, 0);
    let mut ctx = strict(inputs(Network::Testnet4, 4032, MAINNET_BITS));
    // The required-bits read succeeds and the BIP94 read of the same parent fails.
    let reads = AtomicUsize::new(0);
    ctx.difficulty_ancestor = Some(Arc::new(move |h| {
        if h == 2016 {
            return Some((MAINNET_BITS, MTP - 2016 * 600));
        }
        (reads.fetch_add(1, Ordering::SeqCst) == 0).then_some((MAINNET_BITS, MTP))
    }));
    let outcome = connect_block(
        &case.block,
        &witnesses(&case.block),
        UtxoSet::default(),
        4032,
        &ctx,
    )
    .map(|r| r.0);
    assert!(
        matches!(
            outcome,
            Err(blvm_consensus::ConsensusError::ContextUnavailable(_))
        ),
        "{outcome:?}"
    );
}

#[test]
fn legacy_lookup_misses_keep_their_verdict_and_text() {
    for case in [
        parent_miss(),
        retarget_miss(),
        walk_miss(),
        lock_time_miss(),
    ] {
        let height = case.inputs.height;
        let ctx = legacy(case.inputs);
        for outcome in connect_every_way(&case.block, &case.utxos, height, &ctx) {
            assert_eq!(
                outcome.unwrap(),
                ValidationResult::Invalid(case.legacy_text.clone())
            );
        }
    }
}

#[test]
fn strict_wrong_bits_stay_invalid() {
    let ctx = strict(inputs(Network::Mainnet, 100, MAINNET_BITS));
    let b = block(vec![coinbase(100)], MTP + 1);
    for outcome in connect_every_way(&b, &UtxoSet::default(), 100, &ctx) {
        assert_invalid(outcome.unwrap(), "do not match required work");
    }
}

#[test]
fn strict_unelapsed_lock_stays_invalid() {
    let mut case = lock_time_miss();
    case.inputs.sequence_prev_mtp = Arc::new(|_| Some(MTP + 10));
    let ctx = strict(case.inputs);
    for outcome in connect_every_way(&case.block, &case.utxos, 20, &ctx) {
        assert_invalid(outcome.unwrap(), "relative lock not satisfied");
    }
}
