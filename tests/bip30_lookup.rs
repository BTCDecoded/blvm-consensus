//! BIP30 must see a live duplicate whether the coin is in the full set, behind
//! `ibd_utxo_lookup`, or recorded in a `Bip30Index`.

use blvm_consensus::bip_validation::{Bip30Index, build_bip30_index};
use blvm_consensus::block::{
    BlockValidationContext, calculate_tx_id, connect_block, connect_block_ibd_with_undo,
};
use blvm_consensus::mining::calculate_merkle_root;
use blvm_consensus::utxo_overlay::UtxoLookup;
use blvm_consensus::{
    Block, BlockHeader, OutPoint, Transaction, TransactionInput, TransactionOutput, UTXO, UtxoSet,
    ValidationResult, types::Network,
};
use std::sync::Arc;

/// Below BIP34, where a coinbase can repeat an earlier one.
const HEIGHT: u64 = 1_000;

fn coin() -> Arc<UTXO> {
    Arc::new(UTXO {
        value: 5_000_000_000,
        script_pubkey: vec![0x51].into(),
        height: 10,
        is_coinbase: true,
    })
}

fn unrelated() -> OutPoint {
    OutPoint {
        hash: [0x77; 32],
        index: 0,
    }
}

fn block() -> Block {
    let coinbase = Transaction {
        version: 1,
        inputs: vec![TransactionInput {
            prevout: OutPoint {
                hash: [0; 32],
                index: 0xffff_ffff,
            },
            script_sig: vec![0x51, 0x07].into(),
            sequence: 0xffff_ffff,
        }]
        .into(),
        outputs: vec![
            TransactionOutput {
                value: 4_000_000_000,
                script_pubkey: vec![0x51].into(),
            },
            TransactionOutput {
                value: 1_000_000_000,
                script_pubkey: vec![0x51].into(),
            },
        ]
        .into(),
        lock_time: 0,
    };
    let txs = vec![coinbase];
    let mut block = Block {
        header: BlockHeader {
            version: 1,
            prev_block_hash: [0; 32],
            merkle_root: calculate_merkle_root(&txs).unwrap(),
            timestamp: 1_300_000_000,
            bits: 0x207f_ffff,
            nonce: 0,
        },
        transactions: txs.into(),
    };
    blvm_consensus::pow::meet_regtest_proof_of_work(&mut block.header);
    block
}

fn old_output(block: &Block) -> OutPoint {
    // The second output, so a check that probes only vout 0 fails.
    OutPoint {
        hash: calculate_tx_id(&block.transactions[0]),
        index: 1,
    }
}

fn state_with_old_output(block: &Block) -> UtxoSet {
    let mut set = UtxoSet::default();
    set.insert(unrelated(), coin());
    set.insert(old_output(block), coin());
    set
}

fn state_after_spend(block: &Block) -> UtxoSet {
    let mut set = state_with_old_output(block);
    set.remove(&old_output(block));
    set
}

fn connect_full(block: &Block, set: UtxoSet) -> ValidationResult {
    let ctx = BlockValidationContext::for_network(Network::Mainnet);
    connect_block(block, &[vec![Vec::new()]], set, HEIGHT, &ctx)
        .unwrap()
        .0
}

fn connect_ibd(
    block: &Block,
    scratch: UtxoSet,
    index: Option<&mut Bip30Index>,
    lookup: Option<&dyn UtxoLookup>,
) -> ValidationResult {
    let ctx = BlockValidationContext::for_network(Network::Mainnet);
    connect_block_ibd_with_undo(
        block,
        &[vec![Vec::new()]],
        scratch,
        HEIGHT,
        &ctx,
        index,
        None,
        Some(Arc::new(block.clone())),
        None,
        None,
        lookup,
        false,
        false,
    )
    .unwrap()
    .0
}

fn assert_bip30(result: ValidationResult) {
    match result {
        ValidationResult::Invalid(reason) => {
            assert!(reason.contains("BIP30"), "unexpected reject: {reason}")
        }
        ValidationResult::Valid => panic!("duplicate coinbase txid was accepted"),
    }
}

fn assert_valid(result: ValidationResult) {
    assert!(matches!(result, ValidationResult::Valid), "{result:?}");
}

#[test]
fn full_set_rejects_duplicate_until_old_output_is_spent() {
    let block = block();
    assert_bip30(connect_full(&block, state_with_old_output(&block)));
    assert_valid(connect_full(&block, state_after_spend(&block)));
}

#[test]
fn lookup_rejects_duplicate_until_old_output_is_spent() {
    let block = block();
    let live = state_with_old_output(&block);
    assert_bip30(connect_ibd(&block, UtxoSet::default(), None, Some(&live)));
    let spent = state_after_spend(&block);
    assert_valid(connect_ibd(&block, UtxoSet::default(), None, Some(&spent)));
}

#[test]
fn index_rejects_duplicate_until_old_output_is_spent() {
    let block = block();
    let mut live = build_bip30_index(&state_with_old_output(&block));
    assert_bip30(connect_ibd(
        &block,
        UtxoSet::default(),
        Some(&mut live),
        None,
    ));
    let mut spent = build_bip30_index(&state_after_spend(&block));
    assert_valid(connect_ibd(
        &block,
        UtxoSet::default(),
        Some(&mut spent),
        None,
    ));
}

#[test]
fn scratch_set_scan_still_runs_beside_a_lookup() {
    let block = block();
    let empty = UtxoSet::default();
    assert_bip30(connect_ibd(
        &block,
        state_with_old_output(&block),
        None,
        Some(&empty),
    ));
}

#[test]
fn supplied_index_stays_authoritative_beside_a_lookup() {
    let block = block();
    let live = state_with_old_output(&block);
    let mut index = Bip30Index::default();
    assert_valid(connect_ibd(
        &block,
        UtxoSet::default(),
        Some(&mut index),
        Some(&live),
    ));
}
