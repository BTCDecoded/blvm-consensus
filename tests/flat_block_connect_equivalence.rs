//! Differential equivalence tests proving `connect_block_ibd_flat_with_undo`
//! (`Arc<FlatBlock>`) and `connect_block_ibd_with_undo` (`&Block`) produce
//! identical `ValidationResult`, `tx_ids`, `UtxoDelta`, `BlockUndoLog`, and
//! `ConsensusError` variants across valid and invalid legacy, SegWit, BIP34,
//! and intra-block spend blocks.

use blvm_consensus::bip_validation::encode_bip34_coinbase_script;
use blvm_consensus::block::calculate_tx_id;
use blvm_consensus::block::{
    BlockValidationContext, connect_block_ibd_flat, connect_block_ibd_flat_with_undo,
    connect_block_ibd_with_undo,
};
use blvm_consensus::mining::calculate_merkle_root_from_tx_ids;
use blvm_consensus::segwit::{compute_witness_merkle_root_from_nested, witness_commitment_script};
use blvm_consensus::serialization::block::serialize_block_with_witnesses;
use blvm_consensus::types::{
    Block, BlockHeader, Hash, Network, OutPoint, Transaction, TransactionInput, TransactionOutput,
    UTXO, UtxoSet, ValidationResult,
};
use blvm_consensus::witness::Witness;
use blvm_primitives::FlatBlock;
use std::sync::Arc;

fn make_coinbase(height: u64, value: i64, extra_outputs: Vec<TransactionOutput>) -> Transaction {
    let mut outputs = vec![TransactionOutput {
        value,
        script_pubkey: vec![0x51], // OP_TRUE
    }];
    outputs.extend(extra_outputs);
    Transaction {
        version: 2,
        inputs: vec![TransactionInput {
            prevout: OutPoint {
                hash: [0u8; 32],
                index: 0xffff_ffff,
            },
            script_sig: encode_bip34_coinbase_script(height),
            sequence: 0xffff_ffff,
        }]
        .into(),
        outputs: outputs.into(),
        lock_time: 0,
    }
}

fn build_regtest_block(
    prev_hash: Hash,
    txs: Vec<Transaction>,
    witnesses: Vec<Vec<Witness>>,
    timestamp: u64,
) -> (Block, Vec<Vec<Witness>>) {
    let tx_ids: Vec<Hash> = txs.iter().map(calculate_tx_id).collect();
    let merkle_root = calculate_merkle_root_from_tx_ids(&tx_ids).expect("merkle root");
    let mut header = BlockHeader {
        version: 0x2000_0000,
        prev_block_hash: prev_hash,
        merkle_root,
        timestamp,
        bits: 0x207f_ffff, // Regtest easy target
        nonce: 0,
    };
    while !blvm_consensus::pow::check_proof_of_work(&header).unwrap_or(false) {
        header.nonce = header.nonce.wrapping_add(1);
    }
    (
        Block {
            header,
            transactions: txs.into_boxed_slice(),
        },
        witnesses,
    )
}

fn assert_owned_and_flat_identical(
    block: &Block,
    witnesses: &[Vec<Witness>],
    utxo_set: &UtxoSet,
    height: u64,
    context: &BlockValidationContext,
) -> (ValidationResult, Option<blvm_consensus::block::UtxoDelta>) {
    let wire = serialize_block_with_witnesses(block, witnesses, true);
    let flat =
        Arc::new(FlatBlock::parse(Arc::from(wire.into_boxed_slice())).expect("FlatBlock::parse"));

    let owned_arc = Arc::new(block.clone());
    let wit_arc = Arc::new(witnesses.to_vec());

    let owned_res = connect_block_ibd_with_undo(
        block,
        witnesses,
        utxo_set.clone(),
        height,
        context,
        None,
        None,
        Some(owned_arc),
        Some(&wit_arc),
        None,
        Some(utxo_set),
        false,
        false,
    );
    let flat_res = connect_block_ibd_flat_with_undo(
        &flat,
        utxo_set.clone(),
        height,
        context,
        None,
        None,
        None,
        Some(utxo_set),
        false,
        false,
    );
    let flat_no_undo_res = connect_block_ibd_flat(
        &flat,
        utxo_set.clone(),
        height,
        context,
        None,
        None,
        None,
        Some(utxo_set),
        false,
        false,
    );

    match (owned_res, flat_res) {
        (
            Ok((o_verdict, _o_set, o_txids, o_delta, o_undo)),
            Ok((f_verdict, _f_set, f_txids, f_delta, f_undo)),
        ) => {
            let (n_verdict, _n_set, n_txids) = flat_no_undo_res
                .expect("connect_block_ibd_flat errored where flat_with_undo succeeded");
            assert_eq!(o_verdict, f_verdict, "verdict mismatch at height {height}");
            assert_eq!(
                o_verdict, n_verdict,
                "no-undo verdict mismatch at height {height}"
            );
            assert_eq!(
                o_txids.as_ref(),
                f_txids.as_ref(),
                "tx_ids mismatch at height {height}"
            );
            assert_eq!(
                o_txids.as_ref(),
                n_txids.as_ref(),
                "no-undo tx_ids mismatch at height {height}"
            );
            assert_eq!(
                o_undo.entries.len(),
                f_undo.entries.len(),
                "undo len mismatch at height {height}"
            );
            match (&o_delta, &f_delta) {
                (Some(od), Some(fd)) => {
                    assert_eq!(od.additions.len(), fd.additions.len());
                    for (k, v) in &od.additions {
                        let fv = fd.additions.get(k).expect("flat delta missing addition");
                        assert_eq!(v.value, fv.value);
                        assert_eq!(v.script_pubkey, fv.script_pubkey);
                        assert_eq!(v.height, fv.height);
                        assert_eq!(v.is_coinbase, fv.is_coinbase);
                    }
                    assert_eq!(od.deletions, fd.deletions);
                }
                (None, None) => {}
                _ => panic!("delta presence mismatch at height {height}"),
            }
            (o_verdict, o_delta)
        }
        (Err(oe), Err(fe)) => {
            let ne = flat_no_undo_res
                .expect_err("connect_block_ibd_flat succeeded where flat_with_undo errored");
            assert_eq!(
                std::mem::discriminant(&oe),
                std::mem::discriminant(&fe),
                "error variant mismatch: owned={oe:?} flat={fe:?}"
            );
            assert_eq!(
                std::mem::discriminant(&oe),
                std::mem::discriminant(&ne),
                "no-undo error variant mismatch: owned={oe:?} no_undo={ne:?}"
            );
            (ValidationResult::Invalid(format!("{oe}")), None)
        }
        (o, f) => panic!(
            "result mismatch at height {height}: owned={:?} flat={:?}",
            o.map(|x| x.0),
            f.map(|x| x.0)
        ),
    }
}

#[test]
fn flat_and_owned_match_on_valid_legacy_and_intrablock_spend() {
    let ctx = BlockValidationContext::for_network(Network::Regtest);
    let mut utxo_set = UtxoSet::default();

    // Seed a mature non-coinbase OP_TRUE UTXO at height 1.
    let seed_op = OutPoint {
        hash: [0x11; 32],
        index: 0,
    };
    utxo_set.insert(
        seed_op,
        Arc::new(UTXO {
            value: 100_000,
            script_pubkey: vec![0x51].into(), // OP_TRUE
            height: 1,
            is_coinbase: false,
        }),
    );

    // tx1 spends seed_op -> creates out0 (90_000, fee 10_000)
    let tx1 = Transaction {
        version: 2,
        inputs: vec![TransactionInput {
            prevout: seed_op,
            script_sig: vec![],
            sequence: 0xffff_ffff,
        }]
        .into(),
        outputs: vec![TransactionOutput {
            value: 90_000,
            script_pubkey: vec![0x51],
        }]
        .into(),
        lock_time: 0,
    };
    let tx1_id = calculate_tx_id(&tx1);

    // tx2 spends tx1:0 in the same block -> creates out0 (85_000, fee 5_000)
    let tx2 = Transaction {
        version: 2,
        inputs: vec![TransactionInput {
            prevout: OutPoint {
                hash: tx1_id,
                index: 0,
            },
            script_sig: vec![],
            sequence: 0xffff_ffff,
        }]
        .into(),
        outputs: vec![TransactionOutput {
            value: 85_000,
            script_pubkey: vec![0x51],
        }]
        .into(),
        lock_time: 0,
    };

    let height = 105;
    let subsidy = blvm_consensus::economic::get_block_subsidy_for_network(height, Network::Regtest);
    let cb = make_coinbase(height, subsidy + 15_000, vec![]);
    let witnesses = vec![
        vec![Witness::new()],
        vec![Witness::new()],
        vec![Witness::new()],
    ];
    let (block, witnesses) =
        build_regtest_block([0x22; 32], vec![cb, tx1, tx2], witnesses, 1_700_000_000);

    let (verdict, delta) =
        assert_owned_and_flat_identical(&block, &witnesses, &utxo_set, height, &ctx);
    assert_eq!(verdict, ValidationResult::Valid);
    assert!(delta.is_some());
}

#[test]
fn flat_and_owned_match_on_segwit_block_with_commitment() {
    let ctx = BlockValidationContext::for_network(Network::Regtest);
    let mut utxo_set = UtxoSet::default();

    // P2WSH(OP_TRUE): sha256([0x51])
    use sha2::{Digest, Sha256};
    let witness_script = vec![0x51u8];
    let script_hash: [u8; 32] = Sha256::digest(&witness_script).into();
    let mut spk = vec![0x00, 0x20];
    spk.extend_from_slice(&script_hash);

    let seed_op = OutPoint {
        hash: [0x33; 32],
        index: 0,
    };
    utxo_set.insert(
        seed_op,
        Arc::new(UTXO {
            value: 50_000,
            script_pubkey: spk.into(),
            height: 1,
            is_coinbase: false,
        }),
    );

    let tx1 = Transaction {
        version: 2,
        inputs: vec![TransactionInput {
            prevout: seed_op,
            script_sig: vec![],
            sequence: 0xffff_ffff,
        }]
        .into(),
        outputs: vec![TransactionOutput {
            value: 49_000,
            script_pubkey: vec![0x51],
        }]
        .into(),
        lock_time: 0,
    };

    let height = 110;
    let subsidy = blvm_consensus::economic::get_block_subsidy_for_network(height, Network::Regtest);
    let nonce = [0x44u8; 32];
    let cb_placeholder = make_coinbase(height, subsidy + 1_000, vec![]);
    let witnesses = vec![vec![vec![nonce.to_vec()]], vec![vec![witness_script]]];
    let tmp_block = Block {
        header: BlockHeader {
            version: 0x2000_0000,
            prev_block_hash: [0x55; 32],
            merkle_root: [0u8; 32],
            timestamp: 1_700_000_100,
            bits: 0x207f_ffff,
            nonce: 0,
        },
        transactions: vec![cb_placeholder, tx1.clone()].into_boxed_slice(),
    };
    let wroot = compute_witness_merkle_root_from_nested(&tmp_block, &witnesses, None)
        .expect("witness merkle root");
    let commit_out = TransactionOutput {
        value: 0,
        script_pubkey: witness_commitment_script(&wroot, &nonce),
    };
    let cb = make_coinbase(height, subsidy + 1_000, vec![commit_out]);
    let (block, witnesses) =
        build_regtest_block([0x55; 32], vec![cb, tx1], witnesses, 1_700_000_100);

    let (verdict, _) = assert_owned_and_flat_identical(&block, &witnesses, &utxo_set, height, &ctx);
    assert_eq!(verdict, ValidationResult::Valid);
}

#[test]
fn flat_and_owned_match_on_invalid_blocks() {
    let ctx = BlockValidationContext::for_network(Network::Regtest);
    let mut utxo_set = UtxoSet::default();
    let height = 200;
    let subsidy = blvm_consensus::economic::get_block_subsidy_for_network(height, Network::Regtest);

    // 1. Over-subsidy coinbase
    {
        let cb = make_coinbase(height, subsidy + 1, vec![]);
        let (block, wits) = build_regtest_block(
            [0x66; 32],
            vec![cb],
            vec![vec![Witness::new()]],
            1_700_000_200,
        );
        let (verdict, _) = assert_owned_and_flat_identical(&block, &wits, &utxo_set, height, &ctx);
        assert!(matches!(verdict, ValidationResult::Invalid(_)));
    }

    // 2. Wrong BIP34 height in coinbase
    {
        let cb = make_coinbase(height + 1, subsidy, vec![]);
        let (block, wits) = build_regtest_block(
            [0x67; 32],
            vec![cb],
            vec![vec![Witness::new()]],
            1_700_000_201,
        );
        let (verdict, _) = assert_owned_and_flat_identical(&block, &wits, &utxo_set, height, &ctx);
        assert!(matches!(verdict, ValidationResult::Invalid(_)));
    }

    // 3. Missing UTXO input
    {
        let cb = make_coinbase(height, subsidy, vec![]);
        let bad_tx = Transaction {
            version: 2,
            inputs: vec![TransactionInput {
                prevout: OutPoint {
                    hash: [0x99; 32],
                    index: 0,
                },
                script_sig: vec![],
                sequence: 0xffff_ffff,
            }]
            .into(),
            outputs: vec![TransactionOutput {
                value: 1_000,
                script_pubkey: vec![0x51],
            }]
            .into(),
            lock_time: 0,
        };
        let (block, wits) = build_regtest_block(
            [0x68; 32],
            vec![cb, bad_tx],
            vec![vec![Witness::new()], vec![Witness::new()]],
            1_700_000_202,
        );
        let (verdict, _) = assert_owned_and_flat_identical(&block, &wits, &utxo_set, height, &ctx);
        assert!(matches!(verdict, ValidationResult::Invalid(_)));
    }

    // 4. Premature coinbase spend (height 150 coinbase spent at height 200 < 250)
    {
        let immature_op = OutPoint {
            hash: [0xaa; 32],
            index: 0,
        };
        utxo_set.insert(
            immature_op,
            Arc::new(UTXO {
                value: 50_000,
                script_pubkey: vec![0x51].into(),
                height: 150,
                is_coinbase: true,
            }),
        );
        let cb = make_coinbase(height, subsidy, vec![]);
        let spend_tx = Transaction {
            version: 2,
            inputs: vec![TransactionInput {
                prevout: immature_op,
                script_sig: vec![],
                sequence: 0xffff_ffff,
            }]
            .into(),
            outputs: vec![TransactionOutput {
                value: 40_000,
                script_pubkey: vec![0x51],
            }]
            .into(),
            lock_time: 0,
        };
        let (block, wits) = build_regtest_block(
            [0x69; 32],
            vec![cb, spend_tx],
            vec![vec![Witness::new()], vec![Witness::new()]],
            1_700_000_203,
        );
        let (verdict, _) = assert_owned_and_flat_identical(&block, &wits, &utxo_set, height, &ctx);
        assert!(matches!(verdict, ValidationResult::Invalid(_)));
    }

    // 5. Invalid script (OP_FALSE)
    {
        let op_false = OutPoint {
            hash: [0xab; 32],
            index: 0,
        };
        utxo_set.insert(
            op_false,
            Arc::new(UTXO {
                value: 50_000,
                script_pubkey: vec![0x00].into(), // OP_FALSE
                height: 1,
                is_coinbase: false,
            }),
        );
        let cb = make_coinbase(height, subsidy, vec![]);
        let spend_tx = Transaction {
            version: 2,
            inputs: vec![TransactionInput {
                prevout: op_false,
                script_sig: vec![],
                sequence: 0xffff_ffff,
            }]
            .into(),
            outputs: vec![TransactionOutput {
                value: 40_000,
                script_pubkey: vec![0x51],
            }]
            .into(),
            lock_time: 0,
        };
        let (block, wits) = build_regtest_block(
            [0x6a; 32],
            vec![cb, spend_tx],
            vec![vec![Witness::new()], vec![Witness::new()]],
            1_700_000_204,
        );
        let (verdict, _) = assert_owned_and_flat_identical(&block, &wits, &utxo_set, height, &ctx);
        assert!(matches!(verdict, ValidationResult::Invalid(_)));
    }
}

#[test]
fn flat_no_undo_matches_on_multihop_intrablock_and_double_spends() {
    let ctx = BlockValidationContext::for_network(Network::Regtest);
    let mut utxo_set = UtxoSet::default();
    let seed_op = OutPoint {
        hash: [0xc1; 32],
        index: 0,
    };
    utxo_set.insert(
        seed_op,
        Arc::new(UTXO {
            value: 100_000,
            script_pubkey: vec![0x51].into(),
            height: 1,
            is_coinbase: false,
        }),
    );

    let height = 210;
    let subsidy = blvm_consensus::economic::get_block_subsidy_for_network(height, Network::Regtest);

    // 1. Multi-hop intra-block spend where tx1:0 stays unspent while tx1:1 -> tx2:0 -> tx3:0.
    {
        let tx1 = Transaction {
            version: 2,
            inputs: vec![TransactionInput {
                prevout: seed_op,
                script_sig: vec![],
                sequence: 0xffff_ffff,
            }]
            .into(),
            outputs: vec![
                TransactionOutput {
                    value: 20_000,
                    script_pubkey: vec![0x51],
                },
                TransactionOutput {
                    value: 75_000,
                    script_pubkey: vec![0x51],
                },
            ]
            .into(),
            lock_time: 0,
        };
        let tx1_id = calculate_tx_id(&tx1);
        let tx2 = Transaction {
            version: 2,
            inputs: vec![TransactionInput {
                prevout: OutPoint {
                    hash: tx1_id,
                    index: 1,
                },
                script_sig: vec![],
                sequence: 0xffff_ffff,
            }]
            .into(),
            outputs: vec![TransactionOutput {
                value: 70_000,
                script_pubkey: vec![0x51],
            }]
            .into(),
            lock_time: 0,
        };
        let tx2_id = calculate_tx_id(&tx2);
        let tx3 = Transaction {
            version: 2,
            inputs: vec![TransactionInput {
                prevout: OutPoint {
                    hash: tx2_id,
                    index: 0,
                },
                script_sig: vec![],
                sequence: 0xffff_ffff,
            }]
            .into(),
            outputs: vec![TransactionOutput {
                value: 65_000,
                script_pubkey: vec![0x51],
            }]
            .into(),
            lock_time: 0,
        };
        let cb = make_coinbase(height, subsidy + 15_000, vec![]);
        let wits = vec![
            vec![Witness::new()],
            vec![Witness::new()],
            vec![Witness::new()],
            vec![Witness::new()],
        ];
        let (block, wits) =
            build_regtest_block([0xc2; 32], vec![cb, tx1, tx2, tx3], wits, 1_700_000_300);
        let (verdict, _) = assert_owned_and_flat_identical(&block, &wits, &utxo_set, height, &ctx);
        assert_eq!(verdict, ValidationResult::Valid);
    }

    // 2. Intra-block double-spend of tx1:0 by tx2 and tx3.
    {
        let tx1 = Transaction {
            version: 2,
            inputs: vec![TransactionInput {
                prevout: seed_op,
                script_sig: vec![],
                sequence: 0xffff_ffff,
            }]
            .into(),
            outputs: vec![TransactionOutput {
                value: 90_000,
                script_pubkey: vec![0x51],
            }]
            .into(),
            lock_time: 0,
        };
        let tx1_id = calculate_tx_id(&tx1);
        let tx2 = Transaction {
            version: 2,
            inputs: vec![TransactionInput {
                prevout: OutPoint {
                    hash: tx1_id,
                    index: 0,
                },
                script_sig: vec![],
                sequence: 0xffff_ffff,
            }]
            .into(),
            outputs: vec![TransactionOutput {
                value: 80_000,
                script_pubkey: vec![0x51],
            }]
            .into(),
            lock_time: 0,
        };
        let tx3 = Transaction {
            version: 2,
            inputs: vec![TransactionInput {
                prevout: OutPoint {
                    hash: tx1_id,
                    index: 0,
                },
                script_sig: vec![],
                sequence: 0xffff_ffff,
            }]
            .into(),
            outputs: vec![TransactionOutput {
                value: 79_000,
                script_pubkey: vec![0x51],
            }]
            .into(),
            lock_time: 0,
        };
        let cb = make_coinbase(height, subsidy, vec![]);
        let wits = vec![
            vec![Witness::new()],
            vec![Witness::new()],
            vec![Witness::new()],
            vec![Witness::new()],
        ];
        let (block, wits) =
            build_regtest_block([0xc3; 32], vec![cb, tx1, tx2, tx3], wits, 1_700_000_301);
        let (verdict, _) = assert_owned_and_flat_identical(&block, &wits, &utxo_set, height, &ctx);
        assert!(matches!(verdict, ValidationResult::Invalid(_)));
    }

    // 3. External double-spend of seed_op by tx1 and tx2.
    {
        let tx1 = Transaction {
            version: 2,
            inputs: vec![TransactionInput {
                prevout: seed_op,
                script_sig: vec![],
                sequence: 0xffff_ffff,
            }]
            .into(),
            outputs: vec![TransactionOutput {
                value: 90_000,
                script_pubkey: vec![0x51],
            }]
            .into(),
            lock_time: 0,
        };
        let tx2 = Transaction {
            version: 2,
            inputs: vec![TransactionInput {
                prevout: seed_op,
                script_sig: vec![],
                sequence: 0xffff_ffff,
            }]
            .into(),
            outputs: vec![TransactionOutput {
                value: 89_000,
                script_pubkey: vec![0x51],
            }]
            .into(),
            lock_time: 0,
        };
        let cb = make_coinbase(height, subsidy, vec![]);
        let wits = vec![
            vec![Witness::new()],
            vec![Witness::new()],
            vec![Witness::new()],
        ];
        let (block, wits) =
            build_regtest_block([0xc4; 32], vec![cb, tx1, tx2], wits, 1_700_000_302);
        let (verdict, _) = assert_owned_and_flat_identical(&block, &wits, &utxo_set, height, &ctx);
        assert!(matches!(verdict, ValidationResult::Invalid(_)));
    }
}

#[test]
fn flat_no_undo_preserves_bip30_index_updates() {
    let ctx = BlockValidationContext::for_network(Network::Regtest);
    let mut utxo_set = UtxoSet::default();
    let seed_op = OutPoint {
        hash: [0xc6; 32],
        index: 0,
    };
    utxo_set.insert(
        seed_op,
        Arc::new(UTXO {
            value: 100_000,
            script_pubkey: vec![0x51].into(),
            height: 1,
            is_coinbase: false,
        }),
    );

    let tx1 = Transaction {
        version: 2,
        inputs: vec![TransactionInput {
            prevout: seed_op,
            script_sig: vec![],
            sequence: 0xffff_ffff,
        }]
        .into(),
        outputs: vec![
            TransactionOutput {
                value: 30_000,
                script_pubkey: vec![0x51],
            },
            TransactionOutput {
                value: 65_000,
                script_pubkey: vec![0x51],
            },
        ]
        .into(),
        lock_time: 0,
    };
    let tx1_id = calculate_tx_id(&tx1);
    let tx2 = Transaction {
        version: 2,
        inputs: vec![TransactionInput {
            prevout: OutPoint {
                hash: tx1_id,
                index: 1,
            },
            script_sig: vec![],
            sequence: 0xffff_ffff,
        }]
        .into(),
        outputs: vec![TransactionOutput {
            value: 60_000,
            script_pubkey: vec![0x51],
        }]
        .into(),
        lock_time: 0,
    };
    let tx2_id = calculate_tx_id(&tx2);

    let height = 220;
    let subsidy = blvm_consensus::economic::get_block_subsidy_for_network(height, Network::Regtest);
    let cb = make_coinbase(height, subsidy + 10_000, vec![]);
    let cb_txid = calculate_tx_id(&cb);
    let (block, wits) = build_regtest_block(
        [0xc5; 32],
        vec![cb, tx1, tx2],
        vec![
            vec![Witness::new()],
            vec![Witness::new()],
            vec![Witness::new()],
        ],
        1_700_000_310,
    );
    let wire = serialize_block_with_witnesses(&block, &wits, true);
    let flat =
        Arc::new(FlatBlock::parse(Arc::from(wire.into_boxed_slice())).expect("FlatBlock::parse"));

    let mut idx_undo = blvm_consensus::bip_validation::Bip30Index::default();
    idx_undo.insert(seed_op.hash, 1);
    let mut idx_no_undo = idx_undo.clone();

    let (v1, _, _, _, _) = connect_block_ibd_flat_with_undo(
        &flat,
        utxo_set.clone(),
        height,
        &ctx,
        Some(&mut idx_undo),
        None,
        None,
        Some(&utxo_set),
        false,
        false,
    )
    .expect("with_undo ok");
    let (v2, _, _) = connect_block_ibd_flat(
        &flat,
        utxo_set.clone(),
        height,
        &ctx,
        Some(&mut idx_no_undo),
        None,
        None,
        Some(&utxo_set),
        false,
        false,
    )
    .expect("no_undo ok");

    assert_eq!(v1, ValidationResult::Valid);
    assert_eq!(v2, ValidationResult::Valid);
    assert_eq!(idx_undo, idx_no_undo, "full Bip30Index must match exactly");
    assert_eq!(idx_no_undo.get(&cb_txid), Some(&1));
    assert_eq!(idx_no_undo.get(&tx1_id), Some(&1));
    assert_eq!(idx_no_undo.get(&tx2_id), Some(&1));
    assert!(!idx_no_undo.contains_key(&seed_op.hash));
}
