//! Block connect logic: connect_block_inner and connect_block_inner_with_tx_ids.
//! Extracted from block/mod.rs for clarity (§1.1).
//!
//! Profile `[PERF_CLIFF]`: `BLVM_PERF_CLIFF_RANGES` (comma-separated `START-END`), `BLVM_PERF_CLIFF_STRIDE` (default 100).

use crate::activation::IsForkActive;
use crate::constants::*;
use crate::error::{ConsensusError, Result};
use crate::opcodes::*;
#[cfg(feature = "profile")]
use crate::profile_log;
use crate::segwit::Witness;
use crate::types::*;
use crate::utxo_overlay::UtxoOverlay;
use std::borrow::Cow;

#[cfg(feature = "production")]
use super::script_cache;
use super::{
    BlockValidationContext, UtxoDelta, apply, header,
    script_cache::get_block_script_verify_flags_core,
};

/// Script checks skip only when height, chainwork, the hash, the chain pin,
/// and the two-week burial all hold. Height alone does not skip.
///
/// Decision: docs/decisions/assume-valid-skip.md
pub(crate) fn assume_valid_skips_signatures(
    height: u64,
    assume_valid_height: u64,
    chainwork_ok: bool,
    assume_valid_hash_set: bool,
    assume_valid_pin_connected: bool,
    buried_past_two_weeks: bool,
) -> bool {
    height < assume_valid_height
        && chainwork_ok
        && assume_valid_hash_set
        && assume_valid_pin_connected
        && buried_past_two_weeks
}

/// Shared empty witness matrix for blocks with no segwit data (avoids per-block `Arc::new(Vec::new())`).
#[cfg(feature = "production")]
#[inline]
fn arc_empty_witness_rows() -> std::sync::Arc<Vec<Vec<Witness>>> {
    use std::sync::{Arc, OnceLock};
    static EMPTY: OnceLock<Arc<Vec<Vec<Witness>>>> = OnceLock::new();
    EMPTY.get_or_init(|| Arc::new(Vec::new())).clone()
}

#[cold]
fn make_fee_overflow_error(transaction_index: Option<usize>) -> ConsensusError {
    let message = if let Some(i) = transaction_index {
        format!("Total fees overflow at transaction {i}")
    } else {
        "Total fees overflow".to_string()
    };
    ConsensusError::BlockValidation(message.into())
}

fn is_genesis_block(block: blvm_primitives::BlockRef<'_>, network: Network) -> bool {
    header::block_header_hash(block.header()) == header::genesis_header_hash(network)
}

fn genesis_utxo_unchanged<'a>(
    utxo_set: UtxoSet,
    tx_ids: Cow<'a, [Hash]>,
) -> Result<(
    ValidationResult,
    UtxoSet,
    Cow<'a, [Hash]>,
    crate::reorganization::BlockUndoLog,
    Option<UtxoDelta>,
)> {
    Ok((
        ValidationResult::Valid,
        utxo_set,
        tx_ids,
        crate::reorganization::BlockUndoLog::new(),
        None,
    ))
}

fn invalid_block_result<'a>(
    utxo_set: UtxoSet,
    tx_ids: &[Hash],
    msg: impl Into<String>,
) -> Result<(
    ValidationResult,
    UtxoSet,
    Cow<'a, [Hash]>,
    crate::reorganization::BlockUndoLog,
    Option<UtxoDelta>,
)> {
    // Return the same UTXO set. The overlay has not written it, and the undo is empty.
    // Decision: docs/decisions/invalid-keeps-utxo.md
    Ok((
        ValidationResult::Invalid(msg.into()),
        utxo_set,
        Cow::Owned(tx_ids.to_vec()),
        crate::reorganization::BlockUndoLog::new(),
        None,
    ))
}

/// Reject a block that contains a non-final transaction.
///
/// Bitcoin `ContextualCheckBlock`: after CSV (BIP112) the locktime cutoff is
/// the median time past; before that it is the block header time.
fn enforce_tx_finality(
    block: blvm_primitives::BlockRef<'_>,
    height: Natural,
    context: &BlockValidationContext,
) -> std::result::Result<(), String> {
    let csv_active = context.is_fork_active(ForkId::Bip112, height);
    let header_time = block.header().timestamp;
    let lock_time_cutoff = if csv_active {
        context
            .time_context
            .map(|ctx| ctx.median_time_past)
            .filter(|&mtp| mtp > 0)
            .unwrap_or(header_time)
    } else {
        header_time
    };
    for (i, tx) in block.txs().enumerate() {
        if !crate::mempool::is_final_tx_ref(tx, height, lock_time_cutoff) {
            return Err(format!("non-final transaction {i}"));
        }
    }
    Ok(())
}

/// Reject a version-2 spend whose relative lock has not elapsed.
///
/// Active once CSV is active. A height lock counts blocks from the coin's
/// confirmation height. A time lock counts 512-second units from the median
/// time of the block before that confirmation. A missing coin returns an error
/// before that transaction's outputs are recorded. A time lock with no median
/// time is rejected. `missing_mtp` receives the height whose median time was absent.
fn enforce_relative_locks(
    block: blvm_primitives::BlockRef<'_>,
    height: Natural,
    tx_ids: &[Hash],
    utxo_set: &UtxoSet,
    ibd_utxo_lookup: Option<&dyn crate::utxo_overlay::UtxoLookup>,
    context: &BlockValidationContext,
    missing_mtp: &mut Option<u64>,
) -> std::result::Result<(), String> {
    if !context.is_fork_active(ForkId::Bip112, height) {
        return Ok(());
    }
    if tx_ids.len() != block.tx_count() {
        return Err(format!(
            "Transaction ID count {} must match transaction count {}",
            tx_ids.len(),
            block.tx_count()
        ));
    }
    // Most blocks have no relative lock. Stop once the last locking transaction is checked;
    // later outputs cannot be inputs of that transaction.
    let mut last_lock: Option<usize> = None;
    for i in (0..block.tx_count()).rev() {
        if let Some(tx) = block.tx(i) {
            if tx_has_relative_lock(tx) {
                last_lock = Some(i);
                break;
            }
        }
    }
    let Some(last_lock) = last_lock else {
        return Ok(());
    };

    let lookup: &dyn crate::utxo_overlay::UtxoLookup = if let Some(lookup) = ibd_utxo_lookup {
        lookup
    } else {
        utxo_set
    };
    let block_mtp = context
        .time_context
        .map(|ctx| ctx.median_time_past)
        .unwrap_or(0);
    let mut created: std::collections::HashMap<OutPoint, u64> = std::collections::HashMap::new();
    let mut mtp_cache: std::collections::HashMap<u64, Option<u64>> =
        std::collections::HashMap::new();

    for (i, tx) in block.txs().enumerate().take(last_lock + 1) {
        if !tx.is_coinbase() && tx_has_relative_lock(tx) {
            let mut prev_heights = Vec::with_capacity(tx.input_count());
            let mut prev_mtps = Vec::with_capacity(tx.input_count());
            for input in tx.inputs() {
                let prevout = input.prevout();
                let coin_height = if let Some(h) = created.get(&prevout) {
                    *h
                } else if let Some(utxo) = lookup.get(&prevout) {
                    utxo.height
                } else {
                    return Err(format!(
                        "relative lock input spends a missing output for transaction {i}"
                    ));
                };
                prev_heights.push(coin_height);
                let seq = input.sequence() as u32;
                if crate::locktime::extract_sequence_type_flag(seq)
                    && !crate::locktime::is_sequence_disabled(seq)
                {
                    let prior = coin_height.saturating_sub(1);
                    let mtp = if let Some(hit) = mtp_cache.get(&prior) {
                        *hit
                    } else {
                        let found = context
                            .sequence_prev_mtp
                            .as_ref()
                            .and_then(|lookup_mtp| lookup_mtp(prior));
                        mtp_cache.insert(prior, found);
                        found
                    };
                    let Some(mtp) = mtp else {
                        *missing_mtp = Some(prior);
                        return Err(format!(
                            "relative lock time unavailable for transaction {i}"
                        ));
                    };
                    let mtp = i64::try_from(mtp).map_err(|_| {
                        format!("relative lock time does not fit for transaction {i}")
                    })?;
                    prev_mtps.push(mtp);
                } else {
                    prev_mtps.push(-1);
                }
            }
            let locks = crate::sequence_locks::calculate_sequence_locks_ref(
                tx,
                crate::sequence_locks::LOCKTIME_VERIFY_SEQUENCE,
                &prev_heights,
                Some(&prev_mtps),
            )
            .map_err(|e| e.to_string())?;
            if !crate::sequence_locks::evaluate_sequence_locks(height, block_mtp, locks) {
                return Err(format!("relative lock not satisfied for transaction {i}"));
            }
        }
        if i == last_lock {
            break;
        }
        let txid = tx_ids[i];
        for n in 0..tx.output_count() {
            created.insert(
                OutPoint {
                    hash: txid,
                    index: n as u32,
                },
                height,
            );
        }
    }
    Ok(())
}

fn tx_has_relative_lock(tx: blvm_primitives::TxRef<'_>) -> bool {
    if !crate::sequence_locks::version_enforces_relative_lock(tx.version()) {
        return false;
    }
    tx.inputs().any(|input| {
        let seq = input.sequence() as u32;
        if crate::locktime::is_sequence_disabled(seq) {
            return false;
        }
        crate::locktime::extract_sequence_type_flag(seq)
            || crate::locktime::extract_sequence_locktime_value(seq) != 0
    })
}

/// Defer [`invalid_block_result`] until the script pre-queue loop owns `utxo_set` again.
#[cfg(all(feature = "production", feature = "rayon"))]
#[derive(Debug)]
enum ConnectQueueEarlyExit {
    Invalid(String),
}

/// Default `[PERF_CLIFF]` height bands (every [`PERF_CLIFF_STRIDE`] when inside any band).
#[cfg(feature = "profile")]
fn perf_cliff_default_bands() -> Vec<(u64, u64)> {
    vec![
        (120_000, 145_000),
        (180_000, 195_000),
        (200_000, 240_000),
        (300_000, 330_000),
        (380_000, 420_000),
    ]
}

/// `BLVM_PERF_CLIFF_RANGES`: comma-separated `START-END` inclusive (e.g. `300000-305000,320000-330000`).
#[cfg(feature = "profile")]
fn parse_perf_cliff_ranges(s: &str) -> Option<Vec<(u64, u64)>> {
    let mut out = Vec::new();
    for part in s.split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        let (a, b) = part.split_once('-')?;
        let lo: u64 = a.trim().parse().ok()?;
        let hi: u64 = b.trim().parse().ok()?;
        if lo > hi {
            return None;
        }
        out.push((lo, hi));
    }
    (!out.is_empty()).then_some(out)
}

/// Whether `height` should emit `[PERF_CLIFF]` (profile + this stride, typically 100).
#[cfg(feature = "profile")]
fn perf_cliff_sample_height(height: u64, stride: u64) -> bool {
    if stride == 0 || height % stride != 0 {
        return false;
    }
    use std::sync::OnceLock;
    static BANDS: OnceLock<Vec<(u64, u64)>> = OnceLock::new();
    let bands = BANDS.get_or_init(|| {
        if let Ok(s) = std::env::var("BLVM_PERF_CLIFF_RANGES") {
            let t = s.trim();
            if !t.is_empty() {
                if let Some(v) = parse_perf_cliff_ranges(t) {
                    return v;
                }
                eprintln!(
                    "[blvm_consensus] BLVM_PERF_CLIFF_RANGES invalid; using default PERF_CLIFF bands"
                );
            }
        }
        perf_cliff_default_bands()
    });
    bands.iter().any(|(lo, hi)| height >= *lo && height <= *hi)
}

#[cfg(feature = "profile")]
fn perf_cliff_stride() -> u64 {
    use std::sync::OnceLock;
    static STRIDE: OnceLock<u64> = OnceLock::new();
    *STRIDE.get_or_init(|| {
        std::env::var("BLVM_PERF_CLIFF_STRIDE")
            .ok()
            .and_then(|s| s.parse().ok())
            .filter(|&n| n > 0)
            .unwrap_or(100)
    })
}

#[cfg(all(feature = "production", feature = "rayon"))]
fn use_per_sig_schnorr() -> bool {
    use std::sync::OnceLock;
    static CACHE: OnceLock<bool> = OnceLock::new();
    *CACHE.get_or_init(|| {
        std::env::var("BLVM_SCHNORR_PER_SIG")
            .map(|s| s == "1" || s.eq_ignore_ascii_case("true"))
            .unwrap_or(false)
    })
}

/// Opt-out: `BLVM_ECDSA_BATCH=0` restores per-sig P2PKH secp (REVERT path).
#[cfg(all(feature = "production", feature = "blvm-secp256k1"))]
fn use_ecdsa_batch_collect() -> bool {
    use std::sync::OnceLock;
    static CACHE: OnceLock<bool> = OnceLock::new();
    *CACHE.get_or_init(|| {
        !matches!(
            std::env::var("BLVM_ECDSA_BATCH"),
            Ok(s) if s == "0" || s.eq_ignore_ascii_case("false") || s.eq_ignore_ascii_case("off")
        )
    })
}

/// Opt-out: `BLVM_P2WPKH_IBD_ARM=0` disables inline P2WPKH/nested-P2WPKH IBD fast arms.
/// Cached once in non-test builds to avoid per-input global `ENV_LOCK` contention across workers.
#[cfg(all(feature = "production", feature = "rayon"))]
#[inline]
fn p2wpkh_ibd_arm_enabled() -> bool {
    #[cfg(not(test))]
    {
        static CACHE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *CACHE.get_or_init(|| std::env::var_os("BLVM_P2WPKH_IBD_ARM").is_none_or(|v| v != "0"))
    }
    #[cfg(test)]
    {
        std::env::var_os("BLVM_P2WPKH_IBD_ARM").is_none_or(|v| v != "0")
    }
}

/// HASH160(pubkey) from a standard P2PKH scriptSig (`<sig> <pubkey>`).
#[cfg(feature = "production")]
fn try_precompute_p2pkh_hash160(script_sig: &[u8]) -> Option<[u8; 20]> {
    use digest::Digest;
    let (_, pubkey) = crate::script::parse_p2pkh_script_sig(script_sig)?;
    if pubkey.len() != 33 && pubkey.len() != 65 {
        return None;
    }
    let sha256_hash = crate::crypto::OptimizedSha256::new().hash(pubkey);
    Some(ripemd::Ripemd160::digest(sha256_hash).into())
}

/// Legacy P2PKH sighash slots for IBD.
///
/// Fewer than two inputs, or a prevout slice of the wrong length, leaves every slot `None`.
/// A mixed transaction still fills plain P2PKH `SIGHASH_ALL` slots.
///
/// Decision: docs/decisions/legacy-sighash-slot-fill.md
#[cfg(feature = "production")]
fn try_batch_precompute_sighashes_ibd(
    tx: blvm_primitives::TxRef<'_>,
    prevout_script_pubkeys: &[&[u8]],
) -> Vec<Option<[u8; 32]>> {
    const P2PKH_LEN: usize = 25;
    let n = tx.input_count();
    let mut out = vec![None; n];
    if n < 2 || prevout_script_pubkeys.len() != n {
        return out;
    }

    let mut script_codes: Vec<&[u8]> = Vec::with_capacity(n);
    let mut sighash_bytes: Vec<u8> = Vec::with_capacity(n);
    let mut eligible: Vec<bool> = Vec::with_capacity(n);
    let mut all_eligible = true;

    for (i, input) in tx.inputs().enumerate() {
        let spk = prevout_script_pubkeys[i];
        let ok = spk.len() == P2PKH_LEN
            && spk[0] == 0x76 // OP_DUP
            && spk[1] == 0xa9 // OP_HASH160
            && spk[2] == 0x14 // push 20
            && spk[23] == 0x88 // OP_EQUALVERIFY
            && spk[24] == 0xac; // OP_CHECKSIG
        if !ok {
            eligible.push(false);
            all_eligible = false;
            script_codes.push(&[]);
            sighash_bytes.push(0);
            continue;
        }
        let ss = input.script_sig();
        let Some((sig_slice, _)) = crate::script::parse_p2pkh_script_sig(ss) else {
            eligible.push(false);
            all_eligible = false;
            script_codes.push(&[]);
            sighash_bytes.push(0);
            continue;
        };
        if sig_slice.is_empty() {
            eligible.push(false);
            all_eligible = false;
            script_codes.push(&[]);
            sighash_bytes.push(0);
            continue;
        }
        let sh = sig_slice[sig_slice.len() - 1];
        let sighash_u32 = sh as u32;
        let base = sighash_u32 & 0x1f;
        let acp = sighash_u32 & 0x80;
        // Plain SIGHASH_ALL: 0x01 or legacy 0x00 (matches compute_sighashes_batch).
        if acp != 0 || (base != 0x01 && base != 0x00) {
            eligible.push(false);
            all_eligible = false;
            script_codes.push(&[]);
            sighash_bytes.push(0);
            continue;
        }
        eligible.push(true);
        script_codes.push(spk);
        sighash_bytes.push(sh);
    }

    if all_eligible {
        let hashes =
            crate::transaction_hash::compute_sighashes_batch_ref(tx, &script_codes, &sighash_bytes);
        for (i, h) in hashes.into_iter().enumerate() {
            out[i] = Some(h);
        }
        return out;
    }

    // Mixed: still precompute eligible P2PKH ALL inputs (nocache; no midstate share).
    for i in 0..n {
        if !eligible[i] {
            continue;
        }
        out[i] = Some(crate::transaction_hash::compute_legacy_sighash_nocache_ref(
            tx,
            i,
            script_codes[i],
            sighash_bytes[i],
        ));
    }
    out
}

/// Owned or flat Arc backing for parallel script verification in [`connect_block_inner_ref`].
pub(crate) enum ConnectBlockArcSource<'b> {
    Owned {
        block_arc: Option<std::sync::Arc<Block>>,
        witnesses: &'b [Vec<Witness>],
        witnesses_arc: Option<&'b std::sync::Arc<Vec<Vec<Witness>>>>,
    },
    Flat(std::sync::Arc<blvm_primitives::FlatBlock>),
}

#[cfg(feature = "production")]
enum ProductionTxFlow<'a> {
    Stop(
        Result<(
            ValidationResult,
            UtxoSet,
            Cow<'a, [Hash]>,
            crate::reorganization::BlockUndoLog,
            Option<UtxoDelta>,
        )>,
    ),
    Continue {
        utxo_set: UtxoSet,
        total_fees: i64,
        total_sigop_cost: u64,
        overlay_for_delta: Option<(
            rustc_hash::FxHashMap<OutPoint, std::sync::Arc<UTXO>>,
            rustc_hash::FxHashSet<crate::utxo_overlay::UtxoDeletionKey>,
        )>,
    },
}

#[cfg(feature = "production")]
struct ProductionTxIn<'a, 'b> {
    bip54_active: bool,
    block: blvm_primitives::BlockRef<'b>,
    block_source: ConnectBlockArcSource<'b>,
    block_script_verify_flags: u32,
    context: &'b BlockValidationContext,
    estimated_inputs: usize,
    estimated_outputs: usize,
    height: Natural,
    ibd_mode: bool,
    ibd_utxo_lookup: Option<&'b dyn crate::utxo_overlay::UtxoLookup>,
    network: crate::types::Network,
    overlay_for_delta: Option<(
        rustc_hash::FxHashMap<OutPoint, std::sync::Arc<UTXO>>,
        rustc_hash::FxHashSet<crate::utxo_overlay::UtxoDeletionKey>,
    )>,
    segwit_active: bool,
    skip_signatures: bool,
    intra_filter: Option<&'b crate::utxo_overlay::IntraBlockSpendFilter>,
    time_context: Option<crate::types::TimeContext>,
    total_fees: i64,
    total_sigop_cost: u64,
    tx_ids: &'b [Hash],
    tx_ids_cow: &'b Cow<'a, [Hash]>,
    utxo_set: UtxoSet,
}

#[cfg(feature = "production")]
fn validate_production_transactions<'a, 'b>(
    ctx: ProductionTxIn<'a, 'b>,
) -> Result<ProductionTxFlow<'a>> {
    let ProductionTxIn {
        bip54_active,
        block,
        block_source,
        block_script_verify_flags,
        context,
        estimated_inputs,
        estimated_outputs,
        height,
        ibd_mode,
        ibd_utxo_lookup,
        network,
        mut overlay_for_delta,
        segwit_active,
        skip_signatures,
        intra_filter,
        time_context,
        mut total_fees,
        mut total_sigop_cost,
        tx_ids,
        tx_ids_cow,
        utxo_set,
    } = ctx;
    // Batch fee calculation - pre-fetch all UTXOs for fee calculation
    // Pre-collect prevouts for prefetch only (64 for better cache warmup)
    let prefetch_prevouts: Vec<OutPoint> = block
        .txs()
        .filter(|tx| !tx.is_coinbase())
        .flat_map(|tx| tx.inputs().map(|input| input.prevout()))
        .take(64)
        .collect();

    // Batch UTXO lookup for all transactions (single pass through HashMap)
    #[cfg(feature = "production")]
    {
        use crate::optimizations::prefetch;
        // Prefetch ahead for better cache performance (#prefetch: lookahead 8)
        for i in 0..prefetch_prevouts.len().min(8) {
            if i + 8 < prefetch_prevouts.len() {
                prefetch::prefetch_ahead(&prefetch_prevouts, i, 8);
            }
        }
    }

    // NOTE: utxo_cache was removed - overlay.get() is used directly for better performance
    // The cache was created but never used, causing unnecessary allocations

    // Sequential validation (CRITICAL FIX for intra-block dependencies)
    // CRITICAL: Transactions in the same block CAN spend outputs from earlier transactions
    // Parallel validation can't handle this because it validates all transactions against
    // the initial UTXO set. We must validate sequentially so each transaction can see
    // outputs from previous transactions in the same block.
    // NOTE: We still use the cached UTXO lookups for performance, but validate sequentially
    // rayon is included in production feature, so check for production
    #[cfg(feature = "production")]
    {
        // CRITICAL FIX: Use sequential validation with incremental UTXO overlay
        // This allows transactions to spend outputs from earlier transactions in the same block
        // UtxoOverlay is O(1) creation vs O(n) clone of the full UTXO set
        // Pre-allocate overlay with capacity (computed above)
        let overlay_add_cap = match intra_filter {
            Some(f) => f.len(),
            None => estimated_outputs.max(100),
        };
        let mut overlay: UtxoOverlay<'_, dyn crate::utxo_overlay::UtxoLookup> =
            if let Some(lookup) = ibd_utxo_lookup {
                UtxoOverlay::with_capacity(lookup, overlay_add_cap, estimated_inputs.max(100))
            } else {
                UtxoOverlay::with_capacity(
                    &utxo_set as &dyn crate::utxo_overlay::UtxoLookup,
                    overlay_add_cap,
                    estimated_inputs.max(100),
                )
            };
        // IBD: reuse caller-provided output Arc map (I2) when present. Avoid eagerly
        // building a local map when absent, as that duplicates every output allocation.
        let ibd_output_cache_ref = if ibd_mode && intra_filter.is_none() {
            context.ibd_block_outputs.as_deref()
        } else {
            None
        };
        let mut validation_results: Vec<Result<(ValidationResult, i64, bool)>> =
            Vec::with_capacity(block.tx_count());
        // NOTE: Undo entries are created when applying to real UTXO set, not during validation

        // prevout_script_pubkeys: per-tx allocation required (refs into overlay; must not outlive overlay mutation)
        // Block-level signature collectors. Script order is the stored index
        // `ecdsa_index_base + input_idx`, not the slot the row was written into.
        // Decision: docs/decisions/batch-sig-order.md
        #[cfg(feature = "production")]
        use std::sync::Arc;
        #[cfg(feature = "profile")]
        let validation_start = std::time::Instant::now();
        #[cfg(feature = "profile")]
        let total_input_lookup_time = std::time::Duration::ZERO;
        #[cfg(feature = "profile")]
        let mut total_script_time = std::time::Duration::ZERO;
        #[cfg(feature = "profile")]
        let mut total_tx_structure_time = std::time::Duration::ZERO;
        #[cfg(feature = "profile")]
        let total_overlay_apply_time = std::time::Duration::ZERO;
        #[cfg(feature = "profile")]
        let total_check_tx_inputs_time = std::time::Duration::ZERO;
        #[cfg(all(feature = "production", feature = "profile"))]
        let mut script_checks_queued_count: usize = 0;

        // Assume-valid skips script execution below. Transaction structure still runs.
        // A duplicate prevout is rejected here (CVE-2018-17144).
        #[cfg(feature = "profile")]
        let structure_start = std::time::Instant::now();
        let mut valid_tx_indices = Vec::with_capacity(block.tx_count());
        {
            let tx_count = block.tx_count();
            let tx_structure_results: Vec<(usize, Result<ValidationResult>)> = {
                if tx_count < 500 {
                    block
                        .txs()
                        .enumerate()
                        .map(|(i, tx)| (i, crate::transaction::check_transaction_ref(tx)))
                        .collect()
                } else {
                    use rayon::prelude::*;
                    (0..tx_count)
                        .into_par_iter()
                        .map(|i| {
                            let tx = block.tx(i).expect("tx index in range");
                            (i, crate::transaction::check_transaction_ref(tx))
                        })
                        .collect()
                }
            };
            for (i, result) in tx_structure_results {
                match result {
                    Ok(ValidationResult::Valid) => {
                        valid_tx_indices.push(i);
                    }
                    Ok(ValidationResult::Invalid(reason)) => {
                        validation_results.push(Ok((
                            ValidationResult::Invalid(format!("TX {i}: {reason}")),
                            0,
                            false,
                        )));
                    }
                    Err(e) => {
                        return Err(e);
                    }
                }
            }
        }
        #[cfg(feature = "profile")]
        {
            total_tx_structure_time += structure_start.elapsed();
        }

        // Stored batch index is `ecdsa_index_base + input_idx`. These counters are not that index.
        // Decision: docs/decisions/batch-sig-order.md
        #[cfg(feature = "production")]
        let total_ecdsa_inputs: usize = if skip_signatures {
            0
        } else {
            valid_tx_indices
                .iter()
                .map(|&idx| block.tx(idx).map(|t| t.input_count()).unwrap_or(0))
                .sum()
        };
        #[cfg(feature = "production")]
        let ecdsa_sub_counters: std::sync::Arc<Vec<std::sync::atomic::AtomicUsize>> =
            std::sync::Arc::new(
                (0..total_ecdsa_inputs)
                    .map(|_| std::sync::atomic::AtomicUsize::new(0))
                    .collect(),
            );
        #[cfg(feature = "production")]
        let ecdsa_index_base: usize = 0;

        // C/D: SoA collectors; created after total_inputs for pre-allocation.
        // Schnorr batching only when blvm-secp256k1 (crates.io secp256k1 has no batch API).
        #[cfg(all(feature = "production", feature = "blvm-secp256k1"))]
        let block_schnorr_collector = Arc::new(
            crate::bip348::SchnorrSignatureCollector::new_with_capacity(total_ecdsa_inputs),
        );
        #[cfg(all(feature = "production", feature = "blvm-secp256k1"))]
        let ecdsa_collect_threads = crate::ecdsa_timers::collect_threads();
        #[cfg(all(feature = "production", feature = "blvm-secp256k1"))]
        let block_ecdsa_collector = Arc::new(
            crate::ecdsa_batch::EcdsaSignatureCollector::new_with_capacity_mode(
                // Headroom for CHECKMULTISIG cartesian trials (overflow still works).
                total_ecdsa_inputs.saturating_mul(4).max(total_ecdsa_inputs),
                // Lock-free SoA only when single-threaded collect.
                ibd_mode && ecdsa_collect_threads < 2,
            ),
        );

        // Hoist for parallel block validation
        // Caller MUST pass Some(Arc<Block>) or Arc<FlatBlock> to avoid full block clone.
        #[cfg(all(feature = "production", feature = "rayon"))]
        let session_block_source: crate::checkqueue::SessionBlock = match block_source {
            ConnectBlockArcSource::Flat(flat) => crate::checkqueue::SessionBlock::Flat(flat),
            ConnectBlockArcSource::Owned {
                block_arc,
                witnesses,
                witnesses_arc,
            } => {
                let block_arc = match block_arc {
                    Some(a) => a,
                    None => {
                        return Err(ConsensusError::BlockValidation(
                            "block Arc required for production+rayon validation (caller must pass Some(Arc::new(block)))"
                                .into(),
                        ));
                    }
                };
                let witness_buffer: std::sync::Arc<Vec<Vec<Witness>>> =
                    witnesses_arc.map(Arc::clone).unwrap_or_else(|| {
                        if witnesses.is_empty() {
                            arc_empty_witness_rows()
                        } else {
                            Arc::new(witnesses.to_vec())
                        }
                    });
                crate::checkqueue::SessionBlock::Owned {
                    block: block_arc,
                    witnesses: witness_buffer,
                }
            }
        };
        #[cfg(all(feature = "production", feature = "rayon"))]
        let mut tx_contexts: Vec<crate::checkqueue::TxScriptContext> = Vec::new();
        #[cfg(all(feature = "production", feature = "rayon"))]
        let mut tx_bip341_slots: Vec<
            Option<std::sync::OnceLock<crate::taproot::Bip341PrecomputedHashes>>,
        > = Vec::new();
        #[cfg(all(feature = "production", feature = "rayon"))]
        let results_arc = Arc::new(crossbeam_queue::SegQueue::new());
        // Block-level buffers: build as local Vecs, freeze to Arc before session (immutable for workers).
        #[cfg(all(feature = "production", feature = "rayon"))]
        let total_inputs: usize = if skip_signatures {
            0
        } else {
            valid_tx_indices
                .iter()
                .map(|&i| block.tx(i).map(|t| t.input_count()).unwrap_or(0))
                .sum()
        };
        #[cfg(all(feature = "production", feature = "rayon"))]
        let mut script_pubkey_vec: Vec<u8> =
            Vec::with_capacity(total_inputs.saturating_mul(64).min(256 * 1024));
        #[cfg(all(feature = "production", feature = "rayon"))]
        let mut prevout_values_vec: Vec<i64> = Vec::with_capacity(total_inputs);
        #[cfg(all(feature = "production", feature = "rayon"))]
        let mut script_pubkey_indices_vec: Vec<(usize, usize)> = Vec::with_capacity(total_inputs);

        // Dedicated script workers: build buffers+tx_contexts, freeze to Arc, create session, add checks.
        #[cfg(all(feature = "production", feature = "rayon"))]
        {
            use crate::checkqueue::{TxScriptContext, UnifiedSessionContext};

            let block_ref = block;
            let time_ctx = time_context;
            let mut queue_results: Vec<Option<Result<(ValidationResult, i64, bool)>>> =
                vec![None; valid_tx_indices.len()];

            let mut early_return: Option<
                std::result::Result<ConnectQueueEarlyExit, ConsensusError>,
            > = None;
            let median_time_past = time_ctx
                .map(|ctx| ctx.median_time_past)
                .filter(|&mtp| mtp > 0);

            let mut ecdsa_index_base: usize = 0;

            // Sighash midstate cache: None = use thread-local (avoids Mutex contention across workers).

            // Q: Pre-allocate tx_checks Vec at block level; reuse per tx via add_from_slice
            // Reusable refs into script_pubkey_buffer; avoid per-tx Vec alloc
            // Reusable UTXO data (value, is_coinbase, height) — copy in tight loop, no refs held
            let mut utxo_data_reusable: Vec<Option<(i64, bool, u64)>> = Vec::with_capacity(256);
            let mut block_checks_buf: Vec<crate::checkqueue::ScriptCheck> =
                Vec::with_capacity(total_inputs.min(2048));
            // Indexed by ecdsa_index_base + input_idx (same dense space as ECDSA collect).
            // Filled for non-SegWit multi-input P2PKH/SIGHASH_ALL txs via midstate batch;
            // None = worker computes on demand (verify_p2pkh_inline).
            #[cfg(feature = "production")]
            let mut precomputed_sighashes: Vec<Option<[u8; 32]>> = Vec::with_capacity(total_inputs);
            #[cfg(feature = "production")]
            let mut precomputed_p2pkh_hashes: Vec<Option<[u8; 20]>> =
                Vec::with_capacity(total_inputs);
            #[cfg(all(feature = "production", feature = "profile"))]
            {
                let _ = crate::script_profile::get_and_reset_script_sub_timing();
                let _ = crate::script_profile::get_and_reset_p2pkh_timing();
            }

            #[cfg(feature = "profile")]
            let script_start = std::time::Instant::now();

            for (loop_idx, &i) in valid_tx_indices.iter().enumerate() {
                if early_return.is_some() {
                    break;
                }
                let tx = block_ref.tx(i).expect("tx index in range");
                let has_wit_i = segwit_active && tx.has_non_empty_witness();
                let tx_flags_i = block_script_verify_flags;

                let (input_valid, fee, prevout_values_range, script_pubkey_indices_range) = if tx
                    .is_coinbase()
                {
                    match crate::sigop::get_transaction_sigop_cost_ref(tx, &overlay, tx_flags_i) {
                        Ok(cost) => {
                            total_sigop_cost = match total_sigop_cost.checked_add(cost) {
                                Some(v) => v,
                                None => {
                                    early_return = Some(Err(ConsensusError::BlockValidation(
                                        "Sigop cost overflow".into(),
                                    )));
                                    break;
                                }
                            };
                            if total_sigop_cost > crate::constants::MAX_BLOCK_SIGOPS_COST {
                                early_return = Some(Ok(ConnectQueueEarlyExit::Invalid(format!(
                                    "Block sigop cost {total_sigop_cost} exceeds maximum {}",
                                    crate::constants::MAX_BLOCK_SIGOPS_COST
                                ))));
                                break;
                            }
                        }
                        Err(e) => {
                            early_return = Some(Err(e));
                            break;
                        }
                    };
                    (ValidationResult::Valid, 0, (0, 0), (0, 0))
                } else if skip_signatures {
                    // Scripts are skipped. Signature-operation cost is not.
                    match crate::sigop::get_transaction_sigop_cost_ref(tx, &overlay, tx_flags_i) {
                        Ok(cost) => {
                            total_sigop_cost = match total_sigop_cost.checked_add(cost) {
                                Some(v) => v,
                                None => {
                                    early_return = Some(Err(ConsensusError::BlockValidation(
                                        "Sigop cost overflow".into(),
                                    )));
                                    break;
                                }
                            };
                            if total_sigop_cost > crate::constants::MAX_BLOCK_SIGOPS_COST {
                                early_return = Some(Ok(ConnectQueueEarlyExit::Invalid(format!(
                                    "Block sigop cost {total_sigop_cost} exceeds maximum {}",
                                    crate::constants::MAX_BLOCK_SIGOPS_COST
                                ))));
                                break;
                            }
                        }
                        Err(e) => {
                            early_return = Some(Err(e));
                            break;
                        }
                    }
                    if let Some(msg) = crate::bip_validation::check_bip54_sigop_limit_ref(
                        bip54_active,
                        tx,
                        &overlay,
                        tx_flags_i,
                    )? {
                        early_return = Some(Ok(ConnectQueueEarlyExit::Invalid(msg.to_string())));
                        break;
                    }
                    utxo_data_reusable.clear();
                    utxo_data_reusable.reserve(tx.input_count());
                    let mut utxo_missing: Option<(usize, crate::types::OutPoint)> = None;
                    for (input_idx, input) in tx.inputs().enumerate() {
                        let prevout = input.prevout();
                        match overlay.get(&prevout) {
                            Some(u) => {
                                utxo_data_reusable.push(Some((u.value, u.is_coinbase, u.height)));
                            }
                            None => {
                                utxo_data_reusable.push(None);
                                utxo_missing = Some((input_idx, prevout));
                                break;
                            }
                        }
                    }
                    if let Some((idx, prevout)) = utxo_missing {
                        early_return = Some(Ok(ConnectQueueEarlyExit::Invalid(format!(
                            "UTXO not found for input {} (prevout {}:{} tx_idx={})",
                            idx,
                            hex::encode(prevout.hash),
                            prevout.index,
                            i,
                        ))));
                        break;
                    }
                    let (input_valid, fee) =
                        match crate::transaction::check_tx_inputs_with_owned_data_ref(
                            tx,
                            height,
                            &utxo_data_reusable,
                        ) {
                            Ok(x) => x,
                            Err(e) => {
                                early_return = Some(Err(e));
                                break;
                            }
                        };
                    (input_valid, fee, (0, 0), (0, 0))
                } else {
                    // Full path: build utxo_refs for sigop + script check buffers.
                    utxo_data_reusable.clear();
                    utxo_data_reusable.reserve(tx.input_count());
                    let mut utxo_refs: Vec<Option<&crate::types::UTXO>> =
                        Vec::with_capacity(tx.input_count());
                    let pv_start = prevout_values_vec.len();
                    let spi_start = script_pubkey_indices_vec.len();
                    let mut utxo_missing: Option<(usize, crate::types::OutPoint)> = None;
                    for (input_idx, input) in tx.inputs().enumerate() {
                        let prevout = input.prevout();
                        match overlay.get(&prevout) {
                            Some(u) => {
                                utxo_refs.push(Some(u));
                                utxo_data_reusable.push(Some((u.value, u.is_coinbase, u.height)));
                                prevout_values_vec.push(u.value);
                                let start = script_pubkey_vec.len();
                                script_pubkey_vec.extend_from_slice(u.script_pubkey.as_ref());
                                script_pubkey_indices_vec.push((start, u.script_pubkey.len()));
                            }
                            None => {
                                utxo_refs.push(None);
                                utxo_data_reusable.push(None);
                                utxo_missing = Some((input_idx, prevout));
                                break;
                            }
                        }
                    }
                    if let Some((idx, prevout)) = utxo_missing {
                        early_return = Some(Ok(ConnectQueueEarlyExit::Invalid(format!(
                            "UTXO not found for input {} (prevout {}:{} tx_idx={})",
                            idx,
                            hex::encode(prevout.hash),
                            prevout.index,
                            i,
                        ))));
                        break;
                    }
                    match crate::sigop::get_transaction_sigop_cost_with_utxos_ref(
                        tx, &utxo_refs, tx_flags_i,
                    ) {
                        Ok(cost) => {
                            total_sigop_cost = match total_sigop_cost.checked_add(cost) {
                                Some(v) => v,
                                None => {
                                    early_return = Some(Err(ConsensusError::BlockValidation(
                                        "Sigop cost overflow".into(),
                                    )));
                                    break;
                                }
                            };
                            if total_sigop_cost > crate::constants::MAX_BLOCK_SIGOPS_COST {
                                early_return = Some(Ok(ConnectQueueEarlyExit::Invalid(format!(
                                    "Block sigop cost {total_sigop_cost} exceeds maximum {}",
                                    crate::constants::MAX_BLOCK_SIGOPS_COST
                                ))));
                                break;
                            }
                        }
                        Err(e) => {
                            early_return = Some(Err(e));
                            break;
                        }
                    }
                    if let Some(msg) = crate::bip_validation::check_bip54_sigop_limit_ref(
                        bip54_active,
                        tx,
                        &overlay,
                        tx_flags_i,
                    )? {
                        early_return = Some(Ok(ConnectQueueEarlyExit::Invalid(msg.to_string())));
                        break;
                    }
                    drop(utxo_refs);
                    let (input_valid, fee) =
                        match crate::transaction::check_tx_inputs_with_owned_data_ref(
                            tx,
                            height,
                            &utxo_data_reusable,
                        ) {
                            Ok(x) => x,
                            Err(e) => {
                                early_return = Some(Err(e));
                                break;
                            }
                        };
                    let pv_count = prevout_values_vec.len() - pv_start;
                    let spi_count = script_pubkey_indices_vec.len() - spi_start;
                    (
                        input_valid,
                        fee,
                        (pv_start, pv_count),
                        (spi_start, spi_count),
                    )
                };

                if !matches!(input_valid, ValidationResult::Valid) {
                    queue_results[loop_idx] = Some(Ok((
                        ValidationResult::Invalid(format!(
                            "Invalid transaction inputs at index {i}"
                        )),
                        0,
                        false,
                    )));
                    continue;
                }

                if tx.is_coinbase() || skip_signatures {
                    let tx_id = tx_ids[i];
                    crate::utxo_overlay::apply_transaction_to_overlay_filtered_ref(
                        &mut overlay,
                        tx,
                        tx_id,
                        height,
                        ibd_output_cache_ref,
                        intra_filter,
                    );
                    queue_results[loop_idx] = Some(Ok((ValidationResult::Valid, fee, true)));
                    continue;
                }

                // Reuse tx_flags_i from sigop (same has_witness)
                let flags = tx_flags_i;

                #[cfg(feature = "production")]
                let (needs_bip143, has_p2tr_input) = {
                    let (spi_base, spi_count) = script_pubkey_indices_range;
                    let spi = script_pubkey_indices_vec.as_slice();
                    let buf = script_pubkey_vec.as_slice();
                    let mut any_non_p2tr = false;
                    let mut any_p2tr = false;
                    for j in 0..spi_count {
                        let (start, len) = spi[spi_base + j];
                        let spk = if start + len <= buf.len() {
                            &buf[start..start + len]
                        } else {
                            &[]
                        };
                        if spk.len() == 34 && spk[0] == OP_1 && spk[1] == PUSH_32_BYTES {
                            any_p2tr = true;
                        } else if spk.len() == 34 && spk[0] == OP_2 && spk[1] == PUSH_32_BYTES {
                            // P2MR uses BIP341/342 sighashes, not BIP143; allocate the shared
                            // BIP341 precompute slot for multi-input transactions too.
                            any_p2tr = true;
                        } else {
                            any_non_p2tr = true;
                        }
                    }
                    (any_non_p2tr, any_p2tr)
                };

                #[cfg(feature = "production")]
                let bip143 = if has_wit_i && needs_bip143 {
                    Some(
                        crate::transaction_hash::Bip143PrecomputedHashes::compute_ref(tx, &[], &[]),
                    )
                } else {
                    None
                };

                let tx_ctx_idx = tx_contexts.len();
                tx_contexts.push(TxScriptContext {
                    tx_index: i,
                    prevout_values_range,
                    script_pubkey_indices_range,
                    flags,
                    #[cfg(feature = "production")]
                    bip143,
                    loop_idx,
                    fee,
                    ecdsa_index_base,
                    #[cfg(feature = "production")]
                    sighash_midstate_cache: None, // thread-local used when None
                });
                tx_bip341_slots.push(if has_p2tr_input && tx.input_count() >= 2 {
                    Some(std::sync::OnceLock::new())
                } else {
                    None
                });

                // Build ScriptChecks in first loop (single pass).
                let tx_ctx_idx = tx_contexts.len() - 1;
                let (spi_base, spi_count) = script_pubkey_indices_range;
                let (pv_base, pv_count) = prevout_values_range;
                let spi = script_pubkey_indices_vec.as_slice();
                let pv = prevout_values_vec.as_slice();
                // Script exec cache: skip all checks if (witness_hash, flags) cached.
                #[cfg(all(feature = "production", feature = "rayon"))]
                if segwit_active
                    && crate::script_exec_cache::enabled()
                    && tx.witness_stack_count() == Some(tx.input_count())
                {
                    let prev_scripts: Vec<&[u8]> = (0..spi_count)
                        .map(|j| {
                            let (off, len) = spi[spi_base + j];
                            &script_pubkey_vec[off..off + len]
                        })
                        .collect();
                    let key = crate::script_exec_cache::compute_key_ref(
                        tx,
                        flags,
                        &pv[pv_base..pv_base + pv_count],
                        &prev_scripts,
                    );
                    if crate::script_exec_cache::contains(&key) {
                        let n = tx.input_count();
                        let synthetic: Vec<_> = (0..n).map(|_| (tx_ctx_idx, true)).collect();
                        results_arc.push(synthetic);
                        queue_results[loop_idx] = Some(Ok((ValidationResult::Valid, fee, true)));
                        #[cfg(feature = "production")]
                        {
                            precomputed_sighashes.extend(std::iter::repeat_n(None, n));
                            precomputed_p2pkh_hashes.extend(std::iter::repeat_n(None, n));
                        }
                        ecdsa_index_base += n;
                        let tx_id = tx_ids[i];
                        crate::utxo_overlay::apply_transaction_to_overlay_filtered_ref(
                            &mut overlay,
                            tx,
                            tx_id,
                            height,
                            ibd_output_cache_ref,
                            intra_filter,
                        );
                        continue;
                    }
                }
                // Legacy P2PKH/SIGHASH_ALL: midstate-share all sighashes once per tx
                // (same helper as sequential connect). Workers read by ecdsa index.
                #[cfg(feature = "production")]
                {
                    debug_assert_eq!(precomputed_sighashes.len(), ecdsa_index_base);
                    let n_in = tx.input_count();
                    if !has_wit_i && n_in >= 2 {
                        let mut spks: Vec<&[u8]> = Vec::with_capacity(n_in);
                        let mut ok = true;
                        for j in 0..n_in {
                            let (spk_off, spk_l) = if j < spi_count {
                                spi[spi_base + j]
                            } else {
                                ok = false;
                                break;
                            };
                            let end = spk_off.saturating_add(spk_l);
                            if end > script_pubkey_vec.len() {
                                ok = false;
                                break;
                            }
                            spks.push(&script_pubkey_vec[spk_off..end]);
                        }
                        if ok {
                            precomputed_sighashes
                                .extend(try_batch_precompute_sighashes_ibd(tx, &spks));
                        } else {
                            precomputed_sighashes.extend(std::iter::repeat_n(None, n_in));
                        }
                    } else {
                        precomputed_sighashes.extend(std::iter::repeat_n(None, n_in));
                    }
                    // HASH160(pubkey) for every parseable P2PKH scriptSig (any n_in).
                    debug_assert_eq!(precomputed_p2pkh_hashes.len(), ecdsa_index_base);
                    for inp in tx.inputs() {
                        precomputed_p2pkh_hashes
                            .push(try_precompute_p2pkh_hash160(inp.script_sig()));
                    }
                }

                for j in 0..tx.input_count() {
                    let (spk_off, spk_l) = if j < spi_count {
                        spi[spi_base + j]
                    } else {
                        (0, 0)
                    };
                    let pv_val = if j < pv_count { pv[pv_base + j] } else { 0 };
                    let input_flags = flags;
                    block_checks_buf.push(crate::checkqueue::ScriptCheck {
                        tx_ctx_idx,
                        input_idx: j,
                        spk_offset: spk_off as u32,
                        spk_len: spk_l as u32,
                        prevout_value: pv_val,
                        flags: input_flags,
                    });
                }

                ecdsa_index_base += tx.input_count();

                let tx_id = tx_ids[i];
                crate::utxo_overlay::apply_transaction_to_overlay_filtered_ref(
                    &mut overlay,
                    tx,
                    tx_id,
                    height,
                    ibd_output_cache_ref,
                    intra_filter,
                );
            }

            if let Some(r) = early_return.take() {
                match r {
                    Ok(ConnectQueueEarlyExit::Invalid(msg)) => {
                        return Ok(ProductionTxFlow::Stop(invalid_block_result(
                            utxo_set, tx_ids, msg,
                        )));
                    }
                    Err(e) => return Err(e),
                }
            }

            // Assume-valid (or all txs satisfied via script-exec cache): no ScriptChecks queued.
            // Skip parallel script-check session setup, empty run_checks_sequential, and redundant Arc clones.
            if block_checks_buf.is_empty() {
                for r in queue_results {
                    match r {
                        None => {
                            return Err(ConsensusError::BlockValidation(
                                "Internal error: script check queue slot not filled".into(),
                            ));
                        }
                        Some(Ok(triple)) => validation_results.push(Ok(triple)),
                        Some(Err(e)) => return Err(e),
                    }
                }
                #[cfg(all(feature = "production", feature = "profile"))]
                {
                    script_checks_queued_count = 0;
                }
            } else {
                let tx_contexts_arc = Arc::new(tx_contexts);
                let script_pubkey_buffer = Arc::new(script_pubkey_vec);
                let prevout_values_buffer = Arc::new(prevout_values_vec);
                let script_pubkey_indices_buffer = Arc::new(script_pubkey_indices_vec);
                #[cfg(all(feature = "production", feature = "blvm-secp256k1"))]
                let schnorr_collector = if use_per_sig_schnorr() {
                    None
                } else {
                    Some(Arc::clone(&block_schnorr_collector))
                };
                #[cfg(all(feature = "production", not(feature = "blvm-secp256k1")))]
                let schnorr_collector: Option<
                    Arc<crate::bip348::SchnorrSignatureCollector>,
                > = None;
                #[cfg(all(feature = "production", feature = "blvm-secp256k1"))]
                let ecdsa_collector = if use_ecdsa_batch_collect() {
                    Some(Arc::clone(&block_ecdsa_collector))
                } else {
                    None
                };

                // Calling thread unless IBD, collect threads >= 2, and at least 32 inputs.
                // Decision: docs/decisions/ibd-serial-script-checks.md
                const SMALL_BLOCK_THRESHOLD: usize = 32;
                let precomputed_sighashes_arc = Arc::new(precomputed_sighashes);
                let precomputed_p2pkh_hashes_arc = Arc::new(precomputed_p2pkh_hashes);

                let ecdsa_collect_n = crate::ecdsa_timers::collect_threads();
                let use_serial_path =
                    (ibd_mode && ecdsa_collect_n < 2) || total_inputs < SMALL_BLOCK_THRESHOLD;
                let check_results = {
                    let rayon_session = Arc::new(UnifiedSessionContext {
                        block_source: session_block_source,
                        prevout_values_buffer: Arc::clone(&prevout_values_buffer),
                        script_pubkey_indices_buffer: Arc::clone(&script_pubkey_indices_buffer),
                        script_pubkey_buffer: Arc::clone(&script_pubkey_buffer),
                        tx_contexts: Arc::clone(&tx_contexts_arc),
                        #[cfg(feature = "production")]
                        ecdsa_sub_counters: Arc::clone(&ecdsa_sub_counters),
                        #[cfg(feature = "production")]
                        schnorr_collector,
                        #[cfg(all(feature = "production", feature = "blvm-secp256k1"))]
                        ecdsa_collector,
                        height,
                        median_time_past,
                        network,
                        activation: context.activation.clone(),
                        results: Arc::clone(&results_arc),
                        #[cfg(feature = "production")]
                        precomputed_sighashes: Arc::clone(&precomputed_sighashes_arc),
                        #[cfg(feature = "production")]
                        precomputed_p2pkh_hashes: Arc::clone(&precomputed_p2pkh_hashes_arc),
                    });

                    use rayon::prelude::*;
                    let process_check = |c: &crate::checkqueue::ScriptCheck| -> std::result::Result<
                            (usize, bool),
                            ConsensusError,
                        > {
                            let session = rayon_session.as_ref();
                            let buffer = session.script_pubkey_buffer.as_slice();
                            let ctx = &session.tx_contexts[c.tx_ctx_idx];
                            let tx = session.block_source.tx(ctx.tx_index);
                            let input_ss = tx
                                .input(c.input_idx)
                                .map(|inp| inp.script_sig())
                                .unwrap_or(&[]);
                            let flags = ctx.flags;
                            // BIP141: a non-empty witness on these legacy shapes is
                            // SCRIPT_ERR_WITNESS_UNEXPECTED. Decline the fast path.
                            let unexpected_witness = (flags
                                & crate::script::flags::SCRIPT_VERIFY_WITNESS)
                                != 0
                                && session
                                    .block_source
                                    .witness_stack(ctx.tx_index, c.input_idx)
                                    .is_some_and(|w| !w.is_empty());
                            let height = session.height;
                            let network = session.network;
                            let s = c.spk_offset as usize;
                            let l = c.spk_len as usize;
                            let script_pubkey = if s + l <= buffer.len() {
                                &buffer[s..s + l]
                            } else {
                                &[]
                            };

                            let spk_len = script_pubkey.len();
                            let last_byte = if spk_len > 0 {
                                script_pubkey[spk_len - 1]
                            } else {
                                0
                            };

                            // P2PK fast path: push opcode equals the key length, then OP_CHECKSIG.
                            // Gate: script_sig must parse as exactly <sig> (1 push).
                            if !unexpected_witness
                                && crate::script::canonical_p2pk_pubkey(script_pubkey).is_some()
                                && crate::script::parse_p2pk_script_sig(input_ss).is_some()
                            {
                                #[cfg(all(feature = "production", feature = "blvm-secp256k1"))]
                                let collect = session
                                    .ecdsa_collector
                                    .as_ref()
                                    .map(|col| (col.as_ref(), ctx.ecdsa_index_base + c.input_idx));
                                #[cfg(all(feature = "production", feature = "profile"))]
                                let _arm_t0 = std::time::Instant::now();
                                let out = crate::script::verify_p2pk_inline_ref(
                                    input_ss,
                                    script_pubkey,
                                    flags,
                                    tx,
                                    c.input_idx,
                                    height,
                                    network,
                                    #[cfg(all(
                                        feature = "production",
                                        feature = "blvm-secp256k1"
                                    ))]
                                    collect,
                                )
                                .or_else(crate::script_err_as_false).map(|v| (c.tx_ctx_idx, v))
                                .map_err(|e| {
                                    ConsensusError::BlockValidation(
                                        format!(
                                            "P2PK tx {} input {}: {}",
                                            ctx.tx_index, c.input_idx, e
                                        )
                                        .into(),
                                    )
                                });
                                #[cfg(all(feature = "production", feature = "profile"))]
                                crate::script_profile::note_arm_p2pk(
                                    _arm_t0.elapsed().as_nanos() as u64
                                );
                                return out;
                            }

                            // P2PKH fast path only when the scriptSig is exactly two data pushes.
                            // Any other scriptSig falls through. It is not rejected here.
                            // Decision: docs/decisions/p2pkh-two-push-gate.md
                            if !unexpected_witness
                                && spk_len == 25
                                && script_pubkey[0] == OP_DUP
                                && script_pubkey[1] == OP_HASH160
                                && script_pubkey[2] == PUSH_20_BYTES
                                && script_pubkey[23] == OP_EQUALVERIFY
                                && last_byte == OP_CHECKSIG
                                && crate::script::parse_p2pkh_script_sig(input_ss).is_some()
                            {
                                #[cfg(all(feature = "production", feature = "blvm-secp256k1"))]
                                let collect = session
                                    .ecdsa_collector
                                    .as_ref()
                                    .map(|col| (col.as_ref(), ctx.ecdsa_index_base + c.input_idx));
                                #[cfg(feature = "production")]
                                let pre_idx = ctx.ecdsa_index_base + c.input_idx;
                                #[cfg(feature = "production")]
                                let pre_sighash = session
                                    .precomputed_sighashes
                                    .get(pre_idx)
                                    .copied()
                                    .flatten();
                                #[cfg(feature = "production")]
                                let pre_hash160 = session
                                    .precomputed_p2pkh_hashes
                                    .get(pre_idx)
                                    .copied()
                                    .flatten();
                                #[cfg(all(feature = "production", feature = "profile"))]
                                let _arm_t0 = std::time::Instant::now();
                                let out = crate::script::verify_p2pkh_inline_ref(
                                    input_ss,
                                    script_pubkey,
                                    flags,
                                    tx,
                                    c.input_idx,
                                    height,
                                    network,
                                    pre_sighash,
                                    pre_hash160,
                                    #[cfg(all(
                                        feature = "production",
                                        feature = "blvm-secp256k1"
                                    ))]
                                    collect,
                                )
                                .or_else(crate::script_err_as_false).map(|v| (c.tx_ctx_idx, v))
                                .map_err(|e| {
                                    ConsensusError::BlockValidation(
                                        format!(
                                            "P2PKH tx {} input {}: {}",
                                            ctx.tx_index, c.input_idx, e
                                        )
                                        .into(),
                                    )
                                });
                                #[cfg(all(feature = "production", feature = "profile"))]
                                crate::script_profile::note_arm_p2pkh(
                                    _arm_t0.elapsed().as_nanos() as u64
                                );
                                return out;
                            }

                            // Nested P2WPKH only for a 23-byte push-22 scriptSig and a witness of length 2.
                            // Any other witness length falls through. It is not rejected here.
                            // Decision: docs/decisions/ibd-nested-p2wpkh-arm.md
                            if p2wpkh_ibd_arm_enabled()
                                && session.activation.is_fork_active(ForkId::SegWit, height)
                                && (flags & crate::script::flags::SCRIPT_VERIFY_P2SH) != 0
                                && spk_len == 23
                                && script_pubkey[0] == OP_HASH160
                                && script_pubkey[1] == PUSH_20_BYTES
                                && script_pubkey[22] == OP_EQUAL
                            {
                                let ss = input_ss;
                                // push(22) ‖ OP_0 ‖ PUSH_20 ‖ <20-byte program>
                                let nested_p2wpkh_redeem = ss.len() == 23
                                    && ss[0] == 22
                                    && ss[1] == OP_0
                                    && ss[2] == PUSH_20_BYTES;
                                if nested_p2wpkh_redeem {
                                    if let Some(witness) = session
                                        .block_source
                                        .witness_stack(ctx.tx_index, c.input_idx)
                                        .filter(|w| !w.is_empty())
                                        .filter(|w| w.len() == 2)
                                    {
                                        #[cfg(all(
                                            feature = "production",
                                            feature = "blvm-secp256k1"
                                        ))]
                                        let collect = session.ecdsa_collector.as_ref().map(|col| {
                                            (col.as_ref(), ctx.ecdsa_index_base + c.input_idx)
                                        });
                                        let (pv_base, pv_count) = ctx.prevout_values_range;
                                        let prevout_slice =
                                            &session.prevout_values_buffer[pv_base..][..pv_count];
                                        let prevout_value =
                                            prevout_slice.get(c.input_idx).copied().unwrap_or(0);
                                        #[cfg(all(feature = "production", feature = "profile"))]
                                        let _arm_t0 = std::time::Instant::now();
                                        let out = crate::script::verify_p2wpkh_in_p2sh_inline_ref(
                                            ss,
                                            witness,
                                            script_pubkey,
                                            flags,
                                            tx,
                                            c.input_idx,
                                            prevout_value,
                                            height,
                                            network,
                                            ctx.bip143.as_ref(),
                                            #[cfg(all(
                                                feature = "production",
                                                feature = "blvm-secp256k1"
                                            ))]
                                            collect,
                                        )
                                        .or_else(crate::script_err_as_false).map(|v| (c.tx_ctx_idx, v))
                                        .map_err(|e| {
                                            ConsensusError::BlockValidation(
                                                format!(
                                                    "P2WPKH-in-P2SH tx {} input {}: {}",
                                                    ctx.tx_index, c.input_idx, e
                                                )
                                                .into(),
                                            )
                                        });
                                        #[cfg(all(feature = "production", feature = "profile"))]
                                        crate::script_profile::note_arm_p2wpkh(
                                            _arm_t0.elapsed().as_nanos() as u64,
                                        );
                                        return out;
                                    }
                                }
                            }

                            // Native P2WPKH IBD arm (default-on; BLVM_P2WPKH_IBD_ARM=0 disables).
                            if p2wpkh_ibd_arm_enabled()
                                && session.activation.is_fork_active(ForkId::SegWit, height)
                                && spk_len == 22
                                && script_pubkey[0] == OP_0
                                && script_pubkey[1] == PUSH_20_BYTES
                                && input_ss.is_empty()
                            {
                                if let Some(witness) = session
                                    .block_source
                                    .witness_stack(ctx.tx_index, c.input_idx)
                                    .filter(|w| !w.is_empty())
                                    .filter(|w| w.len() == 2)
                                {
                                    #[cfg(all(feature = "production", feature = "blvm-secp256k1"))]
                                    let collect = session.ecdsa_collector.as_ref().map(|col| {
                                        (col.as_ref(), ctx.ecdsa_index_base + c.input_idx)
                                    });
                                    // BIP143 must not read the legacy P2PKH sighash table.
                                    // Decision: docs/decisions/p2wpkh-skips-legacy-sighash.md
                                    let pre_sighash = None;
                                    let (pv_base, pv_count) = ctx.prevout_values_range;
                                    let prevout_slice =
                                        &session.prevout_values_buffer[pv_base..][..pv_count];
                                    let prevout_value =
                                        prevout_slice.get(c.input_idx).copied().unwrap_or(0);
                                    #[cfg(all(feature = "production", feature = "profile"))]
                                    let _arm_t0 = std::time::Instant::now();
                                    let out = crate::script::verify_p2wpkh_inline_ref(
                                        witness,
                                        script_pubkey,
                                        flags,
                                        tx,
                                        c.input_idx,
                                        prevout_value,
                                        height,
                                        network,
                                        ctx.bip143.as_ref(),
                                        pre_sighash,
                                        #[cfg(all(
                                            feature = "production",
                                            feature = "blvm-secp256k1"
                                        ))]
                                        collect,
                                    )
                                    .or_else(crate::script_err_as_false).map(|v| (c.tx_ctx_idx, v))
                                    .map_err(|e| {
                                        ConsensusError::BlockValidation(
                                            format!(
                                                "P2WPKH tx {} input {}: {}",
                                                ctx.tx_index, c.input_idx, e
                                            )
                                            .into(),
                                        )
                                    });
                                    #[cfg(all(feature = "production", feature = "profile"))]
                                    crate::script_profile::note_arm_p2wpkh(
                                        _arm_t0.elapsed().as_nanos() as u64,
                                    );
                                    return out;
                                }
                            }

                            // Nested P2WSH-in-P2SH — ATTR binder (was counted as fallback).
                            if session.activation.is_fork_active(ForkId::SegWit, height)
                                && (flags & crate::script::flags::SCRIPT_VERIFY_P2SH) != 0
                                && spk_len == 23
                                && script_pubkey[0] == OP_HASH160
                                && script_pubkey[1] == PUSH_20_BYTES
                                && script_pubkey[22] == OP_EQUAL
                            {
                                let ss = input_ss;
                                // push(34) ‖ OP_0 ‖ PUSH_32 ‖ <32-byte program>
                                let nested_p2wsh = ss.len() == 35
                                    && ss[0] == 34
                                    && ss[1] == OP_0
                                    && ss[2] == PUSH_32_BYTES;
                                if nested_p2wsh {
                                    if let Some(witness) = session
                                        .block_source
                                        .witness_stack(ctx.tx_index, c.input_idx)
                                        .filter(|w| !w.is_empty())
                                    {
                                        let pv = session.prevout_values_buffer.as_slice();
                                        let spi = session.script_pubkey_indices_buffer.as_slice();
                                        let (pv_base, pv_count) = ctx.prevout_values_range;
                                        let prevout_slice = &pv[pv_base..][..pv_count];
                                        let (spi_base, spi_count) = ctx.script_pubkey_indices_range;
                                        let refs: Vec<&[u8]> = (0..spi_count)
                                            .map(|j| {
                                                let (start, len) = spi[spi_base + j];
                                                if start + len <= buffer.len() {
                                                    &buffer[start..start + len]
                                                } else {
                                                    &[]
                                                }
                                            })
                                            .collect();
                                        #[cfg(all(feature = "production", feature = "profile"))]
                                        let _arm_t0 = std::time::Instant::now();
                                        if let Some(result) =
                                            crate::script::try_verify_p2wsh_in_p2sh_fast_path(
                                                input_ss,
                                                script_pubkey,
                                                witness,
                                                flags,
                                                tx,
                                                c.input_idx,
                                                prevout_slice,
                                                &refs,
                                                Some(height),
                                                session.median_time_past,
                                                network,
                                                None,
                                                ctx.bip143.as_ref(),
                                                #[cfg(feature = "production")]
                                                ctx.sighash_midstate_cache.as_ref(),
                                                #[cfg(all(
                                                    feature = "production",
                                                    feature = "blvm-secp256k1"
                                                ))]
                                                session.ecdsa_collector.as_ref().map(|col| {
                                                    (
                                                        col.as_ref(),
                                                        ctx.ecdsa_index_base + c.input_idx,
                                                    )
                                                }),
                                            )
                                        {
                                            #[cfg(all(
                                                feature = "production",
                                                feature = "profile"
                                            ))]
                                            crate::script_profile::note_arm_p2wsh(
                                                _arm_t0.elapsed().as_nanos() as u64,
                                            );
                                            return result.or_else(crate::script_err_as_false).map(|v| (c.tx_ctx_idx, v)).map_err(
                                                |e| {
                                                    ConsensusError::BlockValidation(
                                                        format!(
                                                            "P2WSH-in-P2SH tx {} input {}: {}",
                                                            ctx.tx_index, c.input_idx, e
                                                        )
                                                        .into(),
                                                    )
                                                },
                                            );
                                        }
                                    }
                                }
                            }

                            // P2SH-multisig: defer ECDSA trials to SoA/GPU when collector present.
                            #[cfg(all(feature = "production", feature = "blvm-secp256k1"))]
                            if !unexpected_witness
                                && (flags & crate::script::flags::SCRIPT_VERIFY_P2SH) != 0
                                && spk_len == 23
                                && script_pubkey[0] == OP_HASH160
                                && script_pubkey[1] == PUSH_20_BYTES
                                && script_pubkey[22] == OP_EQUAL
                            {
                                let pv = session.prevout_values_buffer.as_slice();
                                let spi = session.script_pubkey_indices_buffer.as_slice();
                                let (pv_base, pv_count) = ctx.prevout_values_range;
                                let prevout_slice = &pv[pv_base..][..pv_count];
                                let (spi_base, spi_count) = ctx.script_pubkey_indices_range;
                                let refs: Vec<&[u8]> = (0..spi_count)
                                    .map(|j| {
                                        let (start, len) = spi[spi_base + j];
                                        if start + len <= buffer.len() {
                                            &buffer[start..start + len]
                                        } else {
                                            &[]
                                        }
                                    })
                                    .collect();
                                #[cfg(all(feature = "production", feature = "profile"))]
                                let _arm_t0 = std::time::Instant::now();
                                if let Some(result) = crate::script::try_verify_p2sh_multisig_ibd(
                                    input_ss,
                                    script_pubkey,
                                    flags,
                                    tx,
                                    c.input_idx,
                                    prevout_slice,
                                    &refs,
                                    Some(height),
                                    network,
                                    ctx.sighash_midstate_cache.as_ref(),
                                    session.ecdsa_collector.as_deref(),
                                ) {
                                    #[cfg(all(feature = "production", feature = "profile"))]
                                    crate::script_profile::note_arm_p2sh_multisig(
                                        _arm_t0.elapsed().as_nanos() as u64,
                                    );
                                    return result.or_else(crate::script_err_as_false).map(|v| (c.tx_ctx_idx, v)).map_err(|e| {
                                        ConsensusError::BlockValidation(
                                            format!(
                                                "P2SH-multisig tx {} input {}: {}",
                                                ctx.tx_index, c.input_idx, e
                                            )
                                            .into(),
                                        )
                                    });
                                }
                            }

                            // Fallback: full interpreter path
                            #[cfg(all(feature = "production", feature = "profile"))]
                            let _arm_t0 = std::time::Instant::now();
                            let pv = session.prevout_values_buffer.as_slice();
                            let spi = session.script_pubkey_indices_buffer.as_slice();
                            let (pv_base, pv_count) = ctx.prevout_values_range;
                            let prevout_slice = &pv[pv_base..][..pv_count];
                            let (spi_base, spi_count) = ctx.script_pubkey_indices_range;
                            let refs: Vec<&[u8]> = (0..spi_count)
                                .map(|j| {
                                    let (start, len) = spi[spi_base + j];
                                    if start + len <= buffer.len() {
                                        &buffer[start..start + len]
                                    } else {
                                        &[]
                                    }
                                })
                                .collect();
                            let bip341_ref = tx_bip341_slots
                                .get(c.tx_ctx_idx)
                                .and_then(|opt| opt.as_ref())
                                .map(|cell| {
                                    cell.get_or_init(|| {
                                        crate::taproot::Bip341PrecomputedHashes::compute_ref(
                                            tx,
                                            prevout_slice,
                                            &refs,
                                        )
                                    })
                                });
                            let _bip341_guard =
                                crate::taproot::Bip341ActiveGuard::enter(bip341_ref);
                            let valid = crate::checkqueue::ScriptCheckQueue::run_check_unified_with_refs(
                                c,
                                session,
                                ctx,
                                &refs,
                                buffer,
                                #[cfg(feature = "production")]
                                None,
                                Some(script_pubkey),
                                Some(prevout_slice),
                            )?;
                            #[cfg(all(feature = "production", feature = "profile"))]
                            {
                                let ss = input_ss;
                                let kind = if spk_len == 23
                                    && script_pubkey[0] == OP_HASH160
                                    && script_pubkey[1] == PUSH_20_BYTES
                                    && script_pubkey[22] == OP_EQUAL
                                {
                                    if ss.len() == 35
                                        && ss[0] == 34
                                        && ss[1] == OP_0
                                        && ss[2] == PUSH_32_BYTES
                                    {
                                        crate::script_profile::FallbackShape::NestedP2wsh
                                    } else {
                                        crate::script_profile::FallbackShape::P2shOther
                                    }
                                } else if (spk_len == 22 || spk_len == 34)
                                    && (script_pubkey[0] == OP_0 || script_pubkey[0] == OP_1)
                                    && (script_pubkey[1] == PUSH_20_BYTES
                                        || script_pubkey[1] == PUSH_32_BYTES)
                                {
                                    crate::script_profile::FallbackShape::NativeWit
                                } else {
                                    crate::script_profile::FallbackShape::Other
                                };
                                crate::script_profile::note_fallback_shape(
                                    _arm_t0.elapsed().as_nanos() as u64,
                                    kind,
                                );
                            }
                            Ok((c.tx_ctx_idx, valid))
                        };

                    // Dispatch: serial (IBD or tiny block) vs rayon (single-block sync path).
                    // Serial keeps script verification on the calling thread, which lets
                    // N parallel IBD validation workers achieve true N-block parallelism
                    // instead of all funnelling through rayon's global pool.
                    let raw_results: Vec<std::result::Result<(usize, bool), ConsensusError>> =
                        if use_serial_path {
                            // Serial path: reuse refs_buf across checks from the same tx.
                            // `process_check` builds `refs: Vec<&[u8]>` per call; at h=600k+
                            // with 8k inputs/block (P2SH/SegWit fallback), that's 8k Vec allocs/block.
                            // With cached_ctx_idx we build refs once per unique tx in the batch.
                            #[cfg(feature = "production")]
                            let collect_t0 = std::time::Instant::now();
                            let session = rayon_session.as_ref();
                            let buffer = session.script_pubkey_buffer.as_slice();
                            let spi = session.script_pubkey_indices_buffer.as_slice();
                            let pv = session.prevout_values_buffer.as_slice();
                            let block_height_s = session.height;
                            let network_s = session.network;
                            let mut serial_results = Vec::with_capacity(block_checks_buf.len());
                            let mut refs_buf: Vec<&[u8]> = Vec::with_capacity(64);
                            let mut cached_ctx_for_refs: usize = usize::MAX;
                            for c in block_checks_buf.iter() {
                                let ctx = match session.tx_contexts.get(c.tx_ctx_idx) {
                                    Some(ctx) => ctx,
                                    None => {
                                        serial_results.push(Err(ConsensusError::BlockValidation(
                                            "tx_ctx_idx out of range (serial refs)".into(),
                                        )));
                                        continue;
                                    }
                                };
                                let tx = session.block_source.tx(ctx.tx_index);
                                let input_ss = tx
                                    .input(c.input_idx)
                                    .map(|inp| inp.script_sig())
                                    .unwrap_or(&[]);
                                let flags_s = ctx.flags;
                                let unexpected_witness =
                                    (flags_s & crate::script::flags::SCRIPT_VERIFY_WITNESS) != 0
                                        && session
                                            .block_source
                                            .witness_stack(ctx.tx_index, c.input_idx)
                                            .is_some_and(|w| !w.is_empty());
                                let s = c.spk_offset as usize;
                                let l = c.spk_len as usize;
                                let script_pubkey = if s + l <= buffer.len() {
                                    &buffer[s..s + l]
                                } else {
                                    &[]
                                };
                                let spk_len = script_pubkey.len();
                                let last_byte = if spk_len > 0 {
                                    script_pubkey[spk_len - 1]
                                } else {
                                    0
                                };
                                // P2PK fast path: push opcode equals the key length, then OP_CHECKSIG.
                                if !unexpected_witness
                                    && crate::script::canonical_p2pk_pubkey(script_pubkey).is_some()
                                    && crate::script::parse_p2pk_script_sig(input_ss).is_some()
                                {
                                    #[cfg(all(feature = "production", feature = "blvm-secp256k1"))]
                                    let collect = session.ecdsa_collector.as_ref().map(|col| {
                                        (col.as_ref(), ctx.ecdsa_index_base + c.input_idx)
                                    });
                                    #[cfg(all(feature = "production", feature = "profile"))]
                                    let _arm_t0 = std::time::Instant::now();
                                    serial_results.push(
                                        crate::script::verify_p2pk_inline_ref(
                                            input_ss,
                                            script_pubkey,
                                            flags_s,
                                            tx,
                                            c.input_idx,
                                            block_height_s,
                                            network_s,
                                            #[cfg(all(
                                                feature = "production",
                                                feature = "blvm-secp256k1"
                                            ))]
                                            collect,
                                        )
                                        .or_else(crate::script_err_as_false)
                                        .map(|v| (c.tx_ctx_idx, v))
                                        .map_err(|e| {
                                            ConsensusError::BlockValidation(
                                                format!(
                                                    "P2PK tx {} input {}: {}",
                                                    ctx.tx_index, c.input_idx, e
                                                )
                                                .into(),
                                            )
                                        }),
                                    );
                                    #[cfg(all(feature = "production", feature = "profile"))]
                                    crate::script_profile::note_arm_p2pk(
                                        _arm_t0.elapsed().as_nanos() as u64,
                                    );
                                    continue;
                                }
                                // P2PKH fast path — parse once (avoid double parse in inline).
                                if !unexpected_witness
                                    && spk_len == 25
                                    && script_pubkey[0] == OP_DUP
                                    && script_pubkey[1] == OP_HASH160
                                    && script_pubkey[2] == PUSH_20_BYTES
                                    && script_pubkey[23] == OP_EQUALVERIFY
                                    && last_byte == OP_CHECKSIG
                                {
                                    if let Some((sig_b, pk_b)) =
                                        crate::script::parse_p2pkh_script_sig(input_ss)
                                    {
                                        #[cfg(all(
                                            feature = "production",
                                            feature = "blvm-secp256k1"
                                        ))]
                                        let collect = session.ecdsa_collector.as_ref().map(|col| {
                                            (col.as_ref(), ctx.ecdsa_index_base + c.input_idx)
                                        });
                                        #[cfg(feature = "production")]
                                        let pre_idx = ctx.ecdsa_index_base + c.input_idx;
                                        #[cfg(feature = "production")]
                                        let pre_sighash = session
                                            .precomputed_sighashes
                                            .get(pre_idx)
                                            .copied()
                                            .flatten();
                                        #[cfg(feature = "production")]
                                        let pre_hash160 = session
                                            .precomputed_p2pkh_hashes
                                            .get(pre_idx)
                                            .copied()
                                            .flatten();
                                        #[cfg(all(feature = "production", feature = "profile"))]
                                        let _arm_t0 = std::time::Instant::now();
                                        serial_results.push(
                                            crate::script::verify_p2pkh_inline_parsed_ref(
                                                sig_b,
                                                pk_b,
                                                script_pubkey,
                                                flags_s,
                                                tx,
                                                c.input_idx,
                                                block_height_s,
                                                network_s,
                                                pre_sighash,
                                                pre_hash160,
                                                #[cfg(all(
                                                    feature = "production",
                                                    feature = "blvm-secp256k1"
                                                ))]
                                                collect,
                                            )
                                            .or_else(crate::script_err_as_false)
                                            .map(|v| (c.tx_ctx_idx, v))
                                            .map_err(
                                                |e| {
                                                    ConsensusError::BlockValidation(
                                                        format!(
                                                            "P2PKH tx {} input {}: {}",
                                                            ctx.tx_index, c.input_idx, e
                                                        )
                                                        .into(),
                                                    )
                                                },
                                            ),
                                        );
                                        #[cfg(all(feature = "production", feature = "profile"))]
                                        crate::script_profile::note_arm_p2pkh(
                                            _arm_t0.elapsed().as_nanos() as u64,
                                        );
                                        continue;
                                    }
                                }
                                // Nested P2WPKH-in-P2SH IBD arm (default-on; BLVM_P2WPKH_IBD_ARM=0 disables).
                                // Require 22-byte P2WPKH redeem (P2WSH-in-P2SH also has wit.len()==2).
                                if p2wpkh_ibd_arm_enabled()
                                    && session
                                        .activation
                                        .is_fork_active(ForkId::SegWit, block_height_s)
                                    && (flags_s & 0x01) != 0
                                    && spk_len == 23
                                    && script_pubkey[0] == OP_HASH160
                                    && script_pubkey[1] == PUSH_20_BYTES
                                    && script_pubkey[22] == OP_EQUAL
                                {
                                    let ss = input_ss;
                                    let nested_p2wpkh_redeem = ss.len() == 23
                                        && ss[0] == 22
                                        && ss[1] == OP_0
                                        && ss[2] == PUSH_20_BYTES;
                                    if nested_p2wpkh_redeem {
                                        if let Some(witness) = session
                                            .block_source
                                            .witness_stack(ctx.tx_index, c.input_idx)
                                            .filter(|w| !w.is_empty())
                                            .filter(|w| w.len() == 2)
                                        {
                                            #[cfg(all(
                                                feature = "production",
                                                feature = "blvm-secp256k1"
                                            ))]
                                            let collect =
                                                session.ecdsa_collector.as_ref().map(|col| {
                                                    (
                                                        col.as_ref(),
                                                        ctx.ecdsa_index_base + c.input_idx,
                                                    )
                                                });
                                            let (pv_base, pv_count) = ctx.prevout_values_range;
                                            let prevout_slice = &pv[pv_base..][..pv_count];
                                            let prevout_value = prevout_slice
                                                .get(c.input_idx)
                                                .copied()
                                                .unwrap_or(0);
                                            #[cfg(all(
                                                feature = "production",
                                                feature = "profile"
                                            ))]
                                            let _arm_t0 = std::time::Instant::now();
                                            serial_results.push(
                                                crate::script::verify_p2wpkh_in_p2sh_inline_ref(
                                                    ss,
                                                    witness,
                                                    script_pubkey,
                                                    flags_s,
                                                    tx,
                                                    c.input_idx,
                                                    prevout_value,
                                                    block_height_s,
                                                    network_s,
                                                    ctx.bip143.as_ref(),
                                                    #[cfg(all(
                                                        feature = "production",
                                                        feature = "blvm-secp256k1"
                                                    ))]
                                                    collect,
                                                )
                                                .or_else(crate::script_err_as_false)
                                                .map(|v| (c.tx_ctx_idx, v))
                                                .map_err(|e| {
                                                    ConsensusError::BlockValidation(
                                                        format!(
                                                            "P2WPKH-in-P2SH tx {} input {}: {}",
                                                            ctx.tx_index, c.input_idx, e
                                                        )
                                                        .into(),
                                                    )
                                                }),
                                            );
                                            #[cfg(all(
                                                feature = "production",
                                                feature = "profile"
                                            ))]
                                            crate::script_profile::note_arm_p2wpkh(
                                                _arm_t0.elapsed().as_nanos() as u64,
                                            );
                                            continue;
                                        }
                                    }
                                }
                                // Native P2WPKH IBD arm (default-on; BLVM_P2WPKH_IBD_ARM=0 disables).
                                if p2wpkh_ibd_arm_enabled()
                                    && session
                                        .activation
                                        .is_fork_active(ForkId::SegWit, block_height_s)
                                    && spk_len == 22
                                    && script_pubkey[0] == OP_0
                                    && script_pubkey[1] == PUSH_20_BYTES
                                    && input_ss.is_empty()
                                {
                                    if let Some(witness) = session
                                        .block_source
                                        .witness_stack(ctx.tx_index, c.input_idx)
                                        .filter(|w| !w.is_empty())
                                        .filter(|w| w.len() == 2)
                                    {
                                        #[cfg(all(
                                            feature = "production",
                                            feature = "blvm-secp256k1"
                                        ))]
                                        let collect = session.ecdsa_collector.as_ref().map(|col| {
                                            (col.as_ref(), ctx.ecdsa_index_base + c.input_idx)
                                        });
                                        // Never use legacy precomputed_sighashes for BIP143.
                                        let pre_sighash = None;
                                        let (pv_base, pv_count) = ctx.prevout_values_range;
                                        let prevout_slice = &pv[pv_base..][..pv_count];
                                        let prevout_value =
                                            prevout_slice.get(c.input_idx).copied().unwrap_or(0);
                                        #[cfg(all(feature = "production", feature = "profile"))]
                                        let _arm_t0 = std::time::Instant::now();
                                        serial_results.push(
                                            crate::script::verify_p2wpkh_inline_ref(
                                                witness,
                                                script_pubkey,
                                                flags_s,
                                                tx,
                                                c.input_idx,
                                                prevout_value,
                                                block_height_s,
                                                network_s,
                                                ctx.bip143.as_ref(),
                                                pre_sighash,
                                                #[cfg(all(
                                                    feature = "production",
                                                    feature = "blvm-secp256k1"
                                                ))]
                                                collect,
                                            )
                                            .or_else(crate::script_err_as_false)
                                            .map(|v| (c.tx_ctx_idx, v))
                                            .map_err(
                                                |e| {
                                                    ConsensusError::BlockValidation(
                                                        format!(
                                                            "P2WPKH tx {} input {}: {}",
                                                            ctx.tx_index, c.input_idx, e
                                                        )
                                                        .into(),
                                                    )
                                                },
                                            ),
                                        );
                                        #[cfg(all(feature = "production", feature = "profile"))]
                                        crate::script_profile::note_arm_p2wpkh(
                                            _arm_t0.elapsed().as_nanos() as u64,
                                        );
                                        continue;
                                    }
                                }
                                // Nested P2WSH-in-P2SH — ATTR binder (was counted as fallback).
                                if session
                                    .activation
                                    .is_fork_active(ForkId::SegWit, block_height_s)
                                    && (flags_s & 0x01) != 0
                                    && spk_len == 23
                                    && script_pubkey[0] == OP_HASH160
                                    && script_pubkey[1] == PUSH_20_BYTES
                                    && script_pubkey[22] == OP_EQUAL
                                {
                                    let ss = input_ss;
                                    // push(34) ‖ OP_0 ‖ PUSH_32 ‖ <32-byte program>
                                    let nested_p2wsh = ss.len() == 35
                                        && ss[0] == 34
                                        && ss[1] == OP_0
                                        && ss[2] == PUSH_32_BYTES;
                                    if nested_p2wsh {
                                        if let Some(witness) = session
                                            .block_source
                                            .witness_stack(ctx.tx_index, c.input_idx)
                                            .filter(|w| !w.is_empty())
                                        {
                                            let (pv_base, pv_count) = ctx.prevout_values_range;
                                            let prevout_slice = &pv[pv_base..][..pv_count];
                                            if c.tx_ctx_idx != cached_ctx_for_refs {
                                                refs_buf.clear();
                                                let (spi_base, spi_count) =
                                                    ctx.script_pubkey_indices_range;
                                                for j in 0..spi_count {
                                                    let (start, len) = spi[spi_base + j];
                                                    refs_buf.push(if start + len <= buffer.len() {
                                                        &buffer[start..start + len]
                                                    } else {
                                                        &[]
                                                    });
                                                }
                                                cached_ctx_for_refs = c.tx_ctx_idx;
                                            }
                                            #[cfg(all(
                                                feature = "production",
                                                feature = "profile"
                                            ))]
                                            let _arm_t0 = std::time::Instant::now();
                                            if let Some(result) =
                                                crate::script::try_verify_p2wsh_in_p2sh_fast_path(
                                                    input_ss,
                                                    script_pubkey,
                                                    witness,
                                                    flags_s,
                                                    tx,
                                                    c.input_idx,
                                                    prevout_slice,
                                                    &refs_buf,
                                                    Some(block_height_s),
                                                    session.median_time_past,
                                                    network_s,
                                                    None,
                                                    ctx.bip143.as_ref(),
                                                    #[cfg(feature = "production")]
                                                    ctx.sighash_midstate_cache.as_ref(),
                                                    #[cfg(all(
                                                        feature = "production",
                                                        feature = "blvm-secp256k1"
                                                    ))]
                                                    session.ecdsa_collector.as_ref().map(|col| {
                                                        (
                                                            col.as_ref(),
                                                            ctx.ecdsa_index_base + c.input_idx,
                                                        )
                                                    }),
                                                )
                                            {
                                                #[cfg(all(
                                                    feature = "production",
                                                    feature = "profile"
                                                ))]
                                                crate::script_profile::note_arm_p2wsh(
                                                    _arm_t0.elapsed().as_nanos() as u64,
                                                );
                                                serial_results.push(
                                                    result
                                                        .or_else(crate::script_err_as_false)
                                                        .map(|v| (c.tx_ctx_idx, v))
                                                        .map_err(|e| {
                                                            ConsensusError::BlockValidation(
                                                                format!(
                                                                "P2WSH-in-P2SH tx {} input {}: {}",
                                                                ctx.tx_index, c.input_idx, e
                                                            )
                                                                .into(),
                                                            )
                                                        }),
                                                );
                                                continue;
                                            }
                                        }
                                    }
                                }
                                // P2SH-multisig deferral (SoA/GPU) before interpreter fallback.
                                #[cfg(all(feature = "production", feature = "blvm-secp256k1"))]
                                if !unexpected_witness
                                    && (flags_s & crate::script::flags::SCRIPT_VERIFY_P2SH) != 0
                                    && spk_len == 23
                                    && script_pubkey[0] == OP_HASH160
                                    && script_pubkey[1] == PUSH_20_BYTES
                                    && script_pubkey[22] == OP_EQUAL
                                {
                                    let (pv_base, pv_count) = ctx.prevout_values_range;
                                    let prevout_slice = &pv[pv_base..][..pv_count];
                                    if c.tx_ctx_idx != cached_ctx_for_refs {
                                        refs_buf.clear();
                                        let (spi_base, spi_count) = ctx.script_pubkey_indices_range;
                                        for j in 0..spi_count {
                                            let (start, len) = spi[spi_base + j];
                                            refs_buf.push(if start + len <= buffer.len() {
                                                &buffer[start..start + len]
                                            } else {
                                                &[]
                                            });
                                        }
                                        cached_ctx_for_refs = c.tx_ctx_idx;
                                    }
                                    if let Some(result) =
                                        crate::script::try_verify_p2sh_multisig_ibd(
                                            input_ss,
                                            script_pubkey,
                                            flags_s,
                                            tx,
                                            c.input_idx,
                                            prevout_slice,
                                            &refs_buf,
                                            Some(block_height_s),
                                            network_s,
                                            ctx.sighash_midstate_cache.as_ref(),
                                            session.ecdsa_collector.as_deref(),
                                        )
                                    {
                                        serial_results.push(
                                            result
                                                .or_else(crate::script_err_as_false)
                                                .map(|v| (c.tx_ctx_idx, v))
                                                .map_err(|e| {
                                                    ConsensusError::BlockValidation(
                                                        format!(
                                                            "P2SH-multisig tx {} input {}: {}",
                                                            ctx.tx_index, c.input_idx, e
                                                        )
                                                        .into(),
                                                    )
                                                }),
                                        );
                                        continue;
                                    }
                                }
                                // Direct P2TR (Taproot key-path + P2PK script-path) IBD arm:
                                // bypasses `ScriptCheckQueue::run_check_unified_with_refs` + legacy
                                // fast-path cascade on 30–60% of post-Taproot inputs while
                                // reusing the per-tx `Bip341PrecomputedHashes` slot.
                                if !crate::script::fast_paths_disabled()
                                    && spk_len == 34
                                    && script_pubkey[0] == OP_1
                                    && script_pubkey[1] == PUSH_32_BYTES
                                    && input_ss.is_empty()
                                    && crate::script::taproot_script_flags(flags_s)
                                    && session
                                        .activation
                                        .is_fork_active(ForkId::Taproot, block_height_s)
                                {
                                    if let Some(witness) = session
                                        .block_source
                                        .witness_stack(ctx.tx_index, c.input_idx)
                                        .filter(|w| !w.is_empty())
                                    {
                                        let (pv_base, pv_count) = ctx.prevout_values_range;
                                        let prevout_slice = &pv[pv_base..][..pv_count];
                                        if c.tx_ctx_idx != cached_ctx_for_refs {
                                            refs_buf.clear();
                                            let (spi_base, spi_count) =
                                                ctx.script_pubkey_indices_range;
                                            for j in 0..spi_count {
                                                let (start, len) = spi[spi_base + j];
                                                refs_buf.push(if start + len <= buffer.len() {
                                                    &buffer[start..start + len]
                                                } else {
                                                    &[]
                                                });
                                            }
                                            cached_ctx_for_refs = c.tx_ctx_idx;
                                        }
                                        let bip341_ref = tx_bip341_slots
                                            .get(c.tx_ctx_idx)
                                            .and_then(|opt| opt.as_ref())
                                            .map(|cell| {
                                                cell.get_or_init(|| {
                                                    crate::taproot::Bip341PrecomputedHashes::compute_ref(
                                                        tx,
                                                        prevout_slice,
                                                        &refs_buf,
                                                    )
                                                })
                                            });
                                        let _bip341_guard =
                                            crate::taproot::Bip341ActiveGuard::enter(bip341_ref);
                                        let p2tr_res =
                                            crate::script::try_verify_p2tr_keypath_fast_path(
                                                input_ss,
                                                script_pubkey,
                                                witness,
                                                flags_s,
                                                tx,
                                                c.input_idx,
                                                prevout_slice,
                                                &refs_buf,
                                                Some(block_height_s),
                                                network_s,
                                                session.schnorr_collector.as_deref(),
                                            )
                                            .or_else(|| {
                                                crate::script::try_verify_p2tr_scriptpath_p2pk_fast_path(
                                                    input_ss,
                                                    script_pubkey,
                                                    witness,
                                                    flags_s,
                                                    tx,
                                                    c.input_idx,
                                                    prevout_slice,
                                                    &refs_buf,
                                                    Some(block_height_s),
                                                    network_s,
                                                    session.schnorr_collector.as_deref(),
                                                )
                                            });
                                        if let Some(result) = p2tr_res {
                                            serial_results.push(
                                                result
                                                    .or_else(crate::script_err_as_false)
                                                    .map(|v| (c.tx_ctx_idx, v))
                                                    .map_err(|e| {
                                                        ConsensusError::BlockValidation(
                                                            format!(
                                                                "P2TR tx {} input {}: {}",
                                                                ctx.tx_index, c.input_idx, e
                                                            )
                                                            .into(),
                                                        )
                                                    }),
                                            );
                                            continue;
                                        }
                                    }
                                }
                                // Fallback: full interpreter — reuse refs_buf across same-tx checks.
                                let (pv_base, pv_count) = ctx.prevout_values_range;
                                let prevout_slice = &pv[pv_base..][..pv_count];
                                if c.tx_ctx_idx != cached_ctx_for_refs {
                                    refs_buf.clear();
                                    let (spi_base, spi_count) = ctx.script_pubkey_indices_range;
                                    for j in 0..spi_count {
                                        let (start, len) = spi[spi_base + j];
                                        refs_buf.push(if start + len <= buffer.len() {
                                            &buffer[start..start + len]
                                        } else {
                                            &[]
                                        });
                                    }
                                    cached_ctx_for_refs = c.tx_ctx_idx;
                                }
                                #[cfg(all(feature = "production", feature = "profile"))]
                                let _arm_t0 = std::time::Instant::now();
                                let bip341_ref = tx_bip341_slots
                                    .get(c.tx_ctx_idx)
                                    .and_then(|opt| opt.as_ref())
                                    .map(|cell| {
                                        cell.get_or_init(|| {
                                            crate::taproot::Bip341PrecomputedHashes::compute_ref(
                                                tx,
                                                prevout_slice,
                                                &refs_buf,
                                            )
                                        })
                                    });
                                let _bip341_guard =
                                    crate::taproot::Bip341ActiveGuard::enter(bip341_ref);
                                let valid =
                                    crate::checkqueue::ScriptCheckQueue::run_check_unified_with_refs(
                                        c,
                                        session,
                                        ctx,
                                        &refs_buf,
                                        buffer,
                                        #[cfg(feature = "production")]
                                        None,
                                        Some(script_pubkey),
                                        Some(prevout_slice),
                                    );
                                #[cfg(all(feature = "production", feature = "profile"))]
                                {
                                    let ss = input_ss;
                                    let kind = if spk_len == 23
                                        && script_pubkey[0] == OP_HASH160
                                        && script_pubkey[1] == PUSH_20_BYTES
                                        && script_pubkey[22] == OP_EQUAL
                                    {
                                        if ss.len() == 35
                                            && ss[0] == 34
                                            && ss[1] == OP_0
                                            && ss[2] == PUSH_32_BYTES
                                        {
                                            crate::script_profile::FallbackShape::NestedP2wsh
                                        } else {
                                            crate::script_profile::FallbackShape::P2shOther
                                        }
                                    } else if (spk_len == 22 || spk_len == 34)
                                        && (script_pubkey[0] == OP_0 || script_pubkey[0] == OP_1)
                                        && (script_pubkey[1] == PUSH_20_BYTES
                                            || script_pubkey[1] == PUSH_32_BYTES)
                                    {
                                        crate::script_profile::FallbackShape::NativeWit
                                    } else {
                                        crate::script_profile::FallbackShape::Other
                                    };
                                    crate::script_profile::note_fallback_shape(
                                        _arm_t0.elapsed().as_nanos() as u64,
                                        kind,
                                    );
                                }
                                serial_results.push(
                                    valid
                                        .or_else(crate::script_err_as_false)
                                        .map(|v| (c.tx_ctx_idx, v)),
                                );
                            }
                            #[cfg(feature = "production")]
                            crate::ecdsa_timers::note_collect_ns(
                                collect_t0.elapsed().as_nanos() as u64
                            );
                            serial_results
                        } else if ibd_mode {
                            // Width-limited split: COLLECT_THREADS chunks on a shared
                            // nproc-sized pool (not unbounded par_iter — that lets one
                            // block hog every pool thread).
                            #[cfg(feature = "production")]
                            let collect_t0 = std::time::Instant::now();
                            let width = ecdsa_collect_n.max(2);
                            let n_checks = block_checks_buf.len();
                            let chunk = n_checks.div_ceil(width);
                            let out = if let Some(pool) = crate::ecdsa_timers::collect_pool() {
                                pool.install(|| {
                                    (0..width)
                                        .into_par_iter()
                                        .map(|i| {
                                            let start = i * chunk;
                                            let end = (start + chunk).min(n_checks);
                                            let mut local =
                                                Vec::with_capacity(end.saturating_sub(start));
                                            for c in &block_checks_buf[start..end] {
                                                local.push(process_check(c));
                                            }
                                            local
                                        })
                                        .collect::<Vec<_>>()
                                        .into_iter()
                                        .flatten()
                                        .collect()
                                })
                            } else {
                                block_checks_buf.par_iter().map(&process_check).collect()
                            };
                            #[cfg(feature = "production")]
                            crate::ecdsa_timers::note_collect_ns(
                                collect_t0.elapsed().as_nanos() as u64
                            );
                            out
                        } else {
                            block_checks_buf.par_iter().map(&process_check).collect()
                        };
                    let mut check_results = Vec::with_capacity(raw_results.len());
                    for r in raw_results {
                        check_results.push(r?);
                    }
                    check_results
                };

                #[cfg(feature = "profile")]
                {
                    total_script_time += script_start.elapsed();
                }

                let tx_contexts_len = tx_contexts_arc.len();
                // Aggregate per-tx: all inputs must pass
                let mut tx_all_valid = vec![true; tx_contexts_len];
                for (tx_ctx_idx, valid) in check_results {
                    if tx_ctx_idx < tx_contexts_len {
                        tx_all_valid[tx_ctx_idx] &= valid;
                    }
                }

                for (ctx, &all_valid) in tx_contexts_arc.iter().zip(tx_all_valid.iter()) {
                    queue_results[ctx.loop_idx] =
                        Some(Ok((ValidationResult::Valid, ctx.fee, all_valid)));
                }

                for r in queue_results {
                    match r {
                        None => {
                            return Err(ConsensusError::BlockValidation(
                                "Internal error: script check queue slot not filled".into(),
                            ));
                        }
                        Some(Ok(triple)) => validation_results.push(Ok(triple)),
                        Some(Err(e)) => return Err(e),
                    }
                }
                #[cfg(all(feature = "production", feature = "profile"))]
                {
                    script_checks_queued_count = block_checks_buf.len();
                }
            }
        }

        // Sequential application (write operations) — must be sequential
        // NOTE: Use block_arc (block moved into parallel block at 741)
        if validation_results.len() != block.tx_count() {
            return Err(ConsensusError::BlockValidation(
                format!(
                    "Validation results count {} must match transaction count {}",
                    validation_results.len(),
                    block.tx_count()
                )
                .into(),
            ));
        }

        for (i, result) in validation_results.into_iter().enumerate() {
            let (input_valid, fee, script_valid) = result?;

            if !matches!(input_valid, ValidationResult::Valid) {
                return Ok(ProductionTxFlow::Stop(Ok((
                    input_valid,
                    utxo_set,
                    tx_ids_cow.clone(),
                    crate::reorganization::BlockUndoLog::new(),
                    None,
                ))));
            }

            if !script_valid {
                return Ok(ProductionTxFlow::Stop(invalid_block_result(
                    utxo_set,
                    tx_ids,
                    format!("Invalid script at transaction {i}"),
                )));
            }

            if fee < 0 {
                return Ok(ProductionTxFlow::Stop(invalid_block_result(
                    utxo_set,
                    tx_ids,
                    format!("Fee {fee} must be non-negative at transaction {i}"),
                )));
            }
            // Use checked arithmetic to prevent fee overflow
            total_fees = total_fees
                .checked_add(fee)
                .ok_or_else(|| make_fee_overflow_error(Some(i)))?;
            if total_fees < 0 {
                return Ok(ProductionTxFlow::Stop(invalid_block_result(
                    utxo_set,
                    tx_ids,
                    format!("Total fees {total_fees} must be non-negative after transaction {i}"),
                )));
            }
        }
        #[cfg(all(feature = "production", feature = "profile"))]
        let validation_elapsed = validation_start.elapsed();
        #[cfg(all(feature = "production", feature = "profile"))]
        let total_inputs: usize = block
            .txs()
            .filter(|tx| !tx.is_coinbase())
            .map(|tx| tx.input_count())
            .sum();
        #[cfg(all(feature = "production", feature = "profile"))]
        {
            let (p2pk, p2pkh, p2sh, p2wpkh, p2wsh, p2tr, unexec_if, bare_ms, interp) =
                crate::script::get_and_reset_fast_path_counts();
            let total = p2pk + p2pkh + p2sh + p2wpkh + p2wsh + p2tr + unexec_if + bare_ms + interp;
            if total > 0 {
                let pct = |n: u64| (100.0 * n as f64 / total as f64).round() as u32;
                eprintln!(
                    "[FAST_PATH] Block {}: p2pk={}% p2pkh={}% p2sh={}% p2wpkh={}% p2wsh={}% p2tr={}% unexec_if={}% bare_ms={}% interpreter={}% (n={})",
                    height,
                    pct(p2pk),
                    pct(p2pkh),
                    pct(p2sh),
                    pct(p2wpkh),
                    pct(p2wsh),
                    pct(p2tr),
                    pct(unexec_if),
                    pct(bare_ms),
                    pct(interp),
                    total
                );
            }
        }
        // Batch verify Schnorr + (optional) ECDSA collect from P2PKH fast path.
        // Only when blvm-secp256k1 — crates.io secp256k1 has no batch API; workers verify per-sig.
        #[cfg(all(feature = "production", feature = "blvm-secp256k1"))]
        {
            let batch_start = std::time::Instant::now();
            let schnorr_empty = block_schnorr_collector.is_empty();
            let ecdsa_active = use_ecdsa_batch_collect() && !block_ecdsa_collector.is_empty();
            let wave = crate::ecdsa_wave::is_enabled() && ibd_mode;
            // Overlap ECDSA CUDA verification with Schnorr verification on mixed Taproot+ECDSA
            // blocks: non-blocking submit to existing GPU submitter threads before Schnorr runs.
            let pending_ecdsa_gpu = if !schnorr_empty && ecdsa_active && !wave {
                block_ecdsa_collector.try_enqueue_gpu_async()
            } else {
                None
            };
            let schnorr_result = if schnorr_empty {
                Ok(Vec::new())
            } else {
                block_schnorr_collector.verify_batch()
            };
            let schnorr_sig_count = schnorr_result.as_ref().map(|v| v.len()).unwrap_or(0);
            if schnorr_empty {
                // No-op
            } else if let Err(e) = schnorr_result {
                #[cfg(feature = "profile")]
                profile_log!(
                    "[BATCH] Block {}: Schnorr batch verification failed: {:?}",
                    height,
                    e
                );
                return Ok(ProductionTxFlow::Stop(invalid_block_result(
                    utxo_set,
                    tx_ids,
                    format!("Schnorr batch verification failed: {e:?}"),
                )));
            } else {
                let schnorr_results = schnorr_result.unwrap();
                if schnorr_results.iter().any(|&v| !v) {
                    #[cfg(feature = "profile")]
                    profile_log!(
                        "[BATCH] Block {}: {} Schnorr signatures, {} invalid",
                        height,
                        schnorr_results.len(),
                        schnorr_results.iter().filter(|&&v| !v).count()
                    );
                    return Ok(ProductionTxFlow::Stop(invalid_block_result(
                        utxo_set,
                        tx_ids,
                        "Invalid Schnorr signature in block",
                    )));
                }
                #[cfg(feature = "profile")]
                if !schnorr_results.is_empty() {
                    profile_log!(
                        "[BATCH] Block {}: {} Schnorr signatures verified successfully",
                        height,
                        schnorr_results.len()
                    );
                }
            }

            match block_schnorr_collector.verify_p521_batches() {
                Ok(true) => {}
                Ok(false) => {
                    return Ok(ProductionTxFlow::Stop(invalid_block_result(
                        utxo_set,
                        tx_ids,
                        "Invalid P-521 signature in block",
                    )));
                }
                Err(e) => {
                    return Ok(ProductionTxFlow::Stop(invalid_block_result(
                        utxo_set,
                        tx_ids,
                        format!("P-521 batch verification failed: {e:?}"),
                    )));
                }
            }

            // ECDSA P2PKH collect → ecdsa_verify_batch (CPU / optional GPU).
            // Wave mode: park SoA for orch two-phase; join mid-block inflight first.
            if ecdsa_active {
                if wave {
                    {
                        // Finish async mid-block chunks before parking remainder.
                        match block_ecdsa_collector.join_inflight() {
                            Err(e) => {
                                return Ok(ProductionTxFlow::Stop(invalid_block_result(
                                    utxo_set,
                                    tx_ids,
                                    format!("ECDSA async chunk failed: {e:?}"),
                                )));
                            }
                            Ok(partial) => {
                                if partial.iter().any(|(idx, ok)| {
                                    !crate::ecdsa_batch::is_multisig_trial_index(*idx) && !ok
                                }) {
                                    return Ok(ProductionTxFlow::Stop(invalid_block_result(
                                        utxo_set,
                                        tx_ids,
                                        "Invalid ECDSA signature in block",
                                    )));
                                }
                                if let Some(mut soa) = block_ecdsa_collector.take_owned_soa() {
                                    soa.known = partial;
                                    crate::ecdsa_wave::park_pending(soa);
                                }
                            }
                        }
                    }
                } else {
                    match block_ecdsa_collector.finish_with_pending_gpu(pending_ecdsa_gpu) {
                        Err(e) => {
                            return Ok(ProductionTxFlow::Stop(invalid_block_result(
                                utxo_set,
                                tx_ids,
                                format!("ECDSA batch verification failed: {e:?}"),
                            )));
                        }
                        Ok(ecdsa_results) => {
                            // verify_batch enforces P2PKH rows + deferred CHECKMULTISIG resolve.
                            // Returned vec may contain false for failed multisig *trials* (oracle).
                            #[cfg(feature = "profile")]
                            if !ecdsa_results.is_empty() {
                                profile_log!(
                                    "[BATCH] Block {}: {} ECDSA rows verified (incl. multisig trials)",
                                    height,
                                    ecdsa_results.len()
                                );
                            }
                        }
                    }
                }
            }
            #[cfg(feature = "production")]
            crate::ecdsa_timers::note_block_done();

            let total_batch_time = batch_start.elapsed();
            #[cfg(feature = "profile")]
            {
                if total_batch_time.as_millis() > 10 {
                    profile_log!(
                        "[BATCH_PERF] Block {}: Total batch verification time: {:?}",
                        height,
                        total_batch_time
                    );
                }
                // PERF total = validation (script/structure/overlay) + batch — this is the real cost per block (why we see ~70–100 b/s on heavy blocks).
                // schnorr_sigs/ecdsa_sigs help correlate slow blocks with ECDSA-heavy blocks (batch bottleneck).
                let total_with_batch = validation_elapsed + total_batch_time;
                let (sighash_ns, interpreter_ns, multisig_ns) =
                    crate::script_profile::get_and_reset_script_sub_timing();
                let (
                    p2pkh_parse_ns,
                    p2pkh_hash160_ns,
                    p2pkh_collect_ns,
                    p2pkh_entry_ns,
                    p2pkh_bip66_ns,
                    p2pkh_secp_ns,
                ) = crate::script_profile::get_and_reset_p2pkh_timing();
                let (collect_slot_ns, collect_lock_ns, collect_copy_ns, collect_chunk_ns) =
                    crate::script_profile::get_and_reset_collect_timing();
                let (
                    worker_p2pkh_ns,
                    worker_refs_ns,
                    worker_refs_lock_ns,
                    run_check_loop_ns,
                    results_extend_ns,
                ) = crate::script_profile::get_and_reset_worker_timing();
                let (batch_extract_ns, batch_secp_ns, batch_cache_ns) =
                    crate::script_profile::get_and_reset_batch_phase_timing();
                let (ecdsa_cache_hits, ecdsa_cache_misses) =
                    crate::script_profile::get_and_reset_ecdsa_cache_stats();
                let (
                    arm_p2pkh_n,
                    arm_p2pkh_ns,
                    arm_p2pk_n,
                    arm_p2pk_ns,
                    arm_p2sh_msig_n,
                    arm_p2sh_msig_ns,
                    arm_p2wpkh_n,
                    arm_p2wpkh_ns,
                    arm_p2wsh_n,
                    arm_p2wsh_ns,
                    arm_fallback_n,
                    arm_fallback_ns,
                ) = crate::script_profile::get_and_reset_arm_stats();
                let (
                    fb_nested_n,
                    fb_nested_ns,
                    fb_p2sh_other_n,
                    fb_p2sh_other_ns,
                    fb_native_wit_n,
                    fb_native_wit_ns,
                    fb_other_n,
                    fb_other_ns,
                ) = crate::script_profile::get_and_reset_fallback_shape_stats();
                let sighash_ms = sighash_ns as f64 / 1_000_000.0;
                let interpreter_ms = interpreter_ns as f64 / 1_000_000.0;
                let checkmultisig_ecdsa_ms = multisig_ns as f64 / 1_000_000.0;
                let p2pkh_parse_ms = p2pkh_parse_ns as f64 / 1_000_000.0;
                let p2pkh_hash160_ms = p2pkh_hash160_ns as f64 / 1_000_000.0;
                let p2pkh_collect_ms = p2pkh_collect_ns as f64 / 1_000_000.0;
                let p2pkh_entry_ms = p2pkh_entry_ns as f64 / 1_000_000.0;
                let p2pkh_bip66_ms = p2pkh_bip66_ns as f64 / 1_000_000.0;
                let p2pkh_secp_ms = p2pkh_secp_ns as f64 / 1_000_000.0;
                let collect_slot_ms = collect_slot_ns as f64 / 1_000_000.0;
                let collect_lock_ms = collect_lock_ns as f64 / 1_000_000.0;
                let collect_copy_ms = collect_copy_ns as f64 / 1_000_000.0;
                let collect_chunk_ms = collect_chunk_ns as f64 / 1_000_000.0;
                let worker_refs_ms = worker_refs_ns as f64 / 1_000_000.0;
                let worker_p2pkh_ms = worker_p2pkh_ns as f64 / 1_000_000.0;
                let worker_refs_lock_ms = worker_refs_lock_ns as f64 / 1_000_000.0;
                let run_check_loop_ms = run_check_loop_ns as f64 / 1_000_000.0;
                let results_extend_ms = results_extend_ns as f64 / 1_000_000.0;
                let batch_extract_ms = batch_extract_ns as f64 / 1_000_000.0;
                let batch_secp_ms = batch_secp_ns as f64 / 1_000_000.0;
                let batch_cache_ms = batch_cache_ns as f64 / 1_000_000.0;
                // script_checks_queued = inputs sent to ScriptCheckQueue (0 when assume-valid skips signatures).
                // (Former field ecdsa_sigs was always 0 here — misleading vs real verification.)
                profile_log!(
                    "[PERF] Block {}: total={:?} (validation_loop={:?} batch={:?}), script_sub: sighash={:.2}ms interpreter={:.2}ms checkmultisig_ecdsa={:.2}ms p2pkh_entry={:.2}ms p2pkh_parse={:.2}ms p2pkh_hash160={:.2}ms p2pkh_bip66={:.2}ms p2pkh_collect={:.2}ms p2pkh_secp={:.2}ms collect_slot={:.2}ms collect_lock={:.2}ms collect_copy={:.2}ms collect_chunk={:.2}ms worker_refs={:.2}ms worker_p2pkh={:.2}ms worker_refs_lock={:.2}ms run_check_loop={:.2}ms results_extend={:.2}ms batch_extract={:.2}ms batch_secp={:.2}ms batch_cache={:.2}ms ecdsa_cache_hits={} ecdsa_cache_misses={}, arms: p2pkh={}/{:.2}ms p2pk={}/{:.2}ms p2sh_msig={}/{:.2}ms p2wpkh={}/{:.2}ms p2wsh={}/{:.2}ms fallback={}/{:.2}ms, fb_shapes: nested_p2wsh={}/{:.2}ms p2sh_other={}/{:.2}ms native_wit={}/{:.2}ms other={}/{:.2}ms, structure={:?}, input_lookup={:?}, check_inputs={:?}, overlay_apply={:?}, txs={} inputs={} schnorr_batch_sigs={} script_checks_queued={}",
                    height,
                    total_with_batch,
                    total_script_time,
                    total_batch_time,
                    sighash_ms,
                    interpreter_ms,
                    checkmultisig_ecdsa_ms,
                    p2pkh_entry_ms,
                    p2pkh_parse_ms,
                    p2pkh_hash160_ms,
                    p2pkh_bip66_ms,
                    p2pkh_collect_ms,
                    p2pkh_secp_ms,
                    collect_slot_ms,
                    collect_lock_ms,
                    collect_copy_ms,
                    collect_chunk_ms,
                    worker_refs_ms,
                    worker_p2pkh_ms,
                    worker_refs_lock_ms,
                    run_check_loop_ms,
                    results_extend_ms,
                    batch_extract_ms,
                    batch_secp_ms,
                    batch_cache_ms,
                    ecdsa_cache_hits,
                    ecdsa_cache_misses,
                    arm_p2pkh_n,
                    arm_p2pkh_ns as f64 / 1_000_000.0,
                    arm_p2pk_n,
                    arm_p2pk_ns as f64 / 1_000_000.0,
                    arm_p2sh_msig_n,
                    arm_p2sh_msig_ns as f64 / 1_000_000.0,
                    arm_p2wpkh_n,
                    arm_p2wpkh_ns as f64 / 1_000_000.0,
                    arm_p2wsh_n,
                    arm_p2wsh_ns as f64 / 1_000_000.0,
                    arm_fallback_n,
                    arm_fallback_ns as f64 / 1_000_000.0,
                    fb_nested_n,
                    fb_nested_ns as f64 / 1_000_000.0,
                    fb_p2sh_other_n,
                    fb_p2sh_other_ns as f64 / 1_000_000.0,
                    fb_native_wit_n,
                    fb_native_wit_ns as f64 / 1_000_000.0,
                    fb_other_n,
                    fb_other_ns as f64 / 1_000_000.0,
                    total_tx_structure_time,
                    total_input_lookup_time,
                    total_check_tx_inputs_time,
                    total_overlay_apply_time,
                    block.tx_count(),
                    total_inputs,
                    schnorr_sig_count,
                    script_checks_queued_count
                );
                let total_ns = total_with_batch.as_nanos() as f64;
                if total_ns > 0.0 {
                    let pct = |d: std::time::Duration| {
                        (100.0 * d.as_nanos() as f64 / total_ns).min(100.0)
                    };
                    let script_pct = pct(total_script_time);
                    let batch_pct = pct(total_batch_time);
                    let input_lookup_pct = pct(total_input_lookup_time);
                    let check_inputs_pct = pct(total_check_tx_inputs_time);
                    let overlay_pct = pct(total_overlay_apply_time);
                    let structure_pct = pct(total_tx_structure_time);
                    let total_ms = total_with_batch.as_secs_f64() * 1000.0;
                    // Sparse bands: defaults or `BLVM_PERF_CLIFF_RANGES`; stride `BLVM_PERF_CLIFF_STRIDE` (default 100).
                    if perf_cliff_sample_height(height, perf_cliff_stride()) {
                        profile_log!(
                            "[PERF_CLIFF] Block {}: total={:.1}ms | script={:.0}% batch={:.0}% input_lookup={:.0}% check_inputs={:.0}% overlay={:.0}% structure={:.0}% | txs={} inputs={}",
                            height,
                            total_ms,
                            script_pct,
                            batch_pct,
                            input_lookup_pct,
                            check_inputs_pct,
                            overlay_pct,
                            structure_pct,
                            block.tx_count(),
                            total_inputs
                        );
                    }
                    if total_ms > 20.0 {
                        profile_log!(
                            "[PERF_SLOW] Block {}: total={:.1}ms | script={:.0}% batch={:.0}% input_lookup={:.0}% check_inputs={:.0}% overlay={:.0}% structure={:.0}% | txs={} inputs={}",
                            height,
                            total_ms,
                            script_pct,
                            batch_pct,
                            input_lookup_pct,
                            check_inputs_pct,
                            overlay_pct,
                            structure_pct,
                            block.tx_count(),
                            total_inputs
                        );
                    }
                }
            }
        }

        if crate::config::use_overlay_delta() {
            overlay_for_delta = Some(overlay.into_changes());
        }
    }

    // This function is production-only. The non-production connect loop
    // lives in connect_block_inner. A second loop here cannot compile.
    Ok(ProductionTxFlow::Continue {
        utxo_set,
        total_fees,
        total_sigop_cost,
        overlay_for_delta,
    })
}

pub(crate) fn connect_block_inner<'a>(
    block: &Block,
    witnesses: &[Vec<Witness>],
    utxo_set: UtxoSet,
    witnesses_arc: Option<&std::sync::Arc<Vec<Vec<Witness>>>>,
    height: Natural,
    context: &BlockValidationContext,
    bip30_index: Option<&mut crate::bip_validation::Bip30Index>,
    precomputed_tx_ids: Option<&'a [Hash]>,
    block_arc: Option<std::sync::Arc<Block>>,
    ibd_mode: bool,
    collect_undo: bool,
    best_header_chainwork: Option<crate::pow::U256>,
    ibd_utxo_lookup: Option<&dyn crate::utxo_overlay::UtxoLookup>,
    assume_valid_pin_connected: bool,
    assume_valid_buried: bool,
) -> Result<(
    ValidationResult,
    UtxoSet,
    Cow<'a, [Hash]>,
    crate::reorganization::BlockUndoLog,
    Option<UtxoDelta>,
)> {
    // Reject mismatched non-empty witness row count before expanding legacy empty witness slice.
    if !witnesses.is_empty() && witnesses.len() != block.transactions.len() {
        return invalid_block_result(
            utxo_set,
            &[],
            format!(
                "Witness count {} must match transaction count {} (or pass empty witness matrix for legacy)",
                witnesses.len(),
                block.transactions.len()
            ),
        );
    }

    // An empty witness matrix becomes one empty stack per input. A non-empty
    // matrix of the wrong length was already rejected above.
    // Decision: docs/decisions/legacy-empty-witness-rows.md
    let witness_row_fallback: Option<Vec<Vec<Witness>>> =
        if witnesses.is_empty() && !block.transactions.is_empty() {
            Some(
                block
                    .transactions
                    .iter()
                    .map(|tx| vec![Witness::new(); tx.inputs.len()])
                    .collect(),
            )
        } else {
            None
        };
    let witnesses_arc = if witness_row_fallback.is_some() {
        None
    } else {
        witnesses_arc
    };
    let witnesses: &[Vec<Witness>] = witness_row_fallback.as_deref().unwrap_or(witnesses);

    connect_block_inner_ref(
        blvm_primitives::BlockRef::from_owned(block, witnesses),
        ConnectBlockArcSource::Owned {
            block_arc,
            witnesses,
            witnesses_arc,
        },
        utxo_set,
        height,
        context,
        bip30_index,
        precomputed_tx_ids,
        ibd_mode,
        collect_undo,
        true,
        best_header_chainwork,
        ibd_utxo_lookup,
        assume_valid_pin_connected,
        assume_valid_buried,
    )
}

/// Unified zero-copy block connection operating on [`blvm_primitives::BlockRef`].
///
/// Both owned `&Block` (via [`connect_block_inner`]) and zero-copy `&Arc<FlatBlock>`
/// (via [`super::connect_block_ibd_flat_with_undo`] and [`super::connect_block_ibd_flat`])
/// execute the exact same consensus logic.
#[allow(clippy::too_many_arguments)]
pub(crate) fn connect_block_inner_ref<'a>(
    block: blvm_primitives::BlockRef<'_>,
    block_source: ConnectBlockArcSource<'_>,
    mut utxo_set: UtxoSet,
    height: Natural,
    context: &BlockValidationContext,
    bip30_index: Option<&mut crate::bip_validation::Bip30Index>,
    precomputed_tx_ids: Option<&'a [Hash]>,
    ibd_mode: bool,
    collect_undo: bool,
    #[cfg_attr(not(feature = "production"), allow(unused_variables))] collect_delta: bool,
    best_header_chainwork: Option<crate::pow::U256>,
    ibd_utxo_lookup: Option<&dyn crate::utxo_overlay::UtxoLookup>,
    assume_valid_pin_connected: bool,
    assume_valid_buried: bool,
) -> Result<(
    ValidationResult,
    UtxoSet,
    Cow<'a, [Hash]>,
    crate::reorganization::BlockUndoLog,
    Option<UtxoDelta>,
)> {
    let time_context = context.time_context;
    let network = context.network;
    let bip54_boundary = context.bip54_boundary;
    let bip54_active = context.is_fork_active(ForkId::Bip54, height);

    if let Err(msg) = enforce_tx_finality(block, height, context) {
        return invalid_block_result(utxo_set, &[], msg);
    }

    // Preconditions: reject bad inputs without panicking (witness/API misuse or state overflow).
    if height > i64::MAX as u64 {
        return invalid_block_result(utxo_set, &[], "Block height exceeds representable range");
    }
    if utxo_set.len() > u32::MAX as usize {
        return Err(ConsensusError::BlockValidation(
            "UTXO set size exceeds maximum".into(),
        ));
    }

    // Check block size and transaction count before validation
    #[cfg(feature = "production")]
    {
        // Quick reject: empty block (invalid)
        if block.tx_count() == 0 {
            return invalid_block_result(utxo_set, &[], "Block has no transactions");
        }

        // Quick reject: impossible tx count (before expensive validation). Real limit is weight;
        // use the same weight-derived ceiling as `compute_block_tx_ids` / parallel batch paths.
        if block.tx_count() > crate::constants::MAX_TRANSACTIONS_PER_BLOCK {
            return invalid_block_result(
                utxo_set,
                &[],
                format!("Block has too many transactions: {}", block.tx_count()),
            );
        }
    }

    #[cfg(feature = "profile")]
    let _fn_start = std::time::Instant::now();
    // 1. Validate block header (cheap — defer tx_ids until after)
    if !header::validate_block_header(block.header(), time_context.as_ref())? {
        return invalid_block_result(utxo_set, &[], "Invalid block header");
    }

    if let Some(lookup) = context.difficulty_ancestor.as_ref() {
        // Absent callback skips this check. Ok(None) is not a bits failure.
        // Decision: docs/decisions/difficulty-ancestor-bits.md
        let missed = std::cell::Cell::new(None);
        let recording = |h: u64| {
            let found = lookup(h);
            if found.is_none() {
                missed.set(Some(h));
            }
            found
        };
        let ancestor: &dyn Fn(u64) -> Option<(u64, u64)> = if context.strict_lookups {
            &recording
        } else {
            lookup.as_ref()
        };
        match crate::pow::custom_signet_next_required_bits(
            network,
            height,
            block.header().timestamp,
            ancestor,
            crate::pow::signet_target_spacing(network, context.signet_challenge.as_deref()),
        ) {
            Ok(None) => {}
            Ok(Some(required)) if block.header().bits == required => {}
            Ok(Some(required)) => {
                return invalid_block_result(
                    utxo_set,
                    &[],
                    format!(
                        "Block bits {:#x} do not match required work {:#x}",
                        block.header().bits,
                        required
                    ),
                );
            }
            Err(err) => {
                // Decision: docs/decisions/strict-connect-context.md
                if let Some(h) = missed.get() {
                    return Err(crate::error::ConsensusError::ContextUnavailable(
                        format!("no ancestor header at height {h} for difficulty").into(),
                    ));
                }
                return invalid_block_result(
                    utxo_set,
                    &[],
                    format!("Difficulty check failed: {err}"),
                );
            }
        }
        // BIP94: first block of a difficulty period cannot be more than 600s
        // before its parent. Genesis is not a retarget.
        if network == crate::types::Network::Testnet4 && height > 0 && height % 2016 == 0 {
            let parent = lookup.as_ref()(height - 1);
            if parent.is_none() && context.strict_lookups {
                return Err(crate::error::ConsensusError::ContextUnavailable(
                    format!("no ancestor header at height {} for BIP94", height - 1).into(),
                ));
            }
            if let Some((_, parent_time)) = parent {
                const MAX_TIMEWARP: u64 = 600;
                if block.header().timestamp < parent_time.saturating_sub(MAX_TIMEWARP) {
                    return invalid_block_result(
                        utxo_set,
                        &[],
                        "BIP94: block timestamp is too early on a difficulty adjustment block",
                    );
                }
            }
        }
    }

    if !crate::pow::check_proof_of_work(block.header()).unwrap_or(false) {
        return invalid_block_result(utxo_set, &[], "Block header failed proof of work");
    }

    // BIP54 timewarp: at period boundaries require boundary timestamps and enforce rules
    if !crate::bip_validation::check_bip54_timewarp(
        block.header(),
        height,
        bip54_boundary.as_ref(),
        bip54_active,
    ) {
        return invalid_block_result(utxo_set, &[], "BIP54: Timewarp check failed");
    }

    // Check block weight (DoS prevention)
    // This must be done before expensive transaction validation
    let block_weight = block
        .block_weight()
        .map_err(|e| ConsensusError::BlockValidation(e.to_string().into()))?;
    if block_weight == 0 {
        return invalid_block_result(utxo_set, &[], "Block weight must be positive");
    }
    if block_weight > crate::constants::MAX_BLOCK_WEIGHT as u64 * 2 {
        return invalid_block_result(
            utxo_set,
            &[],
            format!("Block weight {block_weight} exceeds reasonable maximum"),
        );
    }
    if block_weight > crate::constants::MAX_BLOCK_WEIGHT as u64 {
        return invalid_block_result(
            utxo_set,
            &[],
            format!(
                "Block weight {} exceeds maximum {}",
                block_weight,
                crate::constants::MAX_BLOCK_WEIGHT
            ),
        );
    }

    // Optional: Serialization size validation (debug builds only, matches libbitcoin-consensus)
    #[cfg(debug_assertions)]
    {
        const MAX_BLOCK_SERIALIZED_SIZE: usize = 4_000_000; // 4MB
        let serialized_size = match block {
            blvm_primitives::BlockRef::Flat(flat) => flat.bytes_consumed(),
            blvm_primitives::BlockRef::Owned {
                block: b,
                witnesses: w,
            } => {
                use crate::serialization::block::serialize_block_with_witnesses;
                serialize_block_with_witnesses(b, w, true).len()
            }
        };
        debug_assert!(
            serialized_size <= MAX_BLOCK_SERIALIZED_SIZE,
            "Serialized block size {serialized_size} exceeds MAX_BLOCK_SERIALIZED_SIZE {MAX_BLOCK_SERIALIZED_SIZE}"
        );
    }

    // BIP90: height-dependent version floors. Version 0 is valid before BIP34.
    // CRITICAL: This check MUST be called - see tests/integration/bip_enforcement_tests.rs
    let bip90_result = crate::bip_validation::check_bip90(block.header().version, height, context)?;
    if !bip90_result {
        return invalid_block_result(
            utxo_set,
            &[],
            format!(
                "BIP90: Block version {} invalid at height {}",
                block.header().version,
                height
            ),
        );
    }

    #[cfg(feature = "profile")]
    profile_log!(
        "[TIMING] Block {}: pre_txid={:.2}ms",
        height,
        _fn_start.elapsed().as_secs_f64() * 1000.0
    );
    let tx_ids_cow: Cow<'a, [Hash]> = match precomputed_tx_ids {
        Some(s) => Cow::Borrowed(s),
        None => {
            if block.tx_count() == 0 {
                Cow::Owned(vec![])
            } else {
                Cow::Owned(block.compute_tx_ids())
            }
        }
    };
    let tx_ids: &[Hash] = tx_ids_cow.as_ref();

    // Block tx merkle root verification (Orange Paper 8.4)
    // Compute merkle root + mutation flag; reject if root mismatches OR if
    // root matches but mutation detected (CVE-2012-2459 duplicate-tx attack).
    let (computed_merkle_root, merkle_mutated) =
        crate::mining::compute_merkle_root_and_mutated(tx_ids)?;
    if computed_merkle_root != block.header().merkle_root {
        return invalid_block_result(
            utxo_set,
            &[],
            "Block merkle root does not match transactions",
        );
    }
    // CVE-2012-2459: the mutation flag was already computed above. Enforcing it
    // does not hash again. IBD must reject a mutated block; Core does.
    if merkle_mutated {
        return invalid_block_result(
            utxo_set,
            &[],
            "Duplicate transaction detected (CVE-2012-2459)",
        );
    }

    // BIP30: a transaction id that still has an unspent output.
    // CRITICAL: This check MUST be called - see tests/integration/bip_enforcement_tests.rs
    if block.tx_count() == 0 {
        return invalid_block_result(
            utxo_set,
            &[],
            "Block must have transactions for BIP30 check",
        );
    }
    let skip_bip30_lookup = crate::bip_validation::bip30_lookup_skippable(
        context.network,
        height,
        context.bip34_hash_matches,
    );
    // With no index, coins behind the lookup count too. A supplied index stays authoritative.
    // Decision: docs/decisions/bip30-lookup.md
    let bip30_lookup = if bip30_index.is_none() && !skip_bip30_lookup {
        ibd_utxo_lookup
    } else {
        None
    };
    let bip30_result = crate::bip_validation::check_bip30_ref(
        block,
        &utxo_set,
        bip30_index.as_deref(),
        height,
        context,
        tx_ids.first(),
        skip_bip30_lookup,
        bip30_lookup,
    )?;
    #[cfg(any(debug_assertions, feature = "runtime-invariants"))]
    debug_assert!(
        bip30_result || block.tx_count() > 0,
        "BIP30 check was called but returned false - this should be handled below"
    );
    if !bip30_result {
        return invalid_block_result(utxo_set, &[], "BIP30: duplicate transaction id");
    }

    // BIP34: Block height in coinbase (only after activation)
    // CRITICAL: This check MUST be called - see tests/integration/bip_enforcement_tests.rs
    // If this check is removed, integration tests will fail
    let bip34_result = crate::bip_validation::check_bip34_ref(block, height, context)?;
    if !bip34_result {
        return invalid_block_result(
            utxo_set,
            &[],
            format!("BIP34: Block height {height} not correctly encoded in coinbase"),
        );
    }

    // BIP54: Consensus Cleanup (activation-gated)
    if bip54_active {
        let Some(coinbase) = block.tx(0) else {
            return invalid_block_result(utxo_set, &[], "Block has no transactions");
        };
        if !crate::bip_validation::check_bip54_coinbase_ref(coinbase, height) {
            return invalid_block_result(
                utxo_set,
                &[],
                "BIP54: Coinbase must have nLockTime = height - 1 and nSequence != 0xffffffff",
            );
        }
        for tx in block.txs().skip(1) {
            if !crate::bip_validation::check_bip54_tx_stripped_size_ref(tx) {
                return invalid_block_result(
                    utxo_set,
                    &[],
                    "BIP54: Transactions with witness-stripped size 64 bytes are invalid",
                );
            }
        }
    }

    // Validate witnesses length matches transactions length (post legacy expansion).
    if block.witness_row_count() != block.tx_count() {
        return invalid_block_result(
            utxo_set,
            &[],
            format!(
                "Witness count {} does not match transaction count {}",
                block.witness_row_count(),
                block.tx_count()
            ),
        );
    }

    // tx_ids already computed above (before BIP30) for #21/#2

    // Compute block hash once — reused below by get_block_script_verify_flags_core.
    let serialized_header = crate::serialization::block::serialize_block_header(block.header());
    let block_hash: Hash = crate::crypto::OptimizedSha256::new().hash256(&serialized_header);

    // Assume-valid (`assume_valid_hash`) is only an optimization to skip script verification on
    // verified ancestors of that block — never a checkpoint. A block at `assume_valid_height`
    // with a different hash must still be validated normally (matching Bitcoin Core ConnectBlock).

    let mut missing_mtp = None;
    if let Err(msg) = enforce_relative_locks(
        block,
        height,
        tx_ids,
        &utxo_set,
        ibd_utxo_lookup,
        context,
        &mut missing_mtp,
    ) {
        // Decision: docs/decisions/strict-connect-context.md
        if context.strict_lookups
            && let Some(h) = missing_mtp
        {
            return Err(crate::error::ConsensusError::ContextUnavailable(
                format!("no median time at height {h} for a relative lock").into(),
            ));
        }
        return invalid_block_result(utxo_set, tx_ids, msg);
    }

    // Assume-valid: skip signature/script verification for blocks below the configured height
    // only when a hash is set, this block is on that chain, and the best header is more
    // than two weeks of proof-equivalent time ahead (Core `GetBlockProofEquivalentTime`).
    // Height alone does not skip. Fail-closed: unknown chainwork or an unknown best
    // header does not skip. Witness commitment is checked later and is not skipped.
    #[cfg(feature = "production")]
    let min_chain_work = crate::pow::U256::from_u128(crate::config::get_n_minimum_chain_work());
    #[cfg(feature = "production")]
    let chainwork_ok = best_header_chainwork
        .map(|cw| cw >= min_chain_work)
        .unwrap_or(false);
    #[cfg(feature = "production")]
    let skip_signatures = assume_valid_skips_signatures(
        height,
        crate::block::get_assume_valid_height(),
        chainwork_ok,
        crate::config::get_assume_valid_hash().is_some(),
        assume_valid_pin_connected,
        assume_valid_buried,
    );

    #[cfg(not(feature = "production"))]
    let skip_signatures = {
        let _ = assume_valid_pin_connected;
        let _ = assume_valid_buried;
        false
    };

    // BLVM_DEBUG_ASSUMEVALID=1: log when the chainwork gate blocks the skip (requires `profile`).
    #[cfg(all(feature = "production", feature = "profile"))]
    if std::env::var("BLVM_DEBUG_ASSUMEVALID").is_ok() {
        let av = crate::block::get_assume_valid_height();
        if av > 0 && height < av && !skip_signatures {
            eprintln!(
                "[blvm_consensus::assumevalid] chainwork gate blocked assume-valid skip height={height} assume_valid_height={av} chainwork_ok={chainwork_ok} best_header_chainwork={best_header_chainwork:?} n_min_chain_work={}",
                crate::config::get_n_minimum_chain_work(),
            );
        }
    }

    // Pre-compute block script verify flags (Orange Paper §5.2.6): one mask for all txs.
    // block_hash is already computed above (hoisted to eliminate duplicate at assume_valid_height).
    // Assume-valid skips script execution. Signature-operation accounting still uses this mask.
    #[cfg_attr(not(feature = "p2mr-delving"), allow(unused_mut))]
    let mut block_script_verify_flags =
        get_block_script_verify_flags_core(&block_hash, height, context, context.network);

    #[cfg(feature = "p2mr-delving")]
    let (p2mr_delving_active, tripwire_tripped, tripwire_marker) = {
        let active =
            (block_script_verify_flags & crate::script::flags::SCRIPT_VERIFY_P2MR_DELVING) != 0;
        let marker = crate::p2mr_delving::tripwire_marker_outpoint();
        let tripped = if active {
            #[cfg(feature = "production")]
            let base: &dyn crate::utxo_overlay::UtxoLookup = match ibd_utxo_lookup {
                Some(lookup) => lookup,
                None => &utxo_set,
            };
            #[cfg(not(feature = "production"))]
            let base: &dyn crate::utxo_overlay::UtxoLookup = &utxo_set;
            base.get(&marker).is_some()
        } else {
            false
        };
        if tripped {
            block_script_verify_flags |= crate::script::flags::SCRIPT_VERIFY_P2MR_ECC_DISABLED;
        }
        (active, tripped, marker)
    };

    // Cache fork activation at block level — avoids per-tx table lookup
    let segwit_active = context.is_fork_active(ForkId::SegWit, height);

    // A coinbase after the first mints outputs the subsidy check never sees.
    if let Some((i, _)) = block
        .txs()
        .enumerate()
        .skip(1)
        .find(|(_, tx)| tx.is_coinbase())
    {
        return invalid_block_result(utxo_set, &[], format!("Transaction {i} is a coinbase"));
    }

    // Pre-compute overlay capacities once (used by all validation paths)
    let estimated_outputs: usize = block.txs().map(|tx| tx.output_count()).sum();
    let estimated_inputs: usize = block.txs().map(|tx| tx.input_count()).sum();

    // 2. Validate all transactions
    #[cfg(feature = "profile")]
    profile_log!(
        "[TIMING] Block {}: pre_validation={:.2}ms",
        height,
        _fn_start.elapsed().as_secs_f64() * 1000.0
    );
    let mut total_fees = 0i64;
    // Sigop cost accumulated in overlay pass to avoid separate utxo_set pass
    let mut total_sigop_cost = 0u64;

    // When use_overlay_delta, extract additions/deletions from the overlay built during validation
    // instead of rebuilding (avoids ~10k redundant map ops/block).
    // Store overlay changes (not the overlay itself) so base can be `dyn UtxoLookup` (W2-1).
    #[cfg(feature = "production")]
    let mut overlay_for_delta: Option<(
        rustc_hash::FxHashMap<OutPoint, std::sync::Arc<UTXO>>,
        rustc_hash::FxHashSet<crate::utxo_overlay::UtxoDeletionKey>,
    )> = None;

    // The duplicate-coinbase index stays live. Production networks never deactivate
    // the fork; the two historical blocks are exempt inside check_bip30.
    let maintain_bip30_index = context.is_fork_active(ForkId::Bip30, height);
    #[cfg(feature = "production")]
    let intra_filter = if ibd_mode && !collect_undo && !collect_delta {
        Some(crate::utxo_overlay::IntraBlockSpendFilter::from_block(
            block, tx_ids,
        ))
    } else {
        None
    };

    #[cfg(feature = "production")]
    {
        match validate_production_transactions(ProductionTxIn {
            bip54_active,
            block,
            block_source,
            block_script_verify_flags,
            context,
            estimated_inputs,
            estimated_outputs,
            height,
            ibd_mode,
            ibd_utxo_lookup,
            network,
            overlay_for_delta,
            segwit_active,
            skip_signatures,
            intra_filter: intra_filter.as_ref(),
            time_context,
            total_fees,
            total_sigop_cost,
            tx_ids,
            tx_ids_cow: &tx_ids_cow,
            utxo_set,
        })? {
            ProductionTxFlow::Stop(done) => return done,
            ProductionTxFlow::Continue {
                utxo_set: next_utxo,
                total_fees: fees,
                total_sigop_cost: sigops,
                overlay_for_delta: overlay,
            } => {
                utxo_set = next_utxo;
                total_fees = fees;
                total_sigop_cost = sigops;
                overlay_for_delta = overlay;
            }
        }
    }

    // Add profiling to non-production path too
    #[cfg(all(not(feature = "production"), feature = "profile"))]
    {
        let _ = block_source;
        profile_log!("[DEBUG] NON-PRODUCTION PATH - Block {}", height);
        let mut overlay = UtxoOverlay::with_capacity(
            &utxo_set,
            estimated_outputs.max(100),
            estimated_inputs.max(100),
        );

        let mut prevout_values_reusable: Vec<i64> = Vec::with_capacity(256);
        let mut input_utxos_reusable: Vec<Option<&UTXO>> = Vec::with_capacity(256);
        let mut prevout_script_pubkeys_reusable: Vec<&[u8]> = Vec::with_capacity(256);

        for (i, tx) in block.txs().enumerate() {
            let tx_flags = block_script_verify_flags;
            total_sigop_cost = total_sigop_cost
                .checked_add(crate::sigop::get_transaction_sigop_cost_ref(
                    tx, &overlay, tx_flags,
                )?)
                .ok_or_else(|| ConsensusError::BlockValidation("Sigop cost overflow".into()))?;
            if total_sigop_cost > crate::constants::MAX_BLOCK_SIGOPS_COST {
                return invalid_block_result(
                    utxo_set,
                    tx_ids,
                    format!(
                        "Block sigop cost {total_sigop_cost} exceeds maximum {}",
                        crate::constants::MAX_BLOCK_SIGOPS_COST
                    ),
                );
            }

            if let Some(msg) = crate::bip_validation::check_bip54_sigop_limit_ref(
                bip54_active,
                tx,
                &overlay,
                tx_flags,
            )? {
                return invalid_block_result(utxo_set, tx_ids, msg);
            }

            if !matches!(
                crate::transaction::check_transaction_ref(tx)?,
                ValidationResult::Valid
            ) {
                return invalid_block_result(
                    utxo_set,
                    tx_ids,
                    format!("Invalid transaction at index {i}"),
                );
            }

            let (input_valid, fee) = crate::transaction::check_tx_inputs_ref(tx, &overlay, height)?;

            if matches!(input_valid, ValidationResult::Valid) && fee < 0 {
                return invalid_block_result(
                    utxo_set,
                    tx_ids,
                    format!("Negative fee {fee} for valid transaction at index {i}"),
                );
            }
            if !matches!(input_valid, ValidationResult::Valid) {
                return invalid_block_result(
                    utxo_set,
                    tx_ids,
                    format!("Invalid transaction inputs at index {i}"),
                );
            }

            if !tx.is_coinbase() && !skip_signatures {
                input_utxos_reusable.clear();
                if input_utxos_reusable.capacity() < tx.input_count() {
                    input_utxos_reusable
                        .reserve(tx.input_count() - input_utxos_reusable.capacity());
                }
                for input in tx.inputs() {
                    input_utxos_reusable.push(overlay.get(&input.prevout()));
                }
                let input_utxos = &input_utxos_reusable;

                prevout_values_reusable.clear();
                prevout_script_pubkeys_reusable.clear();
                if prevout_script_pubkeys_reusable.capacity() < input_utxos.len() {
                    prevout_script_pubkeys_reusable.reserve(
                        input_utxos
                            .len()
                            .saturating_sub(prevout_script_pubkeys_reusable.capacity()),
                    );
                }
                if prevout_values_reusable.capacity() < input_utxos.len() {
                    prevout_values_reusable
                        .reserve(input_utxos.len() - prevout_values_reusable.capacity());
                }

                for opt_utxo in input_utxos {
                    prevout_values_reusable.push(opt_utxo.map(|utxo| utxo.value).unwrap_or(0));
                    if let Some(utxo) = opt_utxo {
                        prevout_script_pubkeys_reusable.push(utxo.script_pubkey.as_ref());
                    }
                }

                let flags = block_script_verify_flags;
                let median_time_past = time_context
                    .map(|ctx| ctx.median_time_past)
                    .filter(|&mtp| mtp > 0);

                for (j, input) in tx.inputs().enumerate() {
                    if let Some(utxo) = input_utxos.get(j).and_then(|opt| *opt) {
                        let witness_for_script = tx.witness_stack(j).and_then(|w| {
                            if crate::witness::witness_stack_is_null_ref(w) {
                                None
                            } else {
                                Some(w)
                            }
                        });
                        if !crate::script::verify_script_with_context_full_ref(
                            input.script_sig(),
                            &utxo.script_pubkey,
                            witness_for_script,
                            flags,
                            tx,
                            j,
                            &prevout_values_reusable,
                            &prevout_script_pubkeys_reusable,
                            Some(height),
                            median_time_past,
                            network,
                            crate::script::SigVersion::Base,
                            None,
                            None,
                        )
                        .or_else(crate::script_err_as_false)?
                        {
                            return invalid_block_result(
                                utxo_set,
                                tx_ids,
                                format!("Invalid script at transaction {i}, input {j}"),
                            );
                        }
                    }
                }
            }

            prevout_script_pubkeys_reusable.clear();
            input_utxos_reusable.clear();
            let tx_id = tx_ids[i];
            crate::utxo_overlay::apply_transaction_to_overlay_no_undo_cached_ref(
                &mut overlay,
                tx,
                tx_id,
                height,
                None,
            );

            if fee < 0 {
                return invalid_block_result(
                    utxo_set,
                    tx_ids,
                    format!("Fee {fee} must be non-negative at transaction {i}"),
                );
            }
            total_fees = total_fees
                .checked_add(fee)
                .ok_or_else(|| make_fee_overflow_error(Some(i)))?;
            if total_fees < 0 {
                return invalid_block_result(
                    utxo_set,
                    tx_ids,
                    format!("Total fees {total_fees} must be non-negative after transaction {i}"),
                );
            }
        }
    }

    #[cfg(all(not(feature = "production"), not(feature = "profile")))]
    {
        let _ = block_source;
        let mut overlay = UtxoOverlay::with_capacity(
            &utxo_set,
            estimated_outputs.max(100),
            estimated_inputs.max(100),
        );
        let mut prevout_values_reusable: Vec<i64> = Vec::with_capacity(256);
        for (i, tx) in block.txs().enumerate() {
            let tx_flags = block_script_verify_flags;
            total_sigop_cost = total_sigop_cost
                .checked_add(crate::sigop::get_transaction_sigop_cost_ref(
                    tx, &overlay, tx_flags,
                )?)
                .ok_or_else(|| ConsensusError::BlockValidation("Sigop cost overflow".into()))?;
            if total_sigop_cost > crate::constants::MAX_BLOCK_SIGOPS_COST {
                return invalid_block_result(
                    utxo_set,
                    tx_ids,
                    format!(
                        "Block sigop cost {total_sigop_cost} exceeds maximum {}",
                        crate::constants::MAX_BLOCK_SIGOPS_COST
                    ),
                );
            }
            if let Some(msg) = crate::bip_validation::check_bip54_sigop_limit_ref(
                bip54_active,
                tx,
                &overlay,
                tx_flags,
            )? {
                return invalid_block_result(utxo_set, tx_ids, msg);
            }
            if !matches!(
                crate::transaction::check_transaction_ref(tx)?,
                ValidationResult::Valid
            ) {
                return invalid_block_result(
                    utxo_set,
                    tx_ids,
                    format!("Invalid transaction at index {i}"),
                );
            }
            let (input_valid, fee) = crate::transaction::check_tx_inputs_ref(tx, &overlay, height)?;
            if matches!(input_valid, ValidationResult::Valid) && fee < 0 {
                return invalid_block_result(
                    utxo_set,
                    tx_ids,
                    format!("Negative fee {fee} for valid transaction at index {i}"),
                );
            }
            if !matches!(input_valid, ValidationResult::Valid) {
                return invalid_block_result(
                    utxo_set,
                    tx_ids,
                    format!("Invalid transaction inputs at index {i}"),
                );
            }
            if !tx.is_coinbase() && !skip_signatures {
                let input_utxos: Vec<Option<&UTXO>> = tx
                    .inputs()
                    .map(|input| overlay.get(&input.prevout()))
                    .collect();
                prevout_values_reusable.clear();
                let mut prevout_script_pubkeys: Vec<&[u8]> = Vec::with_capacity(input_utxos.len());
                for opt_utxo in &input_utxos {
                    prevout_values_reusable.push(opt_utxo.map(|utxo| utxo.value).unwrap_or(0));
                    if let Some(utxo) = opt_utxo {
                        prevout_script_pubkeys.push(utxo.script_pubkey.as_ref());
                    }
                }
                let median_time_past = time_context
                    .map(|ctx| ctx.median_time_past)
                    .filter(|&mtp| mtp > 0);
                for (j, input) in tx.inputs().enumerate() {
                    if let Some(utxo) = input_utxos.get(j).and_then(|opt| *opt) {
                        let witness_for_script = tx.witness_stack(j).and_then(|w| {
                            if crate::witness::witness_stack_is_null_ref(w) {
                                None
                            } else {
                                Some(w)
                            }
                        });
                        if !crate::script::verify_script_with_context_full_ref(
                            input.script_sig(),
                            &utxo.script_pubkey,
                            witness_for_script,
                            block_script_verify_flags,
                            tx,
                            j,
                            &prevout_values_reusable,
                            &prevout_script_pubkeys,
                            Some(height),
                            median_time_past,
                            network,
                            crate::script::SigVersion::Base,
                            None,
                        )
                        .or_else(crate::script_err_as_false)?
                        {
                            return invalid_block_result(
                                utxo_set,
                                tx_ids,
                                format!("Invalid script at transaction {i}, input {j}"),
                            );
                        }
                    }
                }
            }
            let tx_id = tx_ids[i];
            crate::utxo_overlay::apply_transaction_to_overlay_no_undo_cached_ref(
                &mut overlay,
                tx,
                tx_id,
                height,
                None,
            );
            if fee < 0 {
                return invalid_block_result(
                    utxo_set,
                    tx_ids,
                    format!("Fee {fee} must be non-negative at transaction {i}"),
                );
            }
            total_fees = total_fees
                .checked_add(fee)
                .ok_or_else(|| make_fee_overflow_error(Some(i)))?;
            if total_fees < 0 {
                return invalid_block_result(
                    utxo_set,
                    tx_ids,
                    format!("Total fees {total_fees} must be non-negative after transaction {i}"),
                );
            }
        }
    }

    #[cfg(feature = "profile")]
    profile_log!(
        "[TIMING] Block {}: post_validation={:.2}ms",
        height,
        _fn_start.elapsed().as_secs_f64() * 1000.0
    );
    // 3. Validate coinbase transaction
    if let Some(coinbase) = block.tx(0) {
        if !coinbase.is_coinbase() {
            return invalid_block_result(utxo_set, tx_ids, "First transaction must be coinbase");
        }

        // Validate coinbase scriptSig length (Orange Paper Section 5.1, rule 5)
        // If tx is coinbase: 2 ≤ |ins[0].scriptSig| ≤ 100
        let script_sig_len = coinbase.input(0).map(|i| i.script_sig().len()).unwrap_or(0);

        if !(2..=100).contains(&script_sig_len) {
            return invalid_block_result(
                utxo_set,
                tx_ids,
                format!(
                    "Coinbase scriptSig length {script_sig_len} must be between 2 and 100 bytes"
                ),
            );
        }

        let subsidy = crate::economic::get_block_subsidy_for_network(height, network);
        if !(0..=MAX_MONEY).contains(&subsidy) {
            return Err(ConsensusError::BlockValidation(
                format!("Block subsidy {subsidy} out of valid range").into(),
            ));
        }

        if !crate::economic::check_coinbase_subsidy_ref(coinbase, subsidy, total_fees) {
            return invalid_block_result(
                utxo_set,
                tx_ids,
                format!("Coinbase output exceeds fees {total_fees} + subsidy {subsidy}"),
            );
        }

        // Witness bytes are only valid with a matching coinbase commitment after SegWit
        // activation. A commitment output still requires one 32-byte reserved value when
        // every other stack is empty. Assume-valid does not skip this check.
        let any_witness = block.txs().any(|tx| tx.has_non_empty_witness());
        if any_witness && !segwit_active {
            return invalid_block_result(utxo_set, tx_ids, "unexpected witness data");
        }
        if segwit_active {
            let has_commitment =
                crate::segwit::last_witness_commitment_in_coinbase_outputs_ref(coinbase).is_some();
            if any_witness || has_commitment {
                if !has_commitment {
                    return invalid_block_result(
                        utxo_set,
                        tx_ids,
                        "Invalid witness commitment in coinbase transaction",
                    );
                }
                let witness_merkle_root =
                    crate::segwit::compute_witness_merkle_root_ref(block, Some(tx_ids))?;
                if !crate::segwit::validate_witness_commitment_ref(coinbase, &witness_merkle_root)?
                {
                    return invalid_block_result(
                        utxo_set,
                        tx_ids,
                        "Invalid witness commitment in coinbase transaction",
                    );
                }
            }
        }

        if let Some(challenge) =
            crate::signet::signet_challenge(context.network, context.signet_challenge.as_deref())
        {
            let signet_ok = match block {
                blvm_primitives::BlockRef::Owned { block: b, .. } => {
                    crate::signet::check_signet_block_solution(b, challenge.as_ref(), height)?
                }
                blvm_primitives::BlockRef::Flat(flat) => {
                    let (owned_block, _) = flat.to_owned_block_and_witnesses();
                    crate::signet::check_signet_block_solution(
                        &owned_block,
                        challenge.as_ref(),
                        height,
                    )?
                }
            };
            if !signet_ok {
                return invalid_block_result(utxo_set, tx_ids, "Invalid signet block solution");
            }
        }
    } else {
        return invalid_block_result(utxo_set, tx_ids, "Block must have at least one transaction");
    }

    // 3.5. Check block sigop cost limit (network rule)
    // total_sigop_cost accumulated in overlay pass
    use crate::constants::MAX_BLOCK_SIGOPS_COST;

    // Invariant assertion: Total sigop cost must not exceed maximum
    if total_sigop_cost > MAX_BLOCK_SIGOPS_COST {
        return invalid_block_result(
            utxo_set,
            tx_ids,
            format!("Block sigop cost {total_sigop_cost} exceeds maximum {MAX_BLOCK_SIGOPS_COST}"),
        );
    }

    // The genesis coinbase is not an output. Later spends of it are missing inputs.
    if is_genesis_block(block, network) {
        return genesis_utxo_unchanged(utxo_set, tx_ids_cow);
    }

    // Delving P2MR Tripwire: spending an output with the NUMS P-521 Tripwire script
    // inserts an unspendable marker coin so leaf `0xc4` is disabled in all later blocks.
    #[cfg(feature = "p2mr-delving")]
    let trips_tripwire = if p2mr_delving_active && !tripwire_tripped {
        let tw_script =
            crate::p2mr_delving::tripwire_script(&crate::p2mr_delving::P2MR_TRIPWIRE_NUMS_KEY);
        #[cfg(feature = "production")]
        let base: &dyn crate::utxo_overlay::UtxoLookup = match ibd_utxo_lookup {
            Some(lookup) => lookup,
            None => &utxo_set,
        };
        #[cfg(not(feature = "production"))]
        let base: &dyn crate::utxo_overlay::UtxoLookup = &utxo_set;
        let mut tripped_here = false;
        'tw_scan: for (tx_idx, tx) in block.txs().enumerate().skip(1) {
            for input in tx.inputs() {
                let prev = input.prevout();
                if let Some(u) = base.get(&prev) {
                    if u.script_pubkey.as_ref() == tw_script.as_slice() {
                        tripped_here = true;
                        break 'tw_scan;
                    }
                } else {
                    // Check outputs created by earlier transactions in the same block.
                    for (prev_idx, prev_id) in tx_ids.iter().enumerate().take(tx_idx) {
                        if *prev_id == prev.hash {
                            if let Some(prev_tx) = block.tx(prev_idx) {
                                if let Some(out) = prev_tx.output(prev.index as usize) {
                                    if out.script_pubkey() == tw_script.as_slice() {
                                        tripped_here = true;
                                        break 'tw_scan;
                                    }
                                }
                            }
                            break;
                        }
                    }
                }
            }
        }
        tripped_here
    } else {
        false
    };

    #[cfg(feature = "production")]
    if crate::config::use_overlay_delta() {
        #[cfg_attr(not(feature = "p2mr-delving"), allow(unused_mut))]
        if let Some((mut additions_arc, deletions)) = overlay_for_delta {
            #[cfg(feature = "p2mr-delving")]
            if trips_tripwire {
                additions_arc.insert(
                    tripwire_marker,
                    std::sync::Arc::new(crate::p2mr_delving::tripwire_marker_utxo(height)),
                );
            }
            let mut undo_log = crate::reorganization::BlockUndoLog::new();
            let mut bip30_for_merge = if maintain_bip30_index {
                bip30_index
            } else {
                None
            };
            if ibd_mode {
                // IBD: utxo_set is a per-block scratch view discarded after this call.
                // Skip all HashMap mutations; only BIP30 coinbase accounting is preserved.
                script_cache::merge_overlay_changes_to_cache(
                    &additions_arc,
                    &deletions,
                    &mut utxo_set,
                    bip30_for_merge.as_deref_mut(),
                    None,
                    true,
                );
                if let (Some(filter), Some(idx)) = (&intra_filter, bip30_for_merge.as_deref_mut()) {
                    for (ti, tx) in block.txs().enumerate() {
                        if ti >= tx_ids.len() {
                            break;
                        }
                        let tx_id = tx_ids[ti];
                        let unspent_skipped = if !filter.needs_tx(&tx_id) {
                            tx.output_count()
                        } else {
                            let mut count = 0usize;
                            for oi in 0..tx.output_count() {
                                let op = OutPoint {
                                    hash: tx_id,
                                    index: oi as u32,
                                };
                                if !filter.needs_outpoint(&op) {
                                    count += 1;
                                }
                            }
                            count
                        };
                        if unspent_skipped > 0 {
                            *idx.entry(tx_id).or_insert(0) += unspent_skipped;
                        }
                    }
                }
                if collect_undo {
                    // Spent coins are read from the validation view. A miss is an error.
                    let base: &dyn crate::utxo_overlay::UtxoLookup = match ibd_utxo_lookup {
                        Some(lookup) => lookup,
                        None => &utxo_set,
                    };
                    undo_log =
                        script_cache::undo_log_from_overlay(&additions_arc, &deletions, base)?;
                }
            } else {
                script_cache::merge_overlay_changes_to_cache(
                    &additions_arc,
                    &deletions,
                    &mut utxo_set,
                    bip30_for_merge,
                    Some(&mut undo_log),
                    false,
                );
            }
            #[cfg(feature = "rayon")]
            if !ibd_mode
                && !skip_signatures
                && !crate::block::skip_script_exec_cache()
                && segwit_active
            {
                script_cache::insert_script_exec_cache_for_block_ref(
                    block, height, context, &undo_log,
                );
            }
            let delta_out = if collect_delta {
                Some(UtxoDelta {
                    additions: additions_arc,
                    deletions,
                })
            } else {
                None
            };
            return Ok((
                ValidationResult::Valid,
                utxo_set,
                tx_ids_cow,
                undo_log,
                delta_out,
            ));
        }
    }

    #[cfg(feature = "profile")]
    profile_log!(
        "[TIMING] Block {}: pre_apply={:.2}ms",
        height,
        _fn_start.elapsed().as_secs_f64() * 1000.0
    );
    #[cfg_attr(not(feature = "p2mr-delving"), allow(unused_mut))]
    let (result, mut new_utxo_set, mut undo_log) = connect_block_inner_with_tx_ids(
        block,
        utxo_set,
        height,
        time_context,
        network,
        tx_ids,
        total_fees,
        bip30_index,
        maintain_bip30_index,
        collect_undo,
    )?;
    #[cfg(feature = "p2mr-delving")]
    if trips_tripwire && matches!(result, ValidationResult::Valid) {
        let marker_utxo = std::sync::Arc::new(crate::p2mr_delving::tripwire_marker_utxo(height));
        new_utxo_set.insert(tripwire_marker, std::sync::Arc::clone(&marker_utxo));
        if collect_undo {
            undo_log.push(crate::reorganization::UndoEntry {
                outpoint: tripwire_marker,
                previous_utxo: None,
                new_utxo: Some(marker_utxo),
            });
        }
    }
    #[cfg(feature = "profile")]
    profile_log!(
        "[TIMING] Block {}: post_apply={:.2}ms",
        height,
        _fn_start.elapsed().as_secs_f64() * 1000.0
    );
    #[cfg(all(feature = "production", feature = "rayon"))]
    if matches!(result, ValidationResult::Valid)
        && !ibd_mode
        && !skip_signatures
        && !crate::block::skip_script_exec_cache()
        && segwit_active
    {
        script_cache::insert_script_exec_cache_for_block_ref(block, height, context, &undo_log);
    }
    #[cfg(feature = "profile")]
    profile_log!(
        "[TIMING] Block {}: post_cache={:.2}ms (total)",
        height,
        _fn_start.elapsed().as_secs_f64() * 1000.0
    );
    Ok((result, new_utxo_set, tx_ids_cow, undo_log, None))
}
fn connect_block_inner_with_tx_ids(
    block: blvm_primitives::BlockRef<'_>,
    mut utxo_set: UtxoSet,
    height: Natural,
    time_context: Option<crate::types::TimeContext>,
    network: crate::types::Network,
    tx_ids: &[Hash],
    total_fees: i64,
    mut bip30_index: Option<&mut crate::bip_validation::Bip30Index>,
    maintain_bip30_index: bool,
    collect_undo: bool,
) -> Result<(
    ValidationResult,
    UtxoSet,
    crate::reorganization::BlockUndoLog,
)> {
    // 5. Apply all transactions to UTXO set (with pre-computed transaction IDs)
    // `connect_block_ibd` passes false. `connect_block_ibd_with_undo` passes true.
    use crate::reorganization::BlockUndoLog;
    let mut undo_log = BlockUndoLog::new();

    if tx_ids.len() != block.tx_count() {
        return Err(ConsensusError::BlockValidation(
            format!(
                "Transaction ID count {} must match transaction count {}",
                tx_ids.len(),
                block.tx_count()
            )
            .into(),
        ));
    }

    // NOTE: With UtxoOverlay approach, validation uses a read-only view of utxo_set.
    // The overlay tracks additions/deletions in memory but DOES NOT modify the base utxo_set.
    // Therefore, the application loop MUST ALWAYS run to apply changes to utxo_set.
    {
        // Normal path: Apply transactions sequentially to build undo log
        let mut bip30_none_slot: Option<&mut crate::bip_validation::Bip30Index> = None;
        for (i, tx) in block.txs().enumerate() {
            let bip30_apply_ref = if maintain_bip30_index {
                &mut bip30_index
            } else {
                &mut bip30_none_slot
            };
            if i == 0
                && crate::bip_validation::is_bip30_repeat_block(
                    height,
                    &super::header::block_header_hash(block.header()),
                )
            {
                let removed = apply::take_outputs_for_txid(
                    &mut utxo_set,
                    tx_ids[i],
                    bip30_apply_ref.as_deref_mut(),
                );
                if collect_undo {
                    for entry in removed {
                        undo_log.push(entry);
                    }
                }
            }
            let initial_utxo_size = utxo_set.len();
            let (new_utxo_set, tx_undo_entries) = apply::apply_transaction_with_id_ref(
                tx,
                tx_ids[i],
                utxo_set,
                height,
                bip30_apply_ref,
                collect_undo,
            )?;

            debug_assert!(
                tx_undo_entries.len() <= tx.input_count() + tx.output_count(),
                "Undo entry count {} must be reasonable for transaction {}",
                tx_undo_entries.len(),
                i
            );

            if collect_undo {
                undo_log.entries.extend(tx_undo_entries);
            }
            utxo_set = new_utxo_set;

            if tx.is_coinbase() {
                if utxo_set.len() < initial_utxo_size {
                    return Err(ConsensusError::BlockValidation(
                        format!(
                            "UTXO set size {} must not decrease after coinbase (was {})",
                            utxo_set.len(),
                            initial_utxo_size
                        )
                        .into(),
                    ));
                }
            } else {
                // Non-coinbase: UTXO set size should change by (outputs - inputs)
                let expected_change = tx.output_count() as i64 - tx.input_count() as i64;
                let actual_change = utxo_set.len() as i64 - initial_utxo_size as i64;
                if actual_change != expected_change {
                    let tx_id = tx_ids[i];
                    let missing = expected_change - actual_change;
                    if missing > 0 {
                        for (j, output) in tx.outputs().enumerate() {
                            let op = OutPoint {
                                hash: tx_id,
                                index: j as u32,
                            };
                            let utxo = UTXO {
                                value: output.value(),
                                script_pubkey: output.script_pubkey().into(),
                                height,
                                is_coinbase: false,
                            };
                            utxo_set.insert(op, std::sync::Arc::new(utxo));
                        }
                        let new_actual = utxo_set.len() as i64 - initial_utxo_size as i64;
                        let lower = -(tx.input_count() as i64);
                        if new_actual < lower {
                            return Err(ConsensusError::BlockValidation(
                            format!(
                                "UTXO set size change {} outside allowed range (outputs: {}, inputs: {}, tx_idx: {})",
                                new_actual, tx.output_count(), tx.input_count(), i
                            ).into()
                        ));
                        }
                    } else if actual_change < -(tx.input_count() as i64) {
                        return Err(ConsensusError::BlockValidation(
                        format!(
                            "UTXO set size change {} outside allowed range (outputs: {}, inputs: {}, tx_idx: {})",
                            actual_change, tx.output_count(), tx.input_count(), i
                        ).into()
                    ));
                    }
                }
            }
        }
    }

    // Reverse entries for efficient undo (most recent first)
    // Note: Undo log size depends on transaction structure (inputs/outputs), not just count
    if collect_undo {
        undo_log.entries.reverse();
    }

    // Debug check of Theorem 8.1. The sum is at most the issued subsidies.
    // Equality is false on mainnet. This must not assert it, and it is not a rejection.
    #[cfg(any(debug_assertions, feature = "runtime-invariants"))]
    {
        // `total_supply` uses the 210,000-block schedule. Regtest halves
        // every 150 blocks, so this bound does not apply there.
        if crate::economic::subsidy_halving_interval(network) == HALVING_INTERVAL {
            debug_assert!(
                crate::economic::verify_utxo_supply(&utxo_set, height),
                "UTXO sum above issued subsidies at height {height}"
            );
        }
    }

    if utxo_set.len() > u32::MAX as usize {
        return Err(ConsensusError::BlockValidation(
            format!(
                "UTXO set size {} must not exceed maximum after block connection",
                utxo_set.len()
            )
            .into(),
        ));
    }

    Ok((ValidationResult::Valid, utxo_set, undo_log))
}

#[cfg(all(test, feature = "production"))]
mod sighash_batch_ibd_tests {
    use super::try_batch_precompute_sighashes_ibd;
    use crate::transaction_hash::compute_legacy_sighash_nocache;
    use crate::types::*;

    fn p2pkh_spk_bytes() -> [u8; 25] {
        let mut s = [0u8; 25];
        s[0] = 0x76;
        s[1] = 0xa9;
        s[2] = 0x14;
        s[3..23].fill(0x55);
        s[23] = 0x88;
        s[24] = 0xac;
        s
    }

    fn append_fake_pubkey(v: &mut Vec<u8>) {
        v.push(33);
        v.push(0x02);
        v.extend(std::iter::repeat_n(0x31u8, 32));
    }

    fn script_sig_compact() -> ByteString {
        let mut v = Vec::new();
        v.push(71);
        v.extend(std::iter::repeat_n(0x30u8, 70));
        v.push(0x01);
        append_fake_pubkey(&mut v);
        v
    }

    fn script_sig_pushdata1() -> ByteString {
        let mut v = Vec::new();
        v.push(0x4c);
        v.push(71);
        v.extend(std::iter::repeat_n(0x30u8, 70));
        v.push(0x01);
        append_fake_pubkey(&mut v);
        v
    }

    fn sample_tx_two_p2pkh(script_sig_a: ByteString, script_sig_b: ByteString) -> Transaction {
        let op = |marker: u8| OutPoint {
            hash: [marker; 32],
            index: 0,
        };
        Transaction {
            version: 1,
            inputs: vec![
                TransactionInput {
                    prevout: op(1),
                    sequence: 0xffffffff,
                    script_sig: script_sig_a,
                },
                TransactionInput {
                    prevout: op(2),
                    sequence: 0xffffffff,
                    script_sig: script_sig_b,
                },
            ]
            .into(),
            outputs: vec![TransactionOutput {
                value: 1000,
                script_pubkey: vec![0x51u8],
            }]
            .into(),
            lock_time: 0,
        }
    }

    fn assert_batch_matches_reference(tx: &Transaction, prevouts: &[&[u8]]) {
        let batch = try_batch_precompute_sighashes_ibd(
            blvm_primitives::TxRef::from_owned(tx, None),
            prevouts,
        );
        assert_eq!(batch.len(), tx.inputs.len());
        let spk = p2pkh_spk_bytes();
        for i in 0..tx.inputs.len() {
            let sighash_byte = {
                let (sig, _) =
                    crate::script::parse_p2pkh_script_sig(tx.inputs[i].script_sig.as_slice())
                        .expect("parse script_sig");
                sig[sig.len() - 1]
            };
            let refh = compute_legacy_sighash_nocache(tx, i, spk.as_slice(), sighash_byte);
            let got = batch[i].expect("eligible slot filled");
            assert_eq!(got, refh, "input {i} sighash mismatch");
        }
    }

    #[test]
    fn batch_sighash_matches_nocache_compact_pushes() {
        let tx = sample_tx_two_p2pkh(script_sig_compact(), script_sig_compact());
        let spk = p2pkh_spk_bytes();
        assert_batch_matches_reference(&tx, &[spk.as_slice(), spk.as_slice()]);
    }

    #[test]
    fn batch_sighash_matches_nocache_pushdata1_sig() {
        let tx = sample_tx_two_p2pkh(script_sig_pushdata1(), script_sig_pushdata1());
        let spk = p2pkh_spk_bytes();
        assert_batch_matches_reference(&tx, &[spk.as_slice(), spk.as_slice()]);
    }

    #[test]
    fn batch_opt_out_anyonecanpay() {
        let mut v = Vec::new();
        v.push(71);
        v.extend(std::iter::repeat_n(0x30u8, 69));
        v.push(0x30);
        v.push(0x81u8);
        append_fake_pubkey(&mut v);
        let tx = sample_tx_two_p2pkh(v.clone(), v);
        let spk = p2pkh_spk_bytes();
        let batch = try_batch_precompute_sighashes_ibd(
            blvm_primitives::TxRef::from_owned(&tx, None),
            &[spk.as_slice(), spk.as_slice()],
        );
        assert!(
            batch.iter().all(|h| h.is_none()),
            "ANYONECANPAY slots must stay None"
        );
    }

    #[test]
    fn batch_accepts_legacy_sighash_all_zero() {
        let mut v = Vec::new();
        v.push(71);
        v.extend(std::iter::repeat_n(0x30u8, 70));
        v.push(0x00); // legacy SIGHASH_ALL
        append_fake_pubkey(&mut v);
        let tx = sample_tx_two_p2pkh(v.clone(), v);
        let spk = p2pkh_spk_bytes();
        assert_batch_matches_reference(&tx, &[spk.as_slice(), spk.as_slice()]);
    }

    #[test]
    fn batch_partial_fills_eligible_only() {
        let mut acp = Vec::new();
        acp.push(71);
        acp.extend(std::iter::repeat_n(0x30u8, 69));
        acp.push(0x30);
        acp.push(0x81u8);
        append_fake_pubkey(&mut acp);
        let tx = sample_tx_two_p2pkh(script_sig_compact(), acp);
        let spk = p2pkh_spk_bytes();
        let batch = try_batch_precompute_sighashes_ibd(
            blvm_primitives::TxRef::from_owned(&tx, None),
            &[spk.as_slice(), spk.as_slice()],
        );
        assert!(batch[0].is_some(), "plain ALL input precomputed");
        assert!(batch[1].is_none(), "ANYONECANPAY left to worker");
        let (sig, _) =
            crate::script::parse_p2pkh_script_sig(tx.inputs[0].script_sig.as_slice()).unwrap();
        let refh = compute_legacy_sighash_nocache(&tx, 0, spk.as_slice(), sig[sig.len() - 1]);
        assert_eq!(batch[0].unwrap(), refh);
    }

    #[test]
    fn p2pkh_hash160_precomp_matches_inline() {
        use digest::Digest;
        let ss = script_sig_compact();
        let pre = super::try_precompute_p2pkh_hash160(ss.as_slice()).expect("parseable");
        let (_, pk) = crate::script::parse_p2pkh_script_sig(ss.as_slice()).unwrap();
        let expect: [u8; 20] =
            ripemd::Ripemd160::digest(crate::crypto::OptimizedSha256::new().hash(pk)).into();
        assert_eq!(pre, expect);
    }
}

#[cfg(test)]
mod assume_valid_skip_tests {
    use super::assume_valid_skips_signatures;

    #[test]
    fn height_without_hash_does_not_skip() {
        assert!(!assume_valid_skips_signatures(
            100, 912_683, true, false, false, true
        ));
    }

    #[test]
    fn height_and_hash_below_the_point_skips_only_when_the_pin_is_connected() {
        assert!(!assume_valid_skips_signatures(
            100, 912_683, true, true, false, true
        ));
        assert!(!assume_valid_skips_signatures(
            100, 912_683, true, true, true, false
        ));
        assert!(assume_valid_skips_signatures(
            100, 912_683, true, true, true, true
        ));
    }

    #[test]
    fn hash_is_not_compared_at_genesis_when_height_is_seeded() {
        let assume_valid_height = 912_683_u64;
        assert_ne!(0, assume_valid_height);
        assert!(!assume_valid_skips_signatures(
            0,
            assume_valid_height,
            true,
            false,
            false,
            true
        ));
    }
}
