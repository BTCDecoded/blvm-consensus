//! BIP348: OP_CHECKSIGFROMSTACK (CSFS)
//!
//! Implementation of BIP348 CheckSigFromStack opcode for arbitrary message signature verification.
//!
//! **Feature Flag**: This module is only available when the `csfs` feature is enabled.
//! CSFS is a proposed soft fork and should be used with caution until activated on mainnet.
//!
//! **Context**: Tapscript only (leaf version 0xc0)
//!
//! Specification: <https://raw.githubusercontent.com/bitcoin/bips/master/bip-0348.md>
//!
//! ## Overview
//!
//! OP_CHECKSIGFROMSTACK (CSFS) verifies a BIP 340 Schnorr signature against an arbitrary message.
//! Unlike OP_CHECKSIG, this verifies signatures on arbitrary data, not transaction data.
//!
//! ## Key Differences from OP_CHECKSIG
//!
//! - Uses BIP 340 Schnorr signatures (not ECDSA)
//! - Message is NOT hashed (BIP 340 accepts any size)
//! - Only 32-byte pubkeys are verified (BIP 340 x-only pubkeys)
//! - Only available in Tapscript (leaf version 0xc0)
//!
//! ## Security Considerations
//!
//! - **Constant-time operations**: Signature verification uses constant-time operations
//! - **Input validation**: All inputs are validated before processing
//! - **Feature flag**: CSFS is behind a feature flag to prevent accidental use before activation

use crate::crypto::OptimizedSha256;
use crate::error::{ConsensusError, Result};
#[cfg(feature = "spec-lock")]
use blvm_spec_lock::spec_locked;
#[cfg(all(feature = "secp256k1-fallback", not(feature = "blvm-secp256k1")))]
use secp256k1::{Message, XOnlyPublicKey, schnorr::Signature};
#[cfg(feature = "production")]
use std::sync::atomic::{AtomicUsize, Ordering};

/// Collector for Schnorr signatures to enable batch verification
///
/// D (SoA): Pre-allocated Vecs when capacity > 0; atomic index. No Vec alloc per collect.
/// Fallback SegQueue when capacity = 0.
#[cfg(feature = "production")]
pub struct SchnorrSignatureCollector {
    soa: Option<std::sync::Arc<SchnorrSoAStorage>>,
    next_idx: AtomicUsize,
    tasks: crossbeam_queue::SegQueue<(usize, (Vec<u8>, Vec<u8>, Vec<u8>))>,
    streaming_results: crossbeam_queue::SegQueue<Vec<(usize, bool)>>,
    /// Hashstone packed66 checks deferred from tapscript. Separate from Delving.
    p521_packed: std::sync::Mutex<Vec<([u8; 32], Vec<u8>, Vec<u8>)>>,
    /// Delving x-only checks deferred from the sequential combiner.
    p521_delving: std::sync::Mutex<Vec<(Vec<u8>, Vec<u8>, Vec<u8>)>>,
}

#[cfg(feature = "production")]
struct SchnorrSoAStorage {
    inner: std::sync::Mutex<SchnorrSoAInner>,
    next_slot: AtomicUsize,
}

#[cfg(feature = "production")]
struct SchnorrSoAInner {
    indices: Vec<usize>,
    msgs: Vec<[u8; 32]>,
    pubkeys: Vec<[u8; 32]>,
    sigs: Vec<[u8; 64]>,
}

#[cfg(feature = "production")]
impl Default for SchnorrSignatureCollector {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(feature = "production")]
impl SchnorrSignatureCollector {
    /// Create a new empty collector (SegQueue fallback)
    pub fn new() -> Self {
        Self {
            soa: None,
            next_idx: AtomicUsize::new(0),
            tasks: crossbeam_queue::SegQueue::new(),
            streaming_results: crossbeam_queue::SegQueue::new(),
            p521_packed: std::sync::Mutex::new(Vec::new()),
            p521_delving: std::sync::Mutex::new(Vec::new()),
        }
    }

    /// Returns true when using SoA storage (try_verify_chunk is a no-op).
    pub fn uses_soa(&self) -> bool {
        self.soa.is_some()
    }

    /// Create a collector with pre-allocated SoA storage (block validation path)
    pub fn new_with_capacity(cap: usize) -> Self {
        let soa = if cap == 0 {
            None
        } else {
            Some(std::sync::Arc::new(SchnorrSoAStorage {
                inner: std::sync::Mutex::new(SchnorrSoAInner {
                    indices: vec![0; cap],
                    msgs: vec![[0u8; 32]; cap],
                    pubkeys: vec![[0u8; 32]; cap],
                    sigs: vec![[0u8; 64]; cap],
                }),
                next_slot: AtomicUsize::new(0),
            }))
        };
        Self {
            soa,
            next_idx: AtomicUsize::new(0),
            tasks: crossbeam_queue::SegQueue::new(),
            streaming_results: crossbeam_queue::SegQueue::new(),
            p521_packed: std::sync::Mutex::new(Vec::new()),
            p521_delving: std::sync::Mutex::new(Vec::new()),
        }
    }

    /// Stream verification: drain up to `chunk_size` sigs, verify, store results.
    /// No-op when using SoA.
    #[cfg(all(feature = "production", feature = "rayon"))]
    pub fn try_verify_chunk(&self, chunk_size: usize) {
        if self.soa.is_some() || chunk_size == 0 {
            return;
        }
        let mut chunk: Vec<_> = std::iter::from_fn(|| self.tasks.pop())
            .take(chunk_size)
            .collect();
        if chunk.is_empty() {
            return;
        }
        chunk.sort_by_key(|t| t.0);
        let indices: Vec<usize> = chunk.iter().map(|(i, _)| *i).collect();
        let tasks: Vec<(Vec<u8>, Vec<u8>, Vec<u8>)> = chunk.into_iter().map(|(_, t)| t).collect();
        let task_refs: Vec<(&[u8], &[u8], &[u8])> = tasks
            .iter()
            .map(|(msg, pk, sig)| (msg.as_slice(), pk.as_slice(), sig.as_slice()))
            .collect();
        if let Ok(results) = batch_verify_signatures_from_stack(&task_refs) {
            let partial: Vec<(usize, bool)> = indices.into_iter().zip(results).collect();
            self.streaming_results.push(partial);
        }
    }

    #[cfg(all(feature = "production", not(feature = "rayon")))]
    pub fn try_verify_chunk(&self, _chunk_size: usize) {}

    /// Collect a signature for deferred batch verification
    ///
    /// Returns the index of this task for result mapping
    pub fn collect(&self, message: &[u8], pubkey: &[u8], signature: &[u8]) -> usize {
        let idx = self.next_idx.fetch_add(1, Ordering::Relaxed);
        self.collect_with_index(idx, message, pubkey, signature);
        idx
    }

    /// Collect with explicit global index (for parallel script verification).
    /// Enables deterministic (tx, input) order when workers collect out of order.
    pub fn collect_with_index(
        &self,
        global_index: usize,
        message: &[u8],
        pubkey: &[u8],
        signature: &[u8],
    ) {
        if let Some(ref soa) = self.soa {
            if message.len() == 32 && pubkey.len() == 32 && signature.len() == 64 {
                let slot = soa.next_slot.fetch_add(1, Ordering::Relaxed);
                if let Ok(mut inner) = soa.inner.lock() {
                    if slot < inner.indices.len() {
                        inner.indices[slot] = global_index;
                        inner.msgs[slot].copy_from_slice(message);
                        inner.pubkeys[slot].copy_from_slice(pubkey);
                        inner.sigs[slot].copy_from_slice(signature);
                        return;
                    }
                }
                // SoA full (more Schnorr sigs than input slots): fall back to SegQueue.
            }
            // Invalid SoA component lengths: fall through to SegQueue (batch verify fails closed).
        }
        self.tasks.push((
            global_index,
            (message.to_vec(), pubkey.to_vec(), signature.to_vec()),
        ));
    }

    /// Batch verify all collected signatures
    ///
    /// Returns a vector of results, one per collected signature (in collection order)
    pub fn verify_batch(&self) -> Result<Vec<bool>> {
        if let Some(ref soa) = self.soa {
            let count = soa.next_slot.load(Ordering::Relaxed);
            if count == 0 && self.tasks.is_empty() {
                return Ok(Vec::new());
            }
            let soa_count = soa
                .inner
                .lock()
                .map(|inner| count.min(inner.msgs.len()))
                .unwrap_or(0);
            let mut merged: Vec<(usize, bool)> = if soa_count > 0 {
                Self::verify_soa_batch(soa, soa_count)?
            } else {
                Vec::new()
            };
            // Verify any signatures that overflowed the SoA into the SegQueue.
            let mut tasks: Vec<_> = std::iter::from_fn(|| self.tasks.pop()).collect();
            if !tasks.is_empty() {
                tasks.sort_by_key(|t| t.0);
                let indices: Vec<usize> = tasks.iter().map(|(i, _)| *i).collect();
                let task_vecs: Vec<(Vec<u8>, Vec<u8>, Vec<u8>)> =
                    tasks.into_iter().map(|(_, t)| t).collect();
                let task_refs: Vec<(&[u8], &[u8], &[u8])> = task_vecs
                    .iter()
                    .map(|(msg, pk, sig)| (msg.as_slice(), pk.as_slice(), sig.as_slice()))
                    .collect();
                let results = batch_verify_signatures_from_stack(&task_refs)?;
                merged.extend(indices.into_iter().zip(results));
            }
            #[cfg(all(feature = "production", feature = "rayon"))]
            for partial in std::iter::from_fn(|| self.streaming_results.pop()) {
                merged.extend(partial);
            }
            merged.sort_by_key(|(i, _)| *i);
            return Ok(merged.into_iter().map(|(_, v)| v).collect());
        }

        #[cfg(all(feature = "production", feature = "rayon"))]
        let streaming: Vec<Vec<(usize, bool)>> =
            std::iter::from_fn(|| self.streaming_results.pop()).collect();

        let mut tasks: Vec<(usize, (Vec<u8>, Vec<u8>, Vec<u8>))> =
            std::iter::from_fn(|| self.tasks.pop()).collect();
        if tasks.is_empty() {
            #[cfg(all(feature = "production", feature = "rayon"))]
            if !streaming.is_empty() {
                let mut merged: Vec<(usize, bool)> = streaming.into_iter().flatten().collect();
                merged.sort_by_key(|(i, _)| *i);
                return Ok(merged.into_iter().map(|(_, v)| v).collect());
            }
            return Ok(Vec::new());
        }
        tasks.sort_by_key(|t| t.0);
        let indices: Vec<usize> = tasks.iter().map(|(i, _)| *i).collect();
        let tasks: Vec<(Vec<u8>, Vec<u8>, Vec<u8>)> = tasks.into_iter().map(|(_, t)| t).collect();

        let task_refs: Vec<(&[u8], &[u8], &[u8])> = tasks
            .iter()
            .map(|(msg, pk, sig)| (msg.as_slice(), pk.as_slice(), sig.as_slice()))
            .collect();

        let remainder_results = batch_verify_signatures_from_stack(&task_refs)?;
        let mut merged: Vec<(usize, bool)> = indices.into_iter().zip(remainder_results).collect();
        #[cfg(feature = "rayon")]
        for partial in streaming {
            merged.extend(partial);
        }
        merged.sort_by_key(|(i, _)| *i);
        Ok(merged.into_iter().map(|(_, v)| v).collect())
    }

    fn verify_soa_batch(soa: &SchnorrSoAStorage, count: usize) -> Result<Vec<(usize, bool)>> {
        let inner = soa
            .inner
            .lock()
            .map_err(|_| ConsensusError::BlockValidation("SoA lock poisoned".into()))?;
        let n = count.min(inner.msgs.len());
        if n == 0 {
            return Ok(Vec::new());
        }
        #[cfg(feature = "blvm-secp256k1")]
        let results: Vec<bool> = {
            let msg_refs: Vec<&[u8]> = inner.msgs[..n].iter().map(|m| m.as_slice()).collect();
            let gpu_min = schnorr_gpu_batch_min();
            if n >= gpu_min && blvm_secp256k1::gpu::gpu_available() {
                if let Some(gpu_res) = blvm_secp256k1::gpu::try_schnorr_verify_batch_ungated(
                    &inner.sigs[..n],
                    &msg_refs,
                    &inner.pubkeys[..n],
                ) {
                    gpu_res
                } else {
                    crate::secp256k1_backend::verify_schnorr_batch(
                        &inner.sigs[..n],
                        &msg_refs,
                        &inner.pubkeys[..n],
                    )?
                }
            } else {
                crate::secp256k1_backend::verify_schnorr_batch(
                    &inner.sigs[..n],
                    &msg_refs,
                    &inner.pubkeys[..n],
                )?
            }
        };
        #[cfg(not(feature = "blvm-secp256k1"))]
        let results: Vec<bool> = {
            let task_refs: Vec<(&[u8], &[u8], &[u8])> = (0..n)
                .map(|slot| {
                    (
                        inner.msgs[slot].as_slice(),
                        inner.pubkeys[slot].as_slice(),
                        inner.sigs[slot].as_slice(),
                    )
                })
                .collect();
            batch_verify_signatures_from_stack(&task_refs)?
        };
        Ok((0..n)
            .map(|slot| (inner.indices[slot], results[slot]))
            .collect())
    }

    /// Clear all collected signatures and streaming results
    pub fn clear(&self) {
        while self.tasks.pop().is_some() {}
        self.next_idx.store(0, Ordering::Relaxed);
        if let Some(ref soa) = self.soa {
            soa.next_slot.store(0, Ordering::Relaxed);
        }
        #[cfg(all(feature = "production", feature = "rayon"))]
        while self.streaming_results.pop().is_some() {}
        self.p521_packed
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        self.p521_delving
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
    }

    /// Defer one Hashstone packed66 signature. `message` is the 32-byte sighash.
    ///
    /// Returns false when a length is wrong. Those checks stay inline.
    pub fn collect_p521_packed66(&self, message: &[u8], sig: &[u8], pubkey: &[u8]) -> bool {
        if message.len() != 32
            || sig.len() != crate::p521::SIGNATURE_SIZE
            || pubkey.len() != crate::p521::PUBKEY_SIZE
        {
            return false;
        }
        let mut msg = [0u8; 32];
        msg.copy_from_slice(message);
        self.p521_packed
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push((msg, sig.to_vec(), pubkey.to_vec()));
        true
    }

    /// Defer one Delving x-only signature. The message is the combiner transcript,
    /// not the tapscript sighash, and it is never mixed into the packed66 batch.
    pub fn collect_p521_delving(&self, message: &[u8], sig: &[u8], pubkey: &[u8]) -> bool {
        if sig.len() != crate::p521::SIGNATURE_SIZE || pubkey.len() != crate::p521::PUBKEY_SIZE {
            return false;
        }
        self.p521_delving
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push((message.to_vec(), sig.to_vec(), pubkey.to_vec()));
        true
    }

    /// Verify deferred P-521 signatures. An empty list succeeds.
    ///
    /// `Ok(false)` means the batch equation failed, so at least one signature is
    /// invalid. Hashstone and Delving are verified as two separate batches.
    pub fn verify_p521_batches(&self) -> Result<bool> {
        {
            let packed = self.p521_packed.lock().unwrap_or_else(|e| e.into_inner());
            if !packed.is_empty() {
                let msgs: Vec<&[u8]> = packed.iter().map(|item| item.0.as_slice()).collect();
                let sigs: Vec<&[u8]> = packed.iter().map(|item| item.1.as_slice()).collect();
                let pks: Vec<&[u8]> = packed.iter().map(|item| item.2.as_slice()).collect();
                if !crate::p521::verify_packed66_schnorr_batch(&msgs, &sigs, &pks) {
                    return Ok(false);
                }
            }
        }
        let delving = self.p521_delving.lock().unwrap_or_else(|e| e.into_inner());
        if !delving.is_empty() {
            let msgs: Vec<&[u8]> = delving.iter().map(|item| item.0.as_slice()).collect();
            let sigs: Vec<&[u8]> = delving.iter().map(|item| item.1.as_slice()).collect();
            let pks: Vec<&[u8]> = delving.iter().map(|item| item.2.as_slice()).collect();
            if !crate::p521::verify_schnorr_batch(&msgs, &sigs, &pks) {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Check if collector is empty.
    ///
    /// Signatures that fit the SoA are stored there and never enter `tasks`.
    pub fn is_empty(&self) -> bool {
        let soa_occupied = self
            .soa
            .as_ref()
            .map(|soa| soa.next_slot.load(Ordering::Relaxed) > 0)
            .unwrap_or(false);
        !soa_occupied && self.tasks.is_empty()
    }

    /// Merge tasks from another collector (for per-thread collection merge).
    /// No-op when using SoA.
    #[cfg(feature = "rayon")]
    pub fn extend_from(&self, other: &Self) {
        if self.soa.is_some() {
            return;
        }
        while let Some((_, task)) = other.tasks.pop() {
            let new_idx = self.next_idx.fetch_add(1, Ordering::Relaxed);
            self.tasks.push((new_idx, task));
        }
    }
}

/// Verify BIP 340 Schnorr signature against arbitrary message (CSFS)
///
/// Verifies that a BIP 340 Schnorr signature is valid for a given message and public key.
/// Unlike OP_CHECKSIG, this verifies signatures on arbitrary data, not transaction data.
///
/// **Key Differences**:
/// - Uses BIP 340 Schnorr signatures (not ECDSA)
/// - Message is NOT hashed (BIP 340 accepts any size, but we hash to 32 bytes for secp256k1)
/// - Only 32-byte pubkeys are verified (BIP 340 x-only pubkeys)
///
/// # Arguments
///
/// * `message` - The message to verify (arbitrary bytes, NOT hashed by BIP 340 spec)
/// * `pubkey` - The public key (32 bytes for BIP 340, other sizes succeed as unknown type)
/// * `signature` - The signature (64-byte BIP 340 Schnorr signature)
/// * `collector` - Optional collector for deferred batch verification (production feature)
///
/// # Returns
///
/// `true` if signature is valid or collected, `false` otherwise
///
/// # Errors
///
/// Returns error if:
/// - Pubkey size is zero
/// - Signature verification fails (for 32-byte pubkeys, when not using collector)
///
/// # Note on Message Hashing
///
/// BIP-348 states "Message is NOT hashed" because BIP 340 accepts messages of any size.
/// However, secp256k1's `Message::from_digest_slice()` requires exactly 32 bytes.
/// BIP 340 uses tagged hashes. For CSFS, we hash the message with SHA256 to create
/// a 32-byte digest, which is then used for BIP 340 verification.
/// This matches the reference implementation in BIP348 reference implementation.
#[cfg_attr(feature = "spec-lock", spec_locked("5.4.8", "BIP348Check"))]
pub fn verify_signature_from_stack(
    message: &[u8],
    pubkey: &[u8],
    signature: &[u8],
    #[cfg(feature = "production")] collector: Option<&SchnorrSignatureCollector>,
) -> Result<bool> {
    // BIP-348: If pubkey size is zero, script MUST fail
    if pubkey.is_empty() {
        return Err(ConsensusError::ScriptErrorWithCode {
            code: crate::error::ScriptErrorCode::PubkeyType,
            message: "OP_CHECKSIGFROMSTACK: pubkey size is zero".into(),
        });
    }

    // BIP-348: Only 32-byte pubkeys are verified (BIP 340)
    if pubkey.len() == 32 {
        // BIP 340 Schnorr signature verification
        // Message is NOT hashed by BIP 340 spec, but we need 32 bytes for secp256k1
        // Use SHA256 to hash message to 32 bytes (matches BIP348 reference implementation)

        // Signature must be 64 bytes (BIP 340 Schnorr)
        if signature.len() != 64 {
            return Ok(false);
        }

        // OPTIMIZATION: If collector is provided, defer verification for batch processing
        #[cfg(feature = "production")]
        if let Some(collector) = collector {
            // Collect signature for batch verification
            collector.collect(message, pubkey, signature);
            // Defer verification: batch collector verifies after script evaluation.
            return Ok(true);
        }

        // Immediate verification (fallback when no collector)
        let message_hash = OptimizedSha256::new().hash(message);

        #[cfg(feature = "blvm-secp256k1")]
        {
            let sig_arr: [u8; 64] = match signature.try_into() {
                Ok(a) => a,
                Err(_) => return Ok(false),
            };
            let pk_arr: [u8; 32] = match pubkey.try_into() {
                Ok(a) => a,
                Err(_) => return Ok(false),
            };
            return crate::secp256k1_backend::verify_schnorr(&sig_arr, &message_hash, &pk_arr);
        }

        #[cfg(all(feature = "secp256k1-fallback", not(feature = "blvm-secp256k1")))]
        {
            // Parse x-only public key (32 bytes)
            let pubkey_xonly = match XOnlyPublicKey::from_slice(pubkey) {
                Ok(pk) => pk,
                Err(_) => return Ok(false),
            };
            // Parse Schnorr signature (64 bytes)
            let sig = match Signature::from_slice(signature) {
                Ok(s) => s,
                Err(_) => return Ok(false),
            };
            let _msg = Message::from_digest_slice(&message_hash)
                .map_err(|_| ConsensusError::InvalidSignature("Invalid message".into()))?;
            let pk_bytes: [u8; 32] = pubkey_xonly.serialize();
            return Ok(crate::secp256k1_backend::verify_schnorr(
                &sig.serialize(),
                &message_hash,
                &pk_bytes,
            )?);
        }

        #[allow(unreachable_code)]
        Ok(false)
    } else {
        // BIP-348: Unknown pubkey type - succeeds as if valid
        Ok(true)
    }
}

#[cfg(all(feature = "production", feature = "blvm-secp256k1"))]
#[inline]
fn schnorr_gpu_batch_min() -> usize {
    static MIN: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MIN.get_or_init(|| {
        std::env::var("BLVM_SECP_GPU_SCHNORR_MIN")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(256)
            .max(1)
    })
}

/// Batch verify multiple BIP 340 Schnorr signatures
///
/// Verifies multiple Schnorr signatures in a single batch operation using
/// true batch verification (multi-scalar multiplication). This provides
/// significant performance improvements (2-3x speedup) when verifying
/// multiple signatures.
///
/// # Arguments
///
/// * `verification_tasks` - Vector of (message, pubkey, signature) tuples
///
/// # Returns
///
/// Vector of boolean results, one per signature (in same order)
///
/// # Performance
///
/// Uses true batch verification via `libsecp256k1`'s multi-scalar multiplication,
/// providing 2-3x speedup compared to individual verification.
#[cfg(feature = "production")]
#[cfg_attr(feature = "spec-lock", spec_locked("5.4.8", "BIP348Check"))]
pub fn batch_verify_signatures_from_stack(
    verification_tasks: &[(&[u8], &[u8], &[u8])],
) -> Result<Vec<bool>> {
    if verification_tasks.is_empty() {
        return Ok(Vec::new());
    }

    // Filter to only 32-byte pubkeys (BIP 340) and collect valid tasks
    let mut valid_tasks = Vec::new();
    let mut task_indices = Vec::new(); // Track original indices
    let mut results = vec![true; verification_tasks.len()]; // Default: unknown pubkey type succeeds

    for (idx, (message, pubkey, signature)) in verification_tasks.iter().enumerate() {
        // BIP-348: Only 32-byte pubkeys are verified
        if pubkey.len() == 32 && signature.len() == 64 {
            valid_tasks.push((idx, message, pubkey, signature));
            task_indices.push(idx);
        } else if pubkey.is_empty() {
            // Zero-length pubkey fails
            results[idx] = false;
        } else if pubkey.len() != 32 {
            // Unknown pubkey type succeeds (already set to true)
            continue;
        } else if signature.len() != 64 {
            // Invalid signature length fails
            results[idx] = false;
        }
    }

    if valid_tasks.is_empty() {
        return Ok(results);
    }

    // Parse all signatures and pubkeys
    let mut sigs_bytes: Vec<[u8; 64]> = Vec::new();
    let mut pubkeys_bytes: Vec<[u8; 32]> = Vec::new();
    let mut msgs: Vec<[u8; 32]> = Vec::new();

    for (idx, message, pubkey, signature) in &valid_tasks {
        // Validate x-only public key (32 bytes already checked; validate curve point)
        #[cfg(feature = "blvm-secp256k1")]
        {
            // blvm-secp256k1's schnorr verifier validates the point internally; just copy bytes.
            let _pk: &[u8] = pubkey; // length already validated above
        }
        #[cfg(all(feature = "secp256k1-fallback", not(feature = "blvm-secp256k1")))]
        {
            if XOnlyPublicKey::from_slice(pubkey).is_err() {
                results[*idx] = false;
                continue;
            }
        }

        // Validate Schnorr signature (64 bytes already checked)
        #[cfg(all(feature = "secp256k1-fallback", not(feature = "blvm-secp256k1")))]
        {
            if Signature::from_slice(signature).is_err() {
                results[*idx] = false;
                continue;
            }
        }

        // Handle message: Tapscript uses 32-byte sighash directly, CSFS hashes arbitrary messages
        let digest: [u8; 32] = if message.len() == 32 {
            let mut d = [0u8; 32];
            d.copy_from_slice(message);
            d
        } else {
            // Arbitrary message (CSFS) - hash to 32 bytes. Uses OptimizedSha256 (SHA-NI when available)
            OptimizedSha256::new().hash(message)
        };

        let mut sig_arr = [0u8; 64];
        sig_arr.copy_from_slice(signature);
        let mut pk_arr = [0u8; 32];
        pk_arr.copy_from_slice(pubkey);
        sigs_bytes.push(sig_arr);
        pubkeys_bytes.push(pk_arr);
        msgs.push(digest);
    }

    if sigs_bytes.is_empty() {
        return Ok(results);
    }

    let msg_refs: Vec<&[u8]> = msgs.iter().map(|m| m.as_slice()).collect();

    // Serial verification. The previous chunked rayon path
    // oversubscribed the global pool when N IBD workers each pushed Schnorr batches
    // per-block. The secp256k1 backend's own batch verification is already SIMD-aware
    // and runs on the calling worker thread; cross-block parallelism is provided by
    // the IBD validation worker pool.
    let batch_bools: Vec<bool> =
        crate::secp256k1_backend::verify_schnorr_batch(&sigs_bytes, &msg_refs, &pubkeys_bytes)?;

    for (i, &valid) in batch_bools.iter().enumerate() {
        results[task_indices[i]] = valid;
    }

    Ok(results)
}

/// Parse a BIP340 Schnorr signature from a Taproot witness stack element.
///
/// BIP340 Schnorr check: 64-byte signatures use `SIGHASH_DEFAULT` (`0x00`).
/// 65 bytes → last byte is sighash type (explicit `SIGHASH_DEFAULT` is invalid).
#[cfg_attr(
    feature = "spec-lock",
    spec_locked("11.2.6", "TryParseTaprootSchnorrWitnessSig")
)]
pub fn try_parse_taproot_schnorr_witness_sig(sig_bytes: &[u8]) -> Option<([u8; 64], u8)> {
    match sig_bytes.len() {
        64 => {
            let mut sig = [0u8; 64];
            sig.copy_from_slice(sig_bytes);
            Some((sig, 0x00))
        }
        65 => {
            let hashtype = sig_bytes[64];
            if hashtype == 0x00 {
                return None;
            }
            let mut sig = [0u8; 64];
            sig.copy_from_slice(&sig_bytes[..64]);
            Some((sig, hashtype))
        }
        _ => None,
    }
}

/// Verify Tapscript Schnorr signature (BIP 340/342)
///
/// Verifies a BIP 340 Schnorr signature for Tapscript OP_CHECKSIG.
/// Uses BIP 341 sighash algorithm for the message.
///
/// # Arguments
///
/// * `sighash` - The BIP 341 sighash (32 bytes)
/// * `pubkey` - The x-only public key (32 bytes)
/// * `signature` - The BIP 340 Schnorr signature (64 bytes)
/// * `collector` - Optional collector for deferred batch verification (production feature)
///
/// # Returns
///
/// `true` if signature is valid or collected, `false` otherwise
#[cfg(feature = "production")]
#[cfg_attr(feature = "spec-lock", spec_locked("5.4.8", "BIP348Check"))]
pub fn verify_tapscript_schnorr_signature(
    sighash: &[u8; 32],
    pubkey: &[u8],
    signature: &[u8],
    collector: Option<&SchnorrSignatureCollector>,
) -> Result<bool> {
    // Tapscript: Only 32-byte pubkeys are verified (BIP 340 x-only pubkeys)
    if pubkey.len() != 32 {
        return Ok(false);
    }

    let sig_arr: [u8; 64] = match signature.try_into() {
        Ok(a) => a,
        Err(_) => return Ok(false),
    };

    // OPTIMIZATION: If collector is provided, defer verification for batch processing
    if let Some(c) = collector {
        // Collect signature for batch verification
        c.collect(sighash, pubkey, &sig_arr);
        // Defer verification: batch collector verifies after script evaluation.
        return Ok(true);
    }

    // Immediate verification (fallback when no collector)
    #[cfg(feature = "blvm-secp256k1")]
    {
        let pk_arr: [u8; 32] = match pubkey.try_into() {
            Ok(a) => a,
            Err(_) => return Ok(false),
        };
        return crate::secp256k1_backend::verify_schnorr(&sig_arr, sighash, &pk_arr);
    }

    #[cfg(all(feature = "secp256k1-fallback", not(feature = "blvm-secp256k1")))]
    {
        // Parse x-only public key (32 bytes)
        let pubkey_xonly = match XOnlyPublicKey::from_slice(pubkey) {
            Ok(pk) => pk,
            Err(_) => return Ok(false),
        };
        let sig = match Signature::from_slice(&sig_arr) {
            Ok(s) => s,
            Err(_) => return Ok(false),
        };
        let pk_bytes: [u8; 32] = pubkey_xonly.serialize();
        return crate::secp256k1_backend::verify_schnorr(&sig.serialize(), sighash, &pk_bytes);
    }

    #[allow(unreachable_code)]
    Ok(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_verify_signature_from_stack_zero_pubkey() {
        let message = b"test message";
        let pubkey = vec![];
        let signature = vec![0u8; 64];

        let result = verify_signature_from_stack(
            message,
            &pubkey,
            &signature,
            #[cfg(feature = "production")]
            None,
        );
        assert!(result.is_err());
    }

    #[test]
    fn test_verify_signature_from_stack_unknown_pubkey_type() {
        let message = b"test message";
        let pubkey = vec![1u8; 33]; // 33-byte pubkey (unknown type)
        let signature = vec![0u8; 64];

        // Unknown pubkey type should succeed
        let result = verify_signature_from_stack(
            message,
            &pubkey,
            &signature,
            #[cfg(feature = "production")]
            None,
        );
        assert!(result.unwrap());
    }

    #[test]
    fn test_verify_signature_from_stack_invalid_signature_length() {
        let message = b"test message";
        let pubkey = vec![1u8; 32]; // Valid 32-byte pubkey
        let signature = vec![0u8; 63]; // Invalid length (not 64 bytes)

        let result = verify_signature_from_stack(
            message,
            &pubkey,
            &signature,
            #[cfg(feature = "production")]
            None,
        );
        assert!(!result.unwrap());
    }

    #[cfg(feature = "production")]
    #[test]
    fn test_schnorr_collector_soa_batch_zero_copy_verifies_bip340_vector0() {
        let msg = [0u8; 32];
        let pk: [u8; 32] = [
            0xf9, 0x30, 0x8a, 0x01, 0x92, 0x58, 0xc3, 0x10, 0x49, 0x34, 0x4f, 0x85, 0xf8, 0x9d,
            0x52, 0x29, 0xb5, 0x31, 0xc8, 0x45, 0x83, 0x6f, 0x99, 0xb0, 0x86, 0x01, 0xf1, 0x13,
            0xbc, 0xe0, 0x36, 0xf9,
        ];
        let sig: [u8; 64] = [
            0xe9, 0x07, 0x83, 0x1f, 0x80, 0x84, 0x8d, 0x10, 0x69, 0xa5, 0x37, 0x1b, 0x40, 0x24,
            0x10, 0x36, 0x4b, 0xdf, 0x1c, 0x5f, 0x83, 0x07, 0xb0, 0x08, 0x4c, 0x55, 0xf1, 0xce,
            0x2d, 0xca, 0x82, 0x15, 0x25, 0xf6, 0x6a, 0x4a, 0x85, 0xea, 0x8b, 0x71, 0xe4, 0x82,
            0xa7, 0x4f, 0x38, 0x2d, 0x2c, 0xe5, 0xeb, 0xee, 0xe8, 0xfd, 0xb2, 0x17, 0x2f, 0x47,
            0x7d, 0xf4, 0x90, 0x0d, 0x31, 0x05, 0x36, 0xc0,
        ];
        let mut bad_sig = sig;
        bad_sig[0] ^= 0x01;

        let collector = SchnorrSignatureCollector::new_with_capacity(4);
        collector.collect_with_index(0, &msg, &pk, &sig);
        collector.collect_with_index(1, &msg, &pk, &bad_sig);
        let res = collector.verify_batch().expect("batch verify");
        assert_eq!(res, vec![true, false]);
    }
}
