//! Script execution cache: skip all script checks for a tx when (witness_hash, flags) is cached.
//!
//! Key = SHA256(witness_hash || flags) where witness_hash = SHA256d(serialize_transaction_with_witness).
//! Hit rate ~0 during IBD (each tx validated once); helps reorgs and mempool revalidation.
//! Enable with BLVM_SCRIPT_EXEC_CACHE=1.

#![cfg(all(feature = "production", feature = "rayon"))]

use crate::serialization::{serialize_transaction, serialize_transaction_with_witness};
use crate::types::Transaction;
use bitcoin_hashes::{Hash as BitcoinHash, HashEngine, sha256d};
use std::sync::OnceLock;

/// Cache capacity (entries). Bounded LRU to limit memory (~64k entries).
const CACHE_CAPACITY: usize = 65536;

static CACHE: OnceLock<std::sync::Mutex<lru::LruCache<[u8; 32], ()>>> = OnceLock::new();

fn cache_requested() -> bool {
    std::env::var("BLVM_SCRIPT_EXEC_CACHE")
        .map(|s| s == "1" || s.eq_ignore_ascii_case("true"))
        .unwrap_or(false)
}

/// `BLVM_SCRIPT_EXEC_CACHE=1` or `true`. Read on every call so tests can set and clear it.
pub(crate) fn enabled() -> bool {
    cache_requested()
}

fn get_cache() -> Option<&'static std::sync::Mutex<lru::LruCache<[u8; 32], ()>>> {
    if !cache_requested() {
        return None;
    }
    Some(CACHE.get_or_init(|| {
        std::sync::Mutex::new(lru::LruCache::new(
            std::num::NonZeroUsize::new(CACHE_CAPACITY).unwrap(),
        ))
    }))
}

/// Compute cache key: SHA256(witness_hash || flags_le) where witness_hash = SHA256d(serialize_tx_with_witness).
#[allow(dead_code)]
pub fn compute_key(
    tx: &Transaction,
    witnesses: &[crate::witness::Witness],
    flags: u32,
) -> [u8; 32] {
    let bytes = serialize_transaction_with_witness(tx, witnesses)
        .unwrap_or_else(|_| serialize_transaction(tx));
    let witness_hash = sha256d::Hash::hash(&bytes);
    let mut hasher = bitcoin_hashes::sha256::Hash::engine();
    hasher.input(&witness_hash);
    hasher.input(&flags.to_le_bytes());
    let result = bitcoin_hashes::sha256::Hash::from_engine(hasher);
    let mut key = [0u8; 32];
    key.copy_from_slice(&result);
    key
}

/// Zero-copy [`compute_key`] operating on [`blvm_primitives::TxRef`].
pub(crate) fn compute_key_ref(tx: blvm_primitives::TxRef<'_>, flags: u32) -> [u8; 32] {
    let witness_hash = tx.wtx_id().unwrap_or_else(|_| tx.tx_id());
    let mut hasher = bitcoin_hashes::sha256::Hash::engine();
    hasher.input(&witness_hash);
    hasher.input(&flags.to_le_bytes());
    let result = bitcoin_hashes::sha256::Hash::from_engine(hasher);
    let mut key = [0u8; 32];
    key.copy_from_slice(&result);
    key
}

/// If cache enabled and hit, return true. Otherwise false.
pub fn contains(key: &[u8; 32]) -> bool {
    if let Some(cache) = get_cache() {
        if let Ok(mut c) = cache.lock() {
            return c.get(key).is_some();
        }
    }
    false
}

/// Insert key into cache (call after block validation passes).
pub fn insert(key: &[u8; 32]) {
    if let Some(cache) = get_cache() {
        if let Ok(mut c) = cache.lock() {
            c.put(*key, ());
        }
    }
}
