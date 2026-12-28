# sighash-midstate-cap

Status: current
Symbols: `DEFAULT_SIGHASH_MIDSTATE_CACHE_SIZE`; `parse_sighash_midstate_cache_size`

## Choice

The per-thread midstate cache defaults to 4,096 entries. An override is clamped to `64..=2,097,152`.

## Because

`SighashCacheKey` includes `tx_id`. A stored midstate can hit only inside that transaction, for example a legacy multisig checking several keys. It cannot hit on the next block. The cache is a thread-local LRU, used when the caller does not pass a shared map, so script-check workers do not share a mutex.

`parse_sighash_midstate_cache_size` reads `BLVM_SIGHASH_MIDSTATE_CACHE_SIZE` and otherwise uses `DEFAULT_SIGHASH_MIDSTATE_CACHE_SIZE`. The clamp rejects both a tiny cache and a multi-million-entry one. The thread-local value is fixed when the thread first touches the cache.

## Rejected

A million-entry cache per worker. Those entries cannot be reused after the transaction, and each worker keeps its own map for the life of the thread.

## Falsify

A default other than 4,096, a parsed size outside `64..=2,097,152` that is kept, or a cache key that no longer includes `tx_id`.

## Anchors

`DEFAULT_SIGHASH_MIDSTATE_CACHE_SIZE`, `parse_sighash_midstate_cache_size`, and `SighashCacheKey` in `src/transaction_hash.rs`.
