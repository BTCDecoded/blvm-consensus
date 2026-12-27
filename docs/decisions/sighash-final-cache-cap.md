# sighash-final-cache-cap

Status: current
Symbols: `DEFAULT_SIGHASH_CACHE_SIZE`; `parse_sighash_cache_size`

## Choice

The per-thread final-sighash cache defaults to 4,096 entries. An override is clamped to `64..=2,097,152`.

## Because

This cache maps the first SHA256 of the preimage to the double-SHA256. A hit saves that second hash. The key is only the first hash, so unlike the midstate cache it is not tied to one transaction. The map is still thread-local. Workers do not take a mutex to read it.

`parse_sighash_cache_size` reads `BLVM_SIGHASH_CACHE_SIZE` and otherwise uses `DEFAULT_SIGHASH_CACHE_SIZE`. The same clamp as the midstate cache applies. A 256,000-entry map per thread is inside the clamp if an operator sets it, and it is not the default. The default stays at 4,096 because a map that large missed L3 and was slower than hashing the 32 bytes again.

## Rejected

Defaulting each worker to 262,144 entries. The hit saves one SHA256 of 32 bytes. A cache that does not fit in L3 loses that saving.

## Falsify

A default other than 4,096, or a parsed size outside `64..=2,097,152` that is kept.

## Anchors

`DEFAULT_SIGHASH_CACHE_SIZE` and `parse_sighash_cache_size` in `src/transaction_hash.rs`.
