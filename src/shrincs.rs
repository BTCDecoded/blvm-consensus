//! SHRINCS hash-based signature verification (Hashcover / `bip-checkshrincs`).
//!
//! Implements `shrincs_verify` and `SignatureSize` matching the SHRINCS draft BIP
//! v0.2.0 (`bitcoin/bips#2407`, commit `7bfbd444c4dd8b3899413509b4c0fec5a5c3a1de`)
//! and the `bitcoin-hashcover/bitcoin` reference implementation (`f546324fd4`).
//!
//! Verification only: no secret-key operations are implemented here.

#[cfg(feature = "spec-lock")]
use blvm_spec_lock::spec_locked;
use sha2::{Digest, Sha256};
use std::collections::{HashSet, VecDeque};
use std::sync::{Mutex, OnceLock};

/// Maximum number of successful SHRINCS verifications retained in the process-wide cache.
const SHRINCS_SIG_CACHE_CAPACITY: usize = 32_768;

struct ShrincsSigCache {
    set: HashSet<[u8; 32]>,
    order: VecDeque<[u8; 32]>,
}

impl ShrincsSigCache {
    fn new() -> Self {
        Self {
            set: HashSet::new(),
            order: VecDeque::new(),
        }
    }

    fn contains(&self, key: &[u8; 32]) -> bool {
        self.set.contains(key)
    }

    fn insert(&mut self, key: [u8; 32]) {
        if self.set.contains(&key) {
            return;
        }
        if self.order.len() >= SHRINCS_SIG_CACHE_CAPACITY
            && let Some(oldest) = self.order.pop_front()
        {
            self.set.remove(&oldest);
        }
        self.set.insert(key);
        self.order.push_back(key);
    }

    #[cfg(any(test, feature = "benchmarking"))]
    fn clear(&mut self) {
        self.set.clear();
        self.order.clear();
    }
}

static SHRINCS_SIG_CACHE: OnceLock<Mutex<ShrincsSigCache>> = OnceLock::new();

fn sig_cache_key(message: &[u8], sig: &[u8], ctx: &[u8], pubkey: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"blvm/shrincs-sigcache/v1");
    h.update((ctx.len() as u64).to_le_bytes());
    h.update(ctx);
    h.update((pubkey.len() as u64).to_le_bytes());
    h.update(pubkey);
    h.update((message.len() as u64).to_le_bytes());
    h.update(message);
    h.update((sig.len() as u64).to_le_bytes());
    h.update(sig);
    let digest = h.finalize();
    let mut out = [0u8; 32];
    out.copy_from_slice(&digest);
    out
}

/// Clear the process-wide SHRINCS verification cache (tests and benchmarks).
#[cfg(any(test, feature = "benchmarking"))]
pub fn clear_sig_cache() {
    if let Some(cache) = SHRINCS_SIG_CACHE.get() {
        cache.lock().unwrap_or_else(|e| e.into_inner()).clear();
    }
}

#[cfg(test)]
pub(crate) fn sig_cache_len() -> usize {
    SHRINCS_SIG_CACHE
        .get()
        .map(|c| c.lock().unwrap_or_else(|e| e.into_inner()).set.len())
        .unwrap_or(0)
}

/// Size of every tree node, seed, and randomizer (bytes).
const N: usize = 16;

/// Size of a SHRINCS public key: `pk_seed || sl_root || sf_root` (48 bytes).
pub const PUBKEY_SIZE: usize = crate::constants::SHRINCS_PUBKEY_SIZE;
/// Smallest stateful SHRINCS signature (548 bytes, leaf depth 1).
pub const STATEFUL_SIGNATURE_SIZE_MIN: usize = 548;
/// Largest stateful SHRINCS signature (4,619 bytes, leaf depth 255).
pub const STATEFUL_SIGNATURE_SIZE_MAX: usize = 4619;
/// Exact size of every stateless SHRINCS signature (5,777 bytes).
pub const STATELESS_SIGNATURE_SIZE: usize = 5777;
/// Largest SHRINCS signature of either kind (5,777 bytes).
pub const SIGNATURE_SIZE_MAX: usize = STATELESS_SIGNATURE_SIZE;
/// Maximum context string length (255 bytes).
pub const CONTEXT_SIZE_MAX: usize = 255;

/// Tapscript context string bound into SHRINCS verification (`bip-checkshrincs`).
pub const TAPSCRIPT_CONTEXT: &[u8] = b"bitcoin/tapscript";
/// BIP342 `key_version` for `OP_CHECKSHRINCS*`.
pub const TAPSCRIPT_KEY_VERSION: u8 = 0x03;

const WOTS_CHAIN_BITS: u32 = 4;
const WOTS_CHAIN_MAX: u32 = (1 << WOTS_CHAIN_BITS) - 1;

// Stateless component (SLH-DSA variant).
const SPHX_LAYER_COUNT: usize = 5;
const SPHX_XMSS_HEIGHT: usize = 9;
const SPHX_FORS_HEIGHT: usize = 13;
const SPHX_FORS_COUNT: usize = 10;
const WOTS_TW_CHAIN_COUNT1: usize = 32;
const WOTS_TW_CHAIN_COUNT2: usize = 3;
const WOTS_TW_CHAIN_COUNT: usize = WOTS_TW_CHAIN_COUNT1 + WOTS_TW_CHAIN_COUNT2;
const WOTS_TW_CHECKSUM_MAX: u32 = (WOTS_TW_CHAIN_COUNT1 as u32) * WOTS_CHAIN_MAX;
const WOTS_TW_CHAINS_SIZE: usize = WOTS_TW_CHAIN_COUNT * N;
const SPHX_XMSS_SIGNATURE_SIZE: usize = WOTS_TW_CHAINS_SIZE + N * SPHX_XMSS_HEIGHT;
const HYPERTREE_SIGNATURE_SIZE: usize = SPHX_LAYER_COUNT * SPHX_XMSS_SIGNATURE_SIZE;
const FORS_DIGEST_SIZE: usize = (SPHX_FORS_COUNT * SPHX_FORS_HEIGHT).div_ceil(8);
const FORS_SIGNATURE_SIZE: usize = N * SPHX_FORS_COUNT * (SPHX_FORS_HEIGHT + 1);
const SPHX_TREE_INDEX_BITS: usize = SPHX_XMSS_HEIGHT * (SPHX_LAYER_COUNT - 1);
const SPHX_DIGEST_TREE_INDEX_SIZE: usize = SPHX_TREE_INDEX_BITS.div_ceil(8);
const SPHX_DIGEST_LEAF_INDEX_SIZE: usize = SPHX_XMSS_HEIGHT.div_ceil(8);
const SPHX_SIGNATURE_SIZE: usize = N + FORS_SIGNATURE_SIZE + HYPERTREE_SIGNATURE_SIZE;

// Stateful component (FXMSS over WOTS+C).
const FXMSS_HEIGHT: usize = 255;
/// Hashcover / SHRINCS draft v0.2.0 leaf-index width.
const FXMSS_INDEX_BITS: usize = 64;
/// bip-tapscript-c2 / BIP363 `19e39029` leaf-index width.
pub const TAPSCRIPT_C2_FXMSS_INDEX_BITS: usize = 32;
const WOTS_C_CHAIN_COUNT: usize = 32;
const WOTS_C_CONSTANT_SUM: u32 = 240;
const WOTS_C_CHAINS_SIZE: usize = WOTS_C_CHAIN_COUNT * N;

const _: () = {
    assert!(1 + SPHX_SIGNATURE_SIZE == STATELESS_SIGNATURE_SIZE);
    assert!(1 + N + 1 + 2 + WOTS_C_CHAINS_SIZE + N == STATEFUL_SIGNATURE_SIZE_MIN);
    assert!(1 + N + 8 + 2 + WOTS_C_CHAINS_SIZE + N * FXMSS_HEIGHT == STATEFUL_SIGNATURE_SIZE_MAX);
    assert!(FORS_DIGEST_SIZE + SPHX_DIGEST_TREE_INDEX_SIZE + SPHX_DIGEST_LEAF_INDEX_SIZE <= 32);
    assert!(SIGNATURE_SIZE_MAX < crate::constants::MAX_SHRINCS_SCRIPT_ELEMENT_SIZE);
};

// ADRS types.
const SL_WOTS_TW_HASH: u8 = 0;
const SL_WOTS_TW_PK: u8 = 1;
const SL_XMSS_TREE: u8 = 2;
const SL_FORS_TREE: u8 = 3;
const SL_FORS_ROOTS: u8 = 4;
const SF_WOTS_C_HASH: u8 = 16;
const SF_WOTS_C_PK: u8 = 17;
const SF_FXMSS_TREE: u8 = 18;
const SF_WOTS_C_GRIND: u8 = 22;

type Node = [u8; N];

const ADRS_SIZE: usize = 22;

#[derive(Clone, Copy)]
struct Adrs {
    height: u8,
    index: u64,
    adrs_type: u8,
    word1: u32,
    word2: u32,
    word3: u32,
}

impl Adrs {
    #[inline]
    fn pack(&self) -> [u8; ADRS_SIZE] {
        let mut out = [0u8; ADRS_SIZE];
        out[0] = self.height;
        out[1..9].copy_from_slice(&self.index.to_be_bytes());
        out[9] = self.adrs_type;
        out[10..14].copy_from_slice(&self.word1.to_be_bytes());
        out[14..18].copy_from_slice(&self.word2.to_be_bytes());
        out[18..22].copy_from_slice(&self.word3.to_be_bytes());
        out
    }
}

/// Tweakable SHA-256 hash functions for one SHRINCS public key (`pk_seed || [0; 48]` midstate).
struct Hasher {
    seeded: Sha256,
}

impl Hasher {
    fn new(pk_seed: &[u8]) -> Self {
        debug_assert_eq!(pk_seed.len(), N);
        let mut seeded = Sha256::new();
        seeded.update(pk_seed);
        seeded.update([0u8; 64 - N]);
        Self { seeded }
    }

    #[inline]
    fn finish(hasher: Sha256) -> Node {
        let digest = hasher.finalize();
        let mut node = [0u8; N];
        node.copy_from_slice(&digest[..N]);
        node
    }

    #[inline]
    fn tweaked(&self, adrs: &Adrs, input: &[u8]) -> Node {
        let mut hasher = self.seeded.clone();
        hasher.update(adrs.pack());
        hasher.update(input);
        Self::finish(hasher)
    }

    #[inline]
    fn chain(&self, adrs: &Adrs, node: &mut Node) {
        *node = self.tweaked(adrs, node);
    }

    #[inline]
    fn parent(&self, adrs: &Adrs, node: &Node, sibling: &[u8], node_is_right: bool) -> Node {
        debug_assert_eq!(sibling.len(), N);
        let mut both = [0u8; 2 * N];
        if node_is_right {
            both[..N].copy_from_slice(sibling);
            both[N..].copy_from_slice(node);
        } else {
            both[..N].copy_from_slice(node);
            both[N..].copy_from_slice(sibling);
        }
        self.tweaked(adrs, &both)
    }

    #[inline]
    fn grind(&self, adrs: &Adrs, digest: &[u8; 32], counter: u16) -> Node {
        let mut hasher = self.seeded.clone();
        let packed = adrs.pack();
        let mut tail = [0u8; 10];
        tail[8..10].copy_from_slice(&counter.to_be_bytes());
        hasher.update(&packed[..10]);
        hasher.update(digest);
        hasher.update(tail);
        Self::finish(hasher)
    }
}

#[inline]
fn nibbles<const COUNT: usize>(x: &[u8]) -> [u8; COUNT] {
    debug_assert!(x.len() * 2 >= COUNT);
    let mut out = [0u8; COUNT];
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = if i % 2 == 0 {
            x[i / 2] >> 4
        } else {
            x[i / 2] & 0x0f
        };
    }
    out
}

#[inline]
fn shift_right(x: u64, shift: usize) -> u64 {
    if shift >= 64 { 0 } else { x >> shift }
}

fn wots_tw_pubkey_from_sig(
    hasher: &Hasher,
    signature: &[u8],
    message: &Node,
    layer: u8,
    tree_address: u64,
    keypair_index: u32,
) -> Node {
    debug_assert_eq!(signature.len(), WOTS_TW_CHAINS_SIZE);
    let mut indexes = [0u8; WOTS_TW_CHAIN_COUNT];
    let msg_indexes = nibbles::<WOTS_TW_CHAIN_COUNT1>(message);
    let mut sum: u32 = 0;
    for i in 0..WOTS_TW_CHAIN_COUNT1 {
        indexes[i] = msg_indexes[i];
        sum += u32::from(msg_indexes[i]);
    }
    let checksum = WOTS_TW_CHECKSUM_MAX - sum;
    for i in 0..WOTS_TW_CHAIN_COUNT2 {
        indexes[WOTS_TW_CHAIN_COUNT - 1 - i] =
            ((checksum >> (WOTS_CHAIN_BITS * i as u32)) & WOTS_CHAIN_MAX) as u8;
    }

    let mut wots_pk = [0u8; WOTS_TW_CHAINS_SIZE];
    for (i, &idx) in indexes.iter().enumerate() {
        let mut node = [0u8; N];
        node.copy_from_slice(&signature[i * N..(i + 1) * N]);
        for j in u32::from(idx)..WOTS_CHAIN_MAX {
            hasher.chain(
                &Adrs {
                    height: layer,
                    index: tree_address,
                    adrs_type: SL_WOTS_TW_HASH,
                    word1: keypair_index,
                    word2: i as u32,
                    word3: j,
                },
                &mut node,
            );
        }
        wots_pk[i * N..(i + 1) * N].copy_from_slice(&node);
    }
    hasher.tweaked(
        &Adrs {
            height: layer,
            index: tree_address,
            adrs_type: SL_WOTS_TW_PK,
            word1: keypair_index,
            word2: 0,
            word3: 0,
        },
        &wots_pk,
    )
}

fn xmss_pubkey_from_sig(
    hasher: &Hasher,
    keypair_index: u32,
    signature: &[u8],
    message: &Node,
    layer: u8,
    tree_address: u64,
) -> Node {
    debug_assert_eq!(signature.len(), SPHX_XMSS_SIGNATURE_SIZE);
    let xmss_auth = &signature[WOTS_TW_CHAINS_SIZE..];
    let mut node = wots_tw_pubkey_from_sig(
        hasher,
        &signature[..WOTS_TW_CHAINS_SIZE],
        message,
        layer,
        tree_address,
        keypair_index,
    );
    for k in 0..SPHX_XMSS_HEIGHT {
        let parent = Adrs {
            height: layer,
            index: tree_address,
            adrs_type: SL_XMSS_TREE,
            word1: 0,
            word2: (k + 1) as u32,
            word3: keypair_index >> (k + 1),
        };
        node = hasher.parent(
            &parent,
            &node,
            &xmss_auth[k * N..(k + 1) * N],
            ((keypair_index >> k) & 1) != 0,
        );
    }
    node
}

fn hypertree_verify(
    hasher: &Hasher,
    mut message: Node,
    signature: &[u8],
    mut tree_index: u64,
    mut leaf_index: u32,
    sl_root: &[u8],
) -> bool {
    debug_assert_eq!(signature.len(), HYPERTREE_SIGNATURE_SIZE);
    for j in 0..SPHX_LAYER_COUNT {
        let layer_sig =
            &signature[j * SPHX_XMSS_SIGNATURE_SIZE..(j + 1) * SPHX_XMSS_SIGNATURE_SIZE];
        message =
            xmss_pubkey_from_sig(hasher, leaf_index, layer_sig, &message, j as u8, tree_index);
        leaf_index = (tree_index & ((1u64 << SPHX_XMSS_HEIGHT) - 1)) as u32;
        tree_index >>= SPHX_XMSS_HEIGHT;
    }
    message.as_slice() == sl_root
}

fn fors_pubkey_from_sig(
    hasher: &Hasher,
    signature: &[u8],
    message_digest: &[u8],
    tree_address: u64,
    keypair_index: u32,
) -> Node {
    debug_assert_eq!(signature.len(), FORS_SIGNATURE_SIZE);
    debug_assert_eq!(message_digest.len(), FORS_DIGEST_SIZE);
    let mut roots = [0u8; SPHX_FORS_COUNT * N];
    let mut byte_pos: usize = 0;
    let mut bits: usize = 0;
    let mut total: u32 = 0;

    for i in 0..SPHX_FORS_COUNT {
        while bits < SPHX_FORS_HEIGHT {
            total = (total << 8) | u32::from(message_digest[byte_pos]);
            byte_pos += 1;
            bits += 8;
        }
        bits -= SPHX_FORS_HEIGHT;
        let index = total >> bits;
        total &= (1u32 << bits) - 1;

        let stride = N * (SPHX_FORS_HEIGHT + 1);
        let tree_sig = &signature[i * stride..(i + 1) * stride];
        let tree_index = ((i as u32) << SPHX_FORS_HEIGHT) + index;
        let mut node = hasher.tweaked(
            &Adrs {
                height: 0,
                index: tree_address,
                adrs_type: SL_FORS_TREE,
                word1: keypair_index,
                word2: 0,
                word3: tree_index,
            },
            &tree_sig[..N],
        );
        for j in 0..SPHX_FORS_HEIGHT {
            let parent = Adrs {
                height: 0,
                index: tree_address,
                adrs_type: SL_FORS_TREE,
                word1: keypair_index,
                word2: (j + 1) as u32,
                word3: tree_index >> (j + 1),
            };
            node = hasher.parent(
                &parent,
                &node,
                &tree_sig[N * (j + 1)..N * (j + 2)],
                ((tree_index >> j) & 1) != 0,
            );
        }
        roots[i * N..(i + 1) * N].copy_from_slice(&node);
    }
    hasher.tweaked(
        &Adrs {
            height: 0,
            index: tree_address,
            adrs_type: SL_FORS_ROOTS,
            word1: keypair_index,
            word2: 0,
            word3: 0,
        },
        &roots,
    )
}

#[inline]
fn write_context(hasher: &mut Sha256, ctx: &[u8]) {
    hasher.update([0u8, ctx.len() as u8]);
    hasher.update(ctx);
}

fn slh_dsa_verify(
    hasher: &Hasher,
    sf_root: &[u8],
    message: &[u8],
    signature: &[u8],
    ctx: &[u8],
    pk_seed: &[u8],
    sl_root: &[u8],
) -> bool {
    if signature.len() != SPHX_SIGNATURE_SIZE {
        return false;
    }
    let r = &signature[..N];
    let fors_signature = &signature[N..N + FORS_SIGNATURE_SIZE];
    let hypertree_signature = &signature[N + FORS_SIGNATURE_SIZE..];

    let mut inner_hasher = Sha256::new();
    inner_hasher.update(r);
    inner_hasher.update(pk_seed);
    inner_hasher.update(sl_root);
    write_context(&mut inner_hasher, ctx);
    inner_hasher.update(sf_root);
    inner_hasher.update(message);
    let inner = inner_hasher.finalize();

    let mut digest_hasher = Sha256::new();
    digest_hasher.update(r);
    digest_hasher.update(pk_seed);
    digest_hasher.update(inner);
    digest_hasher.update([0u8; 4]);
    let digest = digest_hasher.finalize();

    let mut tree_index: u64 = 0;
    for i in 0..SPHX_DIGEST_TREE_INDEX_SIZE {
        tree_index = (tree_index << 8) | u64::from(digest[FORS_DIGEST_SIZE + i]);
    }
    tree_index &= (1u64 << SPHX_TREE_INDEX_BITS) - 1;

    let mut leaf_index: u32 = 0;
    for i in 0..SPHX_DIGEST_LEAF_INDEX_SIZE {
        leaf_index = (leaf_index << 8)
            | u32::from(digest[FORS_DIGEST_SIZE + SPHX_DIGEST_TREE_INDEX_SIZE + i]);
    }
    leaf_index &= (1u32 << SPHX_XMSS_HEIGHT) - 1;

    let fors_pubkey = fors_pubkey_from_sig(
        hasher,
        fors_signature,
        &digest[..FORS_DIGEST_SIZE],
        tree_index,
        leaf_index,
    );
    hypertree_verify(
        hasher,
        fors_pubkey,
        hypertree_signature,
        tree_index,
        leaf_index,
        sl_root,
    )
}

fn wots_c_pubkey_from_sig(
    hasher: &Hasher,
    signature: &[u8],
    message_digest: &[u8; 32],
    node_height: u8,
    node_index: u64,
) -> Option<Node> {
    debug_assert_eq!(signature.len(), 2 + WOTS_C_CHAINS_SIZE);
    let counter = u16::from_be_bytes([signature[0], signature[1]]);
    let hashed = hasher.grind(
        &Adrs {
            height: node_height,
            index: node_index,
            adrs_type: SF_WOTS_C_GRIND,
            word1: 0,
            word2: 0,
            word3: 0,
        },
        message_digest,
        counter,
    );
    let indexes = nibbles::<WOTS_C_CHAIN_COUNT>(&hashed);
    let sum: u32 = indexes.iter().map(|&x| u32::from(x)).sum();
    if sum != WOTS_C_CONSTANT_SUM {
        return None;
    }

    let mut wots_pk = [0u8; WOTS_C_CHAINS_SIZE];
    for (i, &idx) in indexes.iter().enumerate() {
        let mut node = [0u8; N];
        node.copy_from_slice(&signature[2 + i * N..2 + (i + 1) * N]);
        for j in u32::from(idx)..WOTS_CHAIN_MAX {
            hasher.chain(
                &Adrs {
                    height: node_height,
                    index: node_index,
                    adrs_type: SF_WOTS_C_HASH,
                    word1: 0,
                    word2: i as u32,
                    word3: j,
                },
                &mut node,
            );
        }
        wots_pk[i * N..(i + 1) * N].copy_from_slice(&node);
    }
    Some(hasher.tweaked(
        &Adrs {
            height: node_height,
            index: node_index,
            adrs_type: SF_WOTS_C_PK,
            word1: 0,
            word2: 0,
            word3: 0,
        },
        &wots_pk,
    ))
}

fn fxmss_pubkey_from_sig(
    hasher: &Hasher,
    leaf_index: u64,
    leaf_height: u8,
    signature: &[u8],
    message_digest: &[u8; 32],
) -> Option<Node> {
    let leaf_depth = FXMSS_HEIGHT - usize::from(leaf_height);
    debug_assert_eq!(signature.len(), 2 + WOTS_C_CHAINS_SIZE + leaf_depth * N);
    let xmss_auth = &signature[2 + WOTS_C_CHAINS_SIZE..];
    let mut node = wots_c_pubkey_from_sig(
        hasher,
        &signature[..2 + WOTS_C_CHAINS_SIZE],
        message_digest,
        leaf_height,
        leaf_index,
    )?;
    for level in 0..leaf_depth {
        let ancestor_index = shift_right(leaf_index, level);
        let parent = Adrs {
            height: leaf_height + (level as u8) + 1,
            index: ancestor_index >> 1,
            adrs_type: SF_FXMSS_TREE,
            word1: 0,
            word2: 0,
            word3: 0,
        };
        node = hasher.parent(
            &parent,
            &node,
            &xmss_auth[level * N..(level + 1) * N],
            (ancestor_index & 1) != 0,
        );
    }
    Some(node)
}

/// Exact byte length of a well-formed SHRINCS signature with the given first (indicator) byte.
///
/// - `255`: stateless signature (`5,777` bytes)
/// - `0..=254`: stateful signature at depth `D = 255 - indicator` (`548..=4,619` bytes)
#[inline]
#[cfg_attr(feature = "spec-lock", spec_locked("11.6.2", "ShrincsSignatureSize"))]
pub const fn signature_size(indicator: u8) -> usize {
    signature_size_with_index_bits(indicator, FXMSS_INDEX_BITS)
}

/// Signature size for a given FXMSS leaf-index width.
pub const fn signature_size_with_index_bits(indicator: u8, index_bits: usize) -> usize {
    if indicator as usize == FXMSS_HEIGHT {
        return STATELESS_SIGNATURE_SIZE;
    }
    let leaf_depth = FXMSS_HEIGHT - (indicator as usize);
    let min_bits = if leaf_depth < index_bits {
        leaf_depth
    } else {
        index_bits
    };
    let leaf_index_size = min_bits.div_ceil(8);
    1 + N + leaf_index_size + 2 + WOTS_C_CHAINS_SIZE + leaf_depth * N
}

/// Verify a SHRINCS signature (`shrincs_verify` in SHRINCS draft BIP v0.2.0).
///
/// Returns `true` iff the signature is valid. Malformed inputs of any length return `false`.
#[cfg_attr(feature = "spec-lock", spec_locked("11.6.2", "ShrincsVerify"))]
pub fn verify(message: &[u8], sig: &[u8], ctx: &[u8], pubkey: &[u8]) -> bool {
    verify_with_index_bits(message, sig, ctx, pubkey, FXMSS_INDEX_BITS)
}

/// Verify a SHRINCS signature using the bip-tapscript-c2 32-bit FXMSS leaf index.
pub fn verify_tapscript_c2(message: &[u8], sig: &[u8], ctx: &[u8], pubkey: &[u8]) -> bool {
    verify_with_index_bits(message, sig, ctx, pubkey, TAPSCRIPT_C2_FXMSS_INDEX_BITS)
}

fn verify_with_index_bits(
    message: &[u8],
    sig: &[u8],
    ctx: &[u8],
    pubkey: &[u8],
    index_bits: usize,
) -> bool {
    if pubkey.len() != PUBKEY_SIZE {
        return false;
    }
    if ctx.len() > CONTEXT_SIZE_MAX {
        return false;
    }
    if sig.is_empty() {
        return false;
    }
    let pk_seed = &pubkey[..N];
    let sl_root = &pubkey[N..2 * N];
    let sf_root = &pubkey[2 * N..3 * N];
    let hasher = Hasher::new(pk_seed);

    let indicator = sig[0];
    if usize::from(indicator) == FXMSS_HEIGHT {
        return slh_dsa_verify(&hasher, sf_root, message, &sig[1..], ctx, pk_seed, sl_root);
    }

    if sig.len() != signature_size_with_index_bits(indicator, index_bits) {
        return false;
    }
    let r = &sig[1..1 + N];
    let leaf_height = indicator;
    let leaf_depth = FXMSS_HEIGHT - usize::from(leaf_height);
    let leaf_index_size = leaf_depth.min(index_bits).div_ceil(8);
    let mut leaf_index: u64 = 0;
    for i in 0..leaf_index_size {
        leaf_index = (leaf_index << 8) | u64::from(sig[1 + N + i]);
    }
    if leaf_depth < index_bits && leaf_index >= (1u64 << leaf_depth) {
        return false;
    }
    let fxmss_signature = &sig[1 + N + leaf_index_size..];

    let mut leaf = [0u8; 9];
    leaf[0] = leaf_height;
    leaf[1..9].copy_from_slice(&leaf_index.to_be_bytes());

    let mut inner_hasher = Sha256::new();
    inner_hasher.update(r);
    inner_hasher.update(pk_seed);
    inner_hasher.update(sf_root);
    inner_hasher.update(leaf);
    write_context(&mut inner_hasher, ctx);
    inner_hasher.update(sl_root);
    inner_hasher.update(message);
    let inner = inner_hasher.finalize();

    let mut digest_hasher = Sha256::new();
    digest_hasher.update(r);
    digest_hasher.update(pk_seed);
    digest_hasher.update(inner);
    digest_hasher.update(leaf);
    let digest_out = digest_hasher.finalize();
    let mut message_digest = [0u8; 32];
    message_digest.copy_from_slice(&digest_out);

    match fxmss_pubkey_from_sig(
        &hasher,
        leaf_index,
        leaf_height,
        fxmss_signature,
        &message_digest,
    ) {
        Some(root) => root.as_slice() == sf_root,
        None => false,
    }
}

/// Verify a SHRINCS signature, consulting and populating a bounded cache of valid signatures.
///
/// Only successful (`true`) verifications are cached. Invalid or malformed inputs never enter
/// the cache. Consensus semantics are identical to [`verify`].
pub fn verify_cached(message: &[u8], sig: &[u8], ctx: &[u8], pubkey: &[u8]) -> bool {
    if pubkey.len() != PUBKEY_SIZE || ctx.len() > CONTEXT_SIZE_MAX || sig.is_empty() {
        return false;
    }
    let key = sig_cache_key(message, sig, ctx, pubkey);
    let cache = SHRINCS_SIG_CACHE.get_or_init(|| Mutex::new(ShrincsSigCache::new()));
    if cache
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .contains(&key)
    {
        return true;
    }
    let ok = verify(message, sig, ctx, pubkey);
    if ok {
        cache.lock().unwrap_or_else(|e| e.into_inner()).insert(key);
    }
    ok
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signature_size_bounds() {
        assert_eq!(signature_size(255), STATELESS_SIGNATURE_SIZE);
        assert_eq!(signature_size(254), STATEFUL_SIGNATURE_SIZE_MIN);
        assert_eq!(signature_size(0), STATEFUL_SIGNATURE_SIZE_MAX);
        for ind in 0u8..255u8 {
            let sz = signature_size(ind);
            assert!((STATEFUL_SIGNATURE_SIZE_MIN..=STATEFUL_SIGNATURE_SIZE_MAX).contains(&sz));
        }
    }

    #[test]
    fn rejects_malformed_inputs() {
        assert!(!verify(b"msg", &[], TAPSCRIPT_CONTEXT, &[0u8; PUBKEY_SIZE]));
        assert!(!verify(b"msg", &[255u8; 10], TAPSCRIPT_CONTEXT, &[0u8; 47]));
        assert!(!verify(
            b"msg",
            &[255u8; 10],
            &[0u8; 256],
            &[0u8; PUBKEY_SIZE]
        ));
    }

    #[test]
    fn sig_cache_bounded_and_never_caches_invalid() {
        clear_sig_cache();
        assert_eq!(sig_cache_len(), 0);
        assert!(!verify_cached(
            b"msg",
            &[255u8; STATELESS_SIGNATURE_SIZE],
            TAPSCRIPT_CONTEXT,
            &[0u8; PUBKEY_SIZE]
        ));
        assert_eq!(sig_cache_len(), 0);

        let mut cache = ShrincsSigCache::new();
        for i in 0..(SHRINCS_SIG_CACHE_CAPACITY + 16) {
            let mut key = [0u8; 32];
            key[..8].copy_from_slice(&(i as u64).to_le_bytes());
            cache.insert(key);
        }
        assert_eq!(cache.set.len(), SHRINCS_SIG_CACHE_CAPACITY);
        assert_eq!(cache.order.len(), SHRINCS_SIG_CACHE_CAPACITY);
        let evicted = [0u8; 32];
        assert!(!cache.contains(&evicted));
    }
}
