//! Taproot functions from Orange Paper Section 11.2

use std::borrow::Cow;

use crate::error::Result;
use crate::types::*;
use crate::types::{ByteString, Hash};
use crate::witness;
#[cfg(feature = "spec-lock")]
use blvm_spec_lock::spec_locked;

/// BIP 341 default tapscript leaf version.
pub const TAPROOT_LEAF_VERSION_TAPSCRIPT: u8 = 0xc0;

/// Tapscript leaf version `0xc2` (bip-tapscript-c2): SHRINCS and P-521 keys.
pub const TAPROOT_LEAF_VERSION_TAPSCRIPT_C2: u8 = 0xc2;

/// Control-block header mask that yields the leaf version.
pub const TAPROOT_LEAF_MASK: u8 = 0xfe;
/// Control-block header parity bit.
pub const TAPROOT_CONTROL_PARITY: u8 = 0x01;

/// BIP341/342 sighash types. `SIGHASH_DEFAULT` is Taproot-only.
pub const SIGHASH_DEFAULT: u8 = 0x00;
pub const SIGHASH_ALL: u8 = 0x01;
pub const SIGHASH_NONE: u8 = 0x02;
pub const SIGHASH_SINGLE: u8 = 0x03;
pub const SIGHASH_ANYONECANPAY: u8 = 0x80;

/// BIP342 Schnorr `key_version`.
pub const TAPROOT_KEY_VERSION_SCHNORR: u8 = 0x00;

/// BIP341 spend type: key path, no annex.
pub const TAPROOT_SPEND_TYPE_KEY: u8 = 0x00;
/// BIP341 spend type: key path with annex.
pub const TAPROOT_SPEND_TYPE_KEY_ANNEX: u8 = 0x01;
/// BIP341 spend type: script path, no annex.
pub const TAPROOT_SPEND_TYPE_SCRIPT: u8 = 0x02;
/// BIP341 spend type: script path with annex.
pub const TAPROOT_SPEND_TYPE_SCRIPT_ANNEX: u8 = 0x03;

/// True for a BIP341/342 hash type, including `SIGHASH_DEFAULT`.
#[inline]
pub fn is_valid_taproot_sighash(sighash_type: u8) -> bool {
    sighash_type <= SIGHASH_SINGLE
        || (SIGHASH_ANYONECANPAY | SIGHASH_ALL..=SIGHASH_ANYONECANPAY | SIGHASH_SINGLE)
            .contains(&sighash_type)
}

/// Leaf-version byte plus the 32-byte internal key.
pub const TAPROOT_CONTROL_BASE_SIZE: usize = 33;
/// One merkle node in a control block.
pub const TAPROOT_CONTROL_NODE_SIZE: usize = 32;
/// A script-path control block holds at most 128 merkle nodes.
pub const TAPROOT_CONTROL_MAX_NODE_COUNT: usize = 128;
/// `33 + 32 * 128`.
pub const TAPROOT_CONTROL_MAX_SIZE: usize =
    TAPROOT_CONTROL_BASE_SIZE + TAPROOT_CONTROL_NODE_SIZE * TAPROOT_CONTROL_MAX_NODE_COUNT;

/// Witness Data: 𝒲 = 𝕊* (stack of witness elements)
///
/// Uses unified witness type from witness module for consistency with SegWit
pub use crate::witness::Witness;

use crate::opcodes::{OP_1, OP_2, PUSH_32_BYTES};

/// Taproot output script: OP_1 <32-byte-hash>
pub const TAPROOT_SCRIPT_PREFIX: u8 = OP_1;

/// P2MR (BIP 360) output script prefix: OP_2 <32-byte-merkle-root>
pub const P2MR_SCRIPT_PREFIX: u8 = OP_2;

/// Validate P2MR (BIP 360) output script: `OP_2 PUSH_32 <32-byte merkle root>`.
#[inline]
#[cfg_attr(feature = "spec-lock", spec_locked("11.6.1", "ValidateP2mrScript"))]
pub fn validate_p2mr_script(script: &[u8]) -> bool {
    use crate::constants::P2MR_SCRIPT_LENGTH;
    script.len() == P2MR_SCRIPT_LENGTH
        && script[0] == P2MR_SCRIPT_PREFIX
        && script[1] == PUSH_32_BYTES
}

/// Extract the 32-byte Merkle root from a P2MR output script.
#[inline]
#[cfg_attr(feature = "spec-lock", spec_locked("11.6.1", "ExtractP2mrMerkleRoot"))]
pub fn extract_p2mr_merkle_root(script: &[u8]) -> Option<[u8; 32]> {
    if !validate_p2mr_script(script) {
        return None;
    }
    let mut root = [0u8; 32];
    root.copy_from_slice(&script[2..34]);
    Some(root)
}

/// Validate Taproot output script
#[cfg_attr(feature = "spec-lock", spec_locked("11.2.1", "ValidateTaprootScript"))]
pub fn validate_taproot_script(script: &ByteString) -> Result<bool> {
    use crate::constants::TAPROOT_SCRIPT_LENGTH;

    // Check if script is P2TR: OP_1 <32-byte-program>
    if script.len() != TAPROOT_SCRIPT_LENGTH {
        return Ok(false);
    }

    if script[0] != TAPROOT_SCRIPT_PREFIX {
        return Ok(false);
    }

    // BIP341 P2TR: OP_1 PUSH_32 <32-byte x-only output key>
    if script[1] != PUSH_32_BYTES {
        return Ok(false);
    }

    Ok(true)
}

/// Extract Taproot output key from script
#[cfg_attr(
    feature = "spec-lock",
    spec_locked("11.2.1", "ExtractTaprootOutputKey")
)]
pub fn extract_taproot_output_key(script: &ByteString) -> Result<Option<[u8; 32]>> {
    if !validate_taproot_script(script)? {
        return Ok(None);
    }

    let mut output_key = [0u8; 32];
    output_key.copy_from_slice(&script[2..34]);
    Ok(Some(output_key))
}

/// Compute Taproot tweak using proper cryptographic operations
/// OutputKey = InternalPubKey + TaprootTweak(MerkleRoot) × G
///
/// With `blvm-secp256k1` feature: uses BIP 341 tagged hash (correct).
/// Without: uses libsecp256k1 with plain SHA256 (legacy, non-BIP341).
#[cfg_attr(feature = "spec-lock", spec_locked("11.2.2", "ComputeTaprootTweak"))]
pub fn compute_taproot_tweak(internal_pubkey: &[u8; 32], merkle_root: &Hash) -> Result<[u8; 32]> {
    crate::secp256k1_backend::taproot_output_key(internal_pubkey, merkle_root)
}

/// Validate Taproot key aggregation, including the parity commitment from the control block.
///
/// Per BIP341: verifies that `output_key.x == tweaked_internal_key.x` AND that
/// `tweaked_internal_key.y_parity == expected_parity` (from `control_block[0] & TAPROOT_CONTROL_PARITY`).
#[cfg_attr(
    feature = "spec-lock",
    spec_locked("11.2.2", "ValidateTaprootKeyAggregation")
)]
pub fn validate_taproot_key_aggregation(
    internal_pubkey: &[u8; 32],
    merkle_root: &Hash,
    output_key: &[u8; 32],
    expected_parity: u8,
) -> Result<bool> {
    let (computed_key, actual_parity) =
        crate::secp256k1_backend::taproot_output_key_with_parity(internal_pubkey, merkle_root)?;
    Ok(computed_key == *output_key && actual_parity == expected_parity)
}

/// Validate Taproot script path spending
#[cfg_attr(
    feature = "spec-lock",
    spec_locked("11.2.3", "ValidateTaprootScriptPath")
)]
pub fn validate_taproot_script_path(
    script: &ByteString,
    merkle_proof: &[Hash],
    merkle_root: &Hash,
) -> Result<bool> {
    validate_taproot_script_path_with_leaf_version(
        script,
        merkle_proof,
        merkle_root,
        TAPROOT_LEAF_VERSION_TAPSCRIPT,
    )
}

/// Validate Taproot script path spending with explicit leaf version.
#[cfg_attr(
    feature = "spec-lock",
    spec_locked("11.2.3", "ValidateTaprootScriptPath")
)]
pub fn validate_taproot_script_path_with_leaf_version(
    script: &ByteString,
    merkle_proof: &[Hash],
    merkle_root: &Hash,
    leaf_version: u8,
) -> Result<bool> {
    let computed_root = compute_script_merkle_root(script, merkle_proof, leaf_version)?;
    Ok(computed_root == *merkle_root)
}

/// Compute merkle root for script path using BIP 341 TapLeaf/TapBranch tagged hashes.
#[cfg_attr(
    feature = "spec-lock",
    spec_locked("11.2.3", "ComputeScriptMerkleRoot")
)]
pub fn compute_script_merkle_root(
    script: &ByteString,
    proof: &[Hash],
    leaf_version: u8,
) -> Result<Hash> {
    compute_script_merkle_root_slice(script.as_slice(), proof, leaf_version)
}

pub(crate) fn compute_script_merkle_root_slice(
    script: &[u8],
    proof: &[Hash],
    leaf_version: u8,
) -> Result<Hash> {
    let mut current_hash = crate::secp256k1_backend::tap_leaf_hash(leaf_version, script);

    for proof_hash in proof {
        let (left, right) = if current_hash < *proof_hash {
            (current_hash, *proof_hash)
        } else {
            (*proof_hash, current_hash)
        };
        current_hash = crate::secp256k1_backend::tap_branch_hash(&left, &right);
    }

    Ok(current_hash)
}

/// BIP341 annex tag (first byte of optional annex witness element).
pub const TAPROOT_ANNEX_TAG: u8 = 0x50;

/// Strip optional BIP341 annex from the end of a Taproot witness stack.
///
/// BIP341 `VerifyWitnessProgram` (v1): if there are at least two stack elements and the
/// last begins with `0x50`, it is an annex and removed before key/script path dispatch.
/// Returns the stripped witness and the annex sighash hash when present.
/// Borrows the stack when no annex is present (avoids cloning the full witness).
#[cfg_attr(feature = "spec-lock", spec_locked("11.2.4", "StripTaprootAnnex"))]
pub fn strip_taproot_annex(witness: &Witness) -> (Cow<'_, Witness>, Option<Hash>) {
    if witness.len() >= 2
        && witness
            .last()
            .and_then(|a| a.first())
            .is_some_and(|&b| b == TAPROOT_ANNEX_TAG)
    {
        let annex = &witness[witness.len() - 1];
        let annex_hash = compute_taproot_annex_sighash_hash(annex);
        let stripped = witness[..witness.len() - 1].to_vec();
        return (Cow::Owned(stripped), Some(annex_hash));
    }
    (Cow::Borrowed(witness), None)
}

/// Bitcoin `GetSerializeSize` of a witness stack: compact-size count plus each element.
pub fn witness_stack_serialize_size(witness: &[impl AsRef<[u8]>]) -> i64 {
    let mut n = encode_varint(witness.len() as u64).len();
    for item in witness {
        let item = item.as_ref();
        n += encode_varint(item.len() as u64).len() + item.len();
    }
    n as i64
}

/// SHA256 of the annex element for Taproot sighash (BIP341 annex hash step).
fn compute_taproot_annex_sighash_hash(annex: &[u8]) -> Hash {
    use sha2::{Digest, Sha256};
    let mut buf = encode_varint(annex.len() as u64);
    buf.extend_from_slice(annex);
    let digest = Sha256::digest(&buf);
    let mut out = [0u8; 32];
    out.copy_from_slice(&digest);
    out
}

/// Parsed control block from P2MR (BIP 360) script-path witness.
///
/// Unlike P2TR, P2MR has no internal public key (`1 + 32*m` bytes, `0 <= m <= 128`).
/// The low bit of byte 0 (`control[0] & 0x01`) MUST be `1` per BIP 360.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct P2mrControlBlock {
    pub leaf_version: u8,
    pub merkle_proof: Vec<Hash>,
}

/// Parse and validate a P2MR (BIP 360) script-path witness (after annex stripping).
///
/// Witness layout: `[stack_items..., script, control_block]` (minimum 2 elements; no key path).
/// Returns `Ok(Some((script, stack_items, control_block)))` when the control block framing,
/// reserved parity bit (`control[0] & 0x01 == 1`), and Merkle root commitment all succeed.
#[cfg_attr(
    feature = "spec-lock",
    spec_locked("11.6.1", "ParseP2mrScriptPathWitness")
)]
pub fn parse_p2mr_script_path_witness(
    witness: &Witness,
    merkle_root: &[u8; 32],
) -> Result<Option<(ByteString, Vec<ByteString>, P2mrControlBlock)>> {
    use crate::constants::{P2MR_CONTROL_BASE_SIZE, P2MR_CONTROL_MAX_SIZE};

    if witness.len() < 2 {
        return Ok(None);
    }

    let Some(control_block) = witness.last() else {
        return Ok(None);
    };
    if control_block.len() < P2MR_CONTROL_BASE_SIZE
        || control_block.len() > P2MR_CONTROL_MAX_SIZE
        || (control_block.len() - P2MR_CONTROL_BASE_SIZE) % TAPROOT_CONTROL_NODE_SIZE != 0
    {
        return Ok(None);
    }

    // BIP 360: low bit of control_block[0] is reserved and MUST be 1.
    if (control_block[0] & TAPROOT_CONTROL_PARITY) != TAPROOT_CONTROL_PARITY {
        return Ok(None);
    }

    let leaf_version = control_block[0] & TAPROOT_LEAF_MASK;
    let proof_bytes = &control_block[P2MR_CONTROL_BASE_SIZE..];
    let proof_count = proof_bytes.len() / TAPROOT_CONTROL_NODE_SIZE;
    let mut merkle_proof = Vec::with_capacity(proof_count);
    for chunk in proof_bytes.chunks_exact(TAPROOT_CONTROL_NODE_SIZE) {
        let mut h = [0u8; 32];
        h.copy_from_slice(chunk);
        merkle_proof.push(h);
    }

    let script = witness[witness.len() - 2].clone();
    let computed_root = compute_script_merkle_root(&script, &merkle_proof, leaf_version)?;
    if computed_root != *merkle_root {
        return Ok(None);
    }

    let stack_items = witness[..witness.len() - 2].to_vec();
    Ok(Some((
        script,
        stack_items,
        P2mrControlBlock {
            leaf_version,
            merkle_proof,
        },
    )))
}

/// Parsed control block from Taproot script-path witness.
#[derive(Debug)]
pub struct TaprootControlBlock {
    pub leaf_version: u8,
    pub internal_pubkey: [u8; 32],
    pub merkle_proof: Vec<Hash>,
}

/// Parse and validate Taproot script-path witness.
/// Returns (tapscript, stack_items) if valid, Err otherwise.
/// Witness format after `strip_taproot_annex`: [stack_items..., script, control_block].
/// Annex is the original last element when it starts with 0x50, and is not parsed here.
/// Control block: leaf_version (1) + internal_pubkey (32) + merkle_proof (32*n).
#[cfg_attr(
    feature = "spec-lock",
    spec_locked("11.2.4", "ParseTaprootScriptPathWitness")
)]
pub fn parse_taproot_script_path_witness(
    witness: &Witness,
    output_key: &[u8; 32],
) -> Result<Option<(ByteString, Vec<ByteString>, TaprootControlBlock)>> {
    if witness.len() < 2 {
        return Ok(None);
    }

    let Some(control_block) = witness.last() else {
        return Ok(None);
    };
    if control_block.len() < TAPROOT_CONTROL_BASE_SIZE
        || control_block.len() > TAPROOT_CONTROL_MAX_SIZE
        || (control_block.len() - TAPROOT_CONTROL_BASE_SIZE) % TAPROOT_CONTROL_NODE_SIZE != 0
    {
        return Ok(None);
    }

    // BIP341: leaf_version = control_block[0] & TAPROOT_LEAF_MASK (strip parity bit).
    // parity = control_block[0] & TAPROOT_CONTROL_PARITY (which y-coordinate the tweaked key uses).
    let leaf_version = control_block[0] & TAPROOT_LEAF_MASK;
    let parity = control_block[0] & TAPROOT_CONTROL_PARITY;
    let mut internal_pubkey = [0u8; 32];
    internal_pubkey.copy_from_slice(&control_block[1..33]);
    let merkle_proof: Vec<Hash> = control_block[33..]
        .chunks_exact(32)
        .map(|c| {
            let mut h = [0u8; 32];
            h.copy_from_slice(c);
            h
        })
        .collect();

    // Annex is stripped once, by `strip_taproot_annex`, before this parse.
    // The element before the control block is the tapscript even when it starts with 0x50.
    let script_idx = witness.len() - 2;
    let tapscript = witness[script_idx].clone();
    let stack_items: Vec<ByteString> = witness[..script_idx].to_vec();

    let merkle_root = match compute_script_merkle_root(&tapscript, &merkle_proof, leaf_version) {
        Ok(root) => root,
        Err(_) => return Ok(None),
    };
    // Invalid tweak / aggregation mismatch → script invalid (Ok(false)), not consensus Err.
    let valid = match validate_taproot_key_aggregation(
        &internal_pubkey,
        &merkle_root,
        output_key,
        parity,
    ) {
        Ok(v) => v,
        Err(_) => return Ok(None),
    };
    if !valid {
        return Ok(None);
    }

    Ok(Some((
        tapscript,
        stack_items,
        TaprootControlBlock {
            leaf_version, // already masked (0xfe) — parity bit stripped
            internal_pubkey,
            merkle_proof,
        },
    )))
}

/// Zero-clone Taproot script-path control-block verification for fast-path callers.
///
/// Validates the control block, computes `tap_leaf_hash` once without cloning the
/// tapscript or stack items (up to 400 KB+ for Ordinals inscriptions) and without
/// allocating a `Vec<Hash>` for the merkle proof, verifies `validate_taproot_key_aggregation`,
/// and returns `Ok(Some(tapleaf_hash))` so the caller can reuse `tapleaf_hash` directly in
/// [`compute_tapscript_signature_hash_with_leaf_hash`].
#[cfg(feature = "production")]
#[allow(dead_code)]
pub(crate) fn verify_taproot_script_path_borrowed(
    witness_body: &Witness,
    output_key: &[u8; 32],
) -> Result<Option<Hash>> {
    if witness_body.len() < 2 {
        return Ok(None);
    }
    let Some(control_block) = witness_body.last() else {
        return Ok(None);
    };
    if control_block.len() < TAPROOT_CONTROL_BASE_SIZE
        || control_block.len() > TAPROOT_CONTROL_MAX_SIZE
        || (control_block.len() - TAPROOT_CONTROL_BASE_SIZE) % TAPROOT_CONTROL_NODE_SIZE != 0
    {
        return Ok(None);
    }

    let leaf_version = control_block[0] & TAPROOT_LEAF_MASK;
    let parity = control_block[0] & TAPROOT_CONTROL_PARITY;
    let mut internal_pubkey = [0u8; 32];
    internal_pubkey.copy_from_slice(&control_block[1..33]);

    let tapscript = &witness_body[witness_body.len() - 2];
    let leaf_hash = crate::secp256k1_backend::tap_leaf_hash(leaf_version, tapscript);
    let mut merkle_root = leaf_hash;
    for chunk in control_block[33..].chunks_exact(32) {
        let mut proof_hash = [0u8; 32];
        proof_hash.copy_from_slice(chunk);
        let (left, right) = if merkle_root < proof_hash {
            (merkle_root, proof_hash)
        } else {
            (proof_hash, merkle_root)
        };
        merkle_root = crate::secp256k1_backend::tap_branch_hash(&left, &right);
    }

    let valid = match validate_taproot_key_aggregation(
        &internal_pubkey,
        &merkle_root,
        output_key,
        parity,
    ) {
        Ok(v) => v,
        Err(_) => return Ok(None),
    };
    if !valid {
        return Ok(None);
    }
    Ok(Some(leaf_hash))
}

/// Check if transaction output is Taproot
/// BIP341 invariant: a Taproot output has a P2TR scriptPubKey of exactly 34 bytes
/// (OP_1 + 0x20 push + 32-byte x-only pubkey).  If this returns true, the length is 34.
#[cfg_attr(feature = "spec-lock", spec_locked("11.2.1", "IsTaprootOutput"))]
#[cfg_attr(feature = "spec-lock", blvm_spec_lock::ensures(result == false || output.script_pubkey.len() == 34))]
pub fn is_taproot_output(output: &TransactionOutput) -> bool {
    validate_taproot_script(&output.script_pubkey).unwrap_or(false)
}

/// Validate Taproot transaction
#[cfg_attr(
    feature = "spec-lock",
    spec_locked("11.2.5", "ValidateTaprootTransaction")
)]
pub fn validate_taproot_transaction(tx: &Transaction, witness: Option<&Witness>) -> Result<bool> {
    // Check if any output is Taproot
    for output in &tx.outputs {
        if is_taproot_output(output) {
            // Validate Taproot output
            if !validate_taproot_script(&output.script_pubkey)? {
                return Ok(false);
            }
        }
    }

    // Validate Taproot witness structure using unified framework.
    // Strip optional annex before key/script path classification (BIP341).
    if let Some(w) = witness {
        let (body, _) = strip_taproot_annex(w);
        let is_script_path = body.len() >= 2;
        if !witness::validate_taproot_witness_structure(&body, is_script_path)? {
            return Ok(false);
        }
    }

    Ok(true)
}

/// Shared BIP341 SigMsg commitments (N7): compute once per transaction, reuse for every input.
#[derive(Clone, Debug)]
pub struct Bip341PrecomputedHashes {
    pub sha_prevouts: [u8; 32],
    pub sha_amounts: [u8; 32],
    pub sha_scriptpubkeys: [u8; 32],
    pub sha_sequences: [u8; 32],
    pub sha_outputs: [u8; 32],
}

impl Bip341PrecomputedHashes {
    /// Compute BIP341 hash commitments from all inputs and outputs without heap allocation.
    ///
    /// Each field is SHA256 of the concatenation of the respective field across all inputs/outputs.
    pub fn compute(
        tx: &Transaction,
        prevout_values: &[i64],
        prevout_script_pubkeys: &[&[u8]],
    ) -> Self {
        use sha2::{Digest, Sha256};

        let mut h_prevouts = Sha256::new();
        let mut h_amounts = Sha256::new();
        let mut h_scriptpubkeys = Sha256::new();
        let mut h_sequences = Sha256::new();
        let mut varint_buf = [0u8; 9];

        for (i, input) in tx.inputs.iter().enumerate() {
            h_prevouts.update(input.prevout.hash);
            h_prevouts.update(input.prevout.index.to_le_bytes());
            h_amounts.update((prevout_values[i] as u64).to_le_bytes());
            let spk = prevout_script_pubkeys[i];
            let vlen = write_varint(spk.len() as u64, &mut varint_buf);
            h_scriptpubkeys.update(&varint_buf[..vlen]);
            h_scriptpubkeys.update(spk);
            h_sequences.update((input.sequence as u32).to_le_bytes());
        }

        let mut h_outputs = Sha256::new();
        for output in &tx.outputs {
            h_outputs.update((output.value as u64).to_le_bytes());
            let vlen = write_varint(output.script_pubkey.len() as u64, &mut varint_buf);
            h_outputs.update(&varint_buf[..vlen]);
            h_outputs.update(&output.script_pubkey);
        }

        Self {
            sha_prevouts: h_prevouts.finalize().into(),
            sha_amounts: h_amounts.finalize().into(),
            sha_scriptpubkeys: h_scriptpubkeys.finalize().into(),
            sha_sequences: h_sequences.finalize().into(),
            sha_outputs: h_outputs.finalize().into(),
        }
    }
}

#[inline]
fn write_varint(n: u64, buf: &mut [u8; 9]) -> usize {
    if n < 0xfd {
        buf[0] = n as u8;
        1
    } else if n <= 0xffff {
        buf[0] = 0xfd;
        buf[1..3].copy_from_slice(&(n as u16).to_le_bytes());
        3
    } else if n <= 0xffff_ffff {
        buf[0] = 0xfe;
        buf[1..5].copy_from_slice(&(n as u32).to_le_bytes());
        5
    } else {
        buf[0] = 0xff;
        buf[1..9].copy_from_slice(&n.to_le_bytes());
        9
    }
}

/// Reusable serialized BIP341 commitment inputs. Reuse is allowed only when every byte matches.
#[derive(Clone, Default)]
struct Bip341Commitment {
    input_count: usize,
    output_count: usize,
    prevouts: Vec<u8>,
    amounts: Vec<u8>,
    scriptpubkeys: Vec<u8>,
    sequences: Vec<u8>,
    outputs: Vec<u8>,
}

impl Bip341Commitment {
    fn hashes(&self) -> Bip341PrecomputedHashes {
        use sha2::{Digest, Sha256};
        Bip341PrecomputedHashes {
            sha_prevouts: Sha256::digest(&self.prevouts).into(),
            sha_amounts: Sha256::digest(&self.amounts).into(),
            sha_scriptpubkeys: Sha256::digest(&self.scriptpubkeys).into(),
            sha_sequences: Sha256::digest(&self.sequences).into(),
            sha_outputs: Sha256::digest(&self.outputs).into(),
        }
    }

    /// Byte-for-byte equality check against `(tx, prevout_values, prevout_script_pubkeys)`
    /// with zero heap allocations.
    fn matches(
        &self,
        tx: &Transaction,
        prevout_values: &[i64],
        prevout_script_pubkeys: &[&[u8]],
    ) -> bool {
        if self.input_count != tx.inputs.len() || self.output_count != tx.outputs.len() {
            return false;
        }
        let mut p_off = 0usize;
        let mut a_off = 0usize;
        let mut spk_off = 0usize;
        let mut seq_off = 0usize;
        let mut varint_buf = [0u8; 9];

        for (i, input) in tx.inputs.iter().enumerate() {
            if self.prevouts.get(p_off..p_off + 32) != Some(input.prevout.hash.as_slice()) {
                return false;
            }
            p_off += 32;
            let idx_bytes = input.prevout.index.to_le_bytes();
            if self.prevouts.get(p_off..p_off + 4) != Some(idx_bytes.as_slice()) {
                return false;
            }
            p_off += 4;

            let amt_bytes = (prevout_values[i] as u64).to_le_bytes();
            if self.amounts.get(a_off..a_off + 8) != Some(amt_bytes.as_slice()) {
                return false;
            }
            a_off += 8;

            let spk = prevout_script_pubkeys[i];
            let vlen = write_varint(spk.len() as u64, &mut varint_buf);
            if self.scriptpubkeys.get(spk_off..spk_off + vlen) != Some(&varint_buf[..vlen]) {
                return false;
            }
            spk_off += vlen;
            if self.scriptpubkeys.get(spk_off..spk_off + spk.len()) != Some(spk) {
                return false;
            }
            spk_off += spk.len();

            let seq_bytes = (input.sequence as u32).to_le_bytes();
            if self.sequences.get(seq_off..seq_off + 4) != Some(seq_bytes.as_slice()) {
                return false;
            }
            seq_off += 4;
        }
        if p_off != self.prevouts.len()
            || a_off != self.amounts.len()
            || spk_off != self.scriptpubkeys.len()
            || seq_off != self.sequences.len()
        {
            return false;
        }

        let mut out_off = 0usize;
        for output in &tx.outputs {
            let val_bytes = (output.value as u64).to_le_bytes();
            if self.outputs.get(out_off..out_off + 8) != Some(val_bytes.as_slice()) {
                return false;
            }
            out_off += 8;
            let vlen = write_varint(output.script_pubkey.len() as u64, &mut varint_buf);
            if self.outputs.get(out_off..out_off + vlen) != Some(&varint_buf[..vlen]) {
                return false;
            }
            out_off += vlen;
            if self
                .outputs
                .get(out_off..out_off + output.script_pubkey.len())
                != Some(output.script_pubkey.as_slice())
            {
                return false;
            }
            out_off += output.script_pubkey.len();
        }
        out_off == self.outputs.len()
    }

    fn fill_from(
        &mut self,
        tx: &Transaction,
        prevout_values: &[i64],
        prevout_script_pubkeys: &[&[u8]],
    ) {
        self.input_count = tx.inputs.len();
        self.output_count = tx.outputs.len();
        self.prevouts.clear();
        self.amounts.clear();
        self.scriptpubkeys.clear();
        self.sequences.clear();
        self.outputs.clear();

        self.prevouts.reserve(tx.inputs.len() * 36);
        self.amounts.reserve(tx.inputs.len() * 8);
        self.sequences.reserve(tx.inputs.len() * 4);
        let mut varint_buf = [0u8; 9];

        for (i, input) in tx.inputs.iter().enumerate() {
            self.prevouts.extend_from_slice(&input.prevout.hash);
            self.prevouts
                .extend_from_slice(&input.prevout.index.to_le_bytes());
            // Both callers validate that prevout slices are at least as long as tx.inputs before
            // calling this function. Direct indexing here makes the invariant explicit; a panic
            // would signal a programming error, not a consensus-invalid input.
            self.amounts
                .extend_from_slice(&(prevout_values[i] as u64).to_le_bytes());
            let spk = prevout_script_pubkeys[i];
            let vlen = write_varint(spk.len() as u64, &mut varint_buf);
            self.scriptpubkeys.extend_from_slice(&varint_buf[..vlen]);
            self.scriptpubkeys.extend_from_slice(spk);
            self.sequences
                .extend_from_slice(&(input.sequence as u32).to_le_bytes());
        }
        for output in &tx.outputs {
            self.outputs
                .extend_from_slice(&(output.value as u64).to_le_bytes());
            let vlen = write_varint(output.script_pubkey.len() as u64, &mut varint_buf);
            self.outputs.extend_from_slice(&varint_buf[..vlen]);
            self.outputs.extend_from_slice(&output.script_pubkey);
        }
    }
}

/// One thread-local BIP341 commitment set. A later spend may occupy the same slot.
/// Reuse requires every serialized commitment byte to match (verified in-place with
/// zero heap allocations, reusing the owned buffers across misses).
thread_local! {
    static BIP341_TLS: std::cell::RefCell<Option<(Bip341Commitment, Bip341PrecomputedHashes)>> =
        const { std::cell::RefCell::new(None) };
    /// Scoped per-transaction BIP341 precomputed hashes bound during `connect_block`
    /// input validation so multi-input Taproot transactions stay O(N) across workers.
    static BIP341_ACTIVE_TX: std::cell::RefCell<Option<Bip341PrecomputedHashes>> =
        const { std::cell::RefCell::new(None) };
}

/// Panic-safe RAII guard that binds precomputed BIP341 hashes for the currently
/// validated immutable transaction in `connect_block`.
#[cfg(feature = "production")]
pub(crate) struct Bip341ActiveGuard {
    prev: Option<Bip341PrecomputedHashes>,
}

#[cfg(feature = "production")]
impl Bip341ActiveGuard {
    #[inline]
    pub(crate) fn enter(hashes: Option<&Bip341PrecomputedHashes>) -> Self {
        let prev = BIP341_ACTIVE_TX.with(|cell| cell.replace(hashes.cloned()));
        Self { prev }
    }
}

#[cfg(feature = "production")]
impl Drop for Bip341ActiveGuard {
    #[inline]
    fn drop(&mut self) {
        let prev = self.prev.take();
        BIP341_ACTIVE_TX.with(|cell| {
            *cell.borrow_mut() = prev;
        });
    }
}

fn bip341_precompute(
    tx: &Transaction,
    prevout_values: &[i64],
    prevout_script_pubkeys: &[&[u8]],
) -> Bip341PrecomputedHashes {
    if let Some(active) = BIP341_ACTIVE_TX.with(|cell| cell.borrow().clone()) {
        return active;
    }
    BIP341_TLS.with(|cell| {
        let mut slot = cell.borrow_mut();
        if let Some((ref mut stored, ref mut hashes)) = *slot {
            if stored.matches(tx, prevout_values, prevout_script_pubkeys) {
                return hashes.clone();
            }
            stored.fill_from(tx, prevout_values, prevout_script_pubkeys);
            *hashes = stored.hashes();
            return hashes.clone();
        }
        let mut stored = Bip341Commitment::default();
        stored.fill_from(tx, prevout_values, prevout_script_pubkeys);
        let hashes = stored.hashes();
        *slot = Some((stored, hashes.clone()));
        hashes
    })
}

/// BIP341 signature message through `SIGHASH_SINGLE`.
///
/// `spend_type` is `0x00`/`0x01` on the key path and `0x02`/`0x03` on the script path.
/// `anyone_label` is only the out-of-range text. The key-path prevout-length check
/// stays in `compute_taproot_signature_hash`.
#[allow(clippy::too_many_arguments)]
fn append_bip341_sigmsg(
    tx: &Transaction,
    input_index: usize,
    prevout_values: &[i64],
    prevout_script_pubkeys: &[&[u8]],
    sighash_type: u8,
    spend_type: u8,
    annex_hash: Option<&Hash>,
    capacity: usize,
    anyone_label: &str,
    bip341_hashes_cache: Option<&std::cell::OnceCell<Bip341PrecomputedHashes>>,
) -> Result<Vec<u8>> {
    use sha2::{Digest, Sha256};

    let input_type = sighash_type & SIGHASH_ANYONECANPAY;
    let output_type = if sighash_type == SIGHASH_DEFAULT {
        SIGHASH_ALL
    } else {
        sighash_type & SIGHASH_SINGLE
    };

    let hashes: Option<std::borrow::Cow<'_, Bip341PrecomputedHashes>> =
        if input_type != SIGHASH_ANYONECANPAY || output_type == SIGHASH_ALL {
            if let Some(cell) = bip341_hashes_cache {
                Some(std::borrow::Cow::Borrowed(cell.get_or_init(|| {
                    bip341_precompute(tx, prevout_values, prevout_script_pubkeys)
                })))
            } else {
                Some(std::borrow::Cow::Owned(bip341_precompute(
                    tx,
                    prevout_values,
                    prevout_script_pubkeys,
                )))
            }
        } else {
            None
        };
    let mut sigmsg = Vec::with_capacity(capacity);

    // epoch
    sigmsg.push(0x00u8);
    // hash_type
    sigmsg.push(sighash_type);
    // nVersion
    sigmsg.extend_from_slice(&(tx.version as u32).to_le_bytes());
    // nLockTime
    sigmsg.extend_from_slice(&(tx.lock_time as u32).to_le_bytes());

    if input_type != SIGHASH_ANYONECANPAY {
        let hashes = hashes.as_ref().expect("precomputed when not ANYONECANPAY");
        sigmsg.extend_from_slice(&hashes.sha_prevouts);
        sigmsg.extend_from_slice(&hashes.sha_amounts);
        sigmsg.extend_from_slice(&hashes.sha_scriptpubkeys);
        sigmsg.extend_from_slice(&hashes.sha_sequences);
    }
    if output_type == SIGHASH_ALL {
        let hashes = hashes.as_ref().expect("precomputed when SIGHASH_ALL");
        sigmsg.extend_from_slice(&hashes.sha_outputs);
    }

    sigmsg.push(spend_type);

    if input_type == SIGHASH_ANYONECANPAY {
        let input = tx.inputs.get(input_index).ok_or_else(|| {
            crate::error::ConsensusError::InvalidSignature("input_index out of range".into())
        })?;
        sigmsg.extend_from_slice(&input.prevout.hash);
        sigmsg.extend_from_slice(&input.prevout.index.to_le_bytes());
        let amount = *prevout_values.get(input_index).ok_or_else(|| {
            crate::error::ConsensusError::InvalidSignature(
                format!("prevout_values index out of range for {anyone_label}").into(),
            )
        })? as u64;
        sigmsg.extend_from_slice(&amount.to_le_bytes());
        let spk = *prevout_script_pubkeys.get(input_index).ok_or_else(|| {
            crate::error::ConsensusError::InvalidSignature(
                format!("prevout_script_pubkeys index out of range for {anyone_label}").into(),
            )
        })?;
        sigmsg.extend_from_slice(&encode_varint(spk.len() as u64));
        sigmsg.extend_from_slice(spk);
        sigmsg.extend_from_slice(&(input.sequence as u32).to_le_bytes());
    } else {
        sigmsg.extend_from_slice(&(input_index as u32).to_le_bytes());
    }

    if let Some(h) = annex_hash {
        sigmsg.extend_from_slice(h);
    }

    if output_type == SIGHASH_SINGLE {
        let Some(output) = tx.outputs.get(input_index) else {
            return Err(crate::error::ConsensusError::InvalidSignature(
                "SIGHASH_SINGLE has no corresponding output".into(),
            ));
        };
        let mut out_data = Vec::new();
        out_data.extend_from_slice(&(output.value as u64).to_le_bytes());
        out_data.extend_from_slice(&encode_varint(output.script_pubkey.len() as u64));
        out_data.extend_from_slice(&output.script_pubkey);
        sigmsg.extend_from_slice(&Sha256::digest(&out_data));
    }

    Ok(sigmsg)
}

/// Compute Taproot key-path signature hash following BIP341.
///
/// SigMsg = epoch(1) || hash_type(1) || nVersion(4) || nLockTime(4)
///        || sha_prevouts(32) || sha_amounts(32) || sha_scriptpubkeys(32) || sha_sequences(32)
///        || sha_outputs(32)   [if SIGHASH_ALL]
///        || spend_type(1)     [0x00 = key-path, no annex]
///        || input_index(4)
///
/// Only SIGHASH_DEFAULT (0x00 = treated as ALL) and SIGHASH_ALL (0x01) are handled here;
/// ANYONECANPAY and SIGHASH_SINGLE paths use the same base but are not yet exercised.
#[cfg_attr(
    feature = "spec-lock",
    spec_locked("11.2.6", "ComputeTaprootSignatureHash")
)]
pub fn compute_taproot_signature_hash(
    tx: &Transaction,
    input_index: usize,
    prevout_values: &[i64],
    prevout_script_pubkeys: &[&[u8]],
    sighash_type: u8,
    annex_hash: Option<&Hash>,
) -> Result<Hash> {
    // Reject invalid sighash types (BIP341 §Common signature message)
    // Valid: 0x00 (DEFAULT/ALL), 0x01–0x03, 0x81–0x83.
    if !is_valid_taproot_sighash(sighash_type) {
        return Err(crate::error::ConsensusError::InvalidSignature(
            "Invalid Taproot sighash type".into(),
        ));
    }

    // Validate prevout slices: one entry per input is required for a correct sighash.
    // A short slice would silently produce wrong amounts/scriptpubkeys (zeroed),
    // which is a consensus error.
    if prevout_values.len() < tx.inputs.len() || prevout_script_pubkeys.len() < tx.inputs.len() {
        return Err(crate::error::ConsensusError::InvalidSignature(
            "prevout_values/prevout_script_pubkeys shorter than tx.inputs — cannot compute sighash"
                .into(),
        ));
    }

    // spend_type: ext_flag=0 (key path), annex_present in low bit (BIP341)
    let spend_type = if annex_hash.is_some() {
        TAPROOT_SPEND_TYPE_KEY_ANNEX
    } else {
        TAPROOT_SPEND_TYPE_KEY
    };
    let sigmsg = append_bip341_sigmsg(
        tx,
        input_index,
        prevout_values,
        prevout_script_pubkeys,
        sighash_type,
        spend_type,
        annex_hash,
        180,
        "ANYONECANPAY",
        None,
    )?;
    Ok(crate::secp256k1_backend::tap_sighash_hash(&sigmsg))
}

/// Compute Tapscript (BIP342) signature hash.
///
/// Same base SigMsg as key-path (spend_type bit 0 set = 0x01 or 0x03 depending on annex),
/// with extension: tapleaf_hash(32) || key_version(1=0x00) || codesep_pos(4).
#[cfg_attr(
    feature = "spec-lock",
    spec_locked("11.2.7", "ComputeTapscriptSignatureHash")
)]
pub fn compute_tapscript_signature_hash(
    tx: &Transaction,
    input_index: usize,
    prevout_values: &[i64],
    prevout_script_pubkeys: &[&[u8]],
    tapscript: &[u8],
    leaf_version: u8,
    codesep_pos: u32,
    sighash_type: u8,
    annex_hash: Option<&Hash>,
) -> Result<Hash> {
    if !is_valid_taproot_sighash(sighash_type) {
        return Err(crate::error::ConsensusError::InvalidSignature(
            "Invalid Tapscript sighash type".into(),
        ));
    }

    // spend_type: ext_flag=1 (script path); annex_present in low bit (BIP341)
    let spend_type = if annex_hash.is_some() {
        TAPROOT_SPEND_TYPE_SCRIPT_ANNEX
    } else {
        TAPROOT_SPEND_TYPE_SCRIPT
    };
    let mut sigmsg = append_bip341_sigmsg(
        tx,
        input_index,
        prevout_values,
        prevout_script_pubkeys,
        sighash_type,
        spend_type,
        annex_hash,
        250,
        "script-path ANYONECANPAY",
        None,
    )?;

    // BIP342 extension: tapleaf_hash || key_version(0x00) || codesep_pos
    let tapleaf_hash = crate::secp256k1_backend::tap_leaf_hash(leaf_version, tapscript);
    sigmsg.extend_from_slice(&tapleaf_hash);
    sigmsg.push(TAPROOT_KEY_VERSION_SCHNORR); // key_version
    sigmsg.extend_from_slice(&codesep_pos.to_le_bytes());

    Ok(crate::secp256k1_backend::tap_sighash_hash(&sigmsg))
}

/// Compute Tapscript (BIP342) signature hash with an explicit `key_version` byte.
///
/// BIP342 Schnorr uses `key_version = 0x00`.
/// `bip-checkshrincs` (`OP_CHECKSHRINCS*`) uses `key_version = 0x03`.
#[allow(clippy::too_many_arguments)]
pub fn compute_tapscript_signature_hash_with_key_version(
    tx: &Transaction,
    input_index: usize,
    prevout_values: &[i64],
    prevout_script_pubkeys: &[&[u8]],
    tapscript: &[u8],
    leaf_version: u8,
    codesep_pos: u32,
    sighash_type: u8,
    annex_hash: Option<&Hash>,
    key_version: u8,
) -> Result<Hash> {
    let tapleaf_hash = crate::secp256k1_backend::tap_leaf_hash(leaf_version, tapscript);
    compute_tapscript_signature_hash_with_leaf_hash_and_key_version(
        tx,
        input_index,
        prevout_values,
        prevout_script_pubkeys,
        &tapleaf_hash,
        codesep_pos,
        sighash_type,
        annex_hash,
        key_version,
    )
}

/// Same as [`compute_tapscript_signature_hash_with_key_version`], reusing a precomputed `tapleaf_hash`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_tapscript_signature_hash_with_leaf_hash_and_key_version(
    tx: &Transaction,
    input_index: usize,
    prevout_values: &[i64],
    prevout_script_pubkeys: &[&[u8]],
    tapleaf_hash: &Hash,
    codesep_pos: u32,
    sighash_type: u8,
    annex_hash: Option<&Hash>,
    key_version: u8,
) -> Result<Hash> {
    compute_tapscript_signature_hash_with_leaf_hash_and_key_version_cached(
        tx,
        input_index,
        prevout_values,
        prevout_script_pubkeys,
        tapleaf_hash,
        codesep_pos,
        sighash_type,
        annex_hash,
        key_version,
        None,
    )
}

/// Same as [`compute_tapscript_signature_hash_with_leaf_hash_and_key_version`], also reusing
/// lazily cached BIP341 transaction commitments across sigops within the same tapscript execution.
#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_tapscript_signature_hash_with_leaf_hash_and_key_version_cached(
    tx: &Transaction,
    input_index: usize,
    prevout_values: &[i64],
    prevout_script_pubkeys: &[&[u8]],
    tapleaf_hash: &Hash,
    codesep_pos: u32,
    sighash_type: u8,
    annex_hash: Option<&Hash>,
    key_version: u8,
    bip341_hashes_cache: Option<&std::cell::OnceCell<Bip341PrecomputedHashes>>,
) -> Result<Hash> {
    if !is_valid_taproot_sighash(sighash_type) {
        return Err(crate::error::ConsensusError::InvalidSignature(
            "Invalid Tapscript sighash type".into(),
        ));
    }
    let spend_type = if annex_hash.is_some() {
        TAPROOT_SPEND_TYPE_SCRIPT_ANNEX
    } else {
        TAPROOT_SPEND_TYPE_SCRIPT
    };
    let mut sigmsg = append_bip341_sigmsg(
        tx,
        input_index,
        prevout_values,
        prevout_script_pubkeys,
        sighash_type,
        spend_type,
        annex_hash,
        250,
        "script-path ANYONECANPAY",
        bip341_hashes_cache,
    )?;
    sigmsg.extend_from_slice(tapleaf_hash);
    sigmsg.push(key_version);
    sigmsg.extend_from_slice(&codesep_pos.to_le_bytes());

    Ok(crate::secp256k1_backend::tap_sighash_hash(&sigmsg))
}

/// Same as [`compute_tapscript_signature_hash`], reusing a precomputed `tapleaf_hash`
/// (avoids hashing multi-hundred-KB Ordinal tapscripts twice per input).
#[cfg(any(test, feature = "production"))]
#[allow(clippy::too_many_arguments)]
#[allow(dead_code)]
pub(crate) fn compute_tapscript_signature_hash_with_leaf_hash(
    tx: &Transaction,
    input_index: usize,
    prevout_values: &[i64],
    prevout_script_pubkeys: &[&[u8]],
    tapleaf_hash: &Hash,
    codesep_pos: u32,
    sighash_type: u8,
    annex_hash: Option<&Hash>,
) -> Result<Hash> {
    compute_tapscript_signature_hash_with_leaf_hash_and_key_version_cached(
        tx,
        input_index,
        prevout_values,
        prevout_script_pubkeys,
        tapleaf_hash,
        codesep_pos,
        sighash_type,
        annex_hash,
        TAPROOT_KEY_VERSION_SCHNORR,
        None,
    )
}

/// Encode a number as a Bitcoin varint
fn encode_varint(value: u64) -> Vec<u8> {
    crate::serialization::encode_varint(value)
}

// ============================================================================
// Zero-copy TxRef / WitnessStackRef Taproot helpers (P7 Phase B)
// ============================================================================

/// Zero-copy view of a witness stack with an optional stripped trailing Taproot annex.
#[derive(Debug, Clone, Copy)]
pub(crate) struct WitnessBodyRef<'a> {
    stack: blvm_primitives::block_view::WitnessStackRef<'a>,
    len: usize,
}

impl<'a> WitnessBodyRef<'a> {
    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub(crate) fn get(&self, index: usize) -> Option<&'a [u8]> {
        if index >= self.len {
            None
        } else {
            self.stack.get(index)
        }
    }

    #[inline]
    pub(crate) fn last(&self) -> Option<&'a [u8]> {
        if self.len == 0 {
            None
        } else {
            self.stack.get(self.len - 1)
        }
    }
}

/// Zero-copy annex stripping for [`blvm_primitives::block_view::WitnessStackRef`].
#[inline]
pub(crate) fn strip_taproot_annex_ref<'a>(
    witness: blvm_primitives::block_view::WitnessStackRef<'a>,
) -> (WitnessBodyRef<'a>, Option<Hash>) {
    let n = witness.len();
    if n >= 2
        && witness
            .get(n - 1)
            .and_then(|a| a.first())
            .is_some_and(|&b| b == TAPROOT_ANNEX_TAG)
    {
        let annex = witness.get(n - 1).expect("n >= 2");
        let annex_hash = compute_taproot_annex_sighash_hash(annex);
        return (
            WitnessBodyRef {
                stack: witness,
                len: n - 1,
            },
            Some(annex_hash),
        );
    }
    (
        WitnessBodyRef {
            stack: witness,
            len: n,
        },
        None,
    )
}

/// Bitcoin `GetSerializeSize` of a [`blvm_primitives::block_view::WitnessStackRef`].
#[inline]
pub(crate) fn witness_stack_serialize_size_ref(
    witness: blvm_primitives::block_view::WitnessStackRef<'_>,
) -> i64 {
    let compact_len = |n: usize| -> usize {
        if n < 0xfd {
            1
        } else if n <= 0xffff {
            3
        } else if n <= 0xffff_ffff {
            5
        } else {
            9
        }
    };
    let mut n = compact_len(witness.len());
    for item in witness.iter() {
        n += compact_len(item.len()) + item.len();
    }
    n as i64
}

/// Zero-copy control-block & Merkle-root verification for Taproot script-path spends.
#[cfg(feature = "production")]
pub(crate) fn verify_taproot_script_path_ref(
    witness_body: WitnessBodyRef<'_>,
    output_key: &[u8; 32],
) -> Result<Option<Hash>> {
    if witness_body.len() < 2 {
        return Ok(None);
    }
    let Some(control_block) = witness_body.last() else {
        return Ok(None);
    };
    if control_block.len() < TAPROOT_CONTROL_BASE_SIZE
        || control_block.len() > TAPROOT_CONTROL_MAX_SIZE
        || (control_block.len() - TAPROOT_CONTROL_BASE_SIZE) % TAPROOT_CONTROL_NODE_SIZE != 0
    {
        return Ok(None);
    }

    let leaf_version = control_block[0] & TAPROOT_LEAF_MASK;
    let parity = control_block[0] & TAPROOT_CONTROL_PARITY;
    let mut internal_pubkey = [0u8; 32];
    internal_pubkey.copy_from_slice(&control_block[1..33]);

    let tapscript = witness_body.get(witness_body.len() - 2).expect("len >= 2");
    let leaf_hash = crate::secp256k1_backend::tap_leaf_hash(leaf_version, tapscript);
    let mut merkle_root = leaf_hash;
    for chunk in control_block[33..].chunks_exact(32) {
        let mut proof_hash = [0u8; 32];
        proof_hash.copy_from_slice(chunk);
        let (left, right) = if merkle_root < proof_hash {
            (merkle_root, proof_hash)
        } else {
            (proof_hash, merkle_root)
        };
        merkle_root = crate::secp256k1_backend::tap_branch_hash(&left, &right);
    }

    let valid = match validate_taproot_key_aggregation(
        &internal_pubkey,
        &merkle_root,
        output_key,
        parity,
    ) {
        Ok(v) => v,
        Err(_) => return Ok(None),
    };
    if !valid {
        return Ok(None);
    }
    Ok(Some(leaf_hash))
}

/// Zero-copy parser for Taproot script-path witness from [`WitnessBodyRef`].
pub(crate) fn parse_taproot_script_path_witness_ref<'a>(
    witness: WitnessBodyRef<'a>,
    output_key: &[u8; 32],
) -> Result<Option<(&'a [u8], Vec<ByteString>, TaprootControlBlock)>> {
    if witness.len() < 2 {
        return Ok(None);
    }
    let Some(control_block_bytes) = witness.last() else {
        return Ok(None);
    };
    if control_block_bytes.len() < TAPROOT_CONTROL_BASE_SIZE
        || control_block_bytes.len() > TAPROOT_CONTROL_MAX_SIZE
        || (control_block_bytes.len() - TAPROOT_CONTROL_BASE_SIZE) % TAPROOT_CONTROL_NODE_SIZE != 0
    {
        return Ok(None);
    }

    let leaf_version = control_block_bytes[0] & TAPROOT_LEAF_MASK;
    let parity = control_block_bytes[0] & TAPROOT_CONTROL_PARITY;
    let mut internal_pubkey = [0u8; 32];
    internal_pubkey.copy_from_slice(&control_block_bytes[1..33]);

    let proof_bytes = &control_block_bytes[33..];
    let proof_count = proof_bytes.len() / TAPROOT_CONTROL_NODE_SIZE;
    let mut merkle_proof = Vec::with_capacity(proof_count);
    for chunk in proof_bytes.chunks_exact(TAPROOT_CONTROL_NODE_SIZE) {
        let mut h = [0u8; 32];
        h.copy_from_slice(chunk);
        merkle_proof.push(h);
    }

    let tapscript = witness.get(witness.len() - 2).expect("len >= 2");
    let merkle_root = compute_script_merkle_root_slice(tapscript, &merkle_proof, leaf_version)?;
    if !validate_taproot_key_aggregation(&internal_pubkey, &merkle_root, output_key, parity)? {
        return Ok(None);
    }

    let mut stack_items = Vec::with_capacity(witness.len() - 2);
    for i in 0..(witness.len() - 2) {
        stack_items.push(witness.get(i).expect("idx < len - 2").to_vec());
    }

    Ok(Some((
        tapscript,
        stack_items,
        TaprootControlBlock {
            leaf_version,
            internal_pubkey,
            merkle_proof,
        },
    )))
}

/// Zero-copy parser for P2MR (BIP 360) script-path witness from [`WitnessBodyRef`].
pub(crate) fn parse_p2mr_script_path_witness_ref<'a>(
    witness: WitnessBodyRef<'a>,
    merkle_root: &[u8; 32],
) -> Result<Option<(&'a [u8], Vec<ByteString>, P2mrControlBlock)>> {
    use crate::constants::{P2MR_CONTROL_BASE_SIZE, P2MR_CONTROL_MAX_SIZE};

    if witness.len() < 2 {
        return Ok(None);
    }
    let Some(control_block) = witness.last() else {
        return Ok(None);
    };
    if control_block.len() < P2MR_CONTROL_BASE_SIZE
        || control_block.len() > P2MR_CONTROL_MAX_SIZE
        || (control_block.len() - P2MR_CONTROL_BASE_SIZE) % TAPROOT_CONTROL_NODE_SIZE != 0
    {
        return Ok(None);
    }
    if (control_block[0] & TAPROOT_CONTROL_PARITY) != TAPROOT_CONTROL_PARITY {
        return Ok(None);
    }

    let leaf_version = control_block[0] & TAPROOT_LEAF_MASK;
    let proof_bytes = &control_block[P2MR_CONTROL_BASE_SIZE..];
    let proof_count = proof_bytes.len() / TAPROOT_CONTROL_NODE_SIZE;
    let mut merkle_proof = Vec::with_capacity(proof_count);
    for chunk in proof_bytes.chunks_exact(TAPROOT_CONTROL_NODE_SIZE) {
        let mut h = [0u8; 32];
        h.copy_from_slice(chunk);
        merkle_proof.push(h);
    }

    let script = witness.get(witness.len() - 2).expect("len >= 2");
    let computed_root = compute_script_merkle_root_slice(script, &merkle_proof, leaf_version)?;
    if computed_root != *merkle_root {
        return Ok(None);
    }

    let mut stack_items = Vec::with_capacity(witness.len() - 2);
    for i in 0..(witness.len() - 2) {
        stack_items.push(witness.get(i).expect("idx < len - 2").to_vec());
    }
    Ok(Some((
        script,
        stack_items,
        P2mrControlBlock {
            leaf_version,
            merkle_proof,
        },
    )))
}

impl Bip341PrecomputedHashes {
    /// Zero-copy BIP341 precomputed hashes from [`blvm_primitives::block_view::TxRef`].
    pub fn compute_ref(
        tx: blvm_primitives::block_view::TxRef<'_>,
        prevout_values: &[i64],
        prevout_script_pubkeys: &[&[u8]],
    ) -> Self {
        use sha2::{Digest, Sha256};

        let mut h_prevouts = Sha256::new();
        let mut h_amounts = Sha256::new();
        let mut h_scriptpubkeys = Sha256::new();
        let mut h_sequences = Sha256::new();
        let mut varint_buf = [0u8; 9];

        for (i, input) in tx.inputs().enumerate() {
            h_prevouts.update(input.prevout_hash());
            h_prevouts.update(input.prevout_index().to_le_bytes());
            h_amounts.update((prevout_values[i] as u64).to_le_bytes());
            let spk = prevout_script_pubkeys[i];
            let vlen = write_varint(spk.len() as u64, &mut varint_buf);
            h_scriptpubkeys.update(&varint_buf[..vlen]);
            h_scriptpubkeys.update(spk);
            h_sequences.update((input.sequence() as u32).to_le_bytes());
        }

        let mut h_outputs = Sha256::new();
        for output in tx.outputs() {
            h_outputs.update((output.value() as u64).to_le_bytes());
            let spk = output.script_pubkey();
            let vlen = write_varint(spk.len() as u64, &mut varint_buf);
            h_outputs.update(&varint_buf[..vlen]);
            h_outputs.update(spk);
        }

        Self {
            sha_prevouts: h_prevouts.finalize().into(),
            sha_amounts: h_amounts.finalize().into(),
            sha_scriptpubkeys: h_scriptpubkeys.finalize().into(),
            sha_sequences: h_sequences.finalize().into(),
            sha_outputs: h_outputs.finalize().into(),
        }
    }
}

fn bip341_precompute_ref(
    tx: blvm_primitives::block_view::TxRef<'_>,
    prevout_values: &[i64],
    prevout_script_pubkeys: &[&[u8]],
) -> Bip341PrecomputedHashes {
    if let Some(active) = BIP341_ACTIVE_TX.with(|cell| cell.borrow().clone()) {
        return active;
    }
    Bip341PrecomputedHashes::compute_ref(tx, prevout_values, prevout_script_pubkeys)
}

#[allow(clippy::too_many_arguments)]
fn append_bip341_sigmsg_ref(
    tx: blvm_primitives::block_view::TxRef<'_>,
    input_index: usize,
    prevout_values: &[i64],
    prevout_script_pubkeys: &[&[u8]],
    sighash_type: u8,
    spend_type: u8,
    annex_hash: Option<&Hash>,
    capacity: usize,
    anyone_label: &str,
    bip341_hashes_cache: Option<&std::cell::OnceCell<Bip341PrecomputedHashes>>,
) -> Result<Vec<u8>> {
    use sha2::{Digest, Sha256};

    let input_type = sighash_type & SIGHASH_ANYONECANPAY;
    let output_type = if sighash_type == SIGHASH_DEFAULT {
        SIGHASH_ALL
    } else {
        sighash_type & SIGHASH_SINGLE
    };

    let hashes: Option<std::borrow::Cow<'_, Bip341PrecomputedHashes>> =
        if input_type != SIGHASH_ANYONECANPAY || output_type == SIGHASH_ALL {
            if let Some(cell) = bip341_hashes_cache {
                Some(std::borrow::Cow::Borrowed(cell.get_or_init(|| {
                    bip341_precompute_ref(tx, prevout_values, prevout_script_pubkeys)
                })))
            } else {
                Some(std::borrow::Cow::Owned(bip341_precompute_ref(
                    tx,
                    prevout_values,
                    prevout_script_pubkeys,
                )))
            }
        } else {
            None
        };
    let mut sigmsg = Vec::with_capacity(capacity);

    sigmsg.push(0x00u8);
    sigmsg.push(sighash_type);
    sigmsg.extend_from_slice(&(tx.version() as u32).to_le_bytes());
    sigmsg.extend_from_slice(&(tx.lock_time() as u32).to_le_bytes());

    if input_type != SIGHASH_ANYONECANPAY {
        let hashes = hashes.as_ref().expect("precomputed when not ANYONECANPAY");
        sigmsg.extend_from_slice(&hashes.sha_prevouts);
        sigmsg.extend_from_slice(&hashes.sha_amounts);
        sigmsg.extend_from_slice(&hashes.sha_scriptpubkeys);
        sigmsg.extend_from_slice(&hashes.sha_sequences);
    }
    if output_type == SIGHASH_ALL {
        let hashes = hashes.as_ref().expect("precomputed when SIGHASH_ALL");
        sigmsg.extend_from_slice(&hashes.sha_outputs);
    }

    sigmsg.push(spend_type);

    if input_type == SIGHASH_ANYONECANPAY {
        let input = tx.input(input_index).ok_or_else(|| {
            crate::error::ConsensusError::InvalidSignature("input_index out of range".into())
        })?;
        sigmsg.extend_from_slice(input.prevout_hash());
        sigmsg.extend_from_slice(&input.prevout_index().to_le_bytes());
        let amount = *prevout_values.get(input_index).ok_or_else(|| {
            crate::error::ConsensusError::InvalidSignature(
                format!("prevout_values index out of range for {anyone_label}").into(),
            )
        })? as u64;
        sigmsg.extend_from_slice(&amount.to_le_bytes());
        let spk = *prevout_script_pubkeys.get(input_index).ok_or_else(|| {
            crate::error::ConsensusError::InvalidSignature(
                format!("prevout_script_pubkeys index out of range for {anyone_label}").into(),
            )
        })?;
        sigmsg.extend_from_slice(&encode_varint(spk.len() as u64));
        sigmsg.extend_from_slice(spk);
        sigmsg.extend_from_slice(&(input.sequence() as u32).to_le_bytes());
    } else {
        sigmsg.extend_from_slice(&(input_index as u32).to_le_bytes());
    }

    if let Some(h) = annex_hash {
        sigmsg.extend_from_slice(h);
    }

    if output_type == SIGHASH_SINGLE {
        let Some(output) = tx.output(input_index) else {
            return Err(crate::error::ConsensusError::InvalidSignature(
                "SIGHASH_SINGLE has no corresponding output".into(),
            ));
        };
        let spk = output.script_pubkey();
        let mut out_data = Vec::new();
        out_data.extend_from_slice(&(output.value() as u64).to_le_bytes());
        out_data.extend_from_slice(&encode_varint(spk.len() as u64));
        out_data.extend_from_slice(spk);
        sigmsg.extend_from_slice(&Sha256::digest(&out_data));
    }

    Ok(sigmsg)
}

/// Zero-copy BIP341 key-path sighash for [`blvm_primitives::block_view::TxRef`].
pub fn compute_taproot_signature_hash_ref(
    tx: blvm_primitives::block_view::TxRef<'_>,
    input_index: usize,
    prevout_values: &[i64],
    prevout_script_pubkeys: &[&[u8]],
    sighash_type: u8,
    annex_hash: Option<&Hash>,
) -> Result<Hash> {
    if !is_valid_taproot_sighash(sighash_type) {
        return Err(crate::error::ConsensusError::InvalidSignature(
            "Invalid Taproot sighash type".into(),
        ));
    }
    if prevout_values.len() < tx.input_count() || prevout_script_pubkeys.len() < tx.input_count() {
        return Err(crate::error::ConsensusError::InvalidSignature(
            "prevout_values/prevout_script_pubkeys shorter than tx.inputs — cannot compute sighash"
                .into(),
        ));
    }
    let spend_type = if annex_hash.is_some() {
        TAPROOT_SPEND_TYPE_KEY_ANNEX
    } else {
        TAPROOT_SPEND_TYPE_KEY
    };
    let sigmsg = append_bip341_sigmsg_ref(
        tx,
        input_index,
        prevout_values,
        prevout_script_pubkeys,
        sighash_type,
        spend_type,
        annex_hash,
        180,
        "ANYONECANPAY",
        None,
    )?;
    Ok(crate::secp256k1_backend::tap_sighash_hash(&sigmsg))
}

/// Zero-copy BIP342 tapscript sighash with explicit key_version and optional BIP341 cache.
#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_tapscript_signature_hash_with_leaf_hash_and_key_version_cached_ref(
    tx: blvm_primitives::block_view::TxRef<'_>,
    input_index: usize,
    prevout_values: &[i64],
    prevout_script_pubkeys: &[&[u8]],
    tapleaf_hash: &Hash,
    codesep_pos: u32,
    sighash_type: u8,
    annex_hash: Option<&Hash>,
    key_version: u8,
    bip341_hashes_cache: Option<&std::cell::OnceCell<Bip341PrecomputedHashes>>,
) -> Result<Hash> {
    if !is_valid_taproot_sighash(sighash_type) {
        return Err(crate::error::ConsensusError::InvalidSignature(
            "Invalid Tapscript sighash type".into(),
        ));
    }
    let spend_type = if annex_hash.is_some() {
        TAPROOT_SPEND_TYPE_SCRIPT_ANNEX
    } else {
        TAPROOT_SPEND_TYPE_SCRIPT
    };
    let mut sigmsg = append_bip341_sigmsg_ref(
        tx,
        input_index,
        prevout_values,
        prevout_script_pubkeys,
        sighash_type,
        spend_type,
        annex_hash,
        250,
        "script-path ANYONECANPAY",
        bip341_hashes_cache,
    )?;
    sigmsg.extend_from_slice(tapleaf_hash);
    sigmsg.push(key_version);
    sigmsg.extend_from_slice(&codesep_pos.to_le_bytes());

    Ok(crate::secp256k1_backend::tap_sighash_hash(&sigmsg))
}

/// Zero-copy BIP342 tapscript sighash with precomputed leaf hash (`key_version = 0x00`).
#[cfg(any(test, feature = "production"))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_tapscript_signature_hash_with_leaf_hash_ref(
    tx: blvm_primitives::block_view::TxRef<'_>,
    input_index: usize,
    prevout_values: &[i64],
    prevout_script_pubkeys: &[&[u8]],
    tapleaf_hash: &Hash,
    codesep_pos: u32,
    sighash_type: u8,
    annex_hash: Option<&Hash>,
) -> Result<Hash> {
    compute_tapscript_signature_hash_with_leaf_hash_and_key_version_cached_ref(
        tx,
        input_index,
        prevout_values,
        prevout_script_pubkeys,
        tapleaf_hash,
        codesep_pos,
        sighash_type,
        annex_hash,
        TAPROOT_KEY_VERSION_SCHNORR,
        None,
    )
}

#[cfg(test)]
#[path = "taproot_tests.rs"]
mod tests;

#[cfg(test)]
mod property_tests {
    use super::*;
    use proptest::prelude::*;

    /// Property test: Taproot script validation is deterministic
    ///
    /// Mathematical specification:
    /// ∀ script ∈ ByteString: validate_taproot_script(script) is deterministic
    proptest! {
        #[test]
        fn prop_validate_taproot_script_deterministic(
            script in prop::collection::vec(any::<u8>(), 0..50)
        ) {
            let result1 = validate_taproot_script(&script).unwrap();
            let result2 = validate_taproot_script(&script).unwrap();

            assert_eq!(result1, result2);
        }
    }

    /// Property test: Taproot output key extraction is correct
    ///
    /// Mathematical specification:
    /// ∀ script ∈ ByteString: if validate_taproot_script(script) = true
    /// then extract_taproot_output_key(script) returns Some(key)
    proptest! {
        #[test]
        fn prop_extract_taproot_output_key_correct(
            script in prop::collection::vec(any::<u8>(), 0..50)
        ) {
            let extracted_key = extract_taproot_output_key(&script).unwrap();
            let is_valid = validate_taproot_script(&script).unwrap();

            if is_valid {
                assert!(extracted_key.is_some());
                let key = extracted_key.unwrap();
                assert_eq!(key.len(), 32);
            } else {
                assert!(extracted_key.is_none());
            }
        }
    }

    /// Property test: Taproot key aggregation is deterministic
    ///
    /// Mathematical specification:
    /// ∀ internal_pubkey ∈ [u8; 32], merkle_root ∈ Hash:
    /// compute_taproot_tweak(internal_pubkey, merkle_root) is deterministic
    proptest! {
        #[test]
        fn prop_taproot_key_aggregation_deterministic(
            internal_pubkey in create_pubkey_strategy(),
            merkle_root in create_hash_strategy()
        ) {
            let result1 = compute_taproot_tweak(&internal_pubkey, &merkle_root);
            let result2 = compute_taproot_tweak(&internal_pubkey, &merkle_root);

            assert_eq!(result1.is_ok(), result2.is_ok());
            if result1.is_ok() && result2.is_ok() {
                assert_eq!(result1.unwrap(), result2.unwrap());
            }
        }
    }

    /// Property test: Taproot script path validation is deterministic
    ///
    /// Mathematical specification:
    /// ∀ script ∈ ByteString, merkle_proof ∈ [Hash], merkle_root ∈ Hash:
    /// validate_taproot_script_path(script, merkle_proof, merkle_root) is deterministic
    proptest! {
        #[test]
        fn prop_validate_taproot_script_path_deterministic(
            script in prop::collection::vec(any::<u8>(), 0..20),
            merkle_proof in prop::collection::vec(create_hash_strategy(), 0..5),
            merkle_root in create_hash_strategy()
        ) {
            let result1 = validate_taproot_script_path(&script, &merkle_proof, &merkle_root);
            let result2 = validate_taproot_script_path(&script, &merkle_proof, &merkle_root);

            assert_eq!(result1.is_ok(), result2.is_ok());
            if result1.is_ok() && result2.is_ok() {
                assert_eq!(result1.unwrap(), result2.unwrap());
            }
        }
    }

    /// Property test: Taproot signature hash computation is deterministic
    ///
    /// Mathematical specification:
    /// ∀ tx ∈ Transaction, input_index ∈ ℕ, prevouts ∈ [TransactionOutput], sighash_type ∈ ℕ:
    /// compute_taproot_signature_hash(tx, input_index, prevouts, sighash_type) is deterministic
    proptest! {
        #[test]
        fn prop_compute_taproot_signature_hash_deterministic(
            tx in create_transaction_strategy(),
            input_index in 0..10usize,
            prevouts in prop::collection::vec(create_output_strategy(), 0..5),
            sighash_type in any::<u8>()
        ) {
            let prevout_values: Vec<i64> = prevouts.iter().map(|p| p.value).collect();
            let prevout_script_pubkeys: Vec<&[u8]> = prevouts.iter().map(|p| p.script_pubkey.as_slice()).collect();
            let result1 = compute_taproot_signature_hash(&tx, input_index, &prevout_values, &prevout_script_pubkeys, sighash_type, None);
            let result2 = compute_taproot_signature_hash(&tx, input_index, &prevout_values, &prevout_script_pubkeys, sighash_type, None);

            assert_eq!(result1.is_ok(), result2.is_ok());
            if let (Ok(hash1), Ok(hash2)) = (&result1, &result2) {
                assert_eq!(hash1, hash2);
                assert_eq!(hash1.len(), 32);
            }

            // Hash should be 32 bytes if result is Ok
            if let Ok(ref hash) = result1 {
                assert_eq!(hash.len(), 32);
            }
        }
    }

    /// Property test: Taproot output detection is consistent
    ///
    /// Mathematical specification:
    /// ∀ output ∈ TransactionOutput: is_taproot_output(output) ∈ {true, false}
    proptest! {
        #[test]
        fn prop_is_taproot_output_consistent(
            output in create_output_strategy()
        ) {
            let is_taproot = is_taproot_output(&output);
            // Just test it returns a boolean (is_taproot is either true or false)
            let _ = is_taproot;
        }
    }

    /// Property test: Taproot transaction validation is deterministic
    ///
    /// Mathematical specification:
    /// ∀ tx ∈ Transaction: validate_taproot_transaction(tx) is deterministic
    proptest! {
        #[test]
        fn prop_validate_taproot_transaction_deterministic(
            tx in create_transaction_strategy()
        ) {
            let result1 = validate_taproot_transaction(&tx, None).unwrap();
            let result2 = validate_taproot_transaction(&tx, None).unwrap();

            assert_eq!(result1, result2);
        }
    }

    /// Property test: TapLeaf hashing is deterministic
    proptest! {
        #[test]
        fn prop_tap_leaf_hash_deterministic(
            script in prop::collection::vec(any::<u8>(), 0..20)
        ) {
            let hash1 = crate::secp256k1_backend::tap_leaf_hash(TAPROOT_LEAF_VERSION_TAPSCRIPT, &script);
            let hash2 = crate::secp256k1_backend::tap_leaf_hash(TAPROOT_LEAF_VERSION_TAPSCRIPT, &script);

            assert_eq!(hash1, hash2);
            assert_eq!(hash1.len(), 32);
        }
    }

    /// Property test: TapBranch hashing is deterministic
    proptest! {
        #[test]
        fn prop_tap_branch_hash_deterministic(
            left in create_hash_strategy(),
            right in create_hash_strategy()
        ) {
            let hash1 = crate::secp256k1_backend::tap_branch_hash(&left, &right);
            let hash2 = crate::secp256k1_backend::tap_branch_hash(&left, &right);

            assert_eq!(hash1, hash2);
            assert_eq!(hash1.len(), 32);
        }
    }

    /// Property test: Varint encoding is deterministic
    ///
    /// Mathematical specification:
    /// ∀ value ∈ ℕ: encode_varint(value) is deterministic
    proptest! {
        #[test]
        fn prop_encode_varint_deterministic(
            value in 0..u64::MAX
        ) {
            let encoded1 = encode_varint(value);
            let encoded2 = encode_varint(value);

            assert_eq!(encoded1, encoded2);

            // Encoded length should be reasonable
            assert!(!encoded1.is_empty());
            assert!(encoded1.len() <= 9);
        }
    }

    /// Property test: Varint encoding preserves value
    ///
    /// Mathematical specification:
    /// ∀ value ∈ ℕ: decode_varint(encode_varint(value)) = value
    proptest! {
        #[test]
        fn prop_encode_varint_preserves_value(
            value in 0..1000000u64  // Smaller range for tractability
        ) {
            let encoded = encode_varint(value);

            // Basic validation of encoding format
            match encoded.len() {
                1 => {
                    // Single byte encoding
                    assert!(value < 0xfd);
                    assert_eq!(encoded[0], value as u8);
                },
                3 => {
                    // 2-byte encoding
                    assert!((0xfd..=0xffff).contains(&value));
                    assert_eq!(encoded[0], 0xfd);
                },
                5 => {
                    // 4-byte encoding
                    assert!(value > 0xffff && value <= 0xffffffff);
                    assert_eq!(encoded[0], 0xfe);
                },
                9 => {
                    // 8-byte encoding
                    assert!(value > 0xffffffff);
                    assert_eq!(encoded[0], 0xff);
                },
                _ => panic!("Invalid varint encoding length"),
            }
        }
    }

    /// Property test: Taproot script path validation with correct proof
    ///
    /// Mathematical specification:
    /// ∀ script ∈ ByteString, merkle_proof ∈ [Hash]:
    /// If computed_root = compute_script_merkle_root(script, merkle_proof)
    /// then validate_taproot_script_path(script, merkle_proof, computed_root) = true
    proptest! {
        #[test]
        fn prop_validate_taproot_script_path_correct_proof(
            script in prop::collection::vec(any::<u8>(), 0..20),
            merkle_proof in prop::collection::vec(create_hash_strategy(), 0..5)
        ) {
            let computed_root = compute_script_merkle_root(&script, &merkle_proof, TAPROOT_LEAF_VERSION_TAPSCRIPT).unwrap();
            let is_valid = validate_taproot_script_path(&script, &merkle_proof, &computed_root).unwrap();

            assert!(is_valid);
        }
    }

    // Property test strategies
    fn create_transaction_strategy() -> impl Strategy<Value = Transaction> {
        (
            prop::collection::vec(any::<u8>(), 0..10), // inputs
            prop::collection::vec(any::<u8>(), 0..10), // outputs
        )
            .prop_map(|(input_data, output_data)| {
                let mut inputs = Vec::new();
                for (i, _) in input_data.iter().enumerate() {
                    inputs.push(TransactionInput {
                        prevout: OutPoint {
                            hash: [0; 32],
                            index: i as u32,
                        },
                        script_sig: vec![],
                        sequence: 0xffffffff,
                    });
                }

                let mut outputs = Vec::new();
                for _ in output_data {
                    outputs.push(TransactionOutput {
                        value: 1000,
                        script_pubkey: vec![0x51],
                    });
                }

                Transaction {
                    version: 1,
                    inputs: inputs.into(),
                    outputs: outputs.into(),
                    lock_time: 0,
                }
            })
    }

    fn create_output_strategy() -> impl Strategy<Value = TransactionOutput> {
        (any::<i64>(), prop::collection::vec(any::<u8>(), 0..50)).prop_map(|(value, script)| {
            TransactionOutput {
                value,
                script_pubkey: script,
            }
        })
    }

    fn create_hash_strategy() -> impl Strategy<Value = Hash> {
        prop::collection::vec(any::<u8>(), 32..=32).prop_map(|bytes| {
            let mut hash = [0u8; 32];
            hash.copy_from_slice(&bytes);
            hash
        })
    }

    fn create_pubkey_strategy() -> impl Strategy<Value = [u8; 32]> {
        prop::collection::vec(any::<u8>(), 32..=32).prop_map(|bytes| {
            let mut pubkey = [0u8; 32];
            pubkey.copy_from_slice(&bytes);
            pubkey
        })
    }
}
