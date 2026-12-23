//! crates.io secp256k1 0.28 backend implementation.

use crate::error::{ConsensusError, Result};
use crate::types::Hash;
use secp256k1::{Message, PublicKey, Secp256k1, ecdsa};

pub fn verify_ecdsa(
    msg_hash: &[u8; 32],
    sig_compact: &[u8; 64],
    pubkey_compressed: &[u8; 33],
) -> Result<bool> {
    let secp = Secp256k1::new();
    let msg = Message::from_digest(*msg_hash);
    let sig = match ecdsa::Signature::from_compact(sig_compact) {
        Ok(s) => s,
        Err(_) => return Ok(false),
    };
    let pk = match PublicKey::from_slice(pubkey_compressed) {
        Ok(p) => p,
        Err(_) => return Ok(false),
    };
    Ok(secp.verify_ecdsa(&msg, &sig, &pk).is_ok())
}

pub fn verify_schnorr(sig: &[u8; 64], msg: &[u8], pubkey: &[u8; 32]) -> Result<bool> {
    // BIP340 messages are any length. The safe wrapper only accepts 32 bytes, so
    // this calls the C verifier with the raw message. A 32-byte message is the
    // message itself, not a prehash.
    let mut xonly = std::mem::MaybeUninit::<secp256k1_sys::XOnlyPublicKey>::uninit();
    let parsed = unsafe {
        secp256k1_sys::secp256k1_xonly_pubkey_parse(
            secp256k1_sys::secp256k1_context_no_precomp,
            xonly.as_mut_ptr(),
            pubkey.as_ptr(),
        )
    };
    if parsed != 1 {
        return Ok(false);
    }
    let msg_ptr = if msg.is_empty() {
        std::ptr::null()
    } else {
        msg.as_ptr()
    };
    let ok = unsafe {
        secp256k1_sys::secp256k1_schnorrsig_verify(
            secp256k1_sys::secp256k1_context_no_precomp,
            sig.as_ptr(),
            msg_ptr,
            msg.len(),
            xonly.as_ptr(),
        )
    };
    Ok(ok == 1)
}

/// Per-sig fallback when using crates.io secp256k1 (no batch API). Batch path uses blvm_impl when blvm-secp256k1.
pub fn verify_schnorr_batch(
    sigs: &[[u8; 64]],
    msgs: &[&[u8]],
    pubkeys: &[[u8; 32]],
) -> Result<Vec<bool>> {
    let n = sigs.len().min(msgs.len()).min(pubkeys.len());
    if n == 0 {
        return Ok(Vec::new());
    }
    let mut results = Vec::with_capacity(n);
    for i in 0..n {
        results.push(verify_schnorr(&sigs[i], msgs[i], &pubkeys[i])?);
    }
    Ok(results)
}

pub fn taproot_output_key(internal_pubkey: &[u8; 32], merkle_root: &Hash) -> Result<[u8; 32]> {
    use secp256k1::{Parity, Scalar, XOnlyPublicKey};

    let secp = Secp256k1::new();
    let internal_pk = match XOnlyPublicKey::from_slice(internal_pubkey) {
        Ok(pk) => pk,
        Err(_) => {
            return Err(ConsensusError::InvalidSignature(
                "Invalid internal public key".into(),
            ));
        }
    };

    let mut tweak_input = [0u8; 64];
    tweak_input[..32].copy_from_slice(internal_pubkey);
    tweak_input[32..].copy_from_slice(merkle_root);
    let tweak_hash = bip341_tagged_hash(b"TapTweak", &tweak_input);
    let tweak_scalar = match Scalar::from_be_bytes(tweak_hash) {
        Ok(s) => s,
        Err(_) => {
            return Err(ConsensusError::InvalidSignature(
                "Invalid tweak scalar".into(),
            ));
        }
    };

    let full_pk = PublicKey::from_x_only_public_key(internal_pk, Parity::Even);
    let tweaked_pk = full_pk.add_exp_tweak(&secp, &tweak_scalar).map_err(|_| {
        ConsensusError::InvalidSignature("Failed to compute tweaked public key".into())
    })?;
    let (xonly_pk, _parity) = tweaked_pk.x_only_public_key();
    Ok(xonly_pk.serialize())
}

pub fn taproot_output_key_with_parity(
    internal_pubkey: &[u8; 32],
    merkle_root: &Hash,
) -> Result<([u8; 32], u8)> {
    use secp256k1::{Parity, Scalar, XOnlyPublicKey};

    let secp = Secp256k1::new();
    let internal_pk = match XOnlyPublicKey::from_slice(internal_pubkey) {
        Ok(pk) => pk,
        Err(_) => {
            return Err(ConsensusError::InvalidSignature(
                "Invalid internal public key".into(),
            ));
        }
    };

    let mut tweak_input = [0u8; 64];
    tweak_input[..32].copy_from_slice(internal_pubkey);
    tweak_input[32..].copy_from_slice(merkle_root);
    let tweak_hash = bip341_tagged_hash(b"TapTweak", &tweak_input);
    let tweak_scalar = match Scalar::from_be_bytes(tweak_hash) {
        Ok(s) => s,
        Err(_) => {
            return Err(ConsensusError::InvalidSignature(
                "Invalid tweak scalar".into(),
            ));
        }
    };

    let full_pk = PublicKey::from_x_only_public_key(internal_pk, Parity::Even);
    let tweaked_pk = full_pk.add_exp_tweak(&secp, &tweak_scalar).map_err(|_| {
        ConsensusError::InvalidSignature("Failed to compute tweaked public key".into())
    })?;
    let (xonly_pk, parity) = tweaked_pk.x_only_public_key();
    let parity_byte = if parity == Parity::Odd { 1u8 } else { 0u8 };
    Ok((xonly_pk.serialize(), parity_byte))
}

/// BIP 341 tagged hash: SHA256(SHA256(tag) || SHA256(tag) || data).
fn bip341_tagged_hash(tag: &[u8], data: &[u8]) -> [u8; 32] {
    use sha2::{Digest, Sha256};
    let tag_hash = Sha256::digest(tag);
    let mut hasher = Sha256::new();
    hasher.update(tag_hash);
    hasher.update(tag_hash);
    hasher.update(data);
    hasher.finalize().into()
}

fn compact_size_encode(n: usize) -> Vec<u8> {
    crate::serialization::encode_varint(n as u64)
}

pub fn tap_leaf_hash(leaf_version: u8, script: &[u8]) -> [u8; 32] {
    let mut data = Vec::with_capacity(1 + 9 + script.len());
    data.push(leaf_version);
    data.extend(compact_size_encode(script.len()));
    data.extend_from_slice(script);
    bip341_tagged_hash(b"TapLeaf", &data)
}

#[cfg(test)]
mod tests {
    use super::taproot_output_key;
    use sha2::{Digest, Sha256};

    #[test]
    fn tap_tweak_uses_the_bip341_tagged_hash() {
        let internal = [
            0x79, 0xbe, 0x66, 0x7e, 0xf9, 0xdc, 0xbb, 0xac, 0x55, 0xa0, 0x62, 0x95, 0xce, 0x87,
            0x0b, 0x07, 0x02, 0x9b, 0xfc, 0xdb, 0x2d, 0xce, 0x28, 0xd9, 0x59, 0xf2, 0x81, 0x5b,
            0x16, 0xf8, 0x17, 0x98,
        ];
        let root = [0x22u8; 32];
        let mut data = [0u8; 64];
        data[..32].copy_from_slice(&internal);
        data[32..].copy_from_slice(&root);

        let tag = Sha256::digest(b"TapTweak");
        let mut hasher = Sha256::new();
        hasher.update(tag);
        hasher.update(tag);
        hasher.update(data);
        let tagged: [u8; 32] = hasher.finalize().into();

        let mut raw = Vec::new();
        raw.extend_from_slice(b"TapTweak");
        raw.extend_from_slice(&data);
        let single = Sha256::digest(&raw);
        assert_ne!(tagged.as_slice(), single.as_slice());

        let output = taproot_output_key(&internal, &root).expect("tweak");
        let secp = secp256k1::Secp256k1::new();
        let internal_pk = secp256k1::XOnlyPublicKey::from_slice(&internal).unwrap();
        let tweak = secp256k1::Scalar::from_be_bytes(tagged).unwrap();
        let full =
            secp256k1::PublicKey::from_x_only_public_key(internal_pk, secp256k1::Parity::Even);
        let tweaked = full.add_exp_tweak(&secp, &tweak).unwrap();
        assert_eq!(output, tweaked.x_only_public_key().0.serialize());
    }
}

pub fn tap_branch_hash(left: &[u8; 32], right: &[u8; 32]) -> [u8; 32] {
    let mut data = [0u8; 64];
    data[..32].copy_from_slice(left);
    data[32..].copy_from_slice(right);
    bip341_tagged_hash(b"TapBranch", &data)
}

pub fn tap_sighash_hash(data: &[u8]) -> [u8; 32] {
    bip341_tagged_hash(b"TapSighash", data)
}
