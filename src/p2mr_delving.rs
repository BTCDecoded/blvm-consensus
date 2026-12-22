//! Delving Bitcoin P2MR extensions (`p2mr-delving` feature):
//! - Leaf version `0xc2` (PQC): SHRINCS (`0x01`), SHRINCS+P-521 (`0x03`), SHRINCS+P-521+secp256k1 (`0x07`).
//! - Leaf version `0xc4` (ECC): P-521 (66B), P-521+secp256k1 (98B).
//! - Tripwire: spending the NUMS P-521 Tripwire output disables leaf `0xc4` in all subsequent blocks.
//!
//! Reference: `shrincsnet/bitcoin-dev` (`52785a92f5cb`, `doc/p2mr-pqc.md`, `src/script/p2mr.cpp`,
//! `src/script/interpreter.cpp`). Gated strictly under `--features p2mr-delving` and explicit
//! network activation (SHRINCSnet height 1).

use crate::constants::SHRINCS_PUBKEY_SIZE;
use crate::opcodes::{OP_2, OP_CHECKSIG};
use crate::p521;
use crate::script::SigVersion;
use crate::shrincs;
use crate::types::{OutPoint, UTXO};
use sha2::{Digest, Sha256};

/// Delving P2MR PQC leaf version (`control[0] & 0xfe == 0xc2`).
pub const P2MR_LEAF_PQC: u8 = 0xc2;
/// Delving P2MR ECC leaf version (`control[0] & 0xfe == 0xc4`).
pub const P2MR_LEAF_ECC: u8 = 0xc4;

/// PQC public key type bitmask constants (first byte of key in leaf `0xc2`).
pub const P2MR_PQC_KEY_SHRINCS: u8 = 0x01;
pub const P2MR_PQC_KEY_HYBRID: u8 = 0x03;
pub const P2MR_PQC_KEY_HYBRID_SECP256K1: u8 = 0x07;

pub const P2MR_PQC_KEY_SHRINCS_SIZE: usize = 1 + SHRINCS_PUBKEY_SIZE; // 49
pub const P2MR_PQC_KEY_HYBRID_SIZE: usize = 1 + SHRINCS_PUBKEY_SIZE + p521::PUBKEY_SIZE; // 115
pub const P2MR_PQC_KEY_HYBRID_SECP256K1_SIZE: usize =
    1 + SHRINCS_PUBKEY_SIZE + p521::PUBKEY_SIZE + 32; // 147

pub const P2MR_ECC_KEY_SIZE: usize = p521::PUBKEY_SIZE; // 66
pub const P2MR_ECC_KEY_HYBRID_SECP256K1_SIZE: usize = p521::PUBKEY_SIZE + 32; // 98
pub const P2MR_ECC_KEY_VERSION_HYBRID_SECP256K1: u8 = 0x06;

/// Maximum stack element and push size in the PQC leaf version (`0xc2`).
pub const MAX_P2MR_PQC_SCRIPT_ELEMENT_SIZE: usize = 6000;

/// BIP 340 Schnorr signature size without sighash type byte.
pub const SECP256K1_SCHNORR_SIGNATURE_SIZE: usize = 64;

/// NUMS x-only P-521 public key for the Tripwire output (`SHA512("P2MR/Tripwire/P-521" || 0x00)`).
pub const P2MR_TRIPWIRE_NUMS_KEY: [u8; 66] = [
    0x00, 0x00, 0xbf, 0xe8, 0x6a, 0x12, 0xf1, 0x43, 0xdb, 0x52, 0x20, 0xfa, 0x5b, 0xd8, 0x68, 0x35,
    0x01, 0x4a, 0x0e, 0x76, 0xe7, 0xcf, 0xa7, 0x55, 0xfe, 0xbe, 0x50, 0x60, 0x5e, 0xcd, 0x89, 0xc1,
    0xb2, 0x5c, 0xec, 0x53, 0xc7, 0x1b, 0x43, 0x6f, 0xe8, 0x69, 0xb5, 0xf2, 0x3e, 0xf3, 0x80, 0xe0,
    0xb8, 0x57, 0x91, 0xfd, 0xe7, 0x8f, 0xf1, 0x90, 0xf7, 0x6f, 0x93, 0x41, 0xa0, 0x54, 0x14, 0x47,
    0x4a, 0xd8,
];

/// Classification of a non-empty public key in leaf `0xc2` or `0xc4`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum P2mrKeyType {
    Known,
    Malformed,
    Unknown,
}

/// Classify a non-empty public key for `SigVersion::P2mrPqc` or `SigVersion::P2mrEcc`.
pub fn classify_p2mr_key(sigversion: SigVersion, pubkey: &[u8]) -> P2mrKeyType {
    debug_assert!(!pubkey.is_empty());
    match sigversion {
        SigVersion::P2mrEcc => {
            if pubkey.len() == P2MR_ECC_KEY_SIZE
                || pubkey.len() == P2MR_ECC_KEY_HYBRID_SECP256K1_SIZE
            {
                P2mrKeyType::Known
            } else {
                P2mrKeyType::Unknown
            }
        }
        SigVersion::P2mrPqc => match pubkey[0] {
            P2MR_PQC_KEY_SHRINCS => {
                if pubkey.len() == P2MR_PQC_KEY_SHRINCS_SIZE {
                    P2mrKeyType::Known
                } else {
                    P2mrKeyType::Malformed
                }
            }
            P2MR_PQC_KEY_HYBRID => {
                if pubkey.len() == P2MR_PQC_KEY_HYBRID_SIZE {
                    P2mrKeyType::Known
                } else {
                    P2mrKeyType::Malformed
                }
            }
            P2MR_PQC_KEY_HYBRID_SECP256K1 => {
                if pubkey.len() == P2MR_PQC_KEY_HYBRID_SECP256K1_SIZE {
                    P2mrKeyType::Known
                } else {
                    P2mrKeyType::Malformed
                }
            }
            _ => P2mrKeyType::Unknown,
        },
        _ => unreachable!("classify_p2mr_key called for non-Delving sigversion"),
    }
}

/// Whether `size` is a valid raw SHRINCS signature size (matching R1 `IsShrincsSignatureSize`).
#[inline]
pub fn is_shrincs_signature_size(size: usize) -> bool {
    size == shrincs::STATELESS_SIGNATURE_SIZE
        || (shrincs::STATEFUL_SIGNATURE_SIZE_MIN..=shrincs::STATEFUL_SIGNATURE_SIZE_MAX)
            .contains(&size)
}

/// Compute the Tripwire `scriptPubKey` (`OP_2 <32-byte Merkle root>`) for a 66-byte x-only P-521 key.
/// Two identical leaves (`<key> OP_CHECKSIG`, leaf version `0xc4`) so `m == 1` (depth-0 is anyone-can-spend).
pub fn tripwire_script(p521_pubkey: &[u8; 66]) -> Vec<u8> {
    let mut leaf_script = Vec::with_capacity(1 + 66 + 1);
    leaf_script.push(66u8);
    leaf_script.extend_from_slice(p521_pubkey);
    leaf_script.push(OP_CHECKSIG);

    let leaf_hash = crate::secp256k1_backend::tap_leaf_hash(P2MR_LEAF_ECC, &leaf_script);
    let merkle_root = crate::secp256k1_backend::tap_branch_hash(&leaf_hash, &leaf_hash);

    let mut spk = Vec::with_capacity(34);
    spk.push(OP_2);
    spk.push(32u8);
    spk.extend_from_slice(&merkle_root);
    spk
}

/// Outpoint of the synthetic marker coin recorded in the UTXO set when the Tripwire is tripped.
pub fn tripwire_marker_outpoint() -> OutPoint {
    let digest = Sha256::digest(b"P2MR/Tripwire/tripped");
    let mut hash = [0u8; 32];
    hash.copy_from_slice(&digest);
    OutPoint { hash, index: 0 }
}

/// Build the synthetic Tripwire marker coin for a tripping block at `height`.
pub fn tripwire_marker_utxo(height: u64) -> UTXO {
    UTXO {
        value: 0,
        script_pubkey: vec![crate::opcodes::OP_FALSE].into(),
        height,
        is_coinbase: false,
    }
}

/// Parse signature components, key_version, and sighash byte for a KNOWN P2MR Delving key.
/// Returns `None` if signature length or sighash type byte is invalid.
pub fn parse_p2mr_sig<'a>(
    sigversion: SigVersion,
    sig: &'a [u8],
    pubkey: &'a [u8],
) -> Option<(
    u8,
    u8,
    &'a [u8],
    &'a [u8],
    &'a [u8],
    &'a [u8],
    &'a [u8],
    &'a [u8],
)> {
    // Returns: (key_version, sighash_byte, secp_pk, p521_pk, shrincs_pk, secp_sig, p521_sig, shrincs_sig)
    match sigversion {
        SigVersion::P2mrEcc => {
            let hybrid = pubkey.len() == P2MR_ECC_KEY_HYBRID_SECP256K1_SIZE;
            let p521_pk = &pubkey[..p521::PUBKEY_SIZE];
            let secp_pk = if hybrid {
                &pubkey[p521::PUBKEY_SIZE..]
            } else {
                &[]
            };
            let key_version = if hybrid {
                P2MR_ECC_KEY_VERSION_HYBRID_SECP256K1
            } else {
                crate::taproot::TAPROOT_KEY_VERSION_SCHNORR
            };
            let base_size = (if hybrid {
                SECP256K1_SCHNORR_SIGNATURE_SIZE
            } else {
                0
            }) + p521::SIGNATURE_SIZE;
            if sig.len() != base_size && sig.len() != base_size + 1 {
                return None;
            }
            let (raw_sig, sighash_byte) = if sig.len() == base_size + 1 {
                let ht = sig[base_size];
                if ht == crate::taproot::SIGHASH_DEFAULT {
                    return None;
                }
                (&sig[..base_size], ht)
            } else {
                (sig, crate::taproot::SIGHASH_DEFAULT)
            };
            let secp_len = if hybrid {
                SECP256K1_SCHNORR_SIGNATURE_SIZE
            } else {
                0
            };
            let secp_sig = &raw_sig[..secp_len];
            let p521_sig = &raw_sig[secp_len..];
            Some((
                key_version,
                sighash_byte,
                secp_pk,
                p521_pk,
                &[],
                secp_sig,
                p521_sig,
                &[],
            ))
        }
        SigVersion::P2mrPqc => {
            let key_version = pubkey[0];
            let shrincs_pk = &pubkey[1..1 + SHRINCS_PUBKEY_SIZE];
            let (p521_pk, secp_pk): (&[u8], &[u8]) = match key_version {
                P2MR_PQC_KEY_SHRINCS => (&[], &[]),
                P2MR_PQC_KEY_HYBRID => (
                    &pubkey[1 + SHRINCS_PUBKEY_SIZE..1 + SHRINCS_PUBKEY_SIZE + p521::PUBKEY_SIZE],
                    &[],
                ),
                P2MR_PQC_KEY_HYBRID_SECP256K1 => (
                    &pubkey[1 + SHRINCS_PUBKEY_SIZE..1 + SHRINCS_PUBKEY_SIZE + p521::PUBKEY_SIZE],
                    &pubkey[1 + SHRINCS_PUBKEY_SIZE + p521::PUBKEY_SIZE..],
                ),
                _ => return None,
            };
            if sig.is_empty() {
                return None;
            }
            let sighash_byte = sig[sig.len() - 1];
            if sighash_byte == crate::taproot::SIGHASH_DEFAULT {
                return None;
            }
            let raw_sig = &sig[..sig.len() - 1];
            let secp_len = if secp_pk.is_empty() {
                0
            } else {
                SECP256K1_SCHNORR_SIGNATURE_SIZE
            };
            let p521_len = if p521_pk.is_empty() {
                0
            } else {
                p521::SIGNATURE_SIZE
            };
            let ecc_len = secp_len + p521_len;
            if raw_sig.len() < ecc_len || !is_shrincs_signature_size(raw_sig.len() - ecc_len) {
                return None;
            }
            let secp_sig = &raw_sig[..secp_len];
            let p521_sig = &raw_sig[secp_len..ecc_len];
            let shrincs_sig = &raw_sig[ecc_len..];
            Some((
                key_version,
                sighash_byte,
                secp_pk,
                p521_pk,
                shrincs_pk,
                secp_sig,
                p521_sig,
                shrincs_sig,
            ))
        }
        _ => None,
    }
}

/// Verify the sequential combiner over `(sighash, secp256k1, P-521, SHRINCS)` for a Delving key.
/// Weakest first: secp256k1 signs `m`, P-521 signs `m || k`, SHRINCS signs `m || k || e` with empty context.
pub fn verify_sequential_combiner(
    sighash: &[u8; 32],
    secp_pk: &[u8],
    p521_pk: &[u8],
    shrincs_pk: &[u8],
    secp_sig: &[u8],
    p521_sig: &[u8],
    shrincs_sig: &[u8],
    #[cfg(feature = "production")] p521_collector: Option<
        &crate::bip348::SchnorrSignatureCollector,
    >,
) -> bool {
    if !secp_pk.is_empty() {
        let Ok(pk): Result<[u8; 32], _> = secp_pk.try_into() else {
            return false;
        };
        let Ok(sig): Result<[u8; 64], _> = secp_sig.try_into() else {
            return false;
        };
        if !crate::secp256k1_backend::verify_schnorr(&sig, sighash, &pk).unwrap_or(false) {
            return false;
        }
    }

    let mut msg = Vec::with_capacity(32 + secp_sig.len() + p521_sig.len());
    msg.extend_from_slice(sighash);
    if !p521_pk.is_empty() {
        msg.extend_from_slice(secp_sig);
        #[cfg(feature = "production")]
        let deferred = p521_collector
            .is_some_and(|collector| collector.collect_p521_delving(&msg, p521_sig, p521_pk));
        #[cfg(not(feature = "production"))]
        let deferred = false;
        if !deferred && !p521::verify_schnorr(&msg, p521_sig, p521_pk) {
            return false;
        }
    }
    if !shrincs_pk.is_empty() {
        msg.extend_from_slice(p521_sig);
        let Ok(pk): Result<[u8; SHRINCS_PUBKEY_SIZE], _> = shrincs_pk.try_into() else {
            return false;
        };
        if !shrincs::verify(&msg, shrincs_sig, &[], &pk) {
            return false;
        }
    }
    true
}
