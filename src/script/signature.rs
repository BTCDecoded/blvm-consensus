//! ECDSA signature verification for script execution.
//!
//! BIP66 strict DER, BIP62 LOW_S, assumevalid optimization.
//! Supports two backends (exactly one must be enabled):
//!   - `blvm-secp256k1`: pure-Rust, no FFI, handles compressed and uncompressed pubkeys
//!   - `secp256k1-fallback`: crates.io secp256k1 0.28 (libsecp256k1 FFI)

use crate::error::Result;
use crate::types::Natural;

use super::SigVersion;

// ---------- backend-specific imports & thread-local context ----------

#[cfg(all(feature = "secp256k1-fallback", not(feature = "blvm-secp256k1")))]
use secp256k1::Secp256k1;

/// Opaque secp context type. Under `blvm-secp256k1` (default) this is a zero-sized placeholder;
/// under `secp256k1-fallback` (and NOT `blvm-secp256k1`) it is `secp256k1::Secp256k1<All>`.
/// Callers treat it identically — they pass it to `verify_signature` which ignores / uses it.
/// When both features are active `blvm-secp256k1` takes priority.
#[cfg(all(feature = "secp256k1-fallback", not(feature = "blvm-secp256k1")))]
pub(crate) type SecpCtx = secp256k1::Secp256k1<secp256k1::All>;

#[cfg(not(all(feature = "secp256k1-fallback", not(feature = "blvm-secp256k1"))))]
#[derive(Default, Clone, Copy)]
pub(crate) struct SecpCtx;

/// Construct a fresh context.
pub(crate) fn new_secp() -> SecpCtx {
    #[cfg(all(feature = "secp256k1-fallback", not(feature = "blvm-secp256k1")))]
    {
        secp256k1::Secp256k1::new()
    }
    #[cfg(not(all(feature = "secp256k1-fallback", not(feature = "blvm-secp256k1"))))]
    {
        SecpCtx
    }
}

use std::thread_local;

thread_local! {
    static SECP256K1_CONTEXT: SecpCtx = new_secp();
}

/// Run a closure with the thread-local context (avoids repeated allocation under secp256k1-fallback).
pub(crate) fn with_secp_context<F, R>(f: F) -> R
where
    F: FnOnce(&SecpCtx) -> R,
{
    SECP256K1_CONTEXT.with(f)
}

// ---------- core verifier ----------

/// secp256k1 order / 2, big-endian. S above this is high.
const SECP256K1_HALF_ORDER: [u8; 32] = [
    0x7f, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
    0x5d, 0x57, 0x6e, 0x73, 0x57, 0xa4, 0x50, 0x1d, 0xdf, 0xe9, 0x2f, 0x46, 0x68, 0x1b, 0x20, 0xa0,
];

fn encoding_requires_der(flags: u32) -> bool {
    flags
        & (super::flags::SCRIPT_VERIFY_DERSIG
            | super::flags::SCRIPT_VERIFY_LOW_S
            | super::flags::SCRIPT_VERIFY_STRICTENC)
        != 0
}

fn is_compressed_pubkey(pubkey_bytes: &[u8]) -> bool {
    pubkey_bytes.len() == 33
        && (pubkey_bytes[0] == crate::SECP256K1_PUBKEY_COMPRESSED_EVEN
            || pubkey_bytes[0] == crate::SECP256K1_PUBKEY_COMPRESSED_ODD)
}

/// True when a strict-DER signature has S <= n/2. Non-DER returns false.
fn is_low_s(signature_bytes: &[u8]) -> Result<bool> {
    if !crate::bip_validation::is_strict_der(signature_bytes)? {
        return Ok(false);
    }
    let len_r = signature_bytes[3] as usize;
    let len_s = signature_bytes[5 + len_r] as usize;
    let s_bytes = &signature_bytes[6 + len_r..6 + len_r + len_s];
    let mut s = s_bytes;
    while s.len() > 1 && s[0] == 0 {
        s = &s[1..];
    }
    if s.len() > 32 {
        return Ok(false);
    }
    let mut padded = [0u8; 32];
    padded[32 - s.len()..].copy_from_slice(s);
    Ok(padded <= SECP256K1_HALF_ORDER)
}

/// Core `CheckSignatureEncoding`. An empty signature is valid encoding.
pub(crate) fn check_signature_encoding(flags: u32, signature_bytes: &[u8]) -> Result<()> {
    if signature_bytes.is_empty() {
        return Ok(());
    }
    if encoding_requires_der(flags) && !crate::bip_validation::is_strict_der(signature_bytes)? {
        return Err(crate::error::ConsensusError::ScriptErrorWithCode {
            code: crate::error::ScriptErrorCode::SigDer,
            message: "non-DER signature".into(),
        });
    }
    if flags & super::flags::SCRIPT_VERIFY_LOW_S != 0 && !is_low_s(signature_bytes)? {
        return Err(crate::error::ConsensusError::ScriptErrorWithCode {
            code: crate::error::ScriptErrorCode::SigHighS,
            message: "signature is high-S".into(),
        });
    }
    if flags & super::flags::SCRIPT_VERIFY_STRICTENC != 0 {
        let sighash_byte = signature_bytes[signature_bytes.len() - 1];
        let base_sighash = sighash_byte & !crate::taproot::SIGHASH_ANYONECANPAY;
        if !(crate::taproot::SIGHASH_ALL..=crate::taproot::SIGHASH_SINGLE).contains(&base_sighash) {
            return Err(crate::error::ConsensusError::ScriptErrorWithCode {
                code: crate::error::ScriptErrorCode::SigHashType,
                message: "undefined sighash type under STRICTENC".into(),
            });
        }
    }
    Ok(())
}

/// Core `EvalChecksig` encoding: signature first, then public key.
/// An empty signature is valid encoding; the public key is still checked.
pub(crate) fn check_eval_checksig_encoding(
    flags: u32,
    signature_bytes: &[u8],
    pubkey_bytes: &[u8],
    sigversion: SigVersion,
) -> Result<()> {
    check_signature_encoding(flags, signature_bytes)?;
    check_pubkey_encoding(flags, pubkey_bytes, sigversion)
}

/// Core `CheckPubKeyEncoding`.
pub(crate) fn check_pubkey_encoding(
    flags: u32,
    pubkey_bytes: &[u8],
    sigversion: SigVersion,
) -> Result<()> {
    reject_strictenc_pubkey(flags, pubkey_bytes)?;
    if flags & super::flags::SCRIPT_VERIFY_WITNESS_PUBKEYTYPE != 0
        && sigversion == SigVersion::WitnessV0
        && !is_compressed_pubkey(pubkey_bytes)
    {
        return Err(crate::error::ConsensusError::ScriptErrorWithCode {
            code: crate::error::ScriptErrorCode::WitnessPubkeyType,
            message: "witness v0 public key must be compressed".into(),
        });
    }
    Ok(())
}

#[allow(dead_code)]
pub(crate) fn reject_strictenc(flags: u32, sighash_byte: u8, pubkey_bytes: &[u8]) -> Result<()> {
    if flags & super::flags::SCRIPT_VERIFY_STRICTENC == 0 {
        return Ok(());
    }
    let base_sighash = sighash_byte & !crate::taproot::SIGHASH_ANYONECANPAY;
    if !(crate::taproot::SIGHASH_ALL..=crate::taproot::SIGHASH_SINGLE).contains(&base_sighash) {
        return Err(crate::error::ConsensusError::ScriptErrorWithCode {
            code: crate::error::ScriptErrorCode::SigHashType,
            message: "undefined sighash type under STRICTENC".into(),
        });
    }
    reject_strictenc_pubkey(flags, pubkey_bytes)?;
    Ok(())
}

pub(crate) fn reject_strictenc_pubkey(flags: u32, pubkey_bytes: &[u8]) -> Result<()> {
    if flags & super::flags::SCRIPT_VERIFY_STRICTENC == 0 {
        return Ok(());
    }
    let compressed = pubkey_bytes.len() == 33
        && (pubkey_bytes[0] == crate::SECP256K1_PUBKEY_COMPRESSED_EVEN
            || pubkey_bytes[0] == crate::SECP256K1_PUBKEY_COMPRESSED_ODD);
    let uncompressed =
        pubkey_bytes.len() == 65 && pubkey_bytes[0] == crate::SECP256K1_PUBKEY_UNCOMPRESSED;
    if !compressed && !uncompressed {
        return Err(crate::error::ConsensusError::ScriptErrorWithCode {
            code: crate::error::ScriptErrorCode::PubkeyType,
            message: "public key is not compressed or uncompressed under STRICTENC".into(),
        });
    }
    Ok(())
}

/// STRICTENC requires a DER signature and a defined hashtype. An empty signature
/// is a failed check, not an encoding error.
#[allow(dead_code)]
pub(crate) fn reject_strictenc_signature(flags: u32, signature_bytes: &[u8]) -> Result<()> {
    if flags & super::flags::SCRIPT_VERIFY_STRICTENC == 0 || signature_bytes.is_empty() {
        return Ok(());
    }
    if !crate::bip_validation::is_strict_der(signature_bytes)? {
        return Err(crate::error::ConsensusError::ScriptErrorWithCode {
            code: crate::error::ScriptErrorCode::SigDer,
            message: "non-DER signature under STRICTENC".into(),
        });
    }
    let sighash_byte = signature_bytes[signature_bytes.len() - 1];
    let base_sighash = sighash_byte & !crate::taproot::SIGHASH_ANYONECANPAY;
    if !(crate::taproot::SIGHASH_ALL..=crate::taproot::SIGHASH_SINGLE).contains(&base_sighash) {
        return Err(crate::error::ConsensusError::ScriptErrorWithCode {
            code: crate::error::ScriptErrorCode::SigHashType,
            message: "undefined sighash type under STRICTENC".into(),
        });
    }
    Ok(())
}

/// Verify ECDSA signature.
/// BIP66: strict DER. BIP62: LOW_S, STRICTENC.
/// The `_secp` parameter is accepted for call-site uniformity but is ignored when
/// the `blvm-secp256k1` backend is active.
#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_signature(
    _secp: &SecpCtx,
    pubkey_bytes: &[u8],
    signature_bytes: &[u8],
    sighash: &[u8; 32],
    flags: u32,
    height: Natural,
    network: crate::types::Network,
    sigversion: SigVersion,
) -> Result<bool> {
    let _ = (height, network);
    check_pubkey_encoding(flags, pubkey_bytes, sigversion)?;
    if signature_bytes.is_empty() {
        return Ok(false);
    }
    check_signature_encoding(flags, signature_bytes)?;
    let sig_len = signature_bytes.len();
    let der_sig = &signature_bytes[..sig_len - 1];

    let strict_der = encoding_requires_der(flags);
    let enforce_low_s = flags & super::flags::SCRIPT_VERIFY_LOW_S != 0;

    #[cfg(feature = "blvm-secp256k1")]
    {
        return Ok(blvm_secp256k1::ecdsa::verify_ecdsa_direct(
            der_sig,
            pubkey_bytes,
            sighash,
            strict_der,
            enforce_low_s,
        )
        .unwrap_or(false));
    }

    #[cfg(all(feature = "secp256k1-fallback", not(feature = "blvm-secp256k1")))]
    {
        use secp256k1::{PublicKey, ecdsa::Signature};

        let signature = if strict_der {
            match Signature::from_der(der_sig) {
                Ok(sig) => sig,
                Err(_) => {
                    return Err(crate::error::ConsensusError::ScriptErrorWithCode {
                        code: crate::error::ScriptErrorCode::SigDer,
                        message: "non-DER signature".into(),
                    });
                }
            }
        } else {
            match Signature::from_der_lax(der_sig) {
                Ok(sig) => sig,
                Err(_) => return Ok(false),
            }
        };

        if enforce_low_s {
            let before = signature.serialize_compact();
            let mut normalized = signature;
            normalized.normalize_s();
            if before != normalized.serialize_compact() {
                return Err(crate::error::ConsensusError::ScriptErrorWithCode {
                    code: crate::error::ScriptErrorCode::SigHighS,
                    message: "signature is high-S".into(),
                });
            }
        }

        let pubkey = match PublicKey::from_slice(pubkey_bytes) {
            Ok(pk) => pk,
            Err(_) => return Ok(false),
        };

        let normalized_signature = if enforce_low_s {
            signature
        } else {
            let mut s = signature;
            s.normalize_s();
            s
        };

        let sig_compact = normalized_signature.serialize_compact();
        let pk_compressed = pubkey.serialize();
        return crate::secp256k1_backend::verify_ecdsa(sighash, &sig_compact, &pk_compressed);
    }

    #[allow(unreachable_code)]
    Ok(false)
}

/// Verify pre-extracted ECDSA (P2PKH/P2PK) inline without re-parsing script_sig.
#[cfg(feature = "production")]
pub fn verify_pre_extracted_ecdsa(
    pubkey_bytes: &[u8],
    signature_bytes: &[u8],
    sighash: &[u8; 32],
    flags: u32,
    height: Natural,
    network: crate::types::Network,
) -> Result<bool> {
    with_secp_context(|secp| {
        verify_signature(
            secp,
            pubkey_bytes,
            signature_bytes,
            sighash,
            flags,
            height,
            network,
            SigVersion::Base,
        )
    })
}

#[cfg(feature = "production")]
pub fn batch_verify_signatures(
    verification_tasks: &[(&[u8], &[u8], [u8; 32])],
    flags: u32,
    height: Natural,
    network: crate::types::Network,
    sigversion: SigVersion,
) -> Result<Vec<bool>> {
    #[cfg(feature = "profile")]
    let _t0 = std::time::Instant::now();

    if verification_tasks.is_empty() {
        #[cfg(feature = "profile")]
        crate::script_profile::add_multisig_ns(_t0.elapsed().as_nanos() as u64);
        return Ok(Vec::new());
    }

    // Serial verification. The previous rayon `par_iter` path was a
    // hidden hotspot: it fires inside script execution (per OP_CHECKMULTISIG), and IBD
    // runs N script verifiers in parallel on N worker threads. Each multisig opcode
    // pushed up to 20 sig-checks into the global rayon pool, oversubscribing the CPU
    // and causing IBD workers to stall waiting for their own rayon tasks. CHECKMULTISIG
    // caps at 20 sigs so serial cost is small relative to the per-worker thread budget.
    let mut results = Vec::with_capacity(verification_tasks.len());
    with_secp_context(|secp| -> Result<()> {
        for (pubkey_bytes, signature_bytes, sighash) in verification_tasks {
            let result = verify_signature(
                secp,
                pubkey_bytes,
                signature_bytes,
                sighash,
                flags,
                height,
                network,
                sigversion,
            )?;
            results.push(result);
        }
        Ok(())
    })?;
    #[cfg(feature = "profile")]
    crate::script_profile::add_multisig_ns(_t0.elapsed().as_nanos() as u64);
    Ok(results)
}
