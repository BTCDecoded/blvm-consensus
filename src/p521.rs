//! Verification of Schnorr signatures over the NIST curve P-521 (`secp521r1`).
//!
//! Two schemes share this curve arithmetic. They do not verify each other's signatures.
//!
//! Delving / SHRINCSnet (`shrincsnet/bitcoin-dev` `52785a92f5cb`):
//! - Public keys are 66-byte big-endian X coordinates of points with even Y coordinate.
//! - Signatures are 132 bytes: 66-byte big-endian `r` followed by 66-byte big-endian `s`.
//! - Challenge: `e = int(SHA512(SHA512(tag) || SHA512(tag) || r || P || m))` with tag
//!   `"P521Schnorr/challenge"`. Since `n > 2^512`, `e < n` without reduction.
//! - Verification checks `R = s*G - e*P` is not infinity, has even Y, and `x(R) == r`.
//!
//! Hashstone tapscript (`rbitcoin-org/bips` `p521-tapscript` `e763b36e`, `bip-p521-schnorr`):
//! - packed66 keys and nonce points, y parity in bit 7 of byte 0.
//! - Challenge is libp521/v4 SHAKE256 over a framed transcript, tag `schnorr/challenge`.
//! - Verification checks `s*G == R + e*P`.
//!
//! Curve arithmetic lives in `blvm-secp521r1`. This module keeps the consensus
//! API and the spec-lock markers.

#[cfg(feature = "spec-lock")]
use blvm_spec_lock::spec_locked;

/// Size of a P-521 field element, coordinate, or scalar: `ceil(521 / 8)`.
pub const ELEMENT_SIZE: usize = blvm_secp521r1::ELEMENT_SIZE;
/// Size of an x-only P-521 public key.
pub const PUBKEY_SIZE: usize = blvm_secp521r1::PUBKEY_SIZE;
/// Size of a P-521 Schnorr signature (`r || s`).
pub const SIGNATURE_SIZE: usize = blvm_secp521r1::SIGNATURE_SIZE;
/// BIP342 `key_version` for Hashstone packed66 Schnorr.
pub const TAPSCRIPT_KEY_VERSION: u8 = blvm_secp521r1::TAPSCRIPT_KEY_VERSION;

/// Orange Paper §11.6.5 `P521Packed66PubkeySize`.
#[inline]
#[cfg_attr(feature = "spec-lock", spec_locked("11.6.5", "P521Packed66PubkeySize"))]
pub const fn packed66_pubkey_size() -> usize {
    PUBKEY_SIZE
}

/// Orange Paper §11.6.5 `P521SignatureSize`.
#[inline]
#[cfg_attr(feature = "spec-lock", spec_locked("11.6.5", "P521SignatureSize"))]
pub const fn packed66_signature_size() -> usize {
    SIGNATURE_SIZE
}

/// Orange Paper §11.6.5 `P521KeyVersion`.
#[inline]
#[cfg_attr(feature = "spec-lock", spec_locked("11.6.5", "P521KeyVersion"))]
pub const fn tapscript_key_version() -> u8 {
    TAPSCRIPT_KEY_VERSION
}

/// Whether `pubkey` is a valid 66-byte big-endian X coordinate on P-521.
pub fn is_valid_pubkey(pubkey: &[u8]) -> bool {
    blvm_secp521r1::delving::is_valid_pubkey(pubkey)
}

/// Verify a P-521 Schnorr signature `(r || s)` of `message` under x-only `pubkey`.
pub fn verify_schnorr(message: &[u8], sig: &[u8], pubkey: &[u8]) -> bool {
    blvm_secp521r1::delving::verify(message, sig, pubkey)
}

/// Decode a bip-p521-schnorr packed66 point. `x = 0` is a valid curve point.
pub fn decode_packed66(enc: &[u8]) -> bool {
    blvm_secp521r1::encoding::decode_packed66(enc)
}

/// Verify a Hashstone / bip-p521-schnorr packed66 signature over `message`.
///
/// `pubkey` is 66 bytes, `sig` is 132 bytes (`R_packed66 || s`). Messages of any
/// length are accepted. This is not the Delving x-only SHA-512 scheme.
#[cfg_attr(feature = "spec-lock", spec_locked("11.6.5", "P521Verify"))]
pub fn verify_packed66_schnorr(message: &[u8], sig: &[u8], pubkey: &[u8]) -> bool {
    blvm_secp521r1::schnorr::verify(message, sig, pubkey)
}

/// Batch-verify Hashstone packed66 signatures.
///
/// Same accept/reject result as verifying each triple with
/// [`verify_packed66_schnorr`]. A length mismatch or an empty-versus-nonempty
/// disagreement returns false. This is not the Delving batch.
pub fn verify_packed66_schnorr_batch(
    messages: &[&[u8]],
    sigs: &[&[u8]],
    pubkeys: &[&[u8]],
) -> bool {
    blvm_secp521r1::schnorr::verify_batch(messages, sigs, pubkeys)
}

/// Batch-verify Delving x-only signatures.
///
/// Same accept/reject result as verifying each triple with [`verify_schnorr`].
/// This is not the Hashstone packed66 batch.
pub fn verify_schnorr_batch(messages: &[&[u8]], sigs: &[&[u8]], pubkeys: &[&[u8]]) -> bool {
    blvm_secp521r1::delving::verify_batch(messages, sigs, pubkeys)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn secret(tag: u8) -> [u8; 66] {
        let mut sk = [0u8; 66];
        sk[1] = tag;
        sk[65] = tag.wrapping_add(3);
        sk
    }

    #[test]
    fn packed66_batch_matches_single_verify() {
        let msg_a = b"p521-batch-a";
        let msg_b = b"p521-batch-b";
        let sk_a = secret(1);
        let sk_b = secret(2);
        let pk_a = blvm_secp521r1::schnorr::pubkey_from_secret(&sk_a).unwrap();
        let pk_b = blvm_secp521r1::schnorr::pubkey_from_secret(&sk_b).unwrap();
        let sig_a = blvm_secp521r1::schnorr::sign(msg_a, &sk_a, &[9u8; 32]).unwrap();
        let sig_b = blvm_secp521r1::schnorr::sign(msg_b, &sk_b, &[8u8; 32]).unwrap();
        assert!(verify_packed66_schnorr(msg_a, &sig_a, &pk_a));
        assert!(verify_packed66_schnorr(msg_b, &sig_b, &pk_b));
        assert!(verify_packed66_schnorr_batch(
            &[msg_a, msg_b],
            &[&sig_a, &sig_b],
            &[&pk_a, &pk_b],
        ));
        let mut bad = sig_b;
        bad[131] ^= 1;
        assert!(!verify_packed66_schnorr_batch(
            &[msg_a, msg_b],
            &[&sig_a, &bad],
            &[&pk_a, &pk_b],
        ));
    }

    #[cfg(feature = "production")]
    #[test]
    fn deferred_packed66_batch_accepts_valid_and_rejects_invalid() {
        let msg = [7u8; 32];
        let sk = secret(4);
        let pk = blvm_secp521r1::schnorr::pubkey_from_secret(&sk).unwrap();
        let sig = blvm_secp521r1::schnorr::sign(&msg, &sk, &[1u8; 32]).unwrap();
        let collector = crate::bip348::SchnorrSignatureCollector::new();
        assert!(collector.collect_p521_packed66(&msg, &sig, &pk));
        assert_eq!(collector.verify_p521_batches().unwrap(), true);
        let mut bad = sig;
        bad[10] ^= 0x40;
        let collector = crate::bip348::SchnorrSignatureCollector::new();
        assert!(collector.collect_p521_packed66(&msg, &bad, &pk));
        assert_eq!(collector.verify_p521_batches().unwrap(), false);
    }
}
