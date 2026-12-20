//! CHECKSIGMUX (leaf `0xc2`) and PANIC (SHRINCS flag `0x03`).
//!
//! Spec pins: S9 PANIC draft 0.3.1, S10 CHECKSIGMUX leaf `0xc2`, S11 flag `0x02`.
//! Where S9 and a referenced document differ, the referenced document governs.
//! S9 follows S10 on BIP340 signatures: 65 bytes, nonzero `hash_type`.

#[cfg(feature = "spec-lock")]
use blvm_spec_lock::spec_locked;

/// CHECKSIGMUX leaf version.
pub const LEAF_VERSION_CSMUX: u8 = 0xc2;

/// BIP340 scheme flag.
pub const FLAG_SCHNORR: u8 = 0x02;

/// SHRINCS scheme flag. Reserved unless `SCRIPT_VERIFY_PANIC` is set.
pub const FLAG_SHRINCS: u8 = 0x03;

/// BIP340 verification cost in a `0xc2` leaf.
pub const COST_SCHNORR: i64 = 50;

/// Orange Paper §11.6.6 `CsmuxLeafVersion`.
#[inline]
#[cfg_attr(feature = "spec-lock", spec_locked("11.6.6", "CsmuxLeafVersion"))]
pub const fn leaf_version() -> u8 {
    LEAF_VERSION_CSMUX
}

/// Orange Paper §11.6.6 `CsmuxSchnorrFlag`.
#[inline]
#[cfg_attr(feature = "spec-lock", spec_locked("11.6.6", "CsmuxSchnorrFlag"))]
pub const fn schnorr_flag() -> u8 {
    FLAG_SCHNORR
}

/// Orange Paper §11.6.6 `PanicShrincsFlag`.
#[inline]
#[cfg_attr(feature = "spec-lock", spec_locked("11.6.6", "PanicShrincsFlag"))]
pub const fn shrincs_flag() -> u8 {
    FLAG_SHRINCS
}

/// Orange Paper §11.6.6 `CsmuxElementLimit`.
#[inline]
#[cfg_attr(feature = "spec-lock", spec_locked("11.6.6", "CsmuxElementLimit"))]
pub const fn element_limit() -> usize {
    crate::constants::MAX_SHRINCS_SCRIPT_ELEMENT_SIZE
}

/// BIP341 hash types allowed by CHECKSIGMUX. `SIGHASH_DEFAULT` is invalid.
#[inline]
pub fn is_csmux_sighash(hash_type: u8) -> bool {
    hash_type != crate::taproot::SIGHASH_DEFAULT
        && crate::taproot::is_valid_taproot_sighash(hash_type)
}

/// Split `signature_data || hash_type`. Empty signatures are handled by the caller.
pub fn split_csmux_signature(signature: &[u8]) -> Option<(&[u8], u8)> {
    if signature.is_empty() {
        return None;
    }
    let hash_type = signature[signature.len() - 1];
    if !is_csmux_sighash(hash_type) {
        return None;
    }
    Some((&signature[..signature.len() - 1], hash_type))
}
