//! BIP9-style version bits activation.
//!
//! Computes soft-fork activation height from block header version bits so the node
//! can enforce a fork when miners signal (e.g. BIP54) without a fixed activation height.

#[cfg(feature = "spec-lock")]
use blvm_spec_lock::spec_locked;

use crate::types::BlockHeader;

/// BIP9 lock-in period (2016 blocks).
pub const LOCK_IN_PERIOD: u32 = 2016;

/// BIP9 activation threshold (95% of LOCK_IN_PERIOD).
pub const ACTIVATION_THRESHOLD: u32 = 1916;

/// BIP9 requires the top three version bits to be `001`.
/// Core: `VERSIONBITS_TOP_MASK` / `VERSIONBITS_TOP_BITS` in `versionbits.h`.
pub const VERSIONBITS_TOP_MASK: u32 = 0xE000_0000;
pub const VERSIONBITS_TOP_BITS: u32 = 0x2000_0000;

/// BIP9 deployment parameters (bit index and time window).
#[derive(Debug, Clone, Copy)]
pub struct Bip9Deployment {
    /// Version bit index (0–28).
    pub bit: u8,
    /// Start time (Unix timestamp). Before this, state is Defined.
    pub start_time: u64,
    /// Timeout (Unix timestamp). After this, state is Failed.
    pub timeout: u64,
}

/// Returns the BIP54 deployment for mainnet when using version-bits activation.
///
/// Uses bit 15 and no time bounds so that once 95% of blocks in a 2016-block period
/// signal the bit, BIP54 is considered active. If the network assigns a different bit
/// or timeline, pass a custom `Bip9Deployment` to `activation_height_from_headers` instead.
#[cfg_attr(feature = "spec-lock", spec_locked("5.4.9", "Bip54DeploymentMainnet"))]
#[cfg_attr(feature = "spec-lock", blvm_spec_lock::ensures(result.bit == 15))]
pub fn bip54_deployment_mainnet() -> Bip9Deployment {
    Bip9Deployment {
        bit: 15,
        start_time: 0,
        timeout: u64::MAX,
    }
}

/// Returns the BIP54 deployment for testnet3.
///
/// Testnet uses the same bit index but no timeout restriction so IBD can run
/// on any version-bits signalling period without artificial expiry.
#[cfg_attr(feature = "spec-lock", spec_locked("5.4.9", "Bip54DeploymentTestnet"))]
#[cfg_attr(feature = "spec-lock", blvm_spec_lock::ensures(result.bit == 15))]
pub fn bip54_deployment_testnet() -> Bip9Deployment {
    Bip9Deployment {
        bit: 15,
        start_time: 0,
        timeout: u64::MAX,
    }
}

/// Returns the BIP54 deployment for regtest.
///
/// Regtest activates immediately (bit 15, no time window) so tests using
/// regtest blocks with the BIP54 bit set pass version-bits scanning.
#[cfg_attr(feature = "spec-lock", spec_locked("5.4.9", "Bip54DeploymentRegtest"))]
#[cfg_attr(feature = "spec-lock", blvm_spec_lock::ensures(result.bit == 15))]
pub fn bip54_deployment_regtest() -> Bip9Deployment {
    Bip9Deployment {
        bit: 15,
        start_time: 0,
        timeout: u64::MAX,
    }
}

/// Returns the appropriate BIP54 deployment for `network`.
///
/// Prefer this over the network-specific variants so that parallel-IBD and block
/// processing automatically use the right deployment table.
#[cfg_attr(
    feature = "spec-lock",
    spec_locked("5.4.9", "Bip54DeploymentForNetwork")
)]
#[cfg_attr(feature = "spec-lock", blvm_spec_lock::ensures(result.bit == 15))]
pub fn bip54_deployment_for_network(network: &crate::types::Network) -> Bip9Deployment {
    // if/else (not enum match) so spec-lock Z3 can model control flow with Signet.
    if *network == crate::types::Network::Mainnet {
        bip54_deployment_mainnet()
    } else if *network == crate::types::Network::Testnet {
        bip54_deployment_testnet()
    } else {
        bip54_deployment_regtest()
    }
}

/// Computes the activation height for a BIP9 deployment from recent block headers.
///
/// * `headers` – Last N block headers (oldest first), typically the 2016 blocks before the
///   block we are validating. Must be the period ending at `current_height - 1`.
/// * `current_height` – Height of the block we are validating.
/// * `current_time` – Network time (Unix timestamp) for start/timeout checks.
/// * `deployment` – BIP9 deployment (bit, start_time, timeout).
///
/// Returns `Some(activation_height)` when the last `LOCK_IN_PERIOD` headers (the retarget
/// window ending at `current_height - 1`) show ≥[`ACTIVATION_THRESHOLD`] BIP9 signals for
/// `deployment.bit`. A header signals only when `bit` is in 0..29 and
/// `(version & VERSIONBITS_TOP_MASK) == VERSIONBITS_TOP_BITS` and that bit is set.
/// Then `activation_height = (period_index + 2) * 2016` where
/// `period_index = (current_height - 1) / 2016` (BIP9: ACTIVE at start of period `period_index + 2`).
///
/// This does **not** mean rules are active at `current_height` yet; use
/// `bip_validation::is_bip54_active_at(height, network, Some(activation_height))` for that.
///
/// When scanning the chain sequentially, merge multiple `Some(h)` values with `h.min(...)` so
/// an earlier period’s lock-in (smaller activation height) is not overwritten by a later window’s
/// larger computed height (see `merge_bip54_activation_candidate`).
#[cfg_attr(
    feature = "spec-lock",
    spec_locked("5.4.9", "ActivationHeightFromVersionBits")
)]
pub fn activation_height_from_headers<H: AsRef<BlockHeader>>(
    headers: &[H],
    current_height: u64,
    current_time: u64,
    deployment: &Bip9Deployment,
) -> Option<u64> {
    if deployment.start_time >= deployment.timeout {
        return None;
    }
    if current_time < deployment.start_time || current_time >= deployment.timeout {
        return None;
    }
    if headers.len() < LOCK_IN_PERIOD as usize {
        return None;
    }

    let mut count = 0u32;
    let window = &headers[headers.len() - LOCK_IN_PERIOD as usize..];
    for h in window {
        // Low 32 bits are the wire version. BIP9 ignores a set deployment bit
        // unless the top three bits are 001. Bits 29..31 are the prefix, not signals.
        let v = h.as_ref().version as u32;
        if deployment.bit < 29
            && (v & VERSIONBITS_TOP_MASK) == VERSIONBITS_TOP_BITS
            && ((v >> deployment.bit) & 1) != 0
        {
            count += 1;
        }
    }
    if count < ACTIVATION_THRESHOLD {
        return None;
    }

    // Lock-in detected for the period ending at (current_height - 1).
    // BIP9: ACTIVE for all blocks after the LOCKED_IN retarget period. So if period p
    // had ≥95%, we are LOCKED_IN at start of period p+1 and ACTIVE at start of period p+2.
    // period_index p = (current_height - 1) / 2016; activation = (p + 2) * 2016.
    let period_end = current_height.saturating_sub(1);
    let period_index = period_end / LOCK_IN_PERIOD as u64;
    // For `current_height` near u64::MAX, `(period_index + 2) * 2016` can overflow u64.
    let activation_height = (period_index + 2).checked_mul(LOCK_IN_PERIOD as u64)?;

    Some(activation_height)
}

/// Combine a running BIP54/version-bits activation height with a new candidate from
/// [`activation_height_from_headers`]. Keeps the **minimum** (earliest) height.
#[inline]
pub fn merge_bip54_activation_candidate(
    previous: Option<u64>,
    candidate: Option<u64>,
) -> Option<u64> {
    match (previous, candidate) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::BlockHeader;

    fn header(version: i64) -> BlockHeader {
        BlockHeader {
            version,
            prev_block_hash: [0u8; 32],
            merkle_root: [0u8; 32],
            timestamp: 0,
            bits: 0x1d00ffff,
            nonce: 0,
        }
    }

    /// BIP9 signaling version: prefix `001` plus deployment `bit`.
    fn signaling_version(bit: u8) -> i64 {
        i64::from(VERSIONBITS_TOP_BITS | (1u32 << bit))
    }

    #[test]
    fn disabled_deployment_returns_none() {
        let dep = Bip9Deployment {
            bit: 0,
            start_time: 100,
            timeout: 100,
        };
        let headers: Vec<BlockHeader> = (0..2016).map(|_| header(1)).collect();
        assert!(activation_height_from_headers(&headers, 4032, 150, &dep).is_none());
    }

    #[test]
    fn active_after_lockin() {
        let dep = Bip9Deployment {
            bit: 0,
            start_time: 0,
            timeout: u64::MAX,
        };
        // 2016 headers with the BIP9 prefix and bit 0 set.
        let headers: Vec<BlockHeader> = (0..2016).map(|_| header(signaling_version(0))).collect();
        // Period 1 ends at 4031: lock-in → ACTIVE from height 6048 onward.
        assert_eq!(
            activation_height_from_headers(&headers, 4032, 1, &dep),
            Some(6048)
        );
        // Period 2 window at H=6048: alone this implies activation 8064; IBD merges with min(6048, …).
        assert_eq!(
            activation_height_from_headers(&headers, 6048, 1, &dep),
            Some(8064)
        );
        assert_eq!(
            merge_bip54_activation_candidate(
                activation_height_from_headers(&headers, 4032, 1, &dep),
                activation_height_from_headers(&headers, 6048, 1, &dep),
            ),
            Some(6048)
        );
    }

    #[test]
    fn not_active_before_activation_height() {
        let dep = Bip9Deployment {
            bit: 0,
            start_time: 0,
            timeout: u64::MAX,
        };
        let headers: Vec<BlockHeader> = (0..2016).map(|_| header(signaling_version(0))).collect();
        let act = activation_height_from_headers(&headers, 4031, 1, &dep);
        assert_eq!(act, Some(6048));
        assert!(
            !crate::bip_validation::is_bip54_active_at(4031, crate::types::Network::Mainnet, act),
            "override height must not activate BIP54 before that height"
        );
    }

    #[test]
    fn huge_current_height_does_not_panic() {
        let dep = Bip9Deployment {
            bit: 0,
            start_time: 0,
            timeout: u64::MAX,
        };
        let headers: Vec<BlockHeader> = (0..2016).map(|_| header(signaling_version(0))).collect();
        assert!(activation_height_from_headers(&headers, u64::MAX, 1, &dep).is_none());
    }

    #[test]
    fn version_one_does_not_signal() {
        let dep = Bip9Deployment {
            bit: 0,
            start_time: 0,
            timeout: u64::MAX,
        };
        // Version 1 has bit 0 set and top bits 000. BIP9 does not count it.
        let headers: Vec<BlockHeader> = (0..2016).map(|_| header(1)).collect();
        assert!(activation_height_from_headers(&headers, 4032, 1, &dep).is_none());
    }

    #[test]
    fn bip54_bit_without_prefix_does_not_lock_in() {
        let dep = bip54_deployment_mainnet();
        let headers: Vec<BlockHeader> = (0..2016).map(|_| header(1i64 << 15)).collect();
        assert!(activation_height_from_headers(&headers, 4032, 1, &dep).is_none());
    }

    #[test]
    fn last_period_wins_when_the_slice_is_longer_than_2016() {
        let dep = Bip9Deployment {
            bit: 0,
            start_time: 0,
            timeout: u64::MAX,
        };
        let mut headers: Vec<BlockHeader> = (0..2016).map(|_| header(1)).collect();
        headers.extend((0..2016).map(|_| header(signaling_version(0))));
        assert_eq!(
            activation_height_from_headers(&headers, 4032, 1, &dep),
            Some(6048)
        );
    }

    #[test]
    fn bip54_prefix_and_bit_locks_in() {
        let dep = bip54_deployment_mainnet();
        let headers: Vec<BlockHeader> = (0..2016).map(|_| header(signaling_version(15))).collect();
        assert_eq!(
            activation_height_from_headers(&headers, 4032, 1, &dep),
            Some(6048)
        );
    }
}
