//! Unified fork activation: table and trait for "is fork X active at height H?".
//!
//! Used by block validation to query activation from a single precomputed table
//! (built by the node from constants, version-bits, and config overrides)
//! without passing per-BIP parameters.

#[cfg(feature = "spec-lock")]
use blvm_spec_lock::spec_locked;

use crate::constants::*;
use crate::types::{ForkId, Network};

/// Trait for querying fork activation at a given height.
///
/// Implemented by `ForkActivationTable` and by `BlockValidationContext` (delegating to its table).
/// Allows validation code to ask "is fork F active?" without depending on a concrete context type.
pub trait IsForkActive {
    /// Returns true if the fork is active at the given block height.
    fn is_fork_active(&self, fork: ForkId, height: u64) -> bool;

    /// Returns true if Hashcover (BIP360 P2MR + `OP_CHECKSHRINCS*`) is active at `height`.
    ///
    /// Default returns `false` (disabled unless explicitly configured).
    #[inline]
    fn is_hashcover_active(&self, _height: u64) -> bool {
        false
    }

    /// Returns true if Delving Bitcoin P2MR (`0xc2` PQC, `0xc4` ECC / P-521, Tripwire) is active at `height`.
    ///
    /// Default returns `false` (disabled unless explicitly configured).
    #[cfg(feature = "p2mr-delving")]
    #[inline]
    fn is_p2mr_delving_active(&self, _height: u64) -> bool {
        false
    }

    /// Returns true if Hashstone (BIP360 P2MR + tapscript leaf `0xc2`) is active at `height`.
    ///
    /// Default returns `false` (disabled unless explicitly configured).
    #[inline]
    fn is_hashstone_active(&self, _height: u64) -> bool {
        false
    }

    /// Returns true if PANIC (BIP360 + CHECKSIGMUX `0xc2` + SHRINCS flag `0x03`) is active at `height`.
    ///
    /// Default returns `false` (disabled unless explicitly configured).
    #[inline]
    fn is_panic_active(&self, _height: u64) -> bool {
        false
    }
}

/// Precomputed activation heights for all built-in forks.
///
/// Fixed-size storage: one field per fork (no HashMap). Built by the node from
/// chain params, version-bits (e.g. BIP54), and config overrides. Consensus only reads.
#[derive(Debug, Clone)]
pub struct ForkActivationTable {
    /// BIP30: active when `height <=` this. Production networks use `u64::MAX`
    /// (always active). The two historical duplicates are exempt by block hash.
    pub bip30_deactivation: u64,
    /// Activation heights (active when height >= value; u64::MAX = never active).
    pub bip16: u64,
    pub bip34: u64,
    pub bip66: u64,
    pub bip65: u64,
    pub bip112: u64,
    pub bip147: u64,
    pub segwit: u64,
    pub taproot: u64,
    pub ctv: u64,
    pub csfs: u64,
    pub bip54: u64,
    /// Hashcover (BIP360 P2MR + `OP_CHECKSHRINCS*`) activation height (`u64::MAX` = disabled).
    pub hashcover: u64,
    /// Delving Bitcoin P2MR (`0xc2`/`0xc4`/Tripwire) activation height (`u64::MAX` = disabled).
    #[cfg(feature = "p2mr-delving")]
    pub p2mr_delving: u64,
    /// Hashstone (Hashcover + P-521 tapscript) activation height (`u64::MAX` = disabled).
    pub hashstone: u64,
    /// PANIC (BIP360 + CHECKSIGMUX + SHRINCS flag `0x03`) activation height (`u64::MAX` = disabled).
    pub panic: u64,
}

impl IsForkActive for ForkActivationTable {
    #[inline]
    fn is_fork_active(&self, fork: ForkId, height: u64) -> bool {
        match fork {
            // No deactivation height. The two historical duplicates are exempt by
            // block hash inside `check_bip30`, not by turning this fork off.
            ForkId::Bip30 => true,
            ForkId::Bip16 => height >= self.bip16,
            ForkId::Bip34 => height >= self.bip34,
            ForkId::Bip66 => height >= self.bip66,
            ForkId::Bip65 => height >= self.bip65,
            ForkId::Bip112 => height >= self.bip112,
            ForkId::Bip147 => height >= self.bip147,
            ForkId::SegWit => height >= self.segwit,
            ForkId::Taproot => height >= self.taproot,
            ForkId::Ctv => self.ctv != u64::MAX && height >= self.ctv,
            ForkId::Csfs => self.csfs != u64::MAX && height >= self.csfs,
            ForkId::Bip54 => self.bip54 != u64::MAX && height >= self.bip54,
        }
    }

    #[inline]
    fn is_hashcover_active(&self, height: u64) -> bool {
        // Hashcover is BIP360 plus OP_CHECKSHRINCS* on leaf 0xc0.
        // Hashstone is BIP360 plus leaf 0xc2, and does not turn CHECKSHRINCS on.
        // Decision: docs/decisions/hashstone-enables-hashcover.md
        self.hashcover != u64::MAX && height >= self.hashcover
    }

    #[cfg(feature = "p2mr-delving")]
    #[inline]
    fn is_p2mr_delving_active(&self, height: u64) -> bool {
        self.p2mr_delving != u64::MAX && height >= self.p2mr_delving
    }

    #[inline]
    fn is_hashstone_active(&self, height: u64) -> bool {
        self.hashstone != u64::MAX && height >= self.hashstone
    }

    #[inline]
    fn is_panic_active(&self, height: u64) -> bool {
        self.panic != u64::MAX && height >= self.panic
    }
}

impl ForkActivationTable {
    /// Build table from network and constants. BIP54 uses per-network constant (u64::MAX by default).
    pub fn from_network(network: Network) -> Self {
        Self::from_network_and_bip54_override(network, None)
    }

    /// Build table from network and optional BIP54 activation override (e.g. from version bits).
    pub fn from_network_and_bip54_override(
        network: Network,
        bip54_activation_override: Option<u64>,
    ) -> Self {
        let (
            bip30_deactivation,
            bip16,
            bip34,
            bip66,
            bip65,
            bip112,
            bip147,
            segwit,
            taproot,
            ctv,
            csfs,
        ) = match network {
            Network::Mainnet => (
                BIP30_DEACTIVATION_MAINNET,
                BIP16_P2SH_ACTIVATION_MAINNET,
                BIP34_ACTIVATION_MAINNET,
                BIP66_ACTIVATION_MAINNET,
                BIP65_ACTIVATION_MAINNET,
                BIP112_CSV_ACTIVATION_MAINNET,
                BIP147_ACTIVATION_MAINNET,
                SEGWIT_ACTIVATION_MAINNET,
                TAPROOT_ACTIVATION_MAINNET,
                if CTV_ACTIVATION_MAINNET == 0 {
                    u64::MAX
                } else {
                    CTV_ACTIVATION_MAINNET
                },
                if CSFS_ACTIVATION_MAINNET == 0 {
                    u64::MAX
                } else {
                    CSFS_ACTIVATION_MAINNET
                },
            ),
            Network::Testnet => (
                BIP30_DEACTIVATION_TESTNET,
                BIP16_P2SH_ACTIVATION_TESTNET,
                BIP34_ACTIVATION_TESTNET,
                BIP66_ACTIVATION_TESTNET,
                BIP65_ACTIVATION_TESTNET,
                BIP112_CSV_ACTIVATION_TESTNET,
                BIP147_ACTIVATION_TESTNET,
                SEGWIT_ACTIVATION_TESTNET,
                TAPROOT_ACTIVATION_TESTNET,
                if CTV_ACTIVATION_TESTNET == 0 {
                    u64::MAX
                } else {
                    CTV_ACTIVATION_TESTNET
                },
                if CSFS_ACTIVATION_TESTNET == 0 {
                    u64::MAX
                } else {
                    CSFS_ACTIVATION_TESTNET
                },
            ),
            Network::Regtest => (
                BIP30_DEACTIVATION_REGTEST,
                BIP16_P2SH_ACTIVATION_REGTEST,
                BIP34_ACTIVATION_REGTEST,
                BIP66_ACTIVATION_REGTEST,
                BIP65_ACTIVATION_REGTEST,
                BIP112_CSV_ACTIVATION_REGTEST,
                // BIP147, SegWit, and Taproot apply at genesis. BIP34, BIP66, BIP65, and BIP112 start at 1.
                // Decision: docs/decisions/regtest-genesis-witness.md
                0,
                0,
                0,
                CTV_ACTIVATION_REGTEST,
                CSFS_ACTIVATION_REGTEST,
            ),
            Network::Signet | Network::Testnet4 => (
                BIP30_DEACTIVATION_REGTEST,
                BIP16_P2SH_ACTIVATION_REGTEST,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                u64::MAX,
                u64::MAX,
            ),
        };

        let bip54 = bip54_activation_override.unwrap_or(match network {
            Network::Mainnet => BIP54_ACTIVATION_MAINNET,
            Network::Testnet => BIP54_ACTIVATION_TESTNET,
            Network::Regtest => BIP54_ACTIVATION_REGTEST,
            Network::Signet | Network::Testnet4 => u64::MAX,
        });

        let hashcover = default_hashcover_activation(network).unwrap_or(u64::MAX);

        Self {
            bip30_deactivation,
            bip16,
            bip34,
            bip66,
            bip65,
            bip112,
            bip147,
            segwit,
            taproot,
            ctv,
            csfs,
            bip54,
            hashcover,
            #[cfg(feature = "p2mr-delving")]
            p2mr_delving: u64::MAX,
            // Disabled on every network until an operator sets a height.
            // Decision: docs/decisions/hashstone-panic-default-off.md
            hashstone: u64::MAX,
            panic: u64::MAX,
        }
    }

    /// Override the Hashcover (BIP360 P2MR + `OP_CHECKSHRINCS*`) activation height.
    /// `None` keeps Hashcover disabled (`u64::MAX`).
    #[inline]
    pub fn with_hashcover_activation(mut self, height: Option<u64>) -> Self {
        self.hashcover = height.unwrap_or(u64::MAX);
        self
    }

    /// Override the Delving Bitcoin P2MR (`0xc2`/`0xc4`/Tripwire) activation height.
    /// `None` keeps Delving P2MR disabled (`u64::MAX`).
    #[cfg(feature = "p2mr-delving")]
    #[inline]
    pub fn with_p2mr_delving_activation(mut self, height: Option<u64>) -> Self {
        self.p2mr_delving = height.unwrap_or(u64::MAX);
        self
    }

    /// Override the Hashstone (Hashcover + P-521 tapscript) activation height.
    /// `None` keeps Hashstone disabled (`u64::MAX`). Hashstone also enables Hashcover rules.
    #[inline]
    pub fn with_hashstone_activation(mut self, height: Option<u64>) -> Self {
        self.hashstone = height.unwrap_or(u64::MAX);
        self
    }

    /// Override the PANIC (BIP360 + CHECKSIGMUX + SHRINCS flag `0x03`) activation height.
    /// `None` keeps PANIC disabled (`u64::MAX`). PANIC enables P2MR and CHECKSIGMUX.
    /// It does not enable `OP_CHECKSHRINCS*`.
    #[inline]
    pub fn with_panic_activation(mut self, height: Option<u64>) -> Self {
        self.panic = height.unwrap_or(u64::MAX);
        self
    }
}

/// Default Hashstone activation height for `network`.
///
/// Hashstone stays disabled on every network until an operator sets a height.
/// The bip-tapscript-c2 draft activates Hashstone at height 1 on regtest; BLVM keeps
/// the same fail-closed default as the node Hashcover path.
///
/// Decision: docs/decisions/hashstone-panic-default-off.md
#[inline]
pub fn default_hashstone_activation(_network: Network) -> Option<u64> {
    None
}

/// Default PANIC activation height for `network`.
///
/// PANIC stays disabled on every network, including default regtest, until an
/// operator sets a height. Do not follow the S9 draft's "regtest always active" line.
///
/// Decision: docs/decisions/hashstone-panic-default-off.md
#[inline]
pub fn default_panic_activation(_network: Network) -> Option<u64> {
    None
}

/// Default Hashcover (BIP360 P2MR + `OP_CHECKSHRINCS*`) activation height for `network`.
///
/// Returns `Some(height)` when enabled by default (`Some(1)` on Regtest, matching
/// `bitcoin-hashcover/bitcoin`), or `None` when disabled by default (Mainnet, Testnet,
/// Testnet4, Signet).
///
/// Decision: docs/decisions/hashcover-regtest-height-one.md
#[inline]
pub fn default_hashcover_activation(network: Network) -> Option<u64> {
    let height = match network {
        Network::Mainnet => HASHCOVER_ACTIVATION_MAINNET,
        Network::Testnet => HASHCOVER_ACTIVATION_TESTNET,
        Network::Regtest => HASHCOVER_ACTIVATION_REGTEST,
        Network::Signet | Network::Testnet4 => u64::MAX,
    };
    (height != u64::MAX).then_some(height)
}

/// Whether Taproot script verification applies at `block_height`.
///
/// When height is unknown (`None`), returns `true` so P2TR-shaped scriptPubKeys still
/// run Taproot verification (callers that know height should pass `Some(h)`).
///
/// Decision: docs/decisions/taproot-unknown-height.md
pub fn taproot_active_at_height(block_height: Option<u64>, network: Network) -> bool {
    block_height
        .map(|h| h >= taproot_activation_height(network))
        .unwrap_or(true)
}

/// Taproot (BIP341) activation height for `network` (mainnet vs testnet3).
#[cfg_attr(feature = "spec-lock", spec_locked("11.2", "TaprootActivationHeight"))]
#[cfg_attr(feature = "spec-lock", blvm_spec_lock::ensures(result == 0 || result == 1 || result == 709632 || result == 2011968))]
#[inline]
pub fn taproot_activation_height(network: Network) -> u64 {
    // if/else (not enum match) so spec-lock Z3 can model control flow with Signet.
    if network == Network::Mainnet {
        TAPROOT_ACTIVATION_MAINNET
    } else if network == Network::Testnet {
        TAPROOT_ACTIVATION_TESTNET
    } else if network == Network::Signet || network == Network::Testnet4 {
        1
    } else {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{ForkId, Network};

    #[test]
    fn fork_table_testnet_matches_primitives() {
        let t = ForkActivationTable::from_network(Network::Testnet);
        assert_eq!(t.bip65, BIP65_ACTIVATION_TESTNET);
        assert_eq!(t.bip112, BIP112_CSV_ACTIVATION_TESTNET);
        assert_eq!(t.bip147, BIP147_ACTIVATION_TESTNET);
        assert_eq!(t.segwit, SEGWIT_ACTIVATION_TESTNET);
        assert_eq!(t.taproot, TAPROOT_ACTIVATION_TESTNET);
    }

    #[test]
    fn taproot_activation_height_matches_table() {
        for net in [
            Network::Mainnet,
            Network::Testnet,
            Network::Regtest,
            Network::Signet,
        ] {
            let h = taproot_activation_height(net);
            let t = ForkActivationTable::from_network(net).taproot;
            assert_eq!(h, t, "{net:?}");
        }
    }

    #[test]
    fn regtest_buried_deployments_start_at_height_one() {
        let table = ForkActivationTable::from_network(Network::Regtest);
        assert_eq!(table.bip34, 1);
        assert_eq!(table.bip66, 1);
        assert_eq!(table.bip65, 1);
        assert_eq!(table.bip112, 1);
        for fork in [ForkId::Bip34, ForkId::Bip66, ForkId::Bip65, ForkId::Bip112] {
            assert!(
                !table.is_fork_active(fork, 0),
                "{fork:?} must not apply to genesis"
            );
            assert!(table.is_fork_active(fork, 1), "{fork:?} starts at height 1");
        }
    }
}
