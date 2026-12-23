//! Script verification flags (Orange Paper §5.2; BIP62/BIP66/BIP147/BIP341).
//!
//! These constants map to consensus `SCRIPT_VERIFY_*` flag bits.
//! Divergence from the Orange Paper values is a consensus bug.

/// No flags — bare pubkey / standard evaluation.
pub const SCRIPT_VERIFY_NONE: u32 = 0;

/// Evaluate P2SH subscripts (BIP16).
pub const SCRIPT_VERIFY_P2SH: u32 = 1 << 0; // 0x0001

/// Require DER-encoded signatures (BIP66 stricter encoding).
pub const SCRIPT_VERIFY_STRICTENC: u32 = 1 << 1; // 0x0002

/// Enforce strict DER signature encoding (BIP66).
pub const SCRIPT_VERIFY_DERSIG: u32 = 1 << 2; // 0x0004

/// Enforce low-S signature requirement (BIP62).
pub const SCRIPT_VERIFY_LOW_S: u32 = 1 << 3; // 0x0008

/// OP_CHECKMULTISIG dummy element must be OP_0 (BIP147).
pub const SCRIPT_VERIFY_NULLDUMMY: u32 = 1 << 4; // 0x0010

/// Require only push opcodes in scriptSig.
pub const SCRIPT_VERIFY_SIGPUSHONLY: u32 = 1 << 5; // 0x0020

/// Require minimal encoding for pushdata (BIP62 rule 3 & 4).
pub const SCRIPT_VERIFY_MINIMALDATA: u32 = 1 << 6; // 0x0040

/// NOPs 1–10 are reserved; treat them as invalid if a future soft-fork hasn't defined them.
pub const SCRIPT_VERIFY_DISCOURAGE_UPGRADABLE_NOPS: u32 = 1 << 7; // 0x0080

/// Require clean stack after script evaluation (BIP62).
pub const SCRIPT_VERIFY_CLEANSTACK: u32 = 1 << 8; // 0x0100

/// Enable OP_CHECKLOCKTIMEVERIFY (BIP65).
pub const SCRIPT_VERIFY_CHECKLOCKTIMEVERIFY: u32 = 1 << 9; // 0x0200

/// Enable OP_CHECKSEQUENCEVERIFY (BIP112).
pub const SCRIPT_VERIFY_CHECKSEQUENCEVERIFY: u32 = 1 << 10; // 0x0400

/// Enable Segregated Witness evaluation (BIP141/143).
pub const SCRIPT_VERIFY_WITNESS: u32 = 1 << 11; // 0x0800

/// Reject unknown witness program versions (allows future soft-forks).
pub const SCRIPT_VERIFY_DISCOURAGE_UPGRADABLE_WITNESS_PROGRAM: u32 = 1 << 12; // 0x1000

/// Require minimal IF argument (BIP342 and pre-taproot cleanups).
pub const SCRIPT_VERIFY_MINIMALIF: u32 = 1 << 13; // 0x2000

/// Require empty sig on CHECKSIG failure (BIP342 null-fail rule).
pub const SCRIPT_VERIFY_NULLFAIL: u32 = 1 << 14; // 0x4000

/// Require compressed public keys in witness programs (BIP143).
pub const SCRIPT_VERIFY_WITNESS_PUBKEYTYPE: u32 = 1 << 15; // 0x8000

/// Signature hash must not hash the script code after a CODESEPARATOR (BIP143 §4).
pub const SCRIPT_VERIFY_CONST_SCRIPTCODE: u32 = 1 << 16; // 0x10000

/// Enable Taproot/Tapscript evaluation (BIP341/342).
///
/// WARNING: This is 0x20000 (bit 17), NOT 0x8000 (bit 15, which is WITNESS_PUBKEYTYPE).
/// Confusing the two disables Taproot validation entirely.
pub const SCRIPT_VERIFY_TAPROOT: u32 = 1 << 17; // 0x20000

/// Reject unknown Taproot leaf versions (allows future soft-forks).
pub const SCRIPT_VERIFY_DISCOURAGE_UPGRADABLE_TAPROOT_VERSION: u32 = 1 << 18; // 0x40000

/// Reject OP_SUCCESS opcodes that are not re-defined by a known Tapscript upgrade.
pub const SCRIPT_VERIFY_DISCOURAGE_OP_SUCCESS: u32 = 1 << 19; // 0x80000

/// Reject unknown pubkey types in Tapscript (allows future soft-forks).
pub const SCRIPT_VERIFY_DISCOURAGE_UPGRADABLE_PUBKEYTYPE: u32 = 1 << 20; // 0x100000

/// Enable Pay-to-Merkle-Root (BIP360) witness v2 32-byte program validation (Hashcover).
pub const SCRIPT_VERIFY_P2MR: u32 = 1 << 21; // 0x200000

/// Enable `OP_CHECKSHRINCS*` and the 6,000-byte tapscript element limit (Hashcover / bip-checkshrincs).
pub const SCRIPT_VERIFY_CHECKSHRINCS: u32 = 1 << 22; // 0x400000

/// Enable Delving Bitcoin P2MR leaves `0xc2` (PQC) and `0xc4` (ECC / P-521) (`p2mr-delving` feature).
pub const SCRIPT_VERIFY_P2MR_DELVING: u32 = 1 << 23; // 0x800000

/// Disable Delving Bitcoin P2MR ECC leaf `0xc4` after the Tripwire has been tripped (`p2mr-delving` feature).
pub const SCRIPT_VERIFY_P2MR_ECC_DISABLED: u32 = 1 << 24; // 0x1000000

/// Enable Hashstone P-521 packed66 keys in tapscript `OP_CHECKSIG*`.
///
/// Leaf `0xc0` no longer honors this bit. Hashstone activation sets
/// [`SCRIPT_VERIFY_TAPSCRIPT_C2`] instead.
pub const SCRIPT_VERIFY_P521: u32 = 1 << 25; // 0x2000000

/// Enable CHECKSIGMUX leaf version `0xc2` (`bip_csmux`).
pub const SCRIPT_VERIFY_CSMUX: u32 = 1 << 26; // 0x4000000

/// Enable SHRINCS as CHECKSIGMUX flag `0x03` (`bip_panic`). Requires `SCRIPT_VERIFY_CSMUX`.
pub const SCRIPT_VERIFY_PANIC: u32 = 1 << 27; // 0x8000000

/// Enable tapscript leaf version `0xc2` (`bip-tapscript-c2`: 32/48/66-byte keys).
pub const SCRIPT_VERIFY_TAPSCRIPT_C2: u32 = 1 << 28; // 0x10000000

/// Enable OP_CHECKTEMPLATEVERIFY when the `ctv` feature is compiled in.
///
/// Bit 31. Bit 15 is `SCRIPT_VERIFY_WITNESS_PUBKEYTYPE`.
pub const SCRIPT_VERIFY_DEFAULT_CHECK_TEMPLATE_VERIFY_HASH: u32 = 1 << 31;

/// Standard mandatory flags for segwit-v0 transactions (pre-Taproot).
pub const SEGWIT_STANDARD_FLAGS: u32 =
    SCRIPT_VERIFY_P2SH | SCRIPT_VERIFY_WITNESS | SCRIPT_VERIFY_WITNESS_PUBKEYTYPE;

/// Full Taproot activation flag set (P2SH + SegWit + Taproot).
///
/// Use this as the baseline when verifying Taproot outputs.
pub const TAPROOT_STANDARD_FLAGS: u32 = SCRIPT_VERIFY_P2SH
    | SCRIPT_VERIFY_WITNESS
    | SCRIPT_VERIFY_WITNESS_PUBKEYTYPE
    | SCRIPT_VERIFY_TAPROOT;
