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
//! Verification only (public data only; not constant-time).

#[cfg(feature = "spec-lock")]
use blvm_spec_lock::spec_locked;
use sha2::{Digest, Sha512};

/// Size of a P-521 field element, coordinate, or scalar: `ceil(521 / 8)`.
pub const ELEMENT_SIZE: usize = 66;
/// Size of an x-only P-521 public key.
pub const PUBKEY_SIZE: usize = ELEMENT_SIZE;
/// Size of a P-521 Schnorr signature (`r || s`).
pub const SIGNATURE_SIZE: usize = 2 * ELEMENT_SIZE;
/// BIP342 `key_version` for Hashstone packed66 Schnorr.
pub const TAPSCRIPT_KEY_VERSION: u8 = 0x04;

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

const BITS: usize = 521;
const LIMBS: usize = 9;
const LIMB_BITS: u32 = 58;
const LIMB_MASK: u64 = (1u64 << LIMB_BITS) - 1;
/// The top limb holds `521 - 8 * 58 = 57` bits.
const TOP_BITS: u32 = (BITS as u32) - ((LIMBS as u32) - 1) * LIMB_BITS;
const TOP_MASK: u64 = (1u64 << TOP_BITS) - 1;

// SEC 2 section 2.6.1 parameters for secp521r1.
const CURVE_B: [u8; ELEMENT_SIZE] = [
    0x00, 0x51, 0x95, 0x3e, 0xb9, 0x61, 0x8e, 0x1c, 0x9a, 0x1f, 0x92, 0x9a, 0x21, 0xa0, 0xb6, 0x85,
    0x40, 0xee, 0xa2, 0xda, 0x72, 0x5b, 0x99, 0xb3, 0x15, 0xf3, 0xb8, 0xb4, 0x89, 0x91, 0x8e, 0xf1,
    0x09, 0xe1, 0x56, 0x19, 0x39, 0x51, 0xec, 0x7e, 0x93, 0x7b, 0x16, 0x52, 0xc0, 0xbd, 0x3b, 0xb1,
    0xbf, 0x07, 0x35, 0x73, 0xdf, 0x88, 0x3d, 0x2c, 0x34, 0xf1, 0xef, 0x45, 0x1f, 0xd4, 0x6b, 0x50,
    0x3f, 0x00,
];

const CURVE_GX: [u8; ELEMENT_SIZE] = [
    0x00, 0xc6, 0x85, 0x8e, 0x06, 0xb7, 0x04, 0x04, 0xe9, 0xcd, 0x9e, 0x3e, 0xcb, 0x66, 0x23, 0x95,
    0xb4, 0x42, 0x9c, 0x64, 0x81, 0x39, 0x05, 0x3f, 0xb5, 0x21, 0xf8, 0x28, 0xaf, 0x60, 0x6b, 0x4d,
    0x3d, 0xba, 0xa1, 0x4b, 0x5e, 0x77, 0xef, 0xe7, 0x59, 0x28, 0xfe, 0x1d, 0xc1, 0x27, 0xa2, 0xff,
    0xa8, 0xde, 0x33, 0x48, 0xb3, 0xc1, 0x85, 0x6a, 0x42, 0x9b, 0xf9, 0x7e, 0x7e, 0x31, 0xc2, 0xe5,
    0xbd, 0x66,
];

const CURVE_GY: [u8; ELEMENT_SIZE] = [
    0x01, 0x18, 0x39, 0x29, 0x6a, 0x78, 0x9a, 0x3b, 0xc0, 0x04, 0x5c, 0x8a, 0x5f, 0xb4, 0x2c, 0x7d,
    0x1b, 0xd9, 0x98, 0xf5, 0x44, 0x49, 0x57, 0x9b, 0x44, 0x68, 0x17, 0xaf, 0xbd, 0x17, 0x27, 0x3e,
    0x66, 0x2c, 0x97, 0xee, 0x72, 0x99, 0x5e, 0xf4, 0x26, 0x40, 0xc5, 0x50, 0xb9, 0x01, 0x3f, 0xad,
    0x07, 0x61, 0x35, 0x3c, 0x70, 0x86, 0xa2, 0x72, 0xc2, 0x40, 0x88, 0xbe, 0x94, 0x76, 0x9f, 0xd1,
    0x66, 0x50,
];

const CURVE_N: [u8; ELEMENT_SIZE] = [
    0x01, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
    0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
    0xff, 0xfa, 0x51, 0x86, 0x87, 0x83, 0xbf, 0x2f, 0x96, 0x6b, 0x7f, 0xcc, 0x01, 0x48, 0xf7, 0x09,
    0xa5, 0xd0, 0x3b, 0xb5, 0xc9, 0xb8, 0x89, 0x9c, 0x47, 0xae, 0xbb, 0x6f, 0xb7, 0x1e, 0x91, 0x38,
    0x64, 0x09,
];

#[inline]
fn get_bit(be: &[u8], i: usize) -> bool {
    let byte = i / 8;
    if byte >= be.len() {
        return false;
    }
    ((be[be.len() - 1 - byte] >> (i % 8)) & 1) != 0
}

/// Element of GF(2^521 - 1) represented as 9 limbs of 58 bits (top limb 57 bits), little-endian.
#[derive(Clone, Copy)]
struct Fe([u64; LIMBS]);

const FE_ZERO: Fe = Fe([0; LIMBS]);
const FE_ONE: Fe = Fe([1, 0, 0, 0, 0, 0, 0, 0, 0]);

#[inline]
fn carry(a: &mut Fe) {
    let mut c = 0u64;
    for i in 0..(LIMBS - 1) {
        a.0[i] += c;
        c = a.0[i] >> LIMB_BITS;
        a.0[i] &= LIMB_MASK;
    }
    a.0[LIMBS - 1] += c;
    // 2^521 == 1 (mod p)
    c = a.0[LIMBS - 1] >> TOP_BITS;
    a.0[LIMBS - 1] &= TOP_MASK;
    a.0[0] += c;
}

#[inline]
fn normalize(a: &mut Fe) {
    carry(a);
    carry(a);
    let mut is_p = a.0[LIMBS - 1] == TOP_MASK;
    for i in 0..(LIMBS - 1) {
        is_p &= a.0[i] == LIMB_MASK;
    }
    if is_p {
        *a = FE_ZERO;
    }
}

#[inline]
fn add(a: Fe, b: Fe) -> Fe {
    let mut r = Fe([0; LIMBS]);
    for i in 0..LIMBS {
        r.0[i] = a.0[i] + b.0[i];
    }
    carry(&mut r);
    r
}

#[inline]
fn sub(a: Fe, b: Fe) -> Fe {
    let mut r = Fe([0; LIMBS]);
    for i in 0..(LIMBS - 1) {
        r.0[i] = a.0[i] + 4 * LIMB_MASK - b.0[i];
    }
    r.0[LIMBS - 1] = a.0[LIMBS - 1] + 4 * TOP_MASK - b.0[LIMBS - 1];
    carry(&mut r);
    r
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn reduce(
    c0: u128,
    mut c1: u128,
    mut c2: u128,
    mut c3: u128,
    mut c4: u128,
    mut c5: u128,
    mut c6: u128,
    mut c7: u128,
    mut c8: u128,
) -> Fe {
    let mut r = Fe([0; LIMBS]);
    c1 += c0 >> LIMB_BITS;
    r.0[0] = (c0 as u64) & LIMB_MASK;
    c2 += c1 >> LIMB_BITS;
    r.0[1] = (c1 as u64) & LIMB_MASK;
    c3 += c2 >> LIMB_BITS;
    r.0[2] = (c2 as u64) & LIMB_MASK;
    c4 += c3 >> LIMB_BITS;
    r.0[3] = (c3 as u64) & LIMB_MASK;
    c5 += c4 >> LIMB_BITS;
    r.0[4] = (c4 as u64) & LIMB_MASK;
    c6 += c5 >> LIMB_BITS;
    r.0[5] = (c5 as u64) & LIMB_MASK;
    c7 += c6 >> LIMB_BITS;
    r.0[6] = (c6 as u64) & LIMB_MASK;
    c8 += c7 >> LIMB_BITS;
    r.0[7] = (c7 as u64) & LIMB_MASK;
    r.0[8] = (c8 as u64) & LIMB_MASK;
    // 2^(58 * 9) = 2^522 = 2 (mod p)
    let top = c8 >> LIMB_BITS;
    let wrap = top + top + (r.0[0] as u128);
    r.0[0] = (wrap as u64) & LIMB_MASK;
    r.0[1] += (wrap >> LIMB_BITS) as u64;
    r
}

#[inline]
fn mul(a: Fe, b: Fe) -> Fe {
    let x = a.0;
    let y = b.0;
    let mut y2 = [0u64; LIMBS];
    for i in 0..LIMBS {
        y2[i] = 2 * y[i];
    }
    let c0 = (x[0] as u128) * (y[0] as u128)
        + (x[1] as u128) * (y2[8] as u128)
        + (x[2] as u128) * (y2[7] as u128)
        + (x[3] as u128) * (y2[6] as u128)
        + (x[4] as u128) * (y2[5] as u128)
        + (x[5] as u128) * (y2[4] as u128)
        + (x[6] as u128) * (y2[3] as u128)
        + (x[7] as u128) * (y2[2] as u128)
        + (x[8] as u128) * (y2[1] as u128);
    let c1 = (x[0] as u128) * (y[1] as u128)
        + (x[1] as u128) * (y[0] as u128)
        + (x[2] as u128) * (y2[8] as u128)
        + (x[3] as u128) * (y2[7] as u128)
        + (x[4] as u128) * (y2[6] as u128)
        + (x[5] as u128) * (y2[5] as u128)
        + (x[6] as u128) * (y2[4] as u128)
        + (x[7] as u128) * (y2[3] as u128)
        + (x[8] as u128) * (y2[2] as u128);
    let c2 = (x[0] as u128) * (y[2] as u128)
        + (x[1] as u128) * (y[1] as u128)
        + (x[2] as u128) * (y[0] as u128)
        + (x[3] as u128) * (y2[8] as u128)
        + (x[4] as u128) * (y2[7] as u128)
        + (x[5] as u128) * (y2[6] as u128)
        + (x[6] as u128) * (y2[5] as u128)
        + (x[7] as u128) * (y2[4] as u128)
        + (x[8] as u128) * (y2[3] as u128);
    let c3 = (x[0] as u128) * (y[3] as u128)
        + (x[1] as u128) * (y[2] as u128)
        + (x[2] as u128) * (y[1] as u128)
        + (x[3] as u128) * (y[0] as u128)
        + (x[4] as u128) * (y2[8] as u128)
        + (x[5] as u128) * (y2[7] as u128)
        + (x[6] as u128) * (y2[6] as u128)
        + (x[7] as u128) * (y2[5] as u128)
        + (x[8] as u128) * (y2[4] as u128);
    let c4 = (x[0] as u128) * (y[4] as u128)
        + (x[1] as u128) * (y[3] as u128)
        + (x[2] as u128) * (y[2] as u128)
        + (x[3] as u128) * (y[1] as u128)
        + (x[4] as u128) * (y[0] as u128)
        + (x[5] as u128) * (y2[8] as u128)
        + (x[6] as u128) * (y2[7] as u128)
        + (x[7] as u128) * (y2[6] as u128)
        + (x[8] as u128) * (y2[5] as u128);
    let c5 = (x[0] as u128) * (y[5] as u128)
        + (x[1] as u128) * (y[4] as u128)
        + (x[2] as u128) * (y[3] as u128)
        + (x[3] as u128) * (y[2] as u128)
        + (x[4] as u128) * (y[1] as u128)
        + (x[5] as u128) * (y[0] as u128)
        + (x[6] as u128) * (y2[8] as u128)
        + (x[7] as u128) * (y2[7] as u128)
        + (x[8] as u128) * (y2[6] as u128);
    let c6 = (x[0] as u128) * (y[6] as u128)
        + (x[1] as u128) * (y[5] as u128)
        + (x[2] as u128) * (y[4] as u128)
        + (x[3] as u128) * (y[3] as u128)
        + (x[4] as u128) * (y[2] as u128)
        + (x[5] as u128) * (y[1] as u128)
        + (x[6] as u128) * (y[0] as u128)
        + (x[7] as u128) * (y2[8] as u128)
        + (x[8] as u128) * (y2[7] as u128);
    let c7 = (x[0] as u128) * (y[7] as u128)
        + (x[1] as u128) * (y[6] as u128)
        + (x[2] as u128) * (y[5] as u128)
        + (x[3] as u128) * (y[4] as u128)
        + (x[4] as u128) * (y[3] as u128)
        + (x[5] as u128) * (y[2] as u128)
        + (x[6] as u128) * (y[1] as u128)
        + (x[7] as u128) * (y[0] as u128)
        + (x[8] as u128) * (y2[8] as u128);
    let c8 = (x[0] as u128) * (y[8] as u128)
        + (x[1] as u128) * (y[7] as u128)
        + (x[2] as u128) * (y[6] as u128)
        + (x[3] as u128) * (y[5] as u128)
        + (x[4] as u128) * (y[4] as u128)
        + (x[5] as u128) * (y[3] as u128)
        + (x[6] as u128) * (y[2] as u128)
        + (x[7] as u128) * (y[1] as u128)
        + (x[8] as u128) * (y[0] as u128);
    reduce(c0, c1, c2, c3, c4, c5, c6, c7, c8)
}

#[inline]
fn sqr(a: Fe) -> Fe {
    let x = a.0;
    let mut x2 = [0u64; LIMBS];
    let mut x4 = [0u64; LIMBS];
    for i in 0..LIMBS {
        x2[i] = 2 * x[i];
        x4[i] = 4 * x[i];
    }
    let c0 = (x[0] as u128) * (x[0] as u128)
        + (x[1] as u128) * (x4[8] as u128)
        + (x[2] as u128) * (x4[7] as u128)
        + (x[3] as u128) * (x4[6] as u128)
        + (x[4] as u128) * (x4[5] as u128);
    let c1 = (x[0] as u128) * (x2[1] as u128)
        + (x[2] as u128) * (x4[8] as u128)
        + (x[3] as u128) * (x4[7] as u128)
        + (x[4] as u128) * (x4[6] as u128)
        + (x[5] as u128) * (x2[5] as u128);
    let c2 = (x[0] as u128) * (x2[2] as u128)
        + (x[1] as u128) * (x[1] as u128)
        + (x[3] as u128) * (x4[8] as u128)
        + (x[4] as u128) * (x4[7] as u128)
        + (x[5] as u128) * (x4[6] as u128);
    let c3 = (x[0] as u128) * (x2[3] as u128)
        + (x[1] as u128) * (x2[2] as u128)
        + (x[4] as u128) * (x4[8] as u128)
        + (x[5] as u128) * (x4[7] as u128)
        + (x[6] as u128) * (x2[6] as u128);
    let c4 = (x[0] as u128) * (x2[4] as u128)
        + (x[1] as u128) * (x2[3] as u128)
        + (x[2] as u128) * (x[2] as u128)
        + (x[5] as u128) * (x4[8] as u128)
        + (x[6] as u128) * (x4[7] as u128);
    let c5 = (x[0] as u128) * (x2[5] as u128)
        + (x[1] as u128) * (x2[4] as u128)
        + (x[2] as u128) * (x2[3] as u128)
        + (x[6] as u128) * (x4[8] as u128)
        + (x[7] as u128) * (x2[7] as u128);
    let c6 = (x[0] as u128) * (x2[6] as u128)
        + (x[1] as u128) * (x2[5] as u128)
        + (x[2] as u128) * (x2[4] as u128)
        + (x[3] as u128) * (x[3] as u128)
        + (x[7] as u128) * (x4[8] as u128);
    let c7 = (x[0] as u128) * (x2[7] as u128)
        + (x[1] as u128) * (x2[6] as u128)
        + (x[2] as u128) * (x2[5] as u128)
        + (x[3] as u128) * (x2[4] as u128)
        + (x[8] as u128) * (x2[8] as u128);
    let c8 = (x[0] as u128) * (x2[8] as u128)
        + (x[1] as u128) * (x2[7] as u128)
        + (x[2] as u128) * (x2[6] as u128)
        + (x[3] as u128) * (x2[5] as u128)
        + (x[4] as u128) * (x[4] as u128);
    reduce(c0, c1, c2, c3, c4, c5, c6, c7, c8)
}

#[inline]
fn mul_pow2(mut a: Fe, k: usize) -> Fe {
    for _ in 0..k {
        a = add(a, a);
    }
    a
}

#[inline]
fn is_zero(mut a: Fe) -> bool {
    normalize(&mut a);
    let mut acc = 0u64;
    for limb in a.0 {
        acc |= limb;
    }
    acc == 0
}

#[inline]
fn is_odd(mut a: Fe) -> bool {
    normalize(&mut a);
    (a.0[0] & 1) != 0
}

#[inline]
fn negate(a: Fe) -> Fe {
    sub(FE_ZERO, a)
}

#[inline]
fn sqr_n(mut a: Fe, n: usize) -> Fe {
    for _ in 0..n {
        a = sqr(a);
    }
    a
}

/// `a^(2^519 - 1)`
fn pow2_519m1(a: Fe) -> Fe {
    let x1 = a;
    let x2 = mul(sqr_n(x1, 1), x1);
    let x3 = mul(sqr_n(x2, 1), x1);
    let x4 = mul(sqr_n(x2, 2), x2);
    let x7 = mul(sqr_n(x4, 3), x3);
    let x8 = mul(sqr_n(x4, 4), x4);
    let x16 = mul(sqr_n(x8, 8), x8);
    let x32 = mul(sqr_n(x16, 16), x16);
    let x64 = mul(sqr_n(x32, 32), x32);
    let x128 = mul(sqr_n(x64, 64), x64);
    let x256 = mul(sqr_n(x128, 128), x128);
    let x512 = mul(sqr_n(x256, 256), x256);
    mul(sqr_n(x512, 7), x7)
}

/// `a^(p - 2)` mod p (or 0 if `a == 0`).
fn inverse(a: Fe) -> Fe {
    mul(sqr_n(pow2_519m1(a), 2), a)
}

/// Square root mod p (`p = 3 (mod 4)`): `a^((p + 1) / 4) = a^(2^519)`.
fn sqrt(a: Fe) -> Option<Fe> {
    let root = sqr_n(a, 519);
    if !is_zero(sub(sqr(root), a)) {
        return None;
    }
    Some(root)
}

fn fe_from_bytes(be: &[u8]) -> Option<Fe> {
    if be.len() != ELEMENT_SIZE || be[0] > 1 {
        return None;
    }
    let mut r = FE_ZERO;
    let mut all_ones = true;
    for i in 0..BITS {
        let bit = get_bit(be, i);
        all_ones &= bit;
        r.0[i / (LIMB_BITS as usize)] |= (bit as u64) << (i % (LIMB_BITS as usize));
    }
    if all_ones {
        return None;
    }
    Some(r)
}

fn fe_to_bytes(mut a: Fe) -> [u8; ELEMENT_SIZE] {
    normalize(&mut a);
    let mut out = [0u8; ELEMENT_SIZE];
    for i in 0..BITS {
        if ((a.0[i / (LIMB_BITS as usize)] >> (i % (LIMB_BITS as usize))) & 1) != 0 {
            out[ELEMENT_SIZE - 1 - i / 8] |= 1u8 << (i % 8);
        }
    }
    out
}

#[derive(Clone, Copy)]
struct Affine {
    x: Fe,
    y: Fe,
}

#[derive(Clone, Copy)]
struct Jacobian {
    x: Fe,
    y: Fe,
    z: Fe,
    infinity: bool,
}

const JAC_INF: Jacobian = Jacobian {
    x: FE_ZERO,
    y: FE_ZERO,
    z: FE_ZERO,
    infinity: true,
};

#[inline]
fn from_affine(a: Affine) -> Jacobian {
    Jacobian {
        x: a.x,
        y: a.y,
        z: FE_ONE,
        infinity: false,
    }
}

fn double(a: Jacobian) -> Jacobian {
    if a.infinity {
        return a;
    }
    // dbl-2001-b for curves with a = -3
    let delta = sqr(a.z);
    let gamma = sqr(a.y);
    let beta = mul(a.x, gamma);
    let t = mul(sub(a.x, delta), add(a.x, delta));
    let alpha = add(mul_pow2(t, 1), t);
    let x = sub(sqr(alpha), mul_pow2(beta, 3));
    let z = sub(sub(sqr(add(a.y, a.z)), gamma), delta);
    let y = sub(
        mul(alpha, sub(mul_pow2(beta, 2), x)),
        mul_pow2(sqr(gamma), 3),
    );
    Jacobian {
        x,
        y,
        z,
        infinity: false,
    }
}

fn add_affine(a: Jacobian, b: Affine) -> Jacobian {
    if a.infinity {
        return from_affine(b);
    }
    let z1z1 = sqr(a.z);
    let u2 = mul(b.x, z1z1);
    let s2 = mul(b.y, mul(a.z, z1z1));
    let h = sub(u2, a.x);
    let r = sub(s2, a.y);
    if is_zero(h) {
        if is_zero(r) {
            return double(a);
        }
        return JAC_INF;
    }
    let hh = sqr(h);
    let hhh = mul(h, hh);
    let v = mul(a.x, hh);
    let x = sub(sub(sqr(r), hhh), mul_pow2(v, 1));
    let y = sub(mul(r, sub(v, x)), mul(a.y, hhh));
    let z = mul(a.z, h);
    Jacobian {
        x,
        y,
        z,
        infinity: false,
    }
}

fn to_affine(a: Jacobian) -> Option<Affine> {
    if a.infinity {
        return None;
    }
    let zinv = inverse(a.z);
    let zinv2 = sqr(zinv);
    Some(Affine {
        x: mul(a.x, zinv2),
        y: mul(a.y, mul(zinv, zinv2)),
    })
}

/// Lift x-only coordinate to point with even Y on P-521.
fn lift_x(x_bytes: &[u8]) -> Option<Affine> {
    let x = fe_from_bytes(x_bytes)?;
    let b = fe_from_bytes(&CURVE_B).expect("valid CURVE_B");
    let three = add(FE_ONE, add(FE_ONE, FE_ONE));
    let rhs = add(mul(sub(sqr(x), three), x), b);
    let mut y = sqrt(rhs)?;
    if is_odd(y) {
        y = negate(y);
    }
    Some(Affine { x, y })
}

fn tagged_challenge(r: &[u8], pubkey: &[u8], message: &[u8]) -> [u8; ELEMENT_SIZE] {
    let tag_hash = Sha512::digest(b"P521Schnorr/challenge");
    let mut hasher = Sha512::new();
    hasher.update(tag_hash);
    hasher.update(tag_hash);
    hasher.update(r);
    hasher.update(pubkey);
    hasher.update(message);
    let hash = hasher.finalize();
    let mut e = [0u8; ELEMENT_SIZE];
    e[ELEMENT_SIZE - 64..].copy_from_slice(&hash);
    e
}

/// Whether `pubkey` is a valid 66-byte big-endian X coordinate on P-521.
pub fn is_valid_pubkey(pubkey: &[u8]) -> bool {
    pubkey.len() == PUBKEY_SIZE && lift_x(pubkey).is_some()
}

/// Verify a P-521 Schnorr signature `(r || s)` of `message` under x-only `pubkey`.
pub fn verify_schnorr(message: &[u8], sig: &[u8], pubkey: &[u8]) -> bool {
    if pubkey.len() != PUBKEY_SIZE || sig.len() != SIGNATURE_SIZE {
        return false;
    }
    let Some(p_pt) = lift_x(pubkey) else {
        return false;
    };
    let r_bytes = &sig[..ELEMENT_SIZE];
    let s_bytes = &sig[ELEMENT_SIZE..];
    if fe_from_bytes(r_bytes).is_none() {
        return false;
    }
    if s_bytes >= &CURVE_N[..] {
        return false;
    }
    let e = tagged_challenge(r_bytes, pubkey, message);

    let g = Affine {
        x: fe_from_bytes(&CURVE_GX).expect("valid GX"),
        y: fe_from_bytes(&CURVE_GY).expect("valid GY"),
    };
    let neg_p = Affine {
        x: p_pt.x,
        y: negate(p_pt.y),
    };
    let g_minus_p = to_affine(add_affine(from_affine(g), neg_p));

    let mut acc = JAC_INF;
    for i in (0..BITS).rev() {
        acc = double(acc);
        let s_bit = get_bit(s_bytes, i);
        let e_bit = get_bit(&e, i);
        match (s_bit, e_bit) {
            (true, true) => {
                if let Some(gmp) = g_minus_p {
                    acc = add_affine(acc, gmp);
                }
            }
            (true, false) => acc = add_affine(acc, g),
            (false, true) => acc = add_affine(acc, neg_p),
            (false, false) => {}
        }
    }

    let Some(r_pt) = to_affine(acc) else {
        return false;
    };
    if is_odd(r_pt.y) {
        return false;
    }
    fe_to_bytes(r_pt.x).as_slice() == r_bytes
}

fn bytes_lt(a: &[u8; ELEMENT_SIZE], b: &[u8; ELEMENT_SIZE]) -> bool {
    a.as_slice() < b.as_slice()
}

fn sub_be(a: &[u8; ELEMENT_SIZE], b: &[u8; ELEMENT_SIZE]) -> [u8; ELEMENT_SIZE] {
    let mut out = [0u8; ELEMENT_SIZE];
    let mut borrow = 0i16;
    for i in (0..ELEMENT_SIZE).rev() {
        let diff = a[i] as i16 - b[i] as i16 - borrow;
        if diff < 0 {
            out[i] = (diff + 256) as u8;
            borrow = 1;
        } else {
            out[i] = diff as u8;
            borrow = 0;
        }
    }
    out
}

fn reduce_mod_n(mut x: [u8; ELEMENT_SIZE]) -> [u8; ELEMENT_SIZE] {
    while !bytes_lt(&x, &CURVE_N) {
        x = sub_be(&x, &CURVE_N);
    }
    x
}

fn frame(out: &mut Vec<u8>, data: &[u8]) {
    out.extend_from_slice(&(data.len() as u64).to_be_bytes());
    out.extend_from_slice(data);
}

fn shake256_expand(tag: &[u8], parts: &[&[u8]]) -> [u8; ELEMENT_SIZE] {
    use sha3::digest::{ExtendableOutput, Update, XofReader};
    let mut transcript = Vec::with_capacity(128 + parts.iter().map(|p| p.len() + 8).sum::<usize>());
    frame(&mut transcript, b"libp521/v4");
    frame(&mut transcript, b"SHAKE256");
    frame(&mut transcript, tag);
    transcript.extend_from_slice(&(ELEMENT_SIZE as u64).to_be_bytes());
    for part in parts {
        frame(&mut transcript, part);
    }
    let mut hasher = sha3::Shake256::default();
    hasher.update(&transcript);
    let mut reader = hasher.finalize_xof();
    let mut out = [0u8; ELEMENT_SIZE];
    reader.read(&mut out);
    out
}

fn hash_to_scalar(tag: &[u8], parts: &[&[u8]]) -> [u8; ELEMENT_SIZE] {
    reduce_mod_n(shake256_expand(tag, parts))
}

fn lift_x_with_parity(x_bytes: &[u8; ELEMENT_SIZE], odd: bool) -> Option<Affine> {
    let x = fe_from_bytes(x_bytes)?;
    let b = fe_from_bytes(&CURVE_B).expect("valid CURVE_B");
    let three = add(FE_ONE, add(FE_ONE, FE_ONE));
    let rhs = add(mul(sub(sqr(x), three), x), b);
    let mut y = sqrt(rhs)?;
    if is_odd(y) != odd {
        y = negate(y);
    }
    if is_odd(y) != odd {
        return None;
    }
    Some(Affine { x, y })
}

/// Decode a bip-p521-schnorr packed66 point. `x = 0` is a valid curve point.
pub fn decode_packed66(enc: &[u8]) -> bool {
    decode_packed66_point(enc).is_some()
}

fn decode_packed66_point(enc: &[u8]) -> Option<Affine> {
    if enc.len() != ELEMENT_SIZE || enc[0] & 0x7e != 0 {
        return None;
    }
    let mut x_bytes = [0u8; ELEMENT_SIZE];
    x_bytes.copy_from_slice(enc);
    let odd = x_bytes[0] & 0x80 != 0;
    x_bytes[0] &= 0x01;
    lift_x_with_parity(&x_bytes, odd)
}

fn encode_packed66(p: Affine) -> [u8; ELEMENT_SIZE] {
    let mut out = fe_to_bytes(p.x);
    if is_odd(p.y) {
        out[0] |= 0x80;
    }
    out
}

fn mul_affine(p: Affine, k: &[u8; ELEMENT_SIZE]) -> Option<Affine> {
    let mut acc = JAC_INF;
    for i in (0..BITS).rev() {
        acc = double(acc);
        if get_bit(k, i) {
            acc = add_affine(acc, p);
        }
    }
    to_affine(acc)
}

fn generator() -> Affine {
    Affine {
        x: fe_from_bytes(&CURVE_GX).expect("valid GX"),
        y: fe_from_bytes(&CURVE_GY).expect("valid GY"),
    }
}

/// Verify a Hashstone / bip-p521-schnorr packed66 signature over `message`.
///
/// `pubkey` is 66 bytes, `sig` is 132 bytes (`R_packed66 || s`). Messages of any
/// length are accepted. This is not the Delving x-only SHA-512 scheme.
#[cfg_attr(feature = "spec-lock", spec_locked("11.6.5", "P521Verify"))]
pub fn verify_packed66_schnorr(message: &[u8], sig: &[u8], pubkey: &[u8]) -> bool {
    if pubkey.len() != PUBKEY_SIZE || sig.len() != SIGNATURE_SIZE {
        return false;
    }
    let Some(p_pt) = decode_packed66_point(pubkey) else {
        return false;
    };
    let r_bytes = &sig[..ELEMENT_SIZE];
    let Some(r_pt) = decode_packed66_point(r_bytes) else {
        return false;
    };
    let s_bytes: [u8; ELEMENT_SIZE] = sig[ELEMENT_SIZE..].try_into().expect("132-byte sig");
    if !bytes_lt(&s_bytes, &CURVE_N) {
        return false;
    }
    let e = hash_to_scalar(b"schnorr/challenge", &[r_bytes, pubkey, message]);
    let Some(sg) = mul_affine(generator(), &s_bytes) else {
        return false;
    };
    let ep = match mul_affine(p_pt, &e) {
        Some(pt) => pt,
        None => {
            return encode_packed66(sg).as_slice() == r_bytes;
        }
    };
    let Some(sum) = to_affine(add_affine(from_affine(r_pt), ep)) else {
        return false;
    };
    encode_packed66(sg) == encode_packed66(sum)
}
