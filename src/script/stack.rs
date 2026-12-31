//! Stack types and operations for script execution.
//!
//! StackElement, to_stack_element, and cast_to_bool are used by both
//! production and non-production script execution paths.
//!
//! Copies share one allocation. Elements larger than 520 bytes keep their
//! truth value and their RIPEMD160, SHA1, and SHA256 hashes, so a script
//! that repeats those operations on copies of one element computes each
//! result once. That sharing is an implementation bound, not a consensus
//! rule. See bip-tapscript-c2 Implementation assumption.

#[cfg(feature = "spec-lock")]
use blvm_spec_lock::spec_locked;

use crate::constants::MAX_SCRIPT_ELEMENT_SIZE;
use crate::crypto::OptimizedSha256;
use crate::types::*;
use digest::Digest;
use ripemd::Ripemd160;
use sha1::Sha1;
use std::borrow::Borrow;
use std::ops::Deref;
use std::sync::{Arc, OnceLock};

#[cfg(feature = "production")]
use smallvec::SmallVec;

#[cfg(feature = "production")]
type StackBytes = SmallVec<[u8; 80]>;
#[cfg(not(feature = "production"))]
type StackBytes = ByteString;

/// Cached results for one stack element larger than 520 bytes.
struct LargeMemo {
    is_true: bool,
    ripemd160: OnceLock<[u8; 20]>,
    sha1: OnceLock<[u8; 20]>,
    sha256: OnceLock<[u8; 32]>,
}

struct StackInner {
    bytes: StackBytes,
    memo: Option<LargeMemo>,
}

/// Shared stack element. `Clone` increments the reference count and does not copy bytes.
#[derive(Clone)]
pub struct StackElement {
    inner: Arc<StackInner>,
}

impl StackElement {
    /// Build an element from bytes. Items above 520 bytes get a memo.
    pub fn from_slice(data: &[u8]) -> Self {
        to_stack_element(data)
    }

    /// Borrow the element bytes.
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        &self.inner.bytes
    }

    /// True when this element and `other` share one allocation.
    #[inline]
    pub fn ptr_eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }

    /// Truth value, reused for copies of an element larger than 520 bytes.
    #[inline]
    pub fn is_true(&self) -> bool {
        match &self.inner.memo {
            Some(memo) => memo.is_true,
            None => cast_to_bool(&self.inner.bytes),
        }
    }

    /// SHA256 of the element, computed once for a large element and its copies.
    pub fn sha256(&self) -> [u8; 32] {
        if let Some(memo) = &self.inner.memo {
            return *memo
                .sha256
                .get_or_init(|| OptimizedSha256::new().hash(&self.inner.bytes));
        }
        OptimizedSha256::new().hash(&self.inner.bytes)
    }

    /// RIPEMD160 of the element, computed once for a large element and its copies.
    pub fn ripemd160(&self) -> [u8; 20] {
        if let Some(memo) = &self.inner.memo {
            return *memo
                .ripemd160
                .get_or_init(|| Ripemd160::digest(&self.inner.bytes).into());
        }
        Ripemd160::digest(&self.inner.bytes).into()
    }

    /// SHA1 of the element, computed once for a large element and its copies.
    pub fn sha1(&self) -> [u8; 20] {
        if let Some(memo) = &self.inner.memo {
            return *memo
                .sha1
                .get_or_init(|| Sha1::digest(&self.inner.bytes).into());
        }
        Sha1::digest(&self.inner.bytes).into()
    }
}

impl Deref for StackElement {
    type Target = [u8];

    #[inline]
    fn deref(&self) -> &[u8] {
        &self.inner.bytes
    }
}

impl AsRef<[u8]> for StackElement {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        &self.inner.bytes
    }
}

impl Borrow<[u8]> for StackElement {
    #[inline]
    fn borrow(&self) -> &[u8] {
        &self.inner.bytes
    }
}

impl PartialEq for StackElement {
    fn eq(&self, other: &Self) -> bool {
        self.ptr_eq(other) || self.inner.bytes.as_slice() == other.inner.bytes.as_slice()
    }
}

impl Eq for StackElement {}

impl PartialEq<[u8]> for StackElement {
    fn eq(&self, other: &[u8]) -> bool {
        self.as_slice() == other
    }
}

impl PartialEq<&[u8]> for StackElement {
    fn eq(&self, other: &&[u8]) -> bool {
        self.as_slice() == *other
    }
}

impl PartialEq<Vec<u8>> for StackElement {
    fn eq(&self, other: &Vec<u8>) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl From<&[u8]> for StackElement {
    fn from(data: &[u8]) -> Self {
        to_stack_element(data)
    }
}

impl From<Vec<u8>> for StackElement {
    fn from(data: Vec<u8>) -> Self {
        to_stack_element(&data)
    }
}

impl From<&Vec<u8>> for StackElement {
    fn from(data: &Vec<u8>) -> Self {
        to_stack_element(data)
    }
}

impl std::fmt::Debug for StackElement {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_list().entries(self.as_slice()).finish()
    }
}

/// Convert bytes to StackElement (for tests and callers needing explicit conversion).
#[inline]
pub fn to_stack_element(data: &[u8]) -> StackElement {
    #[cfg(feature = "production")]
    let bytes = SmallVec::from_slice(data);
    #[cfg(not(feature = "production"))]
    let bytes = data.to_vec();
    let memo = (data.len() > MAX_SCRIPT_ELEMENT_SIZE).then(|| LargeMemo {
        is_true: cast_to_bool(data),
        ripemd160: OnceLock::new(),
        sha1: OnceLock::new(),
        sha256: OnceLock::new(),
    });
    StackElement {
        inner: Arc::new(StackInner { bytes, memo }),
    }
}

/// CastToBool: truthiness check for stack elements (BIP62/consensus).
/// Returns true if ANY byte is non-zero, except for "negative zero" (0x80 in last byte, rest zeros).
#[cfg_attr(feature = "spec-lock", spec_locked("5.2.4", "CastToBool"))]
#[cfg_attr(feature = "spec-lock", blvm_spec_lock::ensures(result == false || v.len() > 0))]
#[cfg_attr(feature = "production", inline(always))]
#[cfg_attr(not(feature = "production"), inline)]
pub fn cast_to_bool(v: &[u8]) -> bool {
    for i in 0..v.len() {
        if v[i] != 0 {
            // Negative zero: all zeros except 0x80 in the last byte
            if i == v.len() - 1 && v[i] == 0x80 {
                return false;
            }
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clone_shares_bytes_and_large_memo() {
        let data = vec![0x42u8; 6000];
        let a = to_stack_element(&data);
        let b = a.clone();
        assert!(a.ptr_eq(&b));
        assert_eq!(a, b);
        assert!(a.is_true());
        let h1 = a.sha256();
        let h2 = b.sha256();
        assert_eq!(h1, h2);
        let small = to_stack_element(&[1u8]);
        assert!(small.ptr_eq(&small.clone()));
        assert_eq!(small.sha256(), to_stack_element(&[1u8]).sha256());
    }
}
