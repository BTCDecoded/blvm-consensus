//! Control flow structures for script execution (OP_IF, OP_NOTIF, OP_ENDIF).

#[cfg(feature = "spec-lock")]
use blvm_spec_lock::spec_locked;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ControlBlock {
    If { executing: bool },
    NotIf { executing: bool },
}

impl ControlBlock {
    #[inline(always)]
    pub(crate) fn executing(self) -> bool {
        match self {
            ControlBlock::If { executing } | ControlBlock::NotIf { executing } => executing,
        }
    }
}

/// Conditional execution stack with O(1) `in_false_branch()` lookup.
///
/// Tracks the count of non-executing blocks (same invariant as Bitcoin Core's
/// `CConditionStack`), avoiding quadratic rescans on deeply nested Tapscript
/// `OP_IF` / `OP_ENDIF` ladders.
#[derive(Debug, Default)]
pub(crate) struct ControlStack {
    blocks: Vec<ControlBlock>,
    false_count: usize,
}

impl ControlStack {
    #[inline(always)]
    pub(crate) fn new() -> Self {
        Self {
            blocks: Vec::new(),
            false_count: 0,
        }
    }

    #[cfg(feature = "production")]
    #[inline(always)]
    pub(crate) fn with_capacity(capacity: usize) -> Self {
        Self {
            blocks: Vec::with_capacity(capacity),
            false_count: 0,
        }
    }

    #[inline(always)]
    pub(crate) fn is_empty(&self) -> bool {
        self.blocks.is_empty()
    }

    #[inline(always)]
    pub(crate) fn in_false_branch(&self) -> bool {
        self.false_count > 0
    }

    #[inline(always)]
    pub(crate) fn push(&mut self, block: ControlBlock) {
        if !block.executing() {
            self.false_count += 1;
        }
        self.blocks.push(block);
    }

    #[inline(always)]
    pub(crate) fn toggle_top(&mut self) -> bool {
        let Some(block) = self.blocks.last_mut() else {
            return false;
        };
        match block {
            ControlBlock::If { executing } | ControlBlock::NotIf { executing } => {
                if *executing {
                    *executing = false;
                    self.false_count += 1;
                } else {
                    *executing = true;
                    self.false_count -= 1;
                }
            }
        }
        true
    }

    #[inline(always)]
    pub(crate) fn pop(&mut self) -> Option<ControlBlock> {
        let block = self.blocks.pop()?;
        if !block.executing() {
            self.false_count -= 1;
        }
        Some(block)
    }
}

/// Minimal IF/NOTIF argument. Core accepts only the empty vector or exactly `[0x01]`.
#[cfg_attr(feature = "spec-lock", spec_locked("5.2.4", "IsMinimalIfCondition"))]
#[cfg_attr(feature = "spec-lock", blvm_spec_lock::ensures(result == false || bytes.len() <= 1))]
pub(crate) fn is_minimal_if_condition(bytes: &[u8]) -> bool {
    match bytes.len() {
        0 => true,
        1 => bytes[0] == 0x01,
        _ => false,
    }
}
