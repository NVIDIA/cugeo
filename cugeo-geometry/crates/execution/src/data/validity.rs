// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

/// Immutable host validity for a fixed-width column.
///
/// `Bytes` uses one byte per row: zero is NULL and one is valid.  A
/// [`super::BoundColumn`] validates both the byte values and the row count before
/// retaining this description.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HostValidity {
    AllValid,
    Bytes(Arc<[u8]>),
}

impl HostValidity {
    /// Construct an immutable byte-per-row validity description.
    pub fn bytes(values: impl Into<Arc<[u8]>>) -> Self {
        Self::Bytes(values.into())
    }

    /// Return the byte representation, or `None` when every row is valid.
    pub fn as_bytes(&self) -> Option<&[u8]> {
        match self {
            Self::AllValid => None,
            Self::Bytes(values) => Some(values),
        }
    }

    /// Return whether the row is valid after column construction validated the
    /// representation.  An out-of-range row returns `None`.
    pub(super) fn is_valid(&self, row: usize, row_count: usize) -> Option<bool> {
        if row >= row_count {
            return None;
        }
        match self {
            Self::AllValid => Some(true),
            Self::Bytes(values) => values.get(row).map(|value| *value == 1),
        }
    }
}
