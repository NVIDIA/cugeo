// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Pure-Rust, backend-neutral physical-plan vocabulary.
//!
//! These values are descriptive.  In particular, neither a serialized graph nor
//! a successfully validated graph grants permission to load or execute native
//! code.  Runtime admission wraps a graph in a separate opaque authority token.
//!
//! The IR contract identity, bounded ids, hard limits, text bounds and validation
//! errors, and re-exports the vocabulary of its submodules under one path.

use super::capability;
use serde::Serialize;
use std::fmt;

mod boundary;
mod graph;
mod operation;

pub use boundary::*;
pub use graph::*;
pub use operation::*;

pub use crate::data::c_abi::CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST;
/// Smallest text budget that can always carry a valid structured limit diagnostic.
pub const MIN_PHYSICAL_STRING_BYTES: usize = 25;

macro_rules! bounded_id {
    ($name:ident, $subject:literal) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
        #[serde(transparent)]
        pub struct $name(u32);

        impl $name {
            /// # Errors
            /// Returns `LimitExceeded` when `value` is at or above `exclusive_limit`.
            pub fn new(value: u32, exclusive_limit: u32) -> Result<Self, IrValidationError> {
                if value >= exclusive_limit {
                    return Err(IrValidationError::new(
                        IrValidationCode::LimitExceeded,
                        $subject,
                        format!("id {value} is outside 0..{exclusive_limit}"),
                    ));
                }
                Ok(Self(value))
            }

            pub const fn get(self) -> u32 {
                self.0
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                self.0.fmt(f)
            }
        }
    };
}

bounded_id!(PhysicalStageId, "stage");
bounded_id!(PhysicalBoundaryId, "boundary");

/// Hard limits are part of the planning contract.  The fields are private so a
/// caller cannot accidentally construct a zero or internally inconsistent set.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct PhysicalLimits {
    stages: u32,
    boundaries: u32,
    operators: usize,
    assignments: usize,
    edges: usize,
    diagnostics: usize,
    string_bytes: usize,
}

impl PhysicalLimits {
    #[allow(clippy::too_many_arguments)]
    /// # Errors
    /// Returns `InvalidLimit` for zero count bounds or `string_bytes` below
    /// `MIN_PHYSICAL_STRING_BYTES`.
    pub fn try_new(
        stages: u32,
        boundaries: u32,
        operators: usize,
        assignments: usize,
        edges: usize,
        diagnostics: usize,
        string_bytes: usize,
    ) -> Result<Self, IrValidationError> {
        if [
            stages as usize,
            boundaries as usize,
            operators,
            assignments,
            edges,
            diagnostics,
        ]
        .contains(&0)
            || string_bytes < MIN_PHYSICAL_STRING_BYTES
        {
            return Err(IrValidationError::new(
                IrValidationCode::InvalidLimit,
                "physical limits",
                format!(
                    "count limits must be positive and string_bytes must be at least {MIN_PHYSICAL_STRING_BYTES}"
                ),
            ));
        }
        Ok(Self {
            stages,
            boundaries,
            operators,
            assignments,
            edges,
            diagnostics,
            string_bytes,
        })
    }

    pub const fn stages(self) -> u32 {
        self.stages
    }
    pub const fn boundaries(self) -> u32 {
        self.boundaries
    }
    pub const fn operators(self) -> usize {
        self.operators
    }
    pub const fn assignments(self) -> usize {
        self.assignments
    }
    pub const fn edges(self) -> usize {
        self.edges
    }
    pub const fn diagnostics(self) -> usize {
        self.diagnostics
    }
    pub const fn string_bytes(self) -> usize {
        self.string_bytes
    }
}

impl Default for PhysicalLimits {
    fn default() -> Self {
        Self {
            stages: 1_024,
            boundaries: 4_096,
            operators: 16_384,
            assignments: 100_000,
            edges: 100_000,
            diagnostics: 1_000,
            string_bytes: 1024 * 1024,
        }
    }
}

fn validate_text(subject: &str, value: &str, maximum: usize) -> Result<(), IrValidationError> {
    if value.is_empty() || value.len() > maximum || value.chars().any(char::is_control) {
        return Err(IrValidationError::new(
            IrValidationCode::InvalidText,
            subject,
            "text must be nonempty, bounded, and contain no control characters",
        ));
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum IrValidationCode {
    ContractMismatch,
    InvalidLimit,
    LimitExceeded,
    InvalidText,
    InvalidOperation,
    InvalidImplementation,
    EmptyStage,
    NonCanonicalStageOrder,
    DuplicateBoundary,
    MissingOrFutureBoundary,
    InvalidBoundary,
    DuplicateField,
    UnknownAssignedStage,
    AssignmentMismatch,
    DuplicateAssignment,
    MissingDisposition,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct IrValidationError {
    code: IrValidationCode,
    subject: String,
    detail: String,
}

impl IrValidationError {
    pub fn new(
        code: IrValidationCode,
        subject: impl Into<String>,
        detail: impl Into<String>,
    ) -> Self {
        Self {
            code,
            subject: subject.into(),
            detail: detail.into(),
        }
    }
    fn limit(subject: impl Into<String>, detail: impl Into<String>) -> Self {
        Self::new(IrValidationCode::LimitExceeded, subject, detail)
    }
    fn duplicate_assignment(subject: &str) -> Self {
        Self::new(
            IrValidationCode::DuplicateAssignment,
            subject,
            "subject is owned by multiple stages",
        )
    }
    fn missing_disposition(subject: &str) -> Self {
        Self::new(
            IrValidationCode::MissingDisposition,
            subject,
            "owned subject has no disposition",
        )
    }
    pub const fn code(&self) -> IrValidationCode {
        self.code
    }
    pub fn subject(&self) -> &str {
        &self.subject
    }
    pub fn detail(&self) -> &str {
        &self.detail
    }
}

impl fmt::Display for IrValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?} for {}: {}", self.code, self.subject, self.detail)
    }
}

impl std::error::Error for IrValidationError {}

#[cfg(test)]
mod tests;
