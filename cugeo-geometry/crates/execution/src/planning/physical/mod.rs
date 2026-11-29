// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Backend-neutral, metadata-only physical planning.
//!
//! Capability contracts and physical graphs describe an execution program.
//! They do not load native code or grant runtime authority.

pub mod capability;
pub mod contract;
mod exact_contract;
pub mod ir;
mod lower;
mod program;
mod seal;
pub mod select;

pub use lower::{
    lower, lower_physical_program, lower_with_options, LoweringErrorCode, UnsupportedPhysicalPlan,
};
pub use program::{
    PhysicalProgram, ProgramVerificationCode, ProgramVerificationError, SelectedCapability,
};

/// The action a planning failure permits, assigned where it is produced.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PlanningFailureKind {
    Internal,
    MissingCapability,
    ResourceLimit,
}
