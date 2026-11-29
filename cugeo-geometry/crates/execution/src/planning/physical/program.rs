// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Opaque, sealed physical planning product.
//!
//! The sealed `PhysicalProgram` (construction by the lowerer,
//! re-verification against a canonical plan, accessors and serialization),
//! its per-operation capability selections and verification errors.

use super::{capability, contract, ir};
use super::{
    capability::{CapabilityContract, CapabilityLimits, ImplementationIdentity},
    contract::{derive_required_capabilities, ContractTarget, RequiredCapabilitySet},
    ir::{PhysicalGraph, PhysicalLimits, PhysicalStageId},
    seal,
};
use cugeo_geometry_plan::CanonicalPlan;
use serde::Serialize;
use std::fmt;

mod boundary;
mod dependency;
mod semantic;

pub(super) use dependency::CanonicalDependencyIndex;
use semantic::{verify_coverage, verify_selections, verify_semantic_bindings};

/// A physical program is created only by the lowerer. It intentionally has no
/// public constructor and no `Deserialize` implementation. Native admission is
/// a later, separately authenticated step.
#[derive(Clone, Debug)]
pub struct PhysicalProgram {
    contract_digest: [u8; 64],
    canonical_plan_fingerprint: String,
    declaration_fingerprint: String,
    contract_target: ContractTarget,
    physical_limits: PhysicalLimits,
    capability_limits: CapabilityLimits,
    graph: PhysicalGraph,
    selections: Vec<SelectedCapability>,
    seal: String,
}

/// The contract one physical operation carries, with its stage's
/// implementation identity. Ordered `(stage, operation_index)` coordinates make
/// the binding deterministic and complete. The contract is the canonical
/// requirement itself: there is no catalog to select it from, and
/// verification re-derives it from the plan.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct SelectedCapability {
    stage: PhysicalStageId,
    operation_index: u32,
    identity: ImplementationIdentity,
    contract: CapabilityContract,
}

impl SelectedCapability {
    pub(super) fn new(
        stage: PhysicalStageId,
        operation_index: u32,
        identity: ImplementationIdentity,
        contract: CapabilityContract,
    ) -> Self {
        Self {
            stage,
            operation_index,
            identity,
            contract,
        }
    }

    pub const fn stage(&self) -> PhysicalStageId {
        self.stage
    }

    pub const fn operation_index(&self) -> u32 {
        self.operation_index
    }

    pub fn identity(&self) -> &ImplementationIdentity {
        &self.identity
    }

    pub fn contract(&self) -> &CapabilityContract {
        &self.contract
    }
}

impl PhysicalProgram {
    /// `required` is `derive_required_capabilities` of `plan` under these
    /// options, which the lowerer derived.
    pub(super) fn try_new(
        plan: &CanonicalPlan,
        required: &RequiredCapabilitySet,
        contract_target: ContractTarget,
        physical_limits: PhysicalLimits,
        capability_limits: CapabilityLimits,
        graph: PhysicalGraph,
        selections: Vec<SelectedCapability>,
    ) -> Result<Self, ProgramVerificationError> {
        verify_coverage(plan, &graph)?;
        verify_semantic_bindings(plan, &graph, &selections, required, contract_target)?;
        verify_selections(&graph, &selections)?;
        let canonical_plan_fingerprint = seal::canonical_plan(plan);
        let declaration_fingerprint = plan.declaration_fingerprint().to_owned();
        let seal = seal::physical_program(
            &canonical_plan_fingerprint,
            &declaration_fingerprint,
            contract_target,
            physical_limits,
            capability_limits,
            &graph,
            &selections,
        );
        Ok(Self {
            contract_digest: *crate::data::c_abi::CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST,
            canonical_plan_fingerprint,
            declaration_fingerprint,
            contract_target,
            physical_limits,
            capability_limits,
            graph,
            selections,
            seal,
        })
    }

    pub const fn contract_digest(&self) -> &[u8; 64] {
        &self.contract_digest
    }

    pub fn canonical_plan_fingerprint(&self) -> &str {
        &self.canonical_plan_fingerprint
    }

    pub fn declaration_fingerprint(&self) -> &str {
        &self.declaration_fingerprint
    }

    pub const fn contract_target(&self) -> ContractTarget {
        self.contract_target
    }

    pub const fn physical_limits(&self) -> PhysicalLimits {
        self.physical_limits
    }

    pub const fn capability_limits(&self) -> CapabilityLimits {
        self.capability_limits
    }

    pub fn graph(&self) -> &PhysicalGraph {
        &self.graph
    }

    pub fn selected_capabilities(&self) -> &[SelectedCapability] {
        &self.selections
    }

    pub fn seal(&self) -> &str {
        &self.seal
    }

    /// Rebind the program to the authoritative canonical plan: re-derive every
    /// required contract, check each selection against it, and recompute the
    /// seal. This validates planning integrity; it does not load code or grant
    /// native execution authority.
    ///
    /// # Errors
    /// Returns `ProgramVerificationError` for ABI/plan identity mismatch, incomplete
    /// coverage, invalid selections/requirements or a changed program seal.
    pub fn verify(&self, plan: &CanonicalPlan) -> Result<(), ProgramVerificationError> {
        if self.contract_digest != *crate::data::c_abi::CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST {
            return Err(ProgramVerificationError::new(
                ProgramVerificationCode::UnsupportedFormat,
                "physical program",
                "physical contract digest differs",
            ));
        }
        verify_coverage(plan, &self.graph)?;
        let required = derive_required_capabilities(
            plan,
            self.contract_target,
            self.physical_limits,
            self.capability_limits,
        )
        .map_err(|error| {
            ProgramVerificationError::new(
                ProgramVerificationCode::CanonicalPlanMismatch,
                error.subject(),
                error.detail(),
            )
        })?;
        verify_semantic_bindings(
            plan,
            &self.graph,
            &self.selections,
            &required,
            self.contract_target,
        )?;
        verify_selections(&self.graph, &self.selections)?;
        let canonical = seal::canonical_plan(plan);
        if self.canonical_plan_fingerprint != canonical
            || self.declaration_fingerprint != plan.declaration_fingerprint()
        {
            return Err(ProgramVerificationError::new(
                ProgramVerificationCode::CanonicalPlanMismatch,
                "canonical plan",
                "program was sealed for a different verified logical plan or declaration snapshot",
            ));
        }
        let expected = seal::physical_program(
            &canonical,
            plan.declaration_fingerprint(),
            self.contract_target,
            self.physical_limits,
            self.capability_limits,
            &self.graph,
            &self.selections,
        );
        if self.seal != expected {
            return Err(ProgramVerificationError::new(
                ProgramVerificationCode::SealMismatch,
                "physical program",
                "physical program seal does not match its contents",
            ));
        }
        Ok(())
    }

    /// Stable descriptive JSON. Possession or editing of these bytes cannot
    /// recreate `PhysicalProgram` because the type has no wire constructor.
    pub fn explain_json(&self) -> String {
        #[derive(Serialize)]
        struct Explain<'a> {
            status: &'static str,
            contract_digest: &'a str,
            canonical_plan_fingerprint: &'a str,
            declaration_fingerprint: &'a str,
            contract_target: ContractTarget,
            physical_limits: PhysicalLimits,
            capability_limits: CapabilityLimits,
            graph: &'a PhysicalGraph,
            selected_capabilities: &'a [SelectedCapability],
            seal: &'a str,
            executable_authority: bool,
        }
        serde_json::to_string_pretty(&Explain {
            status: "ready",
            contract_digest: std::str::from_utf8(&self.contract_digest)
                .expect("generated digest is ASCII"),
            canonical_plan_fingerprint: &self.canonical_plan_fingerprint,
            declaration_fingerprint: &self.declaration_fingerprint,
            contract_target: self.contract_target,
            physical_limits: self.physical_limits,
            capability_limits: self.capability_limits,
            graph: &self.graph,
            selected_capabilities: &self.selections,
            seal: &self.seal,
            executable_authority: false,
        })
        .expect("validated physical program serializes to finite JSON")
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ProgramVerificationCode {
    UnsupportedFormat,
    CanonicalPlanMismatch,
    CoverageMismatch,
    ResultMismatch,
    SemanticProfileMismatch,
    SemanticMismatch,
    DependencyMismatch,
    BoundaryMismatch,
    SealMismatch,
    UnsupportedDisposition,
    CapabilitySelectionMismatch,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ProgramVerificationError {
    code: ProgramVerificationCode,
    subject: String,
    detail: String,
}

impl ProgramVerificationError {
    fn new(
        code: ProgramVerificationCode,
        subject: impl Into<String>,
        detail: impl Into<String>,
    ) -> Self {
        Self {
            code,
            subject: subject.into(),
            detail: detail.into(),
        }
    }

    pub const fn code(&self) -> ProgramVerificationCode {
        self.code
    }

    pub fn subject(&self) -> &str {
        &self.subject
    }

    pub fn detail(&self) -> &str {
        &self.detail
    }
}

impl fmt::Display for ProgramVerificationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{:?} for {}: {}",
            self.code, self.subject, self.detail
        )
    }
}

impl std::error::Error for ProgramVerificationError {}

#[cfg(test)]
mod tests;
