// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Deterministic fingerprints for physical planning authority.

use super::{
    capability::CapabilityLimits,
    contract::ContractTarget,
    ir::{PhysicalGraph, PhysicalLimits},
    program::SelectedCapability,
};
use cugeo_geometry_plan::CanonicalPlan;
use serde::Serialize;
use sha2::{Digest, Sha256};

#[derive(Serialize)]
struct FingerprintEnvelope<'a, T> {
    domain: &'static str,
    value: &'a T,
}

fn fingerprint<T: Serialize>(domain: &'static str, value: &T) -> String {
    let bytes = serde_json::to_vec(&FingerprintEnvelope { domain, value })
        .expect("validated physical planning values serialize to finite JSON");
    format!("{:x}", Sha256::digest(&bytes))
}

pub(super) fn canonical_plan(plan: &CanonicalPlan) -> String {
    fingerprint("spatial-execution/canonical-plan", plan)
}

#[derive(Serialize)]
struct ProgramSeal<'a> {
    contract_digest: &'a str,
    canonical_plan_fingerprint: &'a str,
    declaration_fingerprint: &'a str,
    contract_target: ContractTarget,
    physical_limits: PhysicalLimits,
    capability_limits: CapabilityLimits,
    graph: &'a PhysicalGraph,
    selections: &'a [SelectedCapability],
}

/// The seal covers the plan, the lowering options and the complete lowered
/// program, including every selection's contract. There is no capability
/// catalog: selections are derived from the plan's own requirements, and
/// `PhysicalProgram::verify` re-derives them rather than consulting one.
pub(super) fn physical_program(
    canonical_plan_fingerprint: &str,
    declaration_fingerprint: &str,
    contract_target: ContractTarget,
    physical_limits: PhysicalLimits,
    capability_limits: CapabilityLimits,
    graph: &PhysicalGraph,
    selections: &[SelectedCapability],
) -> String {
    fingerprint(
        "spatial-execution/physical-program-seal",
        &ProgramSeal {
            contract_digest: std::str::from_utf8(
                crate::data::c_abi::CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST,
            )
            .expect("generated digest is ASCII"),
            canonical_plan_fingerprint,
            declaration_fingerprint,
            contract_target,
            physical_limits,
            capability_limits,
            graph,
            selections,
        },
    )
}
