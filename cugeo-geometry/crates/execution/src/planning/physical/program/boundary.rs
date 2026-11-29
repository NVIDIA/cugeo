// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Checking a stage's output boundary (domain, row identity, fields
//! and ordering) against the canonical requirement it implements.

use super::{
    capability::CapabilityContract,
    contract::{CanonicalContractDetail, ContractTarget, RequiredSubject},
    ir::BoundaryDomain,
};
use super::{ProgramVerificationCode, ProgramVerificationError};
use cugeo_geometry_plan::{
    BoundRelationKind, BoundRoot, CanonicalPlan, EvaluationDomain, JoinKind, RowIdentity,
};

pub(super) fn verify_boundary(
    plan: &CanonicalPlan,
    stage: &super::ir::PhysicalStage,
    subject: RequiredSubject,
    required: &super::contract::RequiredCapability,
    target: ContractTarget,
) -> Result<(), ProgramVerificationError> {
    let boundary = stage.output();
    if boundary.residency() != target.residency() {
        return Err(ProgramVerificationError::new(
            ProgramVerificationCode::BoundaryMismatch,
            format!("{subject:?}"),
            "boundary residency differs from the sealed contract target",
        ));
    }
    if boundary.ordering() != required.contract().output_ordering() {
        return Err(ProgramVerificationError::new(
            ProgramVerificationCode::BoundaryMismatch,
            format!("{subject:?}"),
            "boundary ordering differs from the selected capability output behavior",
        ));
    }
    let expected_row_identity = match required.canonical() {
        CanonicalContractDetail::Relation {
            relation_kind,
            row_identity,
            ..
        } => match (relation_kind, row_identity) {
            (BoundRelationKind::Unit, RowIdentity::Unit { .. }) => {
                super::capability::RowIdentityContract::Unit
            }
            (BoundRelationKind::Read { .. }, RowIdentity::Source { .. }) => {
                super::capability::RowIdentityContract::Source
            }
            (
                BoundRelationKind::Project { .. }
                | BoundRelationKind::Filter { .. }
                | BoundRelationKind::Sort { .. }
                | BoundRelationKind::Window { .. }
                | BoundRelationKind::Limit { .. },
                RowIdentity::Preserve { .. },
            ) => super::capability::RowIdentityContract::PreserveInput,
            (BoundRelationKind::Join { join, .. }, RowIdentity::Join { null_extended, .. }) => {
                let null_extension = match join {
                    JoinKind::Inner => super::capability::JoinNullExtensionContract::None,
                    JoinKind::Left => super::capability::JoinNullExtensionContract::Right,
                    JoinKind::Right => super::capability::JoinNullExtensionContract::Left,
                    JoinKind::Full => super::capability::JoinNullExtensionContract::Both,
                    JoinKind::Semi | JoinKind::Anti => {
                        super::capability::JoinNullExtensionContract::None
                    }
                };
                if *null_extended
                    != (null_extension != super::capability::JoinNullExtensionContract::None)
                {
                    return Err(ProgramVerificationError::new(
                        ProgramVerificationCode::BoundaryMismatch,
                        format!("{subject:?}"),
                        "canonical join row identity disagrees with exact null-extension behavior",
                    ));
                }
                super::capability::RowIdentityContract::Join { null_extension }
            }
            (BoundRelationKind::KnnJoin { .. }, RowIdentity::Join { null_extended, .. }) => {
                if *null_extended {
                    return Err(ProgramVerificationError::new(
                        ProgramVerificationCode::BoundaryMismatch,
                        format!("{subject:?}"),
                        "canonical KNN join row identity cannot be null-extended",
                    ));
                }
                super::capability::RowIdentityContract::Join {
                    null_extension: super::capability::JoinNullExtensionContract::None,
                }
            }
            (BoundRelationKind::Aggregate { .. }, RowIdentity::Group { .. }) => {
                super::capability::RowIdentityContract::Group
            }
            (BoundRelationKind::Scalarize { .. }, RowIdentity::Scalarize { .. }) => {
                super::capability::RowIdentityContract::Scalarize
            }
            _ => {
                return Err(ProgramVerificationError::new(
                    ProgramVerificationCode::BoundaryMismatch,
                    format!("{subject:?}"),
                    "canonical relation and row-identity transformation disagree",
                ));
            }
        },
        CanonicalContractDetail::TopK { row_identity, .. } => match row_identity {
            RowIdentity::Preserve { .. } => super::capability::RowIdentityContract::PreserveInput,
            _ => {
                return Err(ProgramVerificationError::new(
                    ProgramVerificationCode::BoundaryMismatch,
                    format!("{subject:?}"),
                    "fused TopK must preserve input row identity",
                ));
            }
        },
        CanonicalContractDetail::Expression { domain, .. } => match domain {
            EvaluationDomain::Scalar => super::capability::RowIdentityContract::NotApplicable,
            EvaluationDomain::Rows { .. }
            | EvaluationDomain::JoinPairs { .. }
            | EvaluationDomain::Pair { .. } => {
                super::capability::RowIdentityContract::PreserveDomain
            }
        },
        CanonicalContractDetail::Requirement { .. } => {
            super::capability::RowIdentityContract::NotApplicable
        }
        CanonicalContractDetail::Result { root, .. } => match root {
            BoundRoot::Relation { .. } => super::capability::RowIdentityContract::PreserveInput,
            BoundRoot::Evaluate { domain, .. } => match domain {
                EvaluationDomain::Scalar => super::capability::RowIdentityContract::NotApplicable,
                EvaluationDomain::Rows { .. }
                | EvaluationDomain::JoinPairs { .. }
                | EvaluationDomain::Pair { .. } => {
                    super::capability::RowIdentityContract::PreserveDomain
                }
            },
        },
    };
    if required.contract().row_identity() != expected_row_identity {
        return Err(ProgramVerificationError::new(
            ProgramVerificationCode::BoundaryMismatch,
            format!("{subject:?}"),
            "selected capability row-identity behavior differs from canonical meaning",
        ));
    }
    let expected_domain = match required.canonical() {
        CanonicalContractDetail::Relation {
            row_identity,
            fields,
            ..
        } => {
            let RequiredSubject::Relation(relation) = subject else {
                return Err(ProgramVerificationError::new(
                    ProgramVerificationCode::BoundaryMismatch,
                    format!("{subject:?}"),
                    "relation detail has a non-relation subject",
                ));
            };
            verify_boundary_fields(boundary, fields, required.contract())?;
            BoundaryDomain::RelationRows {
                relation,
                row_identity: row_identity.clone(),
            }
        }
        CanonicalContractDetail::TopK {
            limit_relation,
            row_identity,
            fields,
            ..
        } => {
            verify_boundary_fields(boundary, fields, required.contract())?;
            BoundaryDomain::RelationRows {
                relation: *limit_relation,
                row_identity: row_identity.clone(),
            }
        }
        CanonicalContractDetail::Expression { domain, .. } => {
            if !boundary.fields().is_empty() {
                return Err(ProgramVerificationError::new(
                    ProgramVerificationCode::BoundaryMismatch,
                    format!("{subject:?}"),
                    "expression boundary must carry its anonymous value through the capability contract",
                ));
            }
            BoundaryDomain::Scalar {
                domain: domain.clone(),
            }
        }
        CanonicalContractDetail::Requirement { requirement } => {
            if !boundary.fields().is_empty() {
                return Err(ProgramVerificationError::new(
                    ProgramVerificationCode::BoundaryMismatch,
                    format!("{subject:?}"),
                    "requirement boundary cannot carry fields",
                ));
            }
            BoundaryDomain::Scalar {
                domain: requirement.domain.clone(),
            }
        }
        CanonicalContractDetail::Result { root, result } => match root {
            BoundRoot::Relation { relation } => {
                let logical = plan
                    .graph()
                    .relations
                    .iter()
                    .find(|candidate| candidate.id == *relation)
                    .expect("contract derivation validated result relation");
                let row_identity = match logical.kind {
                    BoundRelationKind::Limit { input: sort, .. } => plan
                        .graph()
                        .relations
                        .iter()
                        .find(|candidate| candidate.id == sort)
                        .and_then(|candidate| match candidate.kind {
                            BoundRelationKind::Sort { input, .. } => {
                                Some(RowIdentity::Preserve { input })
                            }
                            _ => None,
                        })
                        .unwrap_or_else(|| logical.row_identity.clone()),
                    _ => logical.row_identity.clone(),
                };
                verify_boundary_fields(boundary, &result.fields, required.contract())?;
                BoundaryDomain::RelationRows {
                    relation: *relation,
                    row_identity,
                }
            }
            BoundRoot::Evaluate { domain, .. } => {
                if !boundary.fields().is_empty() {
                    return Err(ProgramVerificationError::new(
                        ProgramVerificationCode::BoundaryMismatch,
                        "result",
                        "scalar result boundary cannot carry relation fields",
                    ));
                }
                BoundaryDomain::Scalar {
                    domain: domain.clone(),
                }
            }
        },
    };
    if boundary.domain() != &expected_domain {
        return Err(ProgramVerificationError::new(
            ProgramVerificationCode::BoundaryMismatch,
            format!("{subject:?}"),
            "boundary domain or row identity differs from canonical meaning",
        ));
    }
    Ok(())
}

fn verify_boundary_fields(
    boundary: &super::ir::PhysicalBoundary,
    fields: &[cugeo_geometry_plan::Field],
    contract: &CapabilityContract,
) -> Result<(), ProgramVerificationError> {
    if boundary.fields().len() != fields.len() || contract.outputs().len() != fields.len() {
        return Err(ProgramVerificationError::new(
            ProgramVerificationCode::BoundaryMismatch,
            "boundary fields",
            "boundary, canonical, and capability output widths differ",
        ));
    }
    for ((actual, expected), value) in boundary.fields().iter().zip(fields).zip(contract.outputs())
    {
        if actual.field() != expected
            || actual.layout() != value.layout()
            || &expected.value_type != value.value_type()
            || boundary.residency() != value.residency()
        {
            return Err(ProgramVerificationError::new(
                ProgramVerificationCode::BoundaryMismatch,
                expected.id.to_string(),
                "boundary field differs from canonical and capability output",
            ));
        }
    }
    Ok(())
}
