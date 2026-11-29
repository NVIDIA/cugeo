// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Exact, provider-neutral implementation capability declarations.
//!
//! A contract is descriptive metadata derived from the canonical plan. It
//! states what one physical operation must do; native image verification and
//! executable authority remain separate runtime responsibilities.

pub use super::ir::PhysicalCountKind as CountKind;
use super::ir::{ColumnarLayout, OrderingContract, PhysicalOpKind, Residency};
use super::{exact_contract, PlanningFailureKind};
use cugeo_geometry_plan::{
    catalog::Operation, Axes, DataType, ErrorPhase, JoinKind, KnnDistanceMode, NullPlacement,
    RequirementKind, Shape, SortDirection, TimeUnit, ValueType,
};
use serde::{Serialize, Serializer};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

mod contracts;
mod identity;
mod validate;
mod window;
pub use contracts::*;
pub use identity::*;
use validate::*;
pub use window::WindowFunctionContract;

pub fn capability_schema_digest() -> cugeo_geometry_plan::ContentDigest {
    static DIGEST: std::sync::OnceLock<cugeo_geometry_plan::ContentDigest> =
        std::sync::OnceLock::new();
    *DIGEST.get_or_init(|| {
        cugeo_geometry_plan::ContentDigest::of(&serde_json::json!({
            "domain": "cugeo/capability-schema",
            "capability": include_str!("capability.rs"),
            "identity": include_str!("capability/identity.rs"),
            "contracts": include_str!("capability/contracts.rs"),
            "window": include_str!("capability/window.rs"),
            "ir_boundary": include_str!("ir/boundary.rs"),
            "ir_operation": include_str!("ir/operation.rs"),
            "failure": include_str!("mod.rs"),
            "plan_schema": cugeo_geometry_plan::plan_schema_digest()
        }))
    })
}

/// Complete exact-match portion of a capability.  Capability IDs and provider
/// identities deliberately sit outside this value so differently named provider
/// capabilities can satisfy the same requirement only when all contracts match.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct CapabilityContract {
    operation: OperatorContract,
    domain: EvaluationDomainClass,
    output_ordering: OrderingContract,
    row_identity: RowIdentityContract,
    inputs: Vec<ValueContract>,
    outputs: Vec<ValueContract>,
    nulls: NullContract,
    stream: StreamContract,
    synchronization: SynchronizationContract,
    resources: ResourceContract,
}

impl CapabilityContract {
    #[allow(clippy::too_many_arguments)]
    /// # Errors
    /// Returns a capability error for invalid operator/domain/type/NULL contracts
    /// or signature cardinality/text limits.
    pub fn try_new(
        operation: OperatorContract,
        domain: EvaluationDomainClass,
        output_ordering: OrderingContract,
        row_identity: RowIdentityContract,
        inputs: Vec<ValueContract>,
        outputs: Vec<ValueContract>,
        nulls: NullContract,
        stream: StreamContract,
        synchronization: SynchronizationContract,
        resources: ResourceContract,
        limits: CapabilityLimits,
    ) -> Result<Self, CapabilityError> {
        let nested_count = match &operation {
            OperatorContract::Aggregate { aggregates } => aggregates.len(),
            OperatorContract::Window { functions, .. } => functions.len(),
            OperatorContract::Sort { directions, .. }
            | OperatorContract::TopK { directions, .. } => directions.len(),
            OperatorContract::RequirementValidation { requirements } => requirements.len(),
            _ => 0,
        };
        let value_count = inputs
            .len()
            .checked_add(outputs.len())
            .and_then(|count| count.checked_add(nested_count))
            .ok_or_else(|| {
                CapabilityError::limit("capability signature", "value count overflow")
            })?;
        if value_count > limits.values_per_signature {
            return Err(CapabilityError::limit(
                "capability signature",
                "too many input or output values",
            ));
        }
        validate_operator(&operation, domain, &inputs, &outputs, nulls, limits)?;
        Ok(Self {
            operation,
            domain,
            output_ordering,
            row_identity,
            inputs,
            outputs,
            nulls,
            stream,
            synchronization,
            resources,
        })
    }

    pub fn operation(&self) -> &OperatorContract {
        &self.operation
    }
    pub const fn domain(&self) -> EvaluationDomainClass {
        self.domain
    }
    pub const fn output_ordering(&self) -> OrderingContract {
        self.output_ordering
    }
    pub const fn row_identity(&self) -> RowIdentityContract {
        self.row_identity
    }
    pub fn inputs(&self) -> &[ValueContract] {
        &self.inputs
    }
    pub fn outputs(&self) -> &[ValueContract] {
        &self.outputs
    }
    pub const fn nulls(&self) -> NullContract {
        self.nulls
    }
    pub const fn stream(&self) -> StreamContract {
        self.stream
    }
    pub const fn synchronization(&self) -> SynchronizationContract {
        self.synchronization
    }
    pub const fn resources(&self) -> ResourceContract {
        self.resources
    }

    #[cfg(test)]
    pub(super) fn test_set_output_ordering(&mut self, ordering: OrderingContract) {
        self.output_ordering = ordering;
    }

    #[cfg(test)]
    pub(super) fn test_set_row_identity(&mut self, row_identity: RowIdentityContract) {
        self.row_identity = row_identity;
    }
}

pub(crate) fn expected_output_behavior(
    operation: &OperatorContract,
    domain: EvaluationDomainClass,
) -> (OrderingContract, RowIdentityContract) {
    match operation {
        OperatorContract::Unit => (OrderingContract::Unspecified, RowIdentityContract::Unit),
        OperatorContract::Read => (OrderingContract::Unspecified, RowIdentityContract::Source),
        OperatorContract::Project | OperatorContract::Filter | OperatorContract::Limit { .. } => (
            OrderingContract::PreserveInput,
            RowIdentityContract::PreserveInput,
        ),
        OperatorContract::RelationalJoin { join } => (
            OrderingContract::Unspecified,
            match join {
                StableJoinKind::Inner => RowIdentityContract::Join {
                    null_extension: JoinNullExtensionContract::None,
                },
                StableJoinKind::Left => RowIdentityContract::Join {
                    null_extension: JoinNullExtensionContract::Right,
                },
                StableJoinKind::Right => RowIdentityContract::Join {
                    null_extension: JoinNullExtensionContract::Left,
                },
                StableJoinKind::Full => RowIdentityContract::Join {
                    null_extension: JoinNullExtensionContract::Both,
                },
                StableJoinKind::Semi | StableJoinKind::Anti => RowIdentityContract::Join {
                    null_extension: JoinNullExtensionContract::None,
                },
            },
        ),
        OperatorContract::KnnJoin { .. } => (
            OrderingContract::CanonicalPairOrder,
            RowIdentityContract::Join {
                null_extension: JoinNullExtensionContract::None,
            },
        ),
        OperatorContract::Aggregate { .. } => {
            (OrderingContract::Unspecified, RowIdentityContract::Group)
        }
        OperatorContract::Scalarize => (
            OrderingContract::Unspecified,
            RowIdentityContract::Scalarize,
        ),
        OperatorContract::Sort { .. } | OperatorContract::TopK { .. } => (
            OrderingContract::ExplicitKeys,
            RowIdentityContract::PreserveInput,
        ),
        // The rows come out grouped by partition, but no order is promised.
        OperatorContract::Window { .. } => (
            OrderingContract::Unspecified,
            RowIdentityContract::PreserveInput,
        ),
        OperatorContract::Result { shape, .. } if *shape == StableShape::Relation => (
            OrderingContract::PreserveInput,
            RowIdentityContract::PreserveInput,
        ),
        OperatorContract::Field
        | OperatorContract::Literal
        | OperatorContract::Parameter
        | OperatorContract::ScalarCall { .. }
            if domain != EvaluationDomainClass::Scalar =>
        {
            (
                OrderingContract::PreserveInput,
                RowIdentityContract::PreserveDomain,
            )
        }
        OperatorContract::Result {
            shape: StableShape::Vector,
            ..
        } if domain != EvaluationDomainClass::Scalar => (
            OrderingContract::PreserveInput,
            RowIdentityContract::PreserveDomain,
        ),
        OperatorContract::Field
        | OperatorContract::Literal
        | OperatorContract::Parameter
        | OperatorContract::ScalarCall { .. }
        | OperatorContract::RequirementValidation { .. }
        | OperatorContract::Result { .. } => (
            OrderingContract::Unspecified,
            RowIdentityContract::NotApplicable,
        ),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CapabilityErrorCode {
    UnsupportedVersion,
    InvalidLimit,
    LimitExceeded,
    InvalidVersion,
    InvalidText,
    InvalidDigest,
    InvalidIdentity,
    InvalidContract,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct CapabilityError {
    kind: PlanningFailureKind,
    code: CapabilityErrorCode,
    subject: String,
    detail: String,
}

impl CapabilityError {
    pub fn new(
        code: CapabilityErrorCode,
        kind: PlanningFailureKind,
        subject: impl Into<String>,
        detail: impl Into<String>,
    ) -> Self {
        Self {
            kind,
            code,
            subject: subject.into(),
            detail: detail.into(),
        }
    }
    fn limit(subject: impl Into<String>, detail: impl Into<String>) -> Self {
        Self::new(
            CapabilityErrorCode::LimitExceeded,
            PlanningFailureKind::ResourceLimit,
            subject,
            detail,
        )
    }
    fn invalid(subject: impl Into<String>, detail: impl Into<String>) -> Self {
        Self::new(
            CapabilityErrorCode::InvalidContract,
            PlanningFailureKind::Internal,
            subject,
            detail,
        )
    }
    fn missing(subject: impl Into<String>, detail: impl Into<String>) -> Self {
        Self::new(
            CapabilityErrorCode::InvalidContract,
            PlanningFailureKind::MissingCapability,
            subject,
            detail,
        )
    }
    pub const fn kind(&self) -> PlanningFailureKind {
        self.kind
    }
    pub const fn code(&self) -> CapabilityErrorCode {
        self.code
    }
    pub fn subject(&self) -> &str {
        &self.subject
    }
    pub fn detail(&self) -> &str {
        &self.detail
    }
}

impl fmt::Display for CapabilityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?} for {}: {}", self.code, self.subject, self.detail)
    }
}

impl std::error::Error for CapabilityError {}

#[cfg(test)]
mod tests;
