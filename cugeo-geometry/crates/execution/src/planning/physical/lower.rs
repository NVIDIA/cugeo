// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Deterministic, bounded lowering from canonical meaning to physical IR.
//!
//! Lowering is deliberately fail-closed. Every canonical requirement becomes
//! an operation carrying that requirement's own contract. Parameter uses
//! with the same declaration share a producer and retain their occurrence ownership;
//! there is no capability catalog to match against. A plan whose contracts
//! cannot be derived is rejected here. Whether the loaded native image
//! implements a lowered program is decided by native admission, never by a
//! Rust-side declaration.

use super::{
    capability::{CapabilityContract, CapabilityLimits, ImplementationIdentity},
    contract::{
        derive_required_capabilities, CanonicalContractDetail, ContractTarget, RequiredCapability,
        RequiredSubject,
    },
    ir::{
        AssignmentDisposition, BoundaryDomain, BoundaryField, CanonicalSubject, Disposition,
        OrderingContract, PhysicalAggregate, PhysicalAggregateKind, PhysicalBoundary,
        PhysicalBoundaryId, PhysicalGraph, PhysicalLimits, PhysicalOperation, PhysicalSortKey,
        PhysicalStage, PhysicalStageId, CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST,
    },
    program::{CanonicalDependencyIndex, PhysicalProgram, SelectedCapability},
    seal, PlanningFailureKind,
};
#[cfg(all(test, feature = "cudf-request"))]
use crate::failure::RefusalClass;
use cugeo_geometry_plan::{
    BoundAggregate, BoundAggregateFunction, BoundExprKind, BoundRelationKind, BoundRoot,
    CanonicalPlan, RelationId, RowIdentity,
};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

/// Stable public error classes for fail-closed physical lowering.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum LoweringErrorCode {
    ContractDerivation,
    LimitExceeded,
    DependencyCycle,
    InvalidPhysicalGraph,
    ProgramVerification,
}

/// Serializable explanation returned instead of an executable program.
///
/// This type has no conversion into [`PhysicalProgram`]. Its serialized form is
/// descriptive and always states that it carries no executable authority.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct UnsupportedPhysicalPlan {
    status: &'static str,
    contract_digest: &'static str,
    canonical_plan_fingerprint: String,
    declaration_fingerprint: String,
    contract_target: ContractTarget,
    physical_limits: PhysicalLimits,
    capability_limits: CapabilityLimits,
    code: LoweringErrorCode,
    kind: PlanningFailureKind,
    subject: String,
    detail: String,
    executable_authority: bool,
}

impl UnsupportedPhysicalPlan {
    #[allow(clippy::too_many_arguments)]
    fn new(
        plan: &CanonicalPlan,
        contract_target: ContractTarget,
        physical_limits: PhysicalLimits,
        capability_limits: CapabilityLimits,
        code: LoweringErrorCode,
        kind: PlanningFailureKind,
        subject: impl Into<String>,
        detail: impl Into<String>,
    ) -> Self {
        if code == LoweringErrorCode::LimitExceeded {
            return Self::minimal_limit(
                contract_target,
                physical_limits,
                capability_limits,
                "physical planning",
                "a configured physical planning limit was exceeded",
            );
        }
        let mut unsupported = Self {
            status: "unsupported",
            contract_digest: std::str::from_utf8(
                crate::data::c_abi::CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST,
            )
            .expect("generated digest is ASCII"),
            canonical_plan_fingerprint: seal::canonical_plan(plan),
            declaration_fingerprint: plan.declaration_fingerprint().to_owned(),
            contract_target,
            physical_limits,
            capability_limits,
            code,
            kind,
            subject: subject.into(),
            detail: detail.into(),
            executable_authority: false,
        };
        if serialized_len(&unsupported).is_none_or(|bytes| bytes > physical_limits.string_bytes()) {
            unsupported = Self::minimal_limit(
                contract_target,
                physical_limits,
                capability_limits,
                "physical explanation",
                "unsupported explanation exceeds the configured text limit",
            );
            if kind == PlanningFailureKind::Internal {
                unsupported.code = code;
                unsupported.kind = kind;
                unsupported.detail = "internal physical planning failure".into();
            }
        }
        unsupported
    }

    fn from_contract(
        plan: &CanonicalPlan,
        target: ContractTarget,
        physical_limits: PhysicalLimits,
        capability_limits: CapabilityLimits,
        error: super::contract::ContractError,
    ) -> Self {
        Self::new(
            plan,
            target,
            physical_limits,
            capability_limits,
            if error.kind() == PlanningFailureKind::ResourceLimit {
                LoweringErrorCode::LimitExceeded
            } else {
                LoweringErrorCode::ContractDerivation
            },
            error.kind(),
            error.subject(),
            error.detail(),
        )
    }

    fn minimal_limit(
        contract_target: ContractTarget,
        physical_limits: PhysicalLimits,
        capability_limits: CapabilityLimits,
        subject: &'static str,
        detail: &'static str,
    ) -> Self {
        Self {
            status: "unsupported",
            contract_digest: std::str::from_utf8(
                crate::data::c_abi::CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST,
            )
            .expect("generated digest is ASCII"),
            canonical_plan_fingerprint: String::new(),
            declaration_fingerprint: String::new(),
            contract_target,
            physical_limits,
            capability_limits,
            code: LoweringErrorCode::LimitExceeded,
            kind: PlanningFailureKind::ResourceLimit,
            subject: subject.to_owned(),
            detail: detail.to_owned(),
            executable_authority: false,
        }
    }

    pub const fn status(&self) -> &str {
        self.status
    }

    pub const fn contract_digest(&self) -> &'static str {
        self.contract_digest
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

    pub const fn kind(&self) -> PlanningFailureKind {
        self.kind
    }

    pub const fn code(&self) -> LoweringErrorCode {
        self.code
    }

    pub fn subject(&self) -> &str {
        &self.subject
    }

    pub fn detail(&self) -> &str {
        &self.detail
    }

    pub const fn executable_authority(&self) -> bool {
        self.executable_authority
    }

    pub fn explain_json(&self) -> String {
        let limit = self.physical_limits.string_bytes();
        if let Ok(pretty) = serde_json::to_string_pretty(self) {
            if pretty.len() <= limit {
                return pretty;
            }
        }
        if let Ok(compact) = serde_json::to_string(self) {
            if compact.len() <= limit {
                return compact;
            }
        }
        if self.kind == PlanningFailureKind::Internal {
            return "{\"kind\":\"internal\"}".to_owned();
        }
        const LIMIT_JSON: &str = "{\"code\":\"limit_exceeded\"}";
        debug_assert!(LIMIT_JSON.len() <= limit);
        LIMIT_JSON.to_owned()
    }
}

impl fmt::Display for UnsupportedPhysicalPlan {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{:?} for {}: {}",
            self.code, self.subject, self.detail
        )
    }
}

impl std::error::Error for UnsupportedPhysicalPlan {}

/// Lower a canonical plan onto `implementation` using the default
/// backend-neutral contract target and limits.
#[allow(clippy::result_large_err)]
/// # Errors
/// Returns `UnsupportedPhysicalPlan` for unsupported contracts/encodings,
/// profile mismatch, compiler limits, graph construction or program verification failure.
pub fn lower(
    plan: &CanonicalPlan,
    implementation: &ImplementationIdentity,
) -> Result<PhysicalProgram, UnsupportedPhysicalPlan> {
    lower_with_options(
        plan,
        implementation,
        ContractTarget::default(),
        PhysicalLimits::default(),
        CapabilityLimits::default(),
    )
}

/// Lower with explicit bounded-planning options.
///
/// Every canonical requirement retains its contract and use-local occurrence
/// through its stage disposition. Equivalent parameter declarations share one
/// producer. `implementation` names the image the
/// program is for; program verification checks that its semantic profile is
/// the plan's.
#[allow(clippy::result_large_err)]
/// # Errors
/// Returns `UnsupportedPhysicalPlan` for unsupported contracts/encodings,
/// profile mismatch, compiler limits, graph construction or program verification failure.
pub fn lower_with_options(
    plan: &CanonicalPlan,
    implementation: &ImplementationIdentity,
    contract_target: ContractTarget,
    physical_limits: PhysicalLimits,
    capability_limits: CapabilityLimits,
) -> Result<PhysicalProgram, UnsupportedPhysicalPlan> {
    let required =
        derive_required_capabilities(plan, contract_target, physical_limits, capability_limits)
            .map_err(|error| {
                UnsupportedPhysicalPlan::from_contract(
                    plan,
                    contract_target,
                    physical_limits,
                    capability_limits,
                    error,
                )
            })?;

    let dependency_index = CanonicalDependencyIndex::new(plan);
    let mut order = topological_order(&dependency_index, required.requirements(), physical_limits)
        .map_err(|(code, subject, detail)| {
            UnsupportedPhysicalPlan::new(
                plan,
                contract_target,
                physical_limits,
                capability_limits,
                code,
                if code == LoweringErrorCode::LimitExceeded {
                    PlanningFailureKind::ResourceLimit
                } else {
                    PlanningFailureKind::Internal
                },
                subject,
                detail,
            )
        })?;

    let requirements: BTreeMap<_, _> = required
        .requirements()
        .iter()
        .map(|requirement| (requirement.subject(), requirement))
        .collect();
    let mut positions: BTreeMap<_, _> = order
        .iter()
        .copied()
        .enumerate()
        .map(|(position, subject)| (subject, (subject, position as u32, BTreeSet::new())))
        .collect();

    let mut parameters = plan
        .graph()
        .expressions
        .iter()
        .filter_map(|expression| {
            let BoundExprKind::Parameter { name } = &expression.kind else {
                return None;
            };
            Some((
                name,
                expression,
                positions[&RequiredSubject::Occurrence(expression.id)].1,
            ))
        })
        .collect::<Vec<_>>();
    parameters.sort_by(|a, b| a.0.cmp(b.0).then(a.2.cmp(&b.2)));
    for group in parameters.chunk_by(|a, b| a.0 == b.0) {
        let (_, first, _) = group[0];
        let producer = RequiredSubject::Occurrence(first.id);
        for (_, expression, _) in group {
            if expression.value_type != first.value_type {
                return Err(UnsupportedPhysicalPlan::new(
                    plan,
                    contract_target,
                    physical_limits,
                    capability_limits,
                    LoweringErrorCode::ContractDerivation,
                    PlanningFailureKind::Internal,
                    format!("parameter {}", group[0].0),
                    "parameter occurrences disagree on their declared type",
                ));
            }
            positions
                .get_mut(&RequiredSubject::Occurrence(expression.id))
                .unwrap()
                .0 = producer;
            positions
                .get_mut(&producer)
                .unwrap()
                .2
                .insert(expression.id);
        }
    }
    order.retain(|subject| positions[subject].0 == *subject);
    for (position, subject) in order.iter().enumerate() {
        positions.get_mut(subject).unwrap().1 = position as u32;
    }

    let mut stages = Vec::with_capacity(order.len());
    let mut selections = Vec::with_capacity(order.len());
    let mut relation_dispositions = BTreeMap::new();
    let mut occurrence_dispositions = BTreeMap::new();
    let mut requirement_dispositions = BTreeMap::new();

    for (position, subject) in order.iter().copied().enumerate() {
        let required_capability = requirements[&subject];
        let stage_id =
            PhysicalStageId::new(position as u32, physical_limits.stages()).map_err(|error| {
                unsupported_ir(
                    plan,
                    contract_target,
                    physical_limits,
                    capability_limits,
                    error,
                )
            })?;
        let boundary_id = PhysicalBoundaryId::new(position as u32, physical_limits.boundaries())
            .map_err(|error| {
                unsupported_ir(
                    plan,
                    contract_target,
                    physical_limits,
                    capability_limits,
                    error,
                )
            })?;
        let inputs = dependency_index
            .dependencies(subject)
            .iter()
            .copied()
            .map(|dependency| {
                let dependency_position = positions[&positions[&dependency].0].1;
                PhysicalBoundaryId::new(dependency_position, physical_limits.boundaries())
                    .expect("topological positions were already checked against boundary limits")
            })
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let operation = operation(plan, required_capability);
        let output =
            boundary(plan, required_capability, boundary_id, contract_target).map_err(|error| {
                unsupported_ir(
                    plan,
                    contract_target,
                    physical_limits,
                    capability_limits,
                    error,
                )
            })?;

        let mut owned_relations = BTreeSet::new();
        let mut owned_occurrences = BTreeSet::new();
        let mut owned_requirements = BTreeSet::new();
        match subject {
            RequiredSubject::Relation(id) => {
                owned_relations.insert(id);
                relation_dispositions.insert(id, Disposition::Assigned { stage: stage_id });
                if let CanonicalContractDetail::TopK { sort_relation, .. } =
                    required_capability.canonical()
                {
                    owned_relations.insert(*sort_relation);
                    relation_dispositions
                        .insert(*sort_relation, Disposition::Assigned { stage: stage_id });
                }
            }
            RequiredSubject::Occurrence(id) => {
                owned_occurrences = positions[&subject].2.clone();
                owned_occurrences.insert(id);
                for occurrence in &owned_occurrences {
                    occurrence_dispositions
                        .insert(*occurrence, Disposition::Assigned { stage: stage_id });
                }
            }
            RequiredSubject::Requirement(id) => {
                owned_requirements.insert(id);
                requirement_dispositions.insert(id, Disposition::Assigned { stage: stage_id });
            }
            RequiredSubject::Result => {}
        }
        let mut sources: BTreeMap<_, _> = required_capability
            .source()
            .and_then(|source| canonical_subject(subject).map(|subject| (subject, source.clone())))
            .into_iter()
            .collect();
        for occurrence in &owned_occurrences {
            if let Some(source) = requirements[&RequiredSubject::Occurrence(*occurrence)].source() {
                sources.insert(CanonicalSubject::Occurrence(*occurrence), source.clone());
            }
        }
        let stage = PhysicalStage::try_new(
            stage_id,
            implementation.clone(),
            inputs,
            output,
            vec![operation],
            owned_relations,
            owned_occurrences,
            owned_requirements,
            sources,
            physical_limits,
        )
        .map_err(|error| {
            unsupported_ir(
                plan,
                contract_target,
                physical_limits,
                capability_limits,
                error,
            )
        })?;
        selections.push(SelectedCapability::new(
            stage_id,
            0,
            implementation.clone(),
            required_capability.contract().clone(),
        ));
        stages.push(stage);
    }

    let dispositions = AssignmentDisposition::try_new(
        relation_dispositions,
        occurrence_dispositions,
        requirement_dispositions,
        physical_limits,
    )
    .map_err(|error| {
        unsupported_ir(
            plan,
            contract_target,
            physical_limits,
            capability_limits,
            error,
        )
    })?;
    let graph = PhysicalGraph::try_new(
        CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST,
        stages,
        dispositions,
        plan.graph().result.clone(),
        physical_limits,
    )
    .map_err(|error| {
        unsupported_ir(
            plan,
            contract_target,
            physical_limits,
            capability_limits,
            error,
        )
    })?;

    PhysicalProgram::try_new(
        plan,
        &required,
        contract_target,
        physical_limits,
        capability_limits,
        graph,
        selections,
    )
    .map_err(|error| {
        UnsupportedPhysicalPlan::new(
            plan,
            contract_target,
            physical_limits,
            capability_limits,
            LoweringErrorCode::ProgramVerification,
            PlanningFailureKind::Internal,
            error.subject(),
            error.detail(),
        )
    })
}

/// Explicitly named alias useful at call sites that also perform logical
/// lowering.
pub use lower_with_options as lower_physical_program;

fn serialized_len(value: &impl Serialize) -> Option<usize> {
    serde_json::to_vec(value).ok().map(|bytes| bytes.len())
}

fn topological_order(
    dependency_index: &CanonicalDependencyIndex,
    required: &[RequiredCapability],
    limits: PhysicalLimits,
) -> Result<Vec<RequiredSubject>, (LoweringErrorCode, String, String)> {
    if required.len() > limits.stages() as usize || required.len() > limits.boundaries() as usize {
        return Err((
            LoweringErrorCode::LimitExceeded,
            "physical stages".to_owned(),
            "one-stage-per-subject lowering exceeds the stage or boundary limit".to_owned(),
        ));
    }
    let subjects: BTreeSet<_> = required.iter().map(RequiredCapability::subject).collect();
    let mut indegrees = BTreeMap::new();
    let mut dependents: BTreeMap<RequiredSubject, BTreeSet<RequiredSubject>> = BTreeMap::new();
    let mut edge_count = 0usize;
    for subject in subjects.iter().copied() {
        let dependencies = dependency_index.dependencies(subject);
        if !dependencies.is_subset(&subjects) {
            return Err((
                LoweringErrorCode::InvalidPhysicalGraph,
                format!("{subject:?}"),
                "a canonical dependency has no required capability".to_owned(),
            ));
        }
        edge_count = edge_count.checked_add(dependencies.len()).ok_or_else(|| {
            (
                LoweringErrorCode::LimitExceeded,
                "physical dependencies".to_owned(),
                "dependency count overflow".to_owned(),
            )
        })?;
        if edge_count > limits.edges() {
            return Err((
                LoweringErrorCode::LimitExceeded,
                "physical dependencies".to_owned(),
                "dependency count exceeds the physical edge limit".to_owned(),
            ));
        }
        indegrees.insert(subject, dependencies.len());
        for dependency in dependencies.iter().copied() {
            dependents.entry(dependency).or_default().insert(subject);
        }
    }
    let mut ready: BTreeSet<_> = indegrees
        .iter()
        .filter_map(|(subject, degree)| (*degree == 0).then_some(*subject))
        .collect();
    let mut order = Vec::with_capacity(subjects.len());
    while let Some(subject) = ready.pop_first() {
        order.push(subject);
        if let Some(children) = dependents.get(&subject) {
            for child in children {
                let degree = indegrees
                    .get_mut(child)
                    .expect("dependent subjects were entered into the bounded graph");
                *degree -= 1;
                if *degree == 0 {
                    ready.insert(*child);
                }
            }
        }
    }
    if order.len() != subjects.len() {
        return Err((
            LoweringErrorCode::DependencyCycle,
            "physical dependencies".to_owned(),
            "canonical capability dependencies contain a cycle".to_owned(),
        ));
    }
    Ok(order)
}

fn operation(plan: &CanonicalPlan, required: &RequiredCapability) -> PhysicalOperation {
    match (required.subject(), required.canonical()) {
        (
            RequiredSubject::Relation(relation),
            CanonicalContractDetail::Relation { relation_kind, .. },
        ) => match relation_kind {
            BoundRelationKind::Window {
                input,
                partition,
                order,
                functions,
            } => PhysicalOperation::Window {
                relation,
                input: *input,
                partition: partition.clone(),
                order: order
                    .iter()
                    .map(|key| PhysicalSortKey::new(key.expression, key.direction, key.nulls))
                    .collect(),
                functions: functions.clone(),
            },
            BoundRelationKind::Unit => PhysicalOperation::Unit { relation },
            BoundRelationKind::Read { .. } => PhysicalOperation::Read { relation },
            BoundRelationKind::Project { input, expressions } => PhysicalOperation::Project {
                relation,
                input: *input,
                expressions: expressions.clone(),
            },
            BoundRelationKind::Filter { input, condition } => PhysicalOperation::Filter {
                relation,
                input: *input,
                condition: *condition,
            },
            BoundRelationKind::Join {
                left,
                right,
                condition,
                ..
            } => PhysicalOperation::RelationalJoin {
                relation,
                left: *left,
                right: *right,
                condition: *condition,
            },
            BoundRelationKind::KnnJoin {
                left,
                right,
                query,
                target,
                selection,
                distance,
                absent,
            } => PhysicalOperation::KnnJoin {
                relation,
                left: *left,
                right: *right,
                query: *query,
                target: *target,
                selection: *selection,
                distance: *distance,
                absent: *absent,
            },
            BoundRelationKind::Aggregate {
                input,
                keys,
                aggregates,
            } => PhysicalOperation::Aggregate {
                relation,
                input: *input,
                keys: keys.clone(),
                aggregates: aggregates
                    .iter()
                    .map(|aggregate| physical_aggregate(plan, relation, aggregate))
                    .collect(),
            },
            BoundRelationKind::Sort { input, keys } => PhysicalOperation::Sort {
                relation,
                input: *input,
                keys: keys
                    .iter()
                    .map(|key| PhysicalSortKey::new(key.expression, key.direction, key.nulls))
                    .collect(),
            },
            BoundRelationKind::Limit { input, count } => PhysicalOperation::Limit {
                relation,
                input: *input,
                count: *count,
            },
            BoundRelationKind::Scalarize { input } => PhysicalOperation::Scalarize {
                relation,
                input: *input,
            },
        },
        (
            RequiredSubject::Relation(relation),
            CanonicalContractDetail::TopK {
                sort_relation,
                input,
                keys,
                limit,
                ..
            },
        ) => PhysicalOperation::TopK {
            relation,
            sort_relation: *sort_relation,
            input: *input,
            keys: keys
                .iter()
                .map(|key| PhysicalSortKey::new(key.expression, key.direction, key.nulls))
                .collect(),
            limit: *limit,
        },
        (
            RequiredSubject::Occurrence(occurrence),
            CanonicalContractDetail::Expression {
                expression_kind, ..
            },
        ) => match expression_kind {
            BoundExprKind::Field { field } => PhysicalOperation::Field {
                occurrence,
                field: *field,
            },
            BoundExprKind::Literal { .. } => PhysicalOperation::Literal { occurrence },
            BoundExprKind::Parameter { .. } => PhysicalOperation::Parameter { occurrence },
            BoundExprKind::Call { arguments, .. } => PhysicalOperation::ScalarCall {
                occurrence,
                arguments: arguments.clone(),
            },
        },
        (
            RequiredSubject::Requirement(requirement),
            CanonicalContractDetail::Requirement { .. },
        ) => PhysicalOperation::ValidateRequirements {
            requirements: vec![requirement],
        },
        (RequiredSubject::Result, CanonicalContractDetail::Result { root, .. }) => {
            PhysicalOperation::Result { root: root.clone() }
        }
        _ => unreachable!("contract derivation keeps subjects and canonical detail aligned"),
    }
}

fn physical_aggregate(
    plan: &CanonicalPlan,
    relation: RelationId,
    aggregate: &BoundAggregate,
) -> PhysicalAggregate {
    let canonical_relation = plan
        .graph()
        .relations
        .iter()
        .find(|candidate| candidate.id == relation)
        .expect("canonical relation contract was already validated");
    let output_type = canonical_relation
        .fields
        .iter()
        .find(|field| field.field.id == aggregate.output)
        .expect("canonical aggregate output was already validated")
        .field
        .value_type
        .clone();
    let argument_type = aggregate.argument.map(|argument| {
        plan.graph()
            .expressions
            .iter()
            .find(|expression| expression.id == argument)
            .expect("canonical aggregate argument was already validated")
            .value_type
            .clone()
    });
    let kind = match (aggregate.function, aggregate.argument) {
        (BoundAggregateFunction::Count, None) => PhysicalAggregateKind::CountRows,
        (BoundAggregateFunction::Count, Some(_)) => PhysicalAggregateKind::CountValid,
        (BoundAggregateFunction::Average, Some(_)) => PhysicalAggregateKind::Average,
        (BoundAggregateFunction::CollectGeometry, Some(_)) => {
            PhysicalAggregateKind::CollectGeometry
        }
        (BoundAggregateFunction::UnionGeometry, Some(_)) => PhysicalAggregateKind::UnionGeometry,
        (BoundAggregateFunction::Average, None) => {
            unreachable!("canonical AVG without an argument was rejected")
        }
        (BoundAggregateFunction::CollectGeometry, None) => {
            unreachable!("canonical ST_Collect without an argument was rejected")
        }
        (BoundAggregateFunction::UnionGeometry, None) => {
            unreachable!("canonical ST_Union without an argument was rejected")
        }
        (BoundAggregateFunction::Sum, Some(_)) => PhysicalAggregateKind::Sum,
        (BoundAggregateFunction::Min, Some(_)) => PhysicalAggregateKind::Min,
        (BoundAggregateFunction::Max, Some(_)) => PhysicalAggregateKind::Max,
        (
            BoundAggregateFunction::Sum | BoundAggregateFunction::Min | BoundAggregateFunction::Max,
            None,
        ) => unreachable!("canonical SUM, MIN and MAX retain their argument"),
    };
    PhysicalAggregate::try_new(
        aggregate.output,
        kind,
        aggregate.argument,
        argument_type,
        output_type,
    )
    .expect("canonical contract derivation validated aggregate lineage and types")
}

fn boundary(
    plan: &CanonicalPlan,
    required: &RequiredCapability,
    id: PhysicalBoundaryId,
    target: ContractTarget,
) -> Result<PhysicalBoundary, super::ir::IrValidationError> {
    let (domain, fields, ordering) = match (required.subject(), required.canonical()) {
        (
            RequiredSubject::Relation(relation),
            CanonicalContractDetail::Relation {
                relation_kind: _,
                fields,
                row_identity,
                ..
            },
        ) => (
            BoundaryDomain::RelationRows {
                relation,
                row_identity: row_identity.clone(),
            },
            boundary_fields(fields, required.contract()),
            required.contract().output_ordering(),
        ),
        (
            RequiredSubject::Relation(relation),
            CanonicalContractDetail::TopK {
                fields,
                row_identity,
                ..
            },
        ) => (
            BoundaryDomain::RelationRows {
                relation,
                row_identity: row_identity.clone(),
            },
            boundary_fields(fields, required.contract()),
            required.contract().output_ordering(),
        ),
        (RequiredSubject::Occurrence(_), CanonicalContractDetail::Expression { domain, .. }) => (
            BoundaryDomain::Scalar {
                domain: domain.clone(),
            },
            Vec::new(),
            required.contract().output_ordering(),
        ),
        (RequiredSubject::Requirement(_), CanonicalContractDetail::Requirement { requirement }) => {
            (
                BoundaryDomain::Scalar {
                    domain: requirement.domain.clone(),
                },
                Vec::new(),
                OrderingContract::Unspecified,
            )
        }
        (RequiredSubject::Result, CanonicalContractDetail::Result { root, result }) => match root {
            BoundRoot::Relation { relation } => {
                let logical = plan
                    .graph()
                    .relations
                    .iter()
                    .find(|candidate| candidate.id == *relation)
                    .expect("contract derivation validated the result relation");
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
                (
                    BoundaryDomain::RelationRows {
                        relation: *relation,
                        row_identity,
                    },
                    boundary_fields(&result.fields, required.contract()),
                    required.contract().output_ordering(),
                )
            }
            BoundRoot::Evaluate { domain, .. } => (
                BoundaryDomain::Scalar {
                    domain: domain.clone(),
                },
                Vec::new(),
                required.contract().output_ordering(),
            ),
        },
        _ => unreachable!("contract derivation keeps subjects and canonical detail aligned"),
    };
    PhysicalBoundary::try_new(id, domain, target.residency(), fields, ordering)
}

fn boundary_fields(
    fields: &[cugeo_geometry_plan::Field],
    contract: &CapabilityContract,
) -> Vec<BoundaryField> {
    fields
        .iter()
        .cloned()
        .zip(contract.outputs())
        .map(|(field, output)| BoundaryField::new(field, output.layout()))
        .collect()
}

fn canonical_subject(subject: RequiredSubject) -> Option<CanonicalSubject> {
    match subject {
        RequiredSubject::Relation(id) => Some(CanonicalSubject::Relation(id)),
        RequiredSubject::Occurrence(id) => Some(CanonicalSubject::Occurrence(id)),
        RequiredSubject::Requirement(id) => Some(CanonicalSubject::Requirement(id)),
        RequiredSubject::Result => None,
    }
}

fn unsupported_ir(
    plan: &CanonicalPlan,
    contract_target: ContractTarget,
    physical_limits: PhysicalLimits,
    capability_limits: CapabilityLimits,
    error: super::ir::IrValidationError,
) -> UnsupportedPhysicalPlan {
    UnsupportedPhysicalPlan::new(
        plan,
        contract_target,
        physical_limits,
        capability_limits,
        if error.code() == super::ir::IrValidationCode::LimitExceeded {
            LoweringErrorCode::LimitExceeded
        } else {
            LoweringErrorCode::InvalidPhysicalGraph
        },
        if error.code() == super::ir::IrValidationCode::LimitExceeded {
            PlanningFailureKind::ResourceLimit
        } else {
            PlanningFailureKind::Internal
        },
        error.subject(),
        error.detail(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::planning::physical::ProgramVerificationCode;
    use cugeo_geometry_sql::{compile, CompileOutcome, SqlCatalog, SqlLimits};

    fn plan() -> CanonicalPlan {
        match compile("SELECT 1", &SqlCatalog::default(), &SqlLimits::default()) {
            CompileOutcome::Compiled(compiled) => compiled.plan,
            other => panic!("simple SQL fixture did not compile: {other:#?}"),
        }
    }

    fn average_plan() -> CanonicalPlan {
        match compile(
            "SELECT AVG(1)",
            &SqlCatalog::default(),
            &SqlLimits::default(),
        ) {
            CompileOutcome::Compiled(compiled) => compiled.plan,
            other => panic!("average fixture did not compile: {other:#?}"),
        }
    }

    fn graph_error(
        graph: &cugeo_geometry_plan::PlanGraph,
    ) -> super::super::contract::ContractError {
        super::super::contract::derive_graph_requirements(
            graph,
            ContractTarget::default(),
            PhysicalLimits::default(),
            CapabilityLimits::default(),
        )
        .unwrap_err()
    }

    fn assert_contract_transport(
        plan: &CanonicalPlan,
        error: super::super::contract::ContractError,
        expected: PlanningFailureKind,
        limits: PhysicalLimits,
    ) {
        let lowered = UnsupportedPhysicalPlan::from_contract(
            plan,
            ContractTarget::default(),
            limits,
            CapabilityLimits::default(),
            error,
        );
        assert_eq!(lowered.code(), LoweringErrorCode::ContractDerivation);
        assert_eq!(lowered.kind(), expected);
        assert!(!lowered.executable_authority());
        let explanation = lowered.explain_json();
        assert!(explanation.len() <= limits.string_bytes());
        let explanation: serde_json::Value = serde_json::from_str(&explanation).unwrap();
        assert_eq!(explanation["kind"], serde_json::to_value(expected).unwrap());
        #[cfg(feature = "cudf-request")]
        {
            use crate::file_query::{FileQueryError, FileQueryStage, RejectionLayer};
            let error = FileQueryError::from(lowered);
            assert_eq!(error.stage(), FileQueryStage::PhysicalLowering);
            assert_eq!(error.layer(), RejectionLayer::Planner);
            assert_eq!(
                error.refusal_class(),
                match expected {
                    PlanningFailureKind::Internal => None,
                    PlanningFailureKind::MissingCapability => Some(RefusalClass::MissingCapability),
                    PlanningFailureKind::ResourceLimit => panic!("not a contract failure control"),
                }
            );
            assert!(!error.exhausts_resources());
            assert_eq!(error.native_status(), None);
        }
    }

    // Tier: every merge. Canonical aggregate lineage requires the exact argument.
    #[test]
    fn an_invalid_aggregate_graph_is_an_internal_planner_error() {
        use super::super::contract::ContractErrorCode;
        let plan = average_plan();
        let identity = implementation(plan.semantic_profile(), plan.semantic_profile_digest());
        assert!(lower(&plan, &identity).is_ok());
        let mut graph = plan.graph().clone();
        let aggregate = graph
            .relations
            .iter_mut()
            .find_map(|relation| match &mut relation.kind {
                BoundRelationKind::Aggregate { aggregates, .. } => aggregates.first_mut(),
                _ => None,
            })
            .expect("AVG has a canonical aggregate");
        aggregate.argument = None;
        let error = graph_error(&graph);
        assert_eq!(error.code(), ContractErrorCode::InvalidAggregate);
        assert_eq!(error.kind(), PlanningFailureKind::Internal);
        assert_contract_transport(
            &plan,
            error.clone(),
            PlanningFailureKind::Internal,
            PhysicalLimits::default(),
        );
        let small = PhysicalLimits::try_new(100, 100, 100, 100, 100, 100, 25).unwrap();
        assert_contract_transport(&plan, error, PlanningFailureKind::Internal, small);
    }

    // Tier: every merge. The AVG physical input table has no millisecond Duration contract.
    #[test]
    fn an_unimplemented_average_contract_is_a_missing_capability() {
        use super::super::contract::ContractErrorCode;
        use cugeo_geometry_plan::{TimeUnit, ValueType};
        let plan = average_plan();
        let mut graph = plan.graph().clone();
        let argument = graph
            .relations
            .iter()
            .find_map(|relation| match &relation.kind {
                BoundRelationKind::Aggregate { aggregates, .. } => aggregates[0].argument,
                _ => None,
            })
            .expect("AVG has a canonical argument");
        graph
            .expressions
            .iter_mut()
            .find(|expression| expression.id == argument)
            .unwrap()
            .value_type = ValueType::duration(TimeUnit::Millisecond, false);
        let error = graph_error(&graph);
        assert_eq!(error.code(), ContractErrorCode::InvalidAggregate);
        assert_eq!(error.kind(), PlanningFailureKind::MissingCapability);
        assert_contract_transport(
            &plan,
            error,
            PlanningFailureKind::MissingCapability,
            PhysicalLimits::default(),
        );
    }

    fn row_plan(sql: &str) -> CanonicalPlan {
        use cugeo_geometry_plan::{Field, FieldId, InputSchema, Shape, ValueType};
        let catalog = SqlCatalog {
            tables: vec![cugeo_geometry_sql::SqlTable {
                schema: "public".into(),
                name: "t".into(),
                plain_relation: true,
                geometry_typmods: Default::default(),
                source_types: [(
                    FieldId(1),
                    cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "float8"),
                )]
                .into(),
                declaration: InputSchema {
                    name: "t".into(),
                    fields: vec![Field {
                        id: FieldId(1),
                        name: "x".into(),
                        value_type: ValueType::float64(true),
                    }],
                    shape: Shape::Relation,
                    row_domain: "rows".into(),
                    active_geometry: None,
                    host: None,
                },
            }],
            ..SqlCatalog::default()
        };
        match compile(sql, &catalog, &SqlLimits::default()) {
            CompileOutcome::Compiled(compiled) => compiled.plan,
            other => panic!("row fixture did not compile: {other:#?}"),
        }
    }

    // Tier: every merge. Column constructors lower; a malformed signature is internal.
    #[test]
    fn column_constructors_lower_and_malformed_signatures_stay_internal() {
        use cugeo_geometry_plan::catalog::Operation;
        for (sql, constructor) in [
            ("SELECT ST_MakePoint(x, x) FROM t", Operation::MakePoint),
            (
                "SELECT ST_MakeEnvelope(x, x, x, x) FROM t",
                Operation::MakeEnvelope,
            ),
        ] {
            let plan = row_plan(sql);
            let identity = implementation(plan.semantic_profile(), plan.semantic_profile_digest());
            lower(&plan, &identity).unwrap();
            let mut graph = plan.graph().clone();
            let call = graph
                .expressions
                .iter_mut()
                .find_map(|expression| match &mut expression.kind {
                    BoundExprKind::Call {
                        operation,
                        overload,
                        ..
                    } if *operation == constructor => Some(overload),
                    _ => None,
                })
                .expect("a row-valued constructor is retained");
            *call = "invalid_overload".into();
            let error = graph_error(&graph);
            assert_eq!(error.kind(), PlanningFailureKind::Internal);
            assert_eq!(
                error.code(),
                super::super::contract::ContractErrorCode::InvalidCapabilityContract
            );
            assert_contract_transport(
                &plan,
                error,
                PlanningFailureKind::Internal,
                PhysicalLimits::default(),
            );
        }
    }

    // Tier: every merge. A configured signature bound is independent of inventory size.
    #[test]
    fn signature_value_limits_reach_the_public_resource_refusal() {
        let plan = row_plan("SELECT x FROM t");
        let identity = implementation(plan.semantic_profile(), plan.semantic_profile_digest());
        assert!(lower(&plan, &identity).is_ok());
        let limits = CapabilityLimits::try_new(256, 16_384, 1, 1024, 1_000_000).unwrap();
        let error = lower_with_options(
            &plan,
            &identity,
            ContractTarget::default(),
            PhysicalLimits::default(),
            limits,
        )
        .unwrap_err();
        assert_eq!(error.code(), LoweringErrorCode::LimitExceeded);
        assert_eq!(error.kind(), PlanningFailureKind::ResourceLimit);
        #[cfg(feature = "cudf-request")]
        {
            let error = crate::file_query::FileQueryError::from(error);
            assert_eq!(
                error.refusal_class(),
                Some(crate::failure::RefusalClass::ResourceLimit)
            );
            assert!(!error.exhausts_resources());
        }
    }

    // Tier: every merge. Overload text is bounded independently of signature arity.
    #[test]
    fn overload_text_limits_are_resource_failures() {
        let plan = row_plan("SELECT ST_MakePoint(x, x) FROM t");
        let identity = implementation(plan.semantic_profile(), plan.semantic_profile_digest());
        let limits = CapabilityLimits::try_new(256, 16_384, 1024, 1024, 8).unwrap();
        let error = lower_with_options(
            &plan,
            &identity,
            ContractTarget::default(),
            PhysicalLimits::default(),
            limits,
        )
        .unwrap_err();
        assert_eq!(error.code(), LoweringErrorCode::LimitExceeded);
        assert_eq!(error.kind(), PlanningFailureKind::ResourceLimit);
        #[cfg(feature = "cudf-request")]
        assert_eq!(
            crate::file_query::FileQueryError::from(error).refusal_class(),
            Some(crate::failure::RefusalClass::ResourceLimit)
        );
    }

    // Tier: every merge. Canonical window frames and exact result types are invariants.
    #[test]
    fn malformed_window_contracts_are_internal_errors() {
        use cugeo_geometry_plan::FrameBound;
        let plan = row_plan("SELECT row_number() OVER () FROM t");
        let identity = implementation(plan.semantic_profile(), plan.semantic_profile_digest());
        assert!(lower(&plan, &identity).is_ok());
        let mut frame_graph = plan.graph().clone();
        let function = frame_graph
            .relations
            .iter_mut()
            .find_map(|relation| match &mut relation.kind {
                BoundRelationKind::Window { functions, .. } => functions.first_mut(),
                _ => None,
            })
            .expect("a window function is retained");
        function.frame.start = FrameBound::UnboundedFollowing;
        let error = graph_error(&frame_graph);
        assert_eq!(error.kind(), PlanningFailureKind::Internal);
        assert_eq!(
            error.code(),
            super::super::contract::ContractErrorCode::InvalidCapabilityContract
        );
        assert_contract_transport(
            &plan,
            error,
            PlanningFailureKind::Internal,
            PhysicalLimits::default(),
        );
    }

    // Tier: every merge. A ranking result's type is fixed by its canonical signature.
    #[test]
    fn malformed_window_result_types_are_internal_errors() {
        use cugeo_geometry_plan::ValueType;
        let plan = row_plan("SELECT row_number() OVER () FROM t");
        let mut type_graph = plan.graph().clone();
        for relation in &mut type_graph.relations {
            for field in &mut relation.fields {
                if field.field.value_type == ValueType::int64(false) {
                    field.field.value_type = ValueType::boolean(false);
                }
            }
        }
        for expression in &mut type_graph.expressions {
            if expression.value_type == ValueType::int64(false) {
                expression.value_type = ValueType::boolean(false);
            }
        }
        for field in &mut type_graph.result.fields {
            if field.value_type == ValueType::int64(false) {
                field.value_type = ValueType::boolean(false);
            }
        }
        let error = graph_error(&type_graph);
        assert_eq!(error.kind(), PlanningFailureKind::Internal);
        assert_eq!(
            error.code(),
            super::super::contract::ContractErrorCode::InvalidCapabilityContract
        );
        assert_contract_transport(
            &plan,
            error,
            PlanningFailureKind::Internal,
            PhysicalLimits::default(),
        );
    }

    // Tier: every merge. Sharing a Sort is valid; a Limit must preserve its schema.
    #[test]
    fn top_k_sharing_gaps_and_schema_invariants_stay_distinct() {
        let plan = row_plan("SELECT x FROM t ORDER BY x LIMIT 2");
        let identity = implementation(plan.semantic_profile(), plan.semantic_profile_digest());
        assert!(lower(&plan, &identity).is_ok());
        let mut shared = plan.graph().clone();
        let mut duplicate = shared
            .relations
            .iter()
            .find(|relation| matches!(relation.kind, BoundRelationKind::Limit { .. }))
            .unwrap()
            .clone();
        duplicate.id = RelationId(shared.relations.iter().map(|r| r.id.0).max().unwrap() + 1);
        shared.relations.push(duplicate);
        let error = graph_error(&shared);
        assert_eq!(error.kind(), PlanningFailureKind::MissingCapability);
        assert_contract_transport(
            &plan,
            error,
            PlanningFailureKind::MissingCapability,
            PhysicalLimits::default(),
        );
        let mut mismatched = plan.graph().clone();
        let limit = mismatched
            .relations
            .iter_mut()
            .find(|relation| matches!(relation.kind, BoundRelationKind::Limit { .. }))
            .unwrap();
        let field = &mut limit.fields[0].field;
        field.name = "different_schema".into();
        for output in &mut mismatched.result.fields {
            if output.id == field.id {
                output.name.clone_from(&field.name);
            }
        }
        let error = graph_error(&mismatched);
        assert_eq!(error.kind(), PlanningFailureKind::Internal);
        assert_contract_transport(
            &plan,
            error,
            PlanningFailureKind::Internal,
            PhysicalLimits::default(),
        );
    }

    #[test]
    fn geometry_case_lowers_and_forgeries_keep_their_class_through_public_error_transport() {
        let plan = row_plan("SELECT CASE WHEN x > 0 THEN ST_Centroid(ST_GeomFromText('POINT(1 2)')) ELSE NULL::geometry END FROM t");
        let identity = implementation(plan.semantic_profile(), plan.semantic_profile_digest());
        lower(&plan, &identity).unwrap().verify(&plan).unwrap();
        // A NULL arm selects no value: its declared family takes no part.
        let mut null_arm_graph = plan.graph().clone();
        let null_arm = null_arm_graph
            .expressions
            .iter_mut()
            .find(|expression| {
                matches!(
                    expression.kind,
                    BoundExprKind::Literal {
                        value: cugeo_geometry_plan::Literal::Null
                    }
                ) && matches!(
                    expression.value_type.data,
                    cugeo_geometry_plan::DataType::Geometry(_)
                )
            })
            .unwrap();
        let cugeo_geometry_plan::DataType::Geometry(geometry) = &mut null_arm.value_type.data
        else {
            unreachable!()
        };
        geometry.families = [cugeo_geometry_plan::Family::Polygon].into();
        super::super::contract::derive_graph_requirements(
            &null_arm_graph,
            ContractTarget::default(),
            PhysicalLimits::default(),
            CapabilityLimits::default(),
        )
        .unwrap();
        fn case(
            graph: &mut cugeo_geometry_plan::PlanGraph,
        ) -> &mut cugeo_geometry_plan::BoundExpression {
            graph
                .expressions
                .iter_mut()
                .find(|expression| {
                    matches!(
                        expression.kind,
                        BoundExprKind::Call {
                            operation: cugeo_geometry_plan::catalog::Operation::CaseWhen,
                            ..
                        }
                    )
                })
                .unwrap()
        }
        let forgeries: [fn(&mut cugeo_geometry_plan::BoundExpression); 3] = [
            |expression| {
                let BoundExprKind::Call { overload, .. } = &mut expression.kind else {
                    unreachable!()
                };
                *overload = "forged".into();
            },
            |expression| expression.value_type.nullable = false,
            |expression| {
                let cugeo_geometry_plan::DataType::Geometry(geometry) =
                    &mut expression.value_type.data
                else {
                    unreachable!()
                };
                geometry.families = [cugeo_geometry_plan::Family::Polygon].into();
            },
        ];
        for forge in forgeries {
            let mut graph = plan.graph().clone();
            forge(case(&mut graph));
            assert_contract_transport(
                &plan,
                graph_error(&graph),
                PlanningFailureKind::Internal,
                PhysicalLimits::default(),
            );
        }
    }

    fn digest(byte: char) -> String {
        std::iter::repeat_n(byte, 64).collect()
    }

    fn implementation(
        profile: &str,
        profile_digest: cugeo_geometry_plan::ContentDigest,
    ) -> ImplementationIdentity {
        ImplementationIdentity::try_new(
            "test-provider",
            "first",
            1,
            digest('a'),
            "test-abi-v1",
            [(profile, profile_digest)],
            BTreeMap::new(),
            BTreeMap::from([("implementation.rs".into(), digest('b'))]),
            CapabilityLimits::default(),
        )
        .unwrap()
    }

    #[test]
    fn every_requirement_becomes_one_operation_carrying_its_own_contract() {
        let plan = plan();
        let implementation =
            implementation(plan.semantic_profile(), plan.semantic_profile_digest());
        let program = lower(&plan, &implementation).unwrap();
        program.verify(&plan).unwrap();
        assert!(program.graph().stages().iter().all(|stage| {
            stage.operations().len() == 1
                && stage.id().get() == stage.output().id().get()
                && stage.implementation() == &implementation
        }));
        assert!(program
            .graph()
            .dispositions()
            .relations()
            .values()
            .chain(program.graph().dispositions().occurrences().values())
            .chain(program.graph().dispositions().requirements().values())
            .all(|disposition| matches!(disposition, Disposition::Assigned { .. })));

        let required = derive_required_capabilities(
            &plan,
            ContractTarget::default(),
            PhysicalLimits::default(),
            CapabilityLimits::default(),
        )
        .unwrap();
        let mut contracts = required
            .requirements()
            .iter()
            .map(|requirement| serde_json::to_string(requirement.contract()).unwrap())
            .collect::<Vec<_>>();
        let mut selected = program
            .selected_capabilities()
            .iter()
            .map(|selection| {
                assert_eq!(selection.identity(), &implementation);
                serde_json::to_string(selection.contract()).unwrap()
            })
            .collect::<Vec<_>>();
        contracts.sort();
        selected.sort();
        assert_eq!(selected, contracts);
        assert_eq!(
            lower(&plan, &implementation).unwrap().seal(),
            program.seal()
        );
    }

    #[test]
    fn an_implementation_for_another_semantic_profile_is_rejected() {
        let plan = plan();
        let other = implementation("other-profile", plan.semantic_profile_digest());
        let first = lower(&plan, &other).unwrap_err();
        let second = lower(&plan, &other).unwrap_err();
        assert_eq!(first, second);
        assert_eq!(first.code(), LoweringErrorCode::ProgramVerification);
        assert_eq!(first.kind(), PlanningFailureKind::Internal);
        #[cfg(feature = "cudf-request")]
        {
            let error = crate::file_query::FileQueryError::from(first.clone());
            assert_eq!(error.refusal_class(), None);
            assert!(!error.exhausts_resources());
        }
        assert!(!first.executable_authority());
        let explain: serde_json::Value = serde_json::from_str(&first.explain_json()).unwrap();
        assert_eq!(explain["status"], "unsupported");
        assert_eq!(explain["executable_authority"], false);
        // Membership checks the digest as well as the id.
        let stale = implementation(
            plan.semantic_profile(),
            cugeo_geometry_plan::catalog::Profile::Presto.digest(),
        );
        assert_eq!(
            lower(&plan, &stale).unwrap_err().code(),
            LoweringErrorCode::ProgramVerification
        );
        let program = lower(
            &plan,
            &implementation(plan.semantic_profile(), plan.semantic_profile_digest()),
        )
        .unwrap();
        let mismatch = program.verify(&compile_other()).unwrap_err();
        assert_eq!(
            mismatch.code(),
            ProgramVerificationCode::CanonicalPlanMismatch
        );
    }

    fn compile_other() -> CanonicalPlan {
        match compile("SELECT 2", &SqlCatalog::default(), &SqlLimits::default()) {
            CompileOutcome::Compiled(compiled) => compiled.plan,
            other => panic!("simple SQL fixture did not compile: {other:#?}"),
        }
    }

    #[test]
    fn limit_failures_have_bounded_minimal_explains() {
        let plan = plan();
        let implementation =
            implementation(plan.semantic_profile(), plan.semantic_profile_digest());
        let one_stage =
            PhysicalLimits::try_new(1, 1, 16_384, 100_000, 100_000, 100, 1024 * 1024).unwrap();
        let limited = lower_with_options(
            &plan,
            &implementation,
            ContractTarget::default(),
            one_stage,
            CapabilityLimits::default(),
        )
        .unwrap_err();
        assert_eq!(limited.code(), LoweringErrorCode::LimitExceeded);
        assert_eq!(limited.kind(), PlanningFailureKind::ResourceLimit);
        assert!(limited.canonical_plan_fingerprint().is_empty());
        let explain = limited.explain_json();
        assert!(explain.len() <= one_stage.string_bytes());
        assert!(serde_json::from_str::<serde_json::Value>(&explain).is_ok());
    }
}
