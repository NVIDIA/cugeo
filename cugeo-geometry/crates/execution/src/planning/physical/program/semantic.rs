// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Checking a physical graph against its canonical plan: subject
//! coverage, each operation's binding to its canonical requirement and
//! expected shape, and one selection per operation.

use super::boundary::verify_boundary;
use super::dependency::CanonicalDependencyIndex;
use super::{
    contract::{CanonicalContractDetail, ContractTarget, RequiredCapabilitySet, RequiredSubject},
    ir::{Disposition, PhysicalAggregate, PhysicalAggregateKind, PhysicalGraph, PhysicalOperation},
};
use super::{ProgramVerificationCode, ProgramVerificationError, SelectedCapability};
use cugeo_geometry_plan::{
    BoundAggregate, BoundAggregateFunction, BoundExprKind, BoundRelationKind, CanonicalPlan,
    OccurrenceId, RelationId, RequirementId,
};
use std::collections::{BTreeMap, BTreeSet};

pub(super) fn verify_coverage(
    plan: &CanonicalPlan,
    graph: &PhysicalGraph,
) -> Result<(), ProgramVerificationError> {
    let logical = plan.graph();
    if graph.result() != &logical.result {
        return Err(ProgramVerificationError::new(
            ProgramVerificationCode::ResultMismatch,
            "result contract",
            "physical and canonical result contracts differ",
        ));
    }
    let expected_relations: BTreeSet<RelationId> = logical
        .relations
        .iter()
        .map(|relation| relation.id)
        .collect();
    let expected_occurrences: BTreeSet<OccurrenceId> = logical
        .expressions
        .iter()
        .map(|expression| expression.id)
        .collect();
    let expected_requirements: BTreeSet<RequirementId> = logical
        .requirements
        .iter()
        .map(|requirement| requirement.id)
        .collect();
    let actual_relations: BTreeSet<_> = graph.dispositions().relations().keys().copied().collect();
    let actual_occurrences: BTreeSet<_> =
        graph.dispositions().occurrences().keys().copied().collect();
    let actual_requirements: BTreeSet<_> = graph
        .dispositions()
        .requirements()
        .keys()
        .copied()
        .collect();
    if expected_relations.len() != logical.relations.len()
        || expected_occurrences.len() != logical.expressions.len()
        || expected_requirements.len() != logical.requirements.len()
    {
        return Err(ProgramVerificationError::new(
            ProgramVerificationCode::CanonicalPlanMismatch,
            "canonical graph",
            "canonical subject ids are duplicated",
        ));
    }
    if actual_relations != expected_relations
        || actual_occurrences != expected_occurrences
        || actual_requirements != expected_requirements
    {
        return Err(ProgramVerificationError::new(
            ProgramVerificationCode::CoverageMismatch,
            "physical assignments",
            "every canonical relation, occurrence, and requirement must have exactly one disposition",
        ));
    }
    if graph
        .dispositions()
        .relations()
        .values()
        .chain(graph.dispositions().occurrences().values())
        .chain(graph.dispositions().requirements().values())
        .any(|disposition| matches!(disposition, Disposition::Unsupported { .. }))
    {
        return Err(ProgramVerificationError::new(
            ProgramVerificationCode::UnsupportedDisposition,
            "physical assignments",
            "a ready physical program cannot contain unsupported canonical subjects",
        ));
    }
    Ok(())
}

pub(super) fn verify_semantic_bindings(
    plan: &CanonicalPlan,
    graph: &PhysicalGraph,
    selections: &[SelectedCapability],
    required: &RequiredCapabilitySet,
    target: ContractTarget,
) -> Result<(), ProgramVerificationError> {
    if selections.iter().any(|selection| {
        !selection
            .identity()
            .satisfies(plan.semantic_profile(), plan.semantic_profile_digest())
    }) {
        return Err(ProgramVerificationError::new(
            ProgramVerificationCode::SemanticProfileMismatch,
            "capability selections",
            "every selected implementation must match the canonical semantic profile and version",
        ));
    }
    if graph
        .stages()
        .iter()
        .any(|stage| stage.operations().len() != 1 || stage.output().id().get() != stage.id().get())
    {
        return Err(ProgramVerificationError::new(
            ProgramVerificationCode::SemanticMismatch,
            "physical stages",
            "physical compiler v2 requires one operation and one same-numbered boundary per stage",
        ));
    }
    if selections.len() != graph.stages().len() {
        return Err(ProgramVerificationError::new(
            ProgramVerificationCode::CapabilitySelectionMismatch,
            "capability selections",
            "physical compiler v2 requires exactly one selection per stage",
        ));
    }
    let dependency_index = CanonicalDependencyIndex::new(plan);
    let mut owners = BTreeMap::new();
    for stage in graph.stages() {
        let subject = operation_subject(&stage.operations()[0])?;
        if owners.insert(subject, stage).is_some() {
            return Err(ProgramVerificationError::new(
                ProgramVerificationCode::SemanticMismatch,
                format!("{subject:?}"),
                "canonical subject is represented by more than one physical operation",
            ));
        }
        for occurrence in stage.owned_occurrences() {
            let occurrence = RequiredSubject::Occurrence(*occurrence);
            if occurrence != subject && owners.insert(occurrence, stage).is_some() {
                return Err(ProgramVerificationError::new(
                    ProgramVerificationCode::SemanticMismatch,
                    format!("{occurrence:?}"),
                    "canonical occurrence has several physical owners",
                ));
            }
        }
    }
    let expected_subjects: BTreeSet<_> = required
        .requirements()
        .iter()
        .map(|requirement| requirement.subject())
        .collect();
    if owners.keys().copied().collect::<BTreeSet<_>>() != expected_subjects {
        return Err(ProgramVerificationError::new(
            ProgramVerificationCode::SemanticMismatch,
            "physical operations",
            "physical operations do not form an exact partition of required canonical subjects",
        ));
    }

    for (position, stage) in graph.stages().iter().enumerate() {
        let operation = &stage.operations()[0];
        let subject = operation_subject(operation)?;
        let required_capability = required.get(subject).ok_or_else(|| {
            ProgramVerificationError::new(
                ProgramVerificationCode::SemanticMismatch,
                format!("{subject:?}"),
                "physical operation has no canonical capability requirement",
            )
        })?;
        for occurrence in stage.owned_occurrences() {
            if RequiredSubject::Occurrence(*occurrence) == subject {
                continue;
            }
            let alias = required
                .get(RequiredSubject::Occurrence(*occurrence))
                .ok_or_else(|| {
                    ProgramVerificationError::new(
                        ProgramVerificationCode::SemanticMismatch,
                        occurrence.to_string(),
                        "parameter use has no canonical requirement",
                    )
                })?;
            let same_parameter = match (required_capability.canonical(), alias.canonical()) {
                (
                    CanonicalContractDetail::Expression {
                        expression_kind: BoundExprKind::Parameter { name },
                        value_type,
                        ..
                    },
                    CanonicalContractDetail::Expression {
                        expression_kind: BoundExprKind::Parameter { name: other_name },
                        value_type: other_type,
                        ..
                    },
                ) => name == other_name && value_type == other_type,
                _ => false,
            };
            let producer = required_capability.contract();
            let use_contract = alias.contract();
            // A fixed binding is broadcast in each use's canonical domain; its
            // value, NULL, stream and resource contracts must remain identical.
            if !same_parameter
                || use_contract.operation() != producer.operation()
                || use_contract.inputs() != producer.inputs()
                || use_contract.outputs() != producer.outputs()
                || use_contract.nulls() != producer.nulls()
                || use_contract.stream() != producer.stream()
                || use_contract.synchronization() != producer.synchronization()
                || use_contract.resources() != producer.resources()
            {
                return Err(ProgramVerificationError::new(
                    ProgramVerificationCode::SemanticMismatch,
                    occurrence.to_string(),
                    "shared parameter producer differs from its canonical use",
                ));
            }
        }
        let selection = &selections[position];
        if selection.stage() != stage.id()
            || selection.operation_index() != 0
            || selection.contract() != required_capability.contract()
            || !operation_matches_canonical(plan, operation, required_capability.canonical())
        {
            return Err(ProgramVerificationError::new(
                ProgramVerificationCode::SemanticMismatch,
                format!("{subject:?}"),
                "operation or selected contract differs from canonical meaning",
            ));
        }
        verify_boundary(plan, stage, subject, required_capability, target)?;
        let expected_inputs: BTreeSet<_> = dependency_index
            .dependencies(subject)
            .iter()
            .copied()
            .map(|dependency| {
                owners
                    .get(&dependency)
                    .map(|owner| owner.output().id())
                    .ok_or_else(|| {
                        ProgramVerificationError::new(
                            ProgramVerificationCode::DependencyMismatch,
                            format!("{subject:?}"),
                            format!("canonical dependency {dependency:?} has no owner"),
                        )
                    })
            })
            .collect::<Result<_, _>>()?;
        if stage.inputs().iter().copied().collect::<BTreeSet<_>>() != expected_inputs {
            return Err(ProgramVerificationError::new(
                ProgramVerificationCode::DependencyMismatch,
                format!("{subject:?}"),
                "physical boundary inputs differ from canonical dependencies",
            ));
        }
        let mut expected_sources: BTreeMap<_, _> = required_capability
            .source()
            .and_then(|source| canonical_subject(subject).map(|key| (key, source.clone())))
            .into_iter()
            .collect::<BTreeMap<_, _>>();
        for occurrence in stage.owned_occurrences() {
            if let Some(source) = required
                .get(RequiredSubject::Occurrence(*occurrence))
                .and_then(|requirement| requirement.source())
            {
                expected_sources.insert(
                    super::ir::CanonicalSubject::Occurrence(*occurrence),
                    source.clone(),
                );
            }
        }
        if stage.sources() != &expected_sources {
            return Err(ProgramVerificationError::new(
                ProgramVerificationCode::SemanticMismatch,
                format!("{subject:?}"),
                "physical source locations differ from canonical source locations",
            ));
        }
    }
    Ok(())
}

fn operation_subject(
    operation: &PhysicalOperation,
) -> Result<RequiredSubject, ProgramVerificationError> {
    match operation {
        PhysicalOperation::Unit { relation }
        | PhysicalOperation::Read { relation }
        | PhysicalOperation::Project { relation, .. }
        | PhysicalOperation::Filter { relation, .. }
        | PhysicalOperation::RelationalJoin { relation, .. }
        | PhysicalOperation::KnnJoin { relation, .. }
        | PhysicalOperation::Aggregate { relation, .. }
        | PhysicalOperation::Limit { relation, .. }
        | PhysicalOperation::Scalarize { relation, .. }
        | PhysicalOperation::Sort { relation, .. }
        | PhysicalOperation::Window { relation, .. }
        | PhysicalOperation::TopK { relation, .. } => Ok(RequiredSubject::Relation(*relation)),
        PhysicalOperation::Field { occurrence, .. }
        | PhysicalOperation::Literal { occurrence }
        | PhysicalOperation::Parameter { occurrence }
        | PhysicalOperation::ScalarCall { occurrence, .. } => {
            Ok(RequiredSubject::Occurrence(*occurrence))
        }
        PhysicalOperation::ValidateRequirements { requirements } if requirements.len() == 1 => {
            Ok(RequiredSubject::Requirement(requirements[0]))
        }
        PhysicalOperation::Result { .. } => Ok(RequiredSubject::Result),
        PhysicalOperation::ValidateRequirements { .. } => Err(ProgramVerificationError::new(
            ProgramVerificationCode::SemanticMismatch,
            "physical operation",
            "physical compiler v2 requires one canonical subject per operation",
        )),
    }
}

fn canonical_subject(subject: RequiredSubject) -> Option<super::ir::CanonicalSubject> {
    match subject {
        RequiredSubject::Relation(id) => Some(super::ir::CanonicalSubject::Relation(id)),
        RequiredSubject::Occurrence(id) => Some(super::ir::CanonicalSubject::Occurrence(id)),
        RequiredSubject::Requirement(id) => Some(super::ir::CanonicalSubject::Requirement(id)),
        RequiredSubject::Result => None,
    }
}

fn operation_matches_canonical(
    plan: &CanonicalPlan,
    operation: &PhysicalOperation,
    canonical: &CanonicalContractDetail,
) -> bool {
    match (operation, canonical) {
        (
            PhysicalOperation::Unit { .. },
            CanonicalContractDetail::Relation {
                relation_kind: BoundRelationKind::Unit,
                ..
            },
        ) => true,
        (
            PhysicalOperation::Read { .. },
            CanonicalContractDetail::Relation {
                relation_kind: BoundRelationKind::Read { .. },
                ..
            },
        ) => true,
        (
            PhysicalOperation::Project {
                input, expressions, ..
            },
            CanonicalContractDetail::Relation {
                relation_kind:
                    BoundRelationKind::Project {
                        input: expected_input,
                        expressions: expected_expressions,
                    },
                ..
            },
        ) => input == expected_input && expressions == expected_expressions,
        (
            PhysicalOperation::Filter {
                input, condition, ..
            },
            CanonicalContractDetail::Relation {
                relation_kind:
                    BoundRelationKind::Filter {
                        input: expected_input,
                        condition: expected_condition,
                    },
                ..
            },
        ) => input == expected_input && condition == expected_condition,
        (
            PhysicalOperation::RelationalJoin {
                left,
                right,
                condition,
                ..
            },
            CanonicalContractDetail::Relation {
                relation_kind:
                    BoundRelationKind::Join {
                        left: expected_left,
                        right: expected_right,
                        condition: expected_condition,
                        ..
                    },
                ..
            },
        ) => left == expected_left && right == expected_right && condition == expected_condition,
        (
            PhysicalOperation::KnnJoin {
                left,
                right,
                query,
                target,
                selection,
                distance,
                absent,
                ..
            },
            CanonicalContractDetail::Relation {
                relation_kind:
                    BoundRelationKind::KnnJoin {
                        left: expected_left,
                        right: expected_right,
                        query: expected_query,
                        target: expected_target,
                        selection: expected_selection,
                        distance: expected_distance,
                        absent: expected_absent,
                    },
                ..
            },
        ) => {
            left == expected_left
                && right == expected_right
                && query == expected_query
                && target == expected_target
                && selection == expected_selection
                && distance == expected_distance
                && absent == expected_absent
        }
        (
            PhysicalOperation::Aggregate {
                relation,
                input,
                keys,
                aggregates,
            },
            CanonicalContractDetail::Relation {
                relation_kind:
                    BoundRelationKind::Aggregate {
                        input: expected_input,
                        keys: expected_keys,
                        aggregates: expected_aggregates,
                    },
                ..
            },
        ) => {
            let expected = expected_aggregates
                .iter()
                .map(|aggregate| expected_physical_aggregate(plan, *relation, aggregate))
                .collect::<Vec<_>>();
            input == expected_input && keys == expected_keys && aggregates == &expected
        }
        (
            PhysicalOperation::Sort { input, keys, .. },
            CanonicalContractDetail::Relation {
                relation_kind:
                    BoundRelationKind::Sort {
                        input: expected_input,
                        keys: expected_keys,
                    },
                ..
            },
        ) => {
            input == expected_input
                && keys.len() == expected_keys.len()
                && keys.iter().zip(expected_keys).all(|(actual, expected)| {
                    actual.occurrence() == expected.expression
                        && actual.direction() == expected.direction
                        && actual.nulls() == expected.nulls
                })
        }
        (
            PhysicalOperation::Window {
                input,
                partition,
                order,
                functions,
                ..
            },
            CanonicalContractDetail::Relation {
                relation_kind:
                    BoundRelationKind::Window {
                        input: expected_input,
                        partition: expected_partition,
                        order: expected_order,
                        functions: expected_functions,
                    },
                ..
            },
        ) => {
            input == expected_input
                && partition == expected_partition
                && functions == expected_functions
                && order.len() == expected_order.len()
                && order.iter().zip(expected_order).all(|(actual, expected)| {
                    actual.occurrence() == expected.expression
                        && actual.direction() == expected.direction
                        && actual.nulls() == expected.nulls
                })
        }
        (
            PhysicalOperation::TopK {
                relation,
                sort_relation,
                input,
                keys,
                limit,
            },
            CanonicalContractDetail::TopK {
                limit_relation,
                sort_relation: expected_sort,
                input: expected_input,
                keys: expected_keys,
                limit: expected_limit,
                ..
            },
        ) => {
            *relation == *limit_relation
                && sort_relation == expected_sort
                && input == expected_input
                && *limit == *expected_limit
                && keys.len() == expected_keys.len()
                && keys.iter().zip(expected_keys).all(|(actual, expected)| {
                    actual.occurrence() == expected.expression
                        && actual.direction() == expected.direction
                        && actual.nulls() == expected.nulls
                })
        }
        (
            PhysicalOperation::Limit { input, count, .. },
            CanonicalContractDetail::Relation {
                relation_kind:
                    BoundRelationKind::Limit {
                        input: expected_input,
                        count: expected_count,
                    },
                ..
            },
        ) => input == expected_input && count == expected_count,
        (
            PhysicalOperation::Scalarize { input, .. },
            CanonicalContractDetail::Relation {
                relation_kind:
                    BoundRelationKind::Scalarize {
                        input: expected_input,
                    },
                ..
            },
        ) => input == expected_input,
        (
            PhysicalOperation::Field { field, .. },
            CanonicalContractDetail::Expression {
                expression_kind: BoundExprKind::Field { field: expected },
                ..
            },
        ) => field == expected,
        (
            PhysicalOperation::Literal { .. },
            CanonicalContractDetail::Expression {
                expression_kind: BoundExprKind::Literal { .. },
                ..
            },
        )
        | (
            PhysicalOperation::Parameter { .. },
            CanonicalContractDetail::Expression {
                expression_kind: BoundExprKind::Parameter { .. },
                ..
            },
        ) => true,
        (
            PhysicalOperation::ScalarCall { arguments, .. },
            CanonicalContractDetail::Expression {
                expression_kind:
                    BoundExprKind::Call {
                        arguments: expected,
                        ..
                    },
                ..
            },
        ) => arguments == expected,
        (
            PhysicalOperation::ValidateRequirements { requirements },
            CanonicalContractDetail::Requirement { requirement },
        ) => requirements.as_slice() == [requirement.id].as_slice(),
        (
            PhysicalOperation::Result { root },
            CanonicalContractDetail::Result {
                root: expected_root,
                ..
            },
        ) => root == expected_root,
        _ => false,
    }
}

fn expected_physical_aggregate(
    plan: &CanonicalPlan,
    relation: RelationId,
    aggregate: &BoundAggregate,
) -> PhysicalAggregate {
    let canonical_relation = plan
        .graph()
        .relations
        .iter()
        .find(|candidate| candidate.id == relation)
        .expect("verified aggregate relation exists");
    let output_type = canonical_relation
        .fields
        .iter()
        .find(|field| field.field.id == aggregate.output)
        .expect("verified aggregate output exists")
        .field
        .value_type
        .clone();
    let argument_type = aggregate.argument.map(|argument| {
        plan.graph()
            .expressions
            .iter()
            .find(|expression| expression.id == argument)
            .expect("verified aggregate argument exists")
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
        (BoundAggregateFunction::Average, None) => {
            unreachable!("canonical AVG without argument is invalid")
        }
        (BoundAggregateFunction::CollectGeometry, None) => {
            unreachable!("canonical ST_Collect without argument is invalid")
        }
        (BoundAggregateFunction::UnionGeometry, Some(_)) => PhysicalAggregateKind::UnionGeometry,
        (BoundAggregateFunction::UnionGeometry, None) => {
            unreachable!("canonical ST_Union without argument is invalid")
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
    .expect("canonical aggregate was validated during contract derivation")
}

/// Every operation has exactly one selection, at its own coordinates, naming
/// its stage's implementation and an operation of its kind. That each
/// selection's contract is the canonical requirement is checked by
/// `verify_semantic_bindings`.
pub(super) fn verify_selections(
    graph: &PhysicalGraph,
    selections: &[SelectedCapability],
) -> Result<(), ProgramVerificationError> {
    let expected_count = graph
        .stages()
        .iter()
        .try_fold(0usize, |count, stage| {
            count.checked_add(stage.operations().len())
        })
        .ok_or_else(|| {
            ProgramVerificationError::new(
                ProgramVerificationCode::CapabilitySelectionMismatch,
                "physical operations",
                "operation count overflow",
            )
        })?;
    if selections.len() != expected_count {
        return Err(ProgramVerificationError::new(
            ProgramVerificationCode::CapabilitySelectionMismatch,
            "capability selections",
            "every physical operation must have exactly one selected capability",
        ));
    }
    let mut position = 0usize;
    for stage in graph.stages() {
        for (operation_index, operation) in stage.operations().iter().enumerate() {
            let selection = &selections[position];
            position += 1;
            if selection.stage != stage.id()
                || selection.operation_index as usize != operation_index
                || selection.identity != *stage.implementation()
                || selection.contract.operation().kind() != operation.kind()
            {
                return Err(ProgramVerificationError::new(
                    ProgramVerificationCode::CapabilitySelectionMismatch,
                    format!("stage {} operation {}", stage.id(), operation_index),
                    "selection coordinate, identity, or operation kind differs",
                ));
            }
        }
    }
    Ok(())
}
