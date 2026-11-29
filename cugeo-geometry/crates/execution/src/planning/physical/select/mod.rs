// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Selection preserves operation contracts and reports the first unsupported
//! operation with its reason. Selected stages follow canonical topological order;
//! native compilation and execution still perform their own admission.

mod analysis;
mod consumer_demand;
mod demand;
mod emptiness;
mod equi;
mod fragment;
mod hull;
mod joins;
mod knn;
mod lineage;
mod materialize;
mod observed;
mod partitions;
mod point_pair;
mod requirements;
mod result_stream;
mod solver;
mod types;
mod wkb_reads;

pub use fragment::{
    fragment_extent, select_join_fragment, select_point_region_join, select_scalar_fragment,
    Assurance, ExtentExceeded, FieldKind, JoinFragmentDecision, PointRegionJoinDecision,
    ScalarFragmentDecision, FRAGMENT_EXTENT_LIMIT, SCALAR_FRAGMENT_OPERATIONS,
};
pub use observed::{ObservedCoverage, ObservedEvidence, ObservedFamilies, ObservedFamily};
pub use result_stream::ResultStreamShape;
pub use types::*;

use super::{ir::PhysicalAggregateKind, ir::PhysicalOperation, PhysicalProgram};
use analysis::{Analysis, Verdict};
use cugeo_geometry_plan::{
    catalog::Operation, BoundRelation, BoundRelationKind, BoundRoot, CanonicalPlan, OccurrenceId,
    RelationId,
};
use equi::equi_parameters;
use joins::{join_parameters, observed_join_parameters, JoinStatus};
use knn::{knn_parameters, ordered_averages};
use requirements::{input_requirements, point_decode_outside_bounds};
use std::collections::{BTreeMap, BTreeSet};

pub(super) fn relation_inputs(kind: &BoundRelationKind) -> Vec<RelationId> {
    kind.inputs()
}

/// Relations a physical operation owns (TopK: its Limit relation last).
fn operation_relations(operation: &PhysicalOperation) -> Vec<RelationId> {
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
        | PhysicalOperation::Window { relation, .. } => vec![*relation],
        PhysicalOperation::TopK {
            relation,
            sort_relation,
            ..
        } => vec![*sort_relation, *relation],
        _ => Vec::new(),
    }
}

/// Relations a relational operation consumes.
fn consumed_relations(operation: &PhysicalOperation, root: Option<RelationId>) -> Vec<RelationId> {
    match operation {
        PhysicalOperation::Project { input, .. }
        | PhysicalOperation::Filter { input, .. }
        | PhysicalOperation::Aggregate { input, .. }
        | PhysicalOperation::Limit { input, .. }
        | PhysicalOperation::Scalarize { input, .. }
        | PhysicalOperation::Sort { input, .. }
        | PhysicalOperation::Window { input, .. }
        | PhysicalOperation::TopK { input, .. } => vec![*input],
        PhysicalOperation::RelationalJoin { left, right, .. }
        | PhysicalOperation::KnnJoin { left, right, .. } => vec![*left, *right],
        PhysicalOperation::Result { .. } => root.into_iter().collect(),
        _ => Vec::new(),
    }
}

/// Occurrences a relational operation references directly, and the relation
/// they are evaluated over.
fn direct_occurrences(operation: &PhysicalOperation) -> (Vec<OccurrenceId>, Option<RelationId>) {
    match operation {
        PhysicalOperation::Project {
            input, expressions, ..
        } => (expressions.clone(), Some(*input)),
        PhysicalOperation::Filter {
            input, condition, ..
        } => (vec![*condition], Some(*input)),
        PhysicalOperation::RelationalJoin {
            relation,
            condition,
            ..
        } => (vec![*condition], Some(*relation)),
        PhysicalOperation::KnnJoin {
            relation,
            query,
            target,
            ..
        } => (vec![*query, *target], Some(*relation)),
        PhysicalOperation::Aggregate {
            input,
            keys,
            aggregates,
            ..
        } => (
            keys.iter()
                .copied()
                .chain(aggregates.iter().filter_map(|a| a.argument()))
                .collect(),
            Some(*input),
        ),
        PhysicalOperation::Sort { input, keys, .. }
        | PhysicalOperation::TopK { input, keys, .. } => {
            (keys.iter().map(|k| k.occurrence()).collect(), Some(*input))
        }
        PhysicalOperation::Window {
            input,
            partition,
            order,
            functions,
            ..
        } => (
            partition
                .iter()
                .copied()
                .chain(order.iter().map(|k| k.occurrence()))
                .chain(functions.iter().flat_map(|f| f.arguments.iter().copied()))
                .collect(),
            Some(*input),
        ),
        _ => (Vec::new(), None),
    }
}

/// Why [`select_stage_program`] produced no stage program.
#[derive(Debug)]
pub enum StageProgramError {
    NotExecutable(NotExecutable),
    Description(crate::data::c_abi::CAbiError),
}

impl std::fmt::Display for StageProgramError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotExecutable(refusal) => refusal.fmt(formatter),
            Self::Description(error) => error.fmt(formatter),
        }
    }
}

impl std::error::Error for StageProgramError {}

/// Select `program` with `options` (no declared families or keys) and
/// describe the stage program it becomes, bound to `backend_digest`.
///
/// # Errors
/// Returns `StageProgramError::Description` for C ABI encoding failures or
/// `NotExecutable` when Select refuses the program.
pub fn select_stage_program(
    plan: &CanonicalPlan,
    program: &PhysicalProgram,
    options: SelectOptions,
    backend_digest: crate::data::c_abi::CugeoGeometryCudfDigest256,
) -> Result<crate::data::c_abi::CugeoGeometryCudfOwnedProgramDesc, StageProgramError> {
    let lowered = crate::data::c_abi::CugeoGeometryCudfLoweredProgram::describe(
        program,
        plan,
        backend_digest,
    )
    .map_err(StageProgramError::Description)?;
    match select(
        plan,
        program,
        options,
        &GeometryHints::new(),
        &UniqueKeys::new(),
    ) {
        Selection::Stage(stage_plan) => lowered
            .into_stage_program(&stage_plan.regions())
            .map_err(StageProgramError::Description),
        Selection::NotExecutable(refusal) => Err(StageProgramError::NotExecutable(refusal)),
    }
}

fn not_executable(subject: impl Into<String>, reason: impl Into<String>) -> Selection {
    Selection::NotExecutable(NotExecutable::new(subject, reason))
}

/// Decide how `plan` executes, given its one-operation-per-stage lowering
/// `program`, from declared families and query evidence only (no data
/// observed): [`select_observed`] with no observations.
pub fn select(
    plan: &CanonicalPlan,
    program: &PhysicalProgram,
    options: SelectOptions,
    hints: &GeometryHints,
    unique_keys: &UniqueKeys,
) -> Selection {
    select_observed(
        plan,
        program,
        options,
        hints,
        &ObservedFamilies::new(),
        unique_keys,
        &InputMetadata::default(),
    )
}

/// Decide how `plan` executes, given its one-operation-per-stage lowering
/// `program`, declared families `hints` and the families `observed` in the
/// data (see `observed.rs` for how the evidence classes rank), and known
/// source facts `inputs` for choosing which eligible Read streams.
pub fn select_observed(
    plan: &CanonicalPlan,
    program: &PhysicalProgram,
    options: SelectOptions,
    hints: &GeometryHints,
    observed: &ObservedFamilies,
    unique_keys: &UniqueKeys,
    inputs: &InputMetadata,
) -> Selection {
    let analysis = Analysis::new(plan, hints, observed, unique_keys, options.join_sides);
    let mut raw_fields = emptiness::mixed_policy_fields(&analysis);
    let mut program_fields = BTreeSet::new();
    for (read, fields) in emptiness::program_decoded_fields(&analysis) {
        if let BoundRelationKind::Read { input, .. } = &analysis.relations[&read].kind {
            program_fields.extend(fields.into_iter().map(|column| (input.clone(), column)));
        }
    }
    raw_fields.extend(program_fields.iter().cloned());
    if let Some((input, column)) = raw_fields
        .into_iter()
        .find(|(input, _)| inputs.non_wkb.contains(input))
    {
        let reason = if program_fields.contains(&(input.clone(), column.clone())) {
            "occurrence-local WKB decoding requires raw WKB, which this source does not provide"
        } else {
            "emptiness checks under distinct WKB decode policies require raw WKB, which this source does not provide"
        };
        return not_executable(format!("column {input}.{column}"), reason);
    }
    let stages = program.graph().stages();
    let mut operations = Vec::with_capacity(stages.len());
    for stage in stages {
        let [operation] = stage.operations() else {
            return not_executable(
                "program",
                "input program is not a one-operation-per-stage lowering",
            );
        };
        operations.push(operation);
    }
    let root = match plan.graph().root {
        BoundRoot::Relation { relation } => Some(relation),
        BoundRoot::Evaluate { .. } => None,
    };

    let mut pending_not_executable = analysis.family_conflict.clone();
    let mut producers = BTreeMap::new();
    let mut occurrence_ops = BTreeMap::new();
    for (position, operation) in operations.iter().enumerate() {
        let verdict = match operation {
            PhysicalOperation::Read { relation } => match analysis.relations.get(relation) {
                Some(BoundRelation {
                    kind: BoundRelationKind::Read { host: None, .. },
                    ..
                }) => Ok(()),
                _ => Err(Verdict::NotExecutable(
                    "READ".to_owned(),
                    "a host-boundary read has no stage implementation".to_owned(),
                )),
            },
            PhysicalOperation::Project { .. }
            | PhysicalOperation::Filter { .. }
            | PhysicalOperation::Limit { .. }
            | PhysicalOperation::Scalarize { .. }
            | PhysicalOperation::Sort { .. }
            | PhysicalOperation::TopK { .. }
            | PhysicalOperation::Window { .. }
            | PhysicalOperation::Field { .. }
            | PhysicalOperation::ValidateRequirements { .. } => Ok(()),
            PhysicalOperation::Literal { occurrence } => analysis.check_literal(*occurrence),
            PhysicalOperation::Result { .. } => {
                if root.is_some() {
                    Ok(())
                } else {
                    Err(Verdict::NotExecutable(
                        "RESULT".to_owned(),
                        "a scalar-evaluation root has no stage implementation".to_owned(),
                    ))
                }
            }
            PhysicalOperation::RelationalJoin { relation, .. } => {
                match analysis.joins.get(relation) {
                    Some(
                        JoinStatus::Constant
                        | JoinStatus::Spatial(_)
                        | JoinStatus::Computed { .. }
                        | JoinStatus::Observed(_)
                        | JoinStatus::Equi(_),
                    ) => Ok(()),
                    Some(JoinStatus::NotExecutable(subject, reason)) => {
                        Err(Verdict::NotExecutable(subject.clone(), reason.clone()))
                    }
                    None => Err(Verdict::NotExecutable(
                        "JOIN".to_owned(),
                        "an unbound join relation".to_owned(),
                    )),
                }
            }
            PhysicalOperation::Aggregate { relation, .. } => {
                let modified = match analysis.relations.get(relation).map(|r| &r.kind) {
                    Some(BoundRelationKind::Aggregate { aggregates, .. }) => aggregates
                        .iter()
                        .find(|aggregate| aggregate.distinct || aggregate.filter.is_some()),
                    _ => None,
                };
                match modified {
                    Some(aggregate) => Err(Verdict::NotExecutable(
                        "AGGREGATE".to_owned(),
                        if aggregate.distinct {
                            "DISTINCT aggregates over different arguments, beside other aggregates or over a type grouping cannot compare have no stage implementation"
                        } else {
                            "an aggregate FILTER over a geometry aggregate (ST_Collect, ST_Union) or a value CASE cannot carry has no stage implementation"
                        }
                        .to_owned(),
                    )),
                    None => Ok(()),
                }
            }
            PhysicalOperation::KnnJoin { relation, .. } => match analysis.knn.get(relation) {
                Some(status) => status.verdict(),
                None => Err(Verdict::NotExecutable(
                    "KNN_JOIN".to_owned(),
                    "an unbound KNN join relation".to_owned(),
                )),
            },
            PhysicalOperation::ScalarCall { occurrence, .. } => {
                analysis.check_call(*occurrence, analysis.row_relation(*occurrence))
            }
            PhysicalOperation::Parameter { occurrence } => {
                match analysis
                    .expression(*occurrence)
                    .map(|expression| &expression.value_type.data)
                {
                    Some(
                        cugeo_geometry_plan::DataType::Boolean
                        | cugeo_geometry_plan::DataType::Int32
                        | cugeo_geometry_plan::DataType::Int64
                        | cugeo_geometry_plan::DataType::Float64
                        | cugeo_geometry_plan::DataType::Text { .. },
                    ) => Ok(()),
                    _ => Err(Verdict::NotExecutable(
                        "PARAMETER".to_owned(),
                        "a parameter type has no execution encoding".to_owned(),
                    )),
                }
            }
            PhysicalOperation::Unit { .. } => Ok(()),
        };
        if let Err(Verdict::NotExecutable(subject, reason)) = verdict {
            pending_not_executable.get_or_insert((subject, reason));
        }
        for relation in operation_relations(operation) {
            producers.insert(relation, position);
        }
        if matches!(
            operation,
            PhysicalOperation::Field { .. }
                | PhysicalOperation::Literal { .. }
                | PhysicalOperation::Parameter { .. }
                | PhysicalOperation::ScalarCall { .. }
        ) {
            for owned in program.graph().stages()[position].owned_occurrences() {
                occurrence_ops.insert(*owned, position);
            }
        }
    }
    if let Some((subject, reason)) = pending_not_executable {
        return not_executable(subject, reason);
    }

    let decisions = Vec::new();
    let inputs = input_requirements(&analysis, &operations, inputs);

    struct Draft {
        implementation: StageImplementation,
        relational: Vec<usize>,
        parameters: BTreeMap<&'static str, String>,
    }
    let mut drafts: Vec<Draft> = Vec::new();
    for (position, operation) in operations.iter().enumerate() {
        let (implementation, parameters) = match operation {
            PhysicalOperation::Unit { .. } => (StageImplementation::Unit, BTreeMap::new()),
            PhysicalOperation::Read { .. } => (StageImplementation::Read, BTreeMap::new()),
            PhysicalOperation::Filter { .. } => (StageImplementation::Filter, BTreeMap::new()),
            PhysicalOperation::Project { .. } => (StageImplementation::Project, BTreeMap::new()),
            PhysicalOperation::RelationalJoin { relation, .. } => {
                match analysis.joins.get(relation) {
                    Some(JoinStatus::Computed { .. }) => {
                        (StageImplementation::SpatialJoin, BTreeMap::new())
                    }
                    Some(JoinStatus::Spatial(roles)) => (
                        StageImplementation::SpatialJoin,
                        join_parameters(&analysis, roles),
                    ),
                    Some(JoinStatus::Observed(observed)) => (
                        StageImplementation::SpatialJoin,
                        observed_join_parameters(&analysis, observed),
                    ),
                    Some(JoinStatus::Equi(roles)) => (
                        StageImplementation::EquiJoin,
                        equi_parameters(&analysis, roles),
                    ),
                    _ => (StageImplementation::ConstantJoin, BTreeMap::new()),
                }
            }
            PhysicalOperation::KnnJoin { relation, .. } => (
                StageImplementation::KnnJoin,
                knn_parameters(&analysis, *relation),
            ),
            PhysicalOperation::Scalarize { .. } => {
                (StageImplementation::Scalarize, BTreeMap::new())
            }
            PhysicalOperation::Aggregate {
                keys, aggregates, ..
            } => (
                StageImplementation::Aggregate,
                BTreeMap::from([
                    ("keys", keys.len().to_string()),
                    ("aggregates", aggregate_names(aggregates)),
                ]),
            ),
            PhysicalOperation::Sort { keys, .. } => (
                StageImplementation::Sort,
                BTreeMap::from([("keys", sort_key_names(keys))]),
            ),
            PhysicalOperation::Window {
                partition,
                order,
                functions,
                ..
            } => (
                StageImplementation::Window,
                BTreeMap::from([
                    ("partition", partition.len().to_string()),
                    ("order", sort_key_names(order)),
                    ("functions", window_names(functions)),
                ]),
            ),
            PhysicalOperation::TopK { keys, limit, .. } => (
                StageImplementation::TopK,
                BTreeMap::from([("keys", sort_key_names(keys)), ("limit", limit.to_string())]),
            ),
            PhysicalOperation::Limit { count, .. } => (
                StageImplementation::Limit,
                BTreeMap::from([("count", count.to_string())]),
            ),
            PhysicalOperation::Result { .. } => (StageImplementation::Result, BTreeMap::new()),
            _ => continue,
        };
        drafts.push(Draft {
            implementation,
            relational: vec![position],
            parameters,
        });
    }
    let mut stage_of_position = BTreeMap::new();
    for (index, draft) in drafts.iter().enumerate() {
        for position in &draft.relational {
            stage_of_position.insert(*position, index);
        }
    }

    let mut members: Vec<BTreeSet<usize>> = drafts
        .iter()
        .map(|draft| draft.relational.iter().copied().collect())
        .collect();
    let mut occurrence_stage: BTreeMap<OccurrenceId, usize> = BTreeMap::new();
    for (position, operation) in operations.iter().enumerate() {
        let Some(&stage) = stage_of_position.get(&position) else {
            continue;
        };
        let (mut work, _) = direct_occurrences(operation);
        while let Some(occurrence) = work.pop() {
            let Some(&op) = occurrence_ops.get(&occurrence) else {
                return not_executable(
                    format!("occurrence {}", occurrence.0),
                    "expression has no lowered operation",
                );
            };
            let owner_occurrence = match operations[op] {
                PhysicalOperation::Parameter { occurrence } => *occurrence,
                _ => occurrence,
            };
            match occurrence_stage.get(&owner_occurrence) {
                Some(owner) if *owner == stage => continue,
                Some(owner) if *owner < stage && matches!(operations[op], PhysicalOperation::Parameter { .. }) => continue,
                Some(owner) => {
                    return not_executable(
                        format!("occurrence {}", occurrence.0),
                        format!(
                            "one expression is consumed by stages {owner} and {stage}; stage programs have no cross-stage expression references"
                        ),
                    )
                }
                None => {}
            }
            occurrence_stage.insert(owner_occurrence, stage);
            members[stage].insert(op);
            if let PhysicalOperation::ScalarCall { arguments, .. } = operations[op] {
                work.extend(arguments.iter().copied());
            }
        }
    }
    let result_stage = drafts.len() - 1;
    for (position, operation) in operations.iter().enumerate() {
        if matches!(operation, PhysicalOperation::ValidateRequirements { .. }) {
            let stage = (position..operations.len())
                .find_map(|p| stage_of_position.get(&p).copied())
                .filter(|stage| *stage != result_stage)
                .unwrap_or(result_stage.saturating_sub(1));
            members[stage].insert(position);
        }
    }
    let assigned: usize = members.iter().map(BTreeSet::len).sum();
    if assigned != operations.len() {
        return not_executable(
            "stage partition",
            "an operation is consumed by no relational operation",
        );
    }

    let mut stages_out = Vec::with_capacity(drafts.len());
    for (index, draft) in drafts.iter().enumerate() {
        let own: BTreeSet<RelationId> = draft
            .relational
            .iter()
            .flat_map(|p| operation_relations(operations[*p]))
            .collect();
        let mut inputs = BTreeSet::new();
        for position in &draft.relational {
            for relation in consumed_relations(operations[*position], root) {
                if own.contains(&relation) {
                    continue;
                }
                let Some(producer) = producers
                    .get(&relation)
                    .and_then(|p| stage_of_position.get(p))
                else {
                    return not_executable(
                        format!("relation {}", relation.0),
                        "consumed relation has no producing stage",
                    );
                };
                if *producer >= index {
                    return not_executable(
                        format!("relation {}", relation.0),
                        "stage input is not produced by an earlier stage",
                    );
                }
                inputs.insert(*producer);
            }
        }
        let last = *draft.relational.last().expect("nonempty region");
        let output_kind = output_kind(&analysis, draft.implementation, operations[last]);
        let relations: Vec<RelationId> = draft
            .relational
            .iter()
            .flat_map(|p| operation_relations(operations[*p]))
            .collect();
        let materialized = relations
            .last()
            .is_some_and(|output| analysis.materialized.contains(output));
        if let Some(inner) = relations[..relations.len().saturating_sub(1)]
            .iter()
            .find(|relation| analysis.materialized.contains(relation))
        {
            return not_executable(
                format!("relation {}", inner.0),
                "a materialized relation is inside a fused region",
            );
        }
        let ordered_averages: Vec<(usize, u64)> = draft
            .relational
            .iter()
            .flat_map(|p| ordered_averages(&analysis, *p, operations[*p]))
            .collect();
        let mut parameters = draft.parameters.clone();
        if !ordered_averages.is_empty() {
            let ordinals = ordered_averages
                .iter()
                .map(|(_, ordinal)| ordinal.to_string())
                .collect::<Vec<_>>();
            parameters.insert("ordered_averages", ordinals.join(","));
        }
        stages_out.push(SelectedStage {
            implementation: draft.implementation,
            output_kind,
            materialized,
            relations,
            inputs: inputs.into_iter().collect(),
            lowered_operations: members[index].iter().copied().collect(),
            lowered_boundary: last,
            boundary_fields: stages[last]
                .output()
                .fields()
                .iter()
                .map(|field| field.field().name.clone())
                .collect(),
            parameters,
            ordered_averages,
            demands: Vec::new(),
        });
    }

    if let Some((subject, reason)) = point_decode_outside_bounds(&analysis, &inputs) {
        return not_executable(subject, reason);
    }
    let demand_stops = consumer_demand::derive(&analysis, &operations, &producers, &mut stages_out);
    Selection::Stage(StagePlan {
        fusion: options.fusion,
        inputs,
        stages: stages_out,
        fusion_decisions: decisions,
        demand_stops,
    })
}

fn output_kind(
    analysis: &Analysis<'_>,
    implementation: StageImplementation,
    last: &PhysicalOperation,
) -> StageOutputKind {
    use StageImplementation as I;
    match implementation {
        I::Unit | I::Read | I::Filter | I::Project | I::ConstantJoin | I::Sort | I::Window => {
            StageOutputKind::Rows
        }
        I::SpatialJoin | I::KnnJoin | I::EquiJoin => StageOutputKind::Pairs,
        I::Scalarize => StageOutputKind::Scalar,
        I::Aggregate => match last {
            PhysicalOperation::Aggregate { keys, .. } if keys.is_empty() => StageOutputKind::Scalar,
            _ => StageOutputKind::Groups,
        },
        I::TopK => match last {
            PhysicalOperation::TopK { limit, .. } if *limit <= 1 => StageOutputKind::ZeroOrOne,
            _ => StageOutputKind::TopK,
        },
        I::Limit => match last {
            PhysicalOperation::Limit { relation, .. } if analysis.zo(*relation) => {
                StageOutputKind::ZeroOrOne
            }
            _ => StageOutputKind::Rows,
        },
        I::Result => StageOutputKind::Result,
    }
}

pub(super) fn aggregate_names(aggregates: &[super::ir::PhysicalAggregate]) -> String {
    aggregates
        .iter()
        .map(|aggregate| match aggregate.kind() {
            PhysicalAggregateKind::CountRows => "count_rows",
            PhysicalAggregateKind::CountValid => "count_valid",
            PhysicalAggregateKind::Average => "avg",
            PhysicalAggregateKind::CollectGeometry => "collect_geometry",
            PhysicalAggregateKind::UnionGeometry => "union_geometry",
            PhysicalAggregateKind::Sum => "sum",
            PhysicalAggregateKind::Min => "min",
            PhysicalAggregateKind::Max => "max",
        })
        .collect::<Vec<_>>()
        .join(",")
}

pub(super) fn sort_key_names(keys: &[super::ir::PhysicalSortKey]) -> String {
    keys.iter()
        .map(|key| format!("{:?} {:?}", key.direction(), key.nulls()).to_ascii_lowercase())
        .collect::<Vec<_>>()
        .join(",")
}

pub(super) fn window_names(functions: &[cugeo_geometry_plan::BoundWindowFunction]) -> String {
    use cugeo_geometry_plan::{BoundAggregateFunction as F, BoundWindowKind as K};
    functions
        .iter()
        .map(|function| match function.kind {
            K::RowNumber => "row_number",
            K::Rank => "rank",
            K::DenseRank => "dense_rank",
            K::PercentRank => "percent_rank",
            K::CumeDist => "cume_dist",
            K::Ntile => "ntile",
            K::Lag { .. } => "lag",
            K::Lead { .. } => "lead",
            K::FirstValue => "first_value",
            K::LastValue => "last_value",
            K::Aggregate { function } => match function {
                F::Count => "count",
                F::Sum => "sum",
                F::Average => "avg",
                F::Min => "min",
                F::Max => "max",
                F::CollectGeometry => "collect_geometry",
                F::UnionGeometry => "union_geometry",
            },
        })
        .collect::<Vec<_>>()
        .join(",")
}

pub(super) fn predicate_name(operation: Operation) -> String {
    operation.id().to_owned()
}
