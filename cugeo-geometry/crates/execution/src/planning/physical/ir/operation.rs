// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Physical operation kinds, sort keys, aggregates and the
//! `PhysicalOperation` vocabulary with its per-operation validation.

use super::{IrValidationCode, IrValidationError};
use cugeo_geometry_plan::{
    BoundRoot, BoundWindowFunction, DataType, FieldId, KnnAbsent, KnnDistanceMode, NullPlacement,
    OccurrenceId, RelationId, RequirementId, SortDirection, TimeUnit, ValueType,
};
use serde::Serialize;
use std::collections::BTreeSet;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PhysicalOpKind {
    Unit,
    Read,
    Project,
    Field,
    Literal,
    Parameter,
    ScalarCall,
    Filter,
    RelationalJoin,
    KnnJoin,
    Aggregate,
    Limit,
    Scalarize,
    Sort,
    TopK,
    Window,
    RequirementValidation,
    Result,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PhysicalCountKind {
    CountRows,
    CountValid,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PhysicalAggregateKind {
    CountRows,
    CountValid,
    Average,
    CollectGeometry,
    UnionGeometry,
    Sum,
    Min,
    Max,
}

impl PhysicalAggregateKind {
    /// The value-aggregate kind of SUM, MIN and MAX.
    pub const fn value_kind(self) -> Option<super::capability::ValueAggregateKind> {
        use super::capability::ValueAggregateKind;
        match self {
            Self::Sum => Some(ValueAggregateKind::Sum),
            Self::Min => Some(ValueAggregateKind::Min),
            Self::Max => Some(ValueAggregateKind::Max),
            Self::CountRows
            | Self::CountValid
            | Self::Average
            | Self::CollectGeometry
            | Self::UnionGeometry => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct PhysicalSortKey {
    occurrence: OccurrenceId,
    direction: SortDirection,
    nulls: NullPlacement,
}

impl PhysicalSortKey {
    pub const fn new(
        occurrence: OccurrenceId,
        direction: SortDirection,
        nulls: NullPlacement,
    ) -> Self {
        Self {
            occurrence,
            direction,
            nulls,
        }
    }
    pub const fn occurrence(self) -> OccurrenceId {
        self.occurrence
    }
    pub const fn direction(self) -> SortDirection {
        self.direction
    }
    pub const fn nulls(self) -> NullPlacement {
        self.nulls
    }
}

/// One canonical aggregate output. Exact argument and output types are retained
/// here because an aggregate name alone cannot distinguish PostgreSQL decimal
/// and interval averaging contracts. `CountRows` deliberately has no argument;
/// every other kind retains the canonical argument occurrence and type.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct PhysicalAggregate {
    output: FieldId,
    kind: PhysicalAggregateKind,
    argument: Option<OccurrenceId>,
    argument_type: Option<ValueType>,
    output_type: ValueType,
}

impl PhysicalAggregate {
    /// # Errors
    /// Returns IR validation errors for inconsistent aggregate argument/result
    /// types or an argument supplied/omitted for the wrong aggregate kind.
    pub fn try_new(
        output: FieldId,
        kind: PhysicalAggregateKind,
        argument: Option<OccurrenceId>,
        argument_type: Option<ValueType>,
        output_type: ValueType,
    ) -> Result<Self, IrValidationError> {
        let valid = match kind {
            PhysicalAggregateKind::CountRows => {
                argument.is_none()
                    && argument_type.is_none()
                    && output_type == ValueType::int64(false)
            }
            PhysicalAggregateKind::CountValid => {
                argument.is_some()
                    && argument_type.is_some()
                    && output_type == ValueType::int64(false)
            }
            PhysicalAggregateKind::Average => match (argument, &argument_type) {
                (Some(_), Some(argument_type)) => match &argument_type.data {
                    DataType::Int32
                    | DataType::Int64
                    | DataType::Decimal { .. }
                    | DataType::Numeric => output_type == ValueType::numeric(true),
                    DataType::Float64 => output_type == ValueType::float64(true),
                    DataType::Duration {
                        unit: TimeUnit::Microsecond,
                    } => output_type == ValueType::duration(TimeUnit::Microsecond, true),
                    _ => false,
                },
                _ => false,
            },
            PhysicalAggregateKind::CollectGeometry => match (argument, &argument_type) {
                (Some(_), Some(argument_type)) => {
                    let (DataType::Geometry(argument), DataType::Geometry(result)) =
                        (&argument_type.data, &output_type.data)
                    else {
                        return Err(IrValidationError::new(
                            IrValidationCode::InvalidOperation,
                            "aggregate",
                            "geometry collection requires Geometry argument and output types",
                        ));
                    };
                    output_type.nullable
                        && argument.axes.contains(&cugeo_geometry_plan::Axes::XY)
                        && result.axes == [cugeo_geometry_plan::Axes::XY].into()
                        && result.properties == argument.properties
                        && result.families == cugeo_geometry_plan::Family::all()
                        && result.may_be_empty
                }
                _ => false,
            },
            PhysicalAggregateKind::UnionGeometry => match (argument, &argument_type) {
                (Some(_), Some(argument_type)) => {
                    let (DataType::Geometry(argument), DataType::Geometry(result)) =
                        (&argument_type.data, &output_type.data)
                    else {
                        return Err(IrValidationError::new(
                            IrValidationCode::InvalidOperation,
                            "aggregate",
                            "geometry union requires Geometry argument and output types",
                        ));
                    };
                    output_type.nullable
                        && argument.axes.contains(&cugeo_geometry_plan::Axes::XY)
                        && *result
                            == cugeo_geometry_plan::functions::union_result_type(argument.clone())
                }
                _ => false,
            },
            PhysicalAggregateKind::Sum
            | PhysicalAggregateKind::Min
            | PhysicalAggregateKind::Max => match (argument, &argument_type, kind.value_kind()) {
                (Some(_), Some(argument_type), Some(value)) => {
                    value.result_type(&argument_type.data).as_ref() == Some(&output_type)
                }
                _ => false,
            },
        };
        if !valid {
            return Err(IrValidationError::new(
                IrValidationCode::InvalidOperation,
                "aggregate",
                "aggregate kind, canonical argument lineage, exact argument type, and output type disagree",
            ));
        }
        Ok(Self {
            output,
            kind,
            argument,
            argument_type,
            output_type,
        })
    }
    pub const fn output(&self) -> FieldId {
        self.output
    }
    pub const fn kind(&self) -> PhysicalAggregateKind {
        self.kind
    }
    pub const fn argument(&self) -> Option<OccurrenceId> {
        self.argument
    }
    pub const fn argument_type(&self) -> Option<&ValueType> {
        self.argument_type.as_ref()
    }
    pub const fn output_type(&self) -> &ValueType {
        &self.output_type
    }
}

/// An operator references canonical nodes instead of restating their meaning.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PhysicalOperation {
    Unit {
        relation: RelationId,
    },
    Read {
        relation: RelationId,
    },
    Project {
        relation: RelationId,
        input: RelationId,
        expressions: Vec<OccurrenceId>,
    },
    Field {
        occurrence: OccurrenceId,
        field: FieldId,
    },
    Literal {
        occurrence: OccurrenceId,
    },
    Parameter {
        occurrence: OccurrenceId,
    },
    ScalarCall {
        occurrence: OccurrenceId,
        arguments: Vec<OccurrenceId>,
    },
    Filter {
        relation: RelationId,
        input: RelationId,
        condition: OccurrenceId,
    },
    RelationalJoin {
        relation: RelationId,
        left: RelationId,
        right: RelationId,
        condition: OccurrenceId,
    },
    /// Row-producing per-left nearest-target selection. It owns the complete
    /// canonical relation and carries its selected rows and lineage forward.
    KnnJoin {
        relation: RelationId,
        left: RelationId,
        right: RelationId,
        query: OccurrenceId,
        target: OccurrenceId,
        selection: cugeo_geometry_plan::KnnSelection,
        distance: KnnDistanceMode,
        absent: KnnAbsent,
    },
    Aggregate {
        relation: RelationId,
        input: RelationId,
        keys: Vec<OccurrenceId>,
        aggregates: Vec<PhysicalAggregate>,
    },
    /// Retain at most `count` rows from the input without introducing an
    /// ordering guarantee. Ordered LIMIT remains the fused [`Self::TopK`].
    Limit {
        relation: RelationId,
        input: RelationId,
        count: u64,
    },
    /// SQL scalar-subquery cardinality: zero rows produce one NULL row, one
    /// row preserves its value, and multiple rows raise a cardinality error.
    Scalarize {
        relation: RelationId,
        input: RelationId,
    },
    /// Stable lexicographic ordering over all input rows. Unlike [`Self::TopK`],
    /// this operation has no row bound and owns exactly one canonical Sort relation.
    Sort {
        relation: RelationId,
        input: RelationId,
        keys: Vec<PhysicalSortKey>,
    },
    TopK {
        relation: RelationId,
        sort_relation: RelationId,
        input: RelationId,
        keys: Vec<PhysicalSortKey>,
        limit: u64,
    },
    /// The input's rows, each extended by one value per window function over
    /// its partition (rows equal on every `partition` key) in `order`. A
    /// pipeline breaker: every input row is needed before any output row.
    Window {
        relation: RelationId,
        input: RelationId,
        partition: Vec<OccurrenceId>,
        order: Vec<PhysicalSortKey>,
        functions: Vec<BoundWindowFunction>,
    },
    ValidateRequirements {
        requirements: Vec<RequirementId>,
    },
    Result {
        root: BoundRoot,
    },
}

impl PhysicalOperation {
    pub const fn kind(&self) -> PhysicalOpKind {
        match self {
            Self::Unit { .. } => PhysicalOpKind::Unit,
            Self::Read { .. } => PhysicalOpKind::Read,
            Self::Project { .. } => PhysicalOpKind::Project,
            Self::Field { .. } => PhysicalOpKind::Field,
            Self::Literal { .. } => PhysicalOpKind::Literal,
            Self::Parameter { .. } => PhysicalOpKind::Parameter,
            Self::ScalarCall { .. } => PhysicalOpKind::ScalarCall,
            Self::Filter { .. } => PhysicalOpKind::Filter,
            Self::RelationalJoin { .. } => PhysicalOpKind::RelationalJoin,
            Self::KnnJoin { .. } => PhysicalOpKind::KnnJoin,
            Self::Aggregate { .. } => PhysicalOpKind::Aggregate,
            Self::Limit { .. } => PhysicalOpKind::Limit,
            Self::Scalarize { .. } => PhysicalOpKind::Scalarize,
            Self::Sort { .. } => PhysicalOpKind::Sort,
            Self::TopK { .. } => PhysicalOpKind::TopK,
            Self::Window { .. } => PhysicalOpKind::Window,
            Self::ValidateRequirements { .. } => PhysicalOpKind::RequirementValidation,
            Self::Result { .. } => PhysicalOpKind::Result,
        }
    }

    pub(super) fn validate(&self) -> Result<(), IrValidationError> {
        match self {
            Self::ScalarCall { arguments, .. } if arguments.is_empty() => {
                Err(IrValidationError::new(
                    IrValidationCode::InvalidOperation,
                    "scalar call",
                    "a scalar call must retain its canonical argument occurrences",
                ))
            }
            Self::Aggregate {
                keys, aggregates, ..
            } => {
                if aggregates.is_empty() && keys.is_empty() {
                    return Err(IrValidationError::new(
                        IrValidationCode::InvalidOperation,
                        "aggregate",
                        "an aggregate operation must retain a grouping key or an aggregate",
                    ));
                }
                let mut outputs = BTreeSet::new();
                if aggregates
                    .iter()
                    .any(|aggregate| !outputs.insert(aggregate.output()))
                {
                    return Err(IrValidationError::new(
                        IrValidationCode::InvalidOperation,
                        "aggregate",
                        "aggregate output field ids must be unique",
                    ));
                }
                Ok(())
            }
            Self::KnnJoin {
                selection,
                distance,
                ..
            } if !selection.is_valid() || *distance != KnnDistanceMode::Planar => {
                Err(IrValidationError::new(
                    IrValidationCode::InvalidOperation,
                    "KNN Join",
                    "KNN requires a valid selection and admitted planar distance mode",
                ))
            }
            Self::Sort { keys, .. } => {
                if keys.is_empty() {
                    return Err(IrValidationError::new(
                        IrValidationCode::InvalidOperation,
                        "Sort",
                        "Sort requires at least one ordering key",
                    ));
                }
                let mut occurrences = BTreeSet::new();
                if keys.iter().any(|key| !occurrences.insert(key.occurrence())) {
                    return Err(IrValidationError::new(
                        IrValidationCode::InvalidOperation,
                        "Sort",
                        "Sort ordering occurrences must be unique",
                    ));
                }
                Ok(())
            }
            Self::TopK { keys, .. } => {
                if keys.is_empty() {
                    return Err(IrValidationError::new(
                        IrValidationCode::InvalidOperation,
                        "TopK",
                        "TopK requires ordering keys",
                    ));
                }
                let mut occurrences = BTreeSet::new();
                if keys.iter().any(|key| !occurrences.insert(key.occurrence())) {
                    return Err(IrValidationError::new(
                        IrValidationCode::InvalidOperation,
                        "TopK",
                        "TopK ordering occurrences must be unique",
                    ));
                }
                Ok(())
            }
            Self::Window {
                order, functions, ..
            } => {
                let mut outputs = BTreeSet::new();
                let mut occurrences = BTreeSet::new();
                if functions.is_empty()
                    || functions.iter().any(|f| !outputs.insert(f.output))
                    || order
                        .iter()
                        .any(|key| !occurrences.insert(key.occurrence()))
                {
                    return Err(IrValidationError::new(
                        IrValidationCode::InvalidOperation,
                        "Window",
                        "a Window computes at least one function, with unique outputs and ordering occurrences",
                    ));
                }
                Ok(())
            }
            Self::ValidateRequirements { requirements } => {
                let unique: BTreeSet<_> = requirements.iter().copied().collect();
                if requirements.is_empty() || unique.len() != requirements.len() {
                    return Err(IrValidationError::new(
                        IrValidationCode::InvalidOperation,
                        "requirement validation",
                        "a nonempty set of unique canonical requirement ids is required",
                    ));
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }

    pub(super) fn owned_relations(&self) -> Vec<RelationId> {
        match self {
            Self::Unit { relation }
            | Self::Read { relation }
            | Self::Project { relation, .. }
            | Self::Filter { relation, .. }
            | Self::RelationalJoin { relation, .. }
            | Self::KnnJoin { relation, .. }
            | Self::Aggregate { relation, .. }
            | Self::Limit { relation, .. }
            | Self::Scalarize { relation, .. }
            | Self::Sort { relation, .. }
            | Self::Window { relation, .. } => vec![*relation],
            Self::TopK {
                relation,
                sort_relation,
                ..
            } => vec![*sort_relation, *relation],
            _ => vec![],
        }
    }

    pub(super) fn owned_occurrence(&self) -> Option<OccurrenceId> {
        match self {
            Self::Field { occurrence, .. }
            | Self::Literal { occurrence }
            | Self::Parameter { occurrence }
            | Self::ScalarCall { occurrence, .. } => Some(*occurrence),
            _ => None,
        }
    }

    pub(super) fn owned_requirements(&self) -> &[RequirementId] {
        match self {
            Self::ValidateRequirements { requirements } => requirements,
            _ => &[],
        }
    }

    pub(super) fn reference_count(&self) -> Result<usize, IrValidationError> {
        let count = match self {
            Self::Unit { .. }
            | Self::Read { .. }
            | Self::Field { .. }
            | Self::Literal { .. }
            | Self::Parameter { .. }
            | Self::Result { .. } => Some(1),
            Self::Project { expressions, .. } => 2usize.checked_add(expressions.len()),
            Self::ScalarCall { arguments, .. } => 1usize.checked_add(arguments.len()),
            Self::Filter { .. } => Some(3),
            Self::RelationalJoin { .. } => Some(4),
            // Owning relation, left/right inputs, and query/target occurrences.
            // `k` and distance mode are bounded scalar properties, not graph references.
            Self::KnnJoin { .. } => Some(5),
            Self::Aggregate {
                keys, aggregates, ..
            } => {
                let arguments = aggregates
                    .iter()
                    .filter(|aggregate| aggregate.argument().is_some())
                    .count();
                2usize
                    .checked_add(keys.len())
                    .and_then(|n| n.checked_add(aggregates.len()))
                    .and_then(|n| n.checked_add(arguments))
            }
            Self::Limit { .. } | Self::Scalarize { .. } => Some(2),
            Self::Sort { keys, .. } => 2usize.checked_add(keys.len()),
            Self::TopK { keys, .. } => 3usize.checked_add(keys.len()),
            Self::Window {
                partition,
                order,
                functions,
                ..
            } => 2usize
                .checked_add(partition.len())
                .and_then(|n| n.checked_add(order.len()))
                .and_then(|n| {
                    functions
                        .iter()
                        .try_fold(n, |n, f| n.checked_add(1)?.checked_add(f.arguments.len()))
                }),
            Self::ValidateRequirements { requirements } => Some(requirements.len()),
        };
        count.ok_or_else(|| {
            IrValidationError::limit("physical operation", "reference count overflow")
        })
    }
}
