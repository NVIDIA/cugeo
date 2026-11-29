// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Value, null, resource, aggregate and operator contract shapes that make up a
//! `CapabilityContract`.

use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum EvaluationDomainClass {
    Scalar,
    Rows,
    JoinPairs,
    Pair,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ValueContract {
    pub(super) value_type: ValueType,
    pub(super) residency: Residency,
    pub(super) layout: ColumnarLayout,
}

impl ValueContract {
    pub fn new(value_type: ValueType, residency: Residency, layout: ColumnarLayout) -> Self {
        Self {
            value_type,
            residency,
            layout,
        }
    }
    pub fn value_type(&self) -> &ValueType {
        &self.value_type
    }
    pub const fn residency(&self) -> Residency {
        self.residency
    }
    pub const fn layout(&self) -> ColumnarLayout {
        self.layout
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum NullContract {
    CanonicalStrict,
    SqlThreeValued,
    FilterKeepsTrue,
    GroupNullsTogether,
    PreservesValidity,
    /// Preserve singleton validity and synthesize one NULL row for an empty
    /// scalar-subquery input.
    ScalarizeEmptyToNull,
    /// KNN emits no pair for a NULL or typed-empty query/target geometry;
    /// absent targets never create padding rows.
    KnnSkipsNullAndEmpty,
    /// KNN ranks a pair with a NULL or typed-empty query/target geometry, whose
    /// distance is NULL, after every present distance: each query row pairs
    /// with min(k, target rows) targets.
    KnnRanksNullAndEmptyLast,
    NotApplicable,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum StreamContract {
    CallerProvidedNonBlocking,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SynchronizationContract {
    StreamOrdered,
    CallerWaitsForCompletion,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum DeviceAllocationContract {
    ExplicitQueryResource,
    QuerySpatialEnvelope,
    NoDeviceAllocations,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PinnedHostContract {
    ProcessDeclaredEnvelope,
    NoPinnedHostAllocations,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum AllocationFailureContract {
    TypedBeforeOvercommit,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum OutputOwnershipContract {
    CallerRetainsUntilStreamCompletion,
    StageLocalUntilStreamCompletion,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct ResourceContract {
    pub device: DeviceAllocationContract,
    pub pinned_host: PinnedHostContract,
    pub failure: AllocationFailureContract,
    pub output: OutputOwnershipContract,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CountLowering {
    Direct,
    SignedInt64SumOfOnes,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum OverflowContract {
    ErrorBeforeSignedInt64Wrap,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum AverageRoundingContract {
    /// PostgreSQL numeric sum/count division, including its result scale and
    /// half-away-from-zero decimal rounding behavior.
    PostgreSqlNumericDivision,
    /// PostgreSQL interval division rounded to the nearest signed microsecond.
    PostgreSqlIntervalMicrosecondDivision,
    /// PostgreSQL float8 AVG semantics (NaN/infinity, signed zero, finite
    /// overflow) with the sum taken in any order, so the result may differ
    /// from PostgreSQL in the last bits and is compared within a relative
    /// tolerance.
    Float8Tolerance,
    /// PostgreSQL's float8_accum transition applied in the input order the
    /// producing operator defines, bitwise equal to PostgreSQL over that order.
    Float8Ordered,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum AverageOverflowContract {
    /// Decimal accumulation and division remain PostgreSQL arbitrary-precision
    /// Numeric rather than overflowing a fixed-width Decimal64 accumulator.
    PostgreSqlArbitraryPrecisionNumeric,
    /// Duration accumulation/division raises before a signed-microsecond wrap.
    ErrorBeforeSignedMicrosecondWrap,
    /// PostgreSQL float8 AVG rejects overflow caused only by finite inputs while
    /// retaining the server's nonfinite-input behavior.
    PostgreSqlFloat8FiniteOverflow,
}

/// Provider-neutral row-identity transformation performed by an operator.
///
/// These values deliberately describe roles rather than canonical relation,
/// occurrence, or input identifiers. Absolute row identity remains on the
/// physical boundary and is rebound to the canonical plan during admission.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum JoinNullExtensionContract {
    None,
    Left,
    Right,
    Both,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum RowIdentityContract {
    NotApplicable,
    /// Elementwise output retains the provider-neutral identity and order of
    /// its evaluation domain without embedding canonical relation ids.
    PreserveDomain,
    Unit,
    Source,
    PreserveInput,
    Join {
        null_extension: JoinNullExtensionContract,
    },
    Group,
    Scalarize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct CountContract {
    pub kind: CountKind,
    pub lowering: CountLowering,
    pub result_nullable: bool,
    pub overflow: OverflowContract,
}

impl CountContract {
    /// # Errors
    /// Returns `InvalidContract` for a nullable count result or a CountValid
    /// lowering that counts NULL arguments.
    pub fn validate(self) -> Result<Self, CapabilityError> {
        if self.result_nullable {
            return Err(CapabilityError::new(
                CapabilityErrorCode::InvalidContract,
                PlanningFailureKind::Internal,
                "count result",
                "canonical count results are non-null signed Int64",
            ));
        }
        if self.kind == CountKind::CountValid
            && self.lowering == CountLowering::SignedInt64SumOfOnes
        {
            return Err(CapabilityError::new(
                CapabilityErrorCode::InvalidContract,
                PlanningFailureKind::Internal,
                "count lowering",
                "sum-of-ones is exact only for CountRows",
            ));
        }
        Ok(self)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct AverageContract {
    pub argument_type: ValueType,
    pub result_type: ValueType,
    pub ignores_nulls: bool,
    pub result_nullable: bool,
    pub rounding: AverageRoundingContract,
    pub overflow: AverageOverflowContract,
}

impl AverageContract {
    /// # Errors
    /// Returns `InvalidContract` for incompatible average argument/result types,
    /// NULL behavior or arithmetic/overflow rules.
    pub fn validate(&self) -> Result<(), CapabilityError> {
        if !self.ignores_nulls || !self.result_nullable || !self.result_type.nullable {
            return Err(CapabilityError::new(
                CapabilityErrorCode::InvalidContract,
                PlanningFailureKind::Internal,
                "average NULL contract",
                "AVG must ignore NULL arguments and retain a nullable result",
            ));
        }
        let exact = match &self.argument_type.data {
            DataType::Int32 | DataType::Int64 | DataType::Decimal { .. } | DataType::Numeric => {
                self.result_type == ValueType::numeric(true)
                    && self.rounding == AverageRoundingContract::PostgreSqlNumericDivision
                    && self.overflow == AverageOverflowContract::PostgreSqlArbitraryPrecisionNumeric
            }
            DataType::Duration {
                unit: TimeUnit::Microsecond,
            } => {
                self.result_type == ValueType::duration(TimeUnit::Microsecond, true)
                    && self.rounding
                        == AverageRoundingContract::PostgreSqlIntervalMicrosecondDivision
                    && self.overflow == AverageOverflowContract::ErrorBeforeSignedMicrosecondWrap
            }
            DataType::Float64 => {
                self.result_type == ValueType::float64(true)
                    && matches!(
                        self.rounding,
                        AverageRoundingContract::Float8Tolerance
                            | AverageRoundingContract::Float8Ordered
                    )
                    && self.overflow == AverageOverflowContract::PostgreSqlFloat8FiniteOverflow
            }
            _ => false,
        };
        if !exact {
            return Err(CapabilityError::new(
                CapabilityErrorCode::InvalidContract,
                PlanningFailureKind::Internal,
                "average type contract",
                "AVG requires exact Float64, Decimal- or Numeric-to-Numeric, or microsecond-Duration lineage with PostgreSQL rounding and overflow semantics",
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct GeometryCollectContract {
    pub argument_type: ValueType,
    pub result_type: ValueType,
    pub ignores_nulls: bool,
    pub preserves_duplicates: bool,
    /// Each present argument remains one whole collection component. In
    /// particular, Multi* and GeometryCollection arguments are not flattened.
    pub preserves_input_geometries: bool,
    pub result_nullable: bool,
}

impl GeometryCollectContract {
    /// # Errors
    /// Returns `InvalidContract` for incompatible argument/result types, geometry
    /// properties, NULL handling, multiplicity or arithmetic/result rules.
    pub fn validate(&self) -> Result<(), CapabilityError> {
        let (DataType::Geometry(argument), DataType::Geometry(result)) =
            (&self.argument_type.data, &self.result_type.data)
        else {
            return Err(CapabilityError::new(
                CapabilityErrorCode::InvalidContract,
                PlanningFailureKind::Internal,
                "geometry collection type contract",
                "ST_Collect requires Geometry argument and result types",
            ));
        };
        if !self.ignores_nulls
            || !self.preserves_duplicates
            || !self.preserves_input_geometries
            || !self.result_nullable
            || !self.result_type.nullable
            || !argument.axes.contains(&cugeo_geometry_plan::Axes::XY)
            || argument.properties.iter().any(|property| {
                matches!(
                    property.value,
                    cugeo_geometry_plan::PropertyState::PerValue(_)
                )
            })
            || result.axes != [cugeo_geometry_plan::Axes::XY].into()
            || result.properties != argument.properties
            || result.families != cugeo_geometry_plan::Family::all()
            || !result.may_be_empty
        {
            return Err(CapabilityError::new(
                CapabilityErrorCode::InvalidContract,
                PlanningFailureKind::Internal,
                "geometry collection semantics",
                "ST_Collect must ignore NULLs, preserve duplicates and whole input geometries, reject ungrouped per-value interpretation, preserve admitted interpretation, and produce nullable generic planar Geometry",
            ));
        }
        Ok(())
    }
}

/// `ST_Union(geometry)`: NULL inputs ignored, NULL when none is
/// present, typed EMPTY over all-EMPTY inputs, a lone polygon unchanged,
/// otherwise the regularized point-set union.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct GeometryUnionContract {
    pub argument_type: ValueType,
    pub result_type: ValueType,
    pub ignores_nulls: bool,
    pub result_nullable: bool,
}

impl GeometryUnionContract {
    /// # Errors
    /// Returns `InvalidContract` for incompatible argument/result types, geometry
    /// properties, NULL handling, multiplicity or arithmetic/result rules.
    pub fn validate(&self) -> Result<(), CapabilityError> {
        let (DataType::Geometry(argument), DataType::Geometry(result)) =
            (&self.argument_type.data, &self.result_type.data)
        else {
            return Err(CapabilityError::new(
                CapabilityErrorCode::InvalidContract,
                PlanningFailureKind::Internal,
                "geometry union type contract",
                "ST_Union requires Geometry argument and result types",
            ));
        };
        if !self.ignores_nulls
            || !self.result_nullable
            || !self.result_type.nullable
            || !argument.axes.contains(&cugeo_geometry_plan::Axes::XY)
            || argument.properties.iter().any(|property| {
                matches!(
                    property.value,
                    cugeo_geometry_plan::PropertyState::PerValue(_)
                )
            })
            || *result != cugeo_geometry_plan::functions::union_result_type(argument.clone())
        {
            return Err(CapabilityError::new(
                CapabilityErrorCode::InvalidContract,
                PlanningFailureKind::Internal,
                "geometry union semantics",
                "ST_Union must ignore NULLs, reject ungrouped per-value interpretation, preserve admitted interpretation, and produce nullable planar Geometry of the union's families",
            ));
        }
        Ok(())
    }
}

/// SUM, MIN and MAX value aggregates execute only in the generic AGGREGATE stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ValueAggregateKind {
    Sum,
    Min,
    Max,
}

impl ValueAggregateKind {
    /// The PostgreSQL result type of this aggregate over `argument`, or
    /// `None` when the argument type is outside its contract. SUM widens
    /// integers (int4 -> int8, int8 -> numeric as Decimal(38,0)) and keeps a
    /// Decimal(p <= 18) scale at precision 38 (a wider Decimal sums to
    /// Numeric); MIN/MAX return the argument type.
    pub fn result_type(self, argument: &DataType) -> Option<ValueType> {
        let data = match (self, argument) {
            (Self::Sum, DataType::Int32) => DataType::Int64,
            (Self::Sum, DataType::Int64) => DataType::Decimal {
                precision: 38,
                scale: 0,
            },
            (Self::Sum, DataType::Decimal { precision, scale }) => {
                cugeo_geometry_plan::arithmetic::decimal_sum_type(*precision, *scale)
            }
            (Self::Sum, DataType::Numeric | DataType::Float64 | DataType::Duration { .. }) => {
                argument.clone()
            }
            (
                Self::Min | Self::Max,
                DataType::Boolean
                | DataType::Int32
                | DataType::Int64
                | DataType::Float64
                | DataType::Decimal { .. }
                | DataType::Numeric
                | DataType::Date
                | DataType::Timestamp { .. }
                | DataType::Duration { .. }
                | DataType::Text { .. }
                | DataType::Binary,
            ) => argument.clone(),
            _ => return None,
        };
        Some(ValueType {
            data,
            nullable: true,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ValueAggregateContract {
    pub kind: ValueAggregateKind,
    pub argument_type: ValueType,
    pub result_type: ValueType,
    pub ignores_nulls: bool,
    pub result_nullable: bool,
    /// SUM is exact and raises before any wrap; MIN/MAX cannot overflow.
    pub overflow_errors: bool,
}

impl ValueAggregateContract {
    /// # Errors
    /// Returns `InvalidContract` for incompatible argument/result types, geometry
    /// properties, NULL handling, multiplicity or arithmetic/result rules.
    pub fn validate(&self) -> Result<(), CapabilityError> {
        if !self.ignores_nulls
            || !self.result_nullable
            || self.kind.result_type(&self.argument_type.data).as_ref() != Some(&self.result_type)
            || self.overflow_errors != (self.kind == ValueAggregateKind::Sum)
        {
            return Err(CapabilityError::new(
                CapabilityErrorCode::InvalidContract,
                PlanningFailureKind::Internal,
                "value aggregate contract",
                "SUM, MIN and MAX ignore NULLs, return their exact nullable PostgreSQL result type, and SUM raises on overflow",
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum AggregateContract {
    Count { contract: CountContract },
    Average { contract: AverageContract },
    CollectGeometry { contract: GeometryCollectContract },
    UnionGeometry { contract: GeometryUnionContract },
    Value { contract: ValueAggregateContract },
}

impl AggregateContract {
    pub(super) fn validate(&self) -> Result<(), CapabilityError> {
        match self {
            Self::Count { contract } => contract.validate().map(|_| ()),
            Self::Average { contract } => contract.validate(),
            Self::CollectGeometry { contract } => contract.validate(),
            Self::UnionGeometry { contract } => contract.validate(),
            Self::Value { contract } => contract.validate(),
        }
    }

    pub(super) fn is_value(&self) -> bool {
        matches!(self, Self::Value { .. })
    }

    pub(super) fn is_count(&self) -> bool {
        matches!(self, Self::Count { .. })
    }

    pub(super) fn is_average(&self) -> bool {
        matches!(self, Self::Average { .. })
    }

    pub(super) fn is_geometry_collect(&self) -> bool {
        matches!(self, Self::CollectGeometry { .. })
    }

    pub(super) fn is_geometry_union(&self) -> bool {
        matches!(self, Self::UnionGeometry { .. })
    }
}

/// Operator-specific semantics that a provider promises.  The absence of a
/// variant is meaningful: for example, a spatial-pair implementation does not
/// imply support for a relational join or direct Boolean result.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum OperatorContract {
    Unit,
    Read,
    Project,
    Field,
    Literal,
    Parameter,
    ScalarCall {
        operation: OperationId,
        overload: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        null_literal_operands: Option<Vec<bool>>,
    },
    Filter,
    RelationalJoin {
        join: StableJoinKind,
    },
    KnnJoin {
        selection: cugeo_geometry_plan::KnnSelection,
        distance: KnnDistanceMode,
        /// Deterministic physical stability rule. SQL does not prefer one
        /// equal-distance target at the fixed-k boundary.
        stable_target_row_ties: bool,
        preserves_target_duplicates: bool,
    },
    Aggregate {
        aggregates: Vec<AggregateContract>,
    },
    Limit {
        count: u64,
    },
    /// Exact SQL scalar-subquery cardinality: empty -> one NULL row,
    /// singleton -> its value, multiple -> cardinality error.
    Scalarize,
    Sort {
        directions: Vec<SortDirection>,
        nulls: Vec<NullPlacement>,
    },
    TopK {
        directions: Vec<SortDirection>,
        nulls: Vec<NullPlacement>,
        limit: u64,
    },
    /// Each input row extended by its window functions' values. The inputs
    /// are the input relation's values, then the partition keys, the
    /// ordering keys and every function's arguments in order.
    Window {
        partition_keys: usize,
        directions: Vec<SortDirection>,
        nulls: Vec<NullPlacement>,
        functions: Vec<super::window::WindowFunctionContract>,
    },
    RequirementValidation {
        requirements: Vec<RequirementContract>,
    },
    Result {
        shape: StableShape,
        multiplicity: String,
        order: String,
        restoration: Option<String>,
    },
}

impl OperatorContract {
    pub const fn kind(&self) -> PhysicalOpKind {
        match self {
            Self::Unit => PhysicalOpKind::Unit,
            Self::Read => PhysicalOpKind::Read,
            Self::Project => PhysicalOpKind::Project,
            Self::Field => PhysicalOpKind::Field,
            Self::Literal => PhysicalOpKind::Literal,
            Self::Parameter => PhysicalOpKind::Parameter,
            Self::ScalarCall { .. } => PhysicalOpKind::ScalarCall,
            Self::Filter => PhysicalOpKind::Filter,
            Self::RelationalJoin { .. } => PhysicalOpKind::RelationalJoin,
            Self::KnnJoin { .. } => PhysicalOpKind::KnnJoin,
            Self::Aggregate { .. } => PhysicalOpKind::Aggregate,
            Self::Limit { .. } => PhysicalOpKind::Limit,
            Self::Scalarize => PhysicalOpKind::Scalarize,
            Self::Sort { .. } => PhysicalOpKind::Sort,
            Self::TopK { .. } => PhysicalOpKind::TopK,
            Self::Window { .. } => PhysicalOpKind::Window,
            Self::RequirementValidation { .. } => PhysicalOpKind::RequirementValidation,
            Self::Result { .. } => PhysicalOpKind::Result,
        }
    }
}
