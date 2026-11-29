// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Construction of capability contracts from bound plan facts: operator contract
//! assembly, aggregate contracts, operation NULL behaviour, evaluation domain
//! classes and value contracts for occurrences and relations.

use super::*;

#[allow(clippy::too_many_arguments)]
pub(super) fn make_contract(
    operation: OperatorContract,
    domain: EvaluationDomainClass,
    inputs: Vec<ValueContract>,
    outputs: Vec<ValueContract>,
    nulls: NullContract,
    target: ContractTarget,
    result: bool,
    limits: CapabilityLimits,
) -> Result<CapabilityContract, ContractError> {
    let (output_ordering, row_identity) = expected_output_behavior(&operation, domain);
    CapabilityContract::try_new(
        operation,
        domain,
        output_ordering,
        row_identity,
        inputs,
        outputs,
        nulls,
        target.stream,
        target.synchronization,
        if result {
            target.result_resources
        } else {
            target.intermediate_resources
        },
        limits,
    )
    .map_err(ContractError::capability)
}

pub(super) fn count_contract(
    kind: PhysicalCountKind,
    lowering: CountLowering,
) -> Result<CountContract, ContractError> {
    let count = CountContract {
        kind,
        lowering,
        result_nullable: false,
        overflow: OverflowContract::ErrorBeforeSignedInt64Wrap,
    };
    count.validate().map_err(ContractError::capability)
}

pub(super) fn average_contract(
    argument_type: ValueType,
    result_type: ValueType,
) -> Result<AverageContract, ContractError> {
    let (rounding, overflow) =
        match &argument_type.data {
            DataType::Float64 => (
                AverageRoundingContract::Float8Tolerance,
                AverageOverflowContract::PostgreSqlFloat8FiniteOverflow,
            ),
            DataType::Int32 | DataType::Int64 | DataType::Decimal { .. } | DataType::Numeric => (
                AverageRoundingContract::PostgreSqlNumericDivision,
                AverageOverflowContract::PostgreSqlArbitraryPrecisionNumeric,
            ),
            DataType::Duration {
                unit: TimeUnit::Microsecond,
            } => (
                AverageRoundingContract::PostgreSqlIntervalMicrosecondDivision,
                AverageOverflowContract::ErrorBeforeSignedMicrosecondWrap,
            ),
            _ => return Err(ContractError::missing_capability(
                ContractErrorCode::InvalidAggregate,
                "average",
                "AVG physical contracts require int4, int8, Float64, Decimal, or microsecond Duration input",
            )),
        };
    let contract = AverageContract {
        argument_type,
        result_type,
        ignores_nulls: true,
        result_nullable: true,
        rounding,
        overflow,
    };
    contract.validate().map_err(ContractError::capability)?;
    Ok(contract)
}

pub(super) fn value_aggregate_kind(function: BoundAggregateFunction) -> ValueAggregateKind {
    match function {
        BoundAggregateFunction::Sum => ValueAggregateKind::Sum,
        BoundAggregateFunction::Min => ValueAggregateKind::Min,
        BoundAggregateFunction::Max => ValueAggregateKind::Max,
        BoundAggregateFunction::Count
        | BoundAggregateFunction::Average
        | BoundAggregateFunction::CollectGeometry
        | BoundAggregateFunction::UnionGeometry => {
            unreachable!("only SUM, MIN and MAX are value aggregates")
        }
    }
}

/// SUM, MIN and MAX: NULLs ignored, nullable exact result
/// type, SUM raises before any wrap.
pub(super) fn value_aggregate_contract(
    kind: ValueAggregateKind,
    argument_type: ValueType,
    result_type: ValueType,
) -> Result<ValueAggregateContract, ContractError> {
    let contract = ValueAggregateContract {
        kind,
        argument_type,
        result_type,
        ignores_nulls: true,
        result_nullable: true,
        overflow_errors: kind == ValueAggregateKind::Sum,
    };
    contract.validate().map_err(ContractError::capability)?;
    Ok(contract)
}

pub(super) fn geometry_collect_contract(
    argument_type: ValueType,
    result_type: ValueType,
) -> Result<GeometryCollectContract, ContractError> {
    let contract = GeometryCollectContract {
        argument_type,
        result_type,
        ignores_nulls: true,
        preserves_duplicates: true,
        preserves_input_geometries: true,
        result_nullable: true,
    };
    contract.validate().map_err(ContractError::capability)?;
    Ok(contract)
}

pub(super) fn geometry_union_contract(
    argument_type: ValueType,
    result_type: ValueType,
) -> Result<GeometryUnionContract, ContractError> {
    let contract = GeometryUnionContract {
        argument_type,
        result_type,
        ignores_nulls: true,
        result_nullable: true,
    };
    contract.validate().map_err(ContractError::capability)?;
    Ok(contract)
}

pub(super) fn validate_count_lowering(
    kind: PhysicalCountKind,
    lowering: CountLowering,
) -> Result<(), ContractError> {
    count_contract(kind, lowering).map(|_| ())
}

pub(super) fn operation_nulls(operation: Operation) -> NullContract {
    match operation {
        Operation::And
        | Operation::Or
        | Operation::Not
        | Operation::IsNull
        | Operation::CaseWhen
        | Operation::Coalesce
        | Operation::InList
        | Operation::NotDistinct
        | Operation::Greatest
        | Operation::Least => NullContract::SqlThreeValued,
        Operation::NullIf => NullContract::SqlThreeValued,
        Operation::Intersects
        | Operation::Contains
        | Operation::Within
        | Operation::Covers
        | Operation::CoveredBy
        | Operation::DWithin
        | Operation::Distance
        | Operation::ToGeography
        | Operation::DistanceSphere
        | Operation::X
        | Operation::Y
        | Operation::MakeLine
        | Operation::Length
        | Operation::Perimeter
        | Operation::Intersection
        | Operation::Difference
        | Operation::Union
        | Operation::SymDifference
        | Operation::Area
        | Operation::ConvexHull
        | Operation::IsEmpty
        | Operation::Equal
        | Operation::LessThan
        | Operation::ToInt64
        | Operation::ToFloat64
        | Operation::Add
        | Operation::Subtract
        | Operation::Divide
        | Operation::Modulo
        | Operation::Multiply
        | Operation::ToNumeric
        | Operation::ToDecimal
        | Operation::GeomFromWkb
        | Operation::SubtractTimestamp
        | Operation::DateTrunc
        | Operation::ToTimestamp
        | Operation::AddDays
        | Operation::SubtractDays
        | Operation::SubtractDate
        | Operation::LessEqual
        | Operation::MakePoint
        | Operation::MakeEnvelope
        | Operation::SetSrid
        | Operation::UnaryUnion
        | Operation::CollectionExtract
        | Operation::Transform
        | Operation::GeomFromText
        | Operation::Centroid
        | Operation::Envelope
        | Operation::Boundary
        | Operation::Buffer
        | Operation::NPoints
        | Operation::Srid
        | Operation::AsBinary
        | Operation::AsEwkb
        | Operation::GeometryType
        | Operation::StGeometryType
        | Operation::AsText
        | Operation::AsEwkt
        | Operation::XMin
        | Operation::YMin
        | Operation::XMax
        | Operation::YMax
        | Operation::Touches
        | Operation::Equals
        | Operation::MakeValid
        | Operation::Floor
        | Operation::ToText
        | Operation::TextConcat
        | Operation::Replace
        | Operation::Extract
        | Operation::DatePart => NullContract::CanonicalStrict,
    }
}

pub(super) fn domain_class(domain: &EvaluationDomain) -> EvaluationDomainClass {
    match domain {
        EvaluationDomain::Scalar => EvaluationDomainClass::Scalar,
        EvaluationDomain::Rows { .. } => EvaluationDomainClass::Rows,
        EvaluationDomain::JoinPairs { .. } => EvaluationDomainClass::JoinPairs,
        EvaluationDomain::Pair { .. } => EvaluationDomainClass::Pair,
    }
}

pub(super) fn values<'a>(
    types: impl IntoIterator<Item = &'a ValueType>,
    target: ContractTarget,
) -> Vec<ValueContract> {
    types.into_iter().map(|ty| target.value(ty)).collect()
}

pub(super) fn occurrence_value(
    occurrence: OccurrenceId,
    index: &GraphIndex<'_>,
    target: ContractTarget,
) -> Result<ValueContract, ContractError> {
    index
        .expressions
        .get(&occurrence)
        .map(|expression| target.value(&expression.value_type))
        .ok_or_else(|| ContractError::dangling("occurrence", occurrence))
}

pub(super) fn occurrence_values(
    occurrences: &[OccurrenceId],
    index: &GraphIndex<'_>,
    target: ContractTarget,
) -> Result<Vec<ValueContract>, ContractError> {
    occurrences
        .iter()
        .map(|occurrence| occurrence_value(*occurrence, index, target))
        .collect()
}

pub(super) fn relation_values(
    relation: RelationId,
    index: &GraphIndex<'_>,
    target: ContractTarget,
) -> Result<Vec<ValueContract>, ContractError> {
    let relation = index
        .relations
        .get(&relation)
        .ok_or_else(|| ContractError::dangling("relation", relation))?;
    Ok(values(
        relation.fields.iter().map(|field| &field.field.value_type),
        target,
    ))
}

pub(super) fn requirement_source(
    requirement: &Requirement,
    index: &GraphIndex<'_>,
) -> Option<Source> {
    if let Some(occurrence) = requirement.occurrence {
        if let Some(source) = index
            .expressions
            .get(&occurrence)
            .and_then(|expression| expression.presentation.source.clone())
        {
            return Some(source);
        }
    }
    match requirement.subject {
        Subject::Expression { occurrence } => index
            .expressions
            .get(&occurrence)
            .and_then(|expression| expression.presentation.source.clone()),
        Subject::Relation { relation } => index
            .relations
            .get(&relation)
            .and_then(|relation| relation.presentation.source.clone()),
        Subject::Field { .. } | Subject::Pairing { .. } => None,
    }
}
