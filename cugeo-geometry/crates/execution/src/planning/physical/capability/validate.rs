// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

pub(super) fn validate_operator(
    operation: &OperatorContract,
    domain: EvaluationDomainClass,
    inputs: &[ValueContract],
    outputs: &[ValueContract],
    nulls: NullContract,
    limits: CapabilityLimits,
) -> Result<(), CapabilityError> {
    match operation {
        OperatorContract::Unit => {
            if domain != EvaluationDomainClass::Rows || !inputs.is_empty() {
                return Err(CapabilityError::invalid(
                    "unit",
                    "Unit requires a row domain and has no physical value inputs",
                ));
            }
        }
        OperatorContract::Read => {
            if domain != EvaluationDomainClass::Rows || !inputs.is_empty() {
                return Err(CapabilityError::invalid(
                    "read",
                    "read requires a row domain and has no physical value inputs",
                ));
            }
        }
        OperatorContract::Project if domain != EvaluationDomainClass::Rows => {
            return Err(CapabilityError::invalid(
                "project",
                "row domain is required",
            ));
        }
        OperatorContract::Field => {
            if inputs.len() != 1 || outputs.len() != 1 || inputs[0] != outputs[0] {
                return Err(CapabilityError::invalid(
                    "field occurrence",
                    "field evaluation requires one exactly preserved input and output",
                ));
            }
        }
        OperatorContract::Literal | OperatorContract::Parameter => {
            if !inputs.is_empty() || outputs.len() != 1 {
                return Err(CapabilityError::invalid(
                    "scalar leaf",
                    "literal and parameter occurrences require no inputs and one exact output",
                ));
            }
        }
        OperatorContract::ScalarCall {
            operation,
            overload,
            null_literal_operands,
        } => {
            validate_text("scalar overload", overload, limits.string_bytes)?;
            let operation = operation.operation();
            if operation.is_spatial()
                && !matches!(
                    domain,
                    EvaluationDomainClass::Rows
                        | EvaluationDomainClass::Pair
                        | EvaluationDomainClass::JoinPairs
                )
            {
                return Err(CapabilityError::invalid(
                    "spatial scalar",
                    "spatial calls require a row, pair, or join-pair domain",
                ));
            }
            let arity = operation.accepts_arity(inputs.len());
            if !arity || outputs.len() != 1 {
                return Err(CapabilityError::invalid(
                    "scalar call",
                    "physical inputs must equal canonical arity and exactly one output is required",
                ));
            }
            if operation.is_spatial() && nulls != NullContract::CanonicalStrict {
                return Err(CapabilityError::invalid(
                    "spatial scalar",
                    "spatial scalar predicates require canonical strict NULL behavior",
                ));
            }
            let geometry_selection = matches!(
                (operation, overload.as_str()),
                (Operation::CaseWhen, "searched_geometry")
                    | (Operation::Coalesce, "coalesce_geometry")
            );
            if geometry_selection {
                let signature = null_literal_operands
                    .as_deref()
                    .and_then(|null| geometry_selection_type(operation, inputs, null, nulls));
                if signature.as_ref() != Some(&outputs[0].value_type) {
                    return Err(CapabilityError::invalid(
                        "geometry selection",
                        "a geometry CASE or COALESCE requires its canonical operand facts, types and NULL contract",
                    ));
                }
            } else if null_literal_operands.is_some() {
                return Err(CapabilityError::invalid(
                    "scalar call",
                    "operand NULL-literal facts require a geometry CASE or COALESCE",
                ));
            } else {
                validate_scalar_contract(operation, overload, inputs, outputs, nulls)?;
            }
        }
        OperatorContract::RelationalJoin { .. } if domain != EvaluationDomainClass::JoinPairs => {
            return Err(CapabilityError::invalid(
                "relational join",
                "JoinPairs domain is required",
            ));
        }
        OperatorContract::KnnJoin {
            selection,
            distance,
            stable_target_row_ties,
            preserves_target_duplicates,
        } => {
            if domain != EvaluationDomainClass::JoinPairs
                || !selection.is_valid()
                || (matches!(
                    selection,
                    cugeo_geometry_plan::KnnSelection::AllMinimum { .. }
                ) && nulls != NullContract::KnnSkipsNullAndEmpty)
                || *distance != KnnDistanceMode::Planar
                || !stable_target_row_ties
                || !preserves_target_duplicates
                || !matches!(
                    nulls,
                    NullContract::KnnSkipsNullAndEmpty | NullContract::KnnRanksNullAndEmptyLast
                )
                || inputs.len() != outputs.len().saturating_add(2)
                || inputs[..outputs.len()] != outputs[..]
            {
                return Err(CapabilityError::invalid(
                    "KNN Join",
                    "per-left fixed-k planar selection must preserve row values, duplicates, stable target-row ties, and skip or rank last NULL/empty operands",
                ));
            }
            // Planar distance pairs any two families; the target index
            // holds what the stage observes at run time.
            let planar = |value: &DataType| matches!(value, DataType::Geometry(geometry) if geometry.axes.contains(&Axes::XY));
            if !planar(&inputs[inputs.len() - 2].value_type.data)
                || !planar(&inputs[inputs.len() - 1].value_type.data)
            {
                return Err(CapabilityError::invalid(
                    "KNN Join",
                    "the admitted profile requires planar XY query and target geometries",
                ));
            }
        }
        OperatorContract::Aggregate { aggregates } => {
            if domain != EvaluationDomainClass::Rows || nulls != NullContract::GroupNullsTogether {
                return Err(CapabilityError::invalid(
                    "aggregate",
                    "row domain and grouping NULL behavior are required",
                ));
            }
            for aggregate in aggregates {
                aggregate.validate()?;
            }
            let count_outputs = outputs
                .iter()
                .filter(|value| {
                    matches!(&value.value_type.data, DataType::Int64) && !value.value_type.nullable
                })
                .count();
            if count_outputs < aggregates.iter().filter(|value| value.is_count()).count() {
                return Err(CapabilityError::invalid(
                    "aggregate",
                    "each count requires a non-null Int64 output",
                ));
            }
            let average_outputs = outputs
                .iter()
                .filter(|output| {
                    aggregates.iter().any(|aggregate| match aggregate {
                        AggregateContract::Average { contract } => {
                            output.value_type == contract.result_type
                        }
                        AggregateContract::Count { .. }
                        | AggregateContract::CollectGeometry { .. }
                        | AggregateContract::UnionGeometry { .. }
                        | AggregateContract::Value { .. } => false,
                    })
                })
                .count();
            if average_outputs < aggregates.iter().filter(|value| value.is_average()).count() {
                return Err(CapabilityError::invalid(
                    "aggregate",
                    "each average requires its exact declared PostgreSQL result type",
                ));
            }
            let collect_outputs = outputs
                .iter()
                .filter(|output| {
                    aggregates.iter().any(|aggregate| match aggregate {
                        AggregateContract::CollectGeometry { contract } => {
                            output.value_type == contract.result_type
                        }
                        AggregateContract::Count { .. }
                        | AggregateContract::Average { .. }
                        | AggregateContract::UnionGeometry { .. }
                        | AggregateContract::Value { .. } => false,
                    })
                })
                .count();
            if collect_outputs
                < aggregates
                    .iter()
                    .filter(|value| value.is_geometry_collect())
                    .count()
            {
                return Err(CapabilityError::invalid(
                    "aggregate",
                    "each geometry collection requires its exact declared Geometry result type",
                ));
            }
            let union_outputs = outputs
                .iter()
                .filter(|output| {
                    aggregates.iter().any(|aggregate| match aggregate {
                        AggregateContract::UnionGeometry { contract } => {
                            output.value_type == contract.result_type
                        }
                        AggregateContract::Count { .. }
                        | AggregateContract::Average { .. }
                        | AggregateContract::CollectGeometry { .. }
                        | AggregateContract::Value { .. } => false,
                    })
                })
                .count();
            if union_outputs
                < aggregates
                    .iter()
                    .filter(|value| value.is_geometry_union())
                    .count()
            {
                return Err(CapabilityError::invalid(
                    "aggregate",
                    "each geometry union requires its exact declared Geometry result type",
                ));
            }
            let value_outputs = outputs
                .iter()
                .filter(|output| {
                    aggregates.iter().any(|aggregate| match aggregate {
                        AggregateContract::Value { contract } => {
                            output.value_type == contract.result_type
                        }
                        _ => false,
                    })
                })
                .count();
            if value_outputs < aggregates.iter().filter(|value| value.is_value()).count() {
                return Err(CapabilityError::invalid(
                    "aggregate",
                    "each SUM, MIN or MAX requires its exact declared result type",
                ));
            }
        }
        OperatorContract::Limit { .. } => {
            if domain != EvaluationDomainClass::Rows
                || inputs != outputs
                || nulls != NullContract::PreservesValidity
            {
                return Err(CapabilityError::invalid(
                    "Limit",
                    "Limit requires exactly preserved row values",
                ));
            }
        }
        OperatorContract::Scalarize => {
            if domain != EvaluationDomainClass::Rows
                || inputs.len() != 1
                || outputs.len() != 1
                || inputs[0].value_type.data != outputs[0].value_type.data
                || inputs[0].residency != outputs[0].residency
                || inputs[0].layout != outputs[0].layout
                || !outputs[0].value_type.nullable
                || nulls != NullContract::ScalarizeEmptyToNull
            {
                return Err(CapabilityError::invalid(
                    "Scalarize",
                    "Scalarize requires one type-preserving nullable output with empty-to-NULL and multiple-row error semantics",
                ));
            }
        }
        OperatorContract::Sort {
            directions,
            nulls: placements,
        } => {
            if domain != EvaluationDomainClass::Rows
                || directions.is_empty()
                || directions.len() != placements.len()
                || inputs.len() < directions.len()
                || outputs.is_empty()
                || nulls != NullContract::PreservesValidity
            {
                return Err(CapabilityError::invalid(
                    "Sort",
                    "Sort requires ordered row semantics with one physical value per key",
                ));
            }
        }
        OperatorContract::TopK {
            directions,
            nulls: placements,
            ..
        } => {
            if domain != EvaluationDomainClass::Rows
                || directions.is_empty()
                || directions.len() != placements.len()
                || inputs.len() < directions.len()
                || outputs.is_empty()
                || nulls != NullContract::PreservesValidity
            {
                return Err(CapabilityError::invalid(
                    "TopK",
                    "TopK requires ordered row semantics with one physical value per key",
                ));
            }
        }
        OperatorContract::Window {
            partition_keys,
            directions,
            nulls: placements,
            functions,
        } => {
            for function in functions {
                function.validate()?;
            }
            let arguments: usize = functions.iter().map(|f| f.arguments.len()).sum();
            let carried = inputs
                .len()
                .checked_sub(partition_keys + directions.len() + arguments);
            let valid = domain == EvaluationDomainClass::Rows
                && !functions.is_empty()
                && directions.len() == placements.len()
                && nulls == NullContract::PreservesValidity
                && carried.is_some_and(|carried| {
                    outputs.len() == carried + functions.len()
                        && inputs[..carried] == outputs[..carried]
                        && outputs[carried..]
                            .iter()
                            .zip(functions)
                            .all(|(output, function)| output.value_type == function.result)
                });
            if !valid {
                return Err(CapabilityError::invalid(
                    "Window",
                    "Window preserves its input values and appends one value of each function's exact result type",
                ));
            }
        }
        OperatorContract::Filter => {
            if domain != EvaluationDomainClass::Rows
                || nulls != NullContract::FilterKeepsTrue
                || inputs.is_empty()
                || !matches!(
                    &inputs
                        .last()
                        .expect("nonempty checked above")
                        .value_type
                        .data,
                    DataType::Boolean
                )
            {
                return Err(CapabilityError::invalid(
                    "filter",
                    "row domain, Boolean condition, and retain-only-TRUE semantics are required",
                ));
            }
        }
        OperatorContract::RequirementValidation { requirements } => {
            if requirements.is_empty() {
                return Err(CapabilityError::invalid(
                    "requirement validation",
                    "a bounded nonempty exact requirement contract is required",
                ));
            }
            if requirements.len() > limits.values_per_signature {
                return Err(CapabilityError::limit(
                    "requirement validation",
                    "requirement count exceeds signature limit",
                ));
            }
            for requirement in requirements {
                requirement.validate_under(limits)?;
            }
        }
        OperatorContract::Result {
            shape,
            multiplicity,
            order,
            restoration,
        } => {
            validate_text("result multiplicity", multiplicity, limits.string_bytes)?;
            validate_text("result order", order, limits.string_bytes)?;
            if let Some(restoration) = restoration {
                validate_text("result restoration", restoration, limits.string_bytes)?;
            }
            let result_text = multiplicity
                .len()
                .checked_add(order.len())
                .and_then(|bytes| bytes.checked_add(restoration.as_ref().map_or(0, String::len)))
                .ok_or_else(|| CapabilityError::limit("result", "text size overflow"))?;
            if result_text > limits.string_bytes {
                return Err(CapabilityError::limit(
                    "result",
                    "complete result contract text exceeds limit",
                ));
            }
            let compatible_domain = match shape {
                StableShape::Scalar => domain == EvaluationDomainClass::Scalar,
                StableShape::Vector => domain != EvaluationDomainClass::Scalar,
                StableShape::Relation => domain == EvaluationDomainClass::Rows,
            };
            if !compatible_domain {
                return Err(CapabilityError::invalid(
                    "result",
                    "result shape is incompatible with its evaluation domain",
                ));
            }
        }
        _ => {}
    }
    Ok(())
}

/// The result type of a geometry CASE or COALESCE: the CASE geometry rule
/// ([`cugeo_geometry_plan::functions::case_geometry_type`]) folded over the selected
/// operands (CASE: the arms after its Boolean condition) in order, `null`
/// marking each input that is a NULL literal. A CASE is nullable when an arm
/// is, a COALESCE when every operand is. `None` when the facts or types do
/// not fit.
fn geometry_selection_type(
    operation: Operation,
    inputs: &[ValueContract],
    null: &[bool],
    nulls: NullContract,
) -> Option<ValueType> {
    let case = operation == Operation::CaseWhen;
    if null.len() != inputs.len()
        || nulls != NullContract::SqlThreeValued
        || (case && inputs[0].value_type.data != DataType::Boolean)
    {
        return None;
    }
    let first = usize::from(case);
    let mut selected: Option<(cugeo_geometry_plan::GeometryType, bool)> = None;
    for (input, &is_null) in inputs[first..].iter().zip(&null[first..]) {
        let DataType::Geometry(geometry) = &input.value_type.data else {
            return None;
        };
        if is_null && !input.value_type.nullable {
            return None;
        }
        selected = Some(match selected {
            None => (geometry.clone(), is_null),
            Some((result, result_null)) => (
                cugeo_geometry_plan::functions::case_geometry_type(
                    &result,
                    result_null,
                    geometry,
                    is_null,
                )
                .ok()?,
                result_null && is_null,
            ),
        });
    }
    let operands = inputs[first..]
        .iter()
        .map(|input| input.value_type.nullable);
    Some(ValueType {
        data: DataType::Geometry(selected?.0),
        nullable: if case {
            operands.clone().any(|nullable| nullable)
        } else {
            operands.clone().all(|nullable| nullable)
        },
    })
}

pub(super) fn validate_scalar_contract(
    operation: Operation,
    overload: &str,
    inputs: &[ValueContract],
    outputs: &[ValueContract],
    nulls: NullContract,
) -> Result<(), CapabilityError> {
    let output = &outputs[0].value_type;
    let strict = nulls == NullContract::CanonicalStrict;
    let exact = match operation {
        Operation::GeomFromWkb if inputs.len() == 2 => {
            let label = match &output.data {
                DataType::Geometry(geometry) => {
                    match super::super::contract::result_geometry_srid(geometry) {
                        Some(super::super::contract::ResultSrid::Declared(label)) => Some(label),
                        _ => None,
                    }
                }
                _ => None,
            };
            let types: Vec<_> = inputs.iter().map(|input| &input.value_type).collect();
            strict && label.is_some_and(|label| matches!(
                cugeo_geometry_plan::functions::wkb_decode_signature(&types, Some(&cugeo_geometry_plan::Literal::Int32(label))),
                Ok((bound, ty)) if bound == overload && ty == *output
            ))
        }
        _ if cugeo_geometry_plan::functions::binds(operation) => {
            let types: Vec<_> = inputs.iter().map(|input| &input.value_type).collect();
            let null_contract = if matches!(operation, Operation::Greatest | Operation::Least) {
                nulls == NullContract::SqlThreeValued
            } else {
                strict
            };
            null_contract
                && matches!(
                    cugeo_geometry_plan::functions::typed_signature(operation, &types),
                    Some(Ok((bound, ty))) if bound == overload && ty == *output
                )
        }
        Operation::Intersection => {
            let expected_output = inputs.first().and_then(|input| {
                let DataType::Geometry(mut geometry) = input.value_type.data.clone() else {
                    return None;
                };
                geometry.families = cugeo_geometry_plan::Family::all();
                geometry.axes = [Axes::XY].into();
                geometry.may_be_empty = true;
                Some(ValueType {
                    data: DataType::Geometry(geometry),
                    nullable: inputs.iter().any(|value| value.value_type.nullable),
                })
            });
            overload == "geometry_geometry"
                && strict
                && inputs.iter().all(|value| {
                    matches!(
                        &value.value_type.data,
                        DataType::Geometry(geometry) if geometry.axes.contains(&Axes::XY)
                    )
                })
                && expected_output.as_ref() == Some(output)
        }
        Operation::IsEmpty => {
            overload == "geometry"
                && strict
                && matches!(inputs[0].value_type.data, DataType::Geometry(_))
                && *output == ValueType::boolean(inputs[0].value_type.nullable)
        }
        Operation::Area => {
            overload == "geometry"
                && strict
                && matches!(
                    &inputs[0].value_type.data,
                    DataType::Geometry(geometry) if geometry.axes.contains(&Axes::XY)
                )
                && *output == ValueType::float64(inputs[0].value_type.nullable)
        }
        Operation::ConvexHull => {
            let expected_output = inputs.first().and_then(|input| {
                let DataType::Geometry(mut geometry) = input.value_type.data.clone() else {
                    return None;
                };
                geometry.families = cugeo_geometry_plan::Family::all();
                geometry.axes = [Axes::XY].into();
                geometry.may_be_empty = true;
                Some(ValueType {
                    data: DataType::Geometry(geometry),
                    nullable: input.value_type.nullable,
                })
            });
            overload == "planar_geometry"
                && strict
                && inputs.first().is_some_and(|value| {
                    matches!(
                        &value.value_type.data,
                        DataType::Geometry(geometry) if geometry.axes.contains(&Axes::XY)
                    )
                })
                && expected_output.as_ref() == Some(output)
        }
        Operation::Distance => {
            let types = inputs
                .iter()
                .map(|value| &value.value_type)
                .collect::<Vec<_>>();
            strict
                && cugeo_geometry_plan::functions::distance_signature(&types).is_ok_and(
                    |(expected, value_type)| overload == expected && *output == value_type,
                )
        }
        Operation::ToGeography => {
            overload == "geometry"
                && strict
                && inputs.len() == 1
                && cugeo_geometry_plan::functions::geography_cast_type(&inputs[0].value_type)
                    .is_ok_and(|value_type| *output == value_type)
        }
        Operation::X | Operation::Y => {
            overload == "point_geometry"
                && strict
                && inputs
                    .first()
                    .is_some_and(|value| matches!(value.value_type.data, DataType::Geometry(_)))
                && *output == ValueType::float64(true)
        }
        Operation::DateTrunc => {
            overload == "text_timestamp"
                && strict
                && inputs[0].value_type == ValueType::text(false)
                && matches!(
                    inputs[1].value_type.data,
                    DataType::Timestamp {
                        unit: TimeUnit::Millisecond | TimeUnit::Microsecond
                    }
                )
                && *output
                    == ValueType::timestamp(TimeUnit::Microsecond, inputs[1].value_type.nullable)
        }
        // Calendar arithmetic over days: Date widened to microseconds,
        // Date +/- Int32 days, and Date - Date as Int32 days.
        Operation::ToTimestamp => {
            overload == "date"
                && strict
                && inputs.len() == 1
                && inputs[0].value_type.data == DataType::Date
                && *output
                    == ValueType::timestamp(TimeUnit::Microsecond, inputs[0].value_type.nullable)
        }
        Operation::AddDays | Operation::SubtractDays => {
            overload == "date_int32"
                && strict
                && inputs.len() == 2
                && inputs[0].value_type.data == DataType::Date
                && inputs[1].value_type.data == DataType::Int32
                && *output == ValueType::date(inputs.iter().any(|value| value.value_type.nullable))
        }
        Operation::SubtractDate => {
            overload == "date_date"
                && strict
                && inputs.len() == 2
                && inputs
                    .iter()
                    .all(|value| value.value_type.data == DataType::Date)
                && *output == ValueType::int32(inputs.iter().any(|value| value.value_type.nullable))
        }
        Operation::MakeLine => {
            let expected_output = inputs.first().and_then(|input| {
                let DataType::Geometry(mut geometry) = input.value_type.data.clone() else {
                    return None;
                };
                geometry.families = [cugeo_geometry_plan::Family::LineString].into();
                geometry.axes = [Axes::XY].into();
                Some(ValueType {
                    data: DataType::Geometry(geometry),
                    nullable: inputs.iter().any(|value| value.value_type.nullable),
                })
            });
            overload == "point_point"
                && strict
                && inputs.iter().all(|value| {
                    matches!(
                        &value.value_type.data,
                        DataType::Geometry(geometry)
                            if geometry.axes.contains(&cugeo_geometry_plan::Axes::XY)
                    )
                })
                && expected_output.as_ref() == Some(output)
        }
        Operation::Length | Operation::Perimeter => {
            overload == "geometry"
                && strict
                && inputs.first().is_some_and(|value| {
                    matches!(
                        &value.value_type.data,
                        DataType::Geometry(geometry)
                            if geometry.axes.contains(&cugeo_geometry_plan::Axes::XY)
                    )
                })
                && *output == ValueType::float64(inputs[0].value_type.nullable)
        }
        Operation::Add
        | Operation::Subtract
        | Operation::Multiply
        | Operation::Divide
        | Operation::Modulo
        | Operation::ToDecimal
            if super::exact_contract::is_exact_overload(overload) =>
        {
            strict
                && super::exact_contract::exact_scalar_contract(operation, overload, inputs, output)
        }
        Operation::Modulo | Operation::ToDecimal => false,
        Operation::ToNumeric => {
            strict
                && match inputs.first().map(|value| &value.value_type.data) {
                    Some(DataType::Int32 | DataType::Int64) => overload == "integer_to_numeric",
                    Some(DataType::Decimal { .. }) => overload == "decimal_to_numeric",
                    _ => false,
                }
                && *output == ValueType::numeric(inputs[0].value_type.nullable)
        }
        Operation::Divide => {
            matches!(
                overload,
                "float64_nonzero_literal" | "float64_nullif_zero" | "float64_checked"
            ) && strict
                && inputs
                    .iter()
                    .all(|value| value.value_type.data == DataType::Float64)
                && *output
                    == ValueType::float64(inputs.iter().any(|value| value.value_type.nullable))
        }
        Operation::NullIf => {
            overload == "float64_equality"
                && nulls == NullContract::SqlThreeValued
                && inputs
                    .iter()
                    .all(|value| value.value_type.data == DataType::Float64)
                && *output == ValueType::float64(true)
        }
        // Ordered comparisons over the catalog signatures: the stage FILTER
        // and PROJECT execute every family (native program_validation_calls.cpp).
        Operation::LessThan | Operation::LessEqual => {
            matches!(
                overload,
                "int64" | "float64" | "decimal" | "numeric" | "date" | "timestamp" | "duration"
            ) && strict
                && inputs.len() == 2
                && comparison_operands(overload, inputs)
                && *output
                    == ValueType::boolean(inputs.iter().any(|value| value.value_type.nullable))
        }
        Operation::Equal
            if matches!(overload, "decimal" | "numeric" | "timestamp" | "duration") =>
        {
            strict
                && inputs.len() == 2
                && comparison_operands(overload, inputs)
                && *output
                    == ValueType::boolean(inputs.iter().any(|value| value.value_type.nullable))
        }
        // NULL-safe equality: the operands of one core:equal overload, a
        // non-null Boolean result.
        Operation::NotDistinct => {
            nulls == NullContract::SqlThreeValued
                && inputs.len() == 2
                && (comparison_operands(overload, inputs)
                    || (overload == "boolean"
                        && inputs
                            .iter()
                            .all(|value| value.value_type.data == DataType::Boolean)))
                && *output == ValueType::boolean(false)
        }
        Operation::InList => {
            nulls == NullContract::SqlThreeValued
                && inputs.len() >= 2
                && comparison_operands(overload, inputs)
                && *output
                    == ValueType::boolean(inputs.iter().any(|value| value.value_type.nullable))
        }
        Operation::Add | Operation::Subtract | Operation::Multiply => {
            overload == "float64"
                && strict
                && inputs
                    .iter()
                    .all(|value| value.value_type.data == DataType::Float64)
                && *output
                    == ValueType::float64(inputs.iter().any(|value| value.value_type.nullable))
        }
        Operation::CaseWhen => {
            let types_match = inputs[0].value_type.data == DataType::Boolean
                && inputs[1..]
                    .iter()
                    .all(|value| value.value_type.data == DataType::Float64);
            (overload == "searched_float64"
                && nulls == NullContract::SqlThreeValued
                && types_match
                && *output
                    == ValueType::float64(
                        inputs[1].value_type.nullable || inputs[2].value_type.nullable,
                    ))
                || (overload == "searched_float64_guarded_nonnull"
                    && nulls == NullContract::SqlThreeValued
                    && types_match
                    && !inputs[0].value_type.nullable
                    && !inputs[1].value_type.nullable
                    && inputs[2].value_type.nullable
                    && *output == ValueType::float64(false))
                || (overload == "searched_value"
                    && nulls == NullContract::SqlThreeValued
                    && inputs[0].value_type.data == DataType::Boolean
                    && cugeo_geometry_plan::catalog::case_value_type(&output.data)
                    && inputs[1..]
                        .iter()
                        .all(|value| value.value_type.data == output.data)
                    && output.nullable
                        == (inputs[1].value_type.nullable || inputs[2].value_type.nullable))
        }
        Operation::Coalesce => {
            nulls == NullContract::SqlThreeValued
                && inputs.len() >= 2
                && match overload {
                    "coalesce_float64" => output.data == DataType::Float64,
                    "coalesce_value" => cugeo_geometry_plan::catalog::case_value_type(&output.data),
                    _ => false,
                }
                && inputs
                    .iter()
                    .all(|value| value.value_type.data == output.data)
                && output.nullable == inputs.iter().all(|value| value.value_type.nullable)
        }
        Operation::Transform => {
            use cugeo_geometry_plan::{Crs, Literal, PropertyState, PropertyValue};
            let target = if inputs[1].value_type.nullable {
                Some(Literal::Null)
            } else if let DataType::Geometry(geometry) = &output.data {
                geometry.properties.iter().find_map(|property| {
                    if property.id != "spatial:crs" {
                        return None;
                    }
                    match &property.value {
                        PropertyState::Absent => Some(Literal::Int32(0)),
                        PropertyState::Uniform(Some(PropertyValue::Crs(Crs::Opaque {
                            producer,
                            identity,
                        }))) if producer == "postgis:srid" => identity
                            .parse::<i32>()
                            .ok()
                            .filter(|srid| srid.to_string() == *identity)
                            .map(Literal::Int32),
                        _ => None,
                    }
                })
            } else {
                None
            };
            let types: Vec<_> = inputs.iter().map(|input| &input.value_type).collect();
            strict
                && target.is_some_and(|target| {
                    matches!(
                        cugeo_geometry_plan::functions::transform_signature(&types, &target),
                        Ok((bound, ty)) if bound == overload && ty == *output
                    )
                })
        }
        Operation::SetSrid => {
            let label = match &output.data {
                DataType::Geometry(geometry) => {
                    match super::super::contract::result_geometry_srid(geometry) {
                        Some(super::super::contract::ResultSrid::Declared(srid)) => Some(srid),
                        _ => None,
                    }
                }
                _ => None,
            };
            let types: Vec<_> = inputs.iter().map(|input| &input.value_type).collect();
            strict && label.is_some_and(|label| matches!(
                cugeo_geometry_plan::functions::set_srid_signature(&types, &cugeo_geometry_plan::Literal::Int32(label)),
                Ok((bound, ty)) if bound == overload && ty == *output
            ))
        }
        Operation::MakePoint | Operation::MakeEnvelope | Operation::GeomFromText => {
            let nullable = inputs.iter().any(|value| value.value_type.nullable);
            let signature = match operation {
                Operation::MakePoint => {
                    overload == "float64_float64"
                        && inputs
                            .iter()
                            .all(|value| value.value_type.data == DataType::Float64)
                        && *output
                            == ValueType::geometry([cugeo_geometry_plan::Family::Point], nullable)
                }
                Operation::MakeEnvelope => {
                    overload == "float64_float64_float64_float64"
                        && inputs
                            .iter()
                            .all(|value| value.value_type.data == DataType::Float64)
                        && *output
                            == ValueType::geometry([cugeo_geometry_plan::Family::Polygon], nullable)
                }
                Operation::GeomFromText => {
                    overload == "text_literal_wkt"
                        && matches!(inputs[0].value_type.data, DataType::Text { .. })
                        && output.nullable == nullable
                        && matches!(&output.data, DataType::Geometry(geometry) if geometry.axes == [Axes::XY].into())
                }
                _ => unreachable!("geometry constructor arm"),
            };
            if !strict || !signature {
                return Err(CapabilityError::invalid(
                    "geometry constructor",
                    "constructor overload and input/output types must match canonical meaning",
                ));
            }
            if operation == Operation::GeomFromText {
                return Err(CapabilityError::missing(
                    "geometry constructor",
                    "this constructor has no physical implementation",
                ));
            }
            true
        }
        _ => true,
    };
    if exact {
        Ok(())
    } else {
        Err(CapabilityError::invalid(
            "scalar contract",
            "scalar operations require exact overload, input/output types, and NULL contract",
        ))
    }
}

/// Every comparison operand is of the family `overload` names (decimal
/// scales and timestamp/duration units may differ: the comparison is exact;
/// `numeric` relates Decimal and Numeric values).
fn comparison_operands(overload: &str, inputs: &[ValueContract]) -> bool {
    inputs.iter().all(|value| {
        matches!(
            (overload, &value.value_type.data),
            ("int32", DataType::Int32)
                | ("int64", DataType::Int64)
                | ("float64", DataType::Float64)
                | (
                    "text_binary",
                    DataType::Text {
                        comparison: cugeo_geometry_plan::TextComparison::Binary,
                        ..
                    }
                )
                | ("decimal", DataType::Decimal { .. })
                | ("numeric", DataType::Decimal { .. } | DataType::Numeric)
                | ("date", DataType::Date)
                | ("timestamp", DataType::Timestamp { .. })
                | ("duration", DataType::Duration { .. })
        )
    })
}

pub(super) fn validate_component(
    subject: &str,
    value: &str,
    maximum: usize,
) -> Result<(), CapabilityError> {
    validate_text(subject, value, maximum)?;
    if !value
        .bytes()
        .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-' | b':'))
    {
        return Err(CapabilityError::new(
            CapabilityErrorCode::InvalidText,
            PlanningFailureKind::Internal,
            subject,
            "identifier contains a character outside [A-Za-z0-9._:-]",
        ));
    }
    Ok(())
}

pub(super) fn validate_text(
    subject: &str,
    value: &str,
    maximum: usize,
) -> Result<(), CapabilityError> {
    if value.is_empty() || value.chars().any(char::is_control) {
        return Err(CapabilityError::new(
            CapabilityErrorCode::InvalidText,
            PlanningFailureKind::Internal,
            subject,
            "text must be nonempty, bounded, and contain no control characters",
        ));
    }
    if value.len() > maximum {
        return Err(CapabilityError::limit(
            subject,
            "text exceeds configured limit",
        ));
    }
    Ok(())
}

pub(super) fn validate_digest(subject: &str, digest: &str) -> Result<(), CapabilityError> {
    if digest.len() != 64
        || !digest
            .bytes()
            .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase())
    {
        return Err(CapabilityError::new(
            CapabilityErrorCode::InvalidDigest,
            PlanningFailureKind::Internal,
            subject,
            "SHA-256 must contain exactly 64 lowercase hexadecimal digits",
        ));
    }
    Ok(())
}

pub(super) fn validate_map(
    subject: &str,
    values: &BTreeMap<String, String>,
    limits: CapabilityLimits,
) -> Result<(), CapabilityError> {
    let mut total = 0usize;
    for (key, value) in values {
        validate_component(subject, key, limits.string_bytes)?;
        validate_text(subject, value, limits.string_bytes)?;
        total = total
            .checked_add(key.len())
            .and_then(|n| n.checked_add(value.len()))
            .ok_or_else(|| CapabilityError::limit(subject, "text size overflow"))?;
        if total > limits.string_bytes {
            return Err(CapabilityError::limit(subject, "total text exceeds limit"));
        }
    }
    Ok(())
}
