// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

pub(super) fn append_operation_contract_semantics(
    operation: &PhysicalOperation,
    contract: &crate::planning::physical::capability::CapabilityContract,
    plan: &CanonicalPlan,
    graph: &crate::planning::physical::ir::PhysicalGraph,
    out: &mut SemanticBuilder,
) -> Result<(), CAbiError> {
    let producer = |occurrence: cugeo_geometry_plan::OccurrenceId| {
        graph
            .producer_occurrence(occurrence)
            .expect("verified physical requirement operand")
    };
    use crate::planning::physical::capability::{
        AggregateContract, AverageOverflowContract, AverageRoundingContract, CountLowering,
        DeviceAllocationContract, EvaluationDomainClass, JoinNullExtensionContract, NullContract,
        OperatorContract, OutputOwnershipContract, PinnedHostContract, RowIdentityContract,
        StableErrorPhase, StableJoinKind, StableRequirementKind, StableShape,
        SynchronizationContract,
    };
    let domain = match contract.domain() {
        EvaluationDomainClass::Scalar => 1,
        EvaluationDomainClass::Rows => 2,
        EvaluationDomainClass::JoinPairs => 3,
        EvaluationDomainClass::Pair => 4,
    };
    let row_identity = match contract.row_identity() {
        RowIdentityContract::NotApplicable => (1, 0),
        RowIdentityContract::PreserveDomain => (2, 0),
        RowIdentityContract::Unit => (3, 0),
        RowIdentityContract::Source => (4, 0),
        RowIdentityContract::PreserveInput => (5, 0),
        RowIdentityContract::Join { null_extension } => (
            6,
            match null_extension {
                JoinNullExtensionContract::None => CUGEO_GEOMETRY_CUDF_NULL_EXTENSION_NONE,
                JoinNullExtensionContract::Left => CUGEO_GEOMETRY_CUDF_NULL_EXTENSION_LEFT,
                JoinNullExtensionContract::Right => CUGEO_GEOMETRY_CUDF_NULL_EXTENSION_RIGHT,
                JoinNullExtensionContract::Both => CUGEO_GEOMETRY_CUDF_NULL_EXTENSION_BOTH,
            },
        ),
        RowIdentityContract::Group => (7, 0),
        RowIdentityContract::Scalarize => (CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_SCALARIZE, 0),
    };
    let nulls = match contract.nulls() {
        NullContract::CanonicalStrict => 1,
        NullContract::SqlThreeValued => 2,
        NullContract::FilterKeepsTrue => 3,
        NullContract::GroupNullsTogether => 4,
        NullContract::PreservesValidity => 5,
        NullContract::NotApplicable => 6,
        NullContract::ScalarizeEmptyToNull => CUGEO_GEOMETRY_CUDF_NULL_SCALARIZE_EMPTY_TO_NULL,
        NullContract::KnnSkipsNullAndEmpty => CUGEO_GEOMETRY_CUDF_NULL_KNN_SKIPS_NULL_EMPTY,
        NullContract::KnnRanksNullAndEmptyLast => {
            CUGEO_GEOMETRY_CUDF_NULL_KNN_RANKS_NULL_EMPTY_LAST
        }
    };
    let resources = contract.resources();
    let mut args = [0; 8];
    args[0] = domain;
    args[1] = u64::from(ordering_code(contract.output_ordering()));
    args[2] = row_identity.0;
    args[3] = row_identity.1;
    args[4] = nulls;
    args[5] = match contract.synchronization() {
        SynchronizationContract::StreamOrdered => 1,
        SynchronizationContract::CallerWaitsForCompletion => 2,
    };
    args[6] = (match resources.device {
        DeviceAllocationContract::ExplicitQueryResource => 1,
        DeviceAllocationContract::QuerySpatialEnvelope => 2,
        DeviceAllocationContract::NoDeviceAllocations => 3,
    }) | ((match resources.pinned_host {
        PinnedHostContract::ProcessDeclaredEnvelope => 1,
        PinnedHostContract::NoPinnedHostAllocations => 2,
    }) << 8)
        | ((match resources.output {
            OutputOwnershipContract::CallerRetainsUntilStreamCompletion => 1,
            OutputOwnershipContract::StageLocalUntilStreamCompletion => 2,
        }) << 16);
    args[7] = ((contract.inputs().len() as u64) << 32) | contract.outputs().len() as u64;
    out.push(
        CUGEO_GEOMETRY_CUDF_RECORD_CAPABILITY,
        physical_op_code(operation),
        args,
        &[],
        &[],
    );
    for (kind, values) in [
        (CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT, contract.inputs()),
        (CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT, contract.outputs()),
    ] {
        for (ordinal, value) in values.iter().enumerate() {
            let metadata = logical_type_metadata(value.value_type())?;
            let mut value_args = [0; 8];
            value_args[0] = ordinal as u64;
            value_args[1] = u64::from(metadata.logical_type);
            value_args[2] = u64::from(value.value_type().nullable);
            value_args[3] = match value.residency() {
                Residency::Host => CUGEO_GEOMETRY_CUDF_RESIDENCY_HOST as u64,
                Residency::Device => CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA as u64,
            };
            value_args[4] = u64::from(layout_code(value.layout()));
            value_args[5] = u64::from(metadata.decimal_precision as u32);
            value_args[6] = u64::from(metadata.decimal_scale as u32);
            value_args[7] = u64::from(metadata.time_unit)
                | (u64::from(metadata.timestamp_adjusted_to_utc) << 32);
            let type_digest = digest_lower_hex(metadata.type_digest);
            out.push(kind, 2, value_args, &type_digest, &[]);
            if let Some((mask, srid, flags)) = geometry_facts(value.value_type()) {
                let record = out.records.last_mut().expect("value record");
                record.geometry_family_mask = mask;
                record.geometry_srid = srid;
                record.geometry_flags = flags;
            }
        }
    }
    match contract.operation() {
        OperatorContract::Read => {
            let PhysicalOperation::Read { relation } = operation else {
                return Err(CAbiError::new(
                    CugeoGeometryCudfStatusCode::ProgramMismatch,
                    "Read operation contract",
                ));
            };
            append_read_binding(*relation, plan, out)?;
        }
        OperatorContract::RelationalJoin { join } => {
            let tag = match join {
                StableJoinKind::Inner => CUGEO_GEOMETRY_CUDF_JOIN_INNER,
                StableJoinKind::Left => CUGEO_GEOMETRY_CUDF_JOIN_LEFT,
                StableJoinKind::Right => CUGEO_GEOMETRY_CUDF_JOIN_RIGHT,
                StableJoinKind::Full => CUGEO_GEOMETRY_CUDF_JOIN_FULL,
                StableJoinKind::Semi => CUGEO_GEOMETRY_CUDF_JOIN_SEMI,
                StableJoinKind::Anti => CUGEO_GEOMETRY_CUDF_JOIN_ANTI,
            };
            let mut join_args = [0; 8];
            join_args[0] = row_identity.1;
            out.push(
                CUGEO_GEOMETRY_CUDF_RECORD_RELATIONAL_JOIN,
                tag,
                join_args,
                &[],
                &[],
            );
        }
        OperatorContract::KnnJoin {
            selection,
            distance,
            stable_target_row_ties,
            preserves_target_duplicates,
        } => {
            let PhysicalOperation::KnnJoin {
                selection: operation_selection,
                distance: operation_distance,
                ..
            } = operation
            else {
                return Err(CAbiError::new(
                    CugeoGeometryCudfStatusCode::ProgramMismatch,
                    "KNN operation contract",
                ));
            };
            if selection != operation_selection || distance != operation_distance {
                return Err(CAbiError::new(
                    CugeoGeometryCudfStatusCode::ProgramMismatch,
                    "KNN operation contract",
                ));
            }
            let distance = match distance {
                cugeo_geometry_plan::KnnDistanceMode::Planar => {
                    CUGEO_GEOMETRY_CUDF_KNN_DISTANCE_PLANAR
                }
                cugeo_geometry_plan::KnnDistanceMode::Spheroid => {
                    return Err(CAbiError::new(
                        CugeoGeometryCudfStatusCode::ProgramMismatch,
                        "KNN distance mode",
                    ));
                }
            };
            let mut knn_args = [0; 8];
            match selection {
                cugeo_geometry_plan::KnnSelection::FixedK(k) => knn_args[0] = *k as u64,
                cugeo_geometry_plan::KnnSelection::AllMinimum { max_distance } => {
                    knn_args[5] = u64::from(CUGEO_GEOMETRY_CUDF_KNN_ALL_MINIMUM);
                    if let Some(bits) = max_distance {
                        knn_args[6] = 1;
                        knn_args[7] = *bits;
                    }
                }
            }
            knn_args[1] = u64::from(CUGEO_GEOMETRY_CUDF_JOIN_INNER);
            knn_args[2] = CUGEO_GEOMETRY_CUDF_NULL_EXTENSION_NONE;
            knn_args[3] = u64::from(*stable_target_row_ties);
            knn_args[4] = u64::from(*preserves_target_duplicates);
            out.push(
                CUGEO_GEOMETRY_CUDF_RECORD_KNN_JOIN,
                distance,
                knn_args,
                &[],
                &[],
            );
        }
        OperatorContract::Aggregate { aggregates } => {
            for (ordinal, aggregate) in aggregates.iter().enumerate() {
                match aggregate {
                    AggregateContract::Count { contract: count } => {
                        let mut count_args = [0; 8];
                        count_args[0] = ordinal as u64;
                        count_args[1] = match count.kind {
                            crate::planning::physical::ir::PhysicalCountKind::CountRows => 1,
                            crate::planning::physical::ir::PhysicalCountKind::CountValid => 2,
                        };
                        count_args[2] = match count.lowering {
                            CountLowering::Direct => 1,
                            CountLowering::SignedInt64SumOfOnes => 2,
                        };
                        count_args[3] = u64::from(count.result_nullable);
                        count_args[4] = 1;
                        out.push(CUGEO_GEOMETRY_CUDF_RECORD_COUNT, 1, count_args, &[], &[]);
                    }
                    AggregateContract::Average { contract: average } => {
                        let mut average_args = [0; 8];
                        average_args[0] = ordinal as u64;
                        average_args[1] =
                            u64::from(program_logical_type(&average.argument_type.data));
                        average_args[2] =
                            u64::from(program_logical_type(&average.result_type.data));
                        average_args[3] = match average.rounding {
                            AverageRoundingContract::PostgreSqlNumericDivision => {
                                CUGEO_GEOMETRY_CUDF_AVERAGE_POSTGRES_NUMERIC_DIVISION
                            }
                            AverageRoundingContract::PostgreSqlIntervalMicrosecondDivision => {
                                CUGEO_GEOMETRY_CUDF_AVERAGE_POSTGRES_INTERVAL_MICROSECOND_DIVISION
                            }
                            AverageRoundingContract::Float8Tolerance => {
                                CUGEO_GEOMETRY_CUDF_AVERAGE_TOLERANCE_FLOAT8
                            }
                            AverageRoundingContract::Float8Ordered => {
                                CUGEO_GEOMETRY_CUDF_AVERAGE_ORDERED_FLOAT8
                            }
                        };
                        average_args[4] = match average.overflow {
                            AverageOverflowContract::PostgreSqlArbitraryPrecisionNumeric => {
                                CUGEO_GEOMETRY_CUDF_AVERAGE_POSTGRES_ARBITRARY_PRECISION
                            }
                            AverageOverflowContract::ErrorBeforeSignedMicrosecondWrap => {
                                CUGEO_GEOMETRY_CUDF_AVERAGE_ERROR_BEFORE_MICROSECOND_WRAP
                            }
                            AverageOverflowContract::PostgreSqlFloat8FiniteOverflow => {
                                CUGEO_GEOMETRY_CUDF_AVERAGE_POSTGRES_FLOAT8_FINITE_OVERFLOW
                            }
                        };
                        average_args[5] = u64::from(average.ignores_nulls);
                        average_args[6] = u64::from(average.result_nullable);
                        let argument_digest = value_type_digest(&average.argument_type)?;
                        let result_digest = value_type_digest(&average.result_type)?;
                        let argument_hex = digest_lower_hex(argument_digest);
                        let result_hex = digest_lower_hex(result_digest);
                        out.push(
                            CUGEO_GEOMETRY_CUDF_RECORD_AVERAGE,
                            1,
                            average_args,
                            &argument_hex,
                            &result_hex,
                        );
                    }
                    AggregateContract::CollectGeometry { contract: collect } => {
                        let mut collect_args = [0; 8];
                        collect_args[0] = ordinal as u64;
                        collect_args[1] =
                            u64::from(program_logical_type(&collect.argument_type.data));
                        collect_args[2] =
                            u64::from(program_logical_type(&collect.result_type.data));
                        collect_args[3] = u64::from(collect.ignores_nulls);
                        collect_args[4] = u64::from(collect.preserves_duplicates);
                        collect_args[5] = u64::from(collect.preserves_input_geometries);
                        collect_args[6] = u64::from(collect.result_nullable);
                        let argument_digest = value_type_digest(&collect.argument_type)?;
                        let result_digest = value_type_digest(&collect.result_type)?;
                        let argument_hex = digest_lower_hex(argument_digest);
                        let result_hex = digest_lower_hex(result_digest);
                        out.push(
                            CUGEO_GEOMETRY_CUDF_RECORD_COLLECT_GEOMETRY,
                            1,
                            collect_args,
                            &argument_hex,
                            &result_hex,
                        );
                    }
                    AggregateContract::UnionGeometry { contract: union } => {
                        let mut union_args = [0; 8];
                        union_args[0] = ordinal as u64;
                        union_args[1] = u64::from(program_logical_type(&union.argument_type.data));
                        union_args[2] = u64::from(program_logical_type(&union.result_type.data));
                        union_args[3] = u64::from(union.ignores_nulls);
                        union_args[4] = u64::from(union.result_nullable);
                        let argument_hex =
                            digest_lower_hex(value_type_digest(&union.argument_type)?);
                        let result_hex = digest_lower_hex(value_type_digest(&union.result_type)?);
                        out.push(
                            CUGEO_GEOMETRY_CUDF_RECORD_UNION_GEOMETRY,
                            1,
                            union_args,
                            &argument_hex,
                            &result_hex,
                        );
                    }
                    AggregateContract::Value { contract: value } => {
                        let mut value_args = [0; 8];
                        value_args[0] = ordinal as u64;
                        value_args[1] = u64::from(program_logical_type(&value.argument_type.data));
                        value_args[2] = u64::from(program_logical_type(&value.result_type.data));
                        value_args[3] = if value.overflow_errors {
                            CUGEO_GEOMETRY_CUDF_OVERFLOW_ERROR_BEFORE_I64_WRAP
                        } else {
                            0
                        };
                        value_args[4] = u64::from(value.ignores_nulls);
                        value_args[5] = u64::from(value.result_nullable);
                        let argument_hex =
                            digest_lower_hex(value_type_digest(&value.argument_type)?);
                        let result_hex = digest_lower_hex(value_type_digest(&value.result_type)?);
                        out.push(
                            CUGEO_GEOMETRY_CUDF_RECORD_AGGREGATE_VALUE,
                            value_aggregate_code(value.kind),
                            value_args,
                            &argument_hex,
                            &result_hex,
                        );
                    }
                }
            }
        }
        OperatorContract::Sort { .. } | OperatorContract::TopK { .. } => {}
        OperatorContract::Window { functions, .. } => append_window_records(functions, out),
        OperatorContract::RequirementValidation { requirements } => {
            let PhysicalOperation::ValidateRequirements { requirements: ids } = operation else {
                return Err(CAbiError::new(
                    CugeoGeometryCudfStatusCode::ProgramMismatch,
                    "requirement operation",
                ));
            };
            if requirements.len() != ids.len() {
                return Err(CAbiError::new(
                    CugeoGeometryCudfStatusCode::ProgramMismatch,
                    "requirement contract count",
                ));
            }
            for (contract, id) in requirements.iter().zip(ids) {
                let requirement = plan
                    .requirements()
                    .iter()
                    .find(|r| r.id == *id)
                    .ok_or_else(|| {
                        CAbiError::new(
                            CugeoGeometryCudfStatusCode::ProgramMismatch,
                            "canonical requirement",
                        )
                    })?;
                let (tag, property, side) = match contract.kind() {
                    StableRequirementKind::CompatibleCrs => (1, &[][..], 0),
                    StableRequirementKind::Interpretation { property } => {
                        (2, property.as_bytes(), 0)
                    }
                    StableRequirementKind::ProfileEvaluation => (3, &[][..], 0),
                    StableRequirementKind::EqualLength => (4, &[][..], 0),
                    StableRequirementKind::LengthOne { side } => (
                        5,
                        &[][..],
                        match side {
                            crate::planning::physical::capability::StableSide::Left => {
                                CUGEO_GEOMETRY_CUDF_SIDE_LEFT
                            }
                            crate::planning::physical::capability::StableSide::Right => {
                                CUGEO_GEOMETRY_CUDF_SIDE_RIGHT
                            }
                        },
                    ),
                };
                let mut req_args = [0; 8];
                req_args[0] = u64::from(id.0);
                req_args[1] = side;
                req_args[2] = 0;
                req_args[3] = match contract.guard() { crate::planning::physical::capability::RequirementGuardContract::Always => 1, crate::planning::physical::capability::RequirementGuardContract::OperandsNonNull => 2 };
                req_args[4] = match contract.error_phase() {
                    StableErrorPhase::DescriptorBinding => 1,
                    StableErrorPhase::OperationBody => 2,
                };
                req_args[5] = requirement.dependencies.len() as u64;
                req_args[6] = u64::from(requirement.occurrence.is_some());
                req_args[7] = requirement
                    .occurrence
                    .map_or(0, |occurrence| u64::from(producer(occurrence).0));
                out.push(
                    CUGEO_GEOMETRY_CUDF_RECORD_REQUIREMENT,
                    tag,
                    req_args,
                    property,
                    contract.profile_digest().to_string().as_bytes(),
                );
                let (subject_tag, subject_id, subject_text) =
                    requirement_subject_parts(&requirement.subject);
                let subject_id = if subject_tag == 2 {
                    u64::from(producer(cugeo_geometry_plan::OccurrenceId(subject_id as u32)).0)
                } else {
                    subject_id
                };
                let mut subject_args = [0; 8];
                subject_args[0] = u64::from(subject_tag);
                subject_args[1] = subject_id;
                out.push(
                    CUGEO_GEOMETRY_CUDF_RECORD_REQUIREMENT_OPERAND,
                    2,
                    subject_args,
                    subject_text,
                    &[],
                );
                append_evaluation_domain(&requirement.domain, out);
                if let cugeo_geometry_plan::Guard::OperandsNonNull { operands } = &requirement.guard
                {
                    for (ordinal, operand) in operands.iter().enumerate() {
                        let mut operand_args = [0; 8];
                        operand_args[0] = ordinal as u64;
                        operand_args[1] = u64::from(producer(*operand).0);
                        out.push(
                            CUGEO_GEOMETRY_CUDF_RECORD_REQUIREMENT_OPERAND,
                            1,
                            operand_args,
                            &[],
                            &[],
                        );
                    }
                }
                for (ordinal, dependency) in requirement.dependencies.iter().enumerate() {
                    let mut dependency_args = [0; 8];
                    dependency_args[0] = ordinal as u64;
                    let (dependency_tag, text0, text1, id) = dependency_parts(dependency);
                    dependency_args[1] = id;
                    out.push(
                        CUGEO_GEOMETRY_CUDF_RECORD_REQUIREMENT_OPERAND,
                        dependency_tag,
                        dependency_args,
                        text0,
                        text1,
                    );
                }
            }
        }
        OperatorContract::Result {
            shape,
            multiplicity,
            order,
            restoration,
        } => {
            let mut result_args = [0; 8];
            result_args[0] = match shape {
                StableShape::Scalar => CUGEO_GEOMETRY_CUDF_SHAPE_SCALAR as u64,
                StableShape::Vector => CUGEO_GEOMETRY_CUDF_SHAPE_VECTOR as u64,
                StableShape::Relation => CUGEO_GEOMETRY_CUDF_SHAPE_RELATION as u64,
            };
            result_args[1] = u64::from(restoration.is_some());
            out.push(
                CUGEO_GEOMETRY_CUDF_RECORD_RESULT,
                1,
                result_args,
                multiplicity.as_bytes(),
                order.as_bytes(),
            );
            if let Some(restoration) = restoration {
                out.push(
                    CUGEO_GEOMETRY_CUDF_RECORD_RESULT,
                    2,
                    [0; 8],
                    restoration.as_bytes(),
                    &[],
                );
            }
            if let PhysicalOperation::Result {
                root: cugeo_geometry_plan::BoundRoot::Evaluate { domain, nulls, .. },
            } = operation
            {
                append_evaluation_domain(domain, out);
                out.push(
                    CUGEO_GEOMETRY_CUDF_RECORD_NULL_CONVERSION,
                    match nulls {
                        cugeo_geometry_plan::NullConversion::Preserve => {
                            CUGEO_GEOMETRY_CUDF_NULL_CONVERSION_PRESERVE
                        }
                        cugeo_geometry_plan::NullConversion::False => {
                            CUGEO_GEOMETRY_CUDF_NULL_CONVERSION_FALSE
                        }
                    },
                    [0; 8],
                    &[],
                    &[],
                );
            }
        }
        _ => {}
    }
    Ok(())
}

fn requirement_subject_parts(
    subject: &cugeo_geometry_plan::evidence::Subject,
) -> (u32, u64, &[u8]) {
    use cugeo_geometry_plan::evidence::Subject;
    match subject {
        Subject::Field { field } => (1, u64::from(field.0), &[]),
        Subject::Expression { occurrence } => (2, u64::from(occurrence.0), &[]),
        Subject::Relation { relation } => (3, u64::from(relation.0), &[]),
        Subject::Pairing { name } => (4, 0, name.as_bytes()),
    }
}

fn physical_op_code(operation: &PhysicalOperation) -> u32 {
    match operation {
        PhysicalOperation::Unit { .. } => CUGEO_GEOMETRY_CUDF_OP_UNIT,
        PhysicalOperation::Read { .. } => CUGEO_GEOMETRY_CUDF_OP_READ,
        PhysicalOperation::Project { .. } => CUGEO_GEOMETRY_CUDF_OP_PROJECT,
        PhysicalOperation::Field { .. } => CUGEO_GEOMETRY_CUDF_OP_FIELD,
        PhysicalOperation::Literal { .. } => CUGEO_GEOMETRY_CUDF_OP_LITERAL,
        PhysicalOperation::Parameter { .. } => CUGEO_GEOMETRY_CUDF_OP_PARAMETER,
        PhysicalOperation::ScalarCall { .. } => CUGEO_GEOMETRY_CUDF_OP_SCALAR_CALL,
        PhysicalOperation::Filter { .. } => CUGEO_GEOMETRY_CUDF_OP_FILTER,
        PhysicalOperation::RelationalJoin { .. } => CUGEO_GEOMETRY_CUDF_OP_RELATIONAL_JOIN,
        PhysicalOperation::KnnJoin { .. } => CUGEO_GEOMETRY_CUDF_OP_KNN_JOIN,
        PhysicalOperation::Aggregate { .. } => CUGEO_GEOMETRY_CUDF_OP_AGGREGATE,
        PhysicalOperation::Limit { .. } => CUGEO_GEOMETRY_CUDF_OP_LIMIT,
        PhysicalOperation::Scalarize { .. } => CUGEO_GEOMETRY_CUDF_OP_SCALARIZE,
        PhysicalOperation::Sort { .. } => CUGEO_GEOMETRY_CUDF_OP_SORT,
        PhysicalOperation::TopK { .. } => CUGEO_GEOMETRY_CUDF_OP_TOP_K,
        PhysicalOperation::Window { .. } => CUGEO_GEOMETRY_CUDF_OP_WINDOW,
        PhysicalOperation::ValidateRequirements { .. } => {
            CUGEO_GEOMETRY_CUDF_OP_REQUIREMENT_VALIDATION
        }
        PhysicalOperation::Result { .. } => CUGEO_GEOMETRY_CUDF_OP_RESULT,
    }
}

fn dependency_parts(
    dependency: &cugeo_geometry_plan::evidence::Dependency,
) -> (u32, &[u8], &[u8], u64) {
    use cugeo_geometry_plan::evidence::Dependency;
    match dependency {
        Dependency::Input { name } => (101, name.as_bytes(), &[], 0),
        Dependency::Field { field } => (102, &[], &[], u64::from(field.0)),
        Dependency::Interpretation { field, property } => {
            (103, property.as_bytes(), &[], u64::from(field.0))
        }
        Dependency::Pairing { name } => (104, name.as_bytes(), &[], 0),
        Dependency::Parameter { name } => (105, name.as_bytes(), &[], 0),
        Dependency::Host { token } => (106, token.as_bytes(), &[], 0),
    }
}

/// `CUGEO_GEOMETRY_CUDF_AGGREGATE_{SUM,MIN,MAX}`: the reference auxiliary and the
/// AGGREGATE_VALUE record tag.
const fn value_aggregate_code(
    kind: crate::planning::physical::capability::ValueAggregateKind,
) -> u32 {
    use crate::planning::physical::capability::ValueAggregateKind;
    match kind {
        ValueAggregateKind::Sum => CUGEO_GEOMETRY_CUDF_AGGREGATE_SUM,
        ValueAggregateKind::Min => CUGEO_GEOMETRY_CUDF_AGGREGATE_MIN,
        ValueAggregateKind::Max => CUGEO_GEOMETRY_CUDF_AGGREGATE_MAX,
    }
}

pub(super) fn program_logical_type(data: &DataType) -> u32 {
    match data {
        DataType::Boolean => CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN,
        DataType::Int32 => CUGEO_GEOMETRY_CUDF_TYPE_INT32,
        DataType::Int64 => CUGEO_GEOMETRY_CUDF_TYPE_INT64,
        DataType::Float64 => CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64,
        DataType::Text { .. } => CUGEO_GEOMETRY_CUDF_TYPE_TEXT,
        DataType::Geometry(_) => CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY,
        DataType::Geography(_) => CUGEO_GEOMETRY_CUDF_TYPE_GEOGRAPHY,
        DataType::Opaque { .. } => CUGEO_GEOMETRY_CUDF_TYPE_OPAQUE,
        DataType::Binary => CUGEO_GEOMETRY_CUDF_TYPE_BINARY,
        DataType::Decimal { .. } => CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL,
        DataType::Numeric => CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC,
        DataType::Timestamp { .. } => CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP,
        DataType::Duration { .. } => CUGEO_GEOMETRY_CUDF_TYPE_DURATION,
        DataType::Date => CUGEO_GEOMETRY_CUDF_TYPE_DATE,
    }
}

pub(super) fn layout_code(layout: ColumnarLayout) -> u32 {
    match layout {
        ColumnarLayout::Canonical => CUGEO_GEOMETRY_CUDF_LAYOUT_CANONICAL,
        ColumnarLayout::FixedWidth => CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH,
        ColumnarLayout::Utf8Text => CUGEO_GEOMETRY_CUDF_LAYOUT_UTF8_TEXT,
        ColumnarLayout::GeometrySidecar => CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR,
        ColumnarLayout::PairRows => CUGEO_GEOMETRY_CUDF_LAYOUT_PAIR_ROWS,
        ColumnarLayout::GeometryWkb => CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_WKB,
        ColumnarLayout::GeometryGeoArrow(_) => CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW,
        ColumnarLayout::GeometryGeoArrowOrWkb(_) => {
            CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW_OR_WKB
        }
    }
}

/// The `cugeo_geometry_cudf_program_field.geometry_type` of `layout`: the declared GeoArrow
/// type's ISO code, 0 when the export decides and on every other layout.
pub(super) fn geoarrow_type_code(layout: ColumnarLayout) -> u32 {
    match layout {
        ColumnarLayout::GeometryGeoArrow(geometry_type) => {
            geometry_type.map_or(0, |geometry_type| geometry_type.iso_code())
        }
        ColumnarLayout::GeometryGeoArrowOrWkb(geometry_type) => geometry_type.iso_code(),
        _ => 0,
    }
}

/// The `cugeo_geometry_cudf_program_field` `(srid, srid_source)` of a field of
/// `value_type` at `layout`: on the layouts that publish no per-row SRID (ISO
/// WKB and GeoArrow), the SRID their metadata names
/// ([`result_geometry_srid`](crate::planning::physical::contract::result_geometry_srid)),
/// declared or resolved from rows; EWKB carries a known uniform label and
/// otherwise retains its per-row identities with metadata SRID 0. That metadata
/// leaves unknown-CRS EWKB Result ingress to decode the records' SRIDs.
/// `ProgramMismatch` when an SRID-free layout's CRS cannot name an SRID.
pub(super) fn field_srid(
    layout: ColumnarLayout,
    value_type: &ValueType,
) -> Result<(i32, u32), CAbiError> {
    use crate::planning::physical::contract::ResultSrid;
    if !matches!(
        layout,
        ColumnarLayout::GeometryWkb
            | ColumnarLayout::GeometryGeoArrow(_)
            | ColumnarLayout::GeometryGeoArrowOrWkb(_)
            | ColumnarLayout::GeometrySidecar
    ) {
        return Ok((0, CUGEO_GEOMETRY_CUDF_SRID_DECLARED));
    }
    let (DataType::Geometry(geometry) | DataType::Geography(geometry)) = &value_type.data else {
        return Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::TypeMismatch,
            "program field SRID",
        ));
    };
    match crate::planning::physical::contract::result_geometry_srid(geometry) {
        Some(ResultSrid::Declared(srid)) => Ok((srid, CUGEO_GEOMETRY_CUDF_SRID_DECLARED)),
        _ if layout == ColumnarLayout::GeometrySidecar => {
            Ok((0, CUGEO_GEOMETRY_CUDF_SRID_DECLARED))
        }
        Some(ResultSrid::FromRows) => Ok((0, CUGEO_GEOMETRY_CUDF_SRID_FROM_ROWS)),
        None => Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::ProgramMismatch,
            "program field SRID",
        )),
    }
}

pub(super) fn ordering_code(ordering: OrderingContract) -> u32 {
    match ordering {
        OrderingContract::Unspecified => CUGEO_GEOMETRY_CUDF_ORDER_UNSPECIFIED,
        OrderingContract::PreserveInput => CUGEO_GEOMETRY_CUDF_ORDER_PRESERVE_INPUT,
        OrderingContract::CanonicalPairOrder => CUGEO_GEOMETRY_CUDF_ORDER_CANONICAL_PAIRS,
        OrderingContract::GroupKeyOrder => CUGEO_GEOMETRY_CUDF_ORDER_GROUP_KEYS,
        OrderingContract::ExplicitKeys => CUGEO_GEOMETRY_CUDF_ORDER_EXPLICIT_KEYS,
    }
}

pub(super) fn boundary_domain(domain: &BoundaryDomain) -> (u32, u64, u64, u64) {
    match domain {
        BoundaryDomain::Scalar { .. } => (CUGEO_GEOMETRY_CUDF_BOUNDARY_SCALAR, 0, 0, 0),
        BoundaryDomain::RelationRows { relation, .. } => (
            CUGEO_GEOMETRY_CUDF_BOUNDARY_RELATION_ROWS,
            u64::from(relation.0),
            0,
            0,
        ),
        BoundaryDomain::JoinPairs {
            join, left, right, ..
        } => (
            CUGEO_GEOMETRY_CUDF_BOUNDARY_JOIN_PAIRS,
            u64::from(join.0),
            u64::from(left.0),
            u64::from(right.0),
        ),
    }
}

pub(super) fn scalar_logical_type(data: &DataType) -> Result<u32, CAbiError> {
    match data {
        DataType::Boolean => Ok(CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN),
        DataType::Int32 => Ok(CUGEO_GEOMETRY_CUDF_TYPE_INT32),
        DataType::Int64 => Ok(CUGEO_GEOMETRY_CUDF_TYPE_INT64),
        DataType::Float64 => Ok(CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64),
        DataType::Text { .. } => Ok(CUGEO_GEOMETRY_CUDF_TYPE_TEXT),
        _ => Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::TypeMismatch,
            "executable scalar type",
        )),
    }
}

pub(super) fn literal_logical_type(data: &DataType) -> Result<u32, CAbiError> {
    match data {
        DataType::Geometry(_) => Ok(CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY),
        DataType::Geography(_) => Ok(CUGEO_GEOMETRY_CUDF_TYPE_GEOGRAPHY),
        DataType::Decimal { .. } => Ok(CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL),
        DataType::Timestamp { .. } => Ok(CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP),
        DataType::Duration { .. } => Ok(CUGEO_GEOMETRY_CUDF_TYPE_DURATION),
        DataType::Date => Ok(CUGEO_GEOMETRY_CUDF_TYPE_DATE),
        // Only NULL: no bound literal carries bytea bytes.
        DataType::Binary => Ok(CUGEO_GEOMETRY_CUDF_TYPE_BINARY),
        _ => scalar_logical_type(data),
    }
}
