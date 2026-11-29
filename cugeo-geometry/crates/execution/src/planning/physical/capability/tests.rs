// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

#[test]
fn geometry_case_contracts_admit_canonical_arms_and_reject_forgery() {
    let point = ValueType::geometry([cugeo_geometry_plan::Family::Point], false);
    let polygon = ValueType::geometry([cugeo_geometry_plan::Family::Polygon], true);
    let output = ValueType::geometry(
        [
            cugeo_geometry_plan::Family::Point,
            cugeo_geometry_plan::Family::Polygon,
        ],
        true,
    );
    let inputs = vec![
        device_value(ValueType::boolean(true)),
        device_value(point.clone()),
        device_value(polygon),
    ];
    let construct = |inputs: Vec<ValueContract>,
                     output: ValueType,
                     overload: &str,
                     nulls,
                     facts: Option<[bool; 2]>| {
        CapabilityContract::try_new(
            OperatorContract::ScalarCall {
                operation: OperationId::new(Operation::CaseWhen),
                overload: overload.into(),
                null_literal_operands: facts
                    .map(|[then_null, else_null]| vec![false, then_null, else_null]),
            },
            EvaluationDomainClass::Rows,
            OrderingContract::PreserveInput,
            RowIdentityContract::PreserveDomain,
            inputs,
            vec![device_value(output)],
            nulls,
            StreamContract::CallerProvidedNonBlocking,
            SynchronizationContract::StreamOrdered,
            ResourceContract {
                device: DeviceAllocationContract::NoDeviceAllocations,
                pinned_host: PinnedHostContract::NoPinnedHostAllocations,
                failure: AllocationFailureContract::TypedBeforeOvercommit,
                output: OutputOwnershipContract::StageLocalUntilStreamCompletion,
            },
            limits(),
        )
    };
    let check = |inputs, output, facts| {
        construct(
            inputs,
            output,
            "searched_geometry",
            NullContract::SqlThreeValued,
            facts,
        )
    };
    // Mixed families in both orders, a NULL ELSE arm, and two NULL arms.
    assert!(check(inputs.clone(), output.clone(), Some([false, false])).is_ok());
    let mut reversed = inputs.clone();
    reversed.swap(1, 2);
    assert!(check(reversed, output.clone(), Some([false, false])).is_ok());
    let mut null_output = point.clone();
    null_output.nullable = true;
    assert!(check(inputs.clone(), null_output.clone(), Some([false, true])).is_ok());
    let both_null = vec![
        inputs[0].clone(),
        device_value(null_output.clone()),
        device_value(null_output.clone()),
    ];
    assert!(check(both_null, null_output.clone(), Some([true, true])).is_ok());
    let mut other_srid = inputs.clone();
    let DataType::Geometry(geometry) = &mut other_srid[2].value_type.data else {
        unreachable!()
    };
    let crs = geometry
        .properties
        .iter_mut()
        .find(|property| property.id == "spatial:crs")
        .unwrap();
    crs.value = cugeo_geometry_plan::PropertyState::Uniform(Some(
        cugeo_geometry_plan::PropertyValue::Crs(cugeo_geometry_plan::Crs::Opaque {
            producer: "postgis:srid".into(),
            identity: "3857".into(),
        }),
    ));
    for error in [
        check(other_srid, output.clone(), Some([false, false])),
        construct(
            inputs.clone(),
            output.clone(),
            "forged",
            NullContract::SqlThreeValued,
            Some([false, false]),
        ),
        construct(
            inputs.clone(),
            output.clone(),
            "searched_geometry",
            NullContract::CanonicalStrict,
            Some([false, false]),
        ),
        check(inputs.clone(), output.clone(), None),
        check(inputs.clone(), output.clone(), Some([true, false])),
        check(inputs[..2].to_vec(), output.clone(), Some([false, false])),
        check(
            inputs.clone(),
            ValueType::float64(true),
            Some([false, false]),
        ),
        check(inputs.clone(), point, Some([false, false])),
        check(inputs.clone(), null_output, Some([false, false])),
    ] {
        assert_eq!(error.unwrap_err().kind(), PlanningFailureKind::Internal);
    }
    let mut wrong_condition = inputs.clone();
    wrong_condition[0] = device_value(ValueType::int64(false));
    assert_eq!(
        check(wrong_condition, output.clone(), Some([false, false]))
            .unwrap_err()
            .kind(),
        PlanningFailureKind::Internal
    );
    let mut wrong_arm = inputs.clone();
    wrong_arm[1] = device_value(ValueType::int64(false));
    assert_eq!(
        check(wrong_arm, output.clone(), Some([false, false]))
            .unwrap_err()
            .kind(),
        PlanningFailureKind::Internal
    );
    let mut wrong_nullability = output.clone();
    wrong_nullability.nullable = false;
    assert_eq!(
        check(inputs.clone(), wrong_nullability, Some([false, false]))
            .unwrap_err()
            .kind(),
        PlanningFailureKind::Internal
    );
    let mut wrong_crs = inputs.clone();
    let DataType::Geometry(geometry) = &mut wrong_crs[1].value_type.data else {
        unreachable!()
    };
    geometry
        .properties
        .retain(|property| property.id != "spatial:crs");
    assert_eq!(
        check(wrong_crs, output, Some([false, false]))
            .unwrap_err()
            .kind(),
        PlanningFailureKind::Internal
    );
    for (overload, value) in [
        ("searched_float64", ValueType::float64(true)),
        ("searched_value", ValueType::int64(true)),
    ] {
        let inputs = [
            device_value(ValueType::boolean(true)),
            device_value(value.clone()),
            device_value(value.clone()),
        ];
        assert!(validate_scalar_contract(
            Operation::CaseWhen,
            overload,
            &inputs,
            &[device_value(value.clone())],
            NullContract::SqlThreeValued
        )
        .is_ok());
        assert_eq!(
            validate_scalar_contract(
                Operation::CaseWhen,
                overload,
                &inputs,
                &[device_value(value)],
                NullContract::CanonicalStrict
            )
            .unwrap_err()
            .kind(),
            PlanningFailureKind::Internal
        );
    }
}

#[test]
fn coalesce_contracts_admit_canonical_operands_and_reject_forgery() {
    let construct = |inputs: Vec<ValueContract>,
                     output: ValueType,
                     overload: &str,
                     nulls,
                     facts: Option<Vec<bool>>| {
        CapabilityContract::try_new(
            OperatorContract::ScalarCall {
                operation: OperationId::new(Operation::Coalesce),
                overload: overload.into(),
                null_literal_operands: facts,
            },
            EvaluationDomainClass::Rows,
            OrderingContract::PreserveInput,
            RowIdentityContract::PreserveDomain,
            inputs,
            vec![device_value(output)],
            nulls,
            StreamContract::CallerProvidedNonBlocking,
            SynchronizationContract::StreamOrdered,
            ResourceContract {
                device: DeviceAllocationContract::NoDeviceAllocations,
                pinned_host: PinnedHostContract::NoPinnedHostAllocations,
                failure: AllocationFailureContract::TypedBeforeOvercommit,
                output: OutputOwnershipContract::StageLocalUntilStreamCompletion,
            },
            limits(),
        )
    };
    let values = |value: ValueType, width: usize| vec![device_value(value); width];
    let three = NullContract::SqlThreeValued;
    // Any width of one value type; NULL only where every operand is.
    for width in [2, 128, 1000] {
        assert!(construct(
            values(ValueType::int64(true), width),
            ValueType::int64(true),
            "coalesce_value",
            three,
            None
        )
        .is_ok());
    }
    let mut last_required = values(ValueType::int64(true), 128);
    last_required[127] = device_value(ValueType::int64(false));
    assert!(construct(
        last_required.clone(),
        ValueType::int64(false),
        "coalesce_value",
        three,
        None
    )
    .is_ok());
    assert!(construct(
        values(ValueType::float64(true), 3),
        ValueType::float64(true),
        "coalesce_float64",
        three,
        None
    )
    .is_ok());
    let point = ValueType::geometry([cugeo_geometry_plan::Family::Point], true);
    let polygon = ValueType::geometry([cugeo_geometry_plan::Family::Polygon], false);
    let mixed = ValueType::geometry(
        [
            cugeo_geometry_plan::Family::Point,
            cugeo_geometry_plan::Family::Polygon,
        ],
        false,
    );
    let geometry = vec![device_value(point.clone()), device_value(polygon)];
    assert!(construct(
        geometry.clone(),
        mixed.clone(),
        "coalesce_geometry",
        three,
        Some(vec![false, false])
    )
    .is_ok());
    // A NULL literal operand contributes no family.
    assert!(construct(
        vec![device_value(point.clone()), device_value(point.clone())],
        point.clone(),
        "coalesce_geometry",
        three,
        Some(vec![false, true])
    )
    .is_ok());
    for error in [
        construct(
            last_required.clone(),
            ValueType::int64(true),
            "coalesce_value",
            three,
            None,
        ),
        construct(
            values(ValueType::int64(true), 1),
            ValueType::int64(true),
            "coalesce_value",
            three,
            None,
        ),
        construct(
            vec![
                device_value(ValueType::int64(true)),
                device_value(ValueType::int32(true)),
            ],
            ValueType::int64(true),
            "coalesce_value",
            three,
            None,
        ),
        construct(
            values(ValueType::float64(true), 2),
            ValueType::float64(true),
            "coalesce_value",
            three,
            None,
        ),
        construct(
            values(ValueType::int64(true), 2),
            ValueType::int64(true),
            "coalesce_value",
            NullContract::CanonicalStrict,
            None,
        ),
        construct(
            values(ValueType::int64(true), 2),
            ValueType::int64(true),
            "coalesce_value",
            three,
            Some(vec![false, false]),
        ),
        construct(
            geometry.clone(),
            mixed.clone(),
            "coalesce_geometry",
            three,
            None,
        ),
        construct(
            geometry.clone(),
            mixed.clone(),
            "coalesce_geometry",
            three,
            Some(vec![false]),
        ),
        construct(
            geometry.clone(),
            point.clone(),
            "coalesce_geometry",
            three,
            Some(vec![false, false]),
        ),
        construct(
            geometry.clone(),
            ValueType::geometry(
                [
                    cugeo_geometry_plan::Family::Point,
                    cugeo_geometry_plan::Family::Polygon,
                ],
                true,
            ),
            "coalesce_geometry",
            three,
            Some(vec![false, false]),
        ),
        construct(
            geometry.clone(),
            mixed,
            "coalesce_geometry",
            three,
            Some(vec![false, true]),
        ),
        // A NULL literal is nullable.
        construct(
            geometry,
            ValueType::geometry([cugeo_geometry_plan::Family::Point], false),
            "coalesce_geometry",
            three,
            Some(vec![false, true]),
        ),
    ] {
        assert_eq!(error.unwrap_err().kind(), PlanningFailureKind::Internal);
    }
}

#[test]
fn transform_contract_rejects_forged_result_overload_and_nulls() {
    use cugeo_geometry_plan::{functions::transform_signature, Family, Literal};
    let input = ValueType::geometry([Family::Point], false);
    for target_nullable in [false, true] {
        let target = ValueType::int32(target_nullable);
        let literal = if target_nullable {
            Literal::Null
        } else {
            Literal::Int32(3857)
        };
        let (overload, output) = transform_signature(&[&input, &target], &literal).unwrap();
        let inputs = [device_value(input.clone()), device_value(target)];
        let check = |result, detail, nulls| {
            validate_scalar_contract(
                Operation::Transform,
                detail,
                &inputs,
                &[device_value(result)],
                nulls,
            )
        };
        check(output.clone(), overload, NullContract::CanonicalStrict).unwrap();
        for change in [
            "output CRS",
            "family",
            "nullable",
            "overload",
            "null contract",
        ] {
            let mut result = output.clone();
            let mut detail = overload;
            let mut nulls = NullContract::CanonicalStrict;
            match change {
                "output CRS" => {
                    let DataType::Geometry(geometry) = &mut result.data else {
                        unreachable!()
                    };
                    let crs = geometry
                        .properties
                        .iter_mut()
                        .find(|p| p.id == "spatial:crs")
                        .unwrap();
                    crs.value = if target_nullable {
                        cugeo_geometry_plan::PropertyState::Uniform(Some(
                            cugeo_geometry_plan::PropertyValue::Crs(
                                cugeo_geometry_plan::Crs::Opaque {
                                    producer: "postgis:srid".into(),
                                    identity: "3857".into(),
                                },
                            ),
                        ))
                    } else {
                        cugeo_geometry_plan::PropertyState::Unknown
                    };
                }
                "family" => {
                    let DataType::Geometry(geometry) = &mut result.data else {
                        unreachable!()
                    };
                    geometry.families = [Family::Polygon].into();
                }
                "nullable" => result.nullable = !result.nullable,
                "overload" => detail = "geometry_srid_literal",
                "null contract" => nulls = NullContract::SqlThreeValued,
                _ => unreachable!(),
            }
            assert_eq!(
                check(result, detail, nulls).unwrap_err().kind(),
                PlanningFailureKind::Internal,
                "{change}, target nullable={target_nullable}"
            );
        }
    }
}

#[test]
fn value_aggregate_result_types_follow_postgresql() {
    use ValueAggregateKind::{Max, Min, Sum};
    let us = TimeUnit::Microsecond;
    assert_eq!(
        Sum.result_type(&DataType::Int32),
        Some(ValueType::int64(true))
    );
    assert_eq!(
        Sum.result_type(&DataType::Int64),
        Some(ValueType::decimal(38, 0, true))
    );
    assert_eq!(
        Sum.result_type(&DataType::Decimal {
            precision: 15,
            scale: 5
        }),
        Some(ValueType::decimal(38, 5, true))
    );
    assert_eq!(
        Sum.result_type(&DataType::Duration { unit: us }),
        Some(ValueType::duration(us, true))
    );
    assert_eq!(Sum.result_type(&DataType::Boolean), None);
    for kind in [Min, Max] {
        assert_eq!(
            kind.result_type(&DataType::Int32),
            Some(ValueType::int32(true))
        );
        assert_eq!(
            kind.result_type(&DataType::Boolean),
            Some(ValueType::boolean(true))
        );
        assert_eq!(
            kind.result_type(&DataType::Binary),
            Some(ValueType::binary(true))
        );
    }
    let contract = |kind, overflow_errors| ValueAggregateContract {
        kind,
        argument_type: ValueType::int32(false),
        result_type: kind.result_type(&DataType::Int32).unwrap(),
        ignores_nulls: true,
        result_nullable: true,
        overflow_errors,
    };
    assert!(contract(Sum, true).validate().is_ok());
    assert!(contract(Sum, false).validate().is_err());
    assert!(contract(Max, false).validate().is_ok());
    assert!(contract(Max, true).validate().is_err());
}

fn limits() -> CapabilityLimits {
    CapabilityLimits::default()
}
fn digest(byte: char) -> String {
    std::iter::repeat_n(byte, 64).collect()
}

fn device_value(value_type: ValueType) -> ValueContract {
    let layout = if matches!(&value_type.data, DataType::Geometry(_)) {
        ColumnarLayout::GeometrySidecar
    } else {
        ColumnarLayout::FixedWidth
    };
    ValueContract::new(value_type, Residency::Device, layout)
}

#[test]
fn scalar_contracts_reject_hostile_physical_signatures() {
    let mut xyz = ValueType::geometry([cugeo_geometry_plan::Family::Polygon], false);
    let DataType::Geometry(xyz_geometry) = &mut xyz.data else {
        unreachable!()
    };
    xyz_geometry.axes = [Axes::XYZ].into();
    xyz_geometry.may_be_empty = false;
    let mut intersection_output = xyz.clone();
    let DataType::Geometry(intersection_geometry) = &mut intersection_output.data else {
        unreachable!()
    };
    intersection_geometry.families = cugeo_geometry_plan::Family::all();
    intersection_geometry.may_be_empty = true;
    let xyz_inputs = [device_value(xyz.clone()), device_value(xyz)];
    assert!(validate_scalar_contract(
        Operation::Intersection,
        "geometry_geometry",
        &xyz_inputs,
        &[device_value(intersection_output)],
        NullContract::CanonicalStrict,
    )
    .is_err());
    assert!(validate_scalar_contract(
        Operation::Area,
        "geometry",
        &xyz_inputs[..1],
        &[device_value(ValueType::float64(false))],
        NullContract::CanonicalStrict,
    )
    .is_err());

    let hull_input = ValueType::geometry([cugeo_geometry_plan::Family::Polygon], true);
    let mut hull_output = hull_input.clone();
    let DataType::Geometry(hull_geometry) = &mut hull_output.data else {
        unreachable!()
    };
    hull_geometry.families = cugeo_geometry_plan::Family::all();
    hull_geometry.may_be_empty = true;
    assert!(validate_scalar_contract(
        Operation::ConvexHull,
        "planar_geometry",
        &[device_value(hull_input.clone())],
        &[device_value(hull_output)],
        NullContract::CanonicalStrict,
    )
    .is_ok());
    assert!(validate_scalar_contract(
        Operation::ConvexHull,
        "planar_geometry",
        &[device_value(hull_input)],
        &[device_value(ValueType::float64(true))],
        NullContract::CanonicalStrict,
    )
    .is_err());

    let floats = [
        device_value(ValueType::float64(false)),
        device_value(ValueType::float64(false)),
    ];
    for operation in [Operation::Add, Operation::Multiply] {
        assert!(validate_scalar_contract(
            operation,
            "float64",
            &floats,
            &[device_value(ValueType::boolean(false))],
            NullContract::CanonicalStrict,
        )
        .is_err());
    }
    let guarded_case = [
        device_value(ValueType::boolean(true)),
        device_value(ValueType::float64(false)),
        device_value(ValueType::float64(true)),
    ];
    assert!(validate_scalar_contract(
        Operation::CaseWhen,
        "searched_float64_guarded_nonnull",
        &guarded_case,
        &[device_value(ValueType::float64(false))],
        NullContract::SqlThreeValued,
    )
    .is_err());
}

#[test]
fn srid_capability_rejects_hostile_public_signatures() {
    let geometry = ValueType::geometry([cugeo_geometry_plan::Family::Point], false);
    let mut output = geometry.clone();
    let DataType::Geometry(g) = &mut output.data else {
        unreachable!()
    };
    g.properties
        .iter_mut()
        .find(|p| p.id == "spatial:crs")
        .unwrap()
        .value = cugeo_geometry_plan::PropertyState::Uniform(Some(
        cugeo_geometry_plan::PropertyValue::Crs(cugeo_geometry_plan::Crs::Opaque {
            producer: "postgis:srid".into(),
            identity: "4326".into(),
        }),
    ));
    let construct = |input, label, result, overload: &str, nulls| {
        CapabilityContract::try_new(
            OperatorContract::ScalarCall {
                operation: OperationId::new(Operation::SetSrid),
                overload: overload.into(),
                null_literal_operands: None,
            },
            EvaluationDomainClass::Rows,
            OrderingContract::PreserveInput,
            RowIdentityContract::PreserveDomain,
            vec![device_value(input), device_value(label)],
            vec![device_value(result)],
            nulls,
            StreamContract::CallerProvidedNonBlocking,
            SynchronizationContract::StreamOrdered,
            ResourceContract {
                device: DeviceAllocationContract::NoDeviceAllocations,
                pinned_host: PinnedHostContract::NoPinnedHostAllocations,
                failure: AllocationFailureContract::TypedBeforeOvercommit,
                output: OutputOwnershipContract::StageLocalUntilStreamCompletion,
            },
            limits(),
        )
    };
    for nullable in [false, true] {
        let mut result = output.clone();
        result.nullable = nullable;
        construct(
            geometry.clone(),
            ValueType::int32(nullable),
            result,
            "geometry_srid_literal",
            NullContract::CanonicalStrict,
        )
        .unwrap();
    }
    for change in [
        "type", "crs", "family", "axes", "nullable", "label", "input", "overload", "strict",
    ] {
        let mut result = output.clone();
        let mut input = geometry.clone();
        let mut label = ValueType::int32(false);
        let mut overload = "geometry_srid_literal";
        let mut nulls = NullContract::CanonicalStrict;
        match change {
            "type" => result = ValueType::float64(false),
            "nullable" => result.nullable = true,
            "label" => label = ValueType::int64(false),
            "input" => input = ValueType::float64(false),
            "overload" => overload = "point_point",
            "strict" => nulls = NullContract::NotApplicable,
            _ => {
                let DataType::Geometry(g) = &mut result.data else {
                    unreachable!()
                };
                match change {
                    "family" => g.families = [cugeo_geometry_plan::Family::Polygon].into(),
                    "axes" => g.axes = [Axes::XYZ].into(),
                    "crs" => {
                        let cugeo_geometry_plan::PropertyState::Uniform(Some(
                            cugeo_geometry_plan::PropertyValue::Crs(
                                cugeo_geometry_plan::Crs::Opaque { identity, .. },
                            ),
                        )) = &mut g
                            .properties
                            .iter_mut()
                            .find(|p| p.id == "spatial:crs")
                            .unwrap()
                            .value
                        else {
                            unreachable!()
                        };
                        *identity = "2147483647".into();
                    }
                    _ => unreachable!(),
                }
            }
        }
        assert_eq!(
            construct(input, label, result, overload, nulls)
                .unwrap_err()
                .code(),
            CapabilityErrorCode::InvalidContract,
            "{change}"
        );
    }
}

fn requirement_contract(
    profile: &str,
    profile_digest: cugeo_geometry_plan::ContentDigest,
) -> RequirementContract {
    RequirementContract::try_new(
        StableRequirementKind::ProfileEvaluation,
        RequirementGuardContract::Always,
        profile,
        profile_digest,
        StableErrorPhase::OperationBody,
        limits(),
    )
    .unwrap()
}

fn assert_behavior(
    operation: OperatorContract,
    domain: EvaluationDomainClass,
    ordering: OrderingContract,
    row_identity: RowIdentityContract,
) {
    assert_eq!(
        expected_output_behavior(&operation, domain),
        (ordering, row_identity)
    );
}

fn behavior_contract(
    operation: OperatorContract,
    domain: EvaluationDomainClass,
    ordering: OrderingContract,
    row_identity: RowIdentityContract,
) -> CapabilityContract {
    behavior_contract_with_signature(
        operation,
        domain,
        ordering,
        row_identity,
        vec![],
        vec![],
        NullContract::NotApplicable,
    )
}

fn behavior_contract_with_signature(
    operation: OperatorContract,
    domain: EvaluationDomainClass,
    ordering: OrderingContract,
    row_identity: RowIdentityContract,
    inputs: Vec<ValueContract>,
    outputs: Vec<ValueContract>,
    nulls: NullContract,
) -> CapabilityContract {
    CapabilityContract::try_new(
        operation,
        domain,
        ordering,
        row_identity,
        inputs,
        outputs,
        nulls,
        StreamContract::CallerProvidedNonBlocking,
        SynchronizationContract::StreamOrdered,
        ResourceContract {
            device: DeviceAllocationContract::NoDeviceAllocations,
            pinned_host: PinnedHostContract::NoPinnedHostAllocations,
            failure: AllocationFailureContract::TypedBeforeOvercommit,
            output: OutputOwnershipContract::StageLocalUntilStreamCompletion,
        },
        limits(),
    )
    .unwrap()
}

#[test]
fn operator_output_behavior_is_exact_and_contains_no_query_ids() {
    assert!(!capability_schema_digest().is_missing());
    assert_behavior(
        OperatorContract::Unit,
        EvaluationDomainClass::Rows,
        OrderingContract::Unspecified,
        RowIdentityContract::Unit,
    );
    assert_behavior(
        OperatorContract::Read,
        EvaluationDomainClass::Rows,
        OrderingContract::Unspecified,
        RowIdentityContract::Source,
    );
    for operation in [OperatorContract::Project, OperatorContract::Filter] {
        assert_behavior(
            operation,
            EvaluationDomainClass::Rows,
            OrderingContract::PreserveInput,
            RowIdentityContract::PreserveInput,
        );
    }
    for (join, null_extension) in [
        (StableJoinKind::Inner, JoinNullExtensionContract::None),
        (StableJoinKind::Left, JoinNullExtensionContract::Right),
        (StableJoinKind::Right, JoinNullExtensionContract::Left),
        (StableJoinKind::Full, JoinNullExtensionContract::Both),
        (StableJoinKind::Semi, JoinNullExtensionContract::None),
        (StableJoinKind::Anti, JoinNullExtensionContract::None),
    ] {
        assert_behavior(
            OperatorContract::RelationalJoin { join },
            EvaluationDomainClass::JoinPairs,
            OrderingContract::Unspecified,
            RowIdentityContract::Join { null_extension },
        );
    }
    assert_behavior(
        OperatorContract::Aggregate { aggregates: vec![] },
        EvaluationDomainClass::Rows,
        OrderingContract::Unspecified,
        RowIdentityContract::Group,
    );
    for operation in [
        OperatorContract::Field,
        OperatorContract::Literal,
        OperatorContract::Parameter,
        OperatorContract::ScalarCall {
            operation: OperationId::new(Operation::Equal),
            overload: "i64".into(),
            null_literal_operands: None,
        },
        OperatorContract::RequirementValidation {
            requirements: vec![],
        },
    ] {
        assert_behavior(
            operation,
            EvaluationDomainClass::Scalar,
            OrderingContract::Unspecified,
            RowIdentityContract::NotApplicable,
        );
    }
    assert_behavior(
        OperatorContract::Result {
            shape: StableShape::Relation,
            multiplicity: "all".into(),
            order: "input".into(),
            restoration: None,
        },
        EvaluationDomainClass::Rows,
        OrderingContract::PreserveInput,
        RowIdentityContract::PreserveInput,
    );
    assert_behavior(
        OperatorContract::Result {
            shape: StableShape::Scalar,
            multiplicity: "one".into(),
            order: "scalar".into(),
            restoration: None,
        },
        EvaluationDomainClass::Scalar,
        OrderingContract::Unspecified,
        RowIdentityContract::NotApplicable,
    );
    for domain in [
        EvaluationDomainClass::Rows,
        EvaluationDomainClass::Pair,
        EvaluationDomainClass::JoinPairs,
    ] {
        assert_behavior(
            OperatorContract::ScalarCall {
                operation: OperationId::new(Operation::Equal),
                overload: "i64".into(),
                null_literal_operands: None,
            },
            domain,
            OrderingContract::PreserveInput,
            RowIdentityContract::PreserveDomain,
        );
        assert_behavior(
            OperatorContract::Result {
                shape: StableShape::Vector,
                multiplicity: "domain".into(),
                order: "input".into(),
                restoration: None,
            },
            domain,
            OrderingContract::PreserveInput,
            RowIdentityContract::PreserveDomain,
        );
        assert_behavior(
            OperatorContract::RequirementValidation {
                requirements: vec![],
            },
            domain,
            OrderingContract::Unspecified,
            RowIdentityContract::NotApplicable,
        );
    }
    let behavior_json = serde_json::to_string(&RowIdentityContract::Join {
        null_extension: JoinNullExtensionContract::Right,
    })
    .unwrap();
    assert_eq!(behavior_json, r#"{"kind":"join","null_extension":"right"}"#);
    assert!(!behavior_json.chars().any(|value| value.is_ascii_digit()));
}

#[test]
fn provider_behavior_variants_remain_descriptive_exact_match_inputs() {
    let unordered_project = behavior_contract(
        OperatorContract::Project,
        EvaluationDomainClass::Rows,
        OrderingContract::Unspecified,
        RowIdentityContract::PreserveInput,
    );
    assert_eq!(
        unordered_project.output_ordering(),
        OrderingContract::Unspecified
    );
    let source_project = behavior_contract(
        OperatorContract::Project,
        EvaluationDomainClass::Rows,
        OrderingContract::PreserveInput,
        RowIdentityContract::Source,
    );
    assert_eq!(source_project.row_identity(), RowIdentityContract::Source);
    let inner_identity_left_join = behavior_contract(
        OperatorContract::RelationalJoin {
            join: StableJoinKind::Left,
        },
        EvaluationDomainClass::JoinPairs,
        OrderingContract::Unspecified,
        RowIdentityContract::Join {
            null_extension: JoinNullExtensionContract::None,
        },
    );
    assert_eq!(
        inner_identity_left_join.row_identity(),
        RowIdentityContract::Join {
            null_extension: JoinNullExtensionContract::None,
        }
    );
    let ordered_aggregate = behavior_contract_with_signature(
        OperatorContract::Aggregate {
            aggregates: vec![AggregateContract::Count {
                contract: CountContract {
                    kind: CountKind::CountRows,
                    lowering: CountLowering::Direct,
                    result_nullable: false,
                    overflow: OverflowContract::ErrorBeforeSignedInt64Wrap,
                },
            }],
        },
        EvaluationDomainClass::Rows,
        OrderingContract::GroupKeyOrder,
        RowIdentityContract::Group,
        vec![],
        vec![ValueContract::new(
            ValueType::int64(false),
            Residency::Device,
            ColumnarLayout::FixedWidth,
        )],
        NullContract::GroupNullsTogether,
    );
    assert_eq!(
        ordered_aggregate.output_ordering(),
        OrderingContract::GroupKeyOrder
    );
}

#[test]
fn identity_requires_exact_lowercase_digests() {
    let error = ImplementationIdentity::try_new(
        "provider",
        "implementation",
        1,
        digest('A'),
        "abi:1",
        [(
            "profile",
            cugeo_geometry_plan::catalog::Profile::Postgis.digest(),
        )],
        BTreeMap::new(),
        BTreeMap::from([("source".into(), digest('b'))]),
        limits(),
    )
    .unwrap_err();
    assert_eq!(error.code(), CapabilityErrorCode::InvalidDigest);
}

#[test]
fn identity_declares_at_least_one_profile_and_each_digest() {
    use cugeo_geometry_plan::{catalog::Profile, ContentDigest};
    let identity = |profiles: &[(&str, ContentDigest)]| {
        ImplementationIdentity::try_new(
            "provider",
            "implementation",
            1,
            digest('a'),
            "abi:1",
            profiles.iter().copied(),
            BTreeMap::new(),
            BTreeMap::from([("source".into(), digest('b'))]),
            limits(),
        )
    };
    for refused in [&[][..], &[(Profile::Presto.id(), ContentDigest::default())]] {
        assert_eq!(
            identity(refused).unwrap_err().code(),
            CapabilityErrorCode::InvalidVersion,
            "{refused:?}"
        );
    }
    let both = [
        (Profile::Postgis.id(), Profile::Postgis.digest()),
        (Profile::Presto.id(), Profile::Presto.digest()),
    ];
    let declared = identity(&both).unwrap();
    for (id, digest) in both {
        assert!(declared.satisfies(id, digest));
    }
    assert!(!declared.satisfies(Profile::Presto.id(), Profile::Postgis.digest()));
}

#[test]
fn invalid_count_fails_closed() {
    let count = CountContract {
        kind: CountKind::CountValid,
        lowering: CountLowering::SignedInt64SumOfOnes,
        result_nullable: false,
        overflow: OverflowContract::ErrorBeforeSignedInt64Wrap,
    };
    assert_eq!(
        count.validate().unwrap_err().code(),
        CapabilityErrorCode::InvalidContract
    );
}

#[test]
fn canonical_operation_and_join_names_have_explicit_stable_serialization() {
    assert_eq!(
        serde_json::to_string(&OperationId::new(Operation::CoveredBy)).unwrap(),
        "\"spatial:covered_by\""
    );
    assert_eq!(
        serde_json::to_string(&StableJoinKind::from(JoinKind::Left)).unwrap(),
        "\"left\""
    );
}

#[test]
fn requirement_profile_name_and_version_are_exact_validated_semantics() {
    let contract = requirement_contract(
        "canonical-profile",
        cugeo_geometry_plan::catalog::Profile::Postgis.digest(),
    );
    assert_eq!(contract.profile(), "canonical-profile");
    assert_eq!(
        contract.profile_digest(),
        cugeo_geometry_plan::catalog::Profile::Postgis.digest()
    );
    assert_ne!(
        contract,
        requirement_contract(
            "other-profile",
            cugeo_geometry_plan::catalog::Profile::Postgis.digest()
        )
    );
    assert_ne!(
        contract,
        requirement_contract(
            "canonical-profile",
            cugeo_geometry_plan::ContentDigest::of(&"different definition")
        )
    );

    let json = serde_json::to_value(&contract).unwrap();
    assert_eq!(json["profile"], "canonical-profile");
    assert_eq!(
        json["profile_digest"],
        cugeo_geometry_plan::catalog::Profile::Postgis
            .digest()
            .to_string()
    );

    let empty = RequirementContract::try_new(
        StableRequirementKind::ProfileEvaluation,
        RequirementGuardContract::Always,
        "",
        cugeo_geometry_plan::catalog::Profile::Postgis.digest(),
        StableErrorPhase::OperationBody,
        limits(),
    )
    .unwrap_err();
    assert_eq!(empty.code(), CapabilityErrorCode::InvalidText);
    assert_eq!(empty.kind(), PlanningFailureKind::Internal);
    let zero = RequirementContract::try_new(
        StableRequirementKind::ProfileEvaluation,
        RequirementGuardContract::Always,
        "canonical-profile",
        cugeo_geometry_plan::ContentDigest::default(),
        StableErrorPhase::OperationBody,
        limits(),
    )
    .unwrap_err();
    assert_eq!(zero.code(), CapabilityErrorCode::InvalidVersion);
    assert_eq!(zero.kind(), PlanningFailureKind::Internal);

    let enclosing = |limits| {
        CapabilityContract::try_new(
            OperatorContract::RequirementValidation {
                requirements: vec![contract.clone()],
            },
            EvaluationDomainClass::Scalar,
            OrderingContract::Unspecified,
            RowIdentityContract::NotApplicable,
            vec![],
            vec![],
            NullContract::NotApplicable,
            StreamContract::CallerProvidedNonBlocking,
            SynchronizationContract::StreamOrdered,
            ResourceContract {
                device: DeviceAllocationContract::NoDeviceAllocations,
                pinned_host: PinnedHostContract::NoPinnedHostAllocations,
                failure: AllocationFailureContract::TypedBeforeOvercommit,
                output: OutputOwnershipContract::StageLocalUntilStreamCompletion,
            },
            limits,
        )
    };
    enclosing(limits()).unwrap();
    let strict = CapabilityLimits::try_new(1, 1, 1, 1, 8).unwrap();
    let bounded = enclosing(strict).unwrap_err();
    assert_eq!(bounded.code(), CapabilityErrorCode::LimitExceeded);
    assert_eq!(bounded.kind(), PlanningFailureKind::ResourceLimit);
    for malformed in ["", "canonical-\nprofile"] {
        let error = RequirementContract::try_new(
            StableRequirementKind::ProfileEvaluation,
            RequirementGuardContract::Always,
            malformed,
            cugeo_geometry_plan::catalog::Profile::Postgis.digest(),
            StableErrorPhase::OperationBody,
            strict,
        )
        .unwrap_err();
        assert_eq!(error.code(), CapabilityErrorCode::InvalidText);
        assert_eq!(error.kind(), PlanningFailureKind::Internal);
    }
}

#[test]
fn identity_and_contract_revalidate_with_strict_limits() {
    let loose_identity = ImplementationIdentity::try_new(
        "provider",
        "loose",
        1,
        digest('a'),
        "abi:1",
        [(
            "profile",
            cugeo_geometry_plan::catalog::Profile::Postgis.digest(),
        )],
        BTreeMap::new(),
        BTreeMap::from([
            ("one.cc".into(), digest('b')),
            ("two.cc".into(), digest('c')),
        ]),
        limits(),
    )
    .unwrap();
    let strict_identity = CapabilityLimits::try_new(1, 4, 8, 1, 4096).unwrap();
    let error = loose_identity.validate_under(strict_identity).unwrap_err();
    assert_eq!(error.code(), CapabilityErrorCode::InvalidIdentity);

    let strict_signature = CapabilityLimits::try_new(1, 4, 1, 2, 4096).unwrap();
    let error = CapabilityContract::try_new(
        OperatorContract::Filter,
        EvaluationDomainClass::Rows,
        OrderingContract::PreserveInput,
        RowIdentityContract::PreserveInput,
        vec![
            ValueContract::new(
                ValueType::int64(false),
                Residency::Device,
                ColumnarLayout::FixedWidth,
            ),
            ValueContract::new(
                ValueType::boolean(true),
                Residency::Device,
                ColumnarLayout::FixedWidth,
            ),
        ],
        vec![],
        NullContract::FilterKeepsTrue,
        StreamContract::CallerProvidedNonBlocking,
        SynchronizationContract::StreamOrdered,
        ResourceContract {
            device: DeviceAllocationContract::ExplicitQueryResource,
            pinned_host: PinnedHostContract::ProcessDeclaredEnvelope,
            failure: AllocationFailureContract::TypedBeforeOvercommit,
            output: OutputOwnershipContract::StageLocalUntilStreamCompletion,
        },
        strict_signature,
    )
    .unwrap_err();
    assert_eq!(error.code(), CapabilityErrorCode::LimitExceeded);
}

#[test]
fn geometry_union_contract_admits_exactly_the_plan_union_type() {
    use cugeo_geometry_plan::Family;
    let contract = |argument: &ValueType, result: ValueType| GeometryUnionContract {
        argument_type: argument.clone(),
        result_type: result,
        ignores_nulls: true,
        result_nullable: true,
    };
    let union_of = |argument: &ValueType| {
        let DataType::Geometry(geometry) = &argument.data else {
            unreachable!()
        };
        ValueType {
            data: DataType::Geometry(cugeo_geometry_plan::functions::union_result_type(
                geometry.clone(),
            )),
            nullable: true,
        }
    };
    let lines = ValueType::geometry([Family::LineString], true);
    let polygons = ValueType::geometry([Family::Polygon, Family::MultiPolygon], true);
    for argument in [&lines, &polygons] {
        contract(argument, union_of(argument)).validate().unwrap();
    }
    // A union of LineStrings may be any family; a polygonal result type is
    // a forgery, as is a union of polygons that claims any family.
    assert!(contract(&lines, union_of(&polygons)).validate().is_err());
    assert!(contract(&polygons, union_of(&lines)).validate().is_err());
    // Axes that include XY reach the planar XY union; axes without XY do not.
    let with_axes = |axes: std::collections::BTreeSet<cugeo_geometry_plan::Axes>| {
        let mut argument = polygons.clone();
        let DataType::Geometry(geometry) = &mut argument.data else {
            unreachable!()
        };
        geometry.axes = axes;
        argument
    };
    let undeclared = with_axes(cugeo_geometry_plan::Axes::all());
    contract(&undeclared, union_of(&undeclared))
        .validate()
        .unwrap();
    let z = with_axes([cugeo_geometry_plan::Axes::XYZ].into());
    assert!(contract(&z, union_of(&z)).validate().is_err());
}

#[test]
fn all_minimum_capability_requires_skip_absent() {
    for selection in [
        cugeo_geometry_plan::KnnSelection::FixedK(1),
        cugeo_geometry_plan::KnnSelection::AllMinimum { max_distance: None },
    ] {
        for nulls in [
            NullContract::KnnSkipsNullAndEmpty,
            NullContract::KnnRanksNullAndEmptyLast,
        ] {
            let contract = CapabilityContract::try_new(
                OperatorContract::KnnJoin {
                    selection,
                    distance: KnnDistanceMode::Planar,
                    stable_target_row_ties: true,
                    preserves_target_duplicates: true,
                },
                EvaluationDomainClass::JoinPairs,
                OrderingContract::Unspecified,
                RowIdentityContract::Join {
                    null_extension: JoinNullExtensionContract::None,
                },
                vec![
                    device_value(ValueType::geometry(
                        [cugeo_geometry_plan::Family::Point],
                        true
                    ));
                    2
                ],
                vec![],
                nulls,
                StreamContract::CallerProvidedNonBlocking,
                SynchronizationContract::StreamOrdered,
                ResourceContract {
                    device: DeviceAllocationContract::NoDeviceAllocations,
                    pinned_host: PinnedHostContract::NoPinnedHostAllocations,
                    failure: AllocationFailureContract::TypedBeforeOvercommit,
                    output: OutputOwnershipContract::StageLocalUntilStreamCompletion,
                },
                limits(),
            );
            if matches!(
                selection,
                cugeo_geometry_plan::KnnSelection::AllMinimum { .. }
            ) && nulls == NullContract::KnnRanksNullAndEmptyLast
            {
                let error = contract.unwrap_err();
                assert_eq!(error.code(), CapabilityErrorCode::InvalidContract);
                assert_eq!(error.kind(), PlanningFailureKind::Internal);
            } else {
                contract.unwrap();
            }
        }
    }
}
