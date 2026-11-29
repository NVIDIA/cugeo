// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The semantic profile registry: validation admits each registered profile by
//! id and digest, and the binder refuses an operation the plan's profile does
//! not admit.

use crate::common;
use common::*;
use cugeo_geometry_plan::catalog::{Operation, Profile};
use cugeo_geometry_plan::*;

/// Reads the points input and returns its geometry, or `expression` over it.
fn points(expression: Option<Expression>) -> NormalizedPlan {
    let mut expressions = vec![reference(0, 10)];
    let output = expression.as_ref().map_or(0, |e| e.id.0);
    expressions.extend(expression);
    NormalizedPlan {
        schema_digest: plan_schema_digest(),
        relations: vec![
            read(0, "points", &[(0, 10)]),
            relation(
                1,
                RelationKind::Project {
                    input: RelationId(0),
                    expressions: vec![named(11, "value", output)],
                },
            ),
        ],
        expressions,
        root: Root::Relation {
            relation: RelationId(1),
        },
    }
}

#[test]
fn registered_profiles_bind_under_their_id_and_digest_and_no_other_pair_does() {
    let s = schema(Shape::Relation);
    let plan = points(None);
    let support: serde_json::Value =
        serde_json::from_str(include_str!("../fixtures/spatial-plan-support.json")).unwrap();
    let definitions = support["profiles"].as_array().unwrap();
    assert_eq!(
        Profile::ALL.map(Profile::id),
        [
            "postgis:3.6.4:geometry:xy",
            "presto:velox-7a876d3:geometry:xy"
        ]
    );
    assert_eq!(definitions.len(), Profile::ALL.len());
    for (profile, definition) in Profile::ALL.into_iter().zip(definitions) {
        // The digest identifies the checked-in definition, so an edit to a
        // registered definition shows in the generated support matrix.
        assert_eq!(definition["id"], profile.id());
        assert_eq!(profile.digest(), ContentDigest::of(definition));
        let bound = bound_env(&plan, &s, &SemanticEnvironment::under(profile));
        assert_eq!(
            (bound.semantic_profile(), bound.semantic_profile_digest()),
            (profile.id(), profile.digest())
        );
    }
    assert_eq!(
        SemanticEnvironment::default().profile,
        Profile::Postgis.id()
    );
    let mut crossed = SemanticEnvironment::under(Profile::Postgis);
    crossed.profile_digest = Profile::Presto.digest();
    let mut unregistered = SemanticEnvironment::under(Profile::Presto);
    unregistered.profile = "presto:velox-93d1786:geometry:xy".into();
    for env in [crossed, unregistered] {
        assert_eq!(
            code(bind(&plan, &s, &env, &CompilerLimits::default())),
            DiagnosticCode::UnsupportedProfile,
            "{env:?}"
        );
    }
}

/// The schema with the points geometry declared as `families`.
fn declared(families: &[Family]) -> SchemaSnapshot {
    let mut s = schema(Shape::Relation);
    s.inputs[0].fields[0].value_type = ValueType::geometry(families.iter().copied(), true);
    s
}

/// The variant of the plan's only call.
fn call_variant(plan: &CanonicalPlan) -> CallVariant {
    let variants: Vec<_> = plan
        .graph()
        .expressions
        .iter()
        .filter_map(|e| match e.kind {
            BoundExprKind::Call { variant, .. } => Some(variant),
            _ => None,
        })
        .collect();
    assert_eq!(variants.len(), 1, "one call");
    variants[0]
}

#[test]
fn the_presto_profile_admits_area_npoints_and_centroid_over_a_point_or_polygon_operand() {
    let presto = SemanticEnvironment::under(Profile::Presto);
    let omitted = CallVariant {
        ring_closure: RingClosure::Omitted,
        ..Default::default()
    };
    let null = CallVariant {
        empty_result: EmptyResult::Null,
        ..Default::default()
    };
    for (operation, variant) in [
        (Operation::Area, CallVariant::default()),
        (Operation::NPoints, omitted),
        (Operation::Centroid, null),
    ] {
        let call = points(Some(call(1, operation.id(), &[0])));
        for families in [
            &[Family::Point][..],
            &[Family::Polygon],
            &[Family::Point, Family::Polygon],
        ] {
            let plan = bound_env(&call, &declared(families), &presto);
            assert_eq!(
                (plan.semantic_profile(), plan.semantic_profile_digest()),
                (Profile::Presto.id(), Profile::Presto.digest()),
                "{operation:?} {families:?}"
            );
            assert_eq!(call_variant(&plan), variant, "{operation:?} {families:?}");
        }
        for families in [
            &[Family::LineString][..],
            &[Family::MultiPolygon],
            &[Family::GeometryCollection],
            &[Family::Polygon, Family::MultiPolygon],
        ] {
            assert_eq!(
                code(bind(
                    &call,
                    &declared(families),
                    &presto,
                    &CompilerLimits::default()
                )),
                DiagnosticCode::OperationOutsideProfile,
                "{operation:?} {families:?}"
            );
            bound(&call, &declared(families));
        }
    }
    let s = schema(Shape::Relation);
    for operation in Operation::ALL {
        if matches!(
            operation,
            Operation::Area
                | Operation::NPoints
                | Operation::Centroid
                | Operation::Distance
                | Operation::CaseWhen
                | Operation::Within
                | Operation::Contains
                | Operation::Intersects
        ) {
            continue;
        }
        let plan = points(Some(call(1, operation.id(), &[0])));
        assert_eq!(
            code(bind(&plan, &s, &presto, &CompilerLimits::default())),
            DiagnosticCode::OperationOutsideProfile,
            "{operation:?}"
        );
    }
    // A KNN join ranks by spatial:distance, which the profile admits as a
    // call but not as a join.
    let mut knn = joined(JoinKind::Inner, false);
    knn.relations[2].kind = RelationKind::KnnJoin {
        left: RelationId(0),
        right: RelationId(1),
        query: ExprId(0),
        target: ExprId(1),
        selection: cugeo_geometry_plan::KnnSelection::FixedK(1),
        absent: KnnAbsent::Skip,
        distance: KnnDistanceMode::Planar,
    };
    knn.expressions.pop();
    bound(&knn, &s);
    assert_eq!(
        code(bind(&knn, &s, &presto, &CompilerLimits::default())),
        DiagnosticCode::OperationOutsideProfile
    );
}

/// The points input with a second geometry field, each declared as given, and
/// the projection of `spatial:distance` over the two.
fn distance_of(left: &[Family], right: &[Family]) -> (NormalizedPlan, SchemaSnapshot) {
    let mut s = declared(left);
    s.inputs[0].fields.push(field(
        1,
        "other",
        ValueType::geometry(right.iter().copied(), true),
    ));
    let plan = NormalizedPlan {
        schema_digest: plan_schema_digest(),
        relations: vec![
            read(0, "points", &[(0, 10), (1, 12)]),
            relation(
                1,
                RelationKind::Project {
                    input: RelationId(0),
                    expressions: vec![named(11, "value", 2)],
                },
            ),
        ],
        expressions: vec![
            reference(0, 10),
            reference(1, 12),
            call(2, Operation::Distance.id(), &[0, 1]),
        ],
        root: Root::Relation {
            relation: RelationId(1),
        },
    };
    (plan, s)
}

#[test]
fn the_presto_profile_admits_distance_over_two_point_or_polygon_operands_with_no_variant() {
    let presto = SemanticEnvironment::under(Profile::Presto);
    let admitted: [&[Family]; 3] = [
        &[Family::Point],
        &[Family::Polygon],
        &[Family::Point, Family::Polygon],
    ];
    for left in admitted {
        for right in admitted {
            let (plan, s) = distance_of(left, right);
            let bound = bound_env(&plan, &s, &presto);
            assert_eq!(
                (bound.semantic_profile(), bound.semantic_profile_digest()),
                (Profile::Presto.id(), Profile::Presto.digest()),
                "{left:?} {right:?}"
            );
            assert_eq!(call_variant(&bound), CallVariant::default());
        }
    }
    for outside in [
        &[Family::LineString][..],
        &[Family::MultiPoint],
        &[Family::MultiPolygon],
        &[Family::GeometryCollection],
        &[Family::Polygon, Family::MultiPolygon],
    ] {
        for (left, right) in [(outside, admitted[0]), (admitted[1], outside)] {
            let (plan, s) = distance_of(left, right);
            assert_eq!(
                code(bind(&plan, &s, &presto, &CompilerLimits::default())),
                DiagnosticCode::OperationOutsideProfile,
                "{left:?} {right:?}"
            );
            bound(&plan, &s);
        }
    }
}

/// `CASE WHEN <Boolean field> THEN operation(<geometry>) ELSE NULL END`, the
/// NULL typed `result`, over the points input with a Boolean field added.
fn guarded(operation: Operation, result: ValueType) -> (NormalizedPlan, SchemaSnapshot) {
    let mut s = declared(&[Family::Polygon]);
    s.inputs[0]
        .fields
        .push(field(1, "keep", ValueType::boolean(true)));
    let plan = NormalizedPlan {
        schema_digest: plan_schema_digest(),
        relations: vec![
            read(0, "points", &[(0, 10), (1, 12)]),
            relation(
                1,
                RelationKind::Project {
                    input: RelationId(0),
                    expressions: vec![named(11, "value", 4)],
                },
            ),
        ],
        expressions: vec![
            reference(0, 10),
            reference(1, 12),
            call(2, operation.id(), &[0]),
            expression(
                3,
                ExprKind::Literal {
                    value: Literal::Null,
                    value_type: result,
                },
            ),
            call(4, Operation::CaseWhen.id(), &[1, 2, 3]),
        ],
        root: Root::Relation {
            relation: RelationId(1),
        },
    };
    (plan, s)
}

#[test]
fn the_presto_profile_admits_a_case_over_any_operands_and_checks_the_calls_inside_it() {
    let presto = SemanticEnvironment::under(Profile::Presto);
    let nullable = |ty: fn(bool) -> ValueType| ty(true);
    for (operation, result) in [
        (Operation::Area, nullable(ValueType::float64)),
        (Operation::NPoints, nullable(ValueType::int32)),
        (
            Operation::Centroid,
            ValueType::geometry([Family::Point], true),
        ),
    ] {
        let (plan, s) = guarded(operation, result);
        let bound = bound_env(&plan, &s, &presto);
        let variants: Vec<_> = bound
            .graph()
            .expressions
            .iter()
            .filter_map(|e| match e.kind {
                BoundExprKind::Call {
                    operation: called,
                    variant,
                    ..
                } if called == operation => Some(variant),
                _ => None,
            })
            .collect();
        assert_eq!(
            variants,
            [Profile::Presto.variant(operation)],
            "{operation:?}"
        );
    }
    // A CASE over operands that hold no spatial call is admitted as well.
    let (mut plan, s) = guarded(Operation::Area, ValueType::float64(true));
    plan.expressions
        .retain(|e| e.id != ExprId(0) && e.id != ExprId(2));
    plan.expressions.push(expression(
        2,
        ExprKind::Literal {
            value: Literal::Float64(1.0f64.to_bits()),
            value_type: ValueType::float64(false),
        },
    ));
    bound_env(&plan, &s, &presto);
    // A call outside the profile stays refused through its own check.
    let (plan, s) = guarded(Operation::XMin, ValueType::float64(true));
    bound(&plan, &s);
    assert_eq!(
        code(bind(&plan, &s, &presto, &CompilerLimits::default())),
        DiagnosticCode::OperationOutsideProfile
    );
}

#[test]
fn the_presto_profile_admits_within_contains_and_intersects_of_a_point_and_a_polygon_as_join_conditions(
) {
    let presto = SemanticEnvironment::under(Profile::Presto);
    let mut s = schema(Shape::Relation);
    s.inputs[1].fields[0].value_type = ValueType::geometry([Family::Polygon], true);
    let condition = |operation: Operation, arguments: [u32; 2]| {
        let mut plan = joined(JoinKind::Inner, false);
        plan.expressions[2] = call(2, operation.id(), &arguments);
        plan
    };
    for plan in [
        condition(Operation::Within, [0, 1]),
        condition(Operation::Contains, [1, 0]),
        condition(Operation::Intersects, [0, 1]),
        condition(Operation::Intersects, [1, 0]),
    ] {
        let bound = bound_env(&plan, &s, &presto);
        assert_eq!(
            (bound.semantic_profile(), bound.semantic_profile_digest()),
            (Profile::Presto.id(), Profile::Presto.digest())
        );
        assert_eq!(call_variant(&bound), CallVariant::default());
    }
    for (operation, arguments) in [
        (Operation::Within, [1, 0]),
        (Operation::Contains, [0, 1]),
        (Operation::Covers, [0, 1]),
        (Operation::Covers, [1, 0]),
        (Operation::CoveredBy, [1, 0]),
        (Operation::CoveredBy, [0, 1]),
    ] {
        let plan = condition(operation, arguments);
        bound(&plan, &s);
        assert_eq!(
            code(bind(&plan, &s, &presto, &CompilerLimits::default())),
            DiagnosticCode::OperationOutsideProfile,
            "{operation:?} {arguments:?}"
        );
    }
    // A region operand that may hold a MultiPolygon, a point operand that may
    // hold a Polygon, or a Polygon on both sides, is outside the profile.
    let mut wide = s.clone();
    wide.inputs[0].fields[0].value_type =
        ValueType::geometry([Family::Point, Family::Polygon], true);
    for (schema, plan) in [
        (
            schema(Shape::Relation),
            condition(Operation::Within, [0, 1]),
        ),
        (
            schema(Shape::Relation),
            condition(Operation::Intersects, [0, 1]),
        ),
        (wide.clone(), condition(Operation::Contains, [1, 0])),
        (wide.clone(), condition(Operation::Intersects, [0, 1])),
        (wide, condition(Operation::Intersects, [1, 0])),
    ] {
        bound(&plan, &schema);
        assert_eq!(
            code(bind(&plan, &schema, &presto, &CompilerLimits::default())),
            DiagnosticCode::OperationOutsideProfile
        );
    }
}

#[test]
fn a_call_serializes_its_variant_only_where_it_differs_from_the_catalog() {
    let s = declared(&[Family::Polygon]);
    let presto_env = SemanticEnvironment::under(Profile::Presto);
    let call_json = |plan: &CanonicalPlan| {
        let graph = serde_json::to_value(plan.graph()).unwrap();
        graph["expressions"]
            .as_array()
            .unwrap()
            .iter()
            .find(|e| e["kind"]["kind"] == "Call")
            .unwrap()["kind"]
            .clone()
    };
    for (operation, presto_variant) in [
        (
            Operation::NPoints,
            serde_json::json!({"ring_closure": "Omitted"}),
        ),
        (
            Operation::Centroid,
            serde_json::json!({"empty_result": "Null"}),
        ),
    ] {
        let plan = points(Some(call(1, operation.id(), &[0])));
        let postgis = bound(&plan, &s);
        assert_eq!(call_variant(&postgis), CallVariant::default());
        assert_eq!(
            call_json(&postgis),
            serde_json::json!({"kind": "Call", "operation": format!("{operation:?}"),
                "overload": if operation == Operation::Centroid { "planar_geometry" } else { "geometry" },
                "arguments": [0]})
        );
        let presto = bound_env(&plan, &s, &presto_env);
        assert_eq!(call_json(&presto)["variant"], presto_variant);
        let wire = serde_json::to_vec(&presto.to_wire()).unwrap();
        let BindingOutcome::Bound { plan: restored, .. } =
            restore_json(&wire, &s, &presto_env, &CompilerLimits::default())
        else {
            panic!("a Presto {operation:?} plan restores")
        };
        assert_eq!(call_variant(&restored), call_variant(&presto));
    }
}

/// The value type of the plan's only call and of its projected field.
fn call_and_field_types(plan: &CanonicalPlan) -> (ValueType, ValueType) {
    let graph = plan.graph();
    let call = graph
        .expressions
        .iter()
        .find(|e| matches!(e.kind, BoundExprKind::Call { .. }))
        .unwrap();
    let project = graph
        .relations
        .iter()
        .find(|r| matches!(r.kind, BoundRelationKind::Project { .. }))
        .unwrap();
    (
        call.value_type.clone(),
        project.fields[0].field.value_type.clone(),
    )
}

#[test]
fn a_presto_centroid_is_nullable_over_a_non_null_operand() {
    for families in [&[Family::Point][..], &[Family::Polygon]] {
        let mut s = declared(families);
        s.inputs[0].fields[0].value_type.nullable = false;
        let centroid = points(Some(call(1, Operation::Centroid.id(), &[0])));
        for (profile, nullable) in [(Profile::Postgis, false), (Profile::Presto, true)] {
            let plan = bound_env(&centroid, &s, &SemanticEnvironment::under(profile));
            let (call, field) = call_and_field_types(&plan);
            assert_eq!(
                (call.nullable, field.nullable),
                (nullable, nullable),
                "{profile:?} {families:?}"
            );
            assert_eq!(call, field, "{profile:?} {families:?}");
            assert!(
                matches!(&call.data, DataType::Geometry(g) if g.families == [Family::Point].into()),
                "{profile:?} {families:?}: {call:?}"
            );
        }
    }
}

#[test]
fn knn_selection_and_absent_contracts_bind() {
    let mut plan = joined(JoinKind::Inner, false);
    plan.expressions.pop();
    let schema = schema(Shape::Relation);
    let all = |value: f64| KnnSelection::AllMinimum {
        max_distance: Some(value.to_bits()),
    };
    for (selection, admitted) in [
        (KnnSelection::FixedK(1), [true, true]),
        (KnnSelection::FixedK(i64::from(i32::MAX)), [true, true]),
        (
            KnnSelection::AllMinimum { max_distance: None },
            [true, false],
        ),
        (all(f64::from_bits(1)), [true, false]),
        (all(f64::MAX), [true, false]),
        (KnnSelection::FixedK(0), [false, false]),
        (KnnSelection::FixedK(-1), [false, false]),
        (
            KnnSelection::FixedK(i64::from(i32::MAX) + 1),
            [false, false],
        ),
        (all(0.0), [false, false]),
        (all(-0.0), [false, false]),
        (all(-1.0), [false, false]),
        (all(f64::NAN), [false, false]),
        (all(f64::INFINITY), [false, false]),
        (all(f64::NEG_INFINITY), [false, false]),
    ] {
        for (absent, admitted) in [KnnAbsent::Skip, KnnAbsent::RankLast]
            .into_iter()
            .zip(admitted)
        {
            plan.relations[2].kind = RelationKind::KnnJoin {
                left: RelationId(0),
                right: RelationId(1),
                query: ExprId(0),
                target: ExprId(1),
                selection,
                absent,
                distance: KnnDistanceMode::Planar,
            };
            if admitted {
                bound(&plan, &schema);
            } else {
                assert_eq!(
                    code(bind(
                        &plan,
                        &schema,
                        &SemanticEnvironment::default(),
                        &CompilerLimits::default()
                    )),
                    DiagnosticCode::InvalidProperty,
                    "{selection:?}, {absent:?}"
                );
            }
        }
    }
}
