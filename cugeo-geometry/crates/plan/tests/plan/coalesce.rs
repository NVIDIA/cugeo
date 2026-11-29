// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! COALESCE binds as one n-ary `core:coalesce` call over operands of one
//! value type: nullable only when every operand is, a geometry result the
//! CASE geometry rule folded over its operands (a NULL operand contributing
//! no type). PostgreSQL rejects operands of types it cannot match ("COALESCE
//! types ... cannot be matched"); geography and bytea, which it accepts, are a
//! capability gap.
use crate::case_geometry::{
    geometry_of, null, project, rows, COUNT, EXACT_POINT, EXACT_POLYGON, FLAG, OTHER_FLAG, POINT,
    POLYGON,
};
use crate::common;
use common::*;
use cugeo_geometry_plan::{catalog::Operation, *};

/// `COALESCE(operand 1, ..., operand n)` over the given operands, ids 1..=n.
fn coalesce(mut operands: Vec<Expression>) -> NormalizedPlan {
    let ids: Vec<u32> = (1..=operands.len() as u32).collect();
    operands.push(call(0, "core:coalesce", &ids));
    project(operands)
}

fn result(plan: &CanonicalPlan) -> (String, usize, ValueType) {
    let graph = plan.graph();
    let BoundRelationKind::Project { expressions, .. } = &graph.relations[1].kind else {
        panic!("projection")
    };
    let root = &graph.expressions[expressions[0].0 as usize];
    let BoundExprKind::Call {
        operation: Operation::Coalesce,
        overload,
        arguments,
        ..
    } = &root.kind
    else {
        panic!("a COALESCE root: {:?}", root.kind)
    };
    (overload.clone(), arguments.len(), root.value_type.clone())
}

#[test]
fn coalesce_binds_one_call_per_value_family() {
    let (overload, width, value_type) = result(&bound(
        &coalesce(vec![
            reference(1, COUNT),
            reference(2, COUNT),
            reference(3, COUNT),
        ]),
        &rows(),
    ));
    assert_eq!((overload.as_str(), width), ("coalesce_value", 3));
    assert_eq!(value_type, ValueType::int32(true));
    let (overload, _, value_type) = result(&bound(
        &coalesce(vec![reference(1, FLAG), reference(2, OTHER_FLAG)]),
        &rows(),
    ));
    assert_eq!(overload, "coalesce_value");
    assert_eq!(value_type, ValueType::boolean(true));
    let (overload, _, value_type) = result(&bound(
        &coalesce(vec![
            null(1, ValueType::float64(true)),
            null(2, ValueType::float64(true)),
        ]),
        &rows(),
    ));
    assert_eq!(overload, "coalesce_float64");
    assert_eq!(value_type, ValueType::float64(true));
}

#[test]
fn geometry_coalesce_folds_the_case_geometry_rule() {
    let (overload, _, value_type) = result(&bound(
        &coalesce(vec![
            reference(1, POINT),
            reference(2, POLYGON),
            reference(3, POINT),
        ]),
        &rows(),
    ));
    assert_eq!(overload, "coalesce_geometry");
    assert_eq!(
        geometry_of(&value_type).families,
        [Family::Point, Family::Polygon].into()
    );
    assert!(value_type.nullable);
    // A NULL operand contributes no type; one non-nullable operand makes the
    // result non-nullable wherever it stands.
    let schema = rows();
    for operands in [
        vec![
            null(1, ValueType::geometry(Family::all(), true)),
            reference(2, EXACT_POLYGON),
        ],
        vec![
            reference(1, EXACT_POLYGON),
            null(2, ValueType::geometry(Family::all(), true)),
        ],
        vec![
            null(1, ValueType::geometry(Family::all(), true)),
            null(2, ValueType::geometry(Family::all(), true)),
            reference(3, EXACT_POLYGON),
        ],
    ] {
        let (_, _, value_type) = result(&bound(&coalesce(operands), &schema));
        assert_eq!(value_type, schema.inputs[0].fields[6].value_type);
    }
    let (_, _, value_type) = result(&bound(
        &coalesce(vec![reference(1, POINT), reference(2, EXACT_POINT)]),
        &rows(),
    ));
    assert!(!value_type.nullable);
}

/// Invalid meaning: PostgreSQL rejects these queries.
#[test]
fn operands_postgresql_rejects_are_type_mismatches() {
    for (name, operands) in [
        (
            "geometry with int4",
            vec![reference(1, POINT), reference(2, COUNT)],
        ),
        (
            "int4 with geometry",
            vec![reference(1, COUNT), reference(2, POINT)],
        ),
        (
            "geometry with a typed int4 NULL",
            vec![reference(1, POINT), null(2, ValueType::int32(true))],
        ),
        (
            "int4 with Boolean, late",
            vec![reference(1, COUNT), reference(2, COUNT), reference(3, FLAG)],
        ),
    ] {
        assert_eq!(
            reject(&coalesce(operands), &rows()),
            DiagnosticCode::TypeMismatch,
            "{name}"
        );
    }
}

/// Capability gaps: PostgreSQL accepts these queries.
#[test]
fn geography_and_bytea_operands_are_unsupported() {
    let mut geography = rows();
    geography.inputs[0].fields[3].value_type.data =
        DataType::Geography(GeometryType::planar([Family::Polygon]));
    let mut bytes = rows();
    bytes.inputs[0].fields[2].value_type = ValueType::binary(true);
    bytes.inputs[0].fields[3].value_type = ValueType::binary(true);
    for (name, schema) in [("geometry with geography", &geography), ("bytea", &bytes)] {
        assert_eq!(
            reject(
                &coalesce(vec![reference(1, POINT), reference(2, POLYGON)]),
                schema
            ),
            DiagnosticCode::UnsupportedConstruct,
            "{name}"
        );
    }
}

#[test]
fn one_operand_is_not_a_coalesce_call() {
    assert_eq!(
        reject(&coalesce(vec![reference(1, COUNT)]), &rows()),
        DiagnosticCode::TypeMismatch
    );
}
