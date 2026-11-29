// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Searched CASE over geometry arms: the result is one geometry type that
//! covers both arms, a NULL arm selects no value, and arms the canonical
//! types cannot unify are a capability gap, not an invalid query.
//! PostgreSQL types `CASE WHEN b THEN g1 ELSE g2 END` as geometry for any two
//! geometry arms (typmods dropped), allows NULL arms, resolves geometry with
//! geography to geography, and rejects geometry with int4, float8 or text
//! ("CASE types ... cannot be matched").
use crate::common;
use common::*;
use cugeo_geometry_plan::{catalog::Operation, *};

pub(super) const FLAG: u32 = 10;
pub(super) const OTHER_FLAG: u32 = 11;
pub(super) const POINT: u32 = 12;
pub(super) const POLYGON: u32 = 13;
pub(super) const COUNT: u32 = 14;
pub(super) const EXACT_POINT: u32 = 15;
pub(super) const EXACT_POLYGON: u32 = 16;

pub(super) fn geometry_type(
    families: impl IntoIterator<Item = Family>,
    nullable: bool,
    may_be_empty: bool,
) -> ValueType {
    let mut value_type = ValueType::geometry(families, nullable);
    let DataType::Geometry(geometry) = &mut value_type.data else {
        unreachable!()
    };
    geometry.may_be_empty = may_be_empty;
    value_type
}

pub(super) fn rows() -> SchemaSnapshot {
    SchemaSnapshot {
        version: "case-geometry:1".into(),
        inputs: vec![InputSchema {
            name: "rows".into(),
            fields: vec![
                field(0, "b", ValueType::boolean(true)),
                field(1, "c", ValueType::boolean(true)),
                field(2, "point", ValueType::geometry([Family::Point], true)),
                field(3, "polygon", ValueType::geometry([Family::Polygon], true)),
                field(4, "count", ValueType::int32(true)),
                field(
                    5,
                    "exact_point",
                    geometry_type([Family::Point], false, false),
                ),
                field(
                    6,
                    "exact_polygon",
                    geometry_type([Family::Polygon], false, false),
                ),
            ],
            shape: Shape::Relation,
            row_domain: "rows".into(),
            active_geometry: None,
            host: None,
        }],
        ..Default::default()
    }
}

/// `SELECT <expression 0> FROM rows`, the fields of `rows` as 10..=16.
pub(super) fn project(mut expressions: Vec<Expression>) -> NormalizedPlan {
    expressions.sort_by_key(|e| e.id);
    NormalizedPlan {
        schema_digest: cugeo_geometry_plan::plan_schema_digest(),
        relations: vec![
            read(
                0,
                "rows",
                &(0..7).map(|f| (f, f + FLAG)).collect::<Vec<_>>(),
            ),
            relation(
                1,
                RelationKind::Project {
                    input: RelationId(0),
                    expressions: vec![named(30, "value", 0)],
                },
            ),
        ],
        expressions,
        root: Root::Relation {
            relation: RelationId(1),
        },
    }
}

pub(super) fn null(id: u32, value_type: ValueType) -> Expression {
    expression(
        id,
        ExprKind::Literal {
            value: Literal::Null,
            value_type,
        },
    )
}

/// `CASE WHEN field(condition) THEN 1 ELSE 2 END` over the given arms.
fn case(mut arms: Vec<Expression>, condition: u32) -> NormalizedPlan {
    arms.push(reference(3, condition));
    arms.push(call(0, "core:case_when", &[3, 1, 2]));
    project(arms)
}

fn result_type(plan: &CanonicalPlan) -> (String, ValueType) {
    let graph = plan.graph();
    let BoundRelationKind::Project { expressions, .. } = &graph.relations[1].kind else {
        panic!("projection")
    };
    let root = &graph.expressions[expressions[0].0 as usize];
    let BoundExprKind::Call {
        operation: Operation::CaseWhen,
        overload,
        ..
    } = &root.kind
    else {
        panic!("a CASE root")
    };
    (overload.clone(), root.value_type.clone())
}

pub(super) fn geometry_of(value_type: &ValueType) -> &GeometryType {
    let DataType::Geometry(geometry) = &value_type.data else {
        panic!("a geometry result: {value_type:?}")
    };
    geometry
}

#[test]
fn guarded_geometry_call_binds_as_nullable_geometry() {
    let plan = case(
        vec![
            reference(4, POLYGON),
            call(1, "spatial:centroid", &[4]),
            null(2, ValueType::geometry([Family::Point], true)),
        ],
        FLAG,
    );
    let plan = bound(&plan, &rows());
    let (overload, value_type) = result_type(&plan);
    assert_eq!(overload, "searched_geometry");
    assert!(value_type.nullable);
    assert_eq!(
        geometry_of(&value_type).families,
        [Family::Point].into(),
        "the NULL arm selects no value, so only the Centroid family remains"
    );
}

#[test]
fn arm_families_axes_and_emptiness_combine() {
    let mut line = ValueType::geometry([Family::LineString], true);
    let DataType::Geometry(geometry) = &mut line.data else {
        unreachable!()
    };
    geometry.axes = [Axes::XYZ].into();
    let mut schema = rows();
    schema.inputs[0].fields[3].value_type = line;
    let plan = case(vec![reference(1, POINT), reference(2, POLYGON)], FLAG);
    let (overload, value_type) = result_type(&bound(&plan, &schema));
    let geometry = geometry_of(&value_type);
    assert_eq!(overload, "searched_geometry");
    assert_eq!(
        geometry.families,
        [Family::Point, Family::LineString].into()
    );
    assert_eq!(geometry.axes, [Axes::XY, Axes::XYZ].into());
    assert!(geometry.may_be_empty);
}

#[test]
fn result_may_be_empty_when_either_arm_may_be() {
    for (then_arm, else_arm, may_be_empty, nullable) in [
        (EXACT_POINT, EXACT_POLYGON, false, false),
        (EXACT_POINT, POLYGON, true, true),
        (POINT, EXACT_POLYGON, true, true),
    ] {
        let plan = case(vec![reference(1, then_arm), reference(2, else_arm)], FLAG);
        let (_, value_type) = result_type(&bound(&plan, &rows()));
        assert_eq!(
            (geometry_of(&value_type).may_be_empty, value_type.nullable),
            (may_be_empty, nullable),
            "{then_arm} / {else_arm}"
        );
    }
}

#[test]
fn null_arms_in_either_position_or_both_are_geometry() {
    let any_geometry = || null(1, ValueType::geometry(Family::all(), true));
    let any_geometry_else = || null(2, ValueType::geometry(Family::all(), true));
    for (name, then_arm, else_arm, families) in [
        (
            "NULL then",
            any_geometry(),
            reference(2, POLYGON),
            Some([Family::Polygon].into()),
        ),
        (
            "NULL else",
            reference(1, POLYGON),
            any_geometry_else(),
            Some([Family::Polygon].into()),
        ),
        ("all NULL", any_geometry(), any_geometry_else(), None),
    ] {
        let plan = case(vec![then_arm, else_arm], FLAG);
        let (overload, value_type) = result_type(&bound(&plan, &rows()));
        assert_eq!(overload, "searched_geometry", "{name}");
        assert!(value_type.nullable, "{name}");
        if let Some(families) = families {
            assert_eq!(geometry_of(&value_type).families, families, "{name}");
        } else {
            geometry_of(&value_type);
        }
    }
}

#[test]
fn nested_whens_keep_priority_and_combine_every_arm() {
    let plan = project(vec![
        reference(4, FLAG),
        reference(5, OTHER_FLAG),
        reference(6, POINT),
        reference(7, POLYGON),
        null(8, ValueType::geometry([Family::Point], true)),
        call(2, "core:case_when", &[5, 7, 8]),
        call(0, "core:case_when", &[4, 6, 2]),
    ]);
    let (overload, value_type) = result_type(&bound(&plan, &rows()));
    assert_eq!(overload, "searched_geometry");
    assert_eq!(
        geometry_of(&value_type).families,
        [Family::Point, Family::Polygon].into()
    );
    assert!(value_type.nullable);
}

#[test]
fn restored_wire_replays_the_geometry_case() {
    let plan = bound(
        &case(vec![reference(1, POINT), reference(2, POLYGON)], FLAG),
        &rows(),
    );
    match restore(
        &plan.to_wire(),
        &rows(),
        &SemanticEnvironment::default(),
        &CompilerLimits::default(),
    ) {
        BindingOutcome::Bound { plan: restored, .. } => assert_eq!(restored.graph(), plan.graph()),
        outcome => panic!("restore failed: {outcome:#?}"),
    }
}

/// A capability gap: PostgreSQL accepts these queries, the canonical types
/// cannot express their result.
#[test]
fn arms_the_canonical_types_cannot_unify_are_unsupported_constructs() {
    let mut other_crs = rows();
    let DataType::Geometry(geometry) = &mut other_crs.inputs[0].fields[3].value_type.data else {
        unreachable!()
    };
    geometry
        .properties
        .iter_mut()
        .find(|property| property.id == "spatial:crs")
        .unwrap()
        .value = PropertyState::Uniform(Some(PropertyValue::Crs(Crs::Authority {
        authority: "EPSG".into(),
        code: "4326".into(),
        definition_version: "fixture".into(),
    })));
    let mut geography = rows();
    geography.inputs[0].fields[3].value_type.data =
        DataType::Geography(GeometryType::planar([Family::Polygon]));
    let mut both_geography = geography.clone();
    both_geography.inputs[0].fields[2].value_type.data =
        DataType::Geography(GeometryType::planar([Family::Point]));
    let mut bytes = rows();
    bytes.inputs[0].fields[2].value_type = ValueType::binary(true);
    bytes.inputs[0].fields[3].value_type = ValueType::binary(true);
    let mut geometry_with_bytes = rows();
    geometry_with_bytes.inputs[0].fields[2].value_type = ValueType::binary(true);
    let mut geography_with_bytes = rows();
    geography_with_bytes.inputs[0].fields[2].value_type = ValueType::binary(true);
    geography_with_bytes.inputs[0].fields[3].value_type.data =
        DataType::Geography(GeometryType::planar([Family::Polygon]));
    for (name, schema) in [
        ("arms with different CRS", &other_crs),
        ("geometry with geography", &geography),
        ("geography with geography", &both_geography),
        ("bytea with bytea", &bytes),
        ("bytea with geometry", &geometry_with_bytes),
        ("bytea with geography", &geography_with_bytes),
    ] {
        let plan = case(vec![reference(1, POINT), reference(2, POLYGON)], FLAG);
        assert_eq!(
            reject(&plan, schema),
            DiagnosticCode::UnsupportedConstruct,
            "{name}"
        );
    }
}

/// A NULL arm selects no value, so its own (absent) CRS must not conflict
/// with the other arm's declared CRS.
#[test]
fn a_null_arm_does_not_contribute_its_crs() {
    let mut schema = rows();
    let DataType::Geometry(polygon) = &mut schema.inputs[0].fields[3].value_type.data else {
        unreachable!()
    };
    polygon
        .properties
        .iter_mut()
        .find(|property| property.id == "spatial:crs")
        .unwrap()
        .value = PropertyState::Uniform(Some(PropertyValue::Crs(Crs::Authority {
        authority: "EPSG".into(),
        code: "4326".into(),
        definition_version: "fixture".into(),
    })));
    let column = schema.inputs[0].fields[3].value_type.clone();
    let any_geometry = null(2, ValueType::geometry(Family::all(), true));
    for arms in [
        vec![reference(1, POLYGON), any_geometry.clone()],
        vec![
            null(1, ValueType::geometry(Family::all(), true)),
            reference(2, POLYGON),
        ],
    ] {
        let (overload, value_type) = result_type(&bound(&case(arms, FLAG), &schema));
        assert_eq!(overload, "searched_geometry");
        assert_eq!(value_type.data, column.data);
        assert!(value_type.nullable);
    }
}

/// The geometry type of arms the frontend tracks as it builds nested CASEs:
/// a NULL arm leaves the other arm's type alone.
#[test]
fn arm_type_helper_skips_null_arms() {
    let polygon = GeometryType::planar([Family::Polygon]);
    let point = GeometryType::planar([Family::Point]);
    let both = functions::case_geometry_type(&polygon, false, &point, false).unwrap();
    assert_eq!(both.families, [Family::Point, Family::Polygon].into());
    assert_eq!(
        functions::case_geometry_type(&polygon, false, &point, true).unwrap(),
        polygon
    );
    assert_eq!(
        functions::case_geometry_type(&polygon, true, &point, false).unwrap(),
        point
    );
}

/// A CRS the rows decide (one-argument ST_GeomFromWKB) in either arm leaves
/// the CASE's CRS to its rows, whatever the other arm declares; arms that
/// declare different CRSs stay unrepresentable.
#[test]
fn a_row_decided_arm_crs_leaves_the_case_crs_to_its_rows() {
    let rows = GeometryType::planar([Family::Polygon]).with_crs(PropertyState::Unknown);
    let absent = GeometryType::planar([Family::Point]);
    let wgs84 = GeometryType::planar([Family::Point]).with_crs(PropertyState::Uniform(Some(
        PropertyValue::Crs(Crs::Opaque {
            producer: "postgis:srid".into(),
            identity: "4326".into(),
        }),
    )));
    let crs = |geometry: &GeometryType| {
        geometry
            .properties
            .iter()
            .find(|property| property.id == "spatial:crs")
            .unwrap()
            .value
            .clone()
    };
    for (then_type, else_type) in [
        (&rows, &absent),
        (&absent, &rows),
        (&rows, &wgs84),
        (&rows, &rows),
    ] {
        let joined = functions::case_geometry_type(then_type, false, else_type, false).unwrap();
        assert_eq!(crs(&joined), PropertyState::Unknown);
        assert_eq!(
            joined.families,
            [Family::Point, Family::Polygon]
                .into_iter()
                .filter(|family| {
                    then_type.families.contains(family) || else_type.families.contains(family)
                })
                .collect()
        );
    }
    assert!(functions::case_geometry_type(&absent, false, &wgs84, false).is_err());
    let mut other_units = rows.clone();
    for property in &mut other_units.properties {
        if property.id == "spatial:units" {
            property.value = PropertyState::Uniform(Some(PropertyValue::Text("metre".into())));
        }
    }
    assert!(functions::case_geometry_type(&other_units, false, &absent, false).is_err());
}

/// Invalid meaning: PostgreSQL rejects these queries.
#[test]
fn arms_postgresql_rejects_are_type_mismatches() {
    let integer_null = null(2, ValueType::int32(true));
    let float_null = null(2, ValueType::float64(true));
    for (name, plan) in [
        (
            "geometry with int4",
            case(vec![reference(1, POINT), reference(2, COUNT)], FLAG),
        ),
        (
            "int4 with geometry",
            case(vec![reference(1, COUNT), reference(2, POINT)], FLAG),
        ),
        (
            "geometry with a typed int4 NULL",
            case(vec![reference(1, POINT), integer_null], FLAG),
        ),
        (
            "geometry with a typed float8 NULL",
            case(vec![reference(1, POINT), float_null], FLAG),
        ),
        (
            "geometry with a non-Boolean condition",
            case(vec![reference(1, POINT), reference(2, POLYGON)], COUNT),
        ),
        (
            "geometry condition",
            case(vec![reference(1, POINT), reference(2, POLYGON)], POINT),
        ),
    ] {
        assert_eq!(
            reject(&plan, &rows()),
            DiagnosticCode::TypeMismatch,
            "{name}"
        );
    }
}
