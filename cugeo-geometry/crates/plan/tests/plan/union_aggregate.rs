// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The ST_Union(geometry) aggregate's binding: result families, nullability
//! and emptiness from the argument type, planar XY results over axes that
//! include XY, and the refusals of a non-Geometry argument, axes without XY
//! and per-value interpretation.

use crate::common::*;
use cugeo_geometry_plan::*;

fn union_over(argument: u32) -> NormalizedPlan {
    let mut p = joined(JoinKind::Inner, true);
    let RelationKind::Aggregate { aggregates, .. } = &mut p.relations[3].kind else {
        unreachable!()
    };
    aggregates.push(AggregateExpr {
        output: FieldId(33),
        name: "union_33".into(),
        aggregate: AggregateKind::UnionGeometry {
            expression: ExprId(argument),
        },
        distinct: false,
        filter: None,
        order: vec![],
    });
    p
}

fn union_type(plan: &CanonicalPlan) -> (GeometryType, bool) {
    let field = plan
        .graph()
        .relations
        .iter()
        .flat_map(|relation| &relation.fields)
        .find(|field| field.field.id == FieldId(33))
        .expect("the union's output field");
    assert!(matches!(field.lineage, FieldLineage::UnionGeometry { .. }));
    let DataType::Geometry(geometry) = &field.field.value_type.data else {
        panic!("ST_Union returns Geometry")
    };
    (geometry.clone(), field.field.value_type.nullable)
}

#[test]
fn polygonal_members_union_into_nullable_possibly_empty_polygons() {
    let mut s = schema(Shape::Relation);
    // Non-nullable members still give NULL for a group with no member row.
    s.inputs[1].fields[0].value_type.nullable = false;
    let (geometry, nullable) = union_type(&bound(&union_over(1), &s));
    assert_eq!(
        geometry.families,
        [Family::Polygon, Family::MultiPolygon].into()
    );
    assert_eq!(geometry.axes, [Axes::XY].into());
    assert!(geometry.may_be_empty);
    assert!(nullable);
}

/// Axes that include XY, such as a WKB source's undeclared axes, reach the
/// planar XY union, whose evaluation refuses Z or M members.
#[test]
fn axes_including_xy_union_into_planar_xy() {
    for axes in [Axes::all(), [Axes::XY, Axes::XYZ].into()] {
        let mut s = schema(Shape::Relation);
        geometry(&mut s, 1).axes = axes.clone();
        let (geometry, nullable) = union_type(&bound(&union_over(1), &s));
        assert_eq!(geometry.axes, [Axes::XY].into(), "{axes:?}");
        assert_eq!(
            geometry.families,
            [Family::Polygon, Family::MultiPolygon].into()
        );
        assert!(geometry.may_be_empty && nullable);
    }
}

#[test]
fn other_members_union_into_any_family() {
    let s = schema(Shape::Relation);
    let (geometry, _) = union_type(&bound(&union_over(0), &s));
    assert_eq!(geometry.families, Family::all());
}

#[test]
fn union_refusals_name_their_class() {
    let s = schema(Shape::Relation);
    assert_eq!(reject(&union_over(3), &s), DiagnosticCode::InvalidAggregate);
    for axes in [[Axes::XYZ].into(), [Axes::XYM, Axes::XYZM].into()] {
        let mut s3 = schema(Shape::Relation);
        geometry(&mut s3, 1).axes = axes;
        assert_eq!(
            reject(&union_over(1), &s3),
            DiagnosticCode::UnsupportedOperation
        );
    }

    let mut per_value = schema(Shape::Relation);
    per_value.inputs[1].fields.push(field(
        2,
        "row_crs",
        ValueType {
            data: DataType::Opaque {
                namespace: "crs".into(),
                name: "reference".into(),
                version: 1,
            },
            nullable: true,
        },
    ));
    property(
        &mut per_value,
        1,
        "spatial:crs",
        PropertyState::PerValue(FieldId(2)),
    );
    let mut p = union_over(1);
    if let RelationKind::Read { fields, .. } = &mut p.relations[1].kind {
        fields.push(ReadField {
            source: FieldId(2),
            output: FieldId(22),
        });
    }
    assert_eq!(reject(&p, &per_value), DiagnosticCode::UnsupportedOperation);
}

/// The one owner of the aggregate's result type, which the binder and every
/// frontend call: polygonal arguments give Polygon or MultiPolygon, any other
/// family any family; always possibly EMPTY and planar XY.
#[test]
fn union_aggregate_type_is_polygonal_only_over_polygonal_members() {
    let typed = |families: &[Family]| {
        let ValueType {
            data: DataType::Geometry(geometry),
            ..
        } = ValueType::geometry(families.iter().copied(), false)
        else {
            unreachable!()
        };
        cugeo_geometry_plan::functions::union_result_type(geometry)
    };
    for families in [
        &[Family::Polygon][..],
        &[Family::MultiPolygon],
        &[Family::Polygon, Family::MultiPolygon],
    ] {
        let result = typed(families);
        assert_eq!(
            result.families,
            [Family::Polygon, Family::MultiPolygon].into(),
            "{families:?}"
        );
        assert!(result.may_be_empty && result.axes == [Axes::XY].into());
    }
    for families in [&[Family::Point][..], &[Family::Polygon, Family::LineString]] {
        assert_eq!(typed(families).families, Family::all(), "{families:?}");
    }
}
