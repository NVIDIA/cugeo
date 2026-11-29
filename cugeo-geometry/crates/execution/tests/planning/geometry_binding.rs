// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_geometry_execution::{
    data::{
        BoundColumn, BoundGeometryColumn, BoundInput, BoundInputCode, BoundInputColumn, BoundTable,
        GeometryBindingCode, GeometrySourceKind, GeometryValues, HostColumnValues, HostValidity,
        InputId, RowDomain,
    },
    PointBuilder, ZoneBuilder,
};
use cugeo_geometry_plan::{
    Axes, Crs, DataType, Family, Field, FieldId, PropertyState, PropertyValue, ValueType,
};
use std::{collections::BTreeSet, sync::Arc};

fn point(x: f64, y: f64) -> Vec<u8> {
    let mut bytes = vec![1];
    bytes.extend(1_u32.to_le_bytes());
    bytes.extend(x.to_le_bytes());
    bytes.extend(y.to_le_bytes());
    bytes
}

fn points() -> cugeo_geometry_execution::Points {
    let mut builder = PointBuilder::new(4326);
    builder.push(Some(&point(1.0, 2.0))).unwrap();
    builder.push(None).unwrap();
    builder
        .finish()
        .unwrap()
        .declare_validity("current geometry binding", true)
        .unwrap()
}

fn point_type() -> ValueType {
    let mut value_type = ValueType::geometry([Family::Point], true);
    let DataType::Geometry(geometry) = &mut value_type.data else {
        unreachable!()
    };
    geometry.axes = BTreeSet::from([Axes::XY]);
    geometry.may_be_empty = false;
    geometry
        .properties
        .iter_mut()
        .find(|property| property.id == "spatial:crs")
        .unwrap()
        .value = PropertyState::Uniform(Some(PropertyValue::Crs(Crs::Opaque {
        producer: "postgis:srid".into(),
        identity: "4326".into(),
    })));
    value_type
}

fn field(id: u32, name: &str, value_type: ValueType) -> Field {
    Field {
        id: FieldId(id),
        name: name.into(),
        value_type,
    }
}

#[test]
fn geometry_column_binds_the_current_source_directly() {
    let source = points();
    let retained = source.clone();
    let input = InputId::try_new("points").unwrap();
    let rows = Arc::new(RowDomain::try_new("point rows", 2).unwrap());
    let geometry = BoundGeometryColumn::try_new(
        input.clone(),
        field(7, "geom", point_type()),
        rows.clone(),
        GeometryValues::Points(source),
    )
    .unwrap();

    assert_eq!(geometry.input(), &input);
    assert_eq!(geometry.row_domain(), &rows);
    assert_eq!(geometry.values().source_kind(), GeometrySourceKind::Points);
    assert!(geometry
        .values()
        .same_source_owner(&GeometryValues::Points(retained)));
    assert_eq!(geometry.is_valid(0), Some(true));
    assert_eq!(geometry.is_valid(1), Some(false));

    let mismatched_declaration = BoundGeometryColumn::try_new(
        input.clone(),
        field(7, "geom", ValueType::int64(true)),
        rows.clone(),
        GeometryValues::Points(points()),
    )
    .unwrap_err();
    assert_eq!(
        mismatched_declaration.code(),
        GeometryBindingCode::DeclarationMismatch
    );

    let mismatched_rows = BoundGeometryColumn::try_new(
        input,
        field(7, "geom", point_type()),
        Arc::new(RowDomain::try_new("wrong point rows", 1).unwrap()),
        GeometryValues::Points(points()),
    )
    .unwrap_err();
    assert_eq!(
        mismatched_rows.code(),
        GeometryBindingCode::RowCountMismatch
    );
    assert_eq!(mismatched_rows.expected(), Some(1));
    assert_eq!(mismatched_rows.actual(), Some(2));
}

#[test]
fn bound_input_composes_direct_geometry_and_relational_fields() {
    let input = InputId::try_new("points").unwrap();
    let rows = Arc::new(RowDomain::try_new("point rows", 2).unwrap());
    let attribute = BoundColumn::try_new_host(
        rows.clone(),
        ValueType::int64(false),
        HostColumnValues::Int64(Arc::from([10_i64, 20])),
        HostValidity::AllValid,
    )
    .unwrap();
    let table = BoundTable::try_new(
        input.clone(),
        rows.clone(),
        vec![(field(3, "id", ValueType::int64(false)), attribute)],
    )
    .unwrap();
    let geometry = BoundGeometryColumn::try_new(
        input.clone(),
        field(7, "geom", point_type()),
        rows,
        GeometryValues::Points(points()),
    )
    .unwrap();
    let bound = BoundInput::try_new(table, vec![geometry]).unwrap();

    assert!(matches!(
        bound.column(&input, FieldId(3)),
        Some(BoundInputColumn::Attribute(_))
    ));
    assert!(matches!(
        bound.column(&input, FieldId(7)),
        Some(BoundInputColumn::Geometry(_))
    ));
    assert!(bound
        .column(&InputId::try_new("other").unwrap(), FieldId(7))
        .is_none());

    let collision_rows = Arc::new(RowDomain::try_new("collision rows", 2).unwrap());
    let collision_column = BoundColumn::try_new_host(
        collision_rows.clone(),
        ValueType::int64(false),
        HostColumnValues::Int64(Arc::from([10_i64, 20])),
        HostValidity::AllValid,
    )
    .unwrap();
    let collision_table = BoundTable::try_new(
        input.clone(),
        collision_rows.clone(),
        vec![(
            field(7, "attribute with geometry id", ValueType::int64(false)),
            collision_column,
        )],
    )
    .unwrap();
    let collision_geometry = BoundGeometryColumn::try_new(
        input,
        field(7, "geom", point_type()),
        collision_rows,
        GeometryValues::Points(points()),
    )
    .unwrap();
    let collision = BoundInput::try_new(collision_table, vec![collision_geometry]).unwrap_err();
    assert_eq!(collision.code(), BoundInputCode::FieldCollision);
    assert_eq!(collision.field(), Some(FieldId(7)));
}

#[test]
fn bound_input_rejects_mismatched_and_duplicate_geometry() {
    let input = InputId::try_new("points").unwrap();
    let rows = Arc::new(RowDomain::try_new("point rows", 2).unwrap());
    let table = BoundTable::try_new(input.clone(), rows.clone(), vec![]).unwrap();

    let wrong_input = BoundGeometryColumn::try_new(
        InputId::try_new("other").unwrap(),
        field(7, "geom", point_type()),
        rows.clone(),
        GeometryValues::Points(points()),
    )
    .unwrap();
    let error = BoundInput::try_new(table.clone(), vec![wrong_input]).unwrap_err();
    assert_eq!(error.code(), BoundInputCode::GeometryInputMismatch);
    assert_eq!(error.field(), Some(FieldId(7)));

    let rebuilt_rows = Arc::new(RowDomain::try_new("point rows", 2).unwrap());
    let wrong_domain = BoundGeometryColumn::try_new(
        input.clone(),
        field(7, "geom", point_type()),
        rebuilt_rows,
        GeometryValues::Points(points()),
    )
    .unwrap();
    let error = BoundInput::try_new(table.clone(), vec![wrong_domain]).unwrap_err();
    assert_eq!(error.code(), BoundInputCode::GeometryRowDomainMismatch);
    assert_eq!(error.field(), Some(FieldId(7)));

    let geometry = BoundGeometryColumn::try_new(
        input,
        field(7, "geom", point_type()),
        rows,
        GeometryValues::Points(points()),
    )
    .unwrap();
    let error = BoundInput::try_new(table, vec![geometry.clone(), geometry]).unwrap_err();
    assert_eq!(error.code(), BoundInputCode::DuplicateGeometryField);
    assert_eq!(error.field(), Some(FieldId(7)));
}

// Declaration reconciliation: every decoded fact (family, axes, NULL, empty,
// SRID, finite XY, ring closure) must agree with the declared geometry type.

fn polygon(ring: &[(f64, f64)]) -> Vec<u8> {
    let mut bytes = vec![1];
    bytes.extend(3_u32.to_le_bytes());
    bytes.extend(1_u32.to_le_bytes());
    bytes.extend(u32::try_from(ring.len()).unwrap().to_le_bytes());
    for (x, y) in ring {
        bytes.extend(x.to_le_bytes());
        bytes.extend(y.to_le_bytes());
    }
    bytes
}

fn multipolygon(ring: &[(f64, f64)]) -> Vec<u8> {
    let mut bytes = vec![1];
    bytes.extend(6_u32.to_le_bytes());
    bytes.extend(1_u32.to_le_bytes());
    bytes.extend(polygon(ring));
    bytes
}

const SQUARE: [(f64, f64); 5] = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0), (0.0, 0.0)];

fn declared(
    families: impl IntoIterator<Item = Family>,
    nullable: bool,
    may_be_empty: bool,
    srid: Option<i32>,
) -> ValueType {
    let mut value_type = ValueType::geometry(families, nullable);
    let DataType::Geometry(geometry) = &mut value_type.data else {
        unreachable!()
    };
    geometry.may_be_empty = may_be_empty;
    geometry
        .properties
        .iter_mut()
        .find(|property| property.id == "spatial:crs")
        .unwrap()
        .value = match srid {
        Some(srid) => PropertyState::Uniform(Some(PropertyValue::Crs(Crs::Opaque {
            producer: "postgis:srid".into(),
            identity: srid.to_string(),
        }))),
        None => PropertyState::Absent,
    };
    value_type
}

fn assured_points(srid: i32, rows: &[Option<Vec<u8>>]) -> GeometryValues {
    let mut builder = PointBuilder::new(srid);
    for row in rows {
        builder.push(row.as_deref()).unwrap();
    }
    GeometryValues::Points(
        builder
            .finish()
            .unwrap()
            .declare_validity("declaration reconciliation", true)
            .unwrap(),
    )
}

fn assured_zones(srid: i32, rows: &[Option<Vec<u8>>]) -> GeometryValues {
    let mut builder = ZoneBuilder::new(srid);
    for (id, row) in rows.iter().enumerate() {
        builder
            .push(row.as_deref(), Some(i64::try_from(id).unwrap()))
            .unwrap();
    }
    GeometryValues::Zones(
        builder
            .finish()
            .unwrap()
            .declare_validity("declaration reconciliation", true)
            .unwrap(),
    )
}

fn bind(value_type: ValueType, values: GeometryValues) -> Result<(), GeometryBindingCode> {
    let rows = Arc::new(RowDomain::try_new("rows", values.len() as u64).unwrap());
    BoundGeometryColumn::try_new(
        InputId::try_new("input").unwrap(),
        field(1, "geom", value_type),
        rows,
        values,
    )
    .map(|_| ())
    .map_err(|error| error.code())
}

const MISMATCH: Result<(), GeometryBindingCode> = Err(GeometryBindingCode::DeclarationMismatch);

#[test]
fn point_facts_must_reconcile_with_the_declared_geometry_type() {
    let point_only = || declared([Family::Point], true, true, Some(4326));
    let row = || Some(point(1.0, 2.0));

    // Accept: a nullable, may-be-empty XY Point column with NULL and empty rows.
    let empty = Some(point(f64::NAN, f64::NAN));
    assert_eq!(
        bind(
            point_only(),
            assured_points(4326, &[row(), None, empty.clone()])
        ),
        Ok(())
    );
    // Accept: an Unknown CRS reconciles with any SRID; Absent needs SRID 0.
    let mut unknown_crs = point_only();
    let DataType::Geometry(geometry) = &mut unknown_crs.data else {
        unreachable!()
    };
    geometry
        .properties
        .iter_mut()
        .find(|property| property.id == "spatial:crs")
        .unwrap()
        .value = PropertyState::Unknown;
    assert_eq!(bind(unknown_crs, assured_points(3857, &[row()])), Ok(()));
    assert_eq!(
        bind(
            declared([Family::Point], true, true, None),
            assured_points(0, &[row()])
        ),
        Ok(())
    );

    // Wrong family: Points cannot satisfy a Polygon-only declaration.
    assert_eq!(
        bind(
            declared([Family::Polygon], true, true, Some(4326)),
            assured_points(4326, &[row()])
        ),
        MISMATCH
    );
    // Axes: an XYZ Point under an XY-only declaration.
    let mut xyz = vec![1];
    xyz.extend(1001_u32.to_le_bytes());
    for ordinate in [1.0_f64, 2.0, 3.0] {
        xyz.extend(ordinate.to_le_bytes());
    }
    assert_eq!(
        bind(point_only(), assured_points(4326, &[Some(xyz)])),
        MISMATCH
    );
    // NULL in a non-nullable column; empty where empties are not declared.
    assert_eq!(
        bind(
            declared([Family::Point], false, true, Some(4326)),
            assured_points(4326, &[row(), None])
        ),
        MISMATCH
    );
    assert_eq!(
        bind(
            declared([Family::Point], true, false, Some(4326)),
            assured_points(4326, &[row(), empty])
        ),
        MISMATCH
    );
    // SRID: batch SRID differs from the declared CRS, and Absent with SRID 4326.
    assert_eq!(bind(point_only(), assured_points(3857, &[row()])), MISMATCH);
    assert_eq!(
        bind(
            declared([Family::Point], true, true, None),
            assured_points(4326, &[row()])
        ),
        MISMATCH
    );
    // A NONEMPTY Point binds with any XY, NaN and infinities included, as
    // the reference admits it.
    for (x, y) in [
        (f64::NAN, 1.0),
        (1.0, f64::INFINITY),
        (f64::NEG_INFINITY, 0.0),
    ] {
        assert_eq!(
            bind(point_only(), assured_points(4326, &[Some(point(x, y))])),
            Ok(()),
            "({x}, {y})"
        );
    }
    // Validity is a per-operation requirement, not a binding one: undeclared
    // (MISSING) and INVALID-declared versions bind like VALID ones.
    let mut builder = PointBuilder::new(4326);
    builder.push(row().as_deref()).unwrap();
    let undeclared = builder.finish().unwrap();
    let invalid = undeclared.declare_validity("known invalid", false).unwrap();
    assert_eq!(
        bind(point_only(), GeometryValues::Points(undeclared)),
        Ok(())
    );
    assert_eq!(bind(point_only(), GeometryValues::Points(invalid)), Ok(()));
}

#[test]
fn zone_facts_must_reconcile_with_the_declared_geometry_type() {
    let areal = || {
        declared(
            [Family::Polygon, Family::MultiPolygon],
            true,
            true,
            Some(4326),
        )
    };
    let square = || Some(polygon(&SQUARE));

    // Accept: Polygon, MultiPolygon, NULL and empty Polygon rows.
    let mut empty_polygon = vec![1];
    empty_polygon.extend(3_u32.to_le_bytes());
    empty_polygon.extend(0_u32.to_le_bytes());
    let empty = Some(empty_polygon);
    assert_eq!(
        bind(
            areal(),
            assured_zones(
                4326,
                &[square(), Some(multipolygon(&SQUARE)), None, empty.clone()]
            )
        ),
        Ok(())
    );

    // Wrong family: a MultiPolygon row under a Polygon-only declaration, and
    // zones under a Point-only declaration.
    assert_eq!(
        bind(
            declared([Family::Polygon], true, true, Some(4326)),
            assured_zones(4326, &[square(), Some(multipolygon(&SQUARE))])
        ),
        MISMATCH
    );
    assert_eq!(
        bind(
            declared([Family::Point], true, true, Some(4326)),
            assured_zones(4326, &[square()])
        ),
        MISMATCH
    );
    // NULL, empty and SRID against the declaration.
    assert_eq!(
        bind(
            declared([Family::Polygon], false, true, Some(4326)),
            assured_zones(4326, &[square(), None])
        ),
        MISMATCH
    );
    assert_eq!(
        bind(
            declared([Family::Polygon], true, false, Some(4326)),
            assured_zones(4326, &[square(), empty])
        ),
        MISMATCH
    );
    assert_eq!(bind(areal(), assured_zones(3857, &[square()])), MISMATCH);
    // Non-finite coordinates, an open ring and a ring with fewer than 4 points.
    let mut non_finite = SQUARE;
    non_finite[2] = (f64::NAN, 1.0);
    let open = &SQUARE[..4];
    let short = [(0.0, 0.0), (1.0, 0.0), (0.0, 0.0)];
    for ring in [&non_finite[..], open, &short[..]] {
        assert_eq!(
            bind(areal(), assured_zones(4326, &[Some(polygon(ring))])),
            MISMATCH,
            "{ring:?}"
        );
    }
    // An undeclared (MISSING) and an INVALID-declared bowtie bind.
    let mut builder = ZoneBuilder::new(4326);
    let bowtie = [(0.0, 0.0), (1.0, 1.0), (1.0, 0.0), (0.0, 1.0), (0.0, 0.0)];
    builder.push(Some(&polygon(&bowtie)), Some(0)).unwrap();
    let undeclared = builder.finish().unwrap();
    let invalid = undeclared.declare_validity("known invalid", false).unwrap();
    assert_eq!(bind(areal(), GeometryValues::Zones(undeclared)), Ok(()));
    assert_eq!(bind(areal(), GeometryValues::Zones(invalid)), Ok(()));
}

#[test]
fn declared_interpretation_properties_must_match_the_postgis_xy_profile() {
    let row = || Some(point(1.0, 2.0));
    let with = |edit: &dyn Fn(&mut Vec<cugeo_geometry_plan::SemanticProperty>)| {
        let mut value_type = declared([Family::Point], true, true, Some(4326));
        let DataType::Geometry(geometry) = &mut value_type.data else {
            unreachable!()
        };
        edit(&mut geometry.properties);
        value_type
    };
    // A required interpretation property cannot be omitted.
    let missing = with(&|properties| properties.retain(|p| p.id != "spatial:units"));
    assert_eq!(bind(missing, assured_points(4326, &[row()])), MISMATCH);
    // A pinned property cannot take a different value.
    let changed = with(&|properties| {
        properties
            .iter_mut()
            .find(|p| p.id == "spatial:units")
            .unwrap()
            .value = PropertyState::Uniform(Some(PropertyValue::Text("metre".into())));
    });
    assert_eq!(bind(changed, assured_points(4326, &[row()])), MISMATCH);
    for id in ["spatial:crs", "spatial:units"] {
        let changed = with(&|properties| {
            properties
                .iter_mut()
                .find(|p| p.id == id)
                .unwrap()
                .definition_digest = cugeo_geometry_plan::ContentDigest::of(&"changed definition");
        });
        assert_eq!(bind(changed, assured_points(4326, &[row()])), MISMATCH);
    }
    // An additional meaning-affecting property has no interpretation contract.
    let extra = with(&|properties| {
        let mut property = properties[0].clone();
        property.id = "spatial:unreviewed".into();
        properties.push(property);
    });
    assert_eq!(bind(extra, assured_points(4326, &[row()])), MISMATCH);
}
