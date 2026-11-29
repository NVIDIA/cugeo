// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_geometry_execution::{
    data::{
        BindingSnapshot, BoundColumn, BoundTable, GeometrySourceKind, GeometryValues,
        HostColumnValues, HostValidity, InputId, RowDomain,
    },
    raw_wkb_input::{RawWkbInputPair, RawWkbInputStage, RawWkbValidity},
};
use cugeo_geometry_plan::{
    Axes, Crs, DataType, Family, Field, FieldId, InputSchema, PropertyState, PropertyValue, Shape,
    ValueType,
};
use cugeo_geometry_sql::{compile, CompileOutcome, SqlCatalog, SqlLimits, SqlTable};
use std::{collections::BTreeMap, sync::Arc};

const PREDECODED_SQL: &str = "SELECT b.b_buildingkey AS key, count(*) AS nearby_pickup_count FROM trip t JOIN building b ON ST_DWithin(t.t_pickuploc,b.b_boundary,0.0045) GROUP BY b.b_buildingkey";

fn field(id: u32, name: &str, value_type: ValueType) -> Field {
    Field {
        id: FieldId(id),
        name: name.into(),
        value_type,
    }
}

fn geometry_type(family: Family, srid: i32) -> ValueType {
    let mut value_type = ValueType::geometry([family], true);
    let DataType::Geometry(geometry) = &mut value_type.data else {
        unreachable!()
    };
    geometry.axes = [Axes::XY].into_iter().collect();
    geometry.may_be_empty = true;
    geometry
        .properties
        .iter_mut()
        .find(|property| property.id == "spatial:crs")
        .unwrap()
        .value = PropertyState::Uniform(Some(PropertyValue::Crs(Crs::Opaque {
        producer: "postgis:srid".into(),
        identity: srid.to_string(),
    })));
    value_type
}

fn point_field() -> Field {
    field(10, "t_pickuploc", geometry_type(Family::Point, 4326))
}

fn region_field() -> Field {
    field(20, "b_boundary", geometry_type(Family::Polygon, 4326))
}

fn key_field() -> Field {
    field(21, "b_buildingkey", ValueType::int64(true))
}

fn catalog() -> SqlCatalog {
    let inputs = vec![
        InputSchema {
            name: "trip".into(),
            fields: vec![point_field()],
            shape: Shape::Relation,
            row_domain: "trip-rows".into(),
            active_geometry: Some(FieldId(10)),
            host: None,
        },
        InputSchema {
            name: "building".into(),
            fields: vec![region_field(), key_field()],
            shape: Shape::Relation,
            row_domain: "building-rows".into(),
            active_geometry: Some(FieldId(20)),
            host: None,
        },
    ];
    SqlCatalog {
        version: "raw-wkb-q8-binding-test:1".into(),
        tables: inputs
            .into_iter()
            .map(|declaration| SqlTable {
                schema: "public".into(),
                name: declaration.name.clone(),
                source_types: cugeo_geometry_sql::SqlSourceProfile {
                    text: cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "text"),
                    geometry: cugeo_geometry_sql::SqlTypeKey::new("public", "geometry"),
                }
                .fields(&declaration.fields),
                declaration,
                plain_relation: true,
                geometry_typmods: BTreeMap::new(),
            })
            .collect(),
        ..SqlCatalog::default()
    }
}

fn point(x: f64, y: f64) -> Vec<u8> {
    let mut bytes = vec![1];
    bytes.extend(1_u32.to_le_bytes());
    bytes.extend(x.to_le_bytes());
    bytes.extend(y.to_le_bytes());
    bytes
}

fn polygon(min: f64, max: f64) -> Vec<u8> {
    let mut bytes = vec![1];
    bytes.extend(3_u32.to_le_bytes());
    bytes.extend(1_u32.to_le_bytes());
    bytes.extend(5_u32.to_le_bytes());
    for value in [min, min, max, min, max, max, min, max, min, min] {
        bytes.extend(value.to_le_bytes());
    }
    bytes
}

fn tables(point_rows: u64, keys: &[Option<i64>]) -> (BoundTable, BoundTable) {
    let point_domain = Arc::new(RowDomain::try_new("trip-rows", point_rows).unwrap());
    let point_table =
        BoundTable::try_new(InputId::try_new("trip").unwrap(), point_domain, vec![]).unwrap();

    let region_domain =
        Arc::new(RowDomain::try_new("building-rows", u64::try_from(keys.len()).unwrap()).unwrap());
    let values = keys
        .iter()
        .map(|key| key.unwrap_or_default())
        .collect::<Vec<_>>();
    let validity = keys
        .iter()
        .map(|key| u8::from(key.is_some()))
        .collect::<Vec<_>>();
    let key = BoundColumn::try_new_host(
        region_domain.clone(),
        ValueType::int64(true),
        HostColumnValues::Int64(values.into()),
        HostValidity::bytes(validity),
    )
    .unwrap();
    let region_table = BoundTable::try_new(
        InputId::try_new("building").unwrap(),
        region_domain,
        vec![(key_field(), key)],
    )
    .unwrap();
    (point_table, region_table)
}

fn validity() -> RawWkbValidity<'static> {
    RawWkbValidity::new("same benchmark snapshot under the pinned PostGIS XY profile")
        .point_valid("trip pickup source is PostGIS-valid XY")
        .region_valid("building boundary source is PostGIS-valid XY")
}

#[test]
fn raw_wkb_adapter_reconciles_predecoded_geometry_and_independent_attributes() {
    let sql = catalog();
    let CompileOutcome::Compiled(compiled) = compile(PREDECODED_SQL, &sql, &SqlLimits::default())
    else {
        panic!("predecoded grouped SQL must compile")
    };
    let (point_table, region_table) = tables(3, &[Some(7), None]);
    let key_owner = region_table.column(FieldId(21)).unwrap().owner();
    let key_version = region_table.column(FieldId(21)).unwrap().version();

    // Source byte buffers can disappear after adaptation; the bound inputs own
    // decoded geometry while the original attribute columns retain their owner.
    let inputs = {
        let point_wkb = [point(0.25, 0.25), point(1.25, 1.25), point(9.0, 9.0)];
        let region_wkb = [polygon(0.0, 2.0), polygon(8.0, 10.0)];
        RawWkbInputPair::try_from_wkb(
            point_table,
            point_field(),
            4326,
            point_wkb.iter().map(|wkb| Some(wkb.as_slice())),
            region_table,
            region_field(),
            4326,
            region_wkb.iter().map(|wkb| Some(wkb.as_slice())),
            validity(),
        )
        .unwrap()
    };

    assert_eq!(inputs.point().table().len(), 0);
    assert_eq!(inputs.region().table().len(), 1);
    assert_eq!(
        inputs.region().table().column(FieldId(21)).unwrap().owner(),
        key_owner
    );
    assert_eq!(
        inputs
            .region()
            .table()
            .column(FieldId(21))
            .unwrap()
            .version(),
        key_version
    );
    assert_eq!(
        inputs
            .point()
            .geometry(FieldId(10))
            .unwrap()
            .values()
            .source_kind(),
        GeometrySourceKind::Points
    );
    assert_eq!(
        inputs
            .region()
            .geometry(FieldId(20))
            .unwrap()
            .values()
            .source_kind(),
        GeometrySourceKind::Zones
    );
    assert_eq!(
        inputs
            .region()
            .table()
            .column(FieldId(21))
            .unwrap()
            .validity(),
        &HostValidity::bytes(Arc::<[u8]>::from([1, 0]))
    );

    let snapshot = BindingSnapshot::try_new(
        &compiled.plan,
        &compiled.declarations,
        &sql.semantics,
        inputs.into_inputs(),
    )
    .unwrap();
    assert_eq!(snapshot.inputs().len(), 2);
    snapshot.validate_plan(&compiled.plan).unwrap();
    snapshot.validate_current(snapshot.inputs()).unwrap();
}

#[test]
fn decode_and_alignment_failures_identify_the_source_before_execution() {
    let (point_table, region_table) = tables(2, &[Some(7)]);
    let malformed = [point(0.0, 0.0), vec![1, 1, 0]];
    let regions = [polygon(0.0, 1.0)];
    let error = RawWkbInputPair::try_from_wkb(
        point_table,
        point_field(),
        4326,
        malformed.iter().map(|wkb| Some(wkb.as_slice())),
        region_table,
        region_field(),
        4326,
        regions.iter().map(|wkb| Some(wkb.as_slice())),
        validity(),
    )
    .unwrap_err();
    assert_eq!(error.stage(), RawWkbInputStage::PointDecode);
    assert_eq!(error.row(), Some(1));
    assert!(error.detail().contains("Truncated WKB"));

    let (point_table, region_table) = tables(2, &[Some(7)]);
    let points = [point(0.0, 0.0)];
    let error = RawWkbInputPair::try_from_wkb(
        point_table,
        point_field(),
        4326,
        points.iter().map(|wkb| Some(wkb.as_slice())),
        region_table,
        region_field(),
        4326,
        regions.iter().map(|wkb| Some(wkb.as_slice())),
        validity(),
    )
    .unwrap_err();
    assert_eq!(error.stage(), RawWkbInputStage::PointGeometryBinding);
    assert!(error.detail().contains("expected 2, actual 1"));
}

#[test]
fn empty_validity_provenance_is_not_inferred_from_successful_decode() {
    let (point_table, region_table) = tables(1, &[Some(7)]);
    let points = [point(0.0, 0.0)];
    let regions = [polygon(0.0, 1.0)];
    let error = RawWkbInputPair::try_from_wkb(
        point_table,
        point_field(),
        4326,
        points.iter().map(|wkb| Some(wkb.as_slice())),
        region_table,
        region_field(),
        4326,
        regions.iter().map(|wkb| Some(wkb.as_slice())),
        RawWkbValidity::new("profile")
            .point_valid("")
            .region_valid("region valid"),
    )
    .unwrap_err();
    assert_eq!(error.stage(), RawWkbInputStage::PointValidityDeclaration);
}

#[test]
fn undeclared_columns_compose_as_missing_and_declared_ones_as_valid() {
    let geometry = |inputs: &RawWkbInputPair, region: bool| {
        let (input, id) = if region {
            (inputs.region(), FieldId(20))
        } else {
            (inputs.point(), FieldId(10))
        };
        match input.geometry(id).unwrap().values() {
            GeometryValues::Points(points) => points.assurance_reason().map(str::to_owned),
            GeometryValues::Zones(zones) => zones.assurance_reason().map(str::to_owned),
        }
    };
    for (validity, point_reason, region_reason) in [
        (RawWkbValidity::new("profile"), None, None),
        (
            RawWkbValidity::new("profile").region_valid("region valid"),
            None,
            Some("region valid"),
        ),
        (
            RawWkbValidity::new("profile").point_valid("point valid"),
            Some("point valid"),
            None,
        ),
    ] {
        let (point_table, region_table) = tables(1, &[Some(7)]);
        let points = [point(0.0, 0.0)];
        let regions = [polygon(0.0, 1.0)];
        let inputs = RawWkbInputPair::try_from_wkb(
            point_table,
            point_field(),
            4326,
            points.iter().map(|wkb| Some(wkb.as_slice())),
            region_table,
            region_field(),
            4326,
            regions.iter().map(|wkb| Some(wkb.as_slice())),
            validity,
        )
        .unwrap();
        assert_eq!(geometry(&inputs, false).as_deref(), point_reason);
        assert_eq!(geometry(&inputs, true).as_deref(), region_reason);
    }
}

#[test]
fn profile_assurance_provenance_must_be_bounded_and_nonempty() {
    let oversized = "p".repeat(4097);
    for profile in ["", "   ", oversized.as_str()] {
        let (point_table, region_table) = tables(1, &[Some(7)]);
        let points = [point(0.0, 0.0)];
        let regions = [polygon(0.0, 1.0)];
        let error = RawWkbInputPair::try_from_wkb(
            point_table,
            point_field(),
            4326,
            points.iter().map(|wkb| Some(wkb.as_slice())),
            region_table,
            region_field(),
            4326,
            regions.iter().map(|wkb| Some(wkb.as_slice())),
            RawWkbValidity::new(profile)
                .point_valid("point valid")
                .region_valid("region valid"),
        )
        .unwrap_err();
        assert_eq!(error.stage(), RawWkbInputStage::ProfileDeclaration);
    }
}
