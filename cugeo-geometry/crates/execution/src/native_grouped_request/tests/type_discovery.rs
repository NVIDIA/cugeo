// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tests of input type discovery: Parquet decimal/timestamp types, decoded region families, absent CRS and
//! unknown CRS held per value.

use super::*;

#[test]
fn parquet_decimal_and_timestamp_discovery_preserve_exact_types() {
    let decimal = ValueType::decimal(15, 5, true);
    assert_eq!(
        discovered_value_type(
            crate::data::c_abi::CUGEO_GEOMETRY_CUDF_SOURCE_DECIMAL,
            CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL,
            true,
            15,
            5,
            CUGEO_GEOMETRY_CUDF_TIME_UNIT_NOT_APPLICABLE,
            CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_NOT_APPLICABLE,
            crate::data::c_abi::value_type_digest(&decimal).unwrap(),
        ),
        Some(decimal)
    );

    let timestamp = ValueType::timestamp(TimeUnit::Millisecond, true);
    assert_eq!(
        discovered_value_type(
            CUGEO_GEOMETRY_CUDF_SOURCE_TIMESTAMP,
            CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP,
            true,
            0,
            0,
            CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND,
            CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_FALSE,
            crate::data::c_abi::value_type_digest(&timestamp).unwrap(),
        ),
        Some(timestamp)
    );

    for (precision, scale) in [(0, 0), (15, -1), (15, 16)] {
        assert!(discovered_value_type(
            crate::data::c_abi::CUGEO_GEOMETRY_CUDF_SOURCE_DECIMAL,
            CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL,
            false,
            precision,
            scale,
            CUGEO_GEOMETRY_CUDF_TIME_UNIT_NOT_APPLICABLE,
            CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_NOT_APPLICABLE,
            CugeoGeometryCudfDigest256 { bytes: [1; 32] },
        )
        .is_none());
    }
    // Native reports an out-of-range decimal as an opaque source column.
    assert!(matches!(
        discovered_value_type(
            crate::data::c_abi::CUGEO_GEOMETRY_CUDF_SOURCE_DECIMAL,
            crate::data::c_abi::CUGEO_GEOMETRY_CUDF_TYPE_OPAQUE,
            true,
            0,
            0,
            CUGEO_GEOMETRY_CUDF_TIME_UNIT_NOT_APPLICABLE,
            CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_NOT_APPLICABLE,
            CugeoGeometryCudfDigest256 { bytes: [1; 32] },
        ),
        Some(ValueType {
            data: DataType::Opaque { .. },
            ..
        })
    ));

    assert!(discovered_value_type(
        5,
        CUGEO_GEOMETRY_CUDF_TYPE_INT64,
        false,
        15,
        5,
        CUGEO_GEOMETRY_CUDF_TIME_UNIT_NOT_APPLICABLE,
        CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_NOT_APPLICABLE,
        CugeoGeometryCudfDigest256 { bytes: [1; 32] },
    )
    .is_none());
    assert!(discovered_value_type(
        CUGEO_GEOMETRY_CUDF_SOURCE_TIMESTAMP,
        CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP,
        true,
        0,
        0,
        CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND,
        CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_FALSE,
        CugeoGeometryCudfDigest256 { bytes: [9; 32] },
    )
    .is_none());
}

#[test]
fn decoded_region_type_preserves_line_and_areal_families() {
    let projection = GroupedInputProjection::new(
        crate::data::InputId::try_new("zone").unwrap(),
        vec![cugeo_geometry_plan::RelationId(1)],
        "zone-rows",
        crate::grouped_request::GroupedInputRole::Regions,
        vec![],
        FieldId(3),
        GeometrySourceEncoding::Wkb,
        ValueType::geometry(
            [
                Family::Point,
                Family::LineString,
                Family::Polygon,
                Family::MultiPoint,
                Family::MultiLineString,
                Family::MultiPolygon,
                Family::GeometryCollection,
            ],
            true,
        ),
        vec![],
    );
    let specialized = specialized_geometry_type(
        &projection.geometries()[0],
        CUGEO_GEOMETRY_CUDA_FAMILY_LINESTRING
            | CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON
            | CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOLYGON,
        CUGEO_GEOMETRY_CUDA_AXES_MASK_XY,
    )
    .unwrap();
    let DataType::Geometry(geometry) = specialized.data else {
        panic!("specialized WKB type must remain geometry")
    };
    assert_eq!(
        geometry.families,
        [Family::LineString, Family::Polygon, Family::MultiPolygon]
            .into_iter()
            .collect()
    );
    assert!(specialized.nullable);
}

#[test]
fn absent_crs_maps_to_the_native_unknown_srid() {
    assert_eq!(
        geometry_srid(&ValueType::geometry([Family::Point], false)).unwrap(),
        0
    );
}

#[test]
fn encoded_per_value_crs_decode_is_a_typed_capability_refusal() {
    let mut value = ValueType::geometry([Family::Point], true);
    let DataType::Geometry(geometry) = &mut value.data else {
        unreachable!()
    };
    geometry
        .properties
        .iter_mut()
        .find(|p| p.id == "spatial:crs")
        .unwrap()
        .value = PropertyState::PerValue(cugeo_geometry_plan::FieldId(7));
    let error = geometry_srid(&value).unwrap_err();
    assert!(error.is_capability_gap());
    assert_eq!(
        error.refusal_class(),
        Some(crate::failure::RefusalClass::MissingCapability)
    );
    assert_eq!(error.sqlstate(), Some("0A000"));
}

#[test]
fn unknown_crs_is_per_value_only_when_records_carry_labels() {
    let crs = |column: &CugeoGeometryCudfParquetColumnInfo| {
        let value = native_geometry_type(
            column,
            [Family::Point].into(),
            [cugeo_geometry_plan::Axes::XY].into(),
        )?;
        let DataType::Geometry(geometry) = value.data else {
            unreachable!()
        };
        Ok::<_, NativeGroupedRequestError>(
            geometry
                .properties
                .into_iter()
                .find(|property| property.id == "spatial:crs")
                .unwrap()
                .value,
        )
    };
    let mut column = parquet_column_info();
    column.is_geometry = 1;
    column.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_BINARY;
    column.source_type = crate::data::c_abi::CUGEO_GEOMETRY_CUDF_SOURCE_BINARY;
    column.geometry_crs_state = crate::data::c_abi::CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_NULL;
    assert_eq!(crs(&column).unwrap(), PropertyState::Absent);
    column.geometry_record_labels = 1;
    assert_eq!(crs(&column).unwrap(), PropertyState::Unknown);
    column.geometry_record_labels = 2;
    assert!(crs(&column).is_err());
    column.geometry_record_labels = 1;
    column.geometry_crs_state = crate::data::c_abi::CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_NONE;
    assert!(crs(&column).is_err());
}
