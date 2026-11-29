// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A registered native GeoArrow result declares the family and axes of its
//! GeoArrow type on its source column, as an Arrow producer's GeoArrow
//! column does.

use super::{new_diagnostic, parquet_column_info, RegisteredTable};
use crate::{
    data::c_abi::{
        CUGEO_GEOMETRY_CUDF_AXES_XY, CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOLYGON,
        CUGEO_GEOMETRY_CUDF_FAMILY_POINT, CUGEO_GEOMETRY_CUDF_SUCCESS,
    },
    file_query::ResultGeometryEncoding,
    query_cli::{NativeQueryBootstrap, QuerySession, SessionMemory},
    source::LocalFileCatalog,
};
use std::path::PathBuf;

#[test]
fn wkb_export_bound_covers_nested_headers_and_root_srid_growth() {
    let info = super::CugeoGeometryCudaGeometryInfo {
        kind: super::CUGEO_GEOMETRY_CUDA_WKB,
        rows: 3,
        parts: 1,
        vertices: 1,
        wkb_payload_bytes: 4097,
        ..Default::default()
    };
    assert!(super::exported_wkb_bound(&info) >= 4097 + 3 * 4);
    let large = super::CugeoGeometryCudaGeometryInfo {
        rows: u64::MAX,
        wkb_payload_bytes: u64::MAX,
        ..info
    };
    assert_eq!(super::exported_wkb_bound(&large), u64::MAX);
}

/// The (is_geometry, family mask, axes) of `table`'s column `ordinal`.
fn geometry_facts(table: &RegisteredTable, ordinal: u64) -> (u32, u32, u32) {
    let mut column = parquet_column_info();
    let mut diagnostic = new_diagnostic();
    // SAFETY: the table and initialized outputs are live.
    let status = unsafe {
        (table.0.image.symbols.table_get_source_column_info)(
            table.0.raw,
            ordinal,
            &mut column,
            &mut diagnostic,
        )
    };
    assert_eq!(status, CUGEO_GEOMETRY_CUDF_SUCCESS);
    (
        column.is_geometry,
        column.geometry_family_mask,
        column.geometry_axes,
    )
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn a_registered_geoarrow_result_declares_its_family_and_axes() {
    let parcels = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/region-join/parcels-regions.parquet");
    let mut session = QuerySession::new(
        NativeQueryBootstrap::from_process_env().unwrap(),
        0,
        SessionMemory {
            device_memory_limit_bytes: 0,
            device_allocator: None,
            device_reserve: None,
        },
    )
    .unwrap();
    let mut catalog = LocalFileCatalog::new();
    catalog.insert_file("p", parcels).unwrap();
    for (expression, family) in [
        (
            "ST_Buffer(ST_GeomFromWKB(p_geom), 0.5)",
            CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOLYGON,
        ),
        (
            "ST_Centroid(ST_GeomFromWKB(p_geom))",
            CUGEO_GEOMETRY_CUDF_FAMILY_POINT,
        ),
    ] {
        let result = session
            .execute(
                &format!("SELECT p_id, {expression} AS g FROM p"),
                &catalog,
                ResultGeometryEncoding::GeoArrow,
            )
            .unwrap();
        let table = session.register_result(&result, &[]).unwrap();
        assert_eq!(
            geometry_facts(&table, 1),
            (1, family, CUGEO_GEOMETRY_CUDF_AXES_XY),
            "{expression}"
        );
        assert_eq!(geometry_facts(&table, 0).0, 0);
        let declaration = crate::native_grouped_request::SourceGeometryDeclaration {
            name: "g".into(),
            encoding: "GeoArrow".into(),
            supported_encoding: true,
            families: family,
            axes: CUGEO_GEOMETRY_CUDF_AXES_XY,
            srid: 0,
            edges: 1,
            primary: false,
            crs_state: crate::data::c_abi::CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_OTHER,
            crs_format: crate::data::c_abi::CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_FORMAT_JSON,
            crs: "\"OGC:CRS84\"".into(),
        };
        let labelled = session
            .register_result(&result, &[declaration.clone()])
            .unwrap();
        let mut column = parquet_column_info();
        let mut diagnostic = new_diagnostic();
        // SAFETY: the retained table and initialized output records remain live.
        let status = unsafe {
            (labelled.0.image.symbols.table_get_source_column_info)(
                labelled.0.raw,
                1,
                &mut column,
                &mut diagnostic,
            )
        };
        assert_eq!(status, CUGEO_GEOMETRY_CUDF_SUCCESS);
        assert_eq!(
            super::super::borrowed_bytes(column.geometry_crs).unwrap(),
            declaration.crs.as_bytes()
        );
        assert_eq!(column.geometry_crs_format, declaration.crs_format);
        let too_many = session
            .register_result(&result, &vec![declaration.clone(); 3])
            .unwrap_err();
        assert_eq!(
            too_many.native_status(),
            Some(crate::data::c_abi::CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH)
        );
        for bad in [
            vec![crate::native_grouped_request::SourceGeometryDeclaration {
                crs_state: crate::data::c_abi::CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_NULL,
                ..declaration.clone()
            }],
            vec![declaration.clone(), declaration.clone()],
            vec![crate::native_grouped_request::SourceGeometryDeclaration {
                name: "p_id".into(),
                ..declaration.clone()
            }],
            vec![crate::native_grouped_request::SourceGeometryDeclaration {
                srid: 3857,
                ..declaration.clone()
            }],
            vec![crate::native_grouped_request::SourceGeometryDeclaration {
                crs_format: u32::MAX,
                ..declaration.clone()
            }],
        ] {
            let error = session.register_result(&result, &bad).unwrap_err();
            assert_eq!(
                error.native_status(),
                Some(crate::data::c_abi::CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT)
            );
        }
    }
}
