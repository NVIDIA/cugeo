// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::fixture as support;
use cugeo_geometry_cuda::{
    Client, ContextOptions, HostGeometry, OperandOrder, PointRegionOperation, Provider,
};

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDA_TEST_LIBRARY; run tools/live_tests.py"]
fn installed_ownership_budgets_and_both_result_forms() {
    let path = std::env::var_os("CUGEO_GEOMETRY_CUDA_TEST_LIBRARY")
        .expect("CUGEO_GEOMETRY_CUDA_TEST_LIBRARY is required");
    let client = unsafe { Client::load(&path, Provider::CudaCpp) }.unwrap();
    assert_eq!(client.build_info().qualification, 1);
    assert!(unsafe { Client::load(&path, Provider::CudaOxide) }.is_err_and(|e| e.status == 8));
    let context = client.context(ContextOptions::default()).unwrap();
    let mut fixture = support::Fixture::new();
    let points = context.upload(&fixture.points()).unwrap();
    let regions = context.upload(&fixture.regions()).unwrap();
    fixture.points[0] = 100.;
    fixture.regions[0] = 100.;
    let (index, _) = context
        .prepare(&regions, &[i64::MIN, i64::MAX], &[1, 1], (2, 3))
        .unwrap();
    let result = context
        .grouped_predicate_counts(
            &points,
            &index,
            PointRegionOperation::Intersects,
            OperandOrder::PointRegion,
        )
        .unwrap();
    let other = client.context(ContextOptions::default()).unwrap();
    assert!(other
        .grouped_predicate_counts(
            &points,
            &index,
            PointRegionOperation::Intersects,
            OperandOrder::PointRegion
        )
        .is_err_and(|e| e.status == 9));
    assert!(result.copy_counts(1).is_err_and(|e| e.status == 2));
    assert!(result.copy_booleans(1024).is_err_and(|e| e.status == 1));
    let paired = context
        .intersects_pairs(&points, &regions, &[0, 1, 1, u64::MAX, 0])
        .unwrap();
    assert_eq!(
        paired.copy_booleans(1024).unwrap(),
        vec![Some(true), Some(true), Some(false), None, Some(false)]
    );
    let (nullable_index, _) = context.prepare(&regions, &[0, 7], &[0, 1], (3, 4)).unwrap();
    let nullable = context
        .grouped_predicate_counts(
            &points,
            &nullable_index,
            PointRegionOperation::Intersects,
            OperandOrder::PointRegion,
        )
        .unwrap();
    let mut rows = nullable.copy_counts(1024).unwrap();
    rows.sort();
    assert_eq!(rows, vec![(None, 2), (Some(7), 2)]);
    let bad = HostGeometry::Points {
        coordinates: &[0.; 3],
        states: &[2],
        dimensions: &[0],
        identity: support::identity(4),
    };
    assert!(context.upload(&bad).is_err_and(|e| e.status == 1));
    let tiny = client
        .context(ContextOptions {
            owned_device_bytes: 1,
            ..Default::default()
        })
        .unwrap();
    assert!(tiny.upload(&fixture.points()).is_err_and(|e| e.status == 2));
    drop(fixture);
    drop(points);
    drop(regions);
    drop(index);
    drop(nullable_index);
    drop(context);
    drop(client);
    let mut rows = result.copy_counts(1024).unwrap();
    rows.sort();
    assert_eq!(rows, vec![(Some(i64::MIN), 2), (Some(i64::MAX), 2)]);
    eprintln!("EXECUTED installed Rust SDK: C++ pair/count outputs, unqualified identity, unavailable oxide, immutable uploads, budgets, wrong owner and result lifetime");
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDA_TEST_LIBRARY; run tools/live_tests.py"]
fn explicit_wkb_srid_uses_requested_identity_and_preserves_default_refusal() {
    use cugeo_geometry_cuda::{raw, HostWkbColumn, HostWkbOffsets, WkbDecodeOptions};
    let path = std::env::var_os("CUGEO_GEOMETRY_CUDA_TEST_LIBRARY")
        .expect("CUGEO_GEOMETRY_CUDA_TEST_LIBRARY is required");
    let client = unsafe { Client::load(&path, Provider::CudaCpp) }.unwrap();
    let context = client.context(ContextOptions::default()).unwrap();
    let mut payload = vec![1];
    payload.extend_from_slice(&0x20000001u32.to_le_bytes());
    payload.extend_from_slice(&4326i32.to_le_bytes());
    payload.extend_from_slice(&1.0f64.to_le_bytes());
    payload.extend_from_slice(&2.0f64.to_le_bytes());
    let offsets = [0, payload.len() as i32];
    let column = HostWkbColumn {
        payload: &payload,
        offsets: HostWkbOffsets::I32(&offsets),
        validity: None,
    };
    for srid in [0, 3857] {
        for postgis_srid in [false, true] {
            let mut identity = support::identity(40);
            identity.srid = srid;
            let mut options = WkbDecodeOptions {
                kind: raw::POINT,
                project_xy: false,
                identity,
                postgis_srid,
                explicit_srid: true,
                row_status: true,
                row_srid: true,
            };
            let decoded = context.decode_wkb_host(&column, &options).unwrap();
            assert_eq!(decoded.geometry.info().unwrap().identity.srid, srid);
            assert_eq!(decoded.outputs.row_srid, [srid]);
            assert_eq!(decoded.outputs.row_status, [raw::WKB_ROW_LITTLE_ENDIAN]);
            assert_eq!(decoded.outputs.report.srid_min, srid);
            assert_eq!(decoded.outputs.report.srid_max, srid);
            options.explicit_srid = false;
            match context.decode_wkb_host(&column, &options) {
                Err(failure) => {
                    assert_eq!(failure.error.status, raw::CRS_MISMATCH);
                    assert_eq!(failure.outputs.row_srid, [4326]);
                    assert_eq!(failure.outputs.row_status, [raw::WKB_ROW_SRID_MISMATCH]);
                }
                Ok(_) => panic!("default decode must refuse the encoded SRID mismatch"),
            }
        }
    }
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDA_TEST_LIBRARY; run tools/live_tests.py"]
fn collection_extract_entry_point_matches_its_mirror() {
    use cugeo_geometry_cuda::raw;
    let path = std::env::var_os("CUGEO_GEOMETRY_CUDA_TEST_LIBRARY")
        .expect("CUGEO_GEOMETRY_CUDA_TEST_LIBRARY is required");
    let library = unsafe { libloading::Library::new(path) }.unwrap();
    let extract = unsafe {
        library.get::<raw::CollectionExtractDevice>(
            b"cugeo_geometry_cuda_geometry_collection_extract_device\0",
        )
    }
    .unwrap();
    let request = raw::CudaGeometryCollectionExtractDesc::new();
    let mut output = 1usize as raw::Handle;
    let mut diagnostic = raw::Diagnostic::new();
    let status = unsafe {
        extract(
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            &request,
            &mut output,
            std::ptr::null_mut(),
            &mut diagnostic,
        )
    };
    assert_eq!(
        (status, diagnostic.status),
        (raw::BAD_DESCRIPTOR, raw::BAD_DESCRIPTOR)
    );
    assert!(output.is_null());
}
