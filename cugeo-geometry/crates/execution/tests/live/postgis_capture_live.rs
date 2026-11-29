// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Device decode of the captured PostgreSQL geometry columns.
//!
//! Needs the `postgis` feature and `CUGEO_GEOMETRY_CUDA_TEST_LIBRARY`.
use crate::postgis_capture_fixture::{
    answer, family_cases, family_code, planned, resolve, scan, source,
};
use cugeo_geometry_cuda::{
    raw, Client, Consumer, ContextOptions, OperandOrder, PointRegionOperation, PreparedQuery,
    Provider,
};
use cugeo_geometry_execution::postgis::{
    decode_geometry_column, GeometryDecodeError, GeometryDecodeOptions,
};
use cugeo_geometry_execution::postgis::{BatchBounds, PgColumnValues, PostgisScanPlan};
use std::collections::BTreeMap;

fn gpu() -> cugeo_geometry_cuda::Context {
    let path = std::env::var_os("CUGEO_GEOMETRY_CUDA_TEST_LIBRARY")
        .expect("CUGEO_GEOMETRY_CUDA_TEST_LIBRARY names the SDK library");
    // SAFETY: the test library is the trusted SDK under test.
    let client = unsafe { Client::load(path, Provider::CudaCpp) }.unwrap();
    client.context(ContextOptions::default()).unwrap()
}

fn axes(dimension: &str) -> u32 {
    match dimension {
        "" => raw::AXES_MASK_XY,
        "Z" => raw::AXES_MASK_XYZ,
        "M" => raw::AXES_MASK_XYM,
        "ZM" => raw::AXES_MASK_XYZM,
        other => panic!("unknown dimension {other}"),
    }
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDA_TEST_LIBRARY"]
fn postgis_capture_families_decode_on_the_device() {
    let context = gpu();
    for case in family_cases() {
        let name = case["name"].as_str().unwrap();
        let code = family_code(case["geometry_type"].as_str().unwrap());
        let axes = axes(case["dimension"].as_str().unwrap());
        let plan = planned(name);
        let batches = scan(name, &plan, BatchBounds::new(3, 1 << 20).unwrap()).unwrap();
        for (index, batch) in batches.iter().enumerate() {
            let decoded = decode_geometry_column(
                &context,
                &plan,
                batch,
                "geom",
                GeometryDecodeOptions {
                    project_xy: false,
                    row_outputs: true,
                    version: (1000 + u64::from(code), index as u64 + 1),
                },
            )
            .unwrap_or_else(|error| panic!("{name} batch {index}: {error}"));
            let report = decoded.outputs.report;
            let info = decoded.geometry.info().unwrap();
            assert_eq!(info.rows, batch.rows() as u64);
            assert_eq!(info.srid(), 4326);
            assert_eq!(report.row_statuses_final, 1);
            assert_eq!((report.srid_min, report.srid_max), (4326, 4326), "{name}");
            // NULL rows count as XY; every present row has the column's
            // dimension, which the geometry retains.
            assert_eq!(
                report.axes_mask & !raw::AXES_MASK_XY,
                axes & !raw::AXES_MASK_XY
            );
            assert_eq!(info.axes_mask & axes, axes, "{name} axes");
            assert_eq!(
                info.family_mask & (1 << (code - 1)),
                1 << (code - 1),
                "{name}"
            );
            for row in 0..batch.rows() {
                let status = decoded.outputs.row_status[row];
                let srid = decoded.outputs.row_srid[row];
                if batch.columns()[1].is_null(row) {
                    assert_eq!((status, srid), (raw::WKB_ROW_NULL, 0));
                } else {
                    assert_eq!((status, srid), (raw::WKB_ROW_LITTLE_ENDIAN, 4326), "{name}");
                }
            }
        }
    }
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDA_TEST_LIBRARY"]
fn postgis_capture_mixed_srids_fail_closed_as_crs_mismatch() {
    let context = gpu();
    let plan = planned("mixed-srid");
    let batches = scan("mixed-srid", &plan, BatchBounds::default()).unwrap();
    let decode = |plan: &PostgisScanPlan| {
        decode_geometry_column(
            &context,
            plan,
            &batches[0],
            "geom",
            GeometryDecodeOptions {
                project_xy: true,
                row_outputs: true,
                version: (7, 1),
            },
        )
    };
    let Err(GeometryDecodeError::Decode(failure)) = decode(&plan) else {
        panic!("mixed SRIDs decoded");
    };
    assert_eq!(failure.error.status, raw::CRS_MISMATCH, "{}", failure.error);
    assert_eq!(
        failure.outputs.row_status,
        vec![
            raw::WKB_ROW_LITTLE_ENDIAN,
            raw::WKB_ROW_LITTLE_ENDIAN,
            raw::WKB_ROW_SRID_MISMATCH,
            raw::WKB_ROW_NULL,
            raw::WKB_ROW_SRID_MISMATCH
        ]
    );
    // The SRID-0 row is not relabeled as the column SRID.
    assert_eq!(failure.outputs.row_srid, vec![4326, 4326, 3857, 0, 0]);
    assert_eq!(
        (
            failure.outputs.report.first_failure_row,
            failure.outputs.report.failed_rows
        ),
        (2, 2)
    );
    // Declaring the other SRID fails on the other rows.
    let other = resolve("mixed-srid", &source("mixed-srid").with_srid("geom", 3857)).unwrap();
    let Err(GeometryDecodeError::Decode(failure)) = decode(&other) else {
        panic!("mixed SRIDs decoded");
    };
    assert_eq!(failure.error.status, raw::CRS_MISMATCH);
    assert_eq!(failure.outputs.report.first_failure_row, 0);
    assert_eq!(failure.outputs.report.failed_rows, 3);
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDA_TEST_LIBRARY"]
fn postgis_capture_point_in_polygon_counts_match_postgis() {
    let context = gpu();
    let oracle: BTreeMap<i64, i64> = answer("zones")["oracle"]["contains_counts"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| (row[0].as_i64().unwrap(), row[1].as_i64().unwrap()))
        .collect();
    assert!(!oracle.is_empty());

    // The zones side is resident: one batch, one prepared index.
    let zone_plan = planned("zones");
    let zone_batches = scan("zones", &zone_plan, BatchBounds::default()).unwrap();
    assert_eq!(zone_batches.len(), 1);
    let zone_batch = &zone_batches[0];
    let regions = decode_geometry_column(
        &context,
        &zone_plan,
        zone_batch,
        "geom",
        GeometryDecodeOptions {
            project_xy: true,
            row_outputs: false,
            version: (41, 1),
        },
    )
    .unwrap()
    .geometry;
    let PgColumnValues::Int64(keys) = zone_batch.columns()[0].values() else {
        panic!("zone ids");
    };
    let (index, _) = context
        .prepare(&regions, keys, &vec![1; keys.len()], (41, 2))
        .unwrap();

    // The points side is decoded and counted on the device one bounded
    // batch at a time, never concatenated on the host.
    let point_plan = planned("points");
    let mut counts: BTreeMap<i64, i64> = BTreeMap::new();
    for (number, batch) in scan(
        "points",
        &point_plan,
        BatchBounds::new(700, 1 << 20).unwrap(),
    )
    .unwrap()
    .iter()
    .enumerate()
    {
        let points = decode_geometry_column(
            &context,
            &point_plan,
            batch,
            "geom",
            GeometryDecodeOptions {
                project_xy: true,
                row_outputs: false,
                version: (42, number as u64 + 1),
            },
        )
        .unwrap()
        .geometry;
        let result = context
            .execute_prepared(
                &points,
                &index,
                &PreparedQuery {
                    operation: PointRegionOperation::Contains,
                    operand_order: OperandOrder::RegionPoint,
                    consumer: Consumer::CountRows,
                    left: 0..keys.len() as u64,
                },
            )
            .unwrap();
        for (key, count) in result.copy_counts(1 << 20).unwrap() {
            *counts.entry(key.expect("zone keys are valid")).or_default() += count;
        }
    }
    counts.retain(|_, count| *count != 0);
    assert_eq!(counts, oracle);
}
