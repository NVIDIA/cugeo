// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

//! A source column no canonical type describes (GeoArrow `point` encoding,
//! a UTC-adjusted timestamp, a list) is discovered as opaque:
//! a query that never references it runs unchanged, and only a query that
//! does reference it fails.

use crate::failure_codes;
use cugeo_geometry_execution::failure::RefusalClass;

use cugeo_geometry_execution::{
    file_query::{FileQueryStage, RejectionLayer},
    query_cli::{execute_local_file_query, write_tsv, LocalFileQueryRequest, NativeQueryBootstrap},
    source::LocalFileCatalog,
};
use failure_codes::{codes, Codes};
use std::{fs, path::PathBuf};

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn request(sql: &str, zone: PathBuf) -> LocalFileQueryRequest {
    let fixtures = fixtures();
    let mut file_catalog = LocalFileCatalog::new();
    file_catalog
        .insert_file(
            "trip",
            fixtures.join("spatialbench-streamed-top-k/trip.parquet"),
        )
        .unwrap();
    file_catalog.insert_file("zone", zone).unwrap();
    LocalFileQueryRequest {
        sql: sql.to_owned(),
        sql_path: fixtures.join("spatialbench-q4/q4.sql"),
        file_catalog,
    }
}

fn tsv(sql: &str, zone: PathBuf, bootstrap: &NativeQueryBootstrap) -> String {
    let result = execute_local_file_query(&request(sql, zone), bootstrap).unwrap();
    let mut tsv = Vec::new();
    write_tsv(&result, &mut tsv).unwrap();
    String::from_utf8(tsv).unwrap()
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn unreferenced_opaque_columns_do_not_reject_the_source() {
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let fixtures = fixtures();
    let q4 = fs::read_to_string(fixtures.join("spatialbench-q4/q4.sql")).unwrap();
    let plain = fixtures.join("spatialbench-streamed-top-k/zone.parquet");
    let odd = fixtures.join("odd-columns/zone.parquet");
    let expected = tsv(&q4, plain, &bootstrap);
    assert!(expected.lines().count() > 1);
    assert_eq!(tsv(&q4, odd.clone(), &bootstrap), expected);

    // Q4 groups by z_name; grouping by an opaque column instead fails at
    // type admission. A local nanosecond timestamp reads as a canonical
    // microsecond Timestamp, so grouping by it is admitted.
    let by_seen_ns = q4.replace("z.z_name", "z.z_seen_ns");
    assert!(execute_local_file_query(&request(&by_seen_ns, odd.clone()), &bootstrap).is_ok());
    for column in ["z_centroid", "z_seen_utc", "z_tags"] {
        let referenced = q4.replace("z.z_name", &format!("z.{column}"));
        assert_ne!(referenced, q4);
        let error =
            execute_local_file_query(&request(&referenced, odd.clone()), &bootstrap).unwrap_err();
        assert_eq!(
            codes(&error),
            Some(Codes {
                stage: FileQueryStage::SqlCompilation,
                layer: RejectionLayer::Frontend,
                native_status: None,
                refusal_class: Some(RefusalClass::UnsupportedMeaning),
            }),
            "{column}: {error}"
        );
        // The refusal names the grouping admission it lacks.
        assert!(
            error.to_string().contains("grouping is admitted"),
            "{column}: {error}"
        );
    }
}
