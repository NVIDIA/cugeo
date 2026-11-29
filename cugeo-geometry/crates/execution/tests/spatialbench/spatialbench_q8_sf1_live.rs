// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

use sha2::{Digest, Sha256};
use std::{path::PathBuf, process::Command};

const EXPECTED: &str = include_str!("../fixtures/spatialbench-q8/sf1-expected.json");
const EXPECTED_TSV: &str = include_str!("../fixtures/spatialbench-q8/sf1-expected.tsv");

fn required_path(name: &'static str) -> PathBuf {
    std::env::var_os(name)
        .map(PathBuf::from)
        .unwrap_or_else(|| panic!("{name} is required by the Q8 SF1 live gate"))
}

/// Exact profiled acceptance for the unchanged SpatialBench Q8 SQL through the
/// public `cugeo-geometry-query` process over mapped SF1 trip/building Parquet. Every
/// output column is an integer or string and the ordering is total, so stdout
/// must equal the checked-in SedonaDB SF1 answer byte for byte.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY, SPATIALBENCH_TRIP_PARQUET, SPATIALBENCH_BUILDING_PARQUET; run tools/live_tests.py"]
fn exact_profiled_q8_executes_over_sf1_local_files() {
    let expected: serde_json::Value = serde_json::from_str(EXPECTED).unwrap();
    assert_eq!(expected["row_count"], 100);
    assert_eq!(
        format!("{:x}", Sha256::digest(EXPECTED_TSV.as_bytes())),
        expected["canonical_tsv_sha256"].as_str().unwrap()
    );
    let trip = required_path("SPATIALBENCH_TRIP_PARQUET");
    let building = required_path("SPATIALBENCH_BUILDING_PARQUET");
    assert!(trip.exists(), "mapped SF1 trip path must exist");
    assert!(building.exists(), "mapped SF1 building path must exist");

    let sql =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/spatialbench-q8/q8.sql");
    let output = Command::new(env!("CARGO_BIN_EXE_cugeo-geometry-query"))
        .arg("--sql")
        .arg(&sql)
        .arg("--table")
        .arg(format!("trip={}", trip.display()))
        .arg("--table")
        .arg(format!("building={}", building.display()))
        .env("CUGEO_GEOMETRY_CUDF_QUERY_PROFILE", "1")
        .output()
        .expect("spawn cugeo-geometry-query for Q8 SF1");
    let stderr = std::str::from_utf8(&output.stderr).expect("Q8 profile/error is UTF-8");
    assert!(
        output.status.success(),
        "Q8 cugeo-geometry-query failed: {stderr}"
    );
    let stdout = std::str::from_utf8(&output.stdout).expect("Q8 result is UTF-8");
    assert_eq!(
        stdout, EXPECTED_TSV,
        "Q8 SF1 result differs from the oracle"
    );
    assert!(
        stderr
            .lines()
            .any(|line| line.contains("\"stage\":\"end_to_end\"")),
        "Q8 SF1 run must emit the complete-query profile"
    );
}
