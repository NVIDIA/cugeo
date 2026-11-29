// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

use crate::select_profile;
use crate::spatialbench_q12_result as q12_result;

use sha2::{Digest, Sha256};
use std::{path::PathBuf, process::Command};

const SQL: &str = include_str!("../fixtures/spatialbench-q12/q12.sql");
const EXPECTED: &str = include_str!("../fixtures/spatialbench-q12/sf1-expected.json");
const EXPECTED_TSV: &str = include_str!("../fixtures/spatialbench-q12/sf1-expected.tsv");

fn required_path(name: &'static str) -> PathBuf {
    std::env::var_os(name)
        .map(PathBuf::from)
        .unwrap_or_else(|| panic!("{name} is required by the Q12 SF1 live gate"))
}

/// Exact profiled public-product acceptance over the unchanged SpatialBench
/// Q12 SQL and mapped SF1 trip/building Parquet files, against the checked-in
/// SedonaDB SF1 answer; its byte digest, provenance and comparison contract
/// are pinned in `sf1-expected.json`.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY, SPATIALBENCH_TRIP_PARQUET, SPATIALBENCH_BUILDING_PARQUET; run tools/live_tests.py"]
fn exact_profiled_q12_executes_over_sf1_local_files() {
    let expected: serde_json::Value = serde_json::from_str(EXPECTED).unwrap();
    assert_eq!(expected["row_count"], 100);
    assert_eq!(
        expected["source_csv_sha256"],
        "9ce2f06431a4d08120b0df76b714b8fedb378cb0a191d335067fe9f788992eb4"
    );
    assert_eq!(
        format!("{:x}", Sha256::digest(EXPECTED_TSV.as_bytes())),
        expected["canonical_tsv_sha256"].as_str().unwrap()
    );
    assert!(!SQL.contains(".parquet"));
    let trip = required_path("SPATIALBENCH_TRIP_PARQUET");
    let building = required_path("SPATIALBENCH_BUILDING_PARQUET");
    assert!(trip.exists(), "mapped SF1 trip path must exist");
    assert!(building.exists(), "mapped SF1 building path must exist");

    let run = |options: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_cugeo-geometry-query"))
            .arg("--sql")
            .arg(
                PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                    .join("tests/fixtures/spatialbench-q12/q12.sql"),
            )
            .arg("--table")
            .arg(format!("trip={}", trip.display()))
            .arg("--table")
            .arg(format!("building={}", building.display()))
            .env("CUGEO_GEOMETRY_CUDF_QUERY_PROFILE", "1")
            .args(options)
            .output()
            .expect("spawn cugeo-geometry-query for Q12 SF1")
    };

    // The default route: the KNN_JOIN chain under its group bound, exact
    // against the oracle.
    let output = run(&[]);
    let stderr = std::str::from_utf8(&output.stderr).expect("Q12 profile/error is UTF-8");
    assert!(
        output.status.success(),
        "Q12 cugeo-geometry-query failed: {stderr}"
    );
    assert_eq!(
        select_profile::fused_per_plan(stderr),
        [Vec::<String>::new()],
        "Q12 must plan once, with no fused stage: {stderr}"
    );
    assert_eq!(
        select_profile::demand_strategies_per_plan(stderr),
        [vec!["KNN_GROUP_BOUND"]],
        "Q12's KNN_JOIN must run its group bound: {stderr}"
    );
    let stdout = std::str::from_utf8(&output.stdout).expect("Q12 result is UTF-8");
    q12_result::assert_sf1_tsv(stdout, EXPECTED_TSV);
}
