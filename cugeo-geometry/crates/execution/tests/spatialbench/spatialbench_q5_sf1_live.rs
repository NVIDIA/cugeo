// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

use crate::select_profile;
use crate::spatialbench_q5_result as q5_result;

use sha2::{Digest, Sha256};
use std::{path::PathBuf, process::Command};

const SQL: &str = include_str!("../fixtures/spatialbench-q5/q5.sql");
const EXPECTED: &str = include_str!("../fixtures/spatialbench-q5/sf1-expected.json");
const EXPECTED_TSV: &str = include_str!("../fixtures/spatialbench-q5/sf1-expected.tsv");
fn required_path(name: &'static str) -> PathBuf {
    std::env::var_os(name)
        .map(PathBuf::from)
        .unwrap_or_else(|| panic!("{name} is required by the Q5 SF1 live gate"))
}

/// Exact, profiled public `cugeo-geometry-query` acceptance over the two caller-mapped SF1
/// datasets. Before runtime integration it is skipped by default; opting in is
/// deliberately a failing executable specification at the first missing
/// source-role/native-dispatch boundary.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY, SPATIALBENCH_TRIP_PARQUET, SPATIALBENCH_CUSTOMER_PARQUET; run tools/live_tests.py"]
fn exact_profiled_q5_executes_over_sf1_local_files() {
    let expected: serde_json::Value = serde_json::from_str(EXPECTED).unwrap();
    assert_eq!(expected["row_count"], 100);
    assert_eq!(
        format!("{:x}", Sha256::digest(EXPECTED_TSV.as_bytes())),
        expected["canonical_tsv_sha256"].as_str().unwrap()
    );
    assert!(!SQL.contains(".parquet"));
    let trip = required_path("SPATIALBENCH_TRIP_PARQUET");
    let customer = required_path("SPATIALBENCH_CUSTOMER_PARQUET");
    assert!(trip.exists(), "mapped SF1 trip path must exist");
    assert!(customer.exists(), "mapped SF1 customer path must exist");

    let run = |options: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_cugeo-geometry-query"))
            .arg("--sql")
            .arg(
                PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                    .join("tests/fixtures/spatialbench-q5/q5.sql"),
            )
            .arg("--table")
            .arg(format!("trip={}", trip.display()))
            .arg("--table")
            .arg(format!("customer={}", customer.display()))
            .env("CUGEO_GEOMETRY_CUDF_QUERY_PROFILE", "1")
            .args(options)
            .output()
            .expect("spawn cugeo-geometry-query for Q5 SF1")
    };

    // The default route: the generic composition, exact against the oracle.
    let output = run(&[]);
    let stderr = std::str::from_utf8(&output.stderr).expect("Q5 profile/error is UTF-8");
    assert!(
        output.status.success(),
        "Q5 cugeo-geometry-query failed: {stderr}"
    );
    assert_eq!(
        select_profile::fused_per_plan(stderr),
        [Vec::<String>::new()],
        "Q5 must plan once, with no fused stage: {stderr}"
    );
    let stdout = std::str::from_utf8(&output.stdout).expect("Q5 result is UTF-8");
    q5_result::assert_sf1_tsv(stdout, EXPECTED_TSV);
}
