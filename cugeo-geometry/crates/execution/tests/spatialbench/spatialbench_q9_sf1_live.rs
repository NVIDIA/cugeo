// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

use crate::spatialbench_q9_result as q9_result;

use sha2::{Digest, Sha256};
use std::{path::PathBuf, process::Command};

const EXPECTED: &str = include_str!("../fixtures/spatialbench-q9/sf1-expected.json");
const EXPECTED_TSV: &str = include_str!("../fixtures/spatialbench-q9/sf1-expected.tsv");
// SpatialBench v0.1.0 SF1 building/building.1.parquet; 156,095 is the
// unrelated six-part zone corpus row count.
const SF1_BUILDING_ROWS: u64 = 20_000;

fn required_path(name: &'static str) -> PathBuf {
    std::env::var_os(name)
        .map(PathBuf::from)
        .unwrap_or_else(|| panic!("{name} is required by the Q9 SF1 live gate"))
}

/// Profiled acceptance through the public `cugeo-geometry-query` process. Capturing
/// the command keeps native stage telemetry observable without introducing a
/// Q9-specific product ABI; stdout is parsed as typed TSV and compared as the
/// fixture's `runtime_comparison` states.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY, SPATIALBENCH_BUILDING_PARQUET; run tools/live_tests.py"]
fn profiled_q9_executes_over_sf1_local_file() {
    let expected: serde_json::Value = serde_json::from_str(EXPECTED).unwrap();
    assert_eq!(expected["row_count"], 37);
    assert_eq!(
        expected["runtime_comparison"],
        "Compare integer keys and row order exactly. Parse each preserved float lexeme as binary64. area1, area2 and overlap_area each lie within 8 eps x S^2 of it (backends/cuda/contracts/geometry-overlay.md, Numerics), S the pair's largest coordinate magnitude in backends/cuda/tests/geometry/fixtures/spatialbench-q9-sf1.tsv; iou is the query's binary64 expression over the result's own areas, bit for bit. Do not compare against Rust Display output."
    );
    assert_eq!(
        format!("{:x}", Sha256::digest(EXPECTED_TSV.as_bytes())),
        expected["canonical_tsv_sha256"].as_str().unwrap()
    );
    let building = required_path("SPATIALBENCH_BUILDING_PARQUET");
    assert!(building.is_file(), "Q9 SF1 building input must be a file");

    let sql =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/spatialbench-q9/q9.sql");
    let mapping = format!("building={}", building.display());
    let output = Command::new(env!("CARGO_BIN_EXE_cugeo-geometry-query"))
        .args(["--sql", sql.to_str().unwrap(), "--table", &mapping])
        .env("CUGEO_GEOMETRY_CUDF_QUERY_PROFILE", "1")
        .output()
        .expect("launch cugeo-geometry-query Q9 SF1 acceptance");
    assert!(
        output.status.success(),
        "cugeo-geometry-query failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = std::str::from_utf8(&output.stdout).expect("Q9 TSV is UTF-8");
    let stderr = std::str::from_utf8(&output.stderr).expect("Q9 profile is UTF-8");
    q9_result::assert_sf1_tsv(stdout, EXPECTED_TSV);
    q9_result::assert_complete_profile(stderr, SF1_BUILDING_ROWS, 37);
}
