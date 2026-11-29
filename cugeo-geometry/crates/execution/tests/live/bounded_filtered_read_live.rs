// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

//! A text-filtered Read whose marked row groups exceed the device memory
//! limit, run through `cugeo-geometry-query` under the minimum limit against PostgreSQL's
//! rows.
//!
//! Running every query the `bounded-filtered-read` manifest lists under
//! `cases` under the minimum device memory limit and checking that its
//! filtered read decoded the marked row groups in more than one batch.
//!
//! `wide`'s row groups each decode to about 200 MiB of text, so one fits the
//! limit and the marked ones together do not. Rows compare as multisets.

use std::{fs, path::PathBuf, process::Command};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/bounded-filtered-read")
}

fn sorted(lines: std::str::Lines<'_>) -> Vec<&str> {
    let mut rows: Vec<&str> = lines.collect();
    rows.sort_unstable();
    rows
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn marked_row_groups_over_the_limit_decode_in_batches() {
    let manifest: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(root().join("manifest.json")).unwrap()).unwrap();
    let cases = manifest["cases"].as_array().unwrap();
    assert!(!cases.is_empty(), "the manifest lists no cases");
    let marked = manifest["marked_row_groups"].as_u64().unwrap();
    let limit =
        cugeo_geometry_execution::data::c_abi::CUGEO_GEOMETRY_CUDF_MINIMUM_DEVICE_MEMORY_LIMIT_BYTES;
    let table = format!("wide={}", root().join("wide.parquet").display());
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let sql = root().join(format!("{name}.sql"));
        let output = Command::new(env!("CARGO_BIN_EXE_cugeo-geometry-query"))
            .args(["--sql", sql.to_str().unwrap(), "--table", &table])
            .args(["--device-memory-limit", &limit.to_string()])
            .env("CUGEO_GEOMETRY_CUDF_QUERY_PROFILE", "1")
            .output()
            .expect("launch cugeo-geometry-query");
        let stdout = String::from_utf8(output.stdout).unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            output.status.success(),
            "{name}: cugeo-geometry-query failed: {stderr}"
        );

        let mut lines = stdout.lines();
        assert!(lines.next().is_some(), "{name}: no header row");
        let expected = fs::read_to_string(root().join(format!("{name}.tsv"))).unwrap();
        assert_eq!(
            sorted(lines),
            sorted(expected.lines()),
            "{name}: PostgreSQL's rows"
        );

        let events: Vec<serde_json::Value> = stderr
            .lines()
            .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok())
            .filter(|event| event["stage"] == "parquet_filtered_read")
            .collect();
        let [event] = events.as_slice() else {
            panic!("{name}: expected one parquet_filtered_read event:\n{stderr}");
        };
        assert_eq!(event["row_groups_read"], marked, "{name}: {event}");
        let batches = event["batches"].as_u64().expect("batches");
        assert!(
            batches > 1 && batches <= marked,
            "{name}: the marked row groups decode in several batches: {event}"
        );
    }
}
