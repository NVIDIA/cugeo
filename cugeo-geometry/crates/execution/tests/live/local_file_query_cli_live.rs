// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

use cugeo_geometry_execution::{
    query_cli::{execute_local_file_query, write_tsv, LocalFileQueryRequest, NativeQueryBootstrap},
    source::LocalFileCatalog,
};
use std::{fs, path::PathBuf};

fn fixture_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/spatialbench-q8-local-files")
}

fn expected_rows() -> Vec<crate::spatialbench_q8_data::ResultRow> {
    let mut rows = crate::spatialbench_q8_data::fixture();
    for building in &mut rows.buildings {
        if building.name.is_none() {
            building.name = Some("Unnamed".to_owned());
        }
    }
    crate::spatialbench_q8_data::cpu_oracle(&rows, crate::spatialbench_q8_data::LIMIT).unwrap()
}

/// Tiny checked-in Parquet seam for the complete public command composition.
///
/// Ordinary test runs report this as ignored. `tools/live_tests.py` (or
/// `--include-ignored`) runs it with the three documented bootstrap paths
/// (plus the optional backend digest pin).
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn checked_in_spatialbench_files_execute_through_the_cli_orchestrator() {
    let root = fixture_root();
    let sql_path = root.join("q8.sql");
    let sql = fs::read_to_string(&sql_path).unwrap();
    assert!(!sql.contains(".parquet"));
    let mut file_catalog = LocalFileCatalog::new();
    file_catalog
        .insert_file("trip", root.join("trip.parquet"))
        .unwrap();
    file_catalog
        .insert_file("building", root.join("building-nonnull.parquet"))
        .unwrap();
    let request = LocalFileQueryRequest {
        sql,
        sql_path,
        file_catalog,
    };
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let result = execute_local_file_query(&request, &bootstrap).unwrap();
    let expected = expected_rows();
    let actual = result.columns()[0]
        .int64_values()
        .unwrap()
        .iter()
        .zip(result.columns()[1].text_values().unwrap())
        .zip(result.columns()[2].int64_values().unwrap())
        .map(|((&building_key, name), &nearby_pickup_count)| {
            crate::spatialbench_q8_data::ResultRow {
                building_key,
                name: Some(name.clone()),
                nearby_pickup_count,
            }
        })
        .collect::<Vec<_>>();
    crate::spatialbench_q8_data::validate_result(&actual, &expected).unwrap();
    assert_eq!(result.row_count(), 100);
    assert_eq!(result.columns().len(), 3);

    let mut tsv = Vec::new();
    write_tsv(&result, &mut tsv).unwrap();
    let tsv = String::from_utf8(tsv).unwrap();
    assert!(tsv.starts_with("b_buildingkey\tb_name\tnearby_pickup_count\n"));
    assert_eq!(tsv.lines().count(), result.row_count() as usize + 1);
    drop(result);
    let released = bootstrap.trim_io_pinned_cache(0).unwrap();
    assert!(released > 0, "completed Parquet reads populated the cache");
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn checked_in_files_execute_through_geometry_query() {
    let root = fixture_root();
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_cugeo-geometry-query"))
        .arg("--sql")
        .arg(root.join("q8.sql"))
        .arg("--table")
        .arg(format!("trip={}", root.join("trip.parquet").display()))
        .arg("--table")
        .arg(format!(
            "building={}",
            root.join("building-nonnull.parquet").display()
        ))
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let tsv = String::from_utf8(output.stdout).unwrap();
    let mut lines = tsv.lines();
    assert_eq!(
        lines.next(),
        Some("b_buildingkey\tb_name\tnearby_pickup_count")
    );
    let actual = lines
        .map(|line| {
            let fields = line.split('\t').collect::<Vec<_>>();
            assert_eq!(fields.len(), 3);
            crate::spatialbench_q8_data::ResultRow {
                building_key: fields[0].parse().unwrap(),
                name: Some(fields[1].to_owned()),
                nearby_pickup_count: fields[2].parse().unwrap(),
            }
        })
        .collect::<Vec<_>>();
    crate::spatialbench_q8_data::validate_result(&actual, &expected_rows()).unwrap();
}

// Tier: every merge. The CLI how-to uses the qualifying count from the pinned Q1 oracle.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn documented_trip_count_executes_through_geometry_query() {
    let fixture = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/spatialbench-q1-local-files");
    let oracle: serde_json::Value = serde_json::from_str(include_str!(
        "../fixtures/spatialbench-q1-local-files/q1-expected.json"
    ))
    .unwrap();
    let count = oracle["qualifying_row_count"].as_u64().unwrap();

    let temp = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
    fs::create_dir_all(&temp).unwrap();
    let sql = temp.join(format!("nearby-trips-{}.sql", std::process::id()));
    fs::write(
        &sql,
        "SELECT COUNT(*) AS nearby_trips
FROM trip t
WHERE ST_DWithin(
  ST_GeomFromWKB(t.t_pickuploc),
  ST_GeomFromText('POINT (-111.7610 34.8697)'),
  0.45
)",
    )
    .unwrap();
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_cugeo-geometry-query"))
        .arg("--sql")
        .arg(&sql)
        .arg("--table")
        .arg(format!("trip={}", fixture.join("trip.parquet").display()))
        .output()
        .unwrap();
    fs::remove_file(sql).unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(
        String::from_utf8(output.stdout).unwrap(),
        format!("nearby_trips\n{count}\n")
    );
}
