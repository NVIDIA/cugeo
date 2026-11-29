// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

//! Every ordinary Parquet column type loads, filters, joins, groups and
//! returns natively, and a whole-input `COUNT(*)` reads no column.
//!
//! The `ordinary-columns` fixture queries (Int32 keys, Boolean,
//! Int64, Float64, text, binary, millisecond and microsecond timestamps, with
//! NULLs), `COUNT(*)` over ordinary, zero-row and no-row-group inputs,
//! DISTINCT ordering by selected columns and expressions, and the by-name
//! refusal of a projected column that has no native type.
//!
//! The expected answers were checked against DuckDB 1.4 over the same files.
//! Binary prints as PostgreSQL's bytea hex output; timestamps print as
//! PostgreSQL's ISO text.

use crate::failure_codes;
use cugeo_geometry_execution::failure::RefusalClass;

use cugeo_geometry_execution::{
    file_query::{FileQueryStage, RejectionLayer},
    query_cli::{execute_local_file_query, write_tsv, LocalFileQueryRequest, NativeQueryBootstrap},
    source::LocalFileCatalog,
};
use failure_codes::{codes, Codes};
use std::{path::PathBuf, process::Command};

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn tsv(bootstrap: &NativeQueryBootstrap, sql: &str, tables: &[(&str, &str)]) -> String {
    let mut file_catalog = LocalFileCatalog::new();
    for (name, file) in tables {
        file_catalog
            .insert_file(*name, fixtures().join(file))
            .unwrap();
    }
    let request = LocalFileQueryRequest {
        sql: sql.to_owned(),
        sql_path: fixtures().join("ordinary-columns/generate.py"),
        file_catalog,
    };
    let result = execute_local_file_query(&request, bootstrap)
        .unwrap_or_else(|error| panic!("{sql}: {error}"));
    let mut out = Vec::new();
    write_tsv(&result, &mut out).unwrap();
    String::from_utf8(out).unwrap()
}

const ITEMS: &[(&str, &str)] = &[
    ("items", "ordinary-columns/items.parquet"),
    ("owners", "ordinary-columns/owners.parquet"),
];

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn distinct_selected_ordering_matches_input_model() {
    const CHILD: &str = "SPATIAL_EXECUTION_DISTINCT_ORDER_CHILD";
    const CHUNK_ROWS: &str = "CUGEO_GEOMETRY_CUDF_TEST_SCAN_CHUNK_ROWS";
    const TEST: &str = "ordinary_columns_live::distinct_selected_ordering_matches_input_model";
    if std::env::var_os(CHILD).is_some() {
        let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
        let expected: std::collections::BTreeMap<String, String> = serde_json::from_str(
            include_str!("../fixtures/ordinary-columns/distinct-ordering.json"),
        )
        .unwrap();
        for (sql, expected) in [
            (
                "SELECT DISTINCT i_owner, i_flag FROM items ORDER BY items.i_owner NULLS FIRST, i_flag DESC NULLS LAST",
                &expected["owner_flag"],
            ),
            (
                "SELECT DISTINCT i_owner + 1 AS shifted, i_flag FROM items ORDER BY items.i_owner + 1 NULLS FIRST, i_flag DESC NULLS LAST",
                &expected["shifted_flag"],
            ),
            (
                "SELECT DISTINCT i_owner AS i_key FROM items ORDER BY i_key NULLS FIRST",
                &expected["owner"],
            ),
            (
                "SELECT DISTINCT i_owner::int4 AS i_key FROM items ORDER BY items.i_owner NULLS FIRST",
                &expected["owner"],
            ),
            (
                "SELECT DISTINCT i_owner + 1 AS shifted, i_flag FROM items ORDER BY (items.i_owner + 1)::int4 NULLS FIRST, i_flag DESC NULLS LAST",
                &expected["shifted_flag"],
            ),
            (
                "SELECT DISTINCT i_label AS label, i_owner AS owner FROM items ORDER BY items.i_label::text NULLS FIRST, owner",
                &expected["label_owner"],
            ),
            (
                "WITH c AS (SELECT i_label::varchar AS label, i_owner AS owner FROM items) SELECT DISTINCT label, owner FROM (SELECT * FROM c) d ORDER BY d.label::varchar NULLS FIRST, owner",
                &expected["label_owner"],
            ),
        ] {
            assert_eq!(tsv(&bootstrap, sql, ITEMS), expected.as_str(), "{sql}");
        }
        return;
    }
    for chunk_rows in [None, Some("2")] {
        let mut command = Command::new(std::env::current_exe().unwrap());
        command
            .args([
                TEST,
                "--exact",
                "--include-ignored",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(CHILD, "1")
            .env("CUGEO_GEOMETRY_CUDF_QUERY_PROFILE", "1");
        match chunk_rows {
            Some(rows) => {
                command.env(CHUNK_ROWS, rows);
            }
            None => {
                command.env_remove(CHUNK_ROWS);
            }
        }
        let output = command.output().unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            output.status.success(),
            "chunk rows {chunk_rows:?}: {stderr}"
        );
        let chunks: Vec<u64> = stderr
            .lines()
            .filter(|line| line.contains("\"operator\":\"stage_program\""))
            .map(|line| {
                serde_json::from_str::<serde_json::Value>(line).unwrap()["input_chunks"]
                    .as_u64()
                    .unwrap()
            })
            .collect();
        assert!(!chunks.is_empty(), "chunk rows {chunk_rows:?}: {stderr}");
        if chunk_rows.is_some() {
            assert!(chunks.iter().any(|&count| count > 1), "{chunks:?}");
        } else {
            assert!(chunks.iter().all(|&count| count == 1), "{chunks:?}");
        }
    }
}

const ALL_ROWS: &str = "\
i_key\ti_owner\ti_flag\ti_count\ti_score\ti_label\ti_blob\ti_seen_us\ti_seen_ms
1\t10\ttrue\t7\t1.5\talpha\t\\\\x0102\t2024-01-02 03:04:05\t2024-01-02 03:04:00
2\t20\tfalse\t-3\t\\N\tbeta\t\\\\x00ff\t2024-01-02 03:04:05.001001\t2024-01-02 03:04:01
3\t10\t\\N\t0\t-2.25\t\\N\t\\N\t2024-01-02 03:04:05.002002\t2024-01-02 03:04:02
4\t\\N\ttrue\t9000000000\t0\tgamma\t\\\\x\t2024-01-02 03:04:05.003003\t2024-01-02 03:04:03
5\t30\tfalse\t12\t10000000000\t\t\\\\x616263\t2024-01-02 03:04:05.004004\t2024-01-02 03:04:04
6\t20\ttrue\t5\t3\tdelta\t\\\\x7f\t\\N\t2024-01-02 03:04:05
";

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn every_ordinary_column_type_round_trips() {
    use cugeo_geometry_execution::{
        grouped_request::GroupedRequestLimits,
        native_grouped_request::{
            NativeGroupedRequestRuntime, NativeGroupedResources, NativeGroupedRuntimeConfig,
        },
    };
    let library = PathBuf::from(std::env::var_os("CUGEO_GEOMETRY_CUDF_LIBRARY").unwrap());
    let config = NativeGroupedRuntimeConfig::new(NativeGroupedResources::phase4_development());
    // SAFETY: the live runner supplies the trusted image and matching installed dependencies.
    let mut runtime = unsafe { NativeGroupedRequestRuntime::load(library, config) }.unwrap();
    let mut files = LocalFileCatalog::new();
    for (name, file) in ITEMS {
        files.insert_file(*name, fixtures().join(file)).unwrap();
    }
    let discovery = runtime
        .discover_local_file_catalog(
            cugeo_geometry_execution::file_query::sql_source_assignments(&files).unwrap(),
            GroupedRequestLimits::default(),
        )
        .unwrap();
    let (_, relations) = cugeo_geometry_execution::file_query::install_sql_sources(
        &discovery,
        cugeo_geometry_sql::SqlCatalog::default(),
    )
    .unwrap();
    let items = relations.iter().find(|r| r.name == "items").unwrap();
    for (column, base) in [
        ("i_key", "int4"),
        ("i_owner", "int4"),
        ("i_flag", "bool"),
        ("i_count", "int8"),
        ("i_score", "float8"),
        ("i_label", "text"),
        ("i_blob", "bytea"),
        ("i_seen_us", "timestamp"),
        ("i_seen_ms", "timestamp"),
    ] {
        assert_eq!(
            items.source_types[column],
            cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", base)
        );
    }
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    assert_eq!(tsv(&bootstrap, "SELECT * FROM items", ITEMS), ALL_ROWS);
    assert_eq!(
        tsv(
            &bootstrap,
            "SELECT i_owner FROM items ORDER BY i_owner",
            ITEMS
        ),
        "i_owner\n10\n10\n20\n20\n30\n\\N\n"
    );
    let mut tail = ALL_ROWS.lines().take(1).collect::<Vec<_>>();
    tail.extend(ALL_ROWS.lines().skip(5).collect::<Vec<_>>().iter().rev());
    assert_eq!(
        tsv(
            &bootstrap,
            "SELECT * FROM items ORDER BY i_key DESC LIMIT 2",
            ITEMS
        ),
        tail.join("\n") + "\n"
    );
    assert_eq!(
        tsv(
            &bootstrap,
            "SELECT i_key, i_flag, i_blob, i_score FROM items WHERE i_owner = 20 ORDER BY i_key",
            ITEMS
        ),
        "i_key\ti_flag\ti_blob\ti_score\n2\tfalse\t\\\\x00ff\t\\N\n6\ttrue\t\\\\x7f\t3\n"
    );
    assert_eq!(
        tsv(
            &bootstrap,
            "SELECT i_key FROM items WHERE i_flag ORDER BY i_key",
            ITEMS
        ),
        "i_key\n1\n4\n6\n"
    );
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn int32_keys_join_and_group() {
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    assert_eq!(
        tsv(
            &bootstrap,
            "SELECT o.o_name, count(*) AS n, sum(i.i_count) AS total \
             FROM items i JOIN owners o ON i.i_owner = o.o_id \
             GROUP BY o.o_name ORDER BY o.o_name",
            ITEMS
        ),
        "o_name\tn\ttotal\neast\t1\t12\nnorth\t2\t7\nsouth\t2\t2\n"
    );
    assert_eq!(
        tsv(
            &bootstrap,
            "SELECT i_owner, count(*) AS n FROM items GROUP BY i_owner ORDER BY i_owner",
            ITEMS
        ),
        "i_owner\tn\n10\t2\n20\t2\n30\t1\n\\N\t1\n"
    );
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn count_star_reads_no_column() {
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let count = |table: &str, file: &str| {
        tsv(
            &bootstrap,
            &format!("SELECT count(*) FROM {table}"),
            &[(table, file)],
        )
    };
    assert_eq!(
        count("items", "ordinary-columns/items.parquet"),
        "count\n6\n"
    );
    // 3000 rows in the footer (pyarrow `ParquetFile(...).metadata.num_rows`).
    assert_eq!(
        count("trip", "spatialbench-streamed-top-k/trip.parquet"),
        "count\n3000\n"
    );
    assert_eq!(
        count("building", "zero-row-inputs/q12-building-zero-rows.parquet"),
        "count\n0\n"
    );
    assert_eq!(
        count(
            "building",
            "zero-row-inputs/q12-building-no-row-groups.parquet"
        ),
        "count\n0\n"
    );
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn a_column_without_a_native_type_is_refused_by_name() {
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    // Rust refuses an opaque column before any native scan call.
    let mapping_refusal = Codes {
        stage: FileQueryStage::InputLoad,
        layer: RejectionLayer::Planner,
        native_status: None,
        refusal_class: Some(RefusalClass::MissingCapability),
    };
    let ordinary = fixtures().join("odd-columns/zone.parquet");
    let unknown = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../backends/cudf/tests/fixtures/native_geoarrow/unknown_encoding.parquet");
    for (path, key, column, kind, expected) in [
        (
            unknown,
            "id",
            "geom",
            "is a Parquet STRUCT",
            mapping_refusal,
        ),
        (
            ordinary.clone(),
            "z_zonekey",
            "z_tags",
            "is a Parquet LIST",
            mapping_refusal,
        ),
        (
            ordinary,
            "z_zonekey",
            "z_seen_utc",
            "is a UTC-adjusted Parquet TIMESTAMP",
            mapping_refusal,
        ),
    ] {
        let mut file_catalog = LocalFileCatalog::new();
        file_catalog.insert_file("zone", path).unwrap();
        let request = LocalFileQueryRequest {
            sql: format!("SELECT {key}, {column} FROM zone"),
            sql_path: fixtures().join("odd-columns/generate.py"),
            file_catalog,
        };
        let error = execute_local_file_query(&request, &bootstrap).unwrap_err();
        assert_eq!(codes(&error), Some(expected), "{column}: {error}");
        let detail = error.stage_failure().unwrap().detail();
        assert!(
            detail.contains(column) && detail.contains(kind),
            "{column}: {error}"
        );
    }
}
