// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

//! Queries over three and four local Parquet inputs run through the public
//! local-file path on the GPU, on the default route and forced generic, with
//! the point input read whole and in chunks and the region input resident and
//! in row-range partitions, against answers DuckDB spatial computed over the
//! same files.
//!
//! Execution of compositions whose canonical plan reads more than two
//! inputs: a zone/trip join filtered by a scalar from `customer`, a trip
//! equi-join to `customer` feeding a point-in-zone join, and that join with a
//! scalar from a fourth input (`building`), and a point-in-zone join whose
//! zones are pinned by a key from `customer` (in either CROSS JOIN order),
//! so a streamed trip input, partitioned zones and a resident `customer`
//! meet in one execution.
//!
//! The expected rows are DuckDB 1.x spatial's answers to the same SQL over
//! the same files (each table a view over its Parquet file). The query
//! profile must show every chunked run streaming its point input in more
//! than one chunk, and every partitioned run, on either route, reading its
//! zones in more than one partition: in every case `zone` is read once, as
//! the region side of one INNER point-in-zone join whose point side does not
//! derive from it. A plan that stops streaming or partitioning fails here.

use cugeo_geometry_execution::{
    planning::physical::select::{Fusion, SelectOptions, UniqueKeys},
    query_cli::{
        execute_local_file_query_with_options, write_tsv, LocalFileQueryRequest,
        NativeQueryBootstrap,
    },
    source::LocalFileCatalog,
};
use std::{path::PathBuf, process::Command};

const CHILD: &str = "SPATIAL_EXECUTION_THREE_INPUT_FILES_CHILD";
const CHUNK_ROWS: &str = "CUGEO_GEOMETRY_CUDF_TEST_SCAN_CHUNK_ROWS";
const PARTITION_ROWS: &str = "CUGEO_GEOMETRY_CUDF_TEST_PARTITION_ROWS";
const RUN_MARK: &str = "three-input-files-run ";
const TEST: &str = "three_input_files_live::queries_over_three_or_more_inputs_match_duckdb";

fn fixture(query: &str, table: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(format!("spatialbench-{query}-local-files/{table}.parquet"))
}

struct Case {
    name: &'static str,
    sql: &'static str,
    /// Table name and the SpatialBench fixture it is read from.
    tables: &'static [(&'static str, &'static str)],
    expected: &'static str,
}

/// Zones pinned by the smallest customer key, CROSS JOINed in either order
/// before the Within join.
macro_rules! pinned_zones_sql {
    ($left:literal, $right:literal) => {
        concat!(
            "SELECT z.z_zonekey, COUNT(*) AS c FROM trip t JOIN (SELECT zz.z_zonekey, zz.z_boundary FROM ",
            $left,
            " CROSS JOIN ",
            $right,
            " WHERE zz.z_zonekey > one.c_custkey) z \
             ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary)) \
             GROUP BY z.z_zonekey ORDER BY z.z_zonekey"
        )
    };
}

const PINNED_ZONES_EXPECTED: &str = "z_zonekey\tc\n5\t1\n10\t4\n20\t5\n30\t3\n40\t1\n";

const CASES: &[Case] = &[
    Case {
        name: "zone-trip-with-customer-scalar",
        sql: "SELECT z.z_zonekey, z.z_name, COUNT(t.t_tripkey) AS trips FROM zone z \
              JOIN trip t ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary)) \
              WHERE z.z_zonekey < (SELECT MIN(c.c_custkey) FROM customer c WHERE c.c_custkey > 25) \
              GROUP BY z.z_zonekey, z.z_name ORDER BY z.z_zonekey",
        tables: &[("trip", "q10"), ("zone", "q10"), ("customer", "q5")],
        expected: "z_zonekey\tz_name\ttrips\n\
                   5\tmulti-day\t1\n\
                   10\tduplicate-half-ms\t4\n\
                   20\tnullable-fields\t5\n\
                   30\trepeating-third\t2\n\
                   40\tnegative\t1\n",
    },
    Case {
        name: "trip-customer-equi-join-into-zone",
        sql: "SELECT z.z_zonekey, COUNT(*) AS trips, MIN(c.c_custkey) AS first_rider FROM trip t \
              JOIN customer c ON t.t_custkey = c.c_custkey \
              JOIN zone z ON ST_Within(ST_GeomFromWKB(t.t_dropoffloc), ST_GeomFromWKB(z.z_boundary)) \
              WHERE c.c_custkey < 2500 GROUP BY z.z_zonekey ORDER BY z.z_zonekey",
        tables: &[("trip", "q5"), ("customer", "q5"), ("zone", "q10")],
        expected: "z_zonekey\ttrips\tfirst_rider\n5\t195\t4\n",
    },
    Case {
        name: "four-inputs-with-building-scalar",
        sql: "SELECT c.c_custkey, COUNT(*) AS trips FROM trip t \
              JOIN customer c ON t.t_custkey = c.c_custkey \
              JOIN zone z ON ST_Within(ST_GeomFromWKB(t.t_dropoffloc), ST_GeomFromWKB(z.z_boundary)) \
              WHERE t.t_tripkey > (SELECT COUNT(*) FROM building b) \
              GROUP BY c.c_custkey ORDER BY trips DESC, c.c_custkey LIMIT 12",
        tables: &[
            ("trip", "q5"),
            ("customer", "q5"),
            ("zone", "q10"),
            ("building", "q12"),
        ],
        expected: "c_custkey\ttrips\n9\t6\n4\t3\n5\t2\n7\t2\n8\t2\n1000\t2\n1001\t2\n\
                   1002\t2\n1003\t2\n1004\t2\n1005\t2\n1006\t2\n",
    },
    Case {
        name: "trip-within-zones-pinned-by-customer-key",
        sql: pinned_zones_sql!(
            "zone zz",
            "(SELECT c.c_custkey FROM customer c ORDER BY c.c_custkey LIMIT 1) one"
        ),
        tables: &[("trip", "q10"), ("zone", "q10"), ("customer", "q5")],
        expected: PINNED_ZONES_EXPECTED,
    },
    Case {
        name: "trip-within-customer-key-pinned-zones",
        sql: pinned_zones_sql!(
            "(SELECT c.c_custkey FROM customer c ORDER BY c.c_custkey LIMIT 1) one",
            "zone zz"
        ),
        tables: &[("trip", "q10"), ("zone", "q10"), ("customer", "q5")],
        expected: PINNED_ZONES_EXPECTED,
    },
];

fn run(case: &Case, bootstrap: &NativeQueryBootstrap, fusion: Fusion) -> String {
    let mut file_catalog = LocalFileCatalog::new();
    for &(table, query) in case.tables {
        file_catalog
            .insert_file(table, fixture(query, table))
            .unwrap();
    }
    let request = LocalFileQueryRequest {
        sql: case.sql.to_owned(),
        sql_path: PathBuf::from(format!("{}.sql", case.name)),
        file_catalog,
    };
    let select = SelectOptions {
        fusion,
        ..SelectOptions::default()
    };
    let result = execute_local_file_query_with_options(
        &request,
        bootstrap,
        &[],
        select,
        &UniqueKeys::new(),
        0,
        None,
    )
    .unwrap_or_else(|error| panic!("{} {fusion:?}: {error}", case.name));
    let mut tsv = Vec::new();
    write_tsv(&result, &mut tsv).unwrap();
    String::from_utf8(tsv).unwrap()
}

/// One run: a case on one route under the chunk-size and partition-size
/// overrides (`None` reads that input whole or resident).
struct Run {
    label: String,
    chunk_rows: Option<&'static str>,
    partition_rows: Option<&'static str>,
    case: &'static Case,
    fusion: Fusion,
}

/// Every run in order. One test, so the overrides (process environment)
/// are never set while another case runs. 13-row chunks split both trip
/// fixtures (15 and 661 rows) into several chunks; 3-row partitions split
/// the 8-row zone fixture into three.
fn runs() -> Vec<Run> {
    let mut runs = Vec::new();
    for (chunk_rows, partition_rows) in [
        (None, None),
        (Some("13"), None),
        (None, Some("3")),
        (Some("13"), Some("3")),
    ] {
        for case in CASES {
            for fusion in [Fusion::Enabled, Fusion::Disabled] {
                let label = format!(
                    "{} {fusion:?} chunk rows {chunk_rows:?} partition rows {partition_rows:?}",
                    case.name
                );
                runs.push(Run {
                    label,
                    chunk_rows,
                    partition_rows,
                    case,
                    fusion,
                });
            }
        }
    }
    runs
}

fn set_override(name: &str, value: Option<&str>) {
    match value {
        Some(value) => std::env::set_var(name, value),
        None => std::env::remove_var(name),
    }
}

fn child() {
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    for run_ in runs() {
        set_override(CHUNK_ROWS, run_.chunk_rows);
        set_override(PARTITION_ROWS, run_.partition_rows);
        eprintln!("{RUN_MARK}{}", run_.label);
        assert_eq!(
            run(run_.case, &bootstrap, run_.fusion),
            run_.case.expected,
            "{}",
            run_.label
        );
    }
    std::env::remove_var(CHUNK_ROWS);
    std::env::remove_var(PARTITION_ROWS);
}

fn profile_count(line: &str, field: &str) -> u64 {
    let value: serde_json::Value = serde_json::from_str(line).unwrap();
    value[field]
        .as_u64()
        .unwrap_or_else(|| panic!("{field} in {line}"))
}

/// What the profile showed for one run: the input chunks of each stage
/// program and the partitions of each partitioned execution.
#[derive(Default)]
struct Seen {
    label: String,
    chunks: Vec<u64>,
    partitions: Vec<u64>,
}

/// The native profile is written to the process's stderr, so the test
/// reruns its own binary as a child that executes every run (announcing it
/// on stderr) and checks here that each run executed one stage program,
/// over one input chunk when read whole and over several when chunked, and
/// read its region input in several partitions exactly when partitioning
/// was requested, on either fusion setting.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn queries_over_three_or_more_inputs_match_duckdb() {
    if std::env::var_os(CHILD).is_some() {
        child();
        return;
    }
    let output = Command::new(std::env::current_exe().unwrap())
        .args([
            TEST,
            "--exact",
            "--include-ignored",
            "--nocapture",
            "--test-threads=1",
        ])
        .env(CHILD, "1")
        .env("CUGEO_GEOMETRY_CUDF_QUERY_PROFILE", "1")
        .env_remove(CHUNK_ROWS)
        .env_remove(PARTITION_ROWS)
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "child failed: {}\n{stderr}",
        output.status
    );
    let mut seen: Vec<Seen> = Vec::new();
    for line in stderr.lines() {
        if let Some(label) = line.strip_prefix(RUN_MARK) {
            seen.push(Seen {
                label: label.to_owned(),
                ..Seen::default()
            });
        } else if line.contains("\"operator\":\"stage_program\"") {
            let run = seen.last_mut().expect("a profile line before any run");
            run.chunks.push(profile_count(line, "input_chunks"));
        } else if line.contains("\"stage\":\"region_partitions\"") {
            let run = seen.last_mut().expect("a profile line before any run");
            run.partitions.push(profile_count(line, "partitions"));
        }
    }
    let expected = runs();
    assert_eq!(seen.len(), expected.len(), "{stderr}");
    for (seen, want) in seen.iter().zip(&expected) {
        let label = &seen.label;
        assert_eq!(label, &want.label);
        let chunks = &seen.chunks;
        assert_eq!(
            chunks.len(),
            1,
            "{label}: one stage program, got {chunks:?}"
        );
        if want.chunk_rows.is_some() {
            assert!(chunks[0] > 1, "{label}: streamed in {} chunk(s)", chunks[0]);
        } else {
            assert_eq!(chunks[0], 1, "{label}");
        }
        if want.partition_rows.is_some() {
            assert!(
                seen.partitions.len() == 1 && seen.partitions[0] > 1,
                "{label}: partitions {:?}",
                seen.partitions
            );
        } else {
            assert!(
                seen.partitions.is_empty(),
                "{label}: partitioned {:?}",
                seen.partitions
            );
        }
    }
}
