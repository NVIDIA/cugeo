// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

//! The chunk knob is process-wide: tools/live_tests.py must run this module
//! alone in its process.

use cugeo_geometry_execution::{
    data::c_abi::{
        CUGEO_GEOMETRY_CUDF_DATA_CONTRACT, CUGEO_GEOMETRY_CUDF_INVALID_WKB,
        CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE,
    },
    file_query::FileQueryStage,
    query_cli::{
        execute_local_file_query, write_tsv, LocalFileQueryError, LocalFileQueryRequest,
        NativeQueryBootstrap,
    },
    source::LocalFileCatalog,
};
use std::{fs, path::PathBuf};

use crate::postgres_datetime;

const CHUNK_ROWS: &str = "CUGEO_GEOMETRY_CUDF_TEST_SCAN_CHUNK_ROWS";

fn fixture(path: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(path)
}

fn sql(path: &str) -> String {
    fs::read_to_string(fixture(path)).unwrap()
}

fn request(sql: String, tables: &[(&str, PathBuf)]) -> LocalFileQueryRequest {
    let mut file_catalog = LocalFileCatalog::new();
    for (relation, path) in tables {
        file_catalog.insert_file(*relation, path.clone()).unwrap();
    }
    LocalFileQueryRequest {
        sql,
        sql_path: PathBuf::from("streamed-edges.sql"),
        file_catalog,
    }
}

fn run(
    request: &LocalFileQueryRequest,
    bootstrap: &NativeQueryBootstrap,
    chunk_rows: Option<u64>,
) -> Result<String, LocalFileQueryError> {
    match chunk_rows {
        Some(rows) => std::env::set_var(CHUNK_ROWS, rows.to_string()),
        None => std::env::remove_var(CHUNK_ROWS),
    }
    let result = execute_local_file_query(request, bootstrap);
    std::env::remove_var(CHUNK_ROWS);
    let result = result?;
    let mut tsv = Vec::new();
    write_tsv(&result, &mut tsv).unwrap();
    Ok(String::from_utf8(tsv).unwrap())
}

fn zero_match_grouped_results_are_empty(bootstrap: &NativeQueryBootstrap) {
    // Q3 groups by a point-row key (the pickup month); moving the literal
    // polygon off every trip leaves no group at all.
    let q3 = sql("spatialbench-q3-local-files/q3.sql")
        .replace("-111.9060", "-11.9060")
        .replace("-111.6160", "-11.6160");
    let q3 = request(
        q3,
        &[("trip", fixture("spatialbench-q3-local-files/trip.parquet"))],
    );
    // Q6 groups by region-row keys; no zone intersects the moved polygon.
    let q6 = sql("spatialbench-q6-local-files/q6.sql")
        .replace("-112.2110", "-12.2110")
        .replace("-111.3110", "-11.3110");
    let q6 = request(
        q6,
        &[
            ("trip", fixture("spatialbench-q6-local-files/trip.parquet")),
            ("zone", fixture("spatialbench-q6-local-files/zone.parquet")),
        ],
    );
    for (label, request) in [("Q3", &q3), ("Q6", &q6)] {
        let complete = run(request, bootstrap, None).unwrap();
        assert_eq!(complete.lines().count(), 1, "{label}: {complete}");
        for rows in [1, 4] {
            assert_eq!(
                run(request, bootstrap, Some(rows)).unwrap(),
                complete,
                "{label} zero-match with {rows}-row chunks"
            );
        }
    }
}

fn evaluated_bad_wkb_raises(bootstrap: &NativeQueryBootstrap) {
    let request = request(
        sql("spatialbench-q1-local-files/q1.sql"),
        &[("trip", fixture("streamed-edges/q1-bad-wkb.parquet"))],
    );
    fails_alike(
        "bad WKB",
        &request,
        bootstrap,
        &[None, Some(16), Some(37)],
        Failure {
            stage: FileQueryStage::InputLoad,
            native_status: CUGEO_GEOMETRY_CUDF_INVALID_WKB,
            names: &["invalid WKB record: invalid byte order"],
        },
    );
}

fn non_point_row_is_not_executable(bootstrap: &NativeQueryBootstrap) {
    let request = request(
        sql("spatialbench-q1-local-files/q1.sql"),
        &[("trip", fixture("streamed-edges/q1-polygon-row-250.parquet"))],
    );
    fails_alike(
        "Polygon row",
        &request,
        bootstrap,
        &[None, Some(100)],
        Failure {
            stage: FileQueryStage::InputLoad,
            native_status: CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE,
            names: &[
                "NotExecutable{op: spatial:dwithin|spatial:x|spatial:y|spatial:distance, \
                 column: trip.t_pickuploc, \
                 family: Polygon, row: 250}",
            ],
        },
    );
}

/// The stage and native status a run must fail with, and the diagnostic
/// that names the refused operators, column, families and dataset row: the
/// only place a reader learns which row to fix.
struct Failure<'a> {
    stage: FileQueryStage,
    native_status: i32,
    names: &'a [&'a str],
}

/// Runs `request` complete and with each chunk size; every run fails with
/// `expected`'s stage and native status, and with the same message as its
/// native entry point reports it, which contains every diagnostic `expected`
/// names.
fn fails_alike(
    label: &str,
    request: &LocalFileQueryRequest,
    bootstrap: &NativeQueryBootstrap,
    chunks: &[Option<u64>],
    expected: Failure<'_>,
) {
    let mut messages = Vec::new();
    for rows in chunks {
        let error = run(request, bootstrap, *rows).unwrap_err();
        let failure = error
            .stage_failure()
            .unwrap_or_else(|| panic!("{label}, {rows:?}-row chunks: {error}"));
        assert_eq!(
            (failure.stage(), failure.native_status()),
            (expected.stage, Some(expected.native_status)),
            "{label}, {rows:?}-row chunks: {error}"
        );
        let error = error.to_string();
        for fragment in expected.names {
            assert!(
                error.contains(fragment),
                "{label}, {rows:?}-row chunks: missing {fragment:?} in {error}"
            );
        }
        // A whole read and a chunked one run through different native entry
        // points (cugeo_geometry_cudf_execute, cugeo_geometry_cudf_execute_streamed); the failure is the
        // text the entry point reports.
        let reported = error
            .split_once(" failed with ")
            .map_or(error.as_str(), |(_, reported)| reported);
        messages.push(reported.to_owned());
    }
    assert!(
        messages.iter().all(|message| *message == messages[0]),
        "{label}: {messages:?}"
    );
}

fn declared_families_decide_rejected_rows(bootstrap: &NativeQueryBootstrap) {
    let q1 = |file: &str| {
        request(
            sql("spatialbench-q1-local-files/q1.sql"),
            &[("trip", fixture(&format!("streamed-edges/{file}")))],
        )
    };
    let with_zone = |query: &str, zone: &str| {
        request(
            sql(query),
            &[
                ("trip", fixture("spatialbench-q6-local-files/trip.parquet")),
                ("zone", fixture(&format!("streamed-edges/{zone}"))),
            ],
        )
    };
    let q6 = "spatialbench-q6-local-files/q6.sql";
    let q2 = "spatialbench-q2/q2.sql";
    // Points: a Polygon row in a column declared Point.
    fails_alike(
        "Points, declared",
        &q1("q1-declared-point-polygon-row-250.parquet"),
        bootstrap,
        &[None, Some(100)],
        Failure {
            stage: FileQueryStage::InputLoad,
            native_status: CUGEO_GEOMETRY_CUDF_DATA_CONTRACT,
            names: &[
                "DataContract{column: trip.t_pickuploc, declared: 0x1 (Point), \
             observed: 0x4 (Polygon), row: 250}",
            ],
        },
    );
    // Regions: a Point row in a column declared Polygon|MultiPolygon, and
    // the same rows undeclared.
    fails_alike(
        "Regions, declared",
        &with_zone(q6, "zone-declared-region-point-row.parquet"),
        bootstrap,
        &[None, Some(3)],
        Failure {
            stage: FileQueryStage::InputLoad,
            native_status: CUGEO_GEOMETRY_CUDF_DATA_CONTRACT,
            names: &[
                "DataContract{column: zone.z_boundary, declared: 0x24 (Polygon|MultiPolygon), \
             observed: 0x1 (Point), row: 4}",
            ],
        },
    );
    // Statistics expose Point|Polygon directly; without them, a failed region
    // decode must widen observed families before replanning.
    for zone in [
        "zone-point-row.parquet",
        "zone-point-row-no-statistics.parquet",
    ] {
        matches_postgis(
            &format!("Regions, undeclared, {zone}"),
            &with_zone(q6, zone),
            bootstrap,
            &[None, Some(3)],
            "zone-point-row-q6-mixed.tsv",
        );
    }
    // Point zones at trips' pickup locations contain exactly those trips.
    matches_postgis(
        "Regions, undeclared Points at pickups",
        &with_zone(q6, "zone-point-rows.parquet"),
        bootstrap,
        &[None, Some(3)],
        "zone-point-rows-q6-mixed.tsv",
    );
    // Any: the two 'Coconino County' zones mix a Polygon (row 0) and a
    // Point (row 4); declared Polygon|MultiPolygon, the Point row violates it.
    fails_alike(
        "Any, declared",
        &with_zone(q2, "zone-declared-region-point-row.parquet"),
        bootstrap,
        &[None, Some(3)],
        Failure {
            stage: FileQueryStage::InputLoad,
            native_status: CUGEO_GEOMETRY_CUDF_DATA_CONTRACT,
            names: &[
                "DataContract{column: zone.z_boundary, declared: 0x24 (Polygon|MultiPolygon), \
             observed: 0x5 (Point|Polygon), row: 4}",
            ],
        },
    );
    // Undeclared, the constant zone column decodes Points and Polygons
    // together; the scalar subquery's first 'Coconino County' row is the
    // Polygon.
    matches_postgis(
        "Any, undeclared",
        &with_zone(q2, "zone-point-row.parquet"),
        bootstrap,
        &[None, Some(3)],
        "zone-point-row-q2-mixed.tsv",
    );
    for name in [
        "within-region-first",
        "contains-point-first",
        "covers-pairs",
        "contains-scalar",
        "dwithin-point-first",
        "dwithin-region-first",
        "dwithin-pairs",
        "dwithin-count",
        "point-join-intersects",
        "point-join-covered-by",
        "point-join-touches",
        "point-constant-covers",
        "constant-point-within",
        "zone-point-constant",
        "point-pairs-contains",
    ] {
        let expected = fs::read_to_string(fixture(&format!(
            "streamed-edges/zone-point-rows-{name}.tsv"
        )))
        .unwrap();
        // The same rows undeclared, and declared by GeoParquet: the trips
        // as Points, the zone column as Points and Polygons, or both.
        for (trips, zones) in [
            (
                "spatialbench-q6-local-files/trip.parquet",
                "zone-point-rows.parquet",
            ),
            (
                "streamed-edges/trip-declared-point.parquet",
                "zone-point-rows.parquet",
            ),
            (
                "spatialbench-q6-local-files/trip.parquet",
                "zone-point-rows-declared.parquet",
            ),
            (
                "streamed-edges/trip-declared-point.parquet",
                "zone-point-rows-declared.parquet",
            ),
        ] {
            let query = request(
                fs::read_to_string(fixture(&format!(
                    "streamed-edges/zone-point-rows-{name}.sql"
                )))
                .unwrap(),
                &[
                    ("trip", fixture(trips)),
                    ("trip2", fixture(trips)),
                    ("zone", fixture(&format!("streamed-edges/{zones}"))),
                ],
            );
            for rows in [None, Some(3)] {
                let label = format!("{name}, {trips}, {zones}, {rows:?}-row chunks");
                let tsv =
                    run(&query, bootstrap, rows).unwrap_or_else(|error| panic!("{label}: {error}"));
                let actual: Vec<&str> = tsv.lines().skip(1).collect();
                assert_eq!(actual, expected.lines().collect::<Vec<_>>(), "{label}");
            }
        }
    }
}

/// Expected ordered bags are captured by tools/mixed_family_file_fixture.py.
fn matches_postgis(
    label: &str,
    request: &LocalFileQueryRequest,
    bootstrap: &NativeQueryBootstrap,
    chunks: &[Option<u64>],
    expected: &str,
) {
    let expected = fs::read_to_string(fixture(&format!("streamed-edges/{expected}"))).unwrap();
    let mut expected: Vec<&str> = expected.lines().collect();
    expected.sort_unstable();
    for rows in chunks {
        let tsv = run(request, bootstrap, *rows)
            .unwrap_or_else(|error| panic!("{label}, {rows:?}-row chunks: {error}"));
        let lines: Vec<&str> = tsv.lines().skip(1).collect();
        let keys: Vec<(i64, i64)> = lines
            .iter()
            .filter_map(|line| {
                let cells: Vec<&str> = line.split('\t').collect();
                (cells.len() > 2).then(|| {
                    let key = cells[0].parse().unwrap_or(i64::MAX);
                    (-cells[2].parse::<i64>().unwrap(), key)
                })
            })
            .collect();
        assert!(
            keys.windows(2).all(|pair| pair[0] <= pair[1]),
            "{label}, {rows:?}-row chunks: order\n{tsv}"
        );
        let mut actual = lines;
        actual.sort_unstable();
        assert_eq!(actual, expected, "{label}, {rows:?}-row chunks:\n{tsv}");
    }
}

fn null_rows_stay_within_declared_families(bootstrap: &NativeQueryBootstrap) {
    let q6 = |zone: &str| {
        request(
            sql("spatialbench-q6-local-files/q6.sql"),
            &[
                ("trip", fixture("spatialbench-q6-local-files/trip.parquet")),
                ("zone", fixture(zone)),
            ],
        )
    };
    let original = run(
        &q6("spatialbench-q6-local-files/zone.parquet"),
        bootstrap,
        None,
    )
    .unwrap();
    for chunk_rows in [None, Some(3)] {
        assert_eq!(
            run(
                &q6("streamed-edges/zone-declared-multipolygon-null.parquet"),
                bootstrap,
                chunk_rows,
            )
            .unwrap(),
            original,
            "{chunk_rows:?}-row chunks"
        );
    }
    let lines = request(
        "SELECT l.l_id, COUNT(p.p_id) AS n FROM points p, lines l \
         WHERE ST_Intersects(ST_GeomFromWKB(p.p_geom), ST_GeomFromWKB(l.l_geom)) \
         GROUP BY l.l_id ORDER BY l.l_id"
            .to_owned(),
        &[
            ("points", fixture("streamed-edges/points-on-lines.parquet")),
            (
                "lines",
                fixture("streamed-edges/lines-declared-linestring-null.parquet"),
            ),
        ],
    );
    for chunk_rows in [None, Some(1)] {
        assert_eq!(
            run(&lines, bootstrap, chunk_rows).unwrap(),
            "l_id\tn\n1\t2\n3\t1\n",
            "{chunk_rows:?}-row chunks"
        );
    }
}

fn declared_family_violation_is_a_data_contract(bootstrap: &NativeQueryBootstrap) {
    let request = request(
        sql("spatialbench-q2/q2.sql"),
        &[
            ("trip", fixture("spatialbench-q6-local-files/trip.parquet")),
            (
                "zone",
                fixture("streamed-edges/zone-declared-multipolygon.parquet"),
            ),
        ],
    );
    fails_alike(
        "MultiPolygon declared",
        &request,
        bootstrap,
        &[None],
        Failure {
            stage: FileQueryStage::InputLoad,
            native_status: CUGEO_GEOMETRY_CUDF_DATA_CONTRACT,
            names: &["DataContract{column: zone.z_boundary, declared: 0x"],
        },
    );
}

fn q2_over_the_q6_fixture_counts_zero(bootstrap: &NativeQueryBootstrap) {
    let request = request(
        sql("spatialbench-q2/q2.sql"),
        &[
            ("trip", fixture("spatialbench-q6-local-files/trip.parquet")),
            ("zone", fixture("spatialbench-q6-local-files/zone.parquet")),
        ],
    );
    for rows in [None, Some(3)] {
        assert_eq!(
            run(&request, bootstrap, rows).unwrap(),
            "trip_count_in_coconino_county\n0\n",
            "{rows:?}-row chunks"
        );
    }
}

const CHUNK_SIZES: [u64; 13] = [1, 2, 3, 7, 16, 29, 37, 64, 99, 100, 101, 128, 299];

fn ties_match_for_every_chunking(bootstrap: &NativeQueryBootstrap) {
    let q1 = sql("spatialbench-q1-local-files/q1.sql");
    let q7 = sql("spatialbench-q7-local-files/q7.sql");
    for (label, sql, file) in [
        ("q1-total", &q1, "q1-ties-total.parquet"),
        ("q1-full", &q1, "q1-ties-full.parquet"),
        ("q7-total", &q7, "q7-ties-total.parquet"),
    ] {
        let request = request(
            sql.clone(),
            &[("trip", fixture(&format!("streamed-edges/{file}")))],
        );
        let complete = run(&request, bootstrap, None).unwrap();
        assert_eq!(complete.lines().count(), 101, "{label}");
        for rows in CHUNK_SIZES {
            assert_eq!(
                run(&request, bootstrap, Some(rows)).unwrap(),
                complete,
                "{label} with {rows}-row chunks"
            );
        }
        if label == "q1-full" {
            // 20 strictly closer rows, then the lowest 80 of the 300 fully
            // tied source rows (pickup minutes 0..80), in source-row order.
            let times = complete
                .lines()
                .skip(21)
                .map(|line| {
                    postgres_datetime::timestamp_milliseconds(line.split('\t').nth(3).unwrap())
                })
                .collect::<Vec<_>>();
            // 2024-01-01 00:00:00 plus one minute per tied row, in ms.
            let expected = (0..80_i64)
                .map(|minute| 1_704_067_200_000 + minute * 60_000)
                .collect::<Vec<_>>();
            assert_eq!(times, expected, "{label}: fully tied rows");
        }
    }
}

fn inputs_without_valid_points_complete(bootstrap: &NativeQueryBootstrap) {
    let q1 = sql("spatialbench-q1-local-files/q1.sql");
    // The checked-in fixture holds NULL and EMPTY pickup points, so 1- and
    // 2-row chunks without any valid point occur.
    let local = request(
        q1.clone(),
        &[("trip", fixture("spatialbench-q1-local-files/trip.parquet"))],
    );
    // [EMPTY, NULL, valid]: every 1-row chunk before the last and the first
    // 2-row chunk have no valid point.
    let mixed = request(
        q1.clone(),
        &[("trip", fixture("streamed-edges/q1-null-empty-good.parquet"))],
    );
    for (label, request, rows) in [
        ("Q1 local", &local, 101),
        ("[EMPTY, NULL, valid]", &mixed, 2),
    ] {
        let complete = run(request, bootstrap, None).unwrap();
        assert_eq!(complete.lines().count(), rows, "{label}: {complete}");
        for chunk_rows in [1, 2] {
            assert_eq!(
                run(request, bootstrap, Some(chunk_rows)).unwrap(),
                complete,
                "{label} with {chunk_rows}-row chunks"
            );
        }
    }
    // A complete input with only EMPTY and NULL points returns no rows.
    let invalid = request(
        q1,
        &[("trip", fixture("streamed-edges/q1-null-empty.parquet"))],
    );
    let complete = run(&invalid, bootstrap, None).unwrap();
    assert_eq!(complete.lines().count(), 1, "{complete}");
    assert_eq!(run(&invalid, bootstrap, Some(1)).unwrap(), complete);
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn streamed_edges_match_complete_reads() {
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    zero_match_grouped_results_are_empty(&bootstrap);
    evaluated_bad_wkb_raises(&bootstrap);
    ties_match_for_every_chunking(&bootstrap);
    inputs_without_valid_points_complete(&bootstrap);
    non_point_row_is_not_executable(&bootstrap);
    declared_family_violation_is_a_data_contract(&bootstrap);
    declared_families_decide_rejected_rows(&bootstrap);
    null_rows_stay_within_declared_families(&bootstrap);
    q2_over_the_q6_fixture_counts_zero(&bootstrap);
}
