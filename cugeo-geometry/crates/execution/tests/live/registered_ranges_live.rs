// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]
//! Live: a table registered from Arrow is read in row ranges of its rows
//! wherever the same projection of a Parquet file is. SpatialBench Q10 at
//! SF1, with `trip` and `zone` registered (copied from host Arrow, or
//! borrowed from device Arrow), returns the reference rows resident, with
//! `trip` streamed in chunks that start past row 0, with `zone` in
//! partitions (each of which replays the `trip` stream), and both. A
//! resident attempt that runs out of device memory is retried with the
//! registered `zone` in partitions, and a streamed producer failure fails
//! with the codes it has over the files. A range load neither binds the
//! column's whole geometry nor keeps its own as the column's; complete loads
//! before and after it reuse the whole geometry, and the registration's
//! storage stays valid throughout. The local-file Q1 and Q8 fixtures return
//! their expected payload rows, with their NULLs and duplicate keys,
//! resident, streamed, partitioned and both, from ranges that start past
//! row 0 off a validity byte.
//!
//! Registered streamed and partitioned delivery over a real native
//! context.

use crate::failure_codes;
use crate::spatialbench_q10_result as q10_result;
use crate::spatialbench_q1_result as q1_result;

use cugeo_geometry_execution::{
    data::arrow::ArrowStreamReader,
    file_query::ResultGeometryEncoding,
    grouped_request::GroupedHostResult,
    native_grouped_request::{
        ArrowGeometryColumn, ArrowGeometryEncoding, ArrowProducerRecords, HostResultTable,
        RegisteredTable,
    },
    query_cli::{NativeQueryBootstrap, QuerySession, SessionMemory},
    source::{FileRelation, LocalFileCatalog},
};
use std::{collections::BTreeMap, path::PathBuf, sync::Arc};

const Q10: &str = include_str!("../fixtures/spatialbench-q10/q10.sql");
const Q10_SF1_EXPECTED_TSV: &str = include_str!("../fixtures/spatialbench-q10/sf1-expected.tsv");
const Q1_LOCAL: &str = include_str!("../fixtures/spatialbench-q1-local-files/q1.sql");
const Q1_LOCAL_EXPECTED: &str =
    include_str!("../fixtures/spatialbench-q1-local-files/q1-expected.json");
const Q8_LOCAL: &str = include_str!("../fixtures/spatialbench-q8-local-files/q8.sql");
const Q8_LOCAL_EXPECTED: &str =
    include_str!("../fixtures/spatialbench-q8-local-files/q8-expected.json");

/// 6,000,000 trips in four chunks, which start at rows 0, 1.5M, 3M and 4.5M.
const CHUNK_ROWS: &str = "1500000";
/// 156,095 zones in four partitions; eight after an exhaustion.
const PARTITION_ROWS: &str = "40000";

#[derive(Clone, Copy, Debug)]
enum Registration {
    HostArrow,
    BorrowedDeviceArrow,
}

/// Test-only overrides, removed when dropped.
struct Overrides(Vec<&'static str>);

impl Overrides {
    fn set(pairs: &[(&'static str, &str)]) -> Self {
        for (name, value) in pairs {
            std::env::set_var(name, value);
        }
        Self(pairs.iter().map(|(name, _)| *name).collect())
    }
}

impl Drop for Overrides {
    fn drop(&mut self) {
        for name in &self.0 {
            std::env::remove_var(name);
        }
    }
}

fn required_path(name: &'static str) -> PathBuf {
    std::env::var_os(name)
        .map(PathBuf::from)
        .unwrap_or_else(|| panic!("{name} is required by the registered ranges live test"))
}

fn files() -> LocalFileCatalog {
    let mut catalog = LocalFileCatalog::new();
    catalog
        .insert_file("trip", required_path("SPATIALBENCH_TRIP_PARQUET"))
        .unwrap();
    catalog
        .insert_file("zone", required_path("SPATIALBENCH_ZONE_PARQUET"))
        .unwrap();
    catalog
}

fn local_fixture(path: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(path)
}

/// `relation`'s rows in `files` (`columns`, `geometry` declared WKB)
/// registered in `session` as `registration` says.
fn register(
    session: &mut QuerySession,
    files: &LocalFileCatalog,
    relation: &str,
    columns: &str,
    geometry: &str,
    registration: Registration,
) -> RegisteredTable {
    let mut result = session
        .execute(
            &format!("SELECT {columns} FROM {relation}"),
            files,
            ResultGeometryEncoding::Ewkb,
        )
        .unwrap();
    let declared = [ArrowGeometryColumn {
        name: geometry.to_owned(),
        encoding: ArrowGeometryEncoding::Wkb,
    }];
    match registration {
        Registration::HostArrow => {
            let table = Arc::new(result.export_host_table(None).unwrap());
            // The copy is charged to the session's limit; the device result it
            // came from need not be.
            drop(result);
            let stream = HostResultTable::arrow_stream(&table).unwrap();
            // SAFETY: the stream is live and moved here.
            let mut reader = unsafe { ArrowStreamReader::of_array_stream(stream) };
            let schema = reader.schema().unwrap();
            session
                .register_arrow_batches(schema, &declared, false, || reader.pull())
                .unwrap()
        }
        Registration::BorrowedDeviceArrow => {
            // SAFETY: an unbound export whose roots the records own.
            let export = unsafe { result.export_device(None) }.unwrap();
            let (schema, array) = export.into_roots();
            // SAFETY: the roots were moved out of their export.
            let records = unsafe { ArrowProducerRecords::new(schema, vec![array]) };
            session.register_arrow(records, &declared, false).unwrap()
        }
    }
}

/// Q10's registered `trip` and `zone`.
fn registered(session: &mut QuerySession, registration: Registration) -> [RegisteredTable; 2] {
    [
        register(
            session,
            &files(),
            "trip",
            "t_tripkey, t_pickuploc, t_pickuptime, t_dropofftime, t_distance",
            "t_pickuploc",
            registration,
        ),
        register(
            session,
            &files(),
            "zone",
            "z_zonekey, z_name, z_boundary",
            "z_boundary",
            registration,
        ),
    ]
}

fn catalog(tables: &[RegisteredTable; 2]) -> LocalFileCatalog {
    registered_catalog(&["trip", "zone"], tables)
}

fn registered_catalog(relations: &[&str], tables: &[RegisteredTable]) -> LocalFileCatalog {
    let mut catalog = LocalFileCatalog::new();
    for (relation, table) in relations.iter().copied().zip(tables) {
        catalog
            .insert_registered(FileRelation::new(relation).unwrap(), table.clone())
            .unwrap();
    }
    catalog
}

/// Q10 over `catalog`, checked against the reference rows.
fn q10(session: &mut QuerySession, catalog: &LocalFileCatalog, label: &str) {
    let mut result = session
        .execute(Q10, catalog, ResultGeometryEncoding::Ewkb)
        .unwrap_or_else(|error| panic!("{label}: {error}"));
    q10_result::assert_sf1(&result.export_host().unwrap(), Q10_SF1_EXPECTED_TSV);
}

/// The registered column's (decodes, geometry hits); (0, 0) before any
/// load kept its geometry.
fn retained(table: &RegisteredTable) -> (u64, u64) {
    let columns = table
        .prepared_geometry()
        .unwrap()
        .expect("the session is open");
    match columns.as_slice() {
        [] => (0, 0),
        [(_, info)] => (info.decodes, info.geometry_hits),
        _ => panic!("one geometry column is registered: {columns:?}"),
    }
}

fn session() -> QuerySession {
    QuerySession::new(
        NativeQueryBootstrap::from_process_env().unwrap(),
        0,
        SessionMemory::default(),
    )
    .unwrap()
}

/// Registered `trip` streams and registered `zone` partitions as the files
/// do, with the reference rows; a resident attempt that runs out is retried
/// with `zone` in partitions; a producer failure keeps the files' codes.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY, SPATIALBENCH_TRIP_PARQUET, SPATIALBENCH_ZONE_PARQUET; run tools/live_tests.py"]
fn registered_inputs_stream_and_partition_by_row_range() {
    for registration in [Registration::HostArrow, Registration::BorrowedDeviceArrow] {
        let mut session = session();
        let tables = registered(&mut session, registration);
        let catalog = catalog(&tables);
        for overrides in [
            &[][..],
            &[("CUGEO_GEOMETRY_CUDF_TEST_SCAN_CHUNK_ROWS", CHUNK_ROWS)],
            &[("CUGEO_GEOMETRY_CUDF_TEST_PARTITION_ROWS", PARTITION_ROWS)],
            &[
                ("CUGEO_GEOMETRY_CUDF_TEST_SCAN_CHUNK_ROWS", CHUNK_ROWS),
                ("CUGEO_GEOMETRY_CUDF_TEST_PARTITION_ROWS", PARTITION_ROWS),
            ],
            &[("CUGEO_GEOMETRY_CUDF_TEST_RESIDENT_EXHAUSTION", "input-load")],
            &[("CUGEO_GEOMETRY_CUDF_TEST_RESIDENT_EXHAUSTION", "execution")],
            &[
                ("CUGEO_GEOMETRY_CUDF_TEST_RESIDENT_EXHAUSTION", "execution"),
                ("CUGEO_GEOMETRY_CUDF_TEST_SCAN_CHUNK_ROWS", CHUNK_ROWS),
            ],
            &[
                ("CUGEO_GEOMETRY_CUDF_TEST_RESIDENT_EXHAUSTION", "chunk"),
                ("CUGEO_GEOMETRY_CUDF_TEST_SCAN_CHUNK_ROWS", CHUNK_ROWS),
            ],
        ] {
            let _set = Overrides::set(overrides);
            q10(
                &mut session,
                &catalog,
                &format!("{registration:?} {overrides:?}"),
            );
        }

        // The fault fires on the first pull after the first chunk, so only a
        // streamed input fails, and with the files' codes.
        let _set = Overrides::set(&[
            ("CUGEO_GEOMETRY_CUDF_TEST_SCAN_CHUNK_ROWS", CHUNK_ROWS),
            ("CUGEO_GEOMETRY_CUDF_TEST_STREAM_FAULT", "producer-error"),
        ]);
        let codes = |catalog: &LocalFileCatalog, session: &mut QuerySession| {
            let error = session
                .execute(Q10, catalog, ResultGeometryEncoding::Ewkb)
                .err()
                .expect("a streamed producer failure fails the query");
            failure_codes::codes(&error).expect("a query stage raised it")
        };
        let over_files = codes(&files(), &mut session);
        assert_eq!(
            codes(&catalog, &mut session),
            over_files,
            "{registration:?}"
        );
    }
}

/// A registered input is sized by what its load allocates, not by the
/// storage the registration already holds. Under the minimum session limit
/// (chunks of at most a quarter of it), registered `trip`'s columns (about
/// 330 MB) do not fit one chunk, its decoded points (96 MB) do: it is read
/// in one range, so a producer fault on the first pull after the first
/// chunk never fires, and Q10 returns the reference rows.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY, SPATIALBENCH_TRIP_PARQUET, SPATIALBENCH_ZONE_PARQUET; run tools/live_tests.py"]
fn a_registered_input_whose_decode_fits_a_chunk_is_read_in_one_range() {
    let mut session = QuerySession::new(
        NativeQueryBootstrap::from_process_env().unwrap(),
        0,
        SessionMemory {
            device_memory_limit_bytes: u64::from(
                cugeo_geometry_execution::data::c_abi::CUGEO_GEOMETRY_CUDF_MINIMUM_DEVICE_MEMORY_LIMIT_BYTES,
            ),
            ..SessionMemory::default()
        },
    )
    .unwrap();
    let trip = register(
        &mut session,
        &files(),
        "trip",
        "t_tripkey, t_pickuploc, t_pickuptime, t_dropofftime, t_distance",
        "t_pickuploc",
        Registration::HostArrow,
    );
    let mut catalog = LocalFileCatalog::new();
    catalog
        .insert_file("zone", required_path("SPATIALBENCH_ZONE_PARQUET"))
        .unwrap();
    catalog
        .insert_registered(FileRelation::new("trip").unwrap(), trip)
        .unwrap();
    let _set = Overrides::set(&[("CUGEO_GEOMETRY_CUDF_TEST_STREAM_FAULT", "producer-error")]);
    q10(
        &mut session,
        &catalog,
        "registered trip under the minimum limit",
    );
}

/// Range loads between complete loads: none binds or keeps the column's
/// geometry; the complete loads decode it once and reuse it; every load
/// returns the reference rows from the registration's storage.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY, SPATIALBENCH_TRIP_PARQUET, SPATIALBENCH_ZONE_PARQUET; run tools/live_tests.py"]
fn range_loads_leave_whole_column_geometry_to_complete_loads() {
    for registration in [Registration::HostArrow, Registration::BorrowedDeviceArrow] {
        let mut session = session();
        let tables = registered(&mut session, registration);
        let catalog = catalog(&tables);
        let ranges =
            || Overrides::set(&[("CUGEO_GEOMETRY_CUDF_TEST_PARTITION_ROWS", PARTITION_ROWS)]);
        for (step, partitioned, kept) in [
            ("range first", true, (0, 0)),
            ("whole", false, (1, 0)),
            ("range", true, (1, 0)),
            ("whole again", false, (1, 1)),
        ] {
            let set = partitioned.then(ranges);
            q10(&mut session, &catalog, &format!("{registration:?} {step}"));
            drop(set);
            assert_eq!(retained(&tables[1]), kept, "{registration:?} {step}");
        }
    }
}

/// Q8's (building key, name, nearby pickups) rows of `result`, in order.
fn q8_rows(result: &GroupedHostResult) -> Vec<(i64, Option<String>, i64)> {
    let names = ["b_buildingkey", "b_name", "nearby_pickup_count"];
    let columns = result.columns();
    assert_eq!(
        columns
            .iter()
            .map(|column| column.field().name.as_str())
            .collect::<Vec<_>>(),
        names
    );
    let keys = columns[0].int64_values().unwrap();
    let text = columns[1].text_values().unwrap();
    let valid = |row: usize| {
        columns[1]
            .validity()
            .is_none_or(|validity| validity[row] == 1)
    };
    let counts = columns[2].int64_values().unwrap();
    assert!(columns[0]
        .validity()
        .is_none_or(|v| v.iter().all(|b| *b == 1)));
    assert!(columns[2]
        .validity()
        .is_none_or(|v| v.iter().all(|b| *b == 1)));
    (0..keys.len())
        .map(|row| {
            (
                keys[row],
                valid(row).then(|| text[row].clone()),
                counts[row],
            )
        })
        .collect()
}

/// Q8's rows equal the fixture's as a bag (its two count-3 rows share a
/// key) and are in the query's order.
fn assert_q8(result: &GroupedHostResult, label: &str) {
    let expected: serde_json::Value = serde_json::from_str(Q8_LOCAL_EXPECTED).unwrap();
    let expected = expected["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| {
            (
                row["b_buildingkey"].as_i64().unwrap(),
                row["b_name"].as_str().map(str::to_owned),
                row["nearby_pickup_count"].as_i64().unwrap(),
            )
        })
        .collect::<Vec<_>>();
    let actual = q8_rows(result);
    let bag = |rows: &[(i64, Option<String>, i64)]| {
        rows.iter().fold(BTreeMap::new(), |mut bag, row| {
            *bag.entry(row.clone()).or_insert(0_usize) += 1;
            bag
        })
    };
    assert_eq!(bag(&actual), bag(&expected), "{label}");
    assert!(expected.iter().any(|row| row.1.is_none()), "{label}");
    assert!(
        actual
            .windows(2)
            .all(|pair| (-pair[0].2, pair[0].0) <= (-pair[1].2, pair[1].0)),
        "{label}: order"
    );
}

/// The local-file Q1 (the reference rows) and Q8 (rows of the fixture's model)
/// over registered inputs: resident, streamed in 13-row chunks, partitioned
/// in 11-row ranges, each replaying the stream, and both. Q1's 13-row chunk
/// from row 78 holds the NULL pickup at row 90; Q8's partitions from row 11
/// on hold none of `b_name`'s NULL (row 0), so they read a nullable column
/// as all-valid from rows that do not start a validity byte.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn registered_inputs_return_payload_rows_and_nulls_in_every_delivery() {
    let deliveries: [&[(&'static str, &str)]; 4] = [
        &[],
        &[("CUGEO_GEOMETRY_CUDF_TEST_SCAN_CHUNK_ROWS", "13")],
        &[("CUGEO_GEOMETRY_CUDF_TEST_PARTITION_ROWS", "11")],
        &[
            ("CUGEO_GEOMETRY_CUDF_TEST_SCAN_CHUNK_ROWS", "13"),
            ("CUGEO_GEOMETRY_CUDF_TEST_PARTITION_ROWS", "11"),
        ],
    ];
    let q1_expected: serde_json::Value = serde_json::from_str(Q1_LOCAL_EXPECTED).unwrap();
    let mut q1_files = LocalFileCatalog::new();
    q1_files
        .insert_file(
            "trip",
            local_fixture("spatialbench-q1-local-files/trip.parquet"),
        )
        .unwrap();
    let mut q8_files = LocalFileCatalog::new();
    for relation in ["trip", "building"] {
        q8_files
            .insert_file(
                relation,
                local_fixture(&format!("spatialbench-q8-local-files/{relation}.parquet")),
            )
            .unwrap();
    }
    for registration in [Registration::HostArrow, Registration::BorrowedDeviceArrow] {
        let mut session = session();
        let q1_trip = register(
            &mut session,
            &q1_files,
            "trip",
            "t_tripkey, t_pickuploc, t_pickuptime",
            "t_pickuploc",
            registration,
        );
        let q8_tables = [
            register(
                &mut session,
                &q8_files,
                "trip",
                "t_pickuploc",
                "t_pickuploc",
                registration,
            ),
            register(
                &mut session,
                &q8_files,
                "building",
                "b_buildingkey, b_name, b_boundary",
                "b_boundary",
                registration,
            ),
        ];
        let q1_catalog = registered_catalog(&["trip"], std::slice::from_ref(&q1_trip));
        let q8_catalog = registered_catalog(&["trip", "building"], &q8_tables);
        for overrides in deliveries {
            let _set = Overrides::set(overrides);
            let label = format!("{registration:?} {overrides:?}");
            let mut q1 = session
                .execute(Q1_LOCAL, &q1_catalog, ResultGeometryEncoding::Ewkb)
                .unwrap_or_else(|error| panic!("Q1 {label}: {error}"));
            q1_result::assert_small_rows_within_band(
                &q1.export_host().unwrap(),
                &q1_expected,
                &q1_result::CANONICAL_FIELDS,
            );
            let mut q8 = session
                .execute(Q8_LOCAL, &q8_catalog, ResultGeometryEncoding::Ewkb)
                .unwrap_or_else(|error| panic!("Q8 {label}: {error}"));
            assert_q8(&q8.export_host().unwrap(), &format!("Q8 {label}"));
        }
    }
}
