// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The retry of an execution whose shared tables ran out of device
//! memory with a Read streamed beside its pair-join partner, through
//! FakeRuntime.

use super::streaming_and_partitions::rides_catalog;
use super::*;
use cugeo_geometry_execution::{
    data::c_abi::CUGEO_GEOMETRY_CUDF_FAMILY_POINT, failure::RefusalClass,
    file_query::FileQueryError,
};

/// `rides` read twice, the two Reads pair-join partners (an equality key
/// with an ST_DWithin residual) that no scan narrows.
const PAIRS: &str = "SELECT COUNT(*) AS n FROM rides p JOIN rides q \
                     ON p.rider = q.rider AND p.ride_id < q.ride_id \
                     AND ST_DWithin(ST_GeomFromWKB(p.origin), ST_GeomFromWKB(q.origin), 0.5)";

/// The same Reads joined by the equality key alone, one decoding its Points
/// per row: no spatial predicate, so no partners.
const KEYED: &str = "SELECT SUM(ST_X(ST_GeomFromWKB(p.origin))) AS x FROM rides p JOIN rides q \
                     ON p.rider = q.rider AND p.ride_id < q.ride_id";

/// `PAIRS` beside a Read of another input, `depots`, joined on a key and
/// loaded before the table the partners share.
const DEPOT_PAIRS: &str = "SELECT COUNT(*) AS n FROM depots d \
                           JOIN rides p ON p.depot = d.depot \
                           JOIN rides q ON p.rider = q.rider AND p.ride_id < q.ride_id \
                           AND ST_DWithin(ST_GeomFromWKB(p.origin), ST_GeomFromWKB(q.origin), 0.5)";

/// `PAIRS` with the first Read's origin also consumed by ST_X, which the
/// shared table's decode of it names and the partner's does not.
const X_PAIRS: &str = "SELECT SUM(ST_X(ST_GeomFromWKB(p.origin))) AS x FROM rides p JOIN rides q \
                         ON p.rider = q.rider AND p.ride_id < q.ride_id \
                         AND ST_DWithin(ST_GeomFromWKB(p.origin), ST_GeomFromWKB(q.origin), 0.5)";

/// `TWO_DECODE_PAIRS` with the partner returning the `origin` WKB the
/// first Read decodes.
const WKB_PAIRS: &str = "SELECT p.ride_id, q.origin FROM rides p JOIN rides q \
                         ON p.rider = q.rider AND p.ride_id < q.ride_id \
                         AND ST_DWithin(ST_GeomFromWKB(p.origin), \
                         ST_GeomFromWKB(q.destination), 0.5)";

/// `PAIRS` with the partner's `destination` in place of its `origin`: the
/// shared table decodes both columns, each Read one.
const TWO_DECODE_PAIRS: &str = "SELECT COUNT(*) AS n FROM rides p JOIN rides q \
                                ON p.rider = q.rider AND p.ride_id < q.ride_id \
                                AND ST_DWithin(ST_GeomFromWKB(p.origin), \
                                ST_GeomFromWKB(q.destination), 0.5)";

/// `PAIRS` grouped by a column of one Read, `{read}.depot`.
fn depot_pairs(read: &str) -> String {
    format!(
        "SELECT {read}.depot, COUNT(*) AS n FROM rides p JOIN rides q \
         ON p.rider = q.rider AND p.ride_id < q.ride_id \
         AND ST_DWithin(ST_GeomFromWKB(p.origin), ST_GeomFromWKB(q.origin), 0.5) \
         GROUP BY {read}.depot"
    )
}

/// `PAIRS` with the first Read's origin counted by `zone`, a region input
/// that loads in partitions.
const ZONE_PAIRS: &str = "SELECT z.z_zonekey, COUNT(*) AS n FROM rides p JOIN rides q \
                          ON p.rider = q.rider AND p.ride_id < q.ride_id \
                          AND ST_DWithin(ST_GeomFromWKB(p.origin), ST_GeomFromWKB(q.origin), 0.5) \
                          JOIN zone z ON ST_Within(ST_GeomFromWKB(p.origin), \
                          ST_GeomFromWKB(z.z_boundary)) GROUP BY z.z_zonekey";

const STREAM_PLAN: &[(u64, u64)] = &[(0, 10), (10, 7)];

fn run(sql: &str, runtime: FakeRuntime) -> (Result<(), FileQueryError>, FakeRuntime) {
    let mut catalog = rides_catalog();
    catalog
        .register_relations([
            relation(
                "depots",
                "depot-rows",
                [
                    SqlColumnSchema::new("depot", ValueType::text(false)),
                    SqlColumnSchema::new("capacity", ValueType::int64(false)),
                ],
            ),
            relation(
                "zone",
                "zone-rows",
                [
                    SqlColumnSchema::new("z_zonekey", ValueType::int64(false)),
                    SqlColumnSchema::new("z_boundary", ValueType::binary(false)),
                ],
            ),
        ])
        .unwrap();
    let mut config = FileQueryConfig::new(catalog);
    config.geometry_hints.insert(
        ("rides".into(), "origin".into()),
        CUGEO_GEOMETRY_CUDF_FAMILY_POINT,
    );
    config.geometry_hints.insert(
        ("rides".into(), "destination".into()),
        CUGEO_GEOMETRY_CUDF_FAMILY_POINT,
    );
    let mut adapter = FileQueryAdapter::new(runtime, config);
    let result = adapter
        .execute(sql, &Sources::for_relations(&["depots", "rides", "zone"]))
        .map(|_| ());
    (result, adapter.into_runtime())
}

fn streaming(runtime: FakeRuntime) -> FakeRuntime {
    FakeRuntime {
        stream_plan: Some(chunks(STREAM_PLAN)),
        ..runtime
    }
}

/// A shared table that fits: the input loads once, both Reads bind it, and
/// the execution runs once with no stream planned.
#[test]
fn a_shared_attempt_that_fits_runs_once() {
    let (result, runtime) = run(PAIRS, streaming(FakeRuntime::default()));
    result.unwrap();
    assert_eq!(runtime.executions, ["resident"]);
    assert_eq!(runtime.loaded_reads.len(), 1);
    assert_eq!(runtime.loaded_reads[0].len(), 2);
    assert!(runtime.stream_planned_with.is_empty());
    assert!(runtime.streamed_execution.is_none());
}

/// A shared attempt that runs out of device memory, while executing or
/// while loading the shared table, after a reclaim that releases nothing:
/// the execution runs again with one Read streamed in chunks beside its
/// partner. A loaded shared table is the partner's table, so it stays
/// loaded and binds the partner's Read alone: the input loads complete once
/// (`attempt::load_and_execute`). A refused load leaves no table, and the
/// partner loads its own. Only the retry's result is exported.
#[test]
fn an_exhausted_shared_attempt_runs_again_with_the_partner_streamed() {
    for at_load in [false, true] {
        let runtime = if at_load {
            FakeRuntime {
                refusals: [(FileQueryStage::InputLoad, FakeError::EXHAUSTED)].into(),
                ..FakeRuntime::default()
            }
        } else {
            FakeRuntime {
                exhaust_executions: 1,
                ..FakeRuntime::default()
            }
        };
        let (result, runtime) = run(PAIRS, streaming(runtime));
        result.unwrap_or_else(|error| panic!("at_load {at_load}: {error}"));
        assert_eq!(runtime.reclaims, 1, "at_load {at_load}");
        let expected: &[&str] = if at_load {
            &["streamed"]
        } else {
            &["resident", "streamed"]
        };
        assert_eq!(runtime.executions, expected, "at_load {at_load}");
        // The refused load recorded nothing; the executed shared table bound
        // both Reads, then the partner's alone.
        let resident: Vec<usize> = runtime.loaded_reads.iter().map(Vec::len).collect();
        let expected: &[usize] = if at_load { &[1] } else { &[2] };
        assert_eq!(resident, expected, "at_load {at_load}");
        let partner = runtime.loaded_reads[0].last().copied().unwrap();
        // Both attempts load resident tables as streamed requests do.
        let (rebound, resident_loads): (&[_], &[&str]) = if at_load {
            (&[], &["rides", "rides"])
        } else {
            (&[("rides".to_owned(), vec![partner])], &["rides"])
        };
        assert_eq!(runtime.rebound, rebound, "at_load {at_load}");
        assert_eq!(runtime.resident_loads, resident_loads, "at_load {at_load}");
        assert_eq!(
            runtime.streamed_execution,
            Some((
                vec!["rides".to_owned()],
                "rides".to_owned(),
                chunks(STREAM_PLAN)
            )),
            "at_load {at_load}"
        );
        // Every table of both attempts is released.
        assert_eq!(
            runtime.released,
            ["result", "table:rides", "program", "context"],
            "at_load {at_load}"
        );
        assert_eq!(runtime.live_tables, 0, "at_load {at_load}");
    }
}

/// The retry needs the device memory the shared attempt held: every table
/// of that attempt the retry does not keep is released before the retry
/// loads its first input
/// (`backends/cudf/contracts/geometry-inputs.md`, streamed inputs),
/// both when the shared table's load runs out after another input loaded
/// (as `CUGEO_GEOMETRY_CUDF_TEST_RESIDENT_EXHAUSTION=shared-input-load` does) and when
/// the execution over the loaded tables runs out (`shared-execution`).
/// `depots`, loaded alike in both plans, is kept either way; the shared
/// table carries the streamed Read's `depot` the partner does not read, so
/// the retry loads the partner's table beside `depots` alone.
#[test]
fn the_shared_attempt_releases_its_tables_before_the_partner_retry_loads() {
    for at_load in [false, true] {
        let runtime = FakeRuntime {
            exhaust_shared_load: at_load,
            exhaust_executions: usize::from(!at_load),
            ..FakeRuntime::default()
        };
        let (result, runtime) = run(DEPOT_PAIRS, streaming(runtime));
        result.unwrap_or_else(|error| panic!("at_load {at_load}: {error}"));
        assert!(runtime.streamed_execution.is_some(), "at_load {at_load}");
        // The shared attempt began two loads, depots' then the shared
        // table's; the second began beside a live table of the first.
        assert_ne!(runtime.live_at_load[1], 0, "at_load {at_load}");
        let kept: Vec<&str> = runtime
            .rebound
            .iter()
            .map(|(table, _)| table.as_str())
            .collect();
        assert_eq!(kept, ["depots"], "at_load {at_load}");
        assert_eq!(
            runtime.live_at_load[2..],
            [1],
            "at_load {at_load}: the retry's load began beside tables it did not keep"
        );
        assert_eq!(runtime.live_tables, 0, "at_load {at_load}");
    }
}

/// A reclaim that releases bytes reruns the shared attempt first; the
/// partner streams only when the rerun runs out as well.
#[test]
fn a_reclaim_reruns_the_shared_attempt_before_the_partner_streams() {
    let (result, runtime) = run(
        PAIRS,
        streaming(FakeRuntime {
            exhaust_executions: 1,
            reclaimable: [64].into(),
            ..FakeRuntime::default()
        }),
    );
    result.unwrap();
    assert_eq!(runtime.executions, ["resident", "resident"]);
    assert!(runtime.streamed_execution.is_none());

    let (result, runtime) = run(
        PAIRS,
        streaming(FakeRuntime {
            exhaust_executions: 2,
            reclaimable: [64].into(),
            ..FakeRuntime::default()
        }),
    );
    result.unwrap();
    assert_eq!(runtime.executions, ["resident", "resident", "streamed"]);
}

/// The partner streams only after a device memory exhaustion of a plan with
/// pair-join partners, and only in more than one chunk: a host memory
/// exhaustion, a failure that is no exhaustion, partners whose stream fits
/// one chunk and Reads joined by no spatial predicate return the shared
/// attempt's failure.
#[test]
fn only_a_device_exhaustion_of_partners_streams_the_partner() {
    let cases = [
        (
            PAIRS,
            streaming(FakeRuntime {
                exhaust_executions: 1,
                exhaust_status: Some(CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED),
                ..FakeRuntime::default()
            }),
            true,
        ),
        (
            PAIRS,
            streaming(FakeRuntime {
                fail_at: Some(FileQueryStage::Execution),
                ..FakeRuntime::default()
            }),
            false,
        ),
        (
            PAIRS,
            FakeRuntime {
                exhaust_executions: 1,
                stream_plan: Some(chunks(&[(0, 17)])),
                ..FakeRuntime::default()
            },
            true,
        ),
        (
            KEYED,
            streaming(FakeRuntime {
                exhaust_executions: 1,
                ..FakeRuntime::default()
            }),
            true,
        ),
    ];
    for (index, (sql, runtime, exhausted)) in cases.into_iter().enumerate() {
        let (result, runtime) = run(sql, runtime);
        let error = result.expect_err("the shared attempt's failure");
        assert_eq!(error.stage(), FileQueryStage::Execution, "case {index}");
        assert_eq!(error.exhausts_resources(), exhausted, "case {index}");
        assert!(runtime.streamed_execution.is_none(), "case {index}");
        assert!(runtime.streamed_loads.is_empty(), "case {index}");
        assert_eq!(runtime.loaded_reads.len(), 1, "case {index}");
    }
}

/// A streamed retry that runs out of device memory as well ends in the
/// resource-limit refusal, whose detail names the shared attempt's
/// exhaustion it followed; every table is released.
#[test]
fn an_exhausted_partner_stream_is_a_resource_limit() {
    let (result, runtime) = run(
        PAIRS,
        streaming(FakeRuntime {
            exhaust_executions: 2,
            ..FakeRuntime::default()
        }),
    );
    let error = result.expect_err("both attempts ran out");
    assert_eq!(error.refusal_class(), Some(RefusalClass::ResourceLimit));
    assert!(error.exhausts_device_memory(), "{error}");
    assert_eq!(error.stage(), FileQueryStage::Execution);
    assert!(
        error.detail().contains(
            "after the shared tables ran out of device memory during Execution: \
             fake device memory exhaustion"
        ),
        "{error}"
    );
    assert_eq!(runtime.executions, ["resident", "streamed"]);
    assert_eq!(runtime.released, ["table:rides", "program", "context"]);
    assert_eq!(runtime.live_tables, 0);
}

/// A runtime whose every reclaim reports bytes released while the execution
/// keeps running out reruns at most `RECLAIM_TIERS` times over the shared
/// attempt and the streamed retry together, then fails with the
/// exhaustion's resource limit.
#[test]
fn reclaim_reruns_are_bounded_across_the_partner_retry() {
    let (result, runtime) = run(
        PAIRS,
        streaming(FakeRuntime {
            exhaust_executions: usize::MAX,
            reclaimable: [64; 8].into(),
            ..FakeRuntime::default()
        }),
    );
    let error = result.expect_err("every attempt ran out");
    assert_eq!(error.refusal_class(), Some(RefusalClass::ResourceLimit));
    assert_eq!(runtime.reclaims, 2);
    assert_eq!(
        runtime.executions,
        ["resident", "resident", "resident", "streamed"]
    );
}

/// A shared table that is not the partner's table
/// (`GroupedInputProjection::loads_same_table`): its decode of `origin`
/// names the streamed Read's ST_X consumer, it decodes the streamed Read's
/// `destination` as well, or it carries the streamed Read's `depot`. The
/// retry releases it before loading the partner's table. Grouped by the
/// partner's own `depot`, the tables are equal and the shared one is kept.
#[test]
fn a_shared_table_that_is_not_the_partners_loads_again() {
    let cases = [
        ("decode consumer", X_PAIRS.to_owned(), false),
        ("second decode", TWO_DECODE_PAIRS.to_owned(), false),
        ("surplus field", depot_pairs("p"), false),
        ("equal fields", depot_pairs("q"), true),
    ];
    for (case, sql, kept) in cases {
        let (result, runtime) = run(
            &sql,
            streaming(FakeRuntime {
                exhaust_executions: 1,
                ..FakeRuntime::default()
            }),
        );
        result.unwrap_or_else(|error| panic!("{case}: {error}"));
        assert_eq!(runtime.executions, ["resident", "streamed"], "{case}");
        let resident: Vec<usize> = runtime.loaded_reads.iter().map(Vec::len).collect();
        let expected: &[usize] = if kept { &[2] } else { &[2, 1] };
        assert_eq!(resident, expected, "{case}");
        assert_eq!(runtime.rebound.len(), usize::from(kept), "{case}");
        if !kept {
            assert_eq!(runtime.live_at_load[1], 0, "{case}");
        }
        assert_eq!(runtime.live_tables, 0, "{case}");
    }
}

/// A plan with a partner-stream fallback loads its shared table as the
/// fallback loads its resident tables (`load_resident_projected`), which
/// release decoded WKB bytes no Read reads raw: a Read that returns the WKB
/// keeps it in the shared table (`GroupedGeometryProjection::keeps_wkb`),
/// and a column the Reads only decode does not.
#[test]
fn a_shared_attempt_keeps_the_wkb_a_read_returns() {
    // (field 3 `origin`, field 4 `destination`)
    for (sql, kept) in [
        (WKB_PAIRS, [(3, true), (4, false)]),
        (TWO_DECODE_PAIRS, [(3, false), (4, false)]),
    ] {
        let (result, runtime) = run(sql, streaming(FakeRuntime::default()));
        result.unwrap_or_else(|error| panic!("{sql}: {error}"));
        assert_eq!(runtime.executions, ["resident"], "{sql}");
        assert_eq!(runtime.loaded_reads[0].len(), 2, "{sql}");
        assert_eq!(runtime.resident_loads, ["rides"], "{sql}");
        let mut decodes: Vec<(u32, bool)> = runtime.loaded[0]
            .geometry_fields
            .iter()
            .copied()
            .zip(runtime.resident_kept_wkb[0].iter().copied())
            .collect();
        decodes.sort_unstable();
        assert_eq!(decodes, kept, "{sql}");
    }
}

/// A partitionable input loads as a 0-row stand-in for its partitions, a
/// table that never holds its input complete: the retry with the partner
/// streamed plans that input again and loads a stand-in of its own, so the
/// partitions it executes hold `zone`'s rows.
#[test]
fn the_partner_retry_loads_a_partitioned_input_again() {
    let partitions = chunks(&[(0, 5), (5, 4)]);
    let (result, runtime) = run(
        ZONE_PAIRS,
        streaming(FakeRuntime {
            exhaust_executions: 1,
            partition_plan: Some(partitions.clone()),
            ..FakeRuntime::default()
        }),
    );
    result.unwrap();
    assert_eq!(runtime.executions, ["partitioned:2", "partitioned:2"]);
    let zone_plans: Vec<bool> = runtime
        .partition_planned
        .iter()
        .filter(|(input, _)| input == "zone")
        .map(|(_, streamed)| *streamed)
        .collect();
    assert_eq!(zone_plans.last(), Some(&true));
    let stand_ins = runtime
        .streamed_loads
        .iter()
        .filter(|(input, chunk)| input == "zone" && chunk.row_count == 0)
        .count();
    assert_eq!(stand_ins, 2);
    assert!(runtime.rebound.iter().all(|(table, _)| table != "zone"));
    let (resident, streamed, _, executed) = runtime.partitioned_execution.unwrap();
    assert_eq!(resident, ["rides", "zone"]);
    assert_eq!(streamed.as_deref(), Some("rides"));
    assert_eq!(executed, partitions);
    assert_eq!(runtime.live_tables, 0);
}

/// A reclaim that itself runs out of device memory ends the shared attempt
/// with the partitionable input's 0-row stand-in still loaded. The stand-in
/// holds no rows of its input, so the retry with the partner streamed does
/// not keep it: it plans that input again and executes it in partitions.
#[test]
fn a_failed_reclaim_does_not_keep_a_partition_stand_in() {
    let (result, runtime) = run(
        ZONE_PAIRS,
        streaming(FakeRuntime {
            exhaust_executions: 1,
            partition_plan: Some(chunks(&[(0, 5), (5, 4)])),
            reclaim_failure: Some(FakeError::EXHAUSTED),
            ..FakeRuntime::default()
        }),
    );
    result.unwrap();
    assert_eq!(runtime.executions, ["partitioned:2", "partitioned:2"]);
    assert_eq!(runtime.live_tables, 0);
}
