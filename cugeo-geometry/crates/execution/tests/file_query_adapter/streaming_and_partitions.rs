// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Streamed scans, partitioned region inputs and exhaustion retries through FakeRuntime.

use super::*;
use cugeo_geometry_execution::failure::RefusalClass;

#[test]
fn q2_streams_its_point_input_after_the_resident_region_input() {
    let runtime = FakeRuntime {
        stream_plan: Some(chunks(&[(0, 10), (10, 7)])),
        ..FakeRuntime::default()
    };
    let mut adapter = FileQueryAdapter::new(runtime, FileQueryConfig::new(q2_catalog()));
    adapter
        .execute(Q2, &Sources::for_relations(&["trip", "zone"]))
        .unwrap();
    let runtime = adapter.into_runtime();
    // A plan against the whole envelope needs two chunks, so the resident
    // (filtered) region loads whole and first, the scan is re-planned under
    // what it leaves, and only the first point chunk loads before execution.
    assert_eq!(runtime.loaded.len(), 1);
    assert_eq!(runtime.loaded[0].relation, "zone");
    assert_eq!(runtime.resident_loads, ["zone"]);
    assert_eq!(
        runtime.stream_planned_with,
        [Vec::<String>::new(), vec!["zone".to_owned()]]
    );
    assert_eq!(
        runtime.streamed_loads,
        [("trip".to_owned(), chunks(&[(0, 10)])[0])]
    );
    assert_eq!(
        runtime.streamed_execution,
        Some((
            vec!["zone".to_owned()],
            "trip".to_owned(),
            chunks(&[(0, 10), (10, 7)])
        ))
    );
    assert_eq!(runtime.execute_calls, 0);
    assert_eq!(
        runtime.released,
        ["result", "table:zone", "program", "context"]
    );
}

/// Q4's region input does not fit: it loads as a 0-row table at its
/// resident position, the point input streams after it, and execution gets
/// both the chunk plan and the partition plan.
#[test]
fn a_region_input_that_does_not_fit_executes_as_partitions() {
    let runtime = FakeRuntime {
        stream_plan: Some(chunks(&[(0, 10), (10, 7)])),
        partition_plan: Some(chunks(&[(0, 5), (5, 4)])),
        ..FakeRuntime::default()
    };
    let mut adapter = FileQueryAdapter::new(runtime, FileQueryConfig::new(q4_catalog()));
    adapter
        .execute(Q4, &Sources::for_relations(&["trip", "zone"]))
        .unwrap();
    let runtime = adapter.into_runtime();
    assert_eq!(runtime.partition_planned, [("zone".to_owned(), true)]);
    assert!(runtime.resident_loads.is_empty());
    assert_eq!(
        runtime.streamed_loads,
        [
            ("zone".to_owned(), chunks(&[(0, 0)])[0]),
            ("trip".to_owned(), chunks(&[(0, 10)])[0])
        ]
    );
    assert_eq!(
        runtime.partitioned_execution,
        Some((
            vec!["zone".to_owned()],
            Some("trip".to_owned()),
            0,
            chunks(&[(0, 5), (5, 4)])
        ))
    );
    assert!(runtime.streamed_execution.is_none());
    assert_eq!(runtime.execute_calls, 0);
    assert_eq!(
        runtime.released,
        ["result", "table:zone", "program", "context"]
    );
}

/// A region input that fits (or splits into one partition) loads and
/// executes exactly as without partitioning.
#[test]
fn a_region_input_that_fits_stays_resident() {
    for plan in [None, Some(chunks(&[(0, 9)]))] {
        let runtime = FakeRuntime {
            stream_plan: Some(chunks(&[(0, 10), (10, 7)])),
            partition_plan: plan.clone(),
            ..FakeRuntime::default()
        };
        let mut adapter = FileQueryAdapter::new(runtime, FileQueryConfig::new(q4_catalog()));
        adapter
            .execute(Q4, &Sources::for_relations(&["trip", "zone"]))
            .unwrap();
        let runtime = adapter.into_runtime();
        assert_eq!(runtime.partition_planned, [("zone".to_owned(), true)]);
        assert_eq!(runtime.resident_loads, ["zone"], "{plan:?}");
        assert!(runtime.partitioned_execution.is_none());
        assert_eq!(
            runtime.streamed_execution,
            Some((
                vec!["zone".to_owned()],
                "trip".to_owned(),
                chunks(&[(0, 10), (10, 7)])
            ))
        );
    }
}

/// Without a streamed input (the point input fits one chunk) the region
/// input is still partitioned, and the point input is resident.
#[test]
fn a_partitioned_region_input_needs_no_streamed_input() {
    let runtime = FakeRuntime {
        stream_plan: Some(chunks(&[(0, 17)])),
        partition_plan: Some(chunks(&[(0, 5), (5, 4)])),
        ..FakeRuntime::default()
    };
    let mut adapter = FileQueryAdapter::new(runtime, FileQueryConfig::new(q4_catalog()));
    adapter
        .execute(Q4, &Sources::for_relations(&["trip", "zone"]))
        .unwrap();
    let runtime = adapter.into_runtime();
    assert_eq!(runtime.partition_planned, [("zone".to_owned(), false)]);
    // Planned under the memory the resident trip input leaves.
    assert_eq!(runtime.planned_after, [vec!["trip".to_owned()]]);
    assert_eq!(
        runtime.partitioned_execution,
        Some((
            vec!["zone".to_owned(), "trip".to_owned()],
            None,
            0,
            chunks(&[(0, 5), (5, 4)])
        ))
    );
}

/// Partitions are admitted like streamed chunks: contiguous from row 0 and
/// nonempty.
#[test]
fn a_partition_plan_with_a_gap_is_refused() {
    for (plan, limits) in [
        (chunks(&[(0, 5), (6, 4)]), GroupedRequestLimits::default()),
        (
            chunks(&[(0, 18), (19, 5)]),
            GroupedRequestLimits {
                maximum_rows_per_input: 17,
                ..GroupedRequestLimits::default()
            },
        ),
    ] {
        let runtime = FakeRuntime {
            stream_plan: Some(chunks(&[(0, 10), (10, 7)])),
            partition_plan: Some(plan.clone()),
            ..FakeRuntime::default()
        };
        let mut config = FileQueryConfig::new(q4_catalog());
        config.request_limits = limits;
        let mut adapter = FileQueryAdapter::new(runtime, config);
        let error = adapter
            .execute(Q4, &Sources::for_relations(&["trip", "zone"]))
            .unwrap_err();
        assert_eq!(
            (
                error.stage(),
                error.refusal_class(),
                error.sqlstate(),
                error.native_status()
            ),
            (FileQueryStage::InputAdmission, None, None, None),
            "{plan:?}: {error}"
        );
        assert!(!error.exhausts_resources(), "{plan:?}: {error}");
        assert!(adapter.into_runtime().partitioned_execution.is_none());
    }
}

/// Q4 reads its region input as an INNER SPATIAL_JOIN's region side, so it
/// is offered; Q11 reads one region input as the region side of two joins,
/// and Q2's scalar constant side is not a region input: neither is offered.
#[test]
fn only_region_inputs_are_offered_for_partitioning() {
    for (sql, catalog, offered) in [
        (Q4, q4_catalog(), true),
        (Q11, q11_catalog(), false),
        (Q2, q2_catalog(), false),
    ] {
        let runtime = FakeRuntime {
            stream_plan: Some(chunks(&[(0, 10), (10, 7)])),
            ..FakeRuntime::default()
        };
        let mut adapter = FileQueryAdapter::new(runtime, FileQueryConfig::new(catalog));
        adapter
            .execute(sql, &Sources::for_relations(&["trip", "zone"]))
            .unwrap();
        let runtime = adapter.into_runtime();
        assert_eq!(
            runtime.partition_planned,
            if offered {
                vec![("zone".to_owned(), true)]
            } else {
                Vec::new()
            },
            "{sql}"
        );
    }
}

fn trip_zone_customer_catalog() -> SqlCatalog {
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([
            relation(
                "trip",
                "trip-full-domain",
                [
                    SqlColumnSchema::new("t_tripkey", ValueType::int64(false)),
                    SqlColumnSchema::new("t_pickuploc", ValueType::binary(false)),
                ],
            ),
            relation(
                "zone",
                "zone-full-domain",
                [
                    SqlColumnSchema::new("z_zonekey", ValueType::int64(false)),
                    SqlColumnSchema::new("z_boundary", ValueType::binary(true)),
                ],
            ),
            relation(
                "customer",
                "customer-full-domain",
                [SqlColumnSchema::new("c_custkey", ValueType::int64(false))],
            ),
        ])
        .unwrap();
    catalog
}

/// Three inputs: the point input streams, the zones (the row side of a
/// CONSTANT_JOIN with one customer key, feeding an INNER SPATIAL_JOIN's
/// region side) are partitioned, and the customer input stays resident.
/// Resident tables keep binding (FROM) order without the streamed input,
/// and the partitioned position indexes that list, so it moves with the
/// binding order and with whether the point input streams.
#[test]
fn three_inputs_map_resident_streamed_and_partitioned_positions() {
    let sql = |constant_first: bool| {
        let (left, right) = (
            "zone zz",
            "(SELECT c.c_custkey FROM customer c ORDER BY c.c_custkey LIMIT 1) one",
        );
        let (left, right) = if constant_first {
            (right, left)
        } else {
            (left, right)
        };
        format!(
            "SELECT z.z_zonekey, COUNT(*) AS c FROM trip t JOIN (SELECT zz.z_zonekey, zz.z_boundary \
             FROM {left} CROSS JOIN {right} WHERE zz.z_zonekey > one.c_custkey) z \
             ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary)) \
             GROUP BY z.z_zonekey"
        )
    };
    for (constant_first, stream_plan, resident, position) in [
        (
            false,
            chunks(&[(0, 10), (10, 7)]),
            &["zone", "customer"][..],
            0,
        ),
        (
            true,
            chunks(&[(0, 10), (10, 7)]),
            &["customer", "zone"][..],
            1,
        ),
        (
            false,
            chunks(&[(0, 17)]),
            &["trip", "zone", "customer"][..],
            1,
        ),
        (
            true,
            chunks(&[(0, 17)]),
            &["trip", "customer", "zone"][..],
            2,
        ),
    ] {
        let streams = stream_plan.len() > 1;
        let runtime = FakeRuntime {
            stream_plan: Some(stream_plan),
            partition_plan: Some(chunks(&[(0, 5), (5, 4)])),
            ..FakeRuntime::default()
        };
        let mut adapter =
            FileQueryAdapter::new(runtime, FileQueryConfig::new(trip_zone_customer_catalog()));
        let sql = sql(constant_first);
        adapter
            .execute(&sql, &Sources::for_relations(&["trip", "zone", "customer"]))
            .unwrap();
        let runtime = adapter.into_runtime();
        assert_eq!(
            runtime.partition_planned,
            [("zone".to_owned(), streams)],
            "{sql}"
        );
        // Planned under the memory every other resident input leaves.
        let others = resident
            .iter()
            .filter(|name| **name != "zone")
            .map(|name| name.to_string())
            .collect::<Vec<_>>();
        assert_eq!(runtime.planned_after, [others], "{sql}");
        let mut expected_loads = vec![("zone".to_owned(), chunks(&[(0, 0)])[0])];
        if streams {
            expected_loads.push(("trip".to_owned(), chunks(&[(0, 10)])[0]));
        }
        assert_eq!(runtime.streamed_loads, expected_loads, "{sql}");
        let (tables, streamed, input, partitions) = runtime
            .partitioned_execution
            .clone()
            .unwrap_or_else(|| panic!("not partitioned: {sql}"));
        assert_eq!(tables, resident, "{sql}");
        assert_eq!(streamed.as_deref(), streams.then_some("trip"), "{sql}");
        assert_eq!(input, position, "{sql}");
        assert_eq!(tables[input], "zone", "{sql}");
        assert_eq!(partitions, chunks(&[(0, 5), (5, 4)]), "{sql}");
        assert!(runtime.streamed_execution.is_none(), "{sql}");
        assert_eq!(runtime.execute_calls, 0, "{sql}");
        let mut released = vec!["result".to_owned()];
        released.extend(resident.iter().rev().map(|name| format!("table:{name}")));
        released.extend(["program".to_owned(), "context".to_owned()]);
        assert_eq!(runtime.released, released, "{sql}");
    }
}

fn q4_exhaustion_runtime() -> FakeRuntime {
    FakeRuntime {
        stream_plan: Some(chunks(&[(0, 10), (10, 7)])),
        exhaustion_plans: vec![chunks(&[(0, 5), (5, 4)]), chunks(&[(0, 3), (3, 3), (6, 3)])],
        ..FakeRuntime::default()
    }
}

/// A resident attempt that runs out of device memory, while executing or
/// while loading its region input, is released and retried once with the
/// region input partitioned, planned after the release; only the retry's
/// result is exported.
#[test]
fn an_exhausted_resident_attempt_is_retried_partitioned() {
    for at_load in [false, true] {
        let mut runtime = q4_exhaustion_runtime();
        if at_load {
            runtime.exhaust_partitionable_load = true;
        } else {
            runtime.exhaust_executions = 1;
        }
        let mut adapter = FileQueryAdapter::new(runtime, FileQueryConfig::new(q4_catalog()));
        adapter
            .execute(Q4, &Sources::for_relations(&["trip", "zone"]))
            .unwrap();
        let runtime = adapter.into_runtime();
        assert_eq!(
            runtime.partition_requests,
            [
                PartitionRequest::IfNeeded,
                PartitionRequest::AfterExhaustion { halvings: 0 }
            ]
        );
        let expected: &[&str] = if at_load {
            &["partitioned:2"]
        } else {
            &["streamed", "partitioned:2"]
        };
        assert_eq!(runtime.executions, expected, "at_load {at_load}");
        assert_eq!(
            runtime.partitioned_execution,
            Some((
                vec!["zone".to_owned()],
                Some("trip".to_owned()),
                0,
                chunks(&[(0, 5), (5, 4)])
            ))
        );
        // The failed attempt's zone table is released before the retry; a
        // failed load hands nothing back.
        let expected: &[&str] = if at_load {
            &["result", "table:zone", "program", "context"]
        } else {
            &["table:zone", "result", "table:zone", "program", "context"]
        };
        assert_eq!(runtime.released, expected, "at_load {at_load}");
    }
}

/// A device memory exhaustion first asks the runtime to release what its
/// context retains for later queries: when that releases bytes, the attempt
/// that ran out is released and run again as it was, before any partition
/// fallback, also for a request with no partitionable input (Q2). When it
/// releases nothing, the exhaustion falls back to partitions as before.
#[test]
fn a_device_exhaustion_reclaims_retained_memory_before_partitioning() {
    for at_load in [false, true] {
        let mut runtime = FakeRuntime {
            reclaimable: [64].into(),
            ..q4_exhaustion_runtime()
        };
        if at_load {
            runtime.exhaust_partitionable_load = true;
        } else {
            runtime.exhaust_executions = 1;
        }
        let mut adapter = FileQueryAdapter::new(runtime, FileQueryConfig::new(q4_catalog()));
        adapter
            .execute(Q4, &Sources::for_relations(&["trip", "zone"]))
            .unwrap();
        let runtime = adapter.into_runtime();
        assert_eq!(runtime.reclaims, 1, "at_load {at_load}");
        // The rerun plans its partitions again, after the release.
        assert_eq!(
            runtime.partition_requests,
            [PartitionRequest::IfNeeded, PartitionRequest::IfNeeded]
        );
        let expected: &[&str] = if at_load {
            &["streamed"]
        } else {
            &["streamed", "streamed"]
        };
        assert_eq!(runtime.executions, expected, "at_load {at_load}");
        assert_eq!(
            runtime.resident_loads,
            ["zone", "zone"],
            "at_load {at_load}"
        );
        let expected: &[&str] = if at_load {
            &["result", "table:zone", "program", "context"]
        } else {
            &["table:zone", "result", "table:zone", "program", "context"]
        };
        assert_eq!(runtime.released, expected, "at_load {at_load}");
    }

    let runtime = FakeRuntime {
        exhaust_executions: 1,
        reclaimable: [64].into(),
        ..q4_exhaustion_runtime()
    };
    let mut adapter = FileQueryAdapter::new(runtime, FileQueryConfig::new(q2_catalog()));
    adapter
        .execute(Q2, &Sources::for_relations(&["trip", "zone"]))
        .unwrap();
    let runtime = adapter.into_runtime();
    assert_eq!(runtime.reclaims, 1);
    assert!(runtime.partition_requests.is_empty());
    assert_eq!(runtime.executions, ["streamed", "streamed"]);

    // Nothing to reclaim: one ask per exhaustion, then partitions.
    let runtime = FakeRuntime {
        exhaust_executions: 2,
        reclaimable: [64].into(),
        ..q4_exhaustion_runtime()
    };
    let mut adapter = FileQueryAdapter::new(runtime, FileQueryConfig::new(q4_catalog()));
    adapter
        .execute(Q4, &Sources::for_relations(&["trip", "zone"]))
        .unwrap();
    let runtime = adapter.into_runtime();
    assert_eq!(runtime.reclaims, 2);
    assert_eq!(
        runtime.executions,
        ["streamed", "streamed", "partitioned:2"]
    );
    assert_eq!(
        runtime.partition_requests,
        [
            PartitionRequest::IfNeeded,
            PartitionRequest::IfNeeded,
            PartitionRequest::AfterExhaustion { halvings: 0 }
        ]
    );
}

/// A runtime whose every reclaim reports bytes released while the
/// execution keeps running out (released memory that does not stay free)
/// reruns at most `RECLAIM_TIERS` times, then falls back to partitions, or,
/// with no partitionable input, fails with the exhaustion's resource limit.
#[test]
fn reclaim_reruns_are_bounded_by_the_runtimes_tiers() {
    let runtime = FakeRuntime {
        exhaust_executions: usize::MAX,
        reclaimable: [64; 8].into(),
        ..q4_exhaustion_runtime()
    };
    let mut adapter = FileQueryAdapter::new(runtime, FileQueryConfig::new(q2_catalog()));
    let error = adapter
        .execute(Q2, &Sources::for_relations(&["trip", "zone"]))
        .unwrap_err();
    assert_eq!(
        error.refusal_class(),
        Some(cugeo_geometry_execution::failure::RefusalClass::ResourceLimit)
    );
    let runtime = adapter.into_runtime();
    assert_eq!(runtime.reclaims, 2);
    assert_eq!(runtime.executions, ["streamed", "streamed", "streamed"]);

    let runtime = FakeRuntime {
        exhaust_executions: 3,
        reclaimable: [64; 8].into(),
        ..q4_exhaustion_runtime()
    };
    let mut adapter = FileQueryAdapter::new(runtime, FileQueryConfig::new(q4_catalog()));
    adapter
        .execute(Q4, &Sources::for_relations(&["trip", "zone"]))
        .unwrap();
    let runtime = adapter.into_runtime();
    assert_eq!(runtime.reclaims, 2);
    assert_eq!(
        runtime.executions,
        ["streamed", "streamed", "streamed", "partitioned:2"]
    );
}

/// Host memory exhaustion and failures that are no exhaustion release
/// nothing retained: the runtime is not asked.
#[test]
fn only_a_device_exhaustion_reclaims_retained_memory() {
    for (status, fail_streamed) in [
        (Some(CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED), None),
        (None, Some(false)),
    ] {
        let runtime = FakeRuntime {
            exhaust_executions: usize::from(fail_streamed.is_none()),
            exhaust_status: status,
            fail_streamed,
            reclaimable: [64].into(),
            ..q4_exhaustion_runtime()
        };
        let mut adapter = FileQueryAdapter::new(runtime, FileQueryConfig::new(q4_catalog()));
        let _ = adapter.execute(Q4, &Sources::for_relations(&["trip", "zone"]));
        let runtime = adapter.into_runtime();
        assert_eq!(runtime.reclaims, 0, "status {status:?}");
    }
}

/// A partitioned attempt that runs out of device memory is retried with
/// more partitions; a retry plan with no more partitions than the one that
/// failed is skipped for the next halving.
#[test]
fn an_exhausted_partitioned_attempt_is_retried_with_more_partitions() {
    let runtime = FakeRuntime {
        partition_plan: Some(chunks(&[(0, 5), (5, 4)])),
        exhaust_executions: 1,
        ..q4_exhaustion_runtime()
    };
    let mut adapter = FileQueryAdapter::new(runtime, FileQueryConfig::new(q4_catalog()));
    adapter
        .execute(Q4, &Sources::for_relations(&["trip", "zone"]))
        .unwrap();
    let runtime = adapter.into_runtime();
    assert_eq!(
        runtime.partition_requests,
        [
            PartitionRequest::IfNeeded,
            PartitionRequest::AfterExhaustion { halvings: 0 },
            PartitionRequest::AfterExhaustion { halvings: 1 }
        ]
    );
    assert_eq!(runtime.executions, ["partitioned:2", "partitioned:3"]);
    assert_eq!(
        runtime.released,
        ["table:zone", "result", "table:zone", "program", "context"]
    );
}

/// A value-domain error (`CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE`,
/// `CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO` or `CUGEO_GEOMETRY_CUDF_DATETIME_VALUE_OUT_OF_RANGE`, such as
/// PostgreSQL's "interval out of range") or a value limit (`CUGEO_GEOMETRY_CUDF_VALUE_LIMIT_EXCEEDED`)
/// is decided by the values, so the adapter returns it from the first
/// attempt: no partitions are planned after it and the input is not read
/// again. A resource refusal of the same execution
/// (`CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED`, `CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED` or
/// `CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED`) is retried with the region input
/// partitioned, reading the input again. By api.h's taxonomy
/// the value-domain error is PostgreSQL's data exception (its exact
/// condition, no refusal) and the value limit is a missing capability (`0A000`).
#[test]
fn value_domain_errors_are_not_retried_as_exhaustion() {
    let trip_reads = |runtime: &FakeRuntime| {
        runtime
            .streamed_loads
            .iter()
            .filter(|(relation, _)| relation == "trip")
            .count()
    };
    for (status, retried, class, sqlstate) in [
        (
            CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE,
            false,
            None,
            Some("22003"),
        ),
        (
            CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO,
            false,
            None,
            Some("22012"),
        ),
        (
            CUGEO_GEOMETRY_CUDF_DATETIME_VALUE_OUT_OF_RANGE,
            false,
            None,
            Some("22008"),
        ),
        (
            CUGEO_GEOMETRY_CUDF_VALUE_LIMIT_EXCEEDED,
            false,
            Some(cugeo_geometry_execution::failure::RefusalClass::MissingCapability),
            Some("0A000"),
        ),
        (CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, true, None, None),
        (CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED, true, None, None),
        (CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED, true, None, None),
    ] {
        let runtime = FakeRuntime {
            exhaust_executions: 1,
            exhaust_status: Some(status),
            ..q4_exhaustion_runtime()
        };
        let mut adapter = FileQueryAdapter::new(runtime, FileQueryConfig::new(q4_catalog()));
        let outcome = adapter.execute(Q4, &Sources::for_relations(&["trip", "zone"]));
        let runtime = adapter.into_runtime();
        if retried {
            assert!(outcome.is_ok(), "status {status}");
            assert_eq!(
                runtime.partition_requests,
                [
                    PartitionRequest::IfNeeded,
                    PartitionRequest::AfterExhaustion { halvings: 0 }
                ],
                "status {status}"
            );
            assert_eq!(runtime.executions, ["streamed", "partitioned:2"]);
            // The retry reads the streamed trip input again.
            assert_eq!(trip_reads(&runtime), 2, "status {status}");
        } else {
            let error = outcome.unwrap_err();
            assert_eq!(error.stage(), FileQueryStage::Execution);
            assert_eq!(error.native_status(), Some(status), "{error}");
            assert!(!error.exhausts_device_memory(), "{error}");
            assert_eq!(
                (error.refusal_class(), error.sqlstate()),
                (class, sqlstate),
                "{error}"
            );
            assert_eq!(runtime.partition_requests, [PartitionRequest::IfNeeded]);
            assert_eq!(runtime.executions, ["streamed"]);
            assert_eq!(runtime.resident_loads, ["zone"]);
            assert_eq!(trip_reads(&runtime), 1);
        }
    }
}

/// Exhaustion at every partition size ends when the runtime has none
/// smaller: the last exhaustion is returned as a resource limit, naming the
/// retries and the memory it ran out of, and every table of every attempt is
/// released. `CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED` (a device memory limit, or a cugeo-geometry-cuda
/// capacity decline) ends the same way as device memory running out.
#[test]
fn exhaustion_at_the_smallest_partitions_is_returned() {
    use cugeo_geometry_execution::file_query::RejectionLayer;

    // The fallback SQLSTATE is defined by this crate's contracts/refusal-classes.toml;
    // the native status by cugeo-geometry/backends/cudf/contracts/status-classes.toml.
    for (status, memory, other, sqlstate) in [
        (None, "device memory ran out", "host memory", "53000"),
        (
            Some(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED),
            "device memory ran out",
            "host memory",
            "53000",
        ),
        (
            Some(CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED),
            "host memory ran out",
            "device memory",
            "53200",
        ),
    ] {
        let host = status == Some(CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED);
        let runtime = FakeRuntime {
            exhaust_executions: usize::MAX,
            exhaust_status: status,
            ..q4_exhaustion_runtime()
        };
        let mut adapter = FileQueryAdapter::new(runtime, FileQueryConfig::new(q4_catalog()));
        let error = adapter
            .execute(Q4, &Sources::for_relations(&["trip", "zone"]))
            .unwrap_err();
        assert_eq!(error.stage(), FileQueryStage::Execution);
        assert_eq!(error.native_status(), status, "{error}");
        assert_eq!(
            error.layer(),
            if status.is_some() {
                RejectionLayer::Native
            } else {
                RejectionLayer::Planner
            }
        );
        assert_eq!(error.sql_code(), None);
        assert_eq!(error.sqlstate(), Some(sqlstate));
        assert_eq!(error.exhausts_device_memory(), !host, "{error}");
        assert_eq!(error.exhausts_host_memory(), host, "{error}");
        assert_eq!(
            error.refusal_class(),
            Some(cugeo_geometry_execution::failure::RefusalClass::ResourceLimit),
            "{error}"
        );
        // The returned exhaustion names the memory, partitions and retries.
        assert!(
            error.detail().contains(&format!(
                "{memory} with the partitionable input in 3 row-range partition(s) after 2 retries"
            )),
            "{error}"
        );
        assert!(!error.detail().contains(other), "{error}");
        let runtime = adapter.into_runtime();
        assert_eq!(
            runtime.executions,
            ["streamed", "partitioned:2", "partitioned:3"]
        );
        assert_eq!(
            runtime.partition_requests,
            [
                PartitionRequest::IfNeeded,
                PartitionRequest::AfterExhaustion { halvings: 0 },
                PartitionRequest::AfterExhaustion { halvings: 1 },
                PartitionRequest::AfterExhaustion { halvings: 2 }
            ]
        );
        assert_eq!(
            runtime.released,
            [
                "table:zone",
                "table:zone",
                "table:zone",
                "program",
                "context"
            ]
        );
    }
}

/// A retry that fails other than by exhaustion returns its own failure,
/// naming the memory the exhaustion before it ran out of.
#[test]
fn a_failed_retry_names_the_exhaustion_it_followed() {
    for (status, memory, other) in [
        (None, "after device memory ran out", "host memory"),
        (
            Some(CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED),
            "after host memory ran out",
            "device memory",
        ),
    ] {
        let runtime = FakeRuntime {
            exhaust_executions: 1,
            exhaust_status: status,
            refusals: [(
                FileQueryStage::Execution,
                FakeError::other_refusal("fake retry failure"),
            )]
            .into(),
            ..q4_exhaustion_runtime()
        };
        let mut adapter = FileQueryAdapter::new(runtime, FileQueryConfig::new(q4_catalog()));
        let error = adapter
            .execute(Q4, &Sources::for_relations(&["trip", "zone"]))
            .unwrap_err();
        assert!(!error.exhausts_resources(), "{error}");
        assert!(
            error
                .detail()
                .starts_with("fake retry failure; this was retry 1 "),
            "{error}"
        );
        assert!(error.detail().contains(memory), "{error}");
        assert!(!error.detail().contains(other), "{error}");
        let runtime = adapter.into_runtime();
        assert_eq!(runtime.executions, ["streamed", "partitioned:2"]);
    }
}

/// Only an exhaustion is retried, and only when the request has a
/// partitionable input: other failures, and Q2 (no partitionable input),
/// return the first attempt's error.
#[test]
fn only_an_exhaustion_with_a_partitionable_input_is_retried() {
    let runtime = FakeRuntime {
        fail_streamed: Some(false),
        ..q4_exhaustion_runtime()
    };
    let mut adapter = FileQueryAdapter::new(runtime, FileQueryConfig::new(q4_catalog()));
    let error = adapter
        .execute(Q4, &Sources::for_relations(&["trip", "zone"]))
        .unwrap_err();
    assert_eq!(error.stage(), FileQueryStage::Execution);
    let runtime = adapter.into_runtime();
    assert_eq!(runtime.partition_requests, [PartitionRequest::IfNeeded]);
    assert_eq!(runtime.executions, ["streamed"]);

    let runtime = FakeRuntime {
        exhaust_executions: 1,
        ..q4_exhaustion_runtime()
    };
    let mut adapter = FileQueryAdapter::new(runtime, FileQueryConfig::new(q2_catalog()));
    let error = adapter
        .execute(Q2, &Sources::for_relations(&["trip", "zone"]))
        .unwrap_err();
    assert_eq!(error.detail(), "fake device memory exhaustion");
    let runtime = adapter.into_runtime();
    assert!(runtime.partition_requests.is_empty());
    assert_eq!(runtime.executions, ["streamed"]);
}

#[test]
fn a_later_chunk_load_failure_is_an_input_load_failure() {
    for (fail, stage) in [
        (true, FileQueryStage::InputLoad),
        (false, FileQueryStage::Execution),
    ] {
        let runtime = FakeRuntime {
            stream_plan: Some(chunks(&[(0, 10), (10, 7)])),
            fail_streamed: Some(fail),
            ..FakeRuntime::default()
        };
        let mut adapter = FileQueryAdapter::new(runtime, FileQueryConfig::new(q2_catalog()));
        let error = adapter
            .execute(Q2, &Sources::for_relations(&["trip", "zone"]))
            .unwrap_err();
        assert_eq!(error.stage(), stage, "{error}");
        let runtime = adapter.into_runtime();
        assert_eq!(runtime.released, ["table:zone", "program", "context"]);
    }
}

/// An execution that raises the decode rejection a loaded input carries
/// fails at input load, resident, streamed and partitioned (the retry after
/// an exhausted streamed attempt), with the native status as raised; any
/// other execution failure with that status stays the execution's.
#[test]
fn an_execution_raising_an_input_rejection_is_an_input_load_failure() {
    use cugeo_geometry_execution::{
        data::c_abi::CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, file_query::RejectionLayer,
    };

    let other = FakeError::native(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH);
    for (failure, stage) in [
        (FakeError::INPUT_REJECTION, FileQueryStage::InputLoad),
        (other, FileQueryStage::Execution),
    ] {
        let resident = FakeRuntime {
            refusals: [(FileQueryStage::Execution, failure)].into(),
            ..FakeRuntime::default()
        };
        let streamed = FakeRuntime {
            stream_plan: Some(chunks(&[(0, 10), (10, 7)])),
            fail_streamed: Some(false),
            streamed_failure: Some(failure),
            ..FakeRuntime::default()
        };
        let partitioned = FakeRuntime {
            exhaust_executions: 1,
            refusals: [(FileQueryStage::Execution, failure)].into(),
            ..q4_exhaustion_runtime()
        };
        for (runtime, sql, catalog, executions) in [
            (resident, Q2, q2_catalog(), &["resident"][..]),
            (streamed, Q2, q2_catalog(), &["streamed"][..]),
            (
                partitioned,
                Q4,
                q4_catalog(),
                &["streamed", "partitioned:2"][..],
            ),
        ] {
            let mut adapter = FileQueryAdapter::new(runtime, FileQueryConfig::new(catalog));
            let error = adapter
                .execute(sql, &Sources::for_relations(&["trip", "zone"]))
                .unwrap_err();
            assert_eq!(error.stage(), stage, "{error}");
            assert_eq!(error.layer(), RejectionLayer::Native, "{error}");
            assert_eq!(
                error.native_status(),
                Some(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH),
                "{error}"
            );
            assert!(error.detail().starts_with(failure.message), "{error}");
            assert_eq!(adapter.into_runtime().executions, executions, "{error}");
        }
    }
}

#[test]
fn a_one_chunk_plan_reads_the_streamable_input_whole() {
    let runtime = FakeRuntime {
        stream_plan: Some(chunks(&[(0, 17)])),
        ..FakeRuntime::default()
    };
    let mut adapter = FileQueryAdapter::new(runtime, FileQueryConfig::new(q2_catalog()));
    adapter
        .execute(Q2, &Sources::for_relations(&["trip", "zone"]))
        .unwrap();
    let runtime = adapter.into_runtime();
    // One chunk against the whole envelope: no resident-first load and no
    // second plan; inputs load in binding order as a complete request.
    assert_eq!(runtime.stream_planned_with, [Vec::<String>::new()]);
    assert!(runtime.resident_loads.is_empty());
    assert!(runtime.streamed_loads.is_empty());
    assert!(runtime.streamed_execution.is_none());
    assert_eq!(runtime.execute_calls, 1);
    assert_eq!(
        runtime
            .loaded
            .iter()
            .map(|loaded| loaded.relation.as_str())
            .collect::<Vec<_>>(),
        ["trip", "zone"]
    );
}

#[test]
fn a_global_top_k_before_the_join_streams_its_point_input() {
    // The point-side TopK merges as the TopK of chunk TopKs, so Q4 streams its
    // trip input after the resident zones like any mergeable point reduction.
    let runtime = FakeRuntime {
        stream_plan: Some(chunks(&[(0, 10), (10, 7)])),
        ..FakeRuntime::default()
    };
    let mut adapter = FileQueryAdapter::new(runtime, FileQueryConfig::new(q4_catalog()));
    adapter
        .execute(Q4, &Sources::for_relations(&["trip", "zone"]))
        .unwrap();
    let runtime = adapter.into_runtime();
    assert_eq!(runtime.resident_loads, ["zone"]);
    assert_eq!(
        runtime.stream_planned_with,
        [Vec::<String>::new(), vec!["zone".to_owned()]]
    );
    assert_eq!(
        runtime.streamed_execution,
        Some((
            vec!["zone".to_owned()],
            "trip".to_owned(),
            chunks(&[(0, 10), (10, 7)])
        ))
    );
    assert_eq!(runtime.execute_calls, 0);
}

#[test]
fn streamed_plans_must_cover_contiguous_nonempty_rows() {
    use cugeo_geometry_execution::file_query::RejectionLayer;
    for (plan, limits) in [
        (chunks(&[(0, 5), (6, 5)]), GroupedRequestLimits::default()),
        (chunks(&[(1, 5), (6, 5)]), GroupedRequestLimits::default()),
        (chunks(&[(0, 0), (0, 5)]), GroupedRequestLimits::default()),
        (
            chunks(&[(0, 5), (5, 0), (5, 5)]),
            GroupedRequestLimits::default(),
        ),
        (
            chunks(&[(0, 5), (5, u64::from(u32::MAX))]),
            GroupedRequestLimits::default(),
        ),
        (
            chunks(&[(0, 18), (19, 5)]),
            GroupedRequestLimits {
                maximum_rows_per_input: 17,
                ..GroupedRequestLimits::default()
            },
        ),
        (
            chunks(&[(0, 18), (18, 0)]),
            GroupedRequestLimits {
                maximum_rows_per_input: 17,
                ..GroupedRequestLimits::default()
            },
        ),
        (
            chunks(&[(0, 18), (18, u64::from(u32::MAX))]),
            GroupedRequestLimits {
                maximum_rows_per_input: 17,
                ..GroupedRequestLimits::default()
            },
        ),
    ] {
        let runtime = FakeRuntime {
            stream_plan: Some(plan.clone()),
            ..FakeRuntime::default()
        };
        let mut config = FileQueryConfig::new(q2_catalog());
        config.request_limits = limits;
        let mut adapter = FileQueryAdapter::new(runtime, config);
        let error = adapter
            .execute(Q2, &Sources::for_relations(&["trip", "zone"]))
            .unwrap_err();
        assert_eq!(error.layer(), RejectionLayer::Planner, "{plan:?}: {error}");
        assert_eq!(
            (
                error.stage(),
                error.native_status(),
                error.refusal_class(),
                error.sqlstate()
            ),
            (FileQueryStage::InputAdmission, None, None, None),
            "{plan:?}: {error}"
        );
        assert!(!error.exhausts_resources(), "{plan:?}: {error}");
        let runtime = adapter.into_runtime();
        assert!(runtime.streamed_loads.is_empty(), "{plan:?}");
        assert!(runtime.streamed_execution.is_none(), "{plan:?}");
        assert_eq!(runtime.released, ["table:zone", "program", "context"]);
    }
}

#[test]
fn a_streamed_input_may_exceed_the_per_table_row_envelope_in_total() {
    // SF1000-scale trip input: every chunk is a legal libcudf table, while the
    // total (about 6.4 billion rows) is far beyond the signed-Int32 envelope.
    let per_chunk = CUGEO_GEOMETRY_CUDF_MAX_ROWS;
    let plan = chunks(&[
        (0, per_chunk),
        (per_chunk, per_chunk),
        (2 * per_chunk, per_chunk),
        (3 * per_chunk, 17),
    ]);
    let runtime = FakeRuntime {
        stream_plan: Some(plan.clone()),
        ..FakeRuntime::default()
    };
    let mut adapter = FileQueryAdapter::new(runtime, FileQueryConfig::new(q2_catalog()));
    adapter
        .execute(Q2, &Sources::for_relations(&["trip", "zone"]))
        .unwrap();
    let runtime = adapter.into_runtime();
    assert_eq!(runtime.streamed_loads, [("trip".to_owned(), plan[0])]);
    assert_eq!(runtime.streamed_execution.unwrap().2, plan);
}

#[test]
fn streamed_row_limits_bound_each_chunk_and_the_total() {
    use cugeo_geometry_execution::file_query::RejectionLayer;

    for (plan, limits, valid_limits) in [
        // A chunk above a smaller per-table context envelope (the resident
        // zone table has 17 rows).
        (
            chunks(&[(0, 17), (17, 18)]),
            GroupedRequestLimits {
                maximum_rows_per_input: 17,
                ..GroupedRequestLimits::default()
            },
            GroupedRequestLimits {
                maximum_rows_per_input: 18,
                ..GroupedRequestLimits::default()
            },
        ),
        // A total above the configured streamed envelope.
        (
            chunks(&[(0, 10), (10, 7)]),
            GroupedRequestLimits {
                maximum_streamed_rows_per_input: 16,
                ..GroupedRequestLimits::default()
            },
            GroupedRequestLimits {
                maximum_streamed_rows_per_input: 17,
                ..GroupedRequestLimits::default()
            },
        ),
    ] {
        let runtime = FakeRuntime {
            stream_plan: Some(plan.clone()),
            ..FakeRuntime::default()
        };
        let mut config = FileQueryConfig::new(q2_catalog());
        config.request_limits = limits;
        let mut adapter = FileQueryAdapter::new(runtime, config);
        let error = adapter
            .execute(Q2, &Sources::for_relations(&["trip", "zone"]))
            .unwrap_err();
        assert_eq!(
            (
                error.stage(),
                error.layer(),
                error.refusal_class(),
                error.sqlstate(),
                error.native_status()
            ),
            (
                FileQueryStage::InputAdmission,
                RejectionLayer::Planner,
                Some(RefusalClass::ResourceLimit),
                Some("54000"),
                None
            ),
            "{plan:?}: {error}"
        );
        assert!(!error.exhausts_resources(), "{plan:?}: {error}");
        assert!(!error.exhausts_host_memory(), "{plan:?}: {error}");
        assert!(!error.exhausts_device_memory(), "{plan:?}: {error}");
        let runtime = adapter.into_runtime();
        assert!(runtime.streamed_loads.is_empty(), "{plan:?}");
        assert!(runtime.streamed_execution.is_none(), "{plan:?}");
        assert_eq!(
            runtime.released,
            ["table:zone", "program", "context"],
            "{plan:?}"
        );

        let runtime = FakeRuntime {
            stream_plan: Some(plan.clone()),
            ..FakeRuntime::default()
        };
        let mut config = FileQueryConfig::new(q2_catalog());
        config.request_limits = valid_limits;
        let mut adapter = FileQueryAdapter::new(runtime, config);
        adapter
            .execute(Q2, &Sources::for_relations(&["trip", "zone"]))
            .unwrap();
        let runtime = adapter.into_runtime();
        assert_eq!(runtime.streamed_loads, [("trip".to_owned(), plan[0])]);
        assert_eq!(runtime.streamed_execution.unwrap().2, plan);
        assert_eq!(
            runtime.released,
            ["result", "table:zone", "program", "context"]
        );
    }
}

/// Every status an execution fails with yields the refusal class, SQLSTATE
/// and exhaustion flag of `tests/support/native_status_expectations.rs`, and
/// the class and flag tier 2 expects: tier 2 rejects a record that
/// contradicts the JSON rendering of the status tables (`status_classes.json`,
/// which tools/spatialbench_generalization/run.py reads through
/// `abi_mirrors.status_tables()`).
// Tier: every merge.
#[test]
fn native_statuses_imply_the_refusal_classes_tier_2_expects() {
    use cugeo_geometry_execution::query_cli::{CliFailure, LocalFileQueryError};
    let copy: serde_json::Value = serde_json::from_str(include_str!(concat!(
        env!("OUT_DIR"),
        "/status_classes.json"
    )))
    .unwrap();
    let statuses = copy["cugeo_geometry_cudf_statuses"].as_object().unwrap();
    assert_eq!(
        statuses.len(),
        cugeo_geometry_execution::data::c_abi::CUGEO_GEOMETRY_CUDF_STATUSES.len()
    );
    for &(name, status) in cugeo_geometry_execution::data::c_abi::CUGEO_GEOMETRY_CUDF_STATUSES {
        if status == cugeo_geometry_execution::data::c_abi::CUGEO_GEOMETRY_CUDF_SUCCESS {
            continue;
        }
        let runtime = FakeRuntime {
            exhaust_executions: usize::MAX,
            exhaust_status: Some(status),
            ..q4_exhaustion_runtime()
        };
        let mut adapter = FileQueryAdapter::new(runtime, FileQueryConfig::new(q4_catalog()));
        let error = adapter
            .execute(Q4, &Sources::for_relations(&["trip", "zone"]))
            .unwrap_err();
        let record = CliFailure::Run(LocalFileQueryError::Failed(error)).record();
        let expected = crate::native_status_expectations::expected(name);
        assert_eq!(record["layer"], "native", "{record}");
        assert_eq!(record["native_status"], status, "{record}");
        assert_eq!(record["native_status_name"], name, "{record}");
        assert_eq!(
            record["refusal_class"].as_str(),
            expected.refusal,
            "{record}"
        );
        assert_eq!(record["sqlstate"].as_str(), expected.sqlstate, "{record}");
        assert_eq!(
            record["device_memory_exhausted"],
            expected.exhausts_resources && !expected.exhausts_host_memory,
            "{record}"
        );
        assert_eq!(
            record["host_memory_exhausted"], expected.exhausts_host_memory,
            "{record}"
        );
        let row = &statuses[name];
        assert_eq!(row["value"], status, "{name}");
        assert_eq!(record["refusal_class"], row["refusal"], "{record}");
        assert_eq!(
            record["device_memory_exhausted"],
            row["exhausts"] == "device",
            "{record}"
        );
        assert_eq!(
            record["host_memory_exhausted"],
            row["exhausts"] == "host",
            "{record}"
        );
    }
}

pub(super) fn rides_catalog() -> SqlCatalog {
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([relation(
            "rides",
            "ride-rows",
            [
                SqlColumnSchema::new("ride_id", ValueType::int64(false)),
                SqlColumnSchema::new("rider", ValueType::int64(false)),
                SqlColumnSchema::new("depot", ValueType::text(false)),
                SqlColumnSchema::new("origin", ValueType::binary(false)),
                SqlColumnSchema::new("destination", ValueType::binary(false)),
            ],
        )])
        .unwrap();
    catalog
}

/// `Sources` whose geometry columns have row-group bounds when `.1`, which
/// it marks in the source name.
struct Bounded(Sources, bool);

impl GroupedSourceCatalog for Bounded {
    type Source = String;

    fn resolve(&self, relation: &InputId) -> Option<String> {
        let source = self.0.resolve(relation)?;
        Some(if self.1 {
            format!("{source}#bounded")
        } else {
            source
        })
    }

    fn prunes_bbox(source: &String, _column: &str) -> bool {
        source.ends_with("#bounded")
    }
}

#[test]
fn bbox_pruning_preserves_literal_crs_operation_errors() {
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([relation(
            "rides",
            "ride-rows",
            [
                SqlColumnSchema::new("ride_id", ValueType::int64(false)),
                SqlColumnSchema::new("origin", ValueType::binary(true)),
            ],
        )])
        .unwrap();
    let literal = "ST_GeomFromText('POLYGON ((0 0, 1 0, 1 1, 0 0))')";
    for label in ["", ",0", ",4326"] {
        let decoded = format!("ST_GeomFromWKB(origin{label})");
        for predicate in [
            "ST_Intersects",
            "ST_Contains",
            "ST_Within",
            "ST_Covers",
            "ST_CoveredBy",
            "ST_Touches",
            "ST_DWithin",
        ] {
            for (left, right) in [(&decoded[..], literal), (literal, &decoded[..])] {
                let radius = if predicate == "ST_DWithin" {
                    ",0.5"
                } else {
                    ""
                };
                let sql =
                    format!("SELECT ride_id FROM rides WHERE {predicate}({left},{right}{radius})");
                let mut adapter = FileQueryAdapter::new(
                    FakeRuntime::default(),
                    FileQueryConfig::new(catalog.clone()),
                );
                adapter
                    .execute(&sql, &Bounded(Sources::for_relations(&["rides"]), true))
                    .unwrap_or_else(|error| panic!("{sql}: {error}"));
                assert_eq!(
                    adapter.into_runtime().loaded_bbox_prunes,
                    [label == ",0"],
                    "{sql}"
                );
            }
        }
    }
}

/// One input read twice, with declared Point origins: a Read streams beside
/// the other Read when the scan narrows that one by a pushed text or integer
/// equality. Each Read binds a table of its own, and the scan filter applies
/// to the narrowed Read's table alone. A stream that fits one chunk loads one
/// shared table instead, which no scan filter narrows (the plan's Filter
/// evaluates the condition). Beside an unnarrowed Read or a third, unread
/// Read that binds the resident table too, the input loads once, shared,
/// with no stream planned. A spatial literal filter whose decoded CRS is
/// Unknown keeps the complete read even with row-group bounds.
#[test]
fn a_read_streams_beside_a_narrowed_read_of_its_input() {
    use cugeo_geometry_execution::data::c_abi::CUGEO_GEOMETRY_CUDF_FAMILY_POINT;
    let pairs = "SELECT COUNT(*) AS n FROM rides p JOIN rides q \
                 ON p.rider = q.rider AND p.ride_id < q.ride_id \
                 AND ST_DWithin(ST_GeomFromWKB(p.origin), ST_GeomFromWKB(q.origin), 0.5)";
    let filtered = format!("{pairs} WHERE p.depot = 'north'");
    let keyed = format!("{pairs} WHERE 3 = p.ride_id");
    let pruned = format!(
        "{pairs} WHERE ST_DWithin(ST_GeomFromWKB(p.origin), ST_GeomFromText('POINT (1 2)'), 3.0)"
    );
    let constant = "SELECT COUNT(*) AS n FROM rides t WHERE ST_DWithin(ST_GeomFromWKB(t.origin), \
                    (SELECT ST_GeomFromWKB(s.origin) FROM rides s WHERE ST_DWithin(\
                    ST_GeomFromWKB(s.origin), ST_GeomFromText('POINT (1 2)'), 3.0) LIMIT 1), 0.5)";
    let unread = format!(
        "{filtered} AND NOT EXISTS (SELECT 1 FROM \
         (SELECT rider FROM rides LIMIT 0) z WHERE z.rider = p.rider)"
    );
    let mut config = FileQueryConfig::new(rides_catalog());
    config.geometry_hints.insert(
        ("rides".into(), "origin".into()),
        CUGEO_GEOMETRY_CUDF_FAMILY_POINT,
    );
    let run = |sql: &str, bounded: bool, plan: &[(u64, u64)]| {
        let runtime = FakeRuntime {
            stream_plan: Some(chunks(plan)),
            ..FakeRuntime::default()
        };
        let mut adapter = FileQueryAdapter::new(runtime, config.clone());
        adapter
            .execute(sql, &Bounded(Sources::for_relations(&["rides"]), bounded))
            .unwrap_or_else(|error| panic!("{sql}: {error}"));
        adapter.into_runtime()
    };
    let filter = Some((2, RowFilterLiteral::Text("north".to_owned())));
    let key = Some((0, RowFilterLiteral::Integer(3)));
    for (sql, row_filter) in [(&filtered, filter), (&keyed, key)] {
        let streamed = run(sql, true, &[(0, 10), (10, 7)]);
        assert_eq!(streamed.resident_loads, ["rides"], "{sql}");
        assert_eq!(streamed.loaded_reads.len(), 1, "{sql}");
        assert_eq!(streamed.loaded_reads[0].len(), 1, "{sql}");
        assert_eq!(streamed.loaded_row_filters, [row_filter], "{sql}");
        assert_eq!(streamed.loaded_bbox_prunes, [false], "{sql}");
        assert_eq!(
            streamed.streamed_execution,
            Some((
                vec!["rides".to_owned()],
                "rides".to_owned(),
                chunks(&[(0, 10), (10, 7)])
            )),
            "{sql}"
        );

        let whole = run(sql, true, &[(0, 17)]);
        assert!(whole.resident_loads.is_empty(), "{sql}");
        assert!(whole.streamed_execution.is_none(), "{sql}");
        assert_eq!(whole.execute_calls, 1, "{sql}");
        assert_eq!(whole.loaded_reads.len(), 1, "{sql}");
        assert_eq!(whole.loaded_reads[0].len(), 2, "{sql}");
        assert_eq!(whole.loaded_row_filters, [None], "{sql}");
        assert_eq!(whole.loaded_bbox_prunes, [false], "{sql}");
    }
    for (sql, reads) in [(pairs, 2), (&pruned, 2), (constant, 2), (&unread, 3)] {
        for bounded in [false, true] {
            let shared = run(sql, bounded, &[(0, 10), (10, 7)]);
            assert!(shared.stream_planned_with.is_empty(), "{sql}");
            assert!(shared.streamed_execution.is_none(), "{sql}");
            assert_eq!(shared.execute_calls, 1, "{sql}");
            assert_eq!(shared.loaded_reads.len(), 1, "{sql}");
            assert_eq!(shared.loaded_reads[0].len(), reads, "{sql}");
            assert_eq!(shared.loaded_bbox_prunes, [false], "{sql}");
        }
    }
}

/// One input read twice, neither Read streamed: the Reads share one loaded
/// table, which carries a scan filter only when both Reads push an equal one
/// (a text or an integer equality on one field and literal). Different
/// filters, or one Read filtered beside an unfiltered one, load the table
/// complete (the plan's Filters evaluate each condition). Rows: the
/// repeated-reads live fixture.
#[test]
fn a_shared_table_carries_a_scan_filter_every_read_pushes() {
    use cugeo_geometry_execution::data::c_abi::CUGEO_GEOMETRY_CUDF_FAMILY_POINT;
    let pairs = "SELECT COUNT(*) AS n FROM rides p JOIN rides q \
                 ON p.rider = q.rider AND p.ride_id < q.ride_id \
                 AND ST_DWithin(ST_GeomFromWKB(p.origin), ST_GeomFromWKB(q.origin), 0.5)";
    let mut config = FileQueryConfig::new(rides_catalog());
    config.geometry_hints.insert(
        ("rides".into(), "origin".into()),
        CUGEO_GEOMETRY_CUDF_FAMILY_POINT,
    );
    let north = Some((2, RowFilterLiteral::Text("north".to_owned())));
    let rider = Some((1, RowFilterLiteral::Integer(3)));
    for (condition, stream_plan, row_filter) in [
        (
            "p.depot = 'north' AND q.depot = 'north'",
            &[(0, 10), (10, 7)][..],
            north.clone(),
        ),
        (
            "'north' = q.depot AND p.depot = 'north'",
            &[(0, 10), (10, 7)][..],
            north,
        ),
        (
            "p.rider = 3 AND 3 = q.rider",
            &[(0, 10), (10, 7)][..],
            rider,
        ),
        (
            "p.depot = 'north' AND q.depot = 'south'",
            &[(0, 10), (10, 7)][..],
            None,
        ),
        ("p.depot = 'north'", &[(0, 17)][..], None),
    ] {
        let sql = format!("{pairs} WHERE {condition}");
        let runtime = FakeRuntime {
            stream_plan: Some(chunks(stream_plan)),
            ..FakeRuntime::default()
        };
        let mut adapter = FileQueryAdapter::new(runtime, config.clone());
        adapter
            .execute(&sql, &Sources::for_relations(&["rides"]))
            .unwrap_or_else(|error| panic!("{sql}: {error}"));
        let runtime = adapter.into_runtime();
        assert!(runtime.streamed_execution.is_none(), "{sql}");
        assert_eq!(runtime.execute_calls, 1, "{sql}");
        assert_eq!(runtime.loaded_reads.len(), 1, "{sql}");
        assert_eq!(runtime.loaded_reads[0].len(), 2, "{sql}");
        assert_eq!(runtime.loaded_row_filters, [row_filter], "{sql}");
        assert_eq!(runtime.loaded_bbox_prunes, [false], "{sql}");
    }
}
