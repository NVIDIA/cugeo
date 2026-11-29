// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! FileQueryAdapter tests of results delivered in batches
//! (`execute_stream_in_context`) against FakeRuntime: which plans stream,
//! retries and replans up to the first batch, later failures, and release.

use super::*;
use cugeo_geometry_execution::file_query::FileQueryError;

/// A join's rows through row-local stages: the result streams as pages.
const PAGED_JOIN: &str = "SELECT t.t_tripkey, z.z_zonekey FROM trip t JOIN zone z \
     ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary))";
/// The same rows in order: the result streams as a sorted sequence.
const SORTED_JOIN: &str = "SELECT t.t_tripkey, z.z_zonekey FROM trip t JOIN zone z \
     ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary)) \
     ORDER BY t.t_tripkey, z.z_zonekey";
/// An aggregate over the join: no stream; the whole result is one batch.
const COUNTED_JOIN: &str = "SELECT COUNT(*) AS n FROM trip t JOIN zone z \
     ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary))";

fn adapter(runtime: FakeRuntime) -> FileQueryAdapter<FakeRuntime> {
    FileQueryAdapter::new(runtime, FileQueryConfig::new(q4_catalog()))
}

fn sources() -> Sources {
    Sources::for_relations(&["trip", "zone"])
}

/// Pull every batch, then release the batches; returns the batch count and
/// the error that ended the pulls, if any.
fn drain(
    adapter: &mut FileQueryAdapter<FakeRuntime>,
    sql: &str,
    limit: u64,
) -> Result<(usize, bool, Option<FileQueryError>), FileQueryError> {
    let mut batches = adapter.execute_stream_in_context(&mut (), sql, &sources(), limit)?;
    let streams = batches.streams();
    let mut count = 0;
    let ended = loop {
        match adapter.stream_next(&mut batches) {
            Ok(Some(batch)) => {
                count += 1;
                adapter.runtime_mut().release_result(batch);
            }
            Ok(None) => break None,
            Err(error) => break Some(error),
        }
    };
    adapter.release_stream(batches);
    Ok((count, streams, ended))
}

#[test]
fn a_paged_or_sorted_join_streams_its_batches_with_the_chunk_read_limit() {
    for (sql, limit) in [(PAGED_JOIN, 0), (SORTED_JOIN, 1 << 20)] {
        let mut adapter = adapter(FakeRuntime {
            stream_batches: 3,
            ..FakeRuntime::default()
        });
        let (count, streams, ended) = drain(&mut adapter, sql, limit).unwrap();
        let runtime = adapter.into_runtime();
        assert!(streams, "{sql}");
        assert!(ended.is_none(), "{sql}");
        assert_eq!(count, 3, "{sql}");
        assert_eq!(runtime.streams_created, [limit], "{sql}");
        assert_eq!(runtime.execute_calls, 0, "{sql}");
        assert_eq!(runtime.executions, ["result_stream"], "{sql}");
        // The program and tables are released when the first batch is
        // delivered; the stream after the caller's last batch.
        let program = runtime.released.iter().position(|r| r == "program");
        let stream = runtime.released.iter().position(|r| r == "stream");
        assert!(program < stream, "{sql}: {:?}", runtime.released);
        assert_eq!(runtime.released.last().map(String::as_str), Some("stream"));
        assert_eq!(
            runtime.released.iter().filter(|r| *r == "result").count(),
            3,
            "{sql}"
        );
    }
}

#[test]
fn a_plan_that_does_not_stream_is_one_whole_batch() {
    let mut adapter = adapter(FakeRuntime {
        stream_batches: 3,
        ..FakeRuntime::default()
    });
    let (count, streams, ended) = drain(&mut adapter, COUNTED_JOIN, 0).unwrap();
    let runtime = adapter.into_runtime();
    assert!(!streams);
    assert!(ended.is_none());
    assert_eq!(count, 1);
    assert_eq!(runtime.execute_calls, 1);
    assert!(runtime.streams_created.is_empty());
    assert!(!runtime.released.iter().any(|r| r == "stream"));
}

#[test]
fn an_exhaustion_before_the_first_batch_is_retried_after_a_reclaim() {
    let mut adapter = adapter(FakeRuntime {
        stream_batches: 2,
        exhaust_executions: 1,
        reclaimable: [64].into(),
        ..FakeRuntime::default()
    });
    let (count, streams, ended) = drain(&mut adapter, PAGED_JOIN, 0).unwrap();
    let runtime = adapter.into_runtime();
    assert!(streams && ended.is_none());
    assert_eq!(count, 2);
    assert_eq!(runtime.reclaims, 1);
    assert_eq!(runtime.executions, ["result_stream", "result_stream"]);
    assert_eq!(runtime.streams_created.len(), 2);
    // The failed attempt's stream is released before its tables.
    assert_eq!(
        runtime.released.iter().filter(|r| *r == "stream").count(),
        2
    );
    assert_eq!(runtime.released[0], "stream", "{:?}", runtime.released);
}

#[test]
fn an_observed_family_refusal_before_the_first_batch_replans() {
    let mut adapter = adapter(FakeRuntime {
        stream_batches: 2,
        refusals: [(
            FileQueryStage::Execution,
            FakeError::observed_family("unsupported geometry family Polygon"),
        )]
        .into(),
        ..FakeRuntime::default()
    });
    let (count, streams, ended) = drain(&mut adapter, PAGED_JOIN, 0).unwrap();
    let runtime = adapter.into_runtime();
    assert!(streams && ended.is_none());
    assert_eq!(count, 2);
    assert_eq!(runtime.streams_created.len(), 2);
    assert_eq!(
        runtime.released.iter().filter(|r| *r == "program").count(),
        2
    );
    let retried = &runtime.loaded[runtime.loaded.len() - 2..];
    assert!(retried
        .iter()
        .all(|loaded| loaded.roles == [GroupedInputRole::Any]));
}

#[test]
fn a_failure_after_the_first_batch_ends_the_stream_without_a_retry() {
    for error in [FakeError::EXHAUSTED, FakeError::observed_family("Polygon")] {
        let mut adapter = adapter(FakeRuntime {
            stream_batches: 4,
            fail_stream_batch: Some((2, error)),
            reclaimable: [64].into(),
            ..FakeRuntime::default()
        });
        let (count, streams, ended) = drain(&mut adapter, PAGED_JOIN, 0).unwrap();
        let runtime = adapter.into_runtime();
        assert!(streams);
        assert_eq!(count, 1, "{error}");
        let ended = ended.expect("the second batch fails");
        assert_eq!(ended.stage(), FileQueryStage::Execution, "{error}");
        assert_eq!(runtime.streams_created.len(), 1, "{error}");
        assert_eq!(runtime.reclaims, 0, "{error}");
        assert_eq!(runtime.loaded.len(), 2, "{error}");
    }
}

#[test]
fn a_failed_stream_repeats_its_error_and_publishes_nothing_more() {
    let mut adapter = adapter(FakeRuntime {
        stream_batches: 4,
        fail_stream_batch: Some((2, FakeError::FAILURE)),
        ..FakeRuntime::default()
    });
    let mut batches = adapter
        .execute_stream_in_context(&mut (), PAGED_JOIN, &sources(), 0)
        .unwrap();
    assert!(adapter.stream_next(&mut batches).unwrap().is_some());
    for _ in 0..2 {
        assert!(adapter.stream_next(&mut batches).is_err());
    }
    adapter.release_stream(batches);
    assert_eq!(adapter.runtime().batches_pulled, 1);
}

#[test]
fn releasing_unread_batches_releases_the_pending_batch_and_the_stream() {
    let mut adapter = adapter(FakeRuntime {
        stream_batches: 4,
        ..FakeRuntime::default()
    });
    let batches = adapter
        .execute_stream_in_context(&mut (), PAGED_JOIN, &sources(), 0)
        .unwrap();
    adapter.release_stream(batches);
    let runtime = adapter.into_runtime();
    assert_eq!(runtime.batches_pulled, 1);
    let tail = &runtime.released[runtime.released.len() - 2..];
    assert_eq!(tail, ["result", "stream"]);
}
