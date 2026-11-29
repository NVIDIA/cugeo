// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::arrow;
use crate::cuda;
use crate::fixture;
use cugeo_geometry_cuda::{
    raw, Client, Consumer, ContextOptions, CursorState, HostGeometry, JobState,
    OperandOrder as Order, PointRegionOperation as Op, PreparedQuery, Provider,
};
use std::{
    rc::Rc,
    time::{Duration, Instant},
};
fn installed() -> Client {
    let path = std::env::var_os("CUGEO_GEOMETRY_CUDA_TEST_LIBRARY")
        .expect("CUGEO_GEOMETRY_CUDA_TEST_LIBRARY is required");
    unsafe { Client::load(path, Provider::CudaCpp) }.unwrap()
}
fn tuples() -> impl Iterator<Item = (Op, Order)> {
    [
        Op::Intersects,
        Op::Contains,
        Op::Within,
        Op::Covers,
        Op::CoveredBy,
    ]
    .into_iter()
    .flat_map(|op| {
        [Order::PointRegion, Order::RegionPoint]
            .into_iter()
            .map(move |order| (op, order))
    })
}
fn matches(op: Op, order: Order, point: u64) -> bool {
    match (op, order) {
        (Op::Intersects, _) => point < 2,
        (Op::Contains, Order::RegionPoint) | (Op::Within, Order::PointRegion) => point == 0,
        (Op::Covers, Order::RegionPoint) | (Op::CoveredBy, Order::PointRegion) => point < 2,
        _ => false,
    }
}
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDA_TEST_LIBRARY; run tools/live_tests.py"]
fn selection_and_cursor_bags_keep_all_tuples_ranges_and_original_unsigned_rows() {
    let client = installed();
    let context = client.context(ContextOptions::default()).unwrap();
    let f = fixture::Fixture::new();
    let points = context.upload(&f.points()).unwrap();
    let regions = context.upload(&f.regions()).unwrap();
    let (index, _) = context
        .prepare(&regions, &[7, 7], &[1, 1], (30, 1))
        .unwrap();
    for (op, order) in tuples() {
        let total = if order == Order::PointRegion { 5 } else { 2 };
        for range in [0..total, 1..total, 0..0] {
            let expected_pairs = range
                .clone()
                .flat_map(|left| {
                    (0..if order == Order::PointRegion { 2 } else { 5 }).filter_map(move |right| {
                        let point = if order == Order::PointRegion {
                            left
                        } else {
                            right
                        };
                        matches(op, order, point).then_some((left, right))
                    })
                })
                .collect::<Vec<_>>();
            for consumer in [Consumer::Exists, Consumer::NotExists] {
                let query = PreparedQuery {
                    operation: op,
                    operand_order: order,
                    consumer,
                    left: range.clone(),
                };
                let result = context.execute_prepared(&points, &index, &query).unwrap();
                let expected = range
                    .clone()
                    .filter(|left| {
                        expected_pairs.iter().any(|p| p.0 == *left)
                            == (consumer == Consumer::Exists)
                    })
                    .collect::<Vec<_>>();
                assert_eq!(result.copy_selection(1024).unwrap(), expected);
                assert_eq!(result.info().unwrap().kind, 3);
                assert!(result.copy_pairs(1024).is_err());
            }
            let (mut cursor, _) = context
                .pair_cursor(&points, &index, op, order, range.clone())
                .unwrap();
            let mut output = Vec::new();
            let mut retained = Vec::new();
            let mut first = None;
            while cursor.state().unwrap() != CursorState::Done {
                let batch = cursor.next(1).unwrap();
                let rows = batch.copy_pairs(1024).unwrap();
                output.extend(rows.left.iter().copied().zip(rows.right.iter().copied()));
                if first.is_none() {
                    first = Some(rows);
                }
                retained.push(batch);
            }
            output.sort_unstable();
            let mut expected = expected_pairs;
            expected.sort_unstable();
            assert_eq!(output, expected);
            if let (Some(first), Some(batch)) = (first, retained.first()) {
                assert_eq!(batch.copy_pairs(1024).unwrap(), first);
            }
            cursor.cancel().unwrap();
            assert_eq!(cursor.state().unwrap(), CursorState::Done);
            assert!(cursor
                .next(1)
                .unwrap()
                .copy_pairs(1024)
                .unwrap()
                .left
                .is_empty());
        }
    }
    // Range validation always precedes empty-result semantics.
    let bad = PreparedQuery {
        operation: Op::Intersects,
        operand_order: Order::RegionPoint,
        consumer: Consumer::Exists,
        left: 3..3,
    };
    assert!(context
        .execute_prepared(&points, &index, &bad)
        .is_err_and(|e| e.status == 1));
    eprintln!("EXECUTED selection/cursor all10tuples, ranges, ordered unsigned selections and complete pair bags");
}
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDA_TEST_LIBRARY; run tools/live_tests.py"]
fn cursor_capacity_retry_and_cancel_preserve_prior_immutable_batches() {
    let client = installed();
    let f = fixture::Fixture::new();
    let context = client
        .context(ContextOptions {
            host_output_bytes: 4096,
            output_rows: 256,
            ..Default::default()
        })
        .unwrap();
    let coordinates = vec![1f64; 300 * 4];
    let states = vec![2u8; 300];
    let dimensions = vec![0u8; 300];
    let points = context
        .upload(&HostGeometry::Points {
            coordinates: &coordinates,
            states: &states,
            dimensions: &dimensions,
            identity: fixture::identity(32),
        })
        .unwrap();
    let regions = context.upload(&f.regions()).unwrap();
    let (index, _) = context
        .prepare(&regions, &[7, 7], &[1, 1], (31, 1))
        .unwrap();
    let (mut cursor, _) = context
        .pair_cursor(&points, &index, Op::Intersects, Order::PointRegion, 0..300)
        .unwrap();
    assert!(cursor.next(0).is_err_and(|e| e.status == 1));
    // Retained device batches no longer draw on the host budget (a269b49), so
    // capacity admission is exercised through the explicit per-result row cap:
    // a page above output_rows is refused, retryable at the same continuation.
    let mut retained = Vec::new();
    for _ in 0..4 {
        let batch = cursor.next(32).unwrap();
        let saved = batch.copy_pairs(4096).unwrap();
        assert_eq!(saved.left.len(), 32, "a non-final page is full");
        retained.push((batch, saved));
        assert_eq!(cursor.state().unwrap(), CursorState::Active);
    }
    let before = cursor.info().unwrap();
    let refused = cursor.next(257);
    assert!(refused.is_err_and(|e| e.status == 2));
    assert_eq!(cursor.state().unwrap(), CursorState::Active);
    assert_eq!(cursor.info().unwrap().emitted_rows, before.emitted_rows);
    assert_eq!(cursor.info().unwrap().batches, before.batches);
    for (batch, saved) in &retained {
        assert_eq!(&batch.copy_pairs(4096).unwrap(), saved);
    }
    drop(retained.remove(0));
    let retry = cursor.next(32).unwrap();
    let saved = retry.copy_pairs(4096).unwrap();
    cursor.cancel().unwrap();
    assert!(cursor.next(32).is_err_and(|e| e.status == 7));
    assert_eq!(cursor.state().unwrap(), CursorState::Cancelled);
    drop(retained);
    drop(cursor);
    drop(index);
    drop(points);
    drop(regions);
    drop(context);
    drop(client);
    assert_eq!(retry.copy_pairs(4096).unwrap(), saved);
    eprintln!("EXECUTED retryable capacity admission, prior batch immutability and cancellation after parent release");
}
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDA_TEST_LIBRARY; run tools/live_tests.py"]
fn long_next_fills_its_page_and_prepared_jobs_cancel_without_publishing() {
    let client = installed();
    let f = fixture::Fixture::new();
    let context = client
        .context(ContextOptions {
            point_tile: 1,
            work_per_launch: 1,
            ..Default::default()
        })
        .unwrap();
    let vertices = 100005usize;
    let mut coordinates = vec![0f64; vertices * 4];
    coordinates[(vertices - 4) * 4] = 2.;
    coordinates[(vertices - 3) * 4] = 2.;
    coordinates[(vertices - 3) * 4 + 1] = 2.;
    coordinates[(vertices - 2) * 4 + 1] = 2.;
    let regions = context
        .upload(&HostGeometry::Regions {
            coordinates: &coordinates,
            states: &[2],
            dimensions: &[0],
            families: &[3],
            row_parts: &[0, 1],
            part_rings: &[0, 1],
            ring_coordinates: &[0, vertices as u64],
            identity: fixture::identity(50),
        })
        .unwrap();
    let points = context
        .upload(&HostGeometry::Points {
            coordinates: &f.points[..4],
            states: &[2],
            dimensions: &[0],
            identity: fixture::identity(51),
        })
        .unwrap();
    let (index, _) = context.prepare(&regions, &[7], &[1], (52, 1)).unwrap();
    let (mut cursor, _) = context
        .pair_cursor(&points, &index, Op::Contains, Order::RegionPoint, 0..1)
        .unwrap();
    // A next returns only when its page is full or the domain is complete,
    // however many launches that takes: the single Point's match lies more
    // than 64 launches into the traversal and still arrives in one page.
    let batch = cursor.next(1).unwrap();
    let pairs = batch.copy_pairs(16).unwrap();
    assert_eq!(
        (pairs.left.as_slice(), pairs.right.as_slice()),
        (&[0][..], &[0][..])
    );
    assert!(cursor.info().unwrap().submitted_launches >= 64);
    // That one page also completes the one-Point domain. Cancel after DONE is
    // a no-op and DONE next returns an empty result; cancelling an ACTIVE
    // cursor is covered by cursor_capacity_retry_and_cancel_... above.
    assert_eq!(cursor.state().unwrap(), CursorState::Done);
    cursor.cancel().unwrap();
    assert_eq!(cursor.state().unwrap(), CursorState::Done);
    let tail = cursor.next(1).unwrap();
    assert!(tail.copy_pairs(16).unwrap().left.is_empty());
    assert_eq!(cursor.state().unwrap(), CursorState::Done);
    drop(tail);
    assert_eq!(batch.copy_pairs(16).unwrap(), pairs);
    drop(cursor);
    drop(batch);
    // Point (1, 1) lies strictly inside the (0,0)-(2,2) square ring with key
    // 7. A prepared request takes no producer stream and jobs in one context
    // serialize, so nothing public can hold a job between the progress
    // observation and the cancel, and the cancel may arrive after terminal
    // completion (api.h, cugeo_geometry_cuda_job_cancel). Each outcome is read from the
    // job's final state and checked for its own contract. Accepted
    // cancellation through Job::cancel is required by the producer-held
    // reduction job in interop_installed.
    let mut cancelled = 0;
    for consumer in [Consumer::CountRows, Consumer::Exists, Consumer::NotExists] {
        let query = PreparedQuery {
            operation: Op::Contains,
            operand_order: Order::RegionPoint,
            consumer,
            left: 0..1,
        };
        let job = context
            .execute_prepared_submit(&points, &index, &query)
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(10);
        while job.query().unwrap().submission_progress < 3 {
            assert!(Instant::now() < deadline);
            std::thread::yield_now();
        }
        job.cancel().unwrap();
        let waited = job.wait(None);
        match job.state().unwrap() {
            JobState::Cancelled => {
                cancelled += 1;
                assert!(waited.is_err_and(|e| e.status == 7));
                assert!(job.result().is_err_and(|e| e.status == 7));
            }
            JobState::Succeeded => {
                assert!(waited.unwrap());
                let result = job.result().unwrap();
                match consumer {
                    Consumer::CountRows => {
                        assert_eq!(result.copy_counts(1024).unwrap(), vec![(Some(7), 1)])
                    }
                    Consumer::Exists => assert_eq!(result.copy_selection(1024).unwrap(), vec![0]),
                    Consumer::NotExists => {
                        assert!(result.copy_selection(1024).unwrap().is_empty())
                    }
                }
            }
            state => panic!("prepared job ended {state:?} after cancel"),
        }
        assert!(job.stats().unwrap().kernel_launches > 0);
    }
    eprintln!("EXECUTED page-filling long next past 64 launches and prepared consumer job cancel after progress: {cancelled}/3 accepted, the rest completed first with their exact results");
}
/// Device-imported Points own their storage: the caller's device buffers and
/// Arrow records are released before a submitted job and an open cursor read
/// the geometry, and output batches outlive every input handle.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDA_TEST_LIBRARY; run tools/live_tests.py"]
fn device_imported_inputs_need_no_caller_storage_through_jobs_and_cursors() {
    let client = installed();
    let context = client.context(ContextOptions::default()).unwrap();
    let f = fixture::Fixture::new();
    let ordinal = context.cuda_identity().unwrap().device_ordinal;
    let mut storage = cuda::Buffers::new(&context);
    let mut records = arrow::Arrow::default();
    let (schema, array) = arrow::fixture_points(&mut records, &mut storage, ordinal);
    let (points, _) =
        unsafe { context.import_arrow_device(&*schema, &array, raw::POINT, fixture::identity(60)) }
            .unwrap();
    drop(records);
    drop(storage);
    let regions = context.upload(&f.regions()).unwrap();
    let (index, _) = context
        .prepare(&regions, &[7, 7], &[1, 1], (61, 1))
        .unwrap();
    let query = PreparedQuery {
        operation: Op::Intersects,
        operand_order: Order::PointRegion,
        consumer: Consumer::NotExists,
        left: 0..5,
    };
    let job = context
        .execute_prepared_submit(&points, &index, &query)
        .unwrap();
    let (mut cursor, _) = context
        .pair_cursor(&points, &index, Op::Intersects, Order::PointRegion, 0..5)
        .unwrap();
    drop(points);
    drop(index);
    drop(regions);
    job.wait(None).unwrap();
    let selection = job.result().unwrap();
    assert_eq!(selection.copy_selection(1024).unwrap(), vec![2, 3, 4]);
    drop(job);
    let batch = cursor.next(8).unwrap();
    drop(cursor);
    let saved = batch.copy_pairs(1024).unwrap();
    assert_eq!(saved.left.len(), 4);
    drop(batch);
    drop(selection);
    eprintln!("EXECUTED device-imported inputs through cursor/job after caller storage release");
}
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDA_TEST_LIBRARY; run tools/live_tests.py"]
fn cursor_jobs_and_row_leases_keep_only_required_owners_until_completion() {
    let client = installed();
    let context = client.context(ContextOptions::default()).unwrap();
    let f = fixture::Fixture::new();
    let points = context
        .upload(&HostGeometry::Points {
            coordinates: &f.points,
            states: &f.point_states,
            dimensions: &f.point_dimensions,
            identity: fixture::identity(60),
        })
        .unwrap();
    let regions = context.upload(&f.regions()).unwrap();
    let (index, _) = context
        .prepare(&regions, &[7, 7], &[1, 1], (61, 1))
        .unwrap();
    let mut query = PreparedQuery {
        operation: Op::Intersects,
        operand_order: Order::PointRegion,
        consumer: Consumer::NotExists,
        left: 0..5,
    };
    let job = context
        .execute_prepared_submit(&points, &index, &query)
        .unwrap();
    query.left = 99..100;
    let (mut cursor, _) = context
        .pair_cursor(&points, &index, Op::Intersects, Order::PointRegion, 0..5)
        .unwrap();
    drop(points);
    drop(index);
    drop(regions);
    job.wait(None).unwrap();
    let selection = job.result().unwrap();
    assert_eq!(selection.copy_selection(1024).unwrap(), vec![2, 3, 4]);
    drop(job);
    let batch = cursor.next(8).unwrap();
    let saved = batch.copy_pairs(1024).unwrap();
    assert_eq!(saved.left.len(), 4);
    drop(cursor);
    let mut buffers = cuda::Buffers::new(&context);
    let selection_copy = buffers.upload(&[0u64; 3]);
    let left_copy = buffers.upload(&[0u64; 4]);
    let right_copy = buffers.upload(&[0u64; 4]);
    let buffers = Rc::new(buffers);
    let weak_buffers = Rc::downgrade(&buffers);
    assert!(unsafe { selection.borrow_device(buffers.stream, buffers.clone()) }.is_err());
    let mut selected =
        unsafe { selection.borrow_rows_device(buffers.stream, buffers.clone()) }.unwrap();
    let mut paired = unsafe { batch.borrow_rows_device(buffers.stream, buffers.clone()) }.unwrap();
    let s = selected.view().unwrap();
    assert_eq!(s.kind, 3);
    assert!(s.right_rows.is_null());
    let p = paired.view().unwrap();
    assert_eq!(p.kind, 4);
    buffers.copy_async(selection_copy, s.left_rows.cast(), 24);
    buffers.copy_async(left_copy, p.left_rows.cast(), 32);
    buffers.copy_async(right_copy, p.right_rows.cast(), 32);
    drop(selection);
    drop(batch);
    drop(context);
    drop(client);
    drop(buffers);
    let retained = weak_buffers.upgrade().unwrap();
    selected.release().unwrap();
    paired.release().unwrap();
    let decode = |b: Vec<u8>| {
        b.chunks_exact(8)
            .map(|v| u64::from_ne_bytes(v.try_into().unwrap()))
            .collect::<Vec<_>>()
    };
    assert_eq!(decode(retained.download(selection_copy, 24)), vec![2, 3, 4]);
    assert_eq!(decode(retained.download(left_copy, 32)), saved.left);
    assert_eq!(decode(retained.download(right_copy, 32)), saved.right);
    drop(retained);
    assert!(weak_buffers.upgrade().is_none());
    assert!(selected.view().is_err() && paired.view().is_err());
    eprintln!("EXECUTED cursor/job after input release, immutable output-only ownership, unsigned stream copies and early parent release");
}
