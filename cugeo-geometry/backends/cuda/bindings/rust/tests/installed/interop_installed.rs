// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::arrow;
use crate::cuda;
use crate::fixture;
use cugeo_geometry_cuda::{
    raw, Client, Consumer, ContextOptions, HostGeometry, JobState, OperandOrder,
    PointRegionOperation, PointRegionReduction, PointRegionReductions, PreparedQuery, Provider,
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
/// Grouped Intersects counts over every one of `rows` point rows.
fn count_rows(rows: u64) -> PreparedQuery {
    PreparedQuery {
        operation: PointRegionOperation::Intersects,
        operand_order: OperandOrder::PointRegion,
        consumer: Consumer::CountRows,
        left: 0..rows,
    }
}
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDA_TEST_LIBRARY; run tools/live_tests.py"]
fn installed_jobs_cancel_after_progress_and_drain_after_early_parent_release() {
    let client = installed();
    let context = client
        .context(ContextOptions {
            point_tile: 32,
            work_per_launch: 1,
            ..Default::default()
        })
        .unwrap();
    let fixture = fixture::Fixture::new();
    let points = context.upload(&fixture.points()).unwrap();
    let regions = context.upload(&fixture.regions()).unwrap();
    let mut targets = vec![0, 1, 1, u64::MAX, 0];
    let job = context
        .intersects_pairs_submit(&points, &regions, &targets)
        .unwrap();
    targets.fill(u64::MAX);
    assert!(job.wait(None).unwrap());
    assert_eq!(job.state().unwrap(), JobState::Succeeded);
    job.cancel().unwrap();
    assert!(job.wait(Some(Duration::ZERO)).unwrap());
    let result = job.result().unwrap();
    drop(job);
    assert_eq!(
        result.copy_booleans(1024).unwrap(),
        vec![Some(true), Some(true), Some(false), None, Some(false)]
    );
    let coords = vec![1.; 4096 * 4];
    let states = vec![2; 4096];
    let dims = vec![0; 4096];
    let many = context
        .upload(&HostGeometry::Points {
            coordinates: &coords,
            states: &states,
            dimensions: &dims,
            identity: fixture::identity(20),
        })
        .unwrap();
    let (index, _) = context
        .prepare(&regions, &[7, 7], &[1, 1], (30, 1))
        .unwrap();
    // Every one of the 4096 Points at (1, 1) lies strictly inside both key-7
    // (0,0)-(2,2) squares, so the complete grouped count is 8192 pairs.
    // Nothing public can hold a prepared job between the progress observation
    // and the cancel, and a cancel after terminal completion is a successful
    // no-op (api.h, cugeo_geometry_cuda_job_cancel), so the outcome is read from the job's
    // final state. Accepted cancellation through Job::cancel is required by
    // installed_point_region_reduction_job_held_on_its_producer_stream_cancels.
    let job = context
        .execute_prepared_submit(&many, &index, &count_rows(4096))
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    while job.query().unwrap().submission_progress == 0 {
        assert!(Instant::now() < deadline);
        std::thread::yield_now();
    }
    job.cancel().unwrap();
    let waited = job.wait(None);
    let accepted = match job.state().unwrap() {
        JobState::Cancelled => {
            assert!(waited.is_err_and(|e| e.status == 7));
            assert!(job.result().is_err_and(|e| e.status == 7));
            true
        }
        JobState::Succeeded => {
            assert!(waited.unwrap());
            let counts = job.result().unwrap().copy_counts(1024).unwrap();
            assert_eq!(counts, vec![(Some(7), 8192)]);
            false
        }
        state => panic!("prepared job ended {state:?} after cancel"),
    };
    assert!(job.stats().unwrap().kernel_launches > 0);
    drop(job);
    let early = context
        .execute_prepared_submit(&many, &index, &count_rows(4096))
        .unwrap();
    drop(result);
    drop(points);
    drop(regions);
    drop(many);
    drop(index);
    drop(context);
    drop(client);
    drop(early);
    eprintln!("EXECUTED jobs: copied targets, completion, cancel after native progress (accepted: {accepted}; a late cancel keeps the exact counts), stats and draining final release after all parents");
}
fn count_valid() -> raw::CudaPointRegionAccumulatorDesc {
    raw::CudaPointRegionAccumulatorDesc {
        kind: raw::POINT_REGION_COUNT_VALID,
        validity_encoding: raw::COLUMN_VALIDITY_ALL_VALID,
        ..Default::default()
    }
}
/// The fixture's Points (1, 1), (0, 0), (3, 3), NULL and EMPTY against its two
/// key-7 (0,0)-(2,2) squares: Intersects holds for (1, 1) in the interior and
/// (0, 0) on the corner of each square, and for no other Point. COUNT_VALID
/// over all-valid rows is therefore 2 per square. SUM_VALID_I64 over values
/// 10, 20, 30, 40, 50 with (0, 0)'s row invalid sums only (1, 1): 10 from one
/// valid row per square.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDA_TEST_LIBRARY; run tools/live_tests.py"]
fn installed_point_region_reduction_job_counts_and_sums_each_region_exactly() {
    let client = installed();
    let context = client.context(ContextOptions::default()).unwrap();
    let fixture = fixture::Fixture::new();
    let points = context.upload(&fixture.points()).unwrap();
    let regions = context.upload(&fixture.regions()).unwrap();
    let (index, _) = context
        .prepare(&regions, &[7, 7], &[1, 1], (40, 1))
        .unwrap();
    let mut buffers = cuda::Buffers::new(&context);
    let values: [i64; 5] = [10, 20, 30, 40, 50];
    let validity: [u8; 5] = [1, 0, 1, 1, 1];
    let values_device = buffers.upload(&values);
    let validity_device = buffers.upload(&validity);
    let sum = raw::CudaPointRegionAccumulatorDesc {
        kind: raw::POINT_REGION_SUM_VALID_I64,
        validity_encoding: raw::COLUMN_VALIDITY_U8,
        values: values_device as *const i64,
        validity: validity_device as *const u8,
        values_bytes: std::mem::size_of_val(&values) as u64,
        validity_bytes: validity.len() as u64,
        ..Default::default()
    };
    let accumulators = [count_valid(), sum];
    let request = PointRegionReduction {
        operation: PointRegionOperation::Intersects,
        points: 0..5,
        accumulators: &accumulators,
        producer_stream: buffers.stream,
    };
    // SAFETY: both spans hold five rows on this context's device, written and
    // synchronized on the producer stream, and `buffers` outlives the job.
    let job =
        unsafe { context.reduce_prepared_point_regions_submit(&points, &index, &request) }.unwrap();
    assert!(job.wait(None).unwrap());
    assert_eq!(job.state().unwrap(), JobState::Succeeded);
    let reductions = job
        .result()
        .unwrap()
        .copy_point_region_reductions(2, 4096)
        .unwrap();
    assert_eq!(
        reductions,
        PointRegionReductions {
            region_rows: vec![0, 1],
            values: vec![2, 2, 10, 10],
            valid_counts: vec![2, 2, 1, 1],
            validity: vec![true; 4],
        }
    );
    drop(job);
    eprintln!("EXECUTED prepared point-region reduction job: exact COUNT_VALID and SUM_VALID_I64 per physical Region row");
}
/// A job ordered after a producer stream held by a host function cannot
/// complete until the stream is released, so a cancel through `Job::cancel`
/// is always accepted: the job ends CANCELLED and publishes no result.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDA_TEST_LIBRARY; run tools/live_tests.py"]
fn installed_point_region_reduction_job_held_on_its_producer_stream_cancels() {
    let client = installed();
    let context = client.context(ContextOptions::default()).unwrap();
    let fixture = fixture::Fixture::new();
    let points = context.upload(&fixture.points()).unwrap();
    let regions = context.upload(&fixture.regions()).unwrap();
    let (index, _) = context
        .prepare(&regions, &[7, 7], &[1, 1], (41, 1))
        .unwrap();
    let buffers = cuda::Buffers::new(&context);
    let accumulators = [count_valid()];
    let request = PointRegionReduction {
        operation: PointRegionOperation::Intersects,
        points: 0..5,
        accumulators: &accumulators,
        producer_stream: buffers.stream,
    };
    let gate = buffers.hold();
    // SAFETY: COUNT_VALID over all-valid rows reads no device span, and the
    // producer stream lives in `buffers`, which outlives the job.
    let held = cuda::HeldJob::new(
        unsafe { context.reduce_prepared_point_regions_submit(&points, &index, &request) }.unwrap(),
        gate.clone(),
    );
    let job = held.job();
    assert!(!job.wait(Some(Duration::ZERO)).unwrap());
    job.cancel().unwrap();
    gate.open();
    assert!(job.wait(None).is_err_and(|e| e.status == 7));
    assert_eq!(job.state().unwrap(), JobState::Cancelled);
    assert!(job.result().is_err_and(|e| e.status == 7));
    buffers.synchronize();
    assert!(gate.entered());
    drop(held);
    eprintln!("EXECUTED producer-held reduction job: accepted cancel through Job::cancel, status 7 from wait and result");
}
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDA_TEST_LIBRARY; run tools/live_tests.py"]
fn installed_inputs_and_consumer_lease_keep_owners_and_ordering() {
    let client = installed();
    let context = client.context(ContextOptions::default()).unwrap();
    let fixture = fixture::Fixture::new();
    let points = context
        .upload(&HostGeometry::Points {
            coordinates: &fixture.points,
            states: &fixture.point_states,
            dimensions: &[0u8; 5],
            identity: fixture::identity(40),
        })
        .unwrap();
    let regions = context.upload(&fixture.regions()).unwrap();
    let (index, _) = context
        .prepare(&regions, &[7, 7], &[1, 1], (41, 1))
        .unwrap();
    drop(regions);
    let job = context
        .execute_prepared_submit(&points, &index, &count_rows(5))
        .unwrap();
    drop(points);
    drop(index);
    assert!(job.wait(None).unwrap());
    let result = job.result().unwrap();
    assert_eq!(result.copy_counts(1024).unwrap(), vec![(Some(7), 4)]);
    drop(job);
    let mut consumer = cuda::Buffers::new(&context);
    let copied_keys = consumer.upload(&[0u8; 8]);
    let copied_counts = consumer.upload(&[0u8; 8]);
    let consumer = Rc::new(consumer);
    let weak_consumer = Rc::downgrade(&consumer);
    let mut lease = unsafe { result.borrow_device(consumer.stream, consumer.clone()) }.unwrap();
    let view = lease.view().unwrap();
    assert_eq!((view.kind, view.length), (2, 1));
    consumer.copy_async(copied_keys, view.values, 8);
    consumer.copy_async(copied_counts, view.counts.cast(), 8);
    drop(result);
    drop(context);
    drop(client);
    drop(consumer);
    assert!(weak_consumer.upgrade().is_some());
    // Retain the independent consumer allocation briefly to inspect completed
    // copies after lease release has waited for all queued reads.
    let consumer = weak_consumer.upgrade().unwrap();
    lease.release().unwrap();
    assert!(lease.view().is_err());
    assert_eq!(
        i64::from_ne_bytes(consumer.download(copied_keys, 8).try_into().unwrap()),
        7
    );
    assert_eq!(
        i64::from_ne_bytes(consumer.download(copied_counts, 8).try_into().unwrap()),
        4
    );
    drop(consumer);
    assert!(weak_consumer.upgrade().is_none());
    eprintln!("EXECUTED prepared job after input release; lease retains result/context/client/consumer stream and waits for queued device reads");
}
/// Device-resident Points and regions imported through GeoArrow: the
/// imports own copies, so the caller's device buffers and records are freed
/// before the index, the submitted job and its result are used.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDA_TEST_LIBRARY; run tools/live_tests.py"]
fn installed_device_imports_retain_no_caller_storage_through_index_and_job() {
    let client = installed();
    let context = client.context(ContextOptions::default()).unwrap();
    let ordinal = context.cuda_identity().unwrap().device_ordinal;
    let mut storage = cuda::Buffers::new(&context);
    let mut records = arrow::Arrow::default();
    let (point_schema, point_array) = arrow::fixture_points(&mut records, &mut storage, ordinal);
    let (region_schema, region_array) = arrow::fixture_regions(&mut records, &mut storage, ordinal);
    let (points, _) = unsafe {
        context.import_arrow_device(
            &*point_schema,
            &point_array,
            raw::POINT,
            fixture::identity(40),
        )
    }
    .unwrap();
    let (regions, _) = unsafe {
        context.import_arrow_device(
            &*region_schema,
            &region_array,
            raw::REGION,
            fixture::identity(41),
        )
    }
    .unwrap();
    assert!(points.info().unwrap().owned_device_bytes != 0);
    assert!(regions.info().unwrap().owned_device_bytes != 0);
    drop(records);
    drop(storage);
    let (index, _) = context
        .prepare(&regions, &[7, 7], &[1, 1], (41, 1))
        .unwrap();
    drop(regions);
    let job = context
        .execute_prepared_submit(&points, &index, &count_rows(5))
        .unwrap();
    drop(points);
    drop(index);
    assert!(job.wait(None).unwrap());
    let result = job.result().unwrap();
    assert_eq!(result.copy_counts(1024).unwrap(), vec![(Some(7), 4)]);
    eprintln!(
        "EXECUTED device import: caller buffers freed after import; index, job and result need no caller storage"
    );
}
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDA_TEST_LIBRARY; run tools/live_tests.py"]
fn installed_five_predicates_keep_orientation_and_nulls() {
    let client = installed();
    let context = client.context(ContextOptions::default()).unwrap();
    let fixture = fixture::Fixture::new();
    let points = context.upload(&fixture.points()).unwrap();
    let regions = context.upload(&fixture.regions()).unwrap();
    for operation in [
        PointRegionOperation::Intersects,
        PointRegionOperation::Contains,
        PointRegionOperation::Within,
        PointRegionOperation::Covers,
        PointRegionOperation::CoveredBy,
    ] {
        for order in [OperandOrder::PointRegion, OperandOrder::RegionPoint] {
            let result =
                context.point_region(&points, &regions, &[0, 0, 0, 0, 0], operation, order);
            let (interior, boundary) = match (operation, order) {
                (PointRegionOperation::Intersects, _) => (true, true),
                (PointRegionOperation::Contains, OperandOrder::RegionPoint)
                | (PointRegionOperation::Within, OperandOrder::PointRegion) => (true, false),
                (PointRegionOperation::Covers, OperandOrder::RegionPoint)
                | (PointRegionOperation::CoveredBy, OperandOrder::PointRegion) => (true, true),
                _ => (false, false),
            };
            assert_eq!(
                result.unwrap().copy_booleans(1024).unwrap(),
                vec![
                    Some(interior),
                    Some(boundary),
                    Some(false),
                    None,
                    Some(false)
                ]
            );
        }
    }
    eprintln!("EXECUTED five point-region predicates, both orientations");
}
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDA_TEST_LIBRARY; run tools/live_tests.py"]
fn installed_test_buffers_upload_completes_before_producer_stream_work() {
    // Regression for the borrowed-input flake: a pageable cuMemcpyHtoD on the
    // legacy stream may return before its DMA lands, and a non-blocking
    // producer stream does not wait for it. The helper's upload must be
    // complete before any work queued on its producer stream can observe it.
    let client = installed();
    let context = client.context(ContextOptions::default()).unwrap();
    let mut storage = cuda::Buffers::new(&context);
    for bytes in [5usize, 4096, 1 << 20] {
        let stale = vec![255u8; bytes];
        for round in 0..64 {
            let pointer = storage.upload(&stale);
            storage.fill_async(pointer, 0, bytes);
            storage.synchronize();
            let observed = storage.download(pointer, bytes);
            assert!(
                observed.iter().all(|&byte| byte == 0),
                "upload of {bytes} bytes landed after producer-stream work (round {round})"
            );
        }
    }
    eprintln!("EXECUTED test buffers: uploads complete before producer-stream fills for 5 B, 4 KiB and 1 MiB spans");
}
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDA_TEST_LIBRARY; run tools/live_tests.py"]
fn installed_geoarrow_import_matches_upload() {
    use cugeo_geometry_cuda::raw;
    let client = installed();
    let context = client.context(ContextOptions::default()).unwrap();
    let ordinal = context.cuda_identity().unwrap().device_ordinal;
    let mut storage = cuda::Buffers::new(&context);
    let mut arrow = arrow::Arrow::default();
    let (point_schema, points) = arrow::fixture_points(&mut arrow, &mut storage, ordinal);
    let (polygon_schema, regions) = arrow::fixture_regions(&mut arrow, &mut storage, ordinal);
    let import = |schema: *mut raw::ArrowSchema, array: &raw::ArrowDeviceArray, kind| unsafe {
        context.import_arrow_device(&*schema, array, kind, fixture::identity(50))
    };
    for kind in [raw::POINT, raw::ANY] {
        let (geometry, _) = import(point_schema, &points, kind).unwrap();
        let info = geometry.info().unwrap();
        assert_eq!(
            (info.kind, info.rows, info.family_mask),
            (raw::POINT, 5, raw::FAMILY_POINT)
        );
    }
    for kind in [raw::REGION, raw::ANY] {
        let (geometry, _) = import(polygon_schema, &regions, kind).unwrap();
        let info = geometry.info().unwrap();
        assert_eq!((info.kind, info.rows, info.vertices), (raw::REGION, 2, 10));
        assert_eq!(info.family_mask, raw::FAMILY_POLYGON);
    }
    assert!(import(point_schema, &points, raw::REGION).is_err());
    assert!(import(polygon_schema, &regions, raw::POINT).is_err());
    let (points, _) = import(point_schema, &points, raw::POINT).unwrap();
    let (regions, _) = import(polygon_schema, &regions, raw::REGION).unwrap();
    // The records and their device buffers are not retained by the imports.
    drop(arrow);
    drop(storage);
    let fixture = fixture::Fixture::new();
    let uploaded_points = context.upload(&fixture.points()).unwrap();
    let uploaded_regions = context.upload(&fixture.regions()).unwrap();
    let targets = [0, 1, 1, u64::MAX, 0];
    let imported = context
        .intersects_pairs(&points, &regions, &targets)
        .unwrap();
    let uploaded = context
        .intersects_pairs(&uploaded_points, &uploaded_regions, &targets)
        .unwrap();
    let expected = vec![Some(true), Some(true), Some(false), None, Some(false)];
    assert_eq!(imported.copy_booleans(1024).unwrap(), expected);
    assert_eq!(uploaded.copy_booleans(1024).unwrap(), expected);
    eprintln!("EXECUTED GeoArrow import: point and polygon columns as POINT/REGION/ANY, kind mismatch rejected, Intersects matches upload after the records are freed");
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDA_TEST_LIBRARY; run tools/live_tests.py"]
fn installed_constructor_owns_device_scalar_inputs() {
    #[path = "../support/constructor_point.rs"]
    mod reference;
    let client = installed();
    let context = client.context(ContextOptions::default()).unwrap();
    let before = context.memory_info().unwrap().owned_device_bytes;
    let constructed = {
        let mut buffers = cuda::Buffers::new(&context);
        let mut request = raw::CudaGeometryConstructDesc {
            identity: fixture::identity(60),
            operation: raw::GEOMETRY_CONSTRUCT_POINT,
            rows: 1,
            cuda_context: buffers.context,
            producer_stream: buffers.stream,
            device_ordinal: buffers.ordinal,
            ..Default::default()
        };
        for (axis, value) in [1.0_f64, 2.0].into_iter().enumerate() {
            request.ordinates[axis] = raw::CudaFloat64ColumnDesc {
                length: 1,
                values_bytes: 8,
                values: buffers.upload(&[value]) as *const f64,
                ..Default::default()
            };
        }
        // SAFETY: Buffers owns the matching-context device inputs and explicit
        // stream until the blocking call returns; every span matches its length.
        unsafe { context.construct_device(&request) }.unwrap()
    };
    let geometry = {
        let decoded = context
            .upload(&HostGeometry::Points {
                coordinates: &[1.0, 2.0, 0.0, 0.0],
                states: &[2],
                dimensions: &[0],
                identity: fixture::identity(61),
            })
            .unwrap();
        let mut buffers = cuda::Buffers::new(&context);
        let request = raw::CudaGeometryGatherDesc {
            count: 3,
            rows: buffers.upload(&[0_u64, 0, 0]) as *const u64,
            rows_bytes: 24,
            source_of: buffers.upload(&[0_u32, 1, 0]) as *const u32,
            source_of_bytes: 12,
            identity: fixture::identity(62),
            cuda_context: buffers.context,
            producer_stream: buffers.stream,
            device_ordinal: buffers.ordinal,
            ..Default::default()
        };
        // SAFETY: matching-context maps remain live on the explicit producer
        // stream through the blocking call; both sources have SRID zero.
        unsafe { context.gather_device(&[&constructed, &decoded], &request) }.unwrap()
    };
    drop(constructed);
    let info = geometry.info().unwrap();
    assert_eq!((info.kind, info.rows, info.identity.srid), (raw::WKB, 3, 0));
    let consumer = cuda::Buffers::new(&context);
    // SAFETY: the installed library and geometry remain live through the
    // blocking storage borrow, device reads and lease release.
    unsafe {
        let path = std::env::var_os("CUGEO_GEOMETRY_CUDA_TEST_LIBRARY").unwrap();
        let library = libloading::Library::new(path).unwrap();
        let borrow = library
            .get::<unsafe extern "C" fn(
                raw::Handle,
                raw::Handle,
                *mut raw::CudaGeometryDesc,
                *mut raw::Handle,
                *mut raw::Diagnostic,
            ) -> i32>(b"cugeo_geometry_cuda_geometry_borrow_storage_device\0")
            .unwrap();
        let release = library
            .get::<unsafe extern "C" fn(raw::Handle, *mut raw::Diagnostic) -> i32>(
                b"cugeo_geometry_cuda_device_lease_release\0",
            )
            .unwrap();
        let mut view = raw::CudaGeometryDesc::default();
        let mut lease = std::ptr::null_mut();
        let mut diagnostic = raw::Diagnostic::default();
        assert_eq!(
            borrow(
                geometry.as_raw().as_ptr(),
                consumer.stream,
                &mut view,
                &mut lease,
                &mut diagnostic
            ),
            0
        );
        consumer.synchronize();
        let wire = consumer.download(
            view.geometry.wkb_payload as u64,
            view.geometry.wkb_payload_bytes as usize,
        );
        assert_eq!(release(lease, &mut diagnostic), 0);
        assert_eq!(wire, reference::POINT_ORDINARY_WKB.repeat(3));
    }
    drop(geometry);
    assert_eq!(context.memory_info().unwrap().owned_device_bytes, before);
}
