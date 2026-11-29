// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Immutable same-dataset native TIFF batch planning and bounded execution.

use crate::diagnostics::elapsed_ns;
use crate::io::{Backend, ByteOrder, IoStrategy, Window};
use crate::memory::LayoutClass;
use crate::tiff::{
    floating_predictor_row_bytes, host_read_unsupported_reason, native_required_extent,
    BatchFileReader, BatchReadScratch, Endian, NativeRasterMut, NativeSampleType,
    PortableCodecRequirements, PortableTiffCodecs, RasterSource,
};
use crate::{Error, Result};
use std::cell::UnsafeCell;
use std::cmp::Ordering as CmpOrdering;
#[cfg(test)]
use std::cmp::Reverse;
#[cfg(test)]
use std::collections::{BTreeSet, BinaryHeap};
use std::collections::{HashMap, HashSet};
use std::fmt::{self, Write};
use std::mem::{align_of, size_of, MaybeUninit};
use std::ops::Range;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::Instant;

const DEFAULT_BATCH_MEMORY_BUDGET_BYTES: usize = 64 * 1024 * 1024;
const MAX_BATCH_CHUNK_BYTES: usize = 512 * 1024 * 1024;
const MAX_BATCH_WORKERS: usize = 8;
/// Confirmed Stage E1 crossover for the automatic host read policy.  The
/// comparison is deliberately on aggregate logical output bytes: caller
/// destinations are the stable workload fact available before sub-batching,
/// cache state, or storage-range coalescing can influence execution.
const AUTOMATIC_PARALLEL_OUTPUT_THRESHOLD_BYTES: usize = 32 * 1024 * 1024;
const PARALLEL_BATCH_MIN_BYTES: usize = 1024 * 1024;
const PARALLEL_SCATTER_MIN_BYTES: usize = 1024 * 1024;
const SLAB_SPLIT_MIN_GAP_BYTES: usize = 64 * 1024;
const BATCH_WORKER_STACK_BYTES: usize = 128 * 1024;
const FAILURE_MESSAGE_BYTES: usize = 512;
const SCATTER_GATE_WAIT: u64 = 0;
const SCATTER_GATE_RUN: u64 = 1;
const SCATTER_GATE_ABORT: u64 = 2;
const SCATTER_GATE_STATE_MASK: u64 = 3;
const SCATTER_GATE_READY_ONE: u64 = 4;
static NEXT_PLAN_ID: AtomicU64 = AtomicU64::new(1);

#[cfg(test)]
static TEST_SUBBATCH_BARRIER: Mutex<Option<(u64, Arc<std::sync::Barrier>)>> = Mutex::new(None);

#[cfg(test)]
static TEST_ACTIVE_BATCH_WORKERS: AtomicUsize = AtomicUsize::new(0);

#[cfg(test)]
static TEST_BATCH_WORKER_TEST_LOCK: Mutex<()> = Mutex::new(());

#[cfg(test)]
thread_local! {
    static TEST_BATCH_JOB_PUBLICATIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
struct TestActiveBatchWorker;

#[cfg(test)]
impl TestActiveBatchWorker {
    fn enter() -> Self {
        TEST_ACTIVE_BATCH_WORKERS.fetch_add(1, Ordering::SeqCst);
        Self
    }
}

#[cfg(test)]
impl Drop for TestActiveBatchWorker {
    fn drop(&mut self) {
        TEST_ACTIVE_BATCH_WORKERS.fetch_sub(1, Ordering::SeqCst);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PlanningAllocationStage {
    RequestIds,
    Requests,
    UniqueChunks,
    ChunkLookup,
    RequestChunks,
    ChunkConsumers,
    SlabRows,
    SlabSchedule,
    ScatterSchedule,
    UnionFind,
    ComponentRoots,
    ComponentCounts,
    ComponentRequests,
    ComponentChunks,
    Components,
    SubbatchRequests,
    SubbatchChunks,
    Subbatches,
    PayloadArena,
    Workspace,
    WorkerJobs,
    WorkerResults,
    WorkerShared,
    WorkerHandles,
    WorkerSpawn,
}

#[cfg(test)]
#[derive(Clone, Copy)]
struct TestPlanningAllocationFailure {
    stage: PlanningAllocationStage,
    hits_before_failure: usize,
}

#[cfg(test)]
thread_local! {
    static TEST_PLANNING_ALLOCATION_FAILURE: std::cell::Cell<Option<TestPlanningAllocationFailure>> =
        const { std::cell::Cell::new(None) };
}

#[cfg(test)]
fn planning_allocation_checkpoint(stage: PlanningAllocationStage) -> Result<()> {
    let fail = TEST_PLANNING_ALLOCATION_FAILURE.with(|state| {
        let Some(mut failure) = state.get() else {
            return false;
        };
        if failure.stage != stage {
            return false;
        }
        if failure.hits_before_failure == 0 {
            state.set(None);
            true
        } else {
            failure.hits_before_failure -= 1;
            state.set(Some(failure));
            false
        }
    });
    if fail {
        Err(Error::ResourceLimit(format!(
            "test-injected read-many planning allocation failure at {stage:?}"
        )))
    } else {
        Ok(())
    }
}

#[cfg(not(test))]
#[inline(always)]
fn planning_allocation_checkpoint(_stage: PlanningAllocationStage) -> Result<()> {
    Ok(())
}
include!("receipt.rs");
include!("planning.rs");
include!("execution.rs");
include!("workspace.rs");
include!("workers.rs");
include!("scatter.rs");
include!("schedule.rs");
#[cfg(test)]
mod tests {
    use super::*;

    #[allow(clippy::too_many_arguments)]
    fn validator_chunk(
        chunk_index: usize,
        request_index: usize,
        plane: usize,
        source_x: usize,
        source_y: usize,
        width: usize,
        height: usize,
        planar_separate: bool,
    ) -> PlannedChunk {
        let bands = 3;
        let samples_per_pixel = if planar_separate { 1 } else { bands };
        let decoded_bytes = width * height * samples_per_pixel * size_of::<u16>();
        PlannedChunk {
            key: ChunkKey {
                image_index: 0,
                chunk_index,
            },
            file_offset: 0,
            stored_bytes: decoded_bytes,
            decoded_bytes,
            compression: 1,
            endian: Endian::Little,
            staging_offset: 0,
            staging_bytes: decoded_bytes,
            physical_staging_offset: 0,
            stored_width: width,
            stored_height: height,
            sample_type: NativeSampleType::U16,
            bands,
            planar_separate,
            endian_conversion: false,
            predictor: 1,
            consumers: vec![ChunkConsumer {
                request_index,
                plane,
                source_x,
                source_y,
                intersect_x0: source_x,
                intersect_x1: source_x + width,
                intersect_y0: source_y,
                intersect_y1: source_y + height,
            }],
            scatter_ops: Vec::new(),
            scatter_bytes: decoded_bytes,
            slabs: Vec::new(),
            selected_bytes: decoded_bytes,
        }
    }

    fn assert_validator_modes_accept(chunks: &[PlannedChunk], request_count: usize) {
        for mode in [
            ScatterValidationMode::Pairwise,
            ScatterValidationMode::Constructive,
            ScatterValidationMode::SortedRectangles,
        ] {
            validate_disjoint_scatter_chunks(chunks, request_count, mode).unwrap();
        }
    }

    fn tiled_validator_schedule(
        image_width: usize,
        image_height: usize,
        block_width: usize,
        block_height: usize,
        planar_separate: bool,
        windows: &[Window],
    ) -> Vec<PlannedChunk> {
        let across = image_width.div_ceil(block_width);
        let down = image_height.div_ceil(block_height);
        let planes = if planar_separate { 3 } else { 1 };
        let mut chunks = Vec::new();
        for plane in 0..planes {
            for block_y in 0..down {
                for block_x in 0..across {
                    let source_x = block_x * block_width;
                    let source_y = block_y * block_height;
                    let width = block_width.min(image_width - source_x);
                    let height = block_height.min(image_height - source_y);
                    let chunk_index = plane * across * down + block_y * across + block_x;
                    let mut chunk = validator_chunk(
                        chunk_index,
                        0,
                        plane,
                        source_x,
                        source_y,
                        width,
                        height,
                        planar_separate,
                    );
                    chunk.consumers.clear();
                    for (request_index, window) in windows.iter().copied().enumerate() {
                        let intersect_x0 = source_x.max(window.x());
                        let intersect_x1 = (source_x + width).min(window.x() + window.width());
                        let intersect_y0 = source_y.max(window.y());
                        let intersect_y1 = (source_y + height).min(window.y() + window.height());
                        if intersect_x0 < intersect_x1 && intersect_y0 < intersect_y1 {
                            chunk.consumers.push(ChunkConsumer {
                                request_index,
                                plane,
                                source_x,
                                source_y,
                                intersect_x0,
                                intersect_x1,
                                intersect_y0,
                                intersect_y1,
                            });
                        }
                    }
                    if !chunk.consumers.is_empty() {
                        chunks.push(chunk);
                    }
                }
            }
        }
        chunks
    }

    #[test]
    fn scatter_validators_property_agree_for_tiled_striped_planar_and_awkward_edges() {
        // The scatter proof is independent of destination BIP/BIL/BSQ strides;
        // those affect generated scatter operations, while these validators
        // prove the source rectangles feeding them. The integration suite
        // separately executes all four destination layout classes exactly.
        let mut random = 0x9e37_79b9_u64;
        for iteration in 0..192usize {
            let mut next = |upper: usize| {
                random = random
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                (random as usize) % upper
            };
            let image_width = 3 + next(94);
            let image_height = 3 + next(94);
            let block_width = if iteration % 3 == 0 {
                image_width // strips
            } else {
                1 + next(image_width)
            };
            let block_height = 1 + next(image_height);
            let request_count = 1 + next(16);
            let mut windows = Vec::with_capacity(request_count);
            for request_index in 0..request_count {
                if request_index > 0 && iteration % 5 == 0 {
                    windows.push(windows[0]);
                    continue;
                }
                let width = 1 + next(image_width);
                let height = 1 + next(image_height);
                windows.push(
                    Window::new(
                        next(image_width - width + 1),
                        next(image_height - height + 1),
                        width,
                        height,
                    )
                    .unwrap(),
                );
            }
            for planar_separate in [false, true] {
                let chunks = tiled_validator_schedule(
                    image_width,
                    image_height,
                    block_width,
                    block_height,
                    planar_separate,
                    &windows,
                );
                assert_validator_modes_accept(&chunks, request_count);
            }
        }
    }

    #[test]
    fn scatter_validators_agree_for_grid_edges_repeats_and_planar_planes() {
        let grid = [
            validator_chunk(0, 0, 0, 0, 0, 4, 4, false),
            validator_chunk(1, 0, 0, 4, 0, 3, 4, false),
            validator_chunk(2, 0, 0, 0, 4, 4, 2, false),
            validator_chunk(0, 1, 0, 0, 0, 4, 4, false),
            validator_chunk(1, 1, 0, 4, 0, 3, 4, false),
        ];
        // Physical chunk keys are global, so repeated requests are represented
        // as multiple consumers of the same unique chunk in a real plan.
        let mut repeated = grid[..3].to_vec();
        repeated[0].consumers.push(grid[3].consumers[0].clone());
        repeated[1].consumers.push(grid[4].consumers[0].clone());
        assert_validator_modes_accept(&repeated, 2);

        let planar = [
            validator_chunk(0, 0, 0, 0, 0, 4, 4, true),
            validator_chunk(1, 0, 1, 0, 0, 4, 4, true),
            validator_chunk(2, 0, 2, 0, 0, 4, 4, true),
        ];
        assert_validator_modes_accept(&planar, 1);
    }

    #[test]
    fn scatter_validators_reject_duplicate_enumeration_and_mixed_planarity() {
        let duplicate = [
            validator_chunk(0, 0, 0, 0, 0, 4, 4, false),
            validator_chunk(1, 0, 0, 0, 0, 4, 4, false),
        ];
        for mode in [
            ScatterValidationMode::Pairwise,
            ScatterValidationMode::Constructive,
            ScatterValidationMode::SortedRectangles,
        ] {
            assert!(validate_disjoint_scatter_chunks(&duplicate, 1, mode).is_err());
        }

        let mixed = [
            validator_chunk(0, 0, 0, 0, 0, 4, 4, false),
            validator_chunk(1, 0, 1, 0, 0, 4, 4, true),
        ];
        for mode in [
            ScatterValidationMode::Pairwise,
            ScatterValidationMode::Constructive,
            ScatterValidationMode::SortedRectangles,
        ] {
            assert!(validate_disjoint_scatter_chunks(&mixed, 1, mode).is_err());
        }
    }

    #[test]
    fn constructive_and_sorted_validators_reject_corrupt_schedule_geometry() {
        let mut duplicate_key = [
            validator_chunk(0, 0, 0, 0, 0, 4, 4, false),
            validator_chunk(0, 1, 0, 4, 0, 4, 4, false),
        ];
        assert!(validate_disjoint_scatter_chunks_constructive(&duplicate_key, 2).is_err());

        duplicate_key[1].key.chunk_index = 1;
        duplicate_key[1].consumers[0].request_index = 2;
        for mode in [
            ScatterValidationMode::Constructive,
            ScatterValidationMode::SortedRectangles,
        ] {
            assert!(validate_disjoint_scatter_chunks(&duplicate_key, 2, mode).is_err());
        }

        let mut invalid_intersection = vec![validator_chunk(0, 0, 0, 4, 7, 3, 5, false)];
        invalid_intersection[0].consumers[0].intersect_x0 = 3;
        for mode in [
            ScatterValidationMode::Constructive,
            ScatterValidationMode::SortedRectangles,
        ] {
            assert!(validate_disjoint_scatter_chunks(&invalid_intersection, 1, mode).is_err());
        }

        let mut invalid_plane = vec![validator_chunk(0, 0, 3, 0, 0, 4, 4, true)];
        for mode in [
            ScatterValidationMode::Constructive,
            ScatterValidationMode::SortedRectangles,
        ] {
            assert!(validate_disjoint_scatter_chunks(&invalid_plane, 1, mode).is_err());
        }
        invalid_plane[0].planar_separate = false;
        invalid_plane[0].consumers[0].plane = 1;
        for mode in [
            ScatterValidationMode::Constructive,
            ScatterValidationMode::SortedRectangles,
        ] {
            assert!(validate_disjoint_scatter_chunks(&invalid_plane, 1, mode).is_err());
        }
    }

    #[test]
    fn sorted_scatter_validator_detects_nonadjacent_active_overlap() {
        let chunks = [
            validator_chunk(0, 0, 0, 0, 0, 10, 10, false),
            validator_chunk(1, 0, 0, 1, 20, 1, 10, false),
            validator_chunk(2, 0, 0, 3, 5, 1, 1, false),
        ];
        let error = validate_disjoint_scatter_chunks_sorted(&chunks, 1).unwrap_err();
        assert!(error.to_string().contains("overlapping scatter regions"));
    }

    #[test]
    fn real_tiff_plan_identity_is_independent_of_scatter_validator() {
        let source = RasterSource::open(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("tests/data/sentinel2_bgr_10m_1001x1001.tif"),
        )
        .unwrap();
        let destination =
            ReadDestinationSpec::new(7, 5, 3, NativeSampleType::U16, 42, 6, 2, 210).unwrap();
        let specs = [
            ReadRequestSpec::new(1, 0, Window::new(994, 996, 7, 5).unwrap(), destination),
            ReadRequestSpec::new(2, 0, Window::new(994, 996, 7, 5).unwrap(), destination),
        ];
        let policy = ReadPolicy::with_max_workers(
            BackendPolicy::NativeTiff,
            DEFAULT_BATCH_MEMORY_BUDGET_BYTES,
            true,
            1,
        )
        .unwrap();
        let plans = [
            ScatterValidationMode::Pairwise,
            ScatterValidationMode::Constructive,
            ScatterValidationMode::SortedRectangles,
        ]
        .map(|mode| plan_reads_with_scatter_validation(&source, &specs, policy, mode).unwrap());
        for candidate in &plans[1..] {
            assert_eq!(candidate.request_count(), plans[0].request_count());
            assert_eq!(candidate.unique_blocks(), plans[0].unique_blocks());
            assert_eq!(candidate.duplicate_blocks(), plans[0].duplicate_blocks());
            assert_eq!(candidate.requested_bytes(), plans[0].requested_bytes());
            assert_eq!(candidate.stored_bytes(), plans[0].stored_bytes());
            assert_eq!(candidate.decoded_bytes(), plans[0].decoded_bytes());
            assert_eq!(candidate.output_bytes(), plans[0].output_bytes());
            assert_eq!(candidate.conversion_bytes(), plans[0].conversion_bytes());
            assert_eq!(candidate.subbatch_count(), plans[0].subbatch_count());
            assert_eq!(candidate.memory_info(), plans[0].memory_info());
        }
    }

    fn stage_e_windows(
        image_width: usize,
        image_height: usize,
        window_size: usize,
        request_count: usize,
        pattern: &str,
    ) -> Vec<Window> {
        let stride = match pattern {
            "disjoint-grid" => window_size,
            "overlap-50-percent" => window_size / 2,
            "repeated-window" => 0,
            other => panic!("unsupported Stage E sharing pattern {other}"),
        };
        if stride == 0 {
            return vec![Window::new(0, 0, window_size, window_size).unwrap(); request_count];
        }
        let across = (image_width - window_size) / stride + 1;
        let down = (image_height - window_size) / stride + 1;
        assert!(
            request_count <= across * down,
            "fixture cannot fit {request_count} {pattern} windows"
        );
        (0..request_count)
            .map(|index| {
                Window::new(
                    (index % across) * stride,
                    (index / across) * stride,
                    window_size,
                    window_size,
                )
                .unwrap()
            })
            .collect()
    }

    /// Manual Stage E screening rail. It is ignored by the ordinary suite and
    /// emits samples rather than asserting a performance threshold.
    #[test]
    #[ignore = "run explicitly with CUGEO_RASTER_E1_FIXTURE and --nocapture"]
    fn stage_e_planner_validator_screen() {
        use std::io::Write as _;

        let fixture = std::env::var_os("CUGEO_RASTER_E1_FIXTURE")
            .expect("CUGEO_RASTER_E1_FIXTURE must name an uncompressed UInt16 C3 TIFF");
        let output = std::env::var_os("CUGEO_RASTER_E1_OUTPUT")
            .expect("CUGEO_RASTER_E1_OUTPUT must name a new CSV artifact");
        let source = RasterSource::open(std::path::Path::new(&fixture)).unwrap();
        let image = source.batch_image(0).unwrap();
        assert_eq!(image.sample_type, Some(NativeSampleType::U16));
        assert_eq!(image.bands, 3);
        let window_size = 64usize;
        let destination = ReadDestinationSpec::new(
            window_size,
            window_size,
            3,
            NativeSampleType::U16,
            window_size * 3 * size_of::<u16>(),
            3 * size_of::<u16>(),
            size_of::<u16>(),
            window_size * window_size * 3 * size_of::<u16>(),
        )
        .unwrap();
        let policy =
            ReadPolicy::with_max_workers(BackendPolicy::NativeTiff, 1 << 30, true, 1).unwrap();
        let header = "stage_e_validator,pattern,request_count,sample,plan_ns,unique_blocks,consumer_count,retained_bytes,payload_arena_bytes,schedule_bytes,peak_planned_live_bytes";
        println!("{header}");
        let mut lines = vec![header.to_owned()];
        for pattern in ["disjoint-grid", "overlap-50-percent", "repeated-window"] {
            for request_count in [1usize, 4, 16, 64, 256, 1024, 4096] {
                let windows = stage_e_windows(
                    image.width,
                    image.height,
                    window_size,
                    request_count,
                    pattern,
                );
                let specs = windows
                    .into_iter()
                    .enumerate()
                    .map(|(index, window)| {
                        ReadRequestSpec::new(index as u64, 0, window, destination)
                    })
                    .collect::<Vec<_>>();
                let mut identity = None;
                for (label, mode) in [
                    ("pairwise", ScatterValidationMode::Pairwise),
                    ("constructive", ScatterValidationMode::Constructive),
                    ("sorted-rectangles", ScatterValidationMode::SortedRectangles),
                ] {
                    let warmup =
                        plan_reads_with_scatter_validation(&source, &specs, policy, mode).unwrap();
                    let candidate_identity = (
                        warmup.unique_blocks(),
                        warmup.duplicate_blocks(),
                        warmup.requested_bytes(),
                        warmup.stored_bytes(),
                        warmup.decoded_bytes(),
                        warmup.output_bytes(),
                        warmup.conversion_bytes(),
                        warmup.subbatch_count(),
                    );
                    if let Some(reference) = identity {
                        assert_eq!(candidate_identity, reference);
                    } else {
                        identity = Some(candidate_identity);
                    }
                    drop(warmup);
                    for sample in 0..5 {
                        let started = Instant::now();
                        let plan =
                            plan_reads_with_scatter_validation(&source, &specs, policy, mode)
                                .unwrap();
                        let elapsed = started.elapsed().as_nanos();
                        let consumer_count = scatter_consumer_count(&plan.chunks).unwrap();
                        let line = format!(
                            "{label},{pattern},{request_count},{sample},{elapsed},{},{consumer_count},{},{},{},{}",
                            plan.unique_blocks(),
                            plan.memory_info().total_retained_host_requested_bytes(),
                            plan.memory_info().payload_arena_required_bytes(),
                            plan.memory_info().schedule_bytes(),
                            plan.peak_planned_live_bytes()
                        );
                        println!("{line}");
                        lines.push(line);
                    }
                }
            }
        }
        let mut artifact = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(output)
            .expect("create new Stage E validator CSV");
        artifact
            .write_all((lines.join("\n") + "\n").as_bytes())
            .expect("write Stage E validator CSV");
    }

    #[test]
    fn reusable_plan_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<ReadBatchPlan>();
    }

    #[test]
    fn automatic_worker_policy_has_an_exact_32_mib_crossover() {
        let threshold = AUTOMATIC_PARALLEL_OUTPUT_THRESHOLD_BYTES;
        assert_eq!(automatic_worker_ceiling(0, 64), 1);
        assert_eq!(automatic_worker_ceiling(threshold - 1, 64), 1);
        assert_eq!(automatic_worker_ceiling(threshold, 64), MAX_BATCH_WORKERS);
        assert_eq!(automatic_worker_ceiling(threshold + 1, 4), 4);
        assert_eq!(automatic_worker_ceiling(threshold, 0), 1);
    }

    #[test]
    fn explicit_worker_policy_bypasses_the_automatic_crossover() {
        let small = ReadPolicy::with_max_workers(
            BackendPolicy::NativeTiff,
            DEFAULT_BATCH_MEMORY_BUDGET_BYTES,
            true,
            7,
        )
        .unwrap();
        let large = ReadPolicy::default();
        assert_eq!(
            resolved_worker_count(small, 1),
            (7, ReadWorkerSelection::Explicit)
        );
        assert_eq!(
            resolved_worker_count(large, AUTOMATIC_PARALLEL_OUTPUT_THRESHOLD_BYTES - 1).1,
            ReadWorkerSelection::AutomaticSmallOutput
        );
        assert_eq!(
            resolved_worker_count(large, AUTOMATIC_PARALLEL_OUTPUT_THRESHOLD_BYTES).1,
            ReadWorkerSelection::AutomaticLargeOutput
        );
    }

    #[test]
    fn fallible_bounded_queue_preserves_capacity_fifo_and_disconnect() {
        let queue = FallibleBoundedQueue::new(
            2,
            1,
            1,
            false,
            PlanningAllocationStage::WorkerJobs,
            "test queue",
        )
        .unwrap();
        assert!(queue.try_send(11u64).is_ok());
        assert!(queue.try_send(22u64).is_ok());
        assert_eq!(queue.try_send(33u64), Err(BoundedQueueSendError::Full));
        queue.disconnect_senders();
        assert!(matches!(
            queue.try_receive(),
            BoundedQueueTryReceive::Item(11)
        ));
        assert!(matches!(
            queue.try_receive(),
            BoundedQueueTryReceive::Item(22)
        ));
        assert!(matches!(
            queue.try_receive(),
            BoundedQueueTryReceive::Disconnected
        ));
        queue.disconnect_receivers();
        assert_eq!(queue.try_send(44), Err(BoundedQueueSendError::Disconnected));
    }

    #[test]
    fn fallible_bounded_queue_batch_reports_partial_capacity_and_disconnect() {
        let queue = FallibleBoundedQueue::new(
            2,
            1,
            1,
            false,
            PlanningAllocationStage::WorkerJobs,
            "test batch queue",
        )
        .unwrap();
        assert_eq!(
            queue.try_send_batch([11u64, 22, 33]),
            Err((2, BoundedQueueSendError::Full))
        );
        assert!(matches!(
            queue.try_receive(),
            BoundedQueueTryReceive::Item(11)
        ));
        assert!(matches!(
            queue.try_receive(),
            BoundedQueueTryReceive::Item(22)
        ));
        queue.disconnect_receivers();
        assert_eq!(
            queue.try_send_batch([44, 55]),
            Err((0, BoundedQueueSendError::Disconnected))
        );
    }

    #[test]
    fn blocking_bounded_queue_wakes_for_item_and_disconnect() {
        let queue = FallibleBoundedQueue::new(
            1,
            1,
            2,
            true,
            PlanningAllocationStage::WorkerJobs,
            "test blocking queue",
        )
        .unwrap();
        std::thread::scope(|scope| {
            let receiver = scope.spawn(|| queue.receive());
            assert!(queue.try_send(7u64).is_ok());
            assert_eq!(receiver.join().unwrap(), Some(7));

            let receiver = scope.spawn(|| queue.receive());
            queue.disconnect_senders();
            assert_eq!(receiver.join().unwrap(), None);
        });
    }

    #[test]
    fn blocking_bounded_queue_batch_wakes_all_receivers() {
        let queue = FallibleBoundedQueue::new(
            2,
            1,
            2,
            true,
            PlanningAllocationStage::WorkerJobs,
            "test blocking batch queue",
        )
        .unwrap();
        std::thread::scope(|scope| {
            let first = scope.spawn(|| queue.receive());
            let second = scope.spawn(|| queue.receive());
            assert_eq!(queue.try_send_batch([7u64, 9]), Ok(2));
            let mut values = [first.join().unwrap(), second.join().unwrap()];
            values.sort_unstable();
            assert_eq!(values, [Some(7), Some(9)]);
        });
    }

    #[test]
    fn parallel_read_and_scatter_use_one_atomic_job_publication() {
        let _worker_test = TEST_BATCH_WORKER_TEST_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let source = RasterSource::open(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("tests/data/sentinel2_bgr_10m_1001x1001.tif"),
        )
        .unwrap();
        let width = 1001usize;
        let height = 1001usize;
        let bands = 3usize;
        let row_stride = width * bands * size_of::<u16>();
        let extent = row_stride * height;
        let window = Window::new(0, 0, width, height).unwrap();
        let schema = ReadDestinationSpec::new(
            width,
            height,
            bands,
            NativeSampleType::U16,
            row_stride,
            bands * size_of::<u16>(),
            size_of::<u16>(),
            extent,
        )
        .unwrap();
        let plan = plan_reads(
            &source,
            &[ReadRequestSpec::new(1, 0, window, schema)],
            ReadPolicy::with_max_workers(
                BackendPolicy::NativeTiff,
                DEFAULT_BATCH_MEMORY_BUDGET_BYTES,
                true,
                MAX_BATCH_WORKERS,
            )
            .unwrap(),
        )
        .unwrap();
        assert_eq!(plan.subbatch_count(), 1);
        assert_eq!(plan.worker_count(), MAX_BATCH_WORKERS);

        let mut output = vec![0u8; extent];
        let mut requests = [ReadRequest::new(1, 0, window, unsafe {
            NativeRasterMut::from_raw(
                output.as_mut_ptr().cast(),
                output.len(),
                width,
                height,
                bands,
                row_stride,
                bands * size_of::<u16>(),
                size_of::<u16>(),
                NativeSampleType::U16,
            )
            .unwrap()
        })];
        let mut results = [ReadResult::default()];
        TEST_BATCH_JOB_PUBLICATIONS.with(|count| count.set(0));
        let receipt = read_many_into(&source, &plan, &mut requests, &mut results, None).unwrap();
        let publications = TEST_BATCH_JOB_PUBLICATIONS.with(std::cell::Cell::get);

        assert_eq!(receipt.completion(), ReadBatchCompletion::Complete);
        assert_eq!(receipt.subbatch_count(), 1);
        assert_eq!(results[0].status(), ReadStatus::Completed);
        assert_eq!(publications, 1);
        assert!(output.iter().any(|value| *value != 0));
    }

    #[test]
    fn bounded_queue_covers_multi_producer_and_multi_consumer_handoffs() {
        const LANES: usize = 4;
        const ITEMS_PER_LANE: usize = 100;

        let results = FallibleBoundedQueue::new(
            7,
            0,
            1,
            false,
            PlanningAllocationStage::WorkerResults,
            "test result queue",
        )
        .unwrap();
        let result_sum = std::thread::scope(|scope| {
            let results = &results;
            for lane in 0..LANES {
                results.add_sender();
                scope.spawn(move || {
                    for index in 0..ITEMS_PER_LANE {
                        let value = lane * ITEMS_PER_LANE + index;
                        loop {
                            match results.try_send(value) {
                                Ok(()) => break,
                                Err(BoundedQueueSendError::Full) => std::thread::yield_now(),
                                Err(BoundedQueueSendError::Disconnected) => {
                                    panic!("test result receiver disconnected")
                                }
                            }
                        }
                    }
                    results.remove_sender();
                });
            }
            let mut sum = 0usize;
            let mut count = 0usize;
            loop {
                match results.try_receive() {
                    BoundedQueueTryReceive::Item(value) => {
                        sum += value;
                        count += 1;
                    }
                    BoundedQueueTryReceive::Empty => std::thread::yield_now(),
                    BoundedQueueTryReceive::Disconnected => break,
                }
            }
            assert_eq!(count, LANES * ITEMS_PER_LANE);
            sum
        });
        assert_eq!(result_sum, (0..LANES * ITEMS_PER_LANE).sum::<usize>());

        let jobs = FallibleBoundedQueue::new(
            7,
            1,
            0,
            true,
            PlanningAllocationStage::WorkerJobs,
            "test job queue",
        )
        .unwrap();
        let consumed_count = AtomicUsize::new(0);
        let consumed_sum = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for _ in 0..LANES {
                jobs.add_receiver();
                scope.spawn(|| {
                    while let Some(value) = jobs.receive() {
                        consumed_count.fetch_add(1, Ordering::Relaxed);
                        consumed_sum.fetch_add(value, Ordering::Relaxed);
                    }
                    jobs.remove_receiver();
                });
            }
            for value in 0..LANES * ITEMS_PER_LANE {
                loop {
                    match jobs.try_send(value) {
                        Ok(()) => break,
                        Err(BoundedQueueSendError::Full) => std::thread::yield_now(),
                        Err(BoundedQueueSendError::Disconnected) => {
                            panic!("test job receivers disconnected")
                        }
                    }
                }
            }
            jobs.disconnect_senders();
        });
        assert_eq!(
            consumed_count.load(Ordering::Relaxed),
            LANES * ITEMS_PER_LANE
        );
        assert_eq!(
            consumed_sum.load(Ordering::Relaxed),
            (0..LANES * ITEMS_PER_LANE).sum::<usize>()
        );
    }

    #[test]
    fn cancellation_after_first_subbatch_has_exact_prefix_and_outputs() {
        let _worker_test = TEST_BATCH_WORKER_TEST_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let source = RasterSource::open(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("tests/data/sentinel2_bgr_10m_1001x1001.tif"),
        )
        .unwrap();
        let windows = [
            Window::new(10, 20, 4, 3).unwrap(),
            Window::new(10, 30, 4, 3).unwrap(),
        ];
        let destination =
            ReadDestinationSpec::new(4, 3, 3, NativeSampleType::U16, 24, 6, 2, 72).unwrap();
        let specs = [
            ReadRequestSpec::new(1, 0, windows[0], destination),
            ReadRequestSpec::new(2, 0, windows[1], destination),
        ];
        let probe = plan_reads(&source, &specs, ReadPolicy::default()).unwrap();
        let fixed_retained_bytes = probe.memory_info().total_retained_host_requested_bytes()
            - probe.memory_info().payload_arena_required_bytes();
        drop(probe);
        let plan = plan_reads(
            &source,
            &specs,
            ReadPolicy::new(BackendPolicy::NativeTiff, fixed_retained_bytes + 72, true).unwrap(),
        )
        .unwrap();
        assert_eq!(plan.subbatch_count(), 2);

        let cancellation = ReadCancellation::new();
        let barrier = Arc::new(std::sync::Barrier::new(2));
        *TEST_SUBBATCH_BARRIER
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) =
            Some((plan.plan_id(), Arc::clone(&barrier)));
        let (receipt, results, first, second) = std::thread::scope(|scope| {
            let execution = scope.spawn(|| {
                let mut first = [u16::MAX; 36];
                let mut second = [u16::MAX; 36];
                let mut requests = unsafe {
                    [
                        ReadRequest::new(
                            1,
                            0,
                            windows[0],
                            NativeRasterMut::from_raw(
                                first.as_mut_ptr().cast(),
                                std::mem::size_of_val(&first),
                                4,
                                3,
                                3,
                                24,
                                6,
                                2,
                                NativeSampleType::U16,
                            )
                            .unwrap(),
                        ),
                        ReadRequest::new(
                            2,
                            0,
                            windows[1],
                            NativeRasterMut::from_raw(
                                second.as_mut_ptr().cast(),
                                std::mem::size_of_val(&second),
                                4,
                                3,
                                3,
                                24,
                                6,
                                2,
                                NativeSampleType::U16,
                            )
                            .unwrap(),
                        ),
                    ]
                };
                let mut results = [ReadResult::default(), ReadResult::default()];
                let receipt = read_many_into(
                    &source,
                    &plan,
                    &mut requests,
                    &mut results,
                    Some(&cancellation),
                )
                .unwrap();
                (receipt, results, first, second)
            });
            barrier.wait();
            cancellation.cancel();
            barrier.wait();
            execution.join().unwrap()
        });
        *TEST_SUBBATCH_BARRIER
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = None;

        assert_eq!(receipt.completion(), ReadBatchCompletion::Cancelled);
        assert_eq!(receipt.completed_requests(), 1);
        assert_eq!(receipt.completed_prefix_count(), 1);
        assert_eq!(receipt.cancelled_requests(), 1);
        assert_eq!(receipt.subbatch_count(), 1);
        assert_eq!(receipt.active_payload_high_water_bytes(), 72);
        assert_eq!(receipt.transient_host_high_water_bytes(), 0);
        assert_eq!(receipt.execution_allocation_count(), 0);
        assert_eq!(receipt.execution_allocation_bytes(), 0);
        assert_eq!(receipt.physical_storage_range_count(), 3);
        assert!(receipt.storage_read_time_ns() > 0);
        assert!(receipt.decode_endian_predictor_time_ns() > 0);
        assert!(receipt.scatter_conversion_time_ns() > 0);
        assert!(receipt.read_amplification().is_some());
        assert_eq!(results[0].status(), ReadStatus::Completed);
        assert_eq!(results[1].status(), ReadStatus::Cancelled);
        assert_ne!(first, [u16::MAX; 36]);
        assert_eq!(second, [u16::MAX; 36]);
    }

    #[test]
    fn oversized_workspace_is_a_typed_error_instead_of_an_abort() {
        let error =
            allocate_workspace(usize::MAX, 1, 1, 1, 1, PortableCodecRequirements::default())
                .unwrap_err();
        assert!(error
            .to_string()
            .contains("read-many reusable workspace cannot reserve"));
    }

    struct TestPlanningFailureReset;

    impl Drop for TestPlanningFailureReset {
        fn drop(&mut self) {
            TEST_PLANNING_ALLOCATION_FAILURE.with(|state| state.set(None));
        }
    }

    fn inject_planning_failure(
        stage: PlanningAllocationStage,
        hits_before_failure: usize,
    ) -> TestPlanningFailureReset {
        TEST_PLANNING_ALLOCATION_FAILURE.with(|state| {
            assert!(state.get().is_none());
            state.set(Some(TestPlanningAllocationFailure {
                stage,
                hits_before_failure,
            }));
        });
        TestPlanningFailureReset
    }

    #[test]
    fn planning_allocation_failures_are_typed_atomic_and_cleanup_partial_workers() {
        let _worker_test = TEST_BATCH_WORKER_TEST_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        assert_eq!(TEST_ACTIVE_BATCH_WORKERS.load(Ordering::SeqCst), 0);
        let source = RasterSource::open(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("tests/data/sentinel2_bgr_10m_1001x1001.tif"),
        )
        .unwrap();
        let destination =
            ReadDestinationSpec::new(4, 3, 3, NativeSampleType::U16, 24, 6, 2, 72).unwrap();
        let specs = [
            ReadRequestSpec::new(101, 0, Window::new(10, 20, 4, 3).unwrap(), destination),
            ReadRequestSpec::new(102, 0, Window::new(10, 30, 4, 3).unwrap(), destination),
        ];
        let policy = ReadPolicy::with_max_workers(
            BackendPolicy::NativeTiff,
            DEFAULT_BATCH_MEMORY_BUDGET_BYTES,
            true,
            2,
        )
        .unwrap();
        let sentinel = [0x5au8; 72];
        let stages = [
            PlanningAllocationStage::RequestIds,
            PlanningAllocationStage::Requests,
            PlanningAllocationStage::UniqueChunks,
            PlanningAllocationStage::ChunkLookup,
            PlanningAllocationStage::RequestChunks,
            PlanningAllocationStage::ChunkConsumers,
            PlanningAllocationStage::SlabRows,
            PlanningAllocationStage::SlabSchedule,
            PlanningAllocationStage::ScatterSchedule,
            PlanningAllocationStage::UnionFind,
            PlanningAllocationStage::ComponentRoots,
            PlanningAllocationStage::ComponentCounts,
            PlanningAllocationStage::ComponentRequests,
            PlanningAllocationStage::ComponentChunks,
            PlanningAllocationStage::Components,
            PlanningAllocationStage::SubbatchRequests,
            PlanningAllocationStage::SubbatchChunks,
            PlanningAllocationStage::Subbatches,
            PlanningAllocationStage::PayloadArena,
            PlanningAllocationStage::Workspace,
            PlanningAllocationStage::WorkerHandles,
            PlanningAllocationStage::WorkerJobs,
            PlanningAllocationStage::WorkerResults,
            PlanningAllocationStage::WorkerShared,
        ];
        for stage in stages {
            let reset = inject_planning_failure(stage, 0);
            let error = plan_reads(&source, &specs, policy).unwrap_err();
            drop(reset);
            match error {
                Error::ResourceLimit(message) => assert!(message.contains(&format!("{stage:?}"))),
                other => panic!("planning stage {stage:?} returned {other}"),
            }
            assert_eq!(sentinel, [0x5a; 72]);
            assert_eq!(TEST_ACTIVE_BATCH_WORKERS.load(Ordering::SeqCst), 0);
        }

        // Fail every spawn checkpoint in turn. Each prefix of the persistent
        // team must disconnect and join before the partial plan is released.
        for started_workers in 0..2 {
            let reset =
                inject_planning_failure(PlanningAllocationStage::WorkerSpawn, started_workers);
            let error = plan_reads(&source, &specs, policy).unwrap_err();
            drop(reset);
            assert!(matches!(error, Error::ResourceLimit(_)));
            assert_eq!(sentinel, [0x5a; 72]);
            assert_eq!(TEST_ACTIVE_BATCH_WORKERS.load(Ordering::SeqCst), 0);
        }

        // Failure injection is one-shot and has no effect on ordinary reuse.
        let plan = plan_reads(&source, &specs, policy).unwrap();
        assert_eq!(plan.worker_count(), 2);
        assert_eq!(TEST_ACTIVE_BATCH_WORKERS.load(Ordering::SeqCst), 2);
        drop(plan);
        assert_eq!(TEST_ACTIVE_BATCH_WORKERS.load(Ordering::SeqCst), 0);
    }
}
