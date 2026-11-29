// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! CUDA ownership and validation for bounded-memory temporal compositing.
//!
//! The CUDA kernels behind this module only enqueue work.  This layer owns the
//! current-context, selected-stream, one-in-flight, replay, event, and
//! caller-allocation contracts. It never allocates device memory.

use crate::composite::{
    layout_receipt_from_validated_strides, CompositeDispatchReceipt, CompositeDispatchRoute,
    CompositePlan, CompositeRasterLayoutReceipt, CompositeStateLayout, CompositeTile,
    UpstreamFailurePolicy,
};
use crate::cuda::{self, CudaEvent, OneInFlight};
use crate::memory::Layout;
use crate::raster::validate_layout;
use crate::reducer::{
    KeyDirection, OrdinalPreference, OutputPrecision, Provenance, ReducerSpec, StateRegionKind,
    TiePolicy, TimePreference, VarianceMode, NO_SCENE_ID, NO_SCENE_ORDINAL, NO_TIMESTAMP,
};
use crate::{DataType, Error, Result};
use std::collections::HashSet;
use std::ffi::{c_int, c_uint, c_void};
use std::ptr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

const CUDA_EVENT_DISABLE_TIMING: c_uint = 2;
#[cfg(test)]
const CUDA_MEMCPY_HOST_TO_DEVICE: c_int = 1;
const CUDA_MEMCPY_DEVICE_TO_HOST: c_int = 2;
const STATUS_VALIDATION_SCRATCH_BYTES: usize = std::mem::size_of::<u32>();
const STATUS_VALIDATION_SCRATCH_ALIGNMENT: usize = std::mem::align_of::<u32>();

const CUDA_REDUCER_FIRST: u32 = 1;
const CUDA_REDUCER_LAST: u32 = 2;
const CUDA_REDUCER_MIN: u32 = 3;
const CUDA_REDUCER_MAX: u32 = 4;
const CUDA_REDUCER_ARGBEST_MIN: u32 = 5;
const CUDA_REDUCER_ARGBEST_MAX: u32 = 6;
const CUDA_REDUCER_MOMENTS: u32 = 7;
const CUDA_REDUCER_BEST_PIXEL: u32 = 8;
const CUDA_REDUCER_GAP_FILL: u32 = 9;

const CUDA_DTYPE_F64: u32 = 4;

const CUDA_RESULT_SELECTED: u32 = 1;
const CUDA_RESULT_SUM: u32 = 2;
const CUDA_RESULT_MEAN: u32 = 3;
const CUDA_RESULT_VARIANCE: u32 = 4;
const CUDA_RESULT_STDDEV: u32 = 5;
const CUDA_RESULT_RADIX: u32 = 6;
const CUDA_RESULT_COUNT: u32 = 7;
const CUDA_RESULT_SAMPLE_VARIANCE: u32 = 8;
const CUDA_RESULT_SAMPLE_STDDEV: u32 = 9;

const CUDA_DISPATCH_GENERIC: u32 = 0;
const CUDA_DISPATCH_BIP: u32 = 1;

/// A device candidate tile. All extents are bytes.
///
/// # Safety contract
///
/// Every non-null pointer must name CUDA-device-accessible storage in the
/// prepared object's context. The storage must remain readable until the
/// session is drained or its final execution completes. Producer work must be
/// ordered before accumulation on the session stream, and the described bytes
/// must not change until that stream has consumed the submission.
///
/// Multipass reducers also require `replay_digest`. This is a caller
/// attestation, not a library-computed or cryptographic digest: the caller must
/// recompute all four words after producer completion for every submission
/// from the exact bit patterns of logical values, validity bits, status bytes,
/// key, QA class, quality/score, metric, presence, dtype, dimensions, bands,
/// and positive-stride layout. Reusing a stale or forged digest after mutating
/// a device allocation violates this safety contract and cannot be detected by
/// cugeo-raster. All attested storage must remain immutable until its accumulation
/// kernel consumes it. The file pipeline must derive a fresh token from decoded
/// content rather than pointer identity.
#[derive(Clone, Copy, Debug)]
pub struct CudaCandidate {
    pub values: *const c_void,
    pub values_extent: usize,
    pub value_row_stride: usize,
    pub value_pixel_stride: usize,
    pub value_band_stride: usize,
    pub validity: *const u8,
    pub validity_extent: usize,
    /// Optional packed [`crate::composite::CandidateStatus`] byte raster.
    pub status: *const u8,
    pub status_extent: usize,
    pub key: *const f64,
    pub key_extent: usize,
    pub key_row_stride: usize,
    pub key_pixel_stride: usize,
    pub qa_class: *const u32,
    pub qa_class_extent: usize,
    pub qa_row_stride: usize,
    pub qa_pixel_stride: usize,
    pub score: *const f64,
    pub score_extent: usize,
    pub score_row_stride: usize,
    pub score_pixel_stride: usize,
    pub metric: *const f64,
    pub metric_extent: usize,
    pub metric_row_stride: usize,
    pub metric_pixel_stride: usize,
    pub provenance: Provenance,
    pub replay_digest: Option<[u64; 4]>,
}

impl CudaCandidate {
    /// Constructs a descriptor without dereferencing any pointer.
    ///
    /// # Safety
    ///
    /// The caller must satisfy the device-accessibility, extent, ordering, and
    /// lifetime contract documented on [`CudaCandidate`] before submission.
    #[allow(clippy::too_many_arguments)]
    pub const unsafe fn from_raw(
        values: *const c_void,
        values_extent: usize,
        value_row_stride: usize,
        value_pixel_stride: usize,
        value_band_stride: usize,
        provenance: Provenance,
    ) -> Self {
        Self {
            values,
            values_extent,
            value_row_stride,
            value_pixel_stride,
            value_band_stride,
            validity: ptr::null(),
            validity_extent: 0,
            status: ptr::null(),
            status_extent: 0,
            key: ptr::null(),
            key_extent: 0,
            key_row_stride: 0,
            key_pixel_stride: 0,
            qa_class: ptr::null(),
            qa_class_extent: 0,
            qa_row_stride: 0,
            qa_pixel_stride: 0,
            score: ptr::null(),
            score_extent: 0,
            score_row_stride: 0,
            score_pixel_stride: 0,
            metric: ptr::null(),
            metric_extent: 0,
            metric_row_stride: 0,
            metric_pixel_stride: 0,
            provenance,
            replay_digest: None,
        }
    }

    /// Attaches the caller-recomputed content/layout attestation required by
    /// multipass reducers.
    pub const fn with_replay_digest(mut self, digest: [u64; 4]) -> Self {
        self.replay_digest = Some(digest);
        self
    }
}

/// Exact caller-owned scratch required for device-side candidate-status
/// validation. The same allocation is reused for every candidate in a session.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CudaScratchLayout {
    pub bytes: usize,
    pub alignment: usize,
}

/// Caller-owned device outputs for one finalized tile. All extents are bytes.
/// Required core outputs are `values`, `validity`, `status`, and `count`.
/// Optional output pointers must agree exactly with [`CompositePlan::products`].
#[derive(Clone, Copy, Debug)]
pub struct CudaOutput {
    pub values: *mut c_void,
    pub values_extent: usize,
    pub value_row_stride: usize,
    pub value_pixel_stride: usize,
    pub value_band_stride: usize,
    pub validity: *mut u8,
    pub validity_extent: usize,
    /// Packed [`crate::composite::CompositePixelStatus`] byte raster.
    pub status: *mut u8,
    pub status_extent: usize,
    pub count: *mut u64,
    pub count_extent: usize,
    pub scene_id: *mut u64,
    pub scene_id_extent: usize,
    pub timestamp: *mut i64,
    pub timestamp_extent: usize,
    pub scene_ordinal: *mut u64,
    pub scene_ordinal_extent: usize,
    pub selected_key: *mut f64,
    pub selected_key_extent: usize,
    /// Packed `[pixel][band]` binary64 values.
    pub uncertainty: *mut f64,
    pub uncertainty_extent: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CudaSessionState {
    Accumulating,
    Finalized,
    Cancelled,
    Failed,
    Released,
}

/// Immutable preparation bound to one explicit CUDA context.
#[derive(Clone)]
pub struct CompositePrepared {
    inner: Arc<PreparedInner>,
}

struct PreparedInner {
    plan: Arc<CompositePlan>,
    context: usize,
    busy: OneInFlight,
    program: Program,
}

#[derive(Clone, Copy)]
enum Program {
    Accumulate {
        reducer: u32,
        result: u32,
        ties: TiePolicy,
        qa_direction: KeyDirection,
        score_direction: KeyDirection,
        metric_direction: KeyDirection,
        target_timestamp: Option<i64>,
    },
    Radix {
        quantile: f64,
        result: u32,
    },
    Medoid {
        ties: TiePolicy,
        result: u32,
    },
}

/// One caller-state, one-tile, one-stream CUDA session.
pub struct CudaSession {
    lease: Option<Arc<SessionLease>>,
    state: CudaState,
    lifecycle: CudaSessionState,
    current_pass: usize,
    candidates_this_pass: usize,
    first_pass_candidates: Option<usize>,
    replay: Vec<ReplayToken>,
    replay_cursor: usize,
    seen_scene_ids: HashSet<u64>,
    last_ordinal: Option<u64>,
    candidate_submissions: u64,
    dispatch_receipt: CompositeDispatchReceipt,
}

/// A compatibility name matching the opaque public API terminology.
pub type CompositeCudaSession = CudaSession;

struct SessionLease {
    prepared: CompositePrepared,
    binding: Arc<crate::cuda::StreamBinding>,
    tile: CompositeTile,
    layout: CompositeStateLayout,

    state_extent: usize,
    validation_error: usize,

    scratch_extent: usize,
    stream: usize,
    complete: AtomicBool,
}

struct FinalizeSubmissionGuard {
    stream: usize,
    event: *mut c_void,
    armed: bool,
}

impl FinalizeSubmissionGuard {
    fn destroy_after_drain(&mut self) {
        if self.armed {
            if unsafe { cudaEventDestroy(self.event) } != 0 {
                std::process::abort();
            }
            self.event = ptr::null_mut();
            self.armed = false;
        }
    }

    fn into_event(mut self) -> *mut c_void {
        let event = std::mem::replace(&mut self.event, ptr::null_mut());
        self.armed = false;
        event
    }
}

impl Drop for FinalizeSubmissionGuard {
    fn drop(&mut self) {
        if self.armed {
            if unsafe { cuda::synchronize(self.stream as *mut c_void) } != 0
                || unsafe { cudaEventDestroy(self.event) } != 0
            {
                std::process::abort();
            }
            self.event = ptr::null_mut();
            self.armed = false;
        }
    }
}

/// Completion for a finalized tile. It retains the prepared plan, session
/// state lease, stream identity, and event until explicit release or drop.
pub struct Execution {
    event: Option<CudaEvent>,
    lease: Option<Arc<SessionLease>>,
    released: bool,
    dispatch_receipt: CompositeDispatchReceipt,
}

/// A compatibility name matching the roadmap terminology.
pub type CompositeExecution = Execution;

include!("cuda_native_abi.rs");
include!("cuda_prepared.rs");
include!("cuda_session.rs");
include!("cuda_session_validation.rs");
include!("cuda_device_validation.rs");

#[cfg(test)]
mod tests {
    use super::*;
    use crate::composite::{
        CandidateStatus, CompositePixelStatus, CompositePolicy, GridSchema, OutputProducts,
        RasterSchema,
    };
    use crate::reducer::{
        AccumulationPrecision, BestPixelSpec, GapFillSpec, QuantileSpec, Reducer,
    };

    include!("cuda_tests.rs");
    include!("cuda_benchmark_tests.rs");
}
