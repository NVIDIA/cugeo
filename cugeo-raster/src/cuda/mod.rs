// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Advanced CUDA ownership and execution types.
//!
//! Every operation in this namespace preserves its existing explicit-context,
//! caller-stream, query/wait, and owner-retention contract. Optional codec and
//! orthorectification types appear only with the feature that implements them;
//! this module does not introduce a default CUDA dependency or a fallback.

use crate::diagnostics::elapsed_ns;
use crate::memory::Layout;
use crate::raster::{validate_layout, validate_mut_layout};
use crate::warp::{
    checked_logical_bytes, compute_receipt, ComputeBackend, ComputeReceipt, ComputeRoute,
};
use crate::{AffinePlan, Error, Result};
use std::ffi::{c_int, c_void};
use std::ptr;
use std::sync::Arc;
use std::time::Instant;

mod affine;
mod context;
#[allow(dead_code)]
mod context_identity;
#[cfg(any(feature = "nvjpeg2k", feature = "nvtiff"))]
pub use crate::decode_sampling::{
    DecodeSamplingCompletion, DecodeSamplingIo, DecodeSamplingScratch,
};
#[cfg(feature = "nvjpeg2k")]
pub(crate) use crate::decode_sampling::{
    DecodeSamplingExecution, DecodeSamplingPrepared, DecodeStage,
};
pub(crate) mod buffer;
mod event;
mod grid;
mod in_flight;
mod pinned;
mod runtime;
pub(crate) mod source_window;
mod stream;
pub(crate) use stream::StreamBinding;

#[cfg(test)]
pub(crate) use affine::ranges_overlap;

#[cfg_attr(not(feature = "orthorect"), allow(unused_imports))]
pub(crate) use affine::SourcePixelMap;
pub(crate) use affine::{validate_optional_buffer, validate_required_buffer, SourceRegion};
pub(crate) use affine::{CoordinateMap, MAXIMUM_EXACT_HALF_INTEGER};
pub(crate) use affine::{Execution, Prepared};
pub(crate) use event::CudaEvent;

pub(crate) use grid::generate_grid_coordinates;
#[cfg(test)]
use grid::{cugeo_raster_cuda_generate_grid_coordinates, GridParams};
pub(crate) use in_flight::OneInFlight;
pub(crate) use pinned::PinnedBacking;
pub(crate) use pinned::PinnedPoolBacking;
#[cfg(feature = "orthorect")]
pub(crate) use runtime::memset_async;
pub(crate) use runtime::{check, check_raw, cuda_copy_2d_async, cuda_copy_async, synchronize};

#[allow(unused_imports)] // Used by optional codec backends, not plain `cuda`.
pub(crate) use context::current_context;
pub(crate) use context::current_device;
#[cfg(any(test, feature = "extension-sentinel2"))]
pub(crate) use context::require_current_stream;
pub(crate) use context::{
    activate_context, available_memory, current_context_raw, device_allocation_facts,
    require_context, require_device_buffer, require_device_span, require_stream,
    require_submission_postcondition_or_abort, with_context,
};
#[cfg(test)]
use context::{set_current_context_for_test, FAIL_NEXT_CONTEXT_RESTORE};
#[allow(unused_imports)]
pub(crate) use context_identity::ContextIdentity;

pub use crate::composite_cuda::{
    CompositeCudaSession, CompositeExecution, CompositePrepared,
    CudaCandidate as CompositeCudaCandidate, CudaOutput as CompositeCudaOutput, CudaScratchLayout,
    CudaSessionState as CompositeCudaSessionState,
};
pub use crate::device_read::{
    DeviceReadBackendPolicy, DeviceReadDestinationSpec, DeviceReadExecution, DeviceReadPlan,
    DeviceReadPoolInfo, DeviceReadPoolMember, DeviceReadPoolPolicy, DeviceReadPoolPrepareOptions,
    DeviceReadPoolSelectionReceipt, DeviceReadPrepareOptions, DeviceReadPrepared,
    DeviceReadPreparedPool, DeviceReadReceipt, DeviceReadRequest, DeviceReadRequestSpec,
    DeviceReadResult, DeviceReadStatus, DeviceReadSubmissionError,
};
pub use crate::layout_cuda::{
    CudaBipAllocation, CudaBipAllocationPlan, CudaLayoutCopyExecution, CudaLayoutCopyPath,
    CudaLayoutCopyPrepared, CudaLayoutCopyReceipt, CudaLayoutMemoryResource,
};
#[cfg(feature = "nvimagecodec")]
pub use crate::nvimagecodec::{NvImageCodecDecode, NvImageCodecInfo};
#[cfg(feature = "nvtiff")]
pub use crate::nvtiff::{
    NvTiffBatchExecution, NvTiffBatchPlan, NvTiffBatchPrepareOptions, NvTiffBatchPrepared,
    NvTiffBatchReceipt, NvTiffBatchRequest, NvTiffBatchRequestStatus, NvTiffBatchResult,
    NvTiffDecode, NvTiffPrepared, NvTiffRecordCost,
};
#[cfg(feature = "orthorect")]
pub use crate::ortho_cuda::{
    OrthorectifyCudaExecution, OrthorectifyCudaGeometry, OrthorectifyCudaGeometryResult,
    OrthorectifyCudaSampleIo, OrthorectifyCudaScratchLayout, OrthorectifyCudaTerrain,
    OrthorectifyPrepared,
};
pub use crate::sample_minimum_cuda::{
    SampleMinimumBackend, SampleMinimumExecution, SampleMinimumPrepared, SampleMinimumReceipt,
    SampleMinimumSpec, SAMPLE_MINIMUM_SCENE_COUNT,
};

#[cfg(test)]
mod context_restore_tests {
    use super::*;
    use std::ffi::c_uint;
    use std::os::unix::process::ExitStatusExt;
    use std::process::{Command, Stdio};

    const SIGABRT: c_int = 6;

    extern "C" {
        fn cuInit(flags: c_uint) -> c_int;
        fn cuDeviceGet(device: *mut c_int, ordinal: c_int) -> c_int;
        #[link_name = "cuCtxCreate_v2"]
        fn cu_ctx_create(context: *mut *mut c_void, flags: c_uint, device: c_int) -> c_int;
        #[link_name = "cuCtxDestroy_v2"]
        pub(super) fn cu_ctx_destroy(context: *mut c_void) -> c_int;
    }

    pub(super) unsafe fn two_contexts() -> (*mut c_void, *mut c_void) {
        assert_eq!(unsafe { cuInit(0) }, 0);
        let mut device = 0;
        assert_eq!(unsafe { cuDeviceGet(&mut device, 0) }, 0);
        let mut first = ptr::null_mut();
        let mut second = ptr::null_mut();
        assert_eq!(unsafe { cu_ctx_create(&mut first, 0, device) }, 0);
        assert_eq!(unsafe { cu_ctx_create(&mut second, 0, device) }, 0);
        assert!(!first.is_null() && !second.is_null() && first != second);
        (first, second)
    }

    #[test]
    #[ignore = "requires a CUDA device"]
    fn two_real_contexts_restore_normally() {
        let (first, second) = unsafe { two_contexts() };
        with_context(first as usize, || Ok(())).unwrap();
        let mut current = ptr::null_mut();
        assert_eq!(unsafe { current_context_raw(&mut current) }, 0);
        assert_eq!(current, second);
        assert_eq!(unsafe { cu_ctx_destroy(second) }, 0);
        assert_eq!(unsafe { set_current_context_for_test(first) }, 0);
        assert_eq!(unsafe { cu_ctx_destroy(first) }, 0);
    }

    #[test]
    #[ignore = "requires a CUDA device and intentionally aborts its child"]
    fn explicit_context_restoration_failure_aborts_before_return() {
        const CHILD: &str = "CUGEO_RASTER_CONTEXT_RESTORE_CHILD";
        if std::env::var_os(CHILD).is_some() {
            let (first, second) = unsafe { two_contexts() };
            let guard = activate_context(first as usize).unwrap();
            let _ = second;
            FAIL_NEXT_CONTEXT_RESTORE.store(true, std::sync::atomic::Ordering::Release);
            guard.restore().unwrap();
            panic!("context restoration failure returned to caller");
        }
        let status = Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "cuda::context_restore_tests::explicit_context_restoration_failure_aborts_before_return",
                "--ignored",
            ])
            .env(CHILD, "1")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .unwrap();
        assert_eq!(
            status.signal(),
            Some(SIGABRT),
            "restoration failure must abort: {status}"
        );
    }

    #[test]
    fn impossible_success_postconditions_abort_before_return() {
        const CHILD: &str = "CUGEO_RASTER_IMPOSSIBLE_SUCCESS_CHILD";
        if std::env::var_os(CHILD).is_some() {
            require_submission_postcondition_or_abort(false);
            panic!("impossible native success returned to caller");
        }
        let status = Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "cuda::context_restore_tests::impossible_success_postconditions_abort_before_return",
            ])
            .env(CHILD, "1")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .unwrap();
        assert_eq!(
            status.signal(),
            Some(SIGABRT),
            "impossible success must abort: {status}"
        );
    }
}

#[cfg(test)]
mod route_tests {
    use super::affine::{actual_cuda_route, cuda_source_route, cugeo_raster_cuda_enqueue, Params};
    use super::*;

    #[test]
    fn native_affine_boundary_rejects_empty_parameters_before_event_creation() {
        let params: Params = unsafe { std::mem::zeroed() };
        for stream in 0..=2 {
            let mut event = 1usize as *mut c_void;
            let mut backend = u32::MAX;
            assert_ne!(
                unsafe { cugeo_raster_cuda_enqueue(&params, stream, &mut event, &mut backend) },
                0
            );
            assert!(event.is_null());
            assert_eq!(backend, 0);
        }
    }

    #[test]
    fn native_grid_boundary_rejects_empty_dimensions_before_output_mutation() {
        let mut x = [11.0];
        let mut y = [13.0];
        let params = GridParams {
            x: x.as_mut_ptr(),
            y: y.as_mut_ptr(),
            width: 0,
            height: 1,
            destination_x: 0,
            destination_y: 0,
            transform: [0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        };
        for stream in 0..=2 {
            assert_ne!(
                unsafe { cugeo_raster_cuda_generate_grid_coordinates(&params, stream) },
                0
            );
            assert_eq!(x, [11.0]);
            assert_eq!(y, [13.0]);
        }
    }

    #[test]
    fn cuda_route_names_only_the_implemented_memory_path() {
        for layout in [Layout::TightlyPackedBip, Layout::PitchedBip] {
            assert_eq!(cuda_source_route(layout), ComputeRoute::Bip);
        }
        for layout in [
            Layout::SingleBandPacked,
            Layout::TightlyPackedBil,
            Layout::PitchedBil,
            Layout::TightlyPackedBsq,
            Layout::PitchedBsq,
            Layout::GeneralStrided,
        ] {
            assert_eq!(cuda_source_route(layout), ComputeRoute::Generic);
        }
    }

    #[test]
    fn native_backend_must_attest_the_planned_cuda_route() {
        assert_eq!(
            actual_cuda_route(ComputeBackend::CudaBipSpecialized, ComputeRoute::Bip).unwrap(),
            ComputeRoute::Bip
        );
        assert_eq!(
            actual_cuda_route(ComputeBackend::CudaU16BipPixelDouble, ComputeRoute::Bip).unwrap(),
            ComputeRoute::Bip
        );
        assert_eq!(
            actual_cuda_route(ComputeBackend::CudaU16BipQuarterFloat, ComputeRoute::Bip).unwrap(),
            ComputeRoute::Bip
        );
        assert_eq!(
            actual_cuda_route(ComputeBackend::NppU16BipNearest, ComputeRoute::Bip).unwrap(),
            ComputeRoute::Bip
        );
        assert_eq!(
            actual_cuda_route(ComputeBackend::CudaGeneric, ComputeRoute::Generic).unwrap(),
            ComputeRoute::Generic
        );
        assert_eq!(
            actual_cuda_route(ComputeBackend::CudaMemcpy2D, ComputeRoute::Bip).unwrap(),
            ComputeRoute::IdentityCopy
        );
        assert!(
            actual_cuda_route(ComputeBackend::CudaGeneric, ComputeRoute::Bip).is_err(),
            "a generic kernel must not be reported as the BIP specialization"
        );
        assert!(
            actual_cuda_route(ComputeBackend::CudaBipSpecialized, ComputeRoute::Generic).is_err(),
            "a specialized backend must not be paired with a generic route"
        );
        assert!(
            actual_cuda_route(ComputeBackend::CudaU16BipPixelDouble, ComputeRoute::Generic)
                .is_err(),
            "the restricted pixel-double BIP leaf must not be paired with a C1 generic route"
        );
        assert!(
            actual_cuda_route(
                ComputeBackend::CudaU16BipQuarterFloat,
                ComputeRoute::Generic
            )
            .is_err(),
            "a restricted BIP leaf must not be paired with a generic route"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::affine::{
        roi_coordinate_transform, validate_required_buffer, validate_source_roi,
        MAXIMUM_EXACT_HALF_INTEGER,
    };
    use super::*;

    #[test]
    fn roi_transform_converts_full_source_coordinates_to_local_coordinates() {
        let transform = roi_coordinate_transform((17, 29)).unwrap();
        assert_eq!(transform, [-17.0, 1.0, 0.0, -29.0, 0.0, 1.0]);
        let x = transform[0] + transform[1] * 18.5 + transform[2] * 30.5;
        let y = transform[3] + transform[4] * 18.5 + transform[5] * 30.5;
        assert_eq!((x, y), (1.5, 1.5));
    }

    #[test]
    fn source_roi_requires_nonempty_exact_in_bounds_coordinates() {
        validate_source_roi(100, 80, (20, 30), 10, 15).unwrap();
        assert!(validate_source_roi(100, 80, (95, 30), 10, 15).is_err());
        assert!(validate_source_roi(100, 80, (20, 30), 0, 15).is_err());
        assert!(validate_source_roi(
            MAXIMUM_EXACT_HALF_INTEGER + 1,
            80,
            (MAXIMUM_EXACT_HALF_INTEGER, 0),
            1,
            1,
        )
        .is_err());
        assert!(validate_source_roi(usize::MAX, 80, (usize::MAX, 0), 2, 1).is_err());
    }

    #[test]
    fn coordinate_buffers_reject_null_short_misaligned_and_wrapping_ranges() {
        assert!(validate_required_buffer::<f64>(ptr::null(), 8, 8, 8, "map").is_err());
        assert!(validate_required_buffer(8usize as *const f64, 7, 8, 8, "map").is_err());
        assert!(validate_required_buffer(9usize as *const f64, 8, 8, 8, "map").is_err());
        assert!(validate_required_buffer((usize::MAX - 3) as *const f64, 8, 8, 1, "map",).is_err());
    }
}

#[cfg(feature = "nvjpeg2k")]
pub use crate::jpeg2000_batch::{
    BatchAvailability as Jpeg2000BatchAvailability, BatchSubmission as Jpeg2000BatchSubmission,
    Jpeg2000BatchLayout, Jpeg2000BatchOptions, Jpeg2000BatchOutputSpec, Jpeg2000BatchReceipt,
    Jpeg2000BatchRoute, PendingBatch as Jpeg2000PendingBatch,
};
#[cfg(feature = "nvjpeg2k")]
pub use crate::jpeg2000_pool::{
    configure_default as configure_default_jpeg2000_pool,
    lookup_default as lookup_default_jpeg2000_pool,
    lookup_default_wait as lookup_default_jpeg2000_pool_wait,
    shutdown_default as shutdown_default_jpeg2000_pool, Pool as Jpeg2000Pool,
    PoolAcquisition as Jpeg2000PoolAcquisition, PoolConfig as Jpeg2000PoolConfig,
    PoolInfo as Jpeg2000PoolInfo,
};

#[cfg(test)]
pub(crate) mod test_runtime;
