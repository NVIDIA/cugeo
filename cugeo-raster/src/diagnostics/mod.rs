// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Typed plans, receipts, route decisions, status, and memory counters.
//!
//! These are the same records returned by the owning operations. This module
//! is a discovery index, not a parallel diagnostics model; JSON explain output
//! remains a serialization of typed state where available.

mod host_support;

pub(crate) use host_support::{align_up, elapsed_ns, json_escape};

pub use crate::composite::{
    CandidateStatus, CompositeDispatchReceipt, CompositeDispatchRoute, CompositePixelStatus,
    CompositeRasterLayoutReceipt, CompositeReceipt, RejectionCounts,
};
pub use crate::composite_pipeline::{
    BackpressureReceipt, CandidateFieldReceipt, GeometryBackendReceipt, PipelineExecutionState,
    PipelineHostOutcome, PipelineMemoryReceipt, PipelineReceipt, PipelineStageReceipt,
    PipelineStagesReceipt, SourceWindowReceipt,
};
pub use crate::io::{
    Backend, Conversion, IoStrategy, PlanStatus, ReadBatchCompletion, ReadBatchMemoryInfo,
    ReadBatchMemoryResource, ReadBatchReceipt, ReadPlan, ReadResult, ReadStatus,
    ReadWorkerSelection, SupportStatus,
};
pub use crate::layout_copy::{
    LayoutCopyBackend, LayoutCopyPath, LayoutCopyReceipt, PreparedLayoutCopyMemoryInfo,
    PreparedLayoutCopyReceipt, PreparedLayoutCopyRoute,
};
pub use crate::warp::{ComputeBackend, ComputeReceipt, ComputeRoute, PixelStatus};

#[cfg(feature = "cuda")]
pub use crate::layout_cuda::{CudaLayoutCopyPath, CudaLayoutCopyReceipt, CudaLayoutMemoryResource};
#[cfg(feature = "orthorect")]
pub use crate::ortho::{
    OrthorectifyDetailedStatus, OrthorectifyFailureCounts, OrthorectifyGeometryReceipt,
    OrthorectifyPixelStatus, OrthorectifyReceipt,
};
#[cfg(feature = "orthorect")]
pub use crate::ortho_pipeline::{
    FileOpenReceipt, FileWindowReceipt, OrthorectifyDeviceFileError, OrthorectifyDeviceFileErrorV2,
    OrthorectifyDeviceFileReceipt, OrthorectifyDeviceFileReceiptV2, OrthorectifyDeviceFileResult,
    OrthorectifyDeviceFileResultV2, OrthorectifyDeviceFileTileReceipt,
    OrthorectifyDeviceFileTileReceiptV2, OrthorectifyDevicePrepareReceipt,
    OrthorectifyFileCompletion, OrthorectifyFileError, OrthorectifyFileReceipt,
    OrthorectifyFileResult, OrthorectifyFileTileReceipt, OrthorectifyPlanningProbeReceipt,
    OrthorectifyTileTimings, TileAllocationReceipt,
};
#[cfg(feature = "cuda")]
pub use crate::sample_minimum_cuda::{SampleMinimumBackend, SampleMinimumReceipt};
pub use crate::sensor::SensorReceipt;
