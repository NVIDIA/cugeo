// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Optional file-backed acceptance and convenience workflows.
//!
//! Pipelines compose the same dataset, warp, orthorectification, scheduler,
//! scene, and reducer primitives exposed elsewhere. They do not add a second
//! implementation, a GDAL runtime path, or implicit backend fallback. The
//! original [`crate::composite_pipeline`] and feature-gated
//! `crate::ortho_pipeline` paths remain available during migration.

pub use crate::composite_pipeline::{
    BackpressureReceipt, CandidateFieldReceipt, CompositePipeline, CompositePipelineBuilder,
    CompositePipelineCapabilities, CompositePipelineHostBuffers, CompositePipelineOptions,
    GeometryBackendReceipt, PipelineCancellationToken, PipelineExecutionState, PipelineHostOutcome,
    PipelineMemoryReceipt, PipelineReceipt, PipelineStageReceipt, PipelineStagesReceipt,
    SourceWindowReceipt,
};
pub use crate::scene::{
    CandidateRasterSchema, FootprintPrecision, GeometryKind, PixelBounds, RegisteredScene,
    SceneCandidateSources, SceneFootprint, SceneGeometry, SceneId, SceneImagerySource,
    SceneOrdinal, SceneRasterFieldSource, SceneRegistration, SceneRegistry, SceneRegistryBuilder,
    SceneSource, SceneTimestamp, SceneValidityRule, SceneValiditySource, SourceKind,
};
pub use crate::scheduler::{
    AllocationBreakdown, ByteBoundedSchedule, ByteBoundedScheduler, ByteBreakdown, LiveAllocation,
    ScheduleError, ScheduleResult, ScheduledTile, TileRegion, TileShape,
};

#[cfg(feature = "orthorect")]
pub use crate::ortho_pipeline::{
    FileDecoderBackend, FileOpenReceipt, FileWindowReceipt, OrthorectifyAllocatorPolicy,
    OrthorectifyBackendPolicy, OrthorectifyBufferPolicy, OrthorectifyCancellation,
    OrthorectifyComputeBackend, OrthorectifyDeviceFileError, OrthorectifyDeviceFileErrorV2,
    OrthorectifyDeviceFileReceipt, OrthorectifyDeviceFileReceiptV2, OrthorectifyDeviceFileResult,
    OrthorectifyDeviceFileResultV2, OrthorectifyDeviceFileTileReceipt,
    OrthorectifyDeviceFileTileReceiptV2, OrthorectifyDevicePrepareReceipt,
    OrthorectifyFileCompletion, OrthorectifyFileError, OrthorectifyFileOptions,
    OrthorectifyFilePlan, OrthorectifyFileReceipt, OrthorectifyFileResult,
    OrthorectifyFileTileReceipt, OrthorectifyHostBuffers, OrthorectifyPlanningProbeReceipt,
    OrthorectifyTileTimings, TileAllocationReceipt,
};
#[cfg(all(feature = "cuda", feature = "orthorect"))]
pub use crate::ortho_pipeline::{
    OrthorectifyCudaFileArena, OrthorectifyCudaFileOutput, OrthorectifyPreparedFileExecutor,
};
