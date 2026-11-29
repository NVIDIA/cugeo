// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Compile-time contract for the warning-free API-v1 namespace migration.

#![deny(deprecated)]
#![allow(dead_code)]

fn dataset_identity(value: cugeo_raster::Dataset) -> cugeo_raster::io::Dataset {
    value
}

fn raster_source_identity(value: cugeo_raster::RasterSource) -> cugeo_raster::io::RasterSource {
    value
}

fn source_info_identity(value: cugeo_raster::SourceInfo) -> cugeo_raster::io::SourceInfo {
    value
}

fn raster_identity(value: cugeo_raster::RasterView<'_>) -> cugeo_raster::memory::RasterView<'_> {
    value
}

fn affine_identity(value: cugeo_raster::AffinePlan) -> cugeo_raster::warp::AffinePlan {
    value
}

fn composite_identity(
    value: cugeo_raster::CompositePlan,
) -> cugeo_raster::composite::TemporalComposite {
    value
}

fn receipt_identity(
    value: cugeo_raster::io::ReadBatchReceipt,
) -> cugeo_raster::diagnostics::ReadBatchReceipt {
    value
}

fn pipeline_identity(
    value: cugeo_raster::composite_pipeline::CompositePipeline,
) -> cugeo_raster::pipeline::CompositePipeline {
    value
}

fn reducer_identity(value: cugeo_raster::Reducer) -> cugeo_raster::composite::Reducer {
    value
}

fn scheduler_identity(
    value: cugeo_raster::ByteBoundedSchedule,
) -> cugeo_raster::pipeline::ByteBoundedSchedule {
    value
}

fn pixel_window_identity(value: cugeo_raster::PixelWindow) -> cugeo_raster::warp::PixelWindow {
    value
}

#[cfg(feature = "orthorect")]
fn ortho_identity(
    value: cugeo_raster::OrthorectifyPlan,
) -> cugeo_raster::ortho::OrthorectificationPlan {
    value
}

#[cfg(feature = "orthorect")]
fn ortho_pipeline_identity(
    value: cugeo_raster::ortho_pipeline::OrthorectifyFilePlan,
) -> cugeo_raster::pipeline::OrthorectifyFilePlan {
    value
}

#[cfg(feature = "cuda")]
fn cuda_identity(
    value: cugeo_raster::CudaLayoutCopyPrepared,
) -> cugeo_raster::cuda::CudaLayoutCopyPrepared {
    value
}

#[test]
fn compatibility_and_canonical_paths_compile_without_deprecation() {
    let _ = dataset_identity;
    let _ = raster_source_identity;
    let _ = source_info_identity;
    let _: Option<cugeo_raster::ImageInfo> = None;
    let _: Option<cugeo_raster::io::ImageInfo> = None;
    let _ = raster_identity;
    let _ = affine_identity;
    let _ = composite_identity;
    let _ = receipt_identity;
    let _ = pipeline_identity;
    let _ = reducer_identity;
    let _ = scheduler_identity;
    let _ = pixel_window_identity;
    let _ = cugeo_raster::CompositePlan::new;
    let _ = cugeo_raster::composite::TemporalComposite::new;
}

#[cfg(feature = "orthorect")]
#[test]
fn friendly_orthorectification_plan_is_the_existing_type() {
    let _ = ortho_identity;
    let _ = ortho_pipeline_identity;
    let _ = cugeo_raster::OrthorectifyPlan::new;
    let _ = cugeo_raster::ortho::OrthorectificationPlan::new;
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_root_and_namespace_paths_are_the_same_type() {
    let _ = cuda_identity;
}
