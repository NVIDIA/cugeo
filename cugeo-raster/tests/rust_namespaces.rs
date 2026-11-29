// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Compile-time coverage for the canonical Rust namespaces and legacy paths.

#![allow(dead_code)]

fn dataset_identity(value: cugeo_raster::Dataset) -> cugeo_raster::io::Dataset {
    value
}

fn window_identity(value: cugeo_raster::Window) -> cugeo_raster::io::Window {
    value
}

fn raster_view_identity(
    value: cugeo_raster::RasterView<'_>,
) -> cugeo_raster::memory::RasterView<'_> {
    value
}

fn raster_view_mut_identity(
    value: cugeo_raster::RasterViewMut<'_>,
) -> cugeo_raster::memory::RasterViewMut<'_> {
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

fn reducer_identity(value: cugeo_raster::Reducer) -> cugeo_raster::composite::Reducer {
    value
}

fn pipeline_identity(
    value: cugeo_raster::composite_pipeline::CompositePipeline,
) -> cugeo_raster::pipeline::CompositePipeline {
    value
}

fn receipt_identity(
    value: cugeo_raster::io::ReadBatchReceipt,
) -> cugeo_raster::diagnostics::ReadBatchReceipt {
    value
}

fn reproject_identity(value: cugeo_raster::ReprojectPlan) -> cugeo_raster::warp::ReprojectPlan {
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
fn cuda_layout_identity(
    value: cugeo_raster::CudaLayoutCopyPrepared,
) -> cugeo_raster::cuda::CudaLayoutCopyPrepared {
    value
}

#[cfg(feature = "cuda")]
fn cuda_composite_identity(
    value: cugeo_raster::CompositePrepared,
) -> cugeo_raster::cuda::CompositePrepared {
    value
}

#[cfg(feature = "nvtiff")]
fn nvtiff_identity(value: cugeo_raster::NvTiffPrepared) -> cugeo_raster::cuda::NvTiffPrepared {
    value
}

#[cfg(feature = "nvimagecodec")]
fn nvimagecodec_identity(
    value: cugeo_raster::NvImageCodecDecode,
) -> cugeo_raster::cuda::NvImageCodecDecode {
    value
}

#[cfg(all(feature = "cuda", feature = "orthorect"))]
fn device_pipeline_identity(
    value: cugeo_raster::OrthorectifyPreparedFileExecutor,
) -> cugeo_raster::pipeline::OrthorectifyPreparedFileExecutor {
    value
}

#[cfg(feature = "orthorect")]
fn aliased_host_methods_are_addressable() {
    let _ = cugeo_raster::OrthorectifyPlan::new;
    let _ = cugeo_raster::ortho::OrthorectifyPlan::new;
    let _ = cugeo_raster::ortho::OrthorectificationPlan::new;
}

#[cfg(all(feature = "cuda", feature = "orthorect"))]
fn aliased_cuda_methods_are_addressable() {
    let _ = cugeo_raster::OrthorectifyPlan::prepare_cuda;
    let _ = cugeo_raster::OrthorectifyPlan::prepare_cuda_full_grid;
    let _ = cugeo_raster::ortho::OrthorectifyPlan::prepare_cuda;
    let _ = cugeo_raster::ortho::OrthorectifyPlan::prepare_cuda_full_grid;
    let _ = cugeo_raster::ortho::OrthorectificationPlan::prepare_cuda;
    let _ = cugeo_raster::ortho::OrthorectificationPlan::prepare_cuda_full_grid;
}

#[test]
fn canonical_namespace_modules_are_addressable() {
    let _ = dataset_identity;
    let _ = window_identity;
    let _ = raster_view_identity;
    let _ = raster_view_mut_identity;
    let _ = affine_identity;
    let _ = composite_identity;
    let _ = cugeo_raster::composite::TemporalComposite::new;
    let _ = reducer_identity;
    let _ = pipeline_identity;
    let _ = receipt_identity;
}
