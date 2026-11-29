// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::common::temp_file::TempFile;
use crate::common::tiff_builder::TestEndian;
use crate::fixtures::{
    dem_f32_tiff, height_sensitive_plan, image_f32_tiff, image_tiff, image_u16_tiff, ortho_plan,
    ortho_plan_with_image_dtype, ortho_plan_with_image_layout, output_view, output_view_f32,
    output_view_u16, shape, spaced_image_plan, typed_dem_tiff, wide_image_plan,
};
use cugeo_raster::memory::Layout;
use cugeo_raster::{
    ByteBreakdown, ComputeRoute, DataType, FileDecoderBackend, FileWarpOptions, LiveAllocation,
    NativeSampleType, OrthorectifyAllocatorPolicy, OrthorectifyBackendPolicy,
    OrthorectifyCancellation, OrthorectifyComputeBackend, OrthorectifyFileCompletion,
    OrthorectifyFileOptions, OrthorectifyFilePlan, OrthorectifyPixelStatus, OrthorectifyTile,
    PixelStatus, Raster, RasterMut, TerrainDataType, TerrainView,
};
use std::path::Path;
use std::sync::Arc;

fn construction_memory(
    geometry: Arc<cugeo_raster::OrthorectifyPlan>,
    image: &Path,
    dem: &Path,
    preferred: cugeo_raster::TileShape,
) -> cugeo_raster::io::HostMemoryInfo {
    let options = OrthorectifyFileOptions::host_native(
        preferred,
        shape(1, 1),
        FileWarpOptions::default().memory_budget_bytes,
    )
    .unwrap();
    let plan = OrthorectifyFilePlan::open(geometry, image, dem, options).unwrap();
    let mut memory = plan.memory_info().unwrap();
    for source in plan.source_memory_info().unwrap() {
        memory.retained_bytes += source.retained_bytes;
        memory.control_bytes += source.control_bytes;
        memory.known_peak_bytes = memory.known_peak_bytes.max(source.known_peak_bytes);
    }
    memory
}

// docs/api-contract.md: both internally opened sources, controller requests
// and the queue overlap the active tile.
fn execution_controls(
    memory: cugeo_raster::io::HostMemoryInfo,
    width: usize,
    height: usize,
) -> usize {
    memory.retained_bytes + FileWarpOptions::wave_queue_bytes(width, height).unwrap()
}

fn assert_retained_overlap(receipt: &cugeo_raster::OrthorectifyFileReceipt, controls: usize) {
    let wave = receipt
        .tiles
        .iter()
        .map(|tile| tile.bytes.peak_live_bytes + tile.diagnostic_retained_bytes)
        .max()
        .unwrap();
    assert!(receipt.peak_live_bytes >= controls + wave);
    assert!(receipt.diagnostics.unwrap().retained_bytes != 0);
}

// The public receipt exposes actual requested diagnostic storage. Reserving
// its complete leaf population plus one replacement Vec buffer bounds record
// retention and old/new growth without copying private admission layouts.
fn diagnostic_allowance(
    geometry: Arc<cugeo_raster::OrthorectifyPlan>,
    image: &Path,
    dem: &Path,
    width: usize,
    height: usize,
    leaf: cugeo_raster::TileShape,
) -> usize {
    let options = OrthorectifyFileOptions::host_native(
        leaf,
        leaf,
        FileWarpOptions::default().memory_budget_bytes,
    )
    .unwrap();
    let plan = OrthorectifyFilePlan::open(geometry, image, dem, options).unwrap();
    let mut output = vec![197; width * height];
    let mut status = vec![PixelStatus::SensorFailure; width * height];
    let mut validity = vec![0; (width * height).div_ceil(8)];
    let receipt = plan
        .execute_host(
            output_view(&mut output, width, height),
            Some(&mut validity),
            &mut status,
            None,
        )
        .unwrap();
    assert_eq!(status, vec![PixelStatus::Valid; width * height]);
    let vector =
        receipt.tiles.capacity() * std::mem::size_of::<cugeo_raster::OrthorectifyFileTileReceipt>();
    receipt.diagnostics.unwrap().retained_bytes + vector
}

// docs/api-contract.md: file memory combines owner construction facts with
// tile requests. These fixtures use UInt8 imagery, Float32 DEMs and nearest
// sampling; the decoded DEM/image pool is reused across the two phases.
fn native_wave_bound(
    geometry: &cugeo_raster::OrthorectifyPlan,
    tile: OrthorectifyTile,
    image_pixels: usize,
    output_span: usize,
    row_staging: usize,
) -> usize {
    let scratch = geometry.geometry_host_scratch_layout(tile).unwrap();
    ByteBreakdown::calculate(&[
        LiveAllocation::new(
            "geometry",
            scratch.bytes.next_multiple_of(scratch.alignment),
            scratch.alignment,
        )
        .unwrap(),
        LiveAllocation::new(
            "decoded",
            (scratch.pixels * std::mem::size_of::<f32>())
                .max(image_pixels)
                .next_multiple_of(scratch.alignment),
            scratch.alignment,
        )
        .unwrap(),
        LiveAllocation::new("native_row", row_staging, 1).unwrap(),
        LiveAllocation::new("status", scratch.pixels, 1).unwrap(),
        LiveAllocation::new("validity", scratch.pixels.div_ceil(8), 1).unwrap(),
        LiveAllocation::new("output", output_span, 1).unwrap(),
    ])
    .unwrap()
    .peak_live_bytes
}

#[test]
fn host_orthorect_receipts_cover_bsq_bil_and_general_direct_routes() {
    let plan = ortho_plan_with_image_layout(2, 1, TerrainDataType::F32, DataType::U16, 3);
    let terrain_values = [0.0f32; 2];
    let terrain = unsafe {
        TerrainView::from_raw(
            terrain_values.as_ptr().cast(),
            std::mem::size_of_val(&terrain_values),
            2,
            1,
            2 * std::mem::size_of::<f32>(),
            std::mem::size_of::<f32>(),
            TerrainDataType::F32,
            None,
        )
    }
    .unwrap();
    let geometry = plan
        .geometry_host(terrain, OrthorectifyTile::new(0, 0, 2, 1).unwrap())
        .unwrap();
    let cases = [
        ([4, 2, 4], Layout::TightlyPackedBsq, ComputeRoute::Bsq),
        ([12, 2, 4], Layout::TightlyPackedBil, ComputeRoute::Generic),
        ([20, 8, 2], Layout::GeneralStrided, ComputeRoute::Generic),
    ];
    for ([row_stride, pixel_stride, band_stride], layout, route) in cases {
        let extent = pixel_stride + 2 * band_stride + std::mem::size_of::<u16>();
        let mut source_storage = vec![0xa5u8; extent];
        for (column, values) in [[10u16, 30, 50], [20, 40, 60]].into_iter().enumerate() {
            for (band, value) in values.into_iter().enumerate() {
                let offset = column * pixel_stride + band * band_stride;
                source_storage[offset..offset + 2].copy_from_slice(&value.to_ne_bytes());
            }
        }
        let source = unsafe {
            Raster::from_raw(
                source_storage.as_ptr(),
                source_storage.len(),
                2,
                1,
                3,
                row_stride,
                pixel_stride,
                band_stride,
                DataType::U16,
            )
        }
        .unwrap();
        let mut destination = [0u16; 6];
        let destination_view = unsafe {
            RasterMut::from_raw(
                destination.as_mut_ptr().cast(),
                std::mem::size_of_val(&destination),
                2,
                1,
                3,
                2 * 3 * std::mem::size_of::<u16>(),
                3 * std::mem::size_of::<u16>(),
                std::mem::size_of::<u16>(),
                DataType::U16,
            )
        }
        .unwrap();
        let mut status = [OrthorectifyPixelStatus::SensorFailure; 2];
        let (result, compute) = plan
            .sample_host_with_compute_receipt(
                &geometry,
                Some(source),
                Some((0, 0)),
                destination_view,
                None,
                None,
                &mut status,
            )
            .unwrap();
        assert_eq!(destination, [10, 30, 50, 20, 40, 60]);
        assert_eq!(result.valid_pixels, 2);
        assert_eq!(status, [OrthorectifyPixelStatus::Valid; 2]);
        assert_eq!(compute.source_layout, Some(layout));
        assert_eq!(compute.destination_layout, Layout::TightlyPackedBip);
        assert_eq!(compute.route, route);
        assert_eq!(compute.layout_conversion_bytes, 0);
        assert_eq!(compute.copy_bytes, 0);
        assert_eq!(compute.device_to_device_transfer_bytes, 0);
    }
}

#[test]
fn host_pipeline_reads_exact_dem_and_image_windows_with_complete_provenance() {
    let (width, height) = (4, 2);
    let image = TempFile::write("image-exact", &image_tiff(width, height));
    let dem = TempFile::write("dem-exact", &dem_f32_tiff(width, height));
    let options = OrthorectifyFileOptions::host_native(
        shape(2, 1),
        shape(1, 1),
        FileWarpOptions::default().memory_budget_bytes,
    )
    .unwrap();
    let plan = OrthorectifyFilePlan::open(
        ortho_plan(width, height, TerrainDataType::F32),
        image.path(),
        dem.path(),
        options,
    )
    .unwrap();
    assert!(plan
        .cuda_unsupported_reason()
        .unwrap()
        .contains("CUDA geometry and sampling"));
    let mut output = vec![0u8; width * height];
    let mut status = vec![PixelStatus::SensorFailure; width * height];
    let mut validity = vec![0xf0; (width * height).div_ceil(8)];
    let receipt = plan
        .execute_host(
            output_view(&mut output, width, height),
            Some(&mut validity),
            &mut status,
            None,
        )
        .unwrap();

    assert_eq!(
        output,
        (0..8).map(|value| value * 7 + 3).collect::<Vec<_>>()
    );
    assert_eq!(status, vec![PixelStatus::Valid; width * height]);
    assert_eq!(validity, [0xff]);
    assert_eq!(receipt.completion, OrthorectifyFileCompletion::Complete);
    assert_eq!(receipt.completed_pixels, (width * height) as u64);
    assert_eq!(receipt.tiles.len(), 4);
    assert!(receipt.peak_live_bytes <= receipt.budget_bytes);
    assert_eq!(receipt.fallback, None);
    assert_eq!(receipt.host_to_device_bytes, 0);
    assert_eq!(receipt.device_to_host_bytes, 0);
    for tile in &receipt.tiles {
        let dem_read = tile.dem_read.as_ref().unwrap();
        let image_read = tile.image_read.as_ref().unwrap();
        assert_eq!(dem_read.parser, "native-tiff");
        assert_eq!(dem_read.storage, "file-pread");
        assert_eq!(dem_read.ifd_role, "base");
        assert_eq!(dem_read.window.width, 2);
        assert_eq!(dem_read.window.height, 1);
        assert!(!dem_read.exact_window_is_full_image);
        assert_eq!(dem_read.sample_type, NativeSampleType::F32);
        assert_eq!(dem_read.decoded_bytes, 2 * 4);
        assert_eq!(dem_read.temporary_bytes, 2 * 4);
        assert_eq!(dem_read.decoder_internal_bytes, Some(2 * 4));
        assert_eq!(dem_read.decoded_residency, "host");
        assert_eq!(dem_read.source_byte_order, "little");
        assert_eq!(dem_read.decoded_byte_order, "host-native");
        assert_eq!(image_read.window, dem_read.window);
        assert!(!image_read.exact_window_is_full_image);
        assert_eq!(image_read.sample_type, NativeSampleType::U8);
        assert_eq!(image_read.temporary_bytes, 2);
        assert_eq!(image_read.decoder_internal_bytes, Some(2));
        assert_eq!(image_read.decoded_residency, "host");
        assert_eq!(image_read.decoder, "native-tiff-uncompressed");
        assert_eq!(image_read.conversion, "none");
        assert_eq!(tile.geometry, "host-terrain-cugeo-proj-rpc-exact-roi");
        assert_eq!(tile.sampler, "host-owned-exact-roi");
        assert_eq!(tile.fallback, None);
        assert!(tile.bytes.peak_live_bytes <= receipt.budget_bytes);
        assert!(tile
            .bytes
            .allocations
            .iter()
            .any(|value| value.name == "native_tiff_staging" && value.payload_bytes != 0));
    }
}

#[test]
fn byte_budget_splits_tiles_and_reuses_one_pool() {
    let (width, height) = (4, 2);
    let image = TempFile::write("image-split", &image_tiff(width, height));
    let dem = TempFile::write("dem-split", &dem_f32_tiff(width, height));
    let geometry = ortho_plan(width, height, TerrainDataType::F32);
    let memory = construction_memory(
        geometry.clone(),
        image.path(),
        dem.path(),
        shape(width, height),
    );
    assert!(110 < memory.control_bytes);
    let tiny = OrthorectifyFileOptions::host_native(shape(4, 2), shape(1, 1), 110).unwrap();
    assert!(matches!(
        OrthorectifyFilePlan::open(geometry.clone(), image.path(), dem.path(), tiny),
        Err(cugeo_raster::Error::ResourceLimit(_))
    ));
    let controls = execution_controls(memory, width, height);
    let diagnostics = diagnostic_allowance(
        geometry.clone(),
        image.path(),
        dem.path(),
        width,
        height,
        shape(1, 1),
    );
    let cap = memory.known_peak_bytes.max(
        controls
            + diagnostics
            + native_wave_bound(
                &geometry,
                OrthorectifyTile::new(0, 0, width, height).unwrap(),
                width * height,
                width * height,
                width * std::mem::size_of::<f32>(),
            ),
    );
    let options =
        OrthorectifyFileOptions::host_native(shape(width, height), shape(1, 1), cap).unwrap();
    let original = OrthorectifyFilePlan::open(geometry, image.path(), dem.path(), options).unwrap();
    let mut output = vec![197u8; width * height];
    let mut status = vec![PixelStatus::SensorFailure; width * height];
    original
        .execute_host(
            output_view(&mut output, width, height),
            None,
            &mut status,
            None,
        )
        .unwrap();
    assert_eq!(
        output,
        (0..8).map(|value| value * 7 + 3).collect::<Vec<_>>()
    );
    assert_eq!(status, [PixelStatus::Valid; 8]);

    let height = 64;
    let image64 = TempFile::write("image-original-column", &image_tiff(width, height));
    let dem64 = TempFile::write("dem-original-column", &dem_f32_tiff(width, height));
    let original64 = OrthorectifyFilePlan::open(
        ortho_plan(width, height, TerrainDataType::F32),
        image64.path(),
        dem64.path(),
        OrthorectifyFileOptions::host_native(
            shape(1, height),
            shape(1, height),
            FileWarpOptions::default().memory_budget_bytes,
        )
        .unwrap(),
    )
    .unwrap();
    let mut output64 = vec![197; width * height];
    let mut status64 = vec![PixelStatus::SensorFailure; width * height];
    let mut validity64 = vec![0; (width * height).div_ceil(8)];
    original64
        .execute_host(
            output_view(&mut output64, width, height),
            Some(&mut validity64),
            &mut status64,
            None,
        )
        .unwrap();
    assert_eq!(
        output64,
        (0..width * height)
            .map(|p| ((p * 7 + 3) % 256) as u8)
            .collect::<Vec<_>>()
    );
    assert_eq!(status64, vec![PixelStatus::Valid; width * height]);
    assert_eq!(validity64, vec![0xff; (width * height).div_ceil(8)]);

    let height = 1024;
    let image = TempFile::write("image-column-split", &image_tiff(width, height));
    let dem = TempFile::write("dem-column-split", &dem_f32_tiff(width, height));
    let geometry = ortho_plan(width, height, TerrainDataType::F32);
    let memory = construction_memory(
        geometry.clone(),
        image.path(),
        dem.path(),
        shape(width, height),
    );
    let minimum = native_wave_bound(
        &geometry,
        OrthorectifyTile::new(0, 0, 1, height).unwrap(),
        height,
        (height - 1) * width + 1,
        std::mem::size_of::<f32>(),
    );
    let controls = execution_controls(memory, width, height);
    let diagnostics = diagnostic_allowance(
        geometry.clone(),
        image.path(),
        dem.path(),
        width,
        height,
        shape(1, height),
    );
    let cap = memory
        .known_peak_bytes
        .max(controls + diagnostics + minimum);
    let two_columns = geometry
        .geometry_host_scratch_layout(OrthorectifyTile::new(0, 0, 2, height).unwrap())
        .unwrap();
    assert!(cap < controls + two_columns.bytes + (height - 1) * width + 2);
    let refused_cap = memory.known_peak_bytes.max(minimum);
    let one_column = geometry
        .geometry_host_scratch_layout(OrthorectifyTile::new(0, 0, 1, height).unwrap())
        .unwrap();
    assert!(controls < refused_cap);
    assert!(refused_cap < controls + one_column.bytes + height + (height - 1) * width + 1);
    let refused = OrthorectifyFilePlan::open(
        geometry.clone(),
        image.path(),
        dem.path(),
        OrthorectifyFileOptions::host_native(shape(width, height), shape(1, height), refused_cap)
            .unwrap(),
    )
    .unwrap();
    let mut untouched = vec![197u8; width * height];
    let mut refused_status = vec![PixelStatus::SensorFailure; width * height];
    let mut refused_validity = vec![0x96; (width * height).div_ceil(8)];
    let failure = refused
        .execute_host(
            output_view(&mut untouched, width, height),
            Some(&mut refused_validity),
            &mut refused_status,
            None,
        )
        .unwrap_err();
    assert!(matches!(
        failure.error,
        cugeo_raster::Error::ResourceLimit(_)
    ));
    assert_eq!(failure.receipt.completed_pixels, 0);
    assert!(failure.receipt.tiles.is_empty());
    assert!(failure.receipt.peak_live_bytes >= controls);
    assert_eq!(
        failure.receipt.controller_creation,
        Some(refused.memory_info().unwrap())
    );
    assert_eq!(untouched, vec![197; width * height]);
    assert_eq!(
        refused_status,
        vec![PixelStatus::SensorFailure; width * height]
    );
    assert_eq!(refused_validity, vec![0x96; (width * height).div_ceil(8)]);
    let options =
        OrthorectifyFileOptions::host_native(shape(width, height), shape(1, height), cap).unwrap();
    let plan = OrthorectifyFilePlan::open(geometry, image.path(), dem.path(), options).unwrap();
    let mut output = vec![197u8; width * height];
    let expected = (0..width * height)
        .map(|pixel| ((pixel * 7 + 3) % 256) as u8)
        .collect::<Vec<_>>();
    let mut status = vec![PixelStatus::SensorFailure; width * height];
    let mut validity = vec![0; (width * height).div_ceil(8)];
    let receipt = plan
        .execute_host(
            output_view(&mut output, width, height),
            Some(&mut validity),
            &mut status,
            None,
        )
        .unwrap();

    assert_eq!(output, expected);
    assert_eq!(validity, vec![0xff; (width * height).div_ceil(8)]);
    assert!(receipt.tiles.len() > 1);
    assert!(receipt.tiles.iter().all(|tile| tile.tile.width == 1));
    assert!(receipt
        .tiles
        .iter()
        .all(|tile| tile.bytes.peak_live_bytes <= cap));
    assert_eq!(status, vec![PixelStatus::Valid; width * height]);
    assert_eq!(receipt.completed_pixels, (width * height) as u64);
    assert_eq!(
        receipt.controller_creation,
        Some(plan.memory_info().unwrap())
    );
    assert!(receipt.peak_live_bytes <= cap);
    assert_retained_overlap(&receipt, controls);
    assert!(receipt.peak_live_bytes >= receipt.controller_creation.unwrap().known_peak_bytes);
    assert!(receipt.allocation_growths > 0);
    assert!(receipt.tiles[0].allocation.growths > 0);
    assert!(receipt
        .tiles
        .iter()
        .skip(1)
        .all(|tile| tile.allocation.growths == 0));
}

#[test]
fn host_budget_charges_the_positive_stride_output_span_before_mutation() {
    let (width, height) = (2, 2);
    let image = TempFile::write("image-padded-output", &image_tiff(width, height));
    let dem = TempFile::write("dem-padded-output", &dem_f32_tiff(width, height));
    let geometry = ortho_plan(width, height, TerrainDataType::F32);
    let memory = construction_memory(geometry.clone(), image.path(), dem.path(), shape(2, 2));
    let working = native_wave_bound(
        &geometry,
        OrthorectifyTile::new(0, 0, 2, 2).unwrap(),
        4,
        66,
        width * std::mem::size_of::<f32>(),
    );
    let controls = execution_controls(memory, width, height);
    let diagnostics = diagnostic_allowance(
        geometry.clone(),
        image.path(),
        dem.path(),
        width,
        height,
        shape(2, 2),
    );
    let cap = memory
        .known_peak_bytes
        .max(controls + diagnostics + working);
    let options = OrthorectifyFileOptions::host_native(shape(2, 2), shape(2, 2), cap).unwrap();
    let plan = OrthorectifyFilePlan::open(geometry, image.path(), dem.path(), options).unwrap();
    let mut padded = vec![0xa5u8; 66];
    let mut status = vec![PixelStatus::SensorFailure; width * height];
    let destination = unsafe {
        RasterMut::from_raw(
            padded.as_mut_ptr(),
            padded.len(),
            width,
            height,
            1,
            64,
            1,
            1,
            DataType::U8,
        )
        .unwrap()
    };
    let receipt = plan
        .execute_host(destination, None, &mut status, None)
        .unwrap();
    let output_allocation = receipt.tiles[0]
        .bytes
        .allocations
        .iter()
        .find(|allocation| allocation.name == "caller_output_tile")
        .unwrap();
    assert_eq!(output_allocation.payload_bytes, 66);
    assert_eq!(
        [padded[0], padded[1], padded[64], padded[65]],
        [3, 10, 17, 24]
    );
    assert!(padded[2..64].iter().all(|value| *value == 0xa5));
    assert_eq!(
        receipt.controller_creation,
        Some(plan.memory_info().unwrap())
    );
    assert!(receipt.peak_live_bytes >= memory.known_peak_bytes);
    assert!(receipt.peak_live_bytes <= cap);
    assert_retained_overlap(&receipt, controls);

    // The plan is already valid. Only the addressed output span exceeds its cap.
    let mut padded = vec![0x5au8; cap + width];
    status.fill(PixelStatus::SensorFailure);
    let destination = unsafe {
        RasterMut::from_raw(
            padded.as_mut_ptr(),
            padded.len(),
            width,
            height,
            1,
            cap,
            1,
            1,
            DataType::U8,
        )
        .unwrap()
    };
    let error = plan
        .execute_host(destination, None, &mut status, None)
        .unwrap_err();
    assert!(matches!(error.error, cugeo_raster::Error::ResourceLimit(_)));
    assert_eq!(error.receipt.completed_pixels, 0);
    assert!(error.receipt.tiles.is_empty());
    assert!(padded.iter().all(|value| *value == 0x5a));
    assert!(status
        .iter()
        .all(|value| *value == PixelStatus::SensorFailure));
}

#[test]
fn exact_rpc_roi_can_trigger_a_visible_geometry_probe_before_splitting() {
    let image_width = 100;
    let output_width = 4;
    let image = TempFile::write("image-probe", &image_tiff(image_width, 1));
    let dem = TempFile::write("dem-probe", &dem_f32_tiff(output_width, 1));
    let geometry = wide_image_plan(image_width, output_width);
    let memory = construction_memory(
        geometry.clone(),
        image.path(),
        dem.path(),
        shape(output_width, 1),
    );
    assert!(210 < memory.control_bytes);
    let tiny =
        OrthorectifyFileOptions::host_native(shape(output_width, 1), shape(1, 1), 210).unwrap();
    assert!(matches!(
        OrthorectifyFilePlan::open(geometry.clone(), image.path(), dem.path(), tiny),
        Err(cugeo_raster::Error::ResourceLimit(_))
    ));
    let tile = OrthorectifyTile::new(0, 0, output_width, 1).unwrap();
    let controls = execution_controls(memory, output_width, 1);
    let diagnostics = diagnostic_allowance(
        geometry.clone(),
        image.path(),
        dem.path(),
        output_width,
        1,
        shape(1, 1),
    );
    let cap = memory
        .known_peak_bytes
        .max(controls + diagnostics + native_wave_bound(&geometry, tile, 91, output_width, 91));
    let options =
        OrthorectifyFileOptions::host_native(shape(output_width, 1), shape(1, 1), cap).unwrap();
    let plan = OrthorectifyFilePlan::open(geometry, image.path(), dem.path(), options).unwrap();
    let mut output = vec![255u8; output_width];
    let mut status = vec![PixelStatus::SensorFailure; output_width];
    let receipt = plan
        .execute_host(
            output_view(&mut output, output_width, 1),
            None,
            &mut status,
            None,
        )
        .unwrap();

    assert_eq!(output, [3, 213, 167, 121]);
    assert_eq!(status, [PixelStatus::Valid; 4]);
    assert_eq!(receipt.tiles[0].result.source_window.unwrap().width, 91);
    assert!(receipt.peak_live_bytes <= cap);

    // The RPC maps column c to spacing*c; ROI widths follow independently
    // from the first and last sampled columns, without a numerical search.
    let spacing = memory.known_peak_bytes + diagnostics;
    let image_width = output_width * spacing;
    let image = TempFile::write("image-wide-probe", &image_tiff(image_width, 1));
    let geometry = spaced_image_plan(image_width, output_width, spacing);
    let memory = construction_memory(
        geometry.clone(),
        image.path(),
        dem.path(),
        shape(output_width, 1),
    );
    let child_roi = spacing + 1;
    let full_roi = (output_width - 1) * spacing + 1;
    let controls = execution_controls(memory, output_width, 1);
    let diagnostics = diagnostic_allowance(
        geometry.clone(),
        image.path(),
        dem.path(),
        output_width,
        1,
        shape(1, 1),
    );
    let cap = memory.known_peak_bytes.max(
        controls
            + diagnostics
            + native_wave_bound(&geometry, tile, child_roi, output_width, child_roi),
    );
    assert!(controls + native_wave_bound(&geometry, tile, full_roi, output_width, full_roi) > cap);
    let options =
        OrthorectifyFileOptions::host_native(shape(output_width, 1), shape(1, 1), cap).unwrap();
    let plan = OrthorectifyFilePlan::open(geometry, image.path(), dem.path(), options).unwrap();
    output.fill(255);
    status.fill(PixelStatus::SensorFailure);
    let mut validity = [0xf0];
    let receipt = plan
        .execute_host(
            output_view(&mut output, output_width, 1),
            Some(&mut validity),
            &mut status,
            None,
        )
        .unwrap();
    let expected = (0..output_width)
        .map(|column| ((column * spacing * 7 + 3) % 256) as u8)
        .collect::<Vec<_>>();
    assert_eq!(output, expected);
    assert_eq!(status, [PixelStatus::Valid; 4]);
    assert_eq!(validity, [0xff]);
    assert_eq!(receipt.completed_pixels, output_width as u64);
    assert_eq!(
        receipt.controller_creation,
        Some(plan.memory_info().unwrap())
    );
    assert!(receipt.peak_live_bytes >= memory.known_peak_bytes);
    assert_retained_overlap(&receipt, controls);
    assert_eq!(receipt.planning_probes.len(), 1);
    let probe = &receipt.planning_probes[0];
    assert!(probe.required_bytes.peak_live_bytes > receipt.budget_bytes);
    assert!(probe.admitted_bytes_before_image.peak_live_bytes <= receipt.budget_bytes);
    assert_eq!(probe.image_window.unwrap().width, full_roi);
    assert_eq!(receipt.tiles.len(), 2);
    assert!(receipt.peak_live_bytes <= receipt.budget_bytes);
    assert!(receipt.tiles.iter().all(|tile| !tile
        .image_read
        .as_ref()
        .unwrap()
        .exact_window_is_full_image));
}

#[test]
fn cancellation_and_unsupported_device_policy_fail_without_output_mutation_or_fallback() {
    let (width, height) = (2, 2);
    let image = TempFile::write("image-cancel", &image_tiff(width, height));
    let dem = TempFile::write("dem-cancel", &dem_f32_tiff(width, height));
    let mut options = OrthorectifyFileOptions::host_native(
        shape(1, 1),
        shape(1, 1),
        FileWarpOptions::default().memory_budget_bytes,
    )
    .unwrap();
    let plan = OrthorectifyFilePlan::open(
        ortho_plan(width, height, TerrainDataType::F32),
        image.path(),
        dem.path(),
        options.clone(),
    )
    .unwrap();
    let cancellation = OrthorectifyCancellation::new();
    cancellation.cancel();
    let mut output = vec![77u8; width * height];
    let mut status = vec![PixelStatus::SensorFailure; width * height];
    let receipt = plan
        .execute_host(
            output_view(&mut output, width, height),
            None,
            &mut status,
            Some(&cancellation),
        )
        .unwrap();
    assert_eq!(receipt.completion, OrthorectifyFileCompletion::Cancelled);
    assert!(receipt.tiles.is_empty());
    assert_eq!(output, [77; 4]);

    options.backends = OrthorectifyBackendPolicy {
        dem_decoder: FileDecoderBackend::NativeTiff,
        image_decoder: FileDecoderBackend::NvTiff,
        geometry: OrthorectifyComputeBackend::Host,
        sampler: OrthorectifyComputeBackend::Host,
    };
    assert!(!options.backends.supports_host_execution());
    assert!(options.backends.host_unsupported_reason().is_some());
    let plan = OrthorectifyFilePlan::open(
        ortho_plan(width, height, TerrainDataType::F32),
        image.path(),
        dem.path(),
        options,
    )
    .unwrap();
    let error = plan
        .execute_host(
            output_view(&mut output, width, height),
            None,
            &mut status,
            None,
        )
        .unwrap_err();
    assert!(matches!(error.error, cugeo_raster::Error::Unsupported(_)));
    assert_eq!(error.receipt.completion, OrthorectifyFileCompletion::Failed);
    assert!(error.receipt.tiles.is_empty());
    assert_eq!(error.receipt.fallback, None);
    assert_eq!(output, [77; 4]);

    let mut options = OrthorectifyFileOptions::host_native(
        shape(1, 1),
        shape(1, 1),
        FileWarpOptions::default().memory_budget_bytes,
    )
    .unwrap();
    options.allocator = OrthorectifyAllocatorPolicy::CallerOwnedDevice;
    let plan = OrthorectifyFilePlan::open(
        ortho_plan(width, height, TerrainDataType::F32),
        image.path(),
        dem.path(),
        options,
    )
    .unwrap();
    let error = plan
        .execute_host(
            output_view(&mut output, width, height),
            None,
            &mut status,
            None,
        )
        .unwrap_err();
    assert!(matches!(error.error, cugeo_raster::Error::Unsupported(_)));
    assert_eq!(output, [77; 4]);

    let mut options = OrthorectifyFileOptions::host_native(
        shape(1, 1),
        shape(1, 1),
        FileWarpOptions::default().memory_budget_bytes,
    )
    .unwrap();
    options.backends = OrthorectifyBackendPolicy {
        dem_decoder: FileDecoderBackend::NativeTiff,
        image_decoder: FileDecoderBackend::NvImageCodec,
        geometry: OrthorectifyComputeBackend::Cuda,
        sampler: OrthorectifyComputeBackend::Cuda,
    };
    options.allocator = OrthorectifyAllocatorPolicy::CallerOwnedDevice;
    let plan = OrthorectifyFilePlan::open(
        ortho_plan(width, height, TerrainDataType::F32),
        image.path(),
        dem.path(),
        options.clone(),
    )
    .unwrap();
    assert!(plan
        .cuda_unsupported_reason()
        .unwrap()
        .contains("no reusable prepared decoder"));
    options.backends.image_decoder = FileDecoderBackend::NvTiff;
    options.allocator = OrthorectifyAllocatorPolicy::RmmDevice;
    let plan = OrthorectifyFilePlan::open(
        ortho_plan(width, height, TerrainDataType::F32),
        image.path(),
        dem.path(),
        options,
    )
    .unwrap();
    assert!(plan
        .cuda_unsupported_reason()
        .unwrap()
        .contains("RMM device arena ownership is not compiled"));
}

#[test]
fn uint16_and_float32_imagery_retain_native_bits_across_byte_orders() {
    let width = 4;
    let dem = TempFile::write("dem-image-types", &dem_f32_tiff(width, 1));
    for endian in [TestEndian::Little, TestEndian::Big] {
        let u16_expected = [0, 1, 0x1234, u16::MAX];
        let u16_bytes = image_u16_tiff(endian, &u16_expected);
        let u16_image = TempFile::write(&format!("image-u16-{}", endian.label()), &u16_bytes);
        let options = OrthorectifyFileOptions::host_native(
            shape(width, 1),
            shape(1, 1),
            FileWarpOptions::default().memory_budget_bytes,
        )
        .unwrap();
        let plan = OrthorectifyFilePlan::open(
            ortho_plan_with_image_dtype(width, 1, TerrainDataType::F32, DataType::U16),
            u16_image.path(),
            dem.path(),
            options,
        )
        .unwrap();
        let mut u16_output = [777u16; 4];
        let mut status = [PixelStatus::SensorFailure; 4];
        let receipt = plan
            .execute_host(output_view_u16(&mut u16_output), None, &mut status, None)
            .unwrap();
        assert_eq!(u16_output, u16_expected);
        let image_read = receipt.tiles[0].image_read.as_ref().unwrap();
        assert_eq!(image_read.sample_type, NativeSampleType::U16);
        assert_eq!(image_read.source_byte_order, endian.label());

        let f32_expected = [0.0, -0.0, 1.25, -123.5];
        let f32_bytes = image_f32_tiff(endian, &f32_expected);
        let f32_image = TempFile::write(&format!("image-f32-{}", endian.label()), &f32_bytes);
        let options = OrthorectifyFileOptions::host_native(
            shape(width, 1),
            shape(1, 1),
            FileWarpOptions::default().memory_budget_bytes,
        )
        .unwrap();
        let plan = OrthorectifyFilePlan::open(
            ortho_plan_with_image_dtype(width, 1, TerrainDataType::F32, DataType::F32),
            f32_image.path(),
            dem.path(),
            options,
        )
        .unwrap();
        let mut f32_output = [777.0f32; 4];
        let mut status = [PixelStatus::SensorFailure; 4];
        let receipt = plan
            .execute_host(output_view_f32(&mut f32_output), None, &mut status, None)
            .unwrap();
        assert_eq!(f32_output.map(f32::to_bits), f32_expected.map(f32::to_bits));
        let image_read = receipt.tiles[0].image_read.as_ref().unwrap();
        assert_eq!(image_read.sample_type, NativeSampleType::F32);
        assert_eq!(image_read.source_byte_order, endian.label());
        let same_endian = (endian.label() == "little" && cfg!(target_endian = "little"))
            || (endian.label() == "big" && cfg!(target_endian = "big"));
        assert_eq!(image_read.temporary_bytes, if same_endian { 0 } else { 16 });
        assert_eq!(
            image_read.conversion,
            if same_endian {
                "none"
            } else {
                "lossless scalar byte-order normalization to host order"
            }
        );
    }
}

#[test]
fn every_dem_dtype_and_byte_order_flows_through_terrain_scale_offset() {
    let output_width = 4;
    let image_width = 8;
    let image = TempFile::write("image-dem-native", &image_tiff(image_width, 1));
    let raw_heights = [-4, -2, 0, 2];
    let cases = [
        (TerrainDataType::I16, NativeSampleType::I16),
        (TerrainDataType::I32, NativeSampleType::I32),
        (TerrainDataType::F32, NativeSampleType::F32),
        (TerrainDataType::F64, NativeSampleType::F64),
    ];
    for (dtype, sample_type) in cases {
        for endian in [TestEndian::Little, TestEndian::Big] {
            let bytes = typed_dem_tiff(dtype, endian, &raw_heights);
            let label = format!("dem-{dtype:?}-{}", endian.label());
            let dem = TempFile::write(&label, &bytes);
            let options = OrthorectifyFileOptions::host_native(
                shape(2, 1),
                shape(1, 1),
                FileWarpOptions::default().memory_budget_bytes,
            )
            .unwrap();
            let plan = OrthorectifyFilePlan::open(
                height_sensitive_plan(image_width, output_width, dtype),
                image.path(),
                dem.path(),
                options,
            )
            .unwrap();
            let mut output = vec![255u8; output_width];
            let mut status = vec![PixelStatus::SensorFailure; output_width];
            let receipt = plan
                .execute_host(
                    output_view(&mut output, output_width, 1),
                    None,
                    &mut status,
                    None,
                )
                .unwrap();

            // TerrainView alone applies raw * 0.5 + 2.0, producing heights
            // [0, 1, 2, 3]. The height-sensitive RPC therefore samples image
            // columns [0, 2, 4, 6].
            assert_eq!(output, [3, 17, 31, 45], "{dtype:?} {endian:?}");
            assert_eq!(status, [PixelStatus::Valid; 4]);
            assert_eq!(receipt.completion, OrthorectifyFileCompletion::Complete);
            assert_eq!(receipt.tiles.len(), 2);
            for tile in &receipt.tiles {
                let dem_read = tile.dem_read.as_ref().unwrap();
                assert_eq!(dem_read.sample_type, sample_type);
                assert_eq!(dem_read.source_byte_order, endian.label());
                assert_eq!(dem_read.decoded_byte_order, "host-native");
                assert_eq!(
                    dem_read.decoded_layout,
                    "packed-interleaved-positive-stride"
                );
                assert_eq!(dem_read.decoded_bytes, 2 * sample_type.size());
                assert_eq!(dem_read.temporary_bytes, 2 * sample_type.size());
                assert!(dem_read.conversion.contains(
                    "terrain scale/offset and native-to-binary64 conversion occur only in TerrainView"
                ));
                let same_endian = (endian.label() == "little" && cfg!(target_endian = "little"))
                    || (endian.label() == "big" && cfg!(target_endian = "big"));
                if same_endian {
                    assert!(dem_read.conversion.starts_with("none;"));
                } else {
                    assert!(dem_read
                        .conversion
                        .starts_with("lossless scalar byte-order normalization"));
                }
            }
        }
    }
}

#[test]
fn both_internal_source_catalogs_are_admitted_before_controller_construction() {
    use crate::fixtures::row_strips;
    let (width, height) = (2, 256);
    let image = TempFile::write(
        "image-row-catalog",
        &row_strips(image_tiff(width, height), width, height, 1),
    );
    let dem = TempFile::write(
        "dem-row-catalog",
        &row_strips(dem_f32_tiff(width, height), width, height, 4),
    );
    let budget = FileWarpOptions::default().memory_budget_bytes;
    let image_source =
        cugeo_raster::RasterSource::open_with_memory_budget(image.path(), budget, 0).unwrap();
    let dem_source =
        cugeo_raster::RasterSource::open_with_memory_budget(dem.path(), budget, 0).unwrap();
    let image_memory = image_source.source_memory_info().unwrap().unwrap();
    let dem_memory = dem_source.source_memory_info().unwrap().unwrap();
    // Each catalog retains two height-element LONG strip tables.
    assert!(image_memory.retained_bytes >= 2 * height * std::mem::size_of::<u32>());
    assert!(dem_memory.retained_bytes >= 2 * height * std::mem::size_of::<u32>());
    let cap = image_memory
        .known_peak_bytes
        .max(dem_memory.known_peak_bytes);
    assert!(image_memory.retained_bytes + dem_memory.retained_bytes > cap);
    let geometry = ortho_plan(width, height, TerrainDataType::F32);
    let options =
        OrthorectifyFileOptions::host_native(shape(width, height), shape(1, 1), cap).unwrap();
    assert!(matches!(
        OrthorectifyFilePlan::open(geometry.clone(), image.path(), dem.path(), options),
        Err(cugeo_raster::Error::ResourceLimit(_))
    ));
    let plan = OrthorectifyFilePlan::open(
        geometry,
        image.path(),
        dem.path(),
        OrthorectifyFileOptions::host_native(shape(width, height), shape(1, 1), budget).unwrap(),
    )
    .unwrap();
    let [image_facts, dem_facts] = plan.source_memory_info().unwrap();
    let catalogs_cap = image_memory.retained_bytes + dem_memory.known_peak_bytes;
    assert!(catalogs_cap >= plan.memory_info().unwrap().known_peak_bytes);
    assert!(catalogs_cap < dem_facts.known_peak_bytes);
    assert!(matches!(
        OrthorectifyFilePlan::open(
            ortho_plan(width, height, TerrainDataType::F32),
            image.path(),
            dem.path(),
            OrthorectifyFileOptions::host_native(shape(width, height), shape(1, 1), catalogs_cap)
                .unwrap()
        ),
        Err(cugeo_raster::Error::ResourceLimit(_))
    ));
    assert_eq!(dem_facts.retained_input_bytes, image_facts.retained_bytes);
    assert_eq!(
        plan.memory_info().unwrap().retained_input_bytes,
        image_facts.retained_bytes + dem_facts.retained_bytes
    );
    let mut output = vec![197; width * height];
    let mut status = vec![PixelStatus::SensorFailure; width * height];
    let mut validity = vec![0; (width * height).div_ceil(8)];
    let receipt = plan
        .execute_host(
            output_view(&mut output, width, height),
            Some(&mut validity),
            &mut status,
            None,
        )
        .unwrap();
    assert_eq!(
        output,
        (0..width * height)
            .map(|p| ((p * 7 + 3) % 256) as u8)
            .collect::<Vec<_>>()
    );
    assert_eq!(status, vec![PixelStatus::Valid; width * height]);
    assert_eq!(validity, vec![0xff; (width * height).div_ceil(8)]);
    assert_eq!(receipt.source_creation, Some([image_facts, dem_facts]));
    assert_retained_overlap(
        &receipt,
        plan.memory_info().unwrap().retained_bytes
            + image_facts.retained_bytes
            + dem_facts.retained_bytes
            + FileWarpOptions::wave_queue_bytes(width, height).unwrap(),
    );
}

#[test]
fn retained_tile_diagnostics_refuse_before_the_next_output_write_and_retry_cleanly() {
    let width = 64;
    let image = TempFile::write("image-diagnostic-retention", &image_tiff(width, 1));
    let dem = TempFile::write("dem-diagnostic-retention", &dem_f32_tiff(width, 1));
    let geometry = ortho_plan(width, 1, TerrainDataType::F32);
    let open = |cap| {
        OrthorectifyFilePlan::open(
            geometry.clone(),
            image.path(),
            dem.path(),
            OrthorectifyFileOptions::host_native(shape(1, 1), shape(1, 1), cap).unwrap(),
        )
        .unwrap()
    };
    let complete = open(FileWarpOptions::default().memory_budget_bytes);
    let mut output = vec![197; width];
    let mut status = vec![PixelStatus::SensorFailure; width];
    let mut validity = vec![0; width.div_ceil(8)];
    let receipt = complete
        .execute_host(
            output_view(&mut output, width, 1),
            Some(&mut validity),
            &mut status,
            None,
        )
        .unwrap();
    let expected = (0..width)
        .map(|p| ((p * 7 + 3) % 256) as u8)
        .collect::<Vec<_>>();
    assert_eq!(output, expected);
    assert_eq!(status, vec![PixelStatus::Valid; width]);
    assert_eq!(validity, vec![0xff; width.div_ceil(8)]);
    let vector_bytes =
        receipt.tiles.capacity() * std::mem::size_of::<cugeo_raster::OrthorectifyFileTileReceipt>();
    let strings = receipt
        .tiles
        .iter()
        .flat_map(|t| [&t.dem_read, &t.image_read])
        .flatten()
        .map(|r| r.path.capacity() + r.conversion.capacity())
        .sum::<usize>();
    let breakdowns = receipt
        .tiles
        .iter()
        .map(|t| {
            t.bytes.allocations.capacity()
                * std::mem::size_of::<cugeo_raster::AllocationBreakdown>()
                + t.bytes
                    .allocations
                    .iter()
                    .map(|a| a.name.capacity())
                    .sum::<usize>()
        })
        .sum::<usize>();
    assert!(receipt.diagnostics.unwrap().retained_bytes >= vector_bytes + strings + breakdowns);
    let memory = construction_memory(geometry.clone(), image.path(), dem.path(), shape(1, 1));
    let controls = execution_controls(memory, width, 1);
    let wave = native_wave_bound(
        &geometry,
        OrthorectifyTile::new(0, 0, 1, 1).unwrap(),
        1,
        1,
        4,
    );
    let cap = memory
        .known_peak_bytes
        .max(controls + wave + receipt.diagnostics.unwrap().retained_bytes - vector_bytes);
    assert!(cap < receipt.diagnostics.unwrap().retained_bytes);
    let bounded = open(cap);
    output.fill(197);
    status.fill(PixelStatus::SensorFailure);
    validity.fill(0);
    let failure = bounded
        .execute_host(
            output_view(&mut output, width, 1),
            Some(&mut validity),
            &mut status,
            None,
        )
        .unwrap_err();
    assert!(matches!(
        failure.error,
        cugeo_raster::Error::ResourceLimit(_)
    ));
    let completed = failure.receipt.completed_pixels as usize;
    assert!(completed > 0 && completed < width);
    assert_eq!(failure.receipt.tiles.len(), completed);
    for p in 0..width {
        assert_eq!(output[p], if p < completed { expected[p] } else { 197 });
        assert_eq!(
            status[p],
            if p < completed {
                PixelStatus::Valid
            } else {
                PixelStatus::SensorFailure
            }
        );
        assert_eq!(validity[p / 8] & (1 << (p % 8)) != 0, p < completed);
    }
    assert!(failure.receipt.diagnostics.unwrap().known_peak_bytes <= cap);
    let retry = complete
        .execute_host(
            output_view(&mut output, width, 1),
            Some(&mut validity),
            &mut status,
            None,
        )
        .unwrap();
    assert_eq!(output, expected);
    assert_eq!(status, vec![PixelStatus::Valid; width]);
    assert_eq!(validity, vec![0xff; width.div_ceil(8)]);
    assert_eq!(retry.completed_pixels, width as u64);
}
