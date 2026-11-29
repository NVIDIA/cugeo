// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[cfg(feature = "nvtiff")]
use crate::common::cuda_runtime::{check_driver, cuCtxSetCurrent};
use crate::common::cuda_runtime::{DeviceBuffer, PrimaryContext, Stream};
use crate::common::temp_file::TempFile;
use crate::common::tiff_builder::TestEndian;
#[cfg(feature = "nvtiff")]
use crate::common::tiff_builder::{ordered_entry, ordered_u16, ordered_u32};
#[cfg(feature = "nvtiff")]
use crate::fixtures::ortho_plan_with_image_layout;
use crate::fixtures::{
    dem_f32_tiff, image_tiff, image_u16_tiff, ortho_plan, ortho_plan_with_image_dtype,
    output_view_u16, shape,
};
use cugeo_raster::memory::Layout;
use cugeo_raster::ortho_pipeline::{OrthorectifyCudaFileArena, OrthorectifyCudaFileOutput};
use cugeo_raster::ComputeBackend;
use cugeo_raster::{
    ComputeRoute, DataType, FileDecoderBackend, OrthorectifyAllocatorPolicy,
    OrthorectifyBackendPolicy, OrthorectifyComputeBackend, OrthorectifyFileOptions,
    OrthorectifyFilePlan, PixelStatus, TerrainDataType,
};
#[cfg(feature = "nvtiff")]
use cugeo_raster::{OrthorectifyFileCompletion, RasterMut};
#[cfg(feature = "nvtiff")]
use std::path::Path;
#[cfg(feature = "nvtiff")]
use std::process::Command;
#[cfg(feature = "nvtiff")]
use std::ptr;
use std::sync::Arc;

#[cfg(feature = "nvtiff")]
pub(super) fn image_u16_c3_tiff(width: usize, height: usize, values: &[u16]) -> Vec<u8> {
    assert_eq!(values.len(), width * height * 3);
    let endian = TestEndian::Little;
    let entry_count = 13u16;
    let values_offset = 8 + 2 + usize::from(entry_count) * 12 + 4;
    let bits_offset = values_offset;
    let sample_format_offset = bits_offset + 3 * 2;
    let matrix_offset = sample_format_offset + 3 * 2;
    let keys_offset = matrix_offset + 16 * 8;
    let pixel_offset = keys_offset + 8 * 2;
    let pixel_bytes = values.len() * 2;
    let entries = [
        ordered_u32(endian, 256, width as u32),
        ordered_u32(endian, 257, height as u32),
        ordered_entry(endian, 258, 3, 3, endian.u32(bits_offset as u32)),
        ordered_u16(endian, 259, 1),
        ordered_u16(endian, 262, 2),
        ordered_u32(endian, 273, pixel_offset as u32),
        ordered_u16(endian, 277, 3),
        ordered_u32(endian, 278, height as u32),
        ordered_u32(endian, 279, pixel_bytes as u32),
        ordered_u16(endian, 284, 1),
        ordered_entry(endian, 339, 3, 3, endian.u32(sample_format_offset as u32)),
        ordered_entry(endian, 34264, 12, 16, endian.u32(matrix_offset as u32)),
        ordered_entry(endian, 34735, 3, 8, endian.u32(keys_offset as u32)),
    ];
    let mut bytes = Vec::new();
    bytes.extend(b"II");
    bytes.extend(endian.u16(42));
    bytes.extend(endian.u32(8));
    bytes.extend(endian.u16(entry_count));
    for entry in entries {
        bytes.extend(entry);
    }
    bytes.extend(endian.u32(0));
    for value in [16u16; 3] {
        bytes.extend(endian.u16(value));
    }
    for value in [1u16; 3] {
        bytes.extend(endian.u16(value));
    }
    let mut matrix = [0.0f64; 16];
    matrix[0] = 1.0;
    matrix[5] = 1.0;
    matrix[10] = 1.0;
    matrix[15] = 1.0;
    for value in matrix {
        bytes.extend(endian.f64(value));
    }
    for value in [1u16, 1, 0, 1, 2048, 0, 1, 4326] {
        bytes.extend(endian.u16(value));
    }
    for value in values {
        bytes.extend(endian.u16(*value));
    }
    bytes
}

#[cfg(feature = "nvtiff")]
pub(super) fn gdal_u16_c3_oracle(path: &Path, width: usize, height: usize) -> Vec<u16> {
    let output = path.with_extension("gdal-oracle.bin");
    let status = Command::new("gdal_translate")
        .args([
            "-q",
            "-of",
            "ENVI",
            "-ot",
            "UInt16",
            "-co",
            "INTERLEAVE=BIP",
        ])
        .arg(path)
        .arg(&output)
        .status()
        .expect("launch external GDAL oracle");
    assert!(status.success(), "external GDAL oracle failed");
    let bytes = std::fs::read(&output).expect("read external GDAL BIP oracle");
    assert_eq!(bytes.len(), width * height * 3 * 2);
    let values = bytes
        .chunks_exact(2)
        .map(|sample| u16::from_le_bytes([sample[0], sample[1]]))
        .collect();
    let _ = std::fs::remove_file(&output);
    let _ = std::fs::remove_file(output.with_extension("hdr"));
    let _ = std::fs::remove_file(output.with_extension("bin.aux.xml"));
    values
}

#[cfg(feature = "nvtiff")]
fn output_view_u16_c3(values: &mut [u16], width: usize, height: usize) -> RasterMut<'_> {
    assert_eq!(values.len(), width * height * 3);
    unsafe {
        RasterMut::from_raw(
            values.as_mut_ptr().cast(),
            std::mem::size_of_val(values),
            width,
            height,
            3,
            width * 3 * 2,
            3 * 2,
            2,
            DataType::U16,
        )
        .unwrap()
    }
}

#[test]
fn caller_owned_cuda_descriptors_reject_bad_extents_and_overflow_without_runtime_calls() {
    let arena = unsafe {
        OrthorectifyCudaFileArena::from_raw(
            0x1000usize as *mut std::ffi::c_void,
            0x100,
            0x2000usize as *mut std::ffi::c_void,
            0x200,
            0x3000usize as *mut std::ffi::c_void,
            0x300,
            0x4000usize as *mut u8,
            0x100,
            std::ptr::null_mut(),
            0,
        )
    };
    assert!(arena.is_ok());

    let overflow = unsafe {
        OrthorectifyCudaFileArena::from_raw(
            (usize::MAX - 0x7f) as *mut std::ffi::c_void,
            0x100,
            0x2000usize as *mut std::ffi::c_void,
            0x200,
            0x3000usize as *mut std::ffi::c_void,
            0x300,
            0x4000usize as *mut u8,
            0x100,
            std::ptr::null_mut(),
            0,
        )
    };
    let overflow = match overflow {
        Ok(_) => panic!("overflowing caller-owned CUDA address range was accepted"),
        Err(error) => error,
    };
    assert!(matches!(overflow, cugeo_raster::Error::Buffer(_)));

    let output = unsafe {
        OrthorectifyCudaFileOutput::from_raw(
            0x5000usize as *mut std::ffi::c_void,
            24,
            2,
            2,
            3,
            12,
            6,
            2,
            DataType::U16,
        )
    };
    assert!(output.is_ok());
    let undersized = unsafe {
        OrthorectifyCudaFileOutput::from_raw(
            0x5000usize as *mut std::ffi::c_void,
            23,
            2,
            2,
            3,
            12,
            6,
            2,
            DataType::U16,
        )
    };
    assert!(undersized.is_err());
}

#[test]
#[ignore = "requires an NVIDIA GPU"]
fn prepared_native_staged_cuda_file_executor_matches_u16_c1_host_oracle() {
    let width = 4;
    let image_values = [10u16, 20, 30, 40];
    let image = TempFile::write(
        "image-cuda-native-runtime-u16-c1",
        &image_u16_tiff(TestEndian::Little, &image_values),
    );
    let dem = TempFile::write("dem-cuda-native-runtime-u16-c1", &dem_f32_tiff(width, 1));
    let core = ortho_plan_with_image_dtype(width, 1, TerrainDataType::F32, DataType::U16);
    let mut host = [u16::MAX; 4];
    let mut host_status = [PixelStatus::SensorFailure; 4];
    OrthorectifyFilePlan::open(
        Arc::clone(&core),
        image.path(),
        dem.path(),
        OrthorectifyFileOptions::host_native(shape(2, 1), shape(1, 1), 1 << 20).unwrap(),
    )
    .unwrap()
    .execute_host(output_view_u16(&mut host), None, &mut host_status, None)
    .unwrap();
    assert_eq!(host, image_values);

    let mut options =
        OrthorectifyFileOptions::host_native(shape(2, 1), shape(1, 1), 1 << 20).unwrap();
    options.backends = OrthorectifyBackendPolicy {
        dem_decoder: FileDecoderBackend::NativeTiff,
        image_decoder: FileDecoderBackend::NativeTiff,
        geometry: OrthorectifyComputeBackend::Cuda,
        sampler: OrthorectifyComputeBackend::Cuda,
    };
    options.allocator = OrthorectifyAllocatorPolicy::CallerOwnedDevice;
    let plan =
        Arc::new(OrthorectifyFilePlan::open(core, image.path(), dem.path(), options).unwrap());
    let context = PrimaryContext::retain(0);
    let stream = Stream::non_blocking();
    let mut executor = plan
        .prepare_cuda_file(context.raw(), stream.raw(), 2)
        .unwrap();
    let terrain = DeviceBuffer::new(width * 4);
    let scratch = DeviceBuffer::new(64 << 10);
    let source = DeviceBuffer::new(width * 2);
    let tile_status = DeviceBuffer::new(2);
    let tile_validity = DeviceBuffer::new(1);
    tile_validity.copy_from(&[0u8]);
    let output = DeviceBuffer::new(width * 2);
    output.copy_from(&[0xa5u8; 8]);
    let mut arena = unsafe {
        OrthorectifyCudaFileArena::from_raw(
            terrain.pointer,
            terrain.bytes,
            scratch.pointer,
            scratch.bytes,
            source.pointer,
            source.bytes,
            tile_status.pointer.cast(),
            tile_status.bytes,
            tile_validity.pointer.cast(),
            tile_validity.bytes,
        )
    }
    .unwrap()
    .with_image_strides(4, 2, 10)
    .unwrap();
    let destination = unsafe {
        OrthorectifyCudaFileOutput::from_raw(
            output.pointer,
            output.bytes,
            width,
            1,
            1,
            width * 2,
            2,
            2,
            DataType::U16,
        )
    }
    .unwrap();
    let mut status = [PixelStatus::SensorFailure; 4];
    let mut validity = [0u8; 1];
    let receipt = executor
        .execute_detailed(
            destination,
            Some(&mut validity),
            &mut status,
            None,
            &mut arena,
        )
        .unwrap();
    let mut actual = [0u16; 4];
    output.copy_to(&mut actual);
    assert_eq!(actual, host);
    assert_eq!(status, host_status);
    assert_eq!(validity[0] & 0x0f, 0x0f);
    assert_eq!(receipt.prepare.image_decoder, "native-tiff-host-staged");
    assert_eq!(receipt.prepare.decoder_internal_bytes, Some(0));
    assert_eq!(receipt.host_to_device_bytes, width * 4 + width * 2);
    assert_eq!(receipt.fallback, None);
    assert_eq!(receipt.tiles.len(), 2);
    let creation = receipt.controller_creation.unwrap();
    let sources = receipt.source_creation.unwrap();
    assert_eq!(sources, plan.source_memory_info().unwrap());
    assert!(receipt.diagnostics.unwrap().retained_bytes != 0);
    let controls = creation.retained_bytes
        + sources
            .iter()
            .map(|info| info.retained_bytes)
            .sum::<usize>()
        + cugeo_raster::FileWarpOptions::wave_queue_bytes(width, 1).unwrap();
    // docs/api-contract.md: returned diagnostics and both internally opened
    // sources overlap controller, queue and active tile storage.
    assert!(
        receipt.peak_live_bytes
            >= controls
                + receipt
                    .tiles
                    .iter()
                    .map(|tile| tile.bytes.peak_live_bytes + tile.diagnostic_retained_bytes)
                    .max()
                    .unwrap()
    );
    for tile in &receipt.tiles {
        let image_read = tile.image_read.as_ref().unwrap();
        assert_eq!(image_read.decoder, "native-tiff-uncompressed");
        assert_eq!(image_read.decoded_residency, "host");
        assert_eq!(image_read.host_to_device_bytes, 2 * 2);
        assert_eq!(tile.decoded_image_strides, Some([4, 2, 10]));
        assert_eq!(
            tile.sampler_compute.source_layout,
            Some(Layout::SingleBandPacked)
        );
        assert_eq!(tile.sampler_compute.route, ComputeRoute::Generic);
        assert_eq!(tile.sampler_compute.backend, ComputeBackend::CudaGeneric);
        assert_eq!(tile.fallback, None);
        assert_eq!(
            tile.synchronization,
            "geometry-result-stream-sync; native-image-read-and-h2d; final-sample-and-auxiliary-stream-sync"
        );
    }
}

#[cfg(feature = "nvtiff")]
#[test]
#[ignore = "requires an NVIDIA GPU and the nvTIFF runtime"]
fn prepared_cuda_file_executor_matches_host_for_exact_u16_c3_rois() {
    let (width, height) = (4, 2);
    let image_values = (0..width * height * 3)
        .map(|value| 1000 + value as u16 * 17)
        .collect::<Vec<_>>();
    let image = TempFile::write(
        "image-cuda-u16-c3",
        &image_u16_c3_tiff(width, height, &image_values),
    );
    let dem = TempFile::write("dem-cuda-f32", &dem_f32_tiff(width, height));
    let core = ortho_plan_with_image_layout(width, height, TerrainDataType::F32, DataType::U16, 3);

    let host_options =
        OrthorectifyFileOptions::host_native(shape(2, 1), shape(1, 1), 2 << 20).unwrap();
    let host_plan =
        OrthorectifyFilePlan::open(Arc::clone(&core), image.path(), dem.path(), host_options)
            .unwrap();
    let gdal_expected = gdal_u16_c3_oracle(image.path(), width, height);
    assert_eq!(gdal_expected, image_values);
    let mut expected = vec![u16::MAX; image_values.len()];
    let mut host_status = vec![PixelStatus::SensorFailure; width * height];
    host_plan
        .execute_host(
            output_view_u16_c3(&mut expected, width, height),
            None,
            &mut host_status,
            None,
        )
        .unwrap();
    assert_eq!(expected, image_values);
    assert_eq!(expected, gdal_expected);
    assert_eq!(host_status, vec![PixelStatus::Valid; width * height]);

    let mut device_options =
        OrthorectifyFileOptions::host_native(shape(2, 2), shape(1, 1), 2 << 20).unwrap();
    device_options.backends = OrthorectifyBackendPolicy {
        dem_decoder: FileDecoderBackend::NativeTiff,
        image_decoder: FileDecoderBackend::NvTiff,
        geometry: OrthorectifyComputeBackend::Cuda,
        sampler: OrthorectifyComputeBackend::Cuda,
    };
    device_options.allocator = OrthorectifyAllocatorPolicy::CallerOwnedDevice;
    let device_plan = Arc::new(
        OrthorectifyFilePlan::open(core, image.path(), dem.path(), device_options).unwrap(),
    );
    assert_eq!(device_plan.cuda_unsupported_reason(), None);

    let context = PrimaryContext::retain(0);
    let stream = Stream::non_blocking();
    let mut executor = device_plan
        .prepare_cuda_file(context.raw(), stream.raw(), 4)
        .unwrap();
    assert_eq!(executor.prepare_receipt().stream, stream.raw());
    assert_eq!(executor.prepare_receipt().maximum_pixels, 4);

    let terrain = DeviceBuffer::new(width * height * 4);
    let scratch = DeviceBuffer::new(64 << 10);
    let source_row_stride = 32;
    let source = DeviceBuffer::new(source_row_stride * height);
    source.copy_from(&vec![0xcdu8; source.bytes]);
    let tile_status = DeviceBuffer::new(width * height);
    let tile_validity = DeviceBuffer::new((width * height).div_ceil(8));
    let output_row_stride = 64;
    let output_bytes = (height - 1) * output_row_stride + (width - 1) * 6 + 4 + 2;
    let output = DeviceBuffer::new(output_bytes);
    output.copy_from(&vec![0xa5u8; output_bytes]);
    let mut arena = unsafe {
        OrthorectifyCudaFileArena::from_raw(
            terrain.pointer,
            terrain.bytes,
            scratch.pointer,
            scratch.bytes,
            source.pointer,
            source.bytes,
            tile_status.pointer.cast(),
            tile_status.bytes,
            tile_validity.pointer.cast(),
            tile_validity.bytes,
        )
    }
    .unwrap()
    .with_image_strides(source_row_stride, 3 * 2, 2)
    .unwrap();
    assert_eq!(arena.image_strides(), Some([source_row_stride, 6, 2]));
    let device_output = unsafe {
        OrthorectifyCudaFileOutput::from_raw(
            output.pointer,
            output.bytes,
            width,
            height,
            3,
            output_row_stride,
            3 * 2,
            2,
            DataType::U16,
        )
    }
    .unwrap();
    let mut status = vec![PixelStatus::SensorFailure; width * height];
    let mut validity = vec![0u8; (width * height).div_ceil(8)];
    let receipt = executor
        .execute_detailed(
            device_output,
            Some(&mut validity),
            &mut status,
            None,
            &mut arena,
        )
        .unwrap();
    let mut output_storage = vec![0u8; output_bytes];
    output.copy_to(&mut output_storage);
    let actual = (0..height)
        .flat_map(|row| {
            let storage = &output_storage;
            (0..width).flat_map(move |column| {
                (0..3).map(move |band| {
                    let offset = row * output_row_stride + column * 6 + band * 2;
                    u16::from_ne_bytes([storage[offset], storage[offset + 1]])
                })
            })
        })
        .collect::<Vec<_>>();
    let mut source_storage = vec![0u8; source.bytes];
    source.copy_to(&mut source_storage);

    assert_eq!(actual, expected);
    assert!(output_storage[width * 3 * 2..output_row_stride]
        .iter()
        .all(|byte| *byte == 0xa5));
    assert!(source_storage[2 * 3 * 2..source_row_stride]
        .iter()
        .all(|byte| *byte == 0xcd));
    assert!(source_storage[source_row_stride + 2 * 3 * 2..]
        .iter()
        .all(|byte| *byte == 0xcd));
    assert_eq!(status, host_status);
    assert_eq!(validity, vec![0xff]);
    assert_eq!(receipt.completion, OrthorectifyFileCompletion::Complete);
    assert_eq!(receipt.completed_pixels, (width * height) as u64);
    assert_eq!(receipt.tiles.len(), 2);
    assert!(receipt.peak_live_bytes <= receipt.budget_bytes);
    let creation = receipt.controller_creation.unwrap();
    let sources = receipt.source_creation.unwrap();
    assert_eq!(sources, device_plan.source_memory_info().unwrap());
    assert!(receipt.diagnostics.unwrap().retained_bytes != 0);
    let controls = creation.retained_bytes
        + sources
            .iter()
            .map(|info| info.retained_bytes)
            .sum::<usize>()
        + cugeo_raster::FileWarpOptions::wave_queue_bytes(width, height).unwrap();
    // docs/api-contract.md: the same requested-storage cap includes retained
    // source metadata and records while subsequent device tiles execute.
    assert!(
        receipt.peak_live_bytes
            >= controls
                + receipt
                    .tiles
                    .iter()
                    .map(|tile| tile.bytes.peak_live_bytes + tile.diagnostic_retained_bytes)
                    .max()
                    .unwrap()
    );
    assert!(receipt.host_to_device_bytes > 0);
    assert!(receipt.device_to_host_bytes > 0);
    assert_eq!(receipt.fallback, None);
    assert_eq!(receipt.sampler_layout_conversion_bytes, 0);
    assert_eq!(receipt.sampler_copy_bytes, 0);
    assert_eq!(receipt.sampler_device_to_device_transfer_bytes, 0);
    assert_eq!(receipt.prepare.image_decoder, "prepared-nvtiff");
    assert_eq!(receipt.prepare.decoder_internal_bytes, None);
    for tile in &receipt.tiles {
        assert_eq!(tile.fallback, None);
        assert_eq!(
            tile.synchronization,
            "geometry-result-stream-sync; final-sample-and-auxiliary-stream-sync"
        );
        let image_read = tile.image_read.as_ref().unwrap();
        assert_eq!(image_read.decoder, "prepared-nvtiff-roi");
        assert_eq!(image_read.decoded_residency, "device");
        assert_eq!(image_read.decoder_internal_bytes, None);
        assert_eq!(image_read.decoded_layout, "pitched-bip");
        assert_eq!(tile.decoded_image_strides, Some([source_row_stride, 6, 2]));
        assert!(!image_read.exact_window_is_full_image);
        assert_eq!(tile.sampler_compute.source_layout, Some(Layout::PitchedBip));
        assert_eq!(tile.sampler_compute.destination_layout, Layout::PitchedBip);
        assert_eq!(tile.sampler_compute.route, ComputeRoute::Bip);
        assert_eq!(
            tile.sampler_compute.backend,
            ComputeBackend::CudaBipSpecialized
        );
        assert_eq!(tile.sampler_compute.layout_conversion_bytes, 0);
        assert_eq!(tile.sampler_compute.copy_bytes, 0);
        assert_eq!(tile.sampler_compute.device_to_device_transfer_bytes, 0);
        assert_eq!(tile.sampler_compute.allocation_count, 0);
        assert_eq!(tile.sampler_compute.allocated_bytes, 0);
        assert_eq!(tile.sampler_compute.logical_bytes, 2 * 2 * 3 * 2);
        assert_eq!(tile.sampler_compute.output_bytes, 2 * 2 * 3 * 2);
        assert_eq!(
            tile.sampler_compute.device_to_host_transfer_bytes,
            cugeo_raster::OrthorectifyCudaExecution::result_transfer_bytes()
        );
        assert_eq!(
            tile.bytes
                .allocations
                .iter()
                .find(|allocation| allocation.name == "device_image_roi")
                .unwrap()
                .payload_bytes,
            source_row_stride + 2 * 3 * 2
        );
        assert_eq!(
            tile.bytes
                .allocations
                .iter()
                .find(|allocation| allocation.name == "caller_device_output_tile")
                .unwrap()
                .payload_bytes,
            76
        );
        assert_eq!(tile.device_to_host_bytes, 152 + 64 + 4 + 1);
    }

    let status_before_context_error = status.clone();
    check_driver(
        unsafe { cuCtxSetCurrent(ptr::null_mut()) },
        "clear context before prepared file execution",
    );
    let device_output = unsafe {
        OrthorectifyCudaFileOutput::from_raw(
            output.pointer,
            output.bytes,
            width,
            height,
            3,
            output_row_stride,
            3 * 2,
            2,
            DataType::U16,
        )
    }
    .unwrap();
    let error = executor
        .execute_detailed(device_output, None, &mut status, None, &mut arena)
        .unwrap_err();
    assert_eq!(error.receipt.completed_pixels, 0);
    assert_eq!(error.receipt.fallback, None);
    assert_eq!(status, status_before_context_error);
    context.make_current();

    output.copy_from(&vec![0x5au8; output_bytes]);
    arena = unsafe {
        OrthorectifyCudaFileArena::from_raw(
            terrain.pointer,
            terrain.bytes,
            scratch.pointer,
            scratch.bytes,
            source.pointer,
            source.bytes,
            tile_status.pointer.cast(),
            tile_status.bytes,
            tile_validity.pointer.cast(),
            tile_validity.bytes,
        )
    }
    .unwrap()
    .with_image_strides(12, 2, 4)
    .unwrap();
    let device_output = unsafe {
        OrthorectifyCudaFileOutput::from_raw(
            output.pointer,
            output.bytes,
            width,
            height,
            3,
            output_row_stride,
            3 * 2,
            2,
            DataType::U16,
        )
    }
    .unwrap();
    let error = executor
        .execute_detailed(device_output, None, &mut status, None, &mut arena)
        .unwrap_err();
    assert!(matches!(error.error, cugeo_raster::Error::Unsupported(_)));
    assert!(error
        .error
        .to_string()
        .contains("classified tightly-packed-bil"));
    assert_eq!(error.receipt.completed_pixels, 0);
    assert!(error.receipt.tiles.is_empty());
    assert_eq!(error.receipt.fallback, None);
    let mut rejected_output = vec![0u8; output_bytes];
    output.copy_to(&mut rejected_output);
    assert!(rejected_output.iter().all(|byte| *byte == 0x5a));
}

#[test]
fn native_staged_cuda_policy_accepts_only_uncompressed_u16_c1() {
    let width = 4;
    let image = TempFile::write(
        "image-cuda-native-u16-c1",
        &image_u16_tiff(TestEndian::Little, &[10, 20, 30, 40]),
    );
    let dem = TempFile::write("dem-cuda-native-u16-c1", &dem_f32_tiff(width, 1));
    let mut options =
        OrthorectifyFileOptions::host_native(shape(width, 1), shape(1, 1), 1 << 20).unwrap();
    options.backends = OrthorectifyBackendPolicy {
        dem_decoder: FileDecoderBackend::NativeTiff,
        image_decoder: FileDecoderBackend::NativeTiff,
        geometry: OrthorectifyComputeBackend::Cuda,
        sampler: OrthorectifyComputeBackend::Cuda,
    };
    options.allocator = OrthorectifyAllocatorPolicy::CallerOwnedDevice;
    let plan = OrthorectifyFilePlan::open(
        ortho_plan_with_image_dtype(width, 1, TerrainDataType::F32, DataType::U16),
        image.path(),
        dem.path(),
        options,
    )
    .unwrap();
    assert_eq!(plan.cuda_unsupported_reason(), None);

    let u8_image = TempFile::write("image-cuda-native-u8-c1", &image_tiff(width, 1));
    let mut options =
        OrthorectifyFileOptions::host_native(shape(width, 1), shape(1, 1), 1 << 20).unwrap();
    options.backends = OrthorectifyBackendPolicy {
        dem_decoder: FileDecoderBackend::NativeTiff,
        image_decoder: FileDecoderBackend::NativeTiff,
        geometry: OrthorectifyComputeBackend::Cuda,
        sampler: OrthorectifyComputeBackend::Cuda,
    };
    options.allocator = OrthorectifyAllocatorPolicy::CallerOwnedDevice;
    let plan = OrthorectifyFilePlan::open(
        ortho_plan(width, 1, TerrainDataType::F32),
        u8_image.path(),
        dem.path(),
        options,
    )
    .unwrap();
    assert!(plan
        .cuda_unsupported_reason()
        .unwrap()
        .contains("UInt16 C1"));
}

#[test]
#[ignore = "requires an NVIDIA GPU"]
fn device_source_and_diagnostic_retention_refuses_before_next_write_and_retries() {
    use crate::common::cuda_runtime::{check_runtime, cudaMemsetAsync};
    use crate::common::tiff_builder::geotiff_strip_endian;
    use crate::fixtures::row_strips;
    use cugeo_raster::{FileWarpOptions, OrthorectifyDeviceFileTileReceipt};

    let (width, height) = (2, 64);
    let expected = (0..width * height)
        .map(|pixel| 1000 + pixel as u16 * 17)
        .collect::<Vec<_>>();
    let pixels = expected
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect::<Vec<_>>();
    let image = TempFile::write(
        "image-device-retained-records",
        &row_strips(
            geotiff_strip_endian(TestEndian::Little, width, height, 16, 1, &pixels),
            width,
            height,
            2,
        ),
    );
    let dem = TempFile::write(
        "dem-device-retained-records",
        &row_strips(dem_f32_tiff(width, height), width, height, 4),
    );
    let core = ortho_plan_with_image_dtype(width, height, TerrainDataType::F32, DataType::U16);
    let open = |cap| {
        let mut options =
            OrthorectifyFileOptions::host_native(shape(1, 1), shape(1, 1), cap).unwrap();
        options.backends = OrthorectifyBackendPolicy {
            dem_decoder: FileDecoderBackend::NativeTiff,
            image_decoder: FileDecoderBackend::NativeTiff,
            geometry: OrthorectifyComputeBackend::Cuda,
            sampler: OrthorectifyComputeBackend::Cuda,
        };
        options.allocator = OrthorectifyAllocatorPolicy::CallerOwnedDevice;
        Arc::new(
            OrthorectifyFilePlan::open(core.clone(), image.path(), dem.path(), options).unwrap(),
        )
    };
    let complete = open(FileWarpOptions::default().memory_budget_bytes);
    let context = PrimaryContext::retain(0);
    let stream = Stream::non_blocking();
    let mut executor = complete
        .prepare_cuda_file(context.raw(), stream.raw(), 1)
        .unwrap();
    let terrain = DeviceBuffer::new(width * height * 4);
    let scratch = DeviceBuffer::new(64 << 10);
    let source = DeviceBuffer::new(width * height * 2);
    let tile_status = DeviceBuffer::new(1);
    let tile_validity = DeviceBuffer::new(1);
    let fill = |buffer: &DeviceBuffer, value| {
        check_runtime(
            unsafe { cudaMemsetAsync(buffer.pointer, value, buffer.bytes, stream.raw() as *mut _) },
            "initialize device test storage on the caller stream",
        );
    };
    fill(&tile_validity, 0);
    let output = DeviceBuffer::new(width * height * 2);
    fill(&output, 0xa5);
    let mut arena = unsafe {
        OrthorectifyCudaFileArena::from_raw(
            terrain.pointer,
            terrain.bytes,
            scratch.pointer,
            scratch.bytes,
            source.pointer,
            source.bytes,
            tile_status.pointer.cast(),
            tile_status.bytes,
            tile_validity.pointer.cast(),
            tile_validity.bytes,
        )
    }
    .unwrap();
    let destination = || unsafe {
        OrthorectifyCudaFileOutput::from_raw(
            output.pointer,
            output.bytes,
            width,
            height,
            1,
            width * 2,
            2,
            2,
            DataType::U16,
        )
        .unwrap()
    };
    let mut status = vec![PixelStatus::SensorFailure; expected.len()];
    let mut validity = vec![0; expected.len().div_ceil(8)];
    let receipt = executor
        .execute(
            destination(),
            Some(&mut validity),
            &mut status,
            None,
            &mut arena,
        )
        .unwrap();
    let mut actual = vec![0u16; expected.len()];
    output.copy_to(&mut actual);
    assert_eq!(actual, expected);
    assert_eq!(status, vec![PixelStatus::Valid; expected.len()]);
    assert_eq!(validity, vec![0xff; validity.len()]);
    let creation = receipt.controller_creation.unwrap();
    let sources = receipt.source_creation.unwrap();
    assert_eq!(sources, complete.source_memory_info().unwrap());
    // Each independent TIFF stores two height-element LONG strip tables.
    for source in sources {
        assert!(source.retained_bytes >= 2 * height * std::mem::size_of::<u32>());
    }
    let controls = creation.retained_bytes
        + sources
            .iter()
            .map(|info| info.retained_bytes)
            .sum::<usize>()
        + FileWarpOptions::wave_queue_bytes(width, height).unwrap();
    let wave = receipt
        .tiles
        .iter()
        .map(|tile| tile.bytes.peak_live_bytes)
        .max()
        .unwrap();
    let retained_wave = receipt
        .tiles
        .iter()
        .map(|tile| tile.bytes.peak_live_bytes + tile.diagnostic_retained_bytes)
        .max()
        .unwrap();
    let creation_peak = sources
        .iter()
        .map(|info| info.known_peak_bytes)
        .chain([creation.known_peak_bytes])
        .max()
        .unwrap();
    // docs/api-contract.md: controller, sources, queue, wave and prior
    // returned records coexist; construction transients are a separate phase.
    assert!(controls + retained_wave > creation_peak);
    assert!(receipt.peak_live_bytes >= controls + retained_wave);
    let diagnostics = receipt.diagnostics.unwrap();
    let vector =
        receipt.tiles.capacity() * std::mem::size_of::<OrthorectifyDeviceFileTileReceipt>();
    assert!(diagnostics.retained_bytes >= vector);
    let cap = creation_peak.max(controls + wave + diagnostics.retained_bytes - vector);
    assert!(cap < diagnostics.retained_bytes);
    let bounded = open(cap);
    let mut bounded_executor = bounded
        .prepare_cuda_file(context.raw(), stream.raw(), 1)
        .unwrap();
    fill(&output, 0xa5);
    status.fill(PixelStatus::SensorFailure);
    validity.fill(0);
    let failure = bounded_executor
        .execute(
            destination(),
            Some(&mut validity),
            &mut status,
            None,
            &mut arena,
        )
        .unwrap_err();
    assert!(matches!(
        failure.error,
        cugeo_raster::Error::ResourceLimit(_)
    ));
    let completed = failure.receipt.completed_pixels as usize;
    assert!(completed > 0 && completed < expected.len());
    assert_eq!(failure.receipt.tiles.len(), completed);
    let bounded_sources = bounded.source_memory_info().unwrap();
    assert_eq!(failure.receipt.source_creation, Some(bounded_sources));
    for source in bounded_sources {
        assert_eq!(source.budget_bytes, cap);
        assert!(source.retained_bytes >= 2 * height * std::mem::size_of::<u32>());
    }
    assert!(failure.receipt.diagnostics.unwrap().known_peak_bytes <= cap);
    let mut submitted = vec![false; expected.len()];
    for record in &failure.receipt.tiles {
        let tile = record.tile;
        assert!(tile.x + tile.width <= width && tile.y + tile.height <= height);
        for row in tile.y..tile.y + tile.height {
            for column in tile.x..tile.x + tile.width {
                let pixel = row * width + column;
                assert!(!submitted[pixel]);
                submitted[pixel] = true;
            }
        }
    }
    assert_eq!(submitted.iter().filter(|&&value| value).count(), completed);
    output.copy_to(&mut actual);
    for pixel in 0..expected.len() {
        assert_eq!(
            actual[pixel],
            if submitted[pixel] {
                expected[pixel]
            } else {
                0xa5a5
            }
        );
        assert_eq!(
            status[pixel],
            if submitted[pixel] {
                PixelStatus::Valid
            } else {
                PixelStatus::SensorFailure
            }
        );
        assert_eq!(
            validity[pixel / 8] & (1 << (pixel % 8)) != 0,
            submitted[pixel]
        );
    }
    let retry = executor
        .execute(
            destination(),
            Some(&mut validity),
            &mut status,
            None,
            &mut arena,
        )
        .unwrap();
    output.copy_to(&mut actual);
    assert_eq!(actual, expected);
    assert_eq!(status, vec![PixelStatus::Valid; expected.len()]);
    assert_eq!(validity, vec![0xff; validity.len()]);
    assert_eq!(retry.completed_pixels, expected.len() as u64);
}
