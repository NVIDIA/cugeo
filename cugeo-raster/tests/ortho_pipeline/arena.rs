// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::cuda::{gdal_u16_c3_oracle, image_u16_c3_tiff};
use super::fixtures::{dem_f32_tiff, ortho_plan_with_image_layout, shape};
use crate::common::cuda_runtime::{DeviceBuffer, PrimaryContext, Stream};
use crate::common::temp_file::TempFile;
use cugeo_raster::ortho_pipeline::{OrthorectifyCudaFileArena, OrthorectifyCudaFileOutput};
use cugeo_raster::{
    DataType, Error, FileDecoderBackend, OrthorectifyAllocatorPolicy, OrthorectifyBackendPolicy,
    OrthorectifyComputeBackend, OrthorectifyFileCompletion, OrthorectifyFileOptions,
    OrthorectifyFilePlan, PixelStatus, TerrainDataType,
};
use std::{ptr, sync::Arc};

fn check_arena(
    dimensions: (usize, usize),
    capacities: [usize; 5],
    host_bits: bool,
    split: bool,
    shortfall: bool,
) {
    let (width, height) = dimensions;
    let values = (0..width * height * 3)
        .map(|i| 1000 + i as u16 * 17)
        .collect::<Vec<_>>();
    let image = TempFile::write("arena-image", &image_u16_c3_tiff(width, height, &values));
    let dem = TempFile::write("arena-dem", &dem_f32_tiff(width, height));
    let expected = gdal_u16_c3_oracle(image.path(), width, height);
    assert_eq!(expected, values);
    let core = ortho_plan_with_image_layout(width, height, TerrainDataType::F32, DataType::U16, 3);
    let mut options = OrthorectifyFileOptions::host_native(
        shape(width, height),
        if split {
            shape(1, 1)
        } else {
            shape(width, height)
        },
        2 << 20,
    )
    .unwrap();
    options.backends = OrthorectifyBackendPolicy {
        dem_decoder: FileDecoderBackend::NativeTiff,
        image_decoder: FileDecoderBackend::NvTiff,
        geometry: OrthorectifyComputeBackend::Cuda,
        sampler: OrthorectifyComputeBackend::Cuda,
    };
    options.allocator = OrthorectifyAllocatorPolicy::CallerOwnedDevice;
    let plan =
        Arc::new(OrthorectifyFilePlan::open(core, image.path(), dem.path(), options).unwrap());
    let context = PrimaryContext::retain(0);
    let stream = Stream::non_blocking();
    let mut executor = plan
        .prepare_cuda_file(context.raw(), stream.raw(), width * height)
        .unwrap();
    let terrain = DeviceBuffer::new(width * height * 4);
    let scratch = DeviceBuffer::new(64 << 10);
    let image = DeviceBuffer::new(64 * height);
    let device_status = DeviceBuffer::new(width * height);
    let device_bits = DeviceBuffer::new((width * height).div_ceil(8));
    device_bits.copy_from(&vec![0u8; device_bits.bytes]);
    image.copy_from(&vec![0xcdu8; image.bytes]);
    let output = DeviceBuffer::new(64 * height);
    let initial = vec![0xa5; output.bytes];
    output.copy_from(&initial);
    let mut arena = unsafe {
        OrthorectifyCudaFileArena::from_raw(
            terrain.pointer,
            capacities[0],
            scratch.pointer,
            capacities[1],
            image.pointer,
            capacities[2],
            device_status.pointer.cast(),
            capacities[3],
            if capacities[4] == 0 {
                ptr::null_mut()
            } else {
                device_bits.pointer.cast()
            },
            capacities[4],
        )
    }
    .unwrap()
    .with_image_strides(64, 6, 2)
    .unwrap();
    let view = unsafe {
        OrthorectifyCudaFileOutput::from_raw(
            output.pointer,
            output.bytes,
            width,
            height,
            3,
            64,
            6,
            2,
            DataType::U16,
        )
    }
    .unwrap();
    let mut status = vec![PixelStatus::SensorFailure; width * height];
    let mut bits = vec![0xa5; (width * height).div_ceil(8)];
    let result = executor.execute_detailed(
        view,
        host_bits.then_some(bits.as_mut_slice()),
        &mut status,
        None,
        &mut arena,
    );
    let mut actual = vec![0; output.bytes];
    output.copy_to(&mut actual);
    if shortfall {
        assert_eq!(actual, initial);
        assert_eq!(status, vec![PixelStatus::SensorFailure; width * height]);
        assert_eq!(bits, vec![0xa5; bits.len()]);
        let failure = result.unwrap_err();
        assert!(
            matches!(failure.error, Error::Buffer(_)),
            "{:?}",
            failure.error
        );
        assert_eq!(
            failure.receipt.completion,
            OrthorectifyFileCompletion::Failed
        );
        assert_eq!(failure.receipt.completed_pixels, 0);
        return;
    }
    let receipt = result.unwrap();
    for row in 0..height {
        for column in 0..width {
            for band in 0..3 {
                let offset = row * 64 + column * 6 + band * 2;
                assert_eq!(
                    u16::from_ne_bytes([actual[offset], actual[offset + 1]]),
                    expected[(row * width + column) * 3 + band]
                );
            }
        }
        assert!(actual[row * 64 + width * 6..(row + 1) * 64]
            .iter()
            .all(|v| *v == 0xa5));
    }
    assert_eq!(status, vec![PixelStatus::Valid; width * height]);
    let mut expected_bits = vec![0xa5; bits.len()];
    if host_bits {
        for i in 0..width * height {
            expected_bits[i / 8] |= 1 << (i % 8);
        }
    }
    assert_eq!(bits, expected_bits);
    assert_eq!(receipt.completion, OrthorectifyFileCompletion::Complete);
    assert_eq!(receipt.completed_pixels, width as u64 * height as u64);
    if split {
        assert!(receipt.tiles.len() > 1);
    }
}

#[test]
#[ignore = "requires an NVIDIA GPU and the nvTIFF runtime"]
fn null_validity_arena_refuses_before_output_mutation() {
    check_arena((5, 3), [60, 64 << 10, 192, 15, 0], true, true, true);
}

#[test]
#[ignore = "requires an NVIDIA GPU and the nvTIFF runtime"]
fn borrowed_arena_shortfalls_at_minimum_are_buffer_errors() {
    let full = [60, 64 << 10, 192, 15, 2];
    for role in 0..full.len() {
        let mut capacity = full;
        capacity[role] = 1;
        check_arena((5, 3), capacity, true, false, true);
    }
}

#[test]
#[ignore = "requires an NVIDIA GPU and the nvTIFF runtime"]
fn validity_capacity_splits_complete_waves() {
    check_arena((8, 4), [128, 64 << 10, 256, 32, 1], true, true, false);
}

#[test]
#[ignore = "requires an NVIDIA GPU and the nvTIFF runtime"]
fn borrowed_validity_optional_pair_and_sufficient_capacity() {
    check_arena((5, 3), [60, 64 << 10, 192, 15, 0], false, false, false);
    check_arena((5, 3), [60, 64 << 10, 192, 15, 2], true, false, false);
}
