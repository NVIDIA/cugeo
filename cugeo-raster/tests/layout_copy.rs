// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_raster::memory::{RasterView, RasterViewMut, Residency};
use cugeo_raster::{copy_layout_host, DataType, LayoutCopyPath};

fn u8_bip_values(width: usize, height: usize, bands: usize) -> Vec<u8> {
    (0..width * height * bands)
        .map(|index| (index.wrapping_mul(37).wrapping_add(11)) as u8)
        .collect()
}

#[test]
fn bip_bsq_round_trips_specialized_and_arbitrary_band_counts() {
    for bands in [1, 2, 3, 4, 5, 8] {
        let (width, height) = (7, 5);
        let source = u8_bip_values(width, height, bands);
        let mut planar = vec![0_u8; source.len()];
        let receipt = copy_layout_host(
            RasterView::bip(&source, width, height, bands).unwrap(),
            RasterViewMut::bsq(&mut planar, width, height, bands).unwrap(),
        )
        .unwrap();
        let expected_path = match bands {
            1 => LayoutCopyPath::Direct,
            3 => LayoutCopyPath::BipToBsq3,
            4 => LayoutCopyPath::BipToBsq4,
            8 => LayoutCopyPath::BipToBsq8,
            _ => LayoutCopyPath::BipToBsqGeneric,
        };
        assert_eq!(receipt.path(), expected_path);
        assert_eq!(receipt.logical_bytes(), source.len());
        assert_eq!(receipt.copy_bytes(), source.len());
        assert_eq!(
            receipt.conversion_bytes(),
            if bands == 1 { 0 } else { source.len() }
        );
        assert_eq!(receipt.allocation_count(), 0);
        assert_eq!(receipt.allocated_bytes(), 0);

        for row in 0..height {
            for column in 0..width {
                for band in 0..bands {
                    assert_eq!(
                        planar[band * width * height + row * width + column],
                        source[(row * width + column) * bands + band]
                    );
                }
            }
        }

        let mut round_trip = vec![0_u8; source.len()];
        let reverse = copy_layout_host(
            RasterView::bsq(&planar, width, height, bands).unwrap(),
            RasterViewMut::bip(&mut round_trip, width, height, bands).unwrap(),
        )
        .unwrap();
        assert_eq!(round_trip, source);
        let expected_reverse = match bands {
            1 => LayoutCopyPath::Direct,
            3 => LayoutCopyPath::BsqToBip3,
            4 => LayoutCopyPath::BsqToBip4,
            8 => LayoutCopyPath::BsqToBip8,
            _ => LayoutCopyPath::BsqToBipGeneric,
        };
        assert_eq!(reverse.path(), expected_reverse);
    }
}

#[test]
fn pitched_u16_bip_bsq_preserves_values_and_padding() {
    let (width, height, bands) = (4, 3, 3);
    let source_row_bytes = 32;
    let destination_row_bytes = 12;
    let destination_band_bytes = 40;
    let mut source = vec![0_u16; 48];
    for row in 0..height {
        for column in 0..width {
            for band in 0..bands {
                source[row * (source_row_bytes / 2) + column * bands + band] =
                    (row * 100 + column * 10 + band) as u16;
            }
        }
    }
    let mut destination = vec![0xdead_u16; 64];
    let receipt = copy_layout_host(
        RasterView::pitched_bip(&source, width, height, bands, source_row_bytes).unwrap(),
        unsafe {
            RasterViewMut::pitched_bsq(
                &mut destination,
                width,
                height,
                bands,
                destination_row_bytes,
                destination_band_bytes,
            )
        }
        .unwrap(),
    )
    .unwrap();
    assert_eq!(receipt.path(), LayoutCopyPath::BipToBsq3);
    assert_eq!(receipt.source_layout().to_string(), "pitched-bip");
    assert_eq!(receipt.destination_layout().to_string(), "pitched-bsq");
    assert_eq!(receipt.logical_bytes(), width * height * bands * 2);
    for row in 0..height {
        for column in 0..width {
            for band in 0..bands {
                assert_eq!(
                    destination[band * (destination_band_bytes / 2)
                        + row * (destination_row_bytes / 2)
                        + column],
                    (row * 100 + column * 10 + band) as u16
                );
            }
        }
    }
    assert_eq!(destination[width], 0xdead);
}

#[test]
fn float_copy_preserves_native_bits_including_nan_payloads() {
    let bits = [
        0_u32,
        0x8000_0000,
        0x7fc0_1234,
        0xffc0_abcd,
        1.0_f32.to_bits(),
        (-2.5_f32).to_bits(),
    ];
    let source: Vec<f32> = bits.into_iter().map(f32::from_bits).collect();
    let mut destination = vec![0.0_f32; source.len()];
    copy_layout_host(
        RasterView::bip(&source, 2, 1, 3).unwrap(),
        RasterViewMut::bsq(&mut destination, 2, 1, 3).unwrap(),
    )
    .unwrap();
    let actual: Vec<u32> = destination.into_iter().map(f32::to_bits).collect();
    assert_eq!(
        actual,
        [bits[0], bits[3], bits[1], bits[4], bits[2], bits[5]]
    );
}

#[test]
fn blocked_copy_preserves_boundary_widths_and_signaling_nan_payloads() {
    const PATTERN: [u32; 8] = [
        0,
        0x8000_0000,
        0x7f80_1234,
        0xff80_5678,
        0x7fc0_abcd,
        0xffc0_9876,
        1.0_f32.to_bits(),
        (-2.5_f32).to_bits(),
    ];

    for width in [255, 256, 257] {
        let bands = 3;
        let source_bits: Vec<u32> = (0..width * bands)
            .map(|index| PATTERN[index % PATTERN.len()])
            .collect();
        let source: Vec<f32> = source_bits.iter().copied().map(f32::from_bits).collect();
        let mut planar = vec![0.0_f32; source.len()];
        copy_layout_host(
            RasterView::bip(&source, width, 1, bands).unwrap(),
            RasterViewMut::bsq(&mut planar, width, 1, bands).unwrap(),
        )
        .unwrap();

        for column in 0..width {
            for band in 0..bands {
                assert_eq!(
                    planar[band * width + column].to_bits(),
                    source_bits[column * bands + band],
                    "width={width}, column={column}, band={band}"
                );
            }
        }

        let mut round_trip = vec![0.0_f32; source.len()];
        copy_layout_host(
            RasterView::bsq(&planar, width, 1, bands).unwrap(),
            RasterViewMut::bip(&mut round_trip, width, 1, bands).unwrap(),
        )
        .unwrap();
        let round_trip_bits: Vec<u32> = round_trip.into_iter().map(f32::to_bits).collect();
        assert_eq!(round_trip_bits, source_bits, "width={width}");
    }
}

#[test]
fn generic_positive_stride_path_is_the_correctness_reference() {
    let (width, height, bands) = (2, 2, 2);
    let mut source = [0_u8; 10];
    let mut expected = [[[0_u8; 2]; 2]; 2];
    for row in 0..height {
        for column in 0..width {
            for band in 0..bands {
                let value = (row * 100 + column * 10 + band) as u8;
                source[row * 2 + column * 3 + band * 4] = value;
                expected[row][column][band] = value;
            }
        }
    }
    let mut destination = [0xcc_u8; 16];
    let receipt = copy_layout_host(
        RasterView::new(&source, width, height, bands, 2, 3, 4).unwrap(),
        unsafe { RasterViewMut::new(&mut destination, width, height, bands, 8, 2, 5) }.unwrap(),
    )
    .unwrap();
    assert_eq!(receipt.path(), LayoutCopyPath::GenericStrided);
    for row in 0..height {
        for column in 0..width {
            for band in 0..bands {
                assert_eq!(
                    destination[row * 8 + column * 2 + band * 5],
                    expected[row][column][band]
                );
            }
        }
    }
}

#[test]
fn same_layout_is_a_direct_copy_with_zero_conversion_bytes() {
    let source = u8_bip_values(5, 4, 4);
    let mut destination = vec![0_u8; source.len()];
    let receipt = copy_layout_host(
        RasterView::bip(&source, 5, 4, 4).unwrap(),
        RasterViewMut::bip(&mut destination, 5, 4, 4).unwrap(),
    )
    .unwrap();
    assert_eq!(destination, source);
    assert_eq!(receipt.path(), LayoutCopyPath::Direct);
    assert_eq!(receipt.conversion_bytes(), 0);
    assert_eq!(receipt.copy_bytes(), source.len());
    assert!(receipt.explain_json().contains("\"conversion_bytes\":0"));
}

#[test]
fn all_preflight_failures_leave_destination_unchanged() {
    let source = vec![1_u8; 12];

    let mut wrong_shape = vec![0xa5_u8; 9];
    let before = wrong_shape.clone();
    let error = copy_layout_host(
        RasterView::bip(&source, 2, 2, 3).unwrap(),
        RasterViewMut::bip(&mut wrong_shape, 1, 3, 3).unwrap(),
    )
    .unwrap_err();
    assert!(error.to_string().contains("shape mismatch"));
    assert_eq!(wrong_shape, before);

    let mut wrong_dtype = vec![0xa5_u16; 12];
    let before = wrong_dtype.clone();
    let error = copy_layout_host(
        RasterView::bip(&source, 2, 2, 3).unwrap(),
        RasterViewMut::bip(&mut wrong_dtype, 2, 2, 3).unwrap(),
    )
    .unwrap_err();
    assert!(error.to_string().contains("dtype mismatch"));
    assert_eq!(wrong_dtype, before);

    let mut residency_destination = vec![0xa5_u8; 12];
    let before = residency_destination.clone();
    let destination = unsafe {
        RasterViewMut::from_raw(
            residency_destination.as_mut_ptr(),
            residency_destination.len(),
            2,
            2,
            3,
            6,
            3,
            1,
            DataType::U8,
            Residency::CudaDevice,
        )
    }
    .unwrap();
    let error =
        copy_layout_host(RasterView::bip(&source, 2, 2, 3).unwrap(), destination).unwrap_err();
    assert!(error.to_string().contains("host or pinned-host"));
    assert_eq!(residency_destination, before);
}

#[test]
fn disjoint_views_of_one_backing_copy_exact_samples() {
    let mut storage = [1_u8, 2, 3, 4, 5, 6, 7, 8, 0, 0, 0, 0, 0, 0, 0, 0];
    let before = storage;
    let source = unsafe {
        RasterView::from_raw(
            storage.as_ptr(),
            8,
            2,
            2,
            2,
            4,
            2,
            1,
            DataType::U8,
            Residency::Host,
        )
    }
    .unwrap();
    let destination = unsafe {
        RasterViewMut::from_raw(
            storage.as_mut_ptr().add(8),
            8,
            2,
            2,
            2,
            4,
            2,
            1,
            DataType::U8,
            Residency::Host,
        )
    }
    .unwrap();
    copy_layout_host(source, destination).unwrap();
    assert_eq!(&storage[..8], &before[..8]);
    assert_eq!(&storage[8..], &before[..8]);
}
