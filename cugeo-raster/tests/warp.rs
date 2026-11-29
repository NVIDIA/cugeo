// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_raster::memory::Layout;
mod bilinear_edges;

#[test]
fn bilinear_edges_match_gdal_values_coverage_and_status() {
    bilinear_edges::check_host((usize::MAX, usize::MAX));
}

use cugeo_raster::{
    AffinePlan, ComputeBackend, ComputeRoute, DataType, Interpolation, PixelStatus, Raster,
    RasterMut, WarpOptions,
};

fn raster_u16(values: &[u16], width: usize, height: usize, bands: usize) -> Raster<'_> {
    unsafe {
        Raster::from_raw(
            values.as_ptr().cast(),
            std::mem::size_of_val(values),
            width,
            height,
            bands,
            width * bands * 2,
            bands * 2,
            2,
            DataType::U16,
        )
        .unwrap()
    }
}

fn raster_u16_mut(values: &mut [u16], width: usize, height: usize, bands: usize) -> RasterMut<'_> {
    unsafe {
        RasterMut::from_raw(
            values.as_mut_ptr().cast(),
            std::mem::size_of_val(values),
            width,
            height,
            bands,
            width * bands * 2,
            bands * 2,
            2,
            DataType::U16,
        )
        .unwrap()
    }
}

fn plan(
    source: (usize, usize),
    destination: (usize, usize),
    bands: usize,
    transform: [f64; 6],
    interpolation: Interpolation,
    nodata: Option<f64>,
) -> AffinePlan {
    AffinePlan::new(
        source.0,
        source.1,
        destination.0,
        destination.1,
        bands,
        DataType::U16,
        transform,
        WarpOptions {
            nodata_policy: cugeo_raster::warp::NodataPolicy::AnyBand,
            invalid_output_policy: cugeo_raster::warp::InvalidOutputPolicy::Fill,
            interpolation,
            source_nodata: nodata,
            output_fill: 65535.0,
        },
    )
    .unwrap()
}

#[test]
fn identity_nearest_preserves_interleaved_multiband_pixels() {
    let source = [1, 101, 2, 102, 3, 103, 4, 104, 5, 105, 6, 106];
    let mut output = [0; 12];
    let mut status = [PixelStatus::OutsideSource; 6];
    let mut validity = [0u8; 1];
    plan(
        (3, 2),
        (3, 2),
        2,
        [0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        Interpolation::Nearest,
        None,
    )
    .warp_host(
        raster_u16(&source, 3, 2, 2),
        raster_u16_mut(&mut output, 3, 2, 2),
        None,
        Some(&mut validity),
        &mut status,
        (0, 0),
    )
    .unwrap();
    assert_eq!(output, source);
    assert_eq!(status, [PixelStatus::Valid; 6]);
    assert_eq!(validity[0] & 0x3f, 0x3f);
}

#[test]
fn translation_classifies_outside_pixels_and_fills_all_bands() {
    let source = [1, 11, 2, 12, 3, 13, 4, 14];
    let mut output = [0; 8];
    let mut status = [PixelStatus::Valid; 4];
    plan(
        (2, 2),
        (2, 2),
        2,
        [1.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        Interpolation::Nearest,
        None,
    )
    .warp_host(
        raster_u16(&source, 2, 2, 2),
        raster_u16_mut(&mut output, 2, 2, 2),
        None,
        None,
        &mut status,
        (0, 0),
    )
    .unwrap();
    assert_eq!(output, [2, 12, 65535, 65535, 4, 14, 65535, 65535]);
    assert_eq!(
        status,
        [
            PixelStatus::Valid,
            PixelStatus::OutsideSource,
            PixelStatus::Valid,
            PixelStatus::OutsideSource
        ]
    );
}

#[test]
fn bilinear_rounds_ties_to_even_and_preserves_exact_edge_centres() {
    let source = [0, 1, 2, 3];
    let mut identity = [9; 4];
    let mut identity_status = [PixelStatus::OutsideSource; 4];
    plan(
        (2, 2),
        (2, 2),
        1,
        [0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        Interpolation::Bilinear,
        None,
    )
    .warp_host(
        raster_u16(&source, 2, 2, 1),
        raster_u16_mut(&mut identity, 2, 2, 1),
        None,
        None,
        &mut identity_status,
        (0, 0),
    )
    .unwrap();
    assert_eq!(identity, source);
    assert_eq!(identity_status, [PixelStatus::Valid; 4]);

    let mut midpoint = [99];
    let mut status = [PixelStatus::OutsideSource];
    plan(
        (2, 2),
        (1, 1),
        1,
        [0.5, 1.0, 0.0, 0.5, 0.0, 1.0],
        Interpolation::Bilinear,
        None,
    )
    .warp_host(
        raster_u16(&source, 2, 2, 1),
        raster_u16_mut(&mut midpoint, 1, 1, 1),
        None,
        None,
        &mut status,
        (0, 0),
    )
    .unwrap();
    assert_eq!(midpoint, [2]);
    assert_eq!(status, [PixelStatus::Valid]);

    let lower_tie_source = [0, 1, 0, 1];
    let mut lower_tie = [99];
    plan(
        (2, 2),
        (1, 1),
        1,
        [0.5, 1.0, 0.0, 0.0, 0.0, 1.0],
        Interpolation::Bilinear,
        None,
    )
    .warp_host(
        raster_u16(&lower_tie_source, 2, 2, 1),
        raster_u16_mut(&mut lower_tie, 1, 1, 1),
        None,
        None,
        &mut status,
        (0, 0),
    )
    .unwrap();
    assert_eq!(lower_tie, [0]);
    assert_eq!(status, [PixelStatus::Valid]);
}

#[test]
fn bilinear_rejects_an_invalid_mapped_source_pixel() {
    let source = [10, 20, 30, 40];
    let mut output = [0];
    let mut output_validity = [0xff];
    let mut status = [PixelStatus::Valid];
    plan(
        (2, 2),
        (1, 1),
        1,
        [0.5, 1.0, 0.0, 0.5, 0.0, 1.0],
        Interpolation::Bilinear,
        Some(40.0),
    )
    .warp_host(
        raster_u16(&source, 2, 2, 1),
        raster_u16_mut(&mut output, 1, 1, 1),
        Some(&[0b0000_1111]),
        Some(&mut output_validity),
        &mut status,
        (0, 0),
    )
    .unwrap();
    assert_eq!(output, [65535]);
    assert_eq!(status, [PixelStatus::SourceNodata]);
    assert_eq!(output_validity[0] & 1, 0);
}

#[test]
fn tiled_and_whole_execution_agree() {
    let source: Vec<u16> = (0..20).collect();
    let affine = plan(
        (5, 4),
        (5, 4),
        1,
        [0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        Interpolation::Nearest,
        None,
    );
    let mut whole = vec![0; 20];
    let mut whole_status = vec![PixelStatus::OutsideSource; 20];
    affine
        .warp_host(
            raster_u16(&source, 5, 4, 1),
            raster_u16_mut(&mut whole, 5, 4, 1),
            None,
            None,
            &mut whole_status,
            (0, 0),
        )
        .unwrap();

    let mut tiled = vec![0; 20];
    let mut tiled_status = vec![PixelStatus::OutsideSource; 20];
    for tile_row in 0..2 {
        let row_start = tile_row * 2;
        let values = &mut tiled[row_start * 5..(row_start + 2) * 5];
        let statuses = &mut tiled_status[row_start * 5..(row_start + 2) * 5];
        affine
            .warp_host(
                raster_u16(&source, 5, 4, 1),
                raster_u16_mut(values, 5, 2, 1),
                None,
                None,
                statuses,
                (0, row_start),
            )
            .unwrap();
    }
    assert_eq!(tiled, whole);
    assert_eq!(tiled_status, whole_status);
}

#[test]
fn rejects_unrepresentable_nodata_and_out_of_grid_tiles() {
    assert!(AffinePlan::new(
        1,
        1,
        1,
        1,
        1,
        DataType::U16,
        [0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        WarpOptions {
            nodata_policy: cugeo_raster::warp::NodataPolicy::AnyBand,
            invalid_output_policy: cugeo_raster::warp::InvalidOutputPolicy::Fill,
            interpolation: Interpolation::Nearest,
            source_nodata: Some(-1.0),
            output_fill: 0.0,
        },
    )
    .is_err());

    let source = [1];
    let mut output = [0];
    let mut status = [PixelStatus::Valid];
    assert!(plan(
        (1, 1),
        (1, 1),
        1,
        [0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        Interpolation::Nearest,
        None,
    )
    .warp_host(
        raster_u16(&source, 1, 1, 1),
        raster_u16_mut(&mut output, 1, 1, 1),
        None,
        None,
        &mut status,
        (1, 0),
    )
    .is_err());
}

#[test]
fn scheduler_shrinks_to_budget_and_rejects_an_infeasible_minimum() {
    let affine = plan(
        (8, 8),
        (8, 8),
        3,
        [0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        Interpolation::Nearest,
        None,
    );
    let schedule = affine.tile_schedule((8, 8), 100).unwrap();
    assert!(schedule.tile_width < 8 || schedule.tile_height < 8);
    assert!(schedule.peak_estimated_bytes <= 100);
    assert!(schedule
        .tiles
        .iter()
        .all(|tile| tile.estimated_bytes <= 100));

    let many_bands = plan(
        (1, 1),
        (1, 1),
        100,
        [0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        Interpolation::Nearest,
        None,
    );
    let error = many_bands.tile_schedule((1, 1), 100).unwrap_err();
    assert!(error.to_string().contains("minimum 1x1 tile"));
}

#[test]
fn scheduler_source_windows_enable_bounded_streaming() {
    let width = 5;
    let height = 4;
    let source: Vec<u16> = (0..(width * height) as u16).collect();
    let affine = plan(
        (width, height),
        (width, height),
        1,
        [0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        Interpolation::Nearest,
        None,
    );
    let schedule = affine.tile_schedule((3, 2), usize::MAX).unwrap();
    let mut assembled = vec![0u16; width * height];
    for tile in schedule.tiles {
        let window = tile.source.unwrap();
        let mut source_tile = Vec::with_capacity(window.width * window.height);
        for row in window.y..window.y + window.height {
            source_tile.extend_from_slice(
                &source[row * width + window.x..row * width + window.x + window.width],
            );
        }
        let mut destination_tile = vec![0u16; tile.destination_width * tile.destination_height];
        let mut status = vec![PixelStatus::OutsideSource; destination_tile.len()];
        affine
            .local_plan(&tile)
            .unwrap()
            .unwrap()
            .warp_host(
                raster_u16(&source_tile, window.width, window.height, 1),
                raster_u16_mut(
                    &mut destination_tile,
                    tile.destination_width,
                    tile.destination_height,
                    1,
                ),
                None,
                None,
                &mut status,
                (tile.destination_x, tile.destination_y),
            )
            .unwrap();
        assert!(status.iter().all(|value| *value == PixelStatus::Valid));
        for row in 0..tile.destination_height {
            let target = (tile.destination_y + row) * width + tile.destination_x;
            let source_offset = row * tile.destination_width;
            assembled[target..target + tile.destination_width].copy_from_slice(
                &destination_tile[source_offset..source_offset + tile.destination_width],
            );
        }
    }
    assert_eq!(assembled, source);
}

#[test]
fn source_window_is_conservative_for_rotation_and_clipped_for_outside_tiles() {
    let affine = plan(
        (10, 10),
        (4, 4),
        1,
        [3.0, 0.0, 1.0, 6.0, -1.0, 0.0],
        Interpolation::Bilinear,
        None,
    );
    let window = affine.source_window((0, 0), (4, 4)).unwrap().unwrap();
    assert_eq!(
        window,
        cugeo_raster::SourceWindow {
            x: 3,
            y: 2,
            width: 5,
            height: 5
        }
    );

    let outside = plan(
        (2, 2),
        (1, 1),
        1,
        [10.0, 1.0, 0.0, 10.0, 0.0, 1.0],
        Interpolation::Nearest,
        None,
    );
    assert_eq!(outside.source_window((0, 0), (1, 1)).unwrap(), None);
}

#[derive(Clone, Copy, Debug)]
enum TestLayout {
    TightBip,
    PitchedBip,
    TightBsq,
    PitchedBsq,
    Bil,
    General,
}

#[derive(Clone, Copy)]
struct Strides {
    row: usize,
    pixel: usize,
    band: usize,
}

fn strides(
    layout: TestLayout,
    width: usize,
    height: usize,
    bands: usize,
    element: usize,
) -> Strides {
    match layout {
        TestLayout::TightBip => Strides {
            row: width * bands * element,
            pixel: bands * element,
            band: element,
        },
        TestLayout::PitchedBip => Strides {
            row: width * bands * element + 3 * element,
            pixel: bands * element,
            band: element,
        },
        TestLayout::TightBsq => Strides {
            row: width * element,
            pixel: element,
            band: width * height * element,
        },
        TestLayout::PitchedBsq => {
            let row = (width + 2) * element;
            Strides {
                row,
                pixel: element,
                band: (height + 1) * row,
            }
        }
        TestLayout::Bil => Strides {
            row: width * bands * element,
            pixel: element,
            band: width * element,
        },
        TestLayout::General => {
            let pixel = (bands + 1) * element;
            Strides {
                row: width * pixel + 2 * element,
                pixel,
                band: element,
            }
        }
    }
}

fn required_bytes(
    width: usize,
    height: usize,
    bands: usize,
    strides: Strides,
    element: usize,
) -> usize {
    (height - 1) * strides.row + (width - 1) * strides.pixel + (bands - 1) * strides.band + element
}

fn write_value(bytes: &mut [u8], offset: usize, dtype: DataType, value: f64) {
    match dtype {
        DataType::U8 => bytes[offset] = value as u8,
        DataType::U16 => bytes[offset..offset + 2].copy_from_slice(&(value as u16).to_ne_bytes()),
        DataType::F32 => bytes[offset..offset + 4].copy_from_slice(&(value as f32).to_ne_bytes()),
    }
}

fn read_bits(bytes: &[u8], offset: usize, dtype: DataType) -> u32 {
    match dtype {
        DataType::U8 => u32::from(bytes[offset]),
        DataType::U16 => u32::from(u16::from_ne_bytes(
            bytes[offset..offset + 2].try_into().unwrap(),
        )),
        DataType::F32 => {
            f32::from_ne_bytes(bytes[offset..offset + 4].try_into().unwrap()).to_bits()
        }
    }
}

fn initialized_source(
    layout: TestLayout,
    width: usize,
    height: usize,
    bands: usize,
    dtype: DataType,
    nodata: f64,
) -> (Vec<u8>, usize, Strides) {
    let element = dtype.size();
    let strides = strides(layout, width, height, bands, element);
    let prefix = 2 * element;
    let required = required_bytes(width, height, bands, strides, element);
    let mut bytes = vec![0xa5; prefix + required + 3 * element];
    for row in 0..height {
        for column in 0..width {
            for band in 0..bands {
                let offset =
                    prefix + row * strides.row + column * strides.pixel + band * strides.band;
                let value = match dtype {
                    DataType::U8 => ((row * 31 + column * 7 + band * 3) % 240) as f64,
                    DataType::U16 => ((row * 1009 + column * 31 + band * 11) % 64000) as f64,
                    DataType::F32 => row as f64 * 3.25 + column as f64 * 0.5 + band as f64 * 0.125,
                };
                write_value(&mut bytes, offset, dtype, value);
            }
        }
    }
    if width > 3 && height > 2 {
        let nodata_offset = prefix + 2 * strides.row + 3 * strides.pixel;
        write_value(&mut bytes, nodata_offset, dtype, nodata);
    }
    (bytes, prefix, strides)
}

fn destination_storage(
    layout: TestLayout,
    width: usize,
    height: usize,
    bands: usize,
    dtype: DataType,
) -> (Vec<u8>, usize, Strides) {
    let element = dtype.size();
    let strides = strides(layout, width, height, bands, element);
    let prefix = 2 * element;
    let required = required_bytes(width, height, bands, strides, element);
    (vec![0xa5; prefix + required + 3 * element], prefix, strides)
}

fn logical_bits(
    bytes: &[u8],
    prefix: usize,
    strides: Strides,
    width: usize,
    height: usize,
    bands: usize,
    dtype: DataType,
) -> Vec<u32> {
    let mut values = Vec::with_capacity(width * height * bands);
    for row in 0..height {
        for column in 0..width {
            for band in 0..bands {
                values.push(read_bits(
                    bytes,
                    prefix + row * strides.row + column * strides.pixel + band * strides.band,
                    dtype,
                ));
            }
        }
    }
    values
}

fn assert_padding_unchanged(
    bytes: &[u8],
    prefix: usize,
    strides: Strides,
    width: usize,
    height: usize,
    bands: usize,
    element: usize,
) {
    let mut sample_byte = vec![false; bytes.len()];
    for row in 0..height {
        for column in 0..width {
            for band in 0..bands {
                let offset =
                    prefix + row * strides.row + column * strides.pixel + band * strides.band;
                sample_byte[offset..offset + element].fill(true);
            }
        }
    }
    for (index, value) in bytes.iter().copied().enumerate() {
        if !sample_byte[index] {
            assert_eq!(value, 0xa5, "padding sentinel changed at byte {index}");
        }
    }
}

#[test]
fn recognized_layout_routes_match_generic_reference_matrix_without_conversion() {
    let source_width = 8;
    let source_height = 6;
    let destination_width = 5;
    let destination_height = 3;
    for dtype in [DataType::U8, DataType::U16, DataType::F32] {
        let nodata = match dtype {
            DataType::U8 => 251.0,
            DataType::U16 => 65_000.0,
            DataType::F32 => -9999.0,
        };
        let fill = match dtype {
            DataType::U8 => 249.0,
            DataType::U16 => 64_999.0,
            DataType::F32 => -1234.5,
        };
        for interpolation in [Interpolation::Nearest, Interpolation::Bilinear] {
            let transform = match interpolation {
                Interpolation::Nearest => [0.4, 1.0, 0.0, 0.4, 0.0, 1.0],
                Interpolation::Bilinear => [0.25, 1.0, 0.0, 0.25, 0.0, 1.0],
            };
            for bands in [1, 3, 4, 5, 8] {
                for recognized in [
                    TestLayout::TightBip,
                    TestLayout::PitchedBip,
                    TestLayout::TightBsq,
                    TestLayout::PitchedBsq,
                ] {
                    let plan = AffinePlan::new(
                        source_width,
                        source_height,
                        7,
                        5,
                        bands,
                        dtype,
                        transform,
                        WarpOptions {
                            nodata_policy: cugeo_raster::warp::NodataPolicy::AnyBand,
                            invalid_output_policy: cugeo_raster::warp::InvalidOutputPolicy::Fill,
                            interpolation,
                            source_nodata: Some(nodata),
                            output_fill: fill,
                        },
                    )
                    .unwrap();
                    let (source, source_prefix, source_strides) = initialized_source(
                        recognized,
                        source_width,
                        source_height,
                        bands,
                        dtype,
                        nodata,
                    );
                    let (generic_source, generic_prefix, generic_strides) = initialized_source(
                        TestLayout::General,
                        source_width,
                        source_height,
                        bands,
                        dtype,
                        nodata,
                    );
                    let destination_layout = match recognized {
                        TestLayout::TightBip => TestLayout::TightBip,
                        TestLayout::PitchedBip => TestLayout::PitchedBsq,
                        TestLayout::TightBsq => TestLayout::TightBsq,
                        TestLayout::PitchedBsq => TestLayout::PitchedBip,
                        TestLayout::Bil | TestLayout::General => unreachable!(),
                    };
                    let (mut destination, destination_prefix, destination_strides) =
                        destination_storage(
                            destination_layout,
                            destination_width,
                            destination_height,
                            bands,
                            dtype,
                        );
                    let (
                        mut generic_destination,
                        generic_destination_prefix,
                        generic_destination_strides,
                    ) = destination_storage(
                        TestLayout::General,
                        destination_width,
                        destination_height,
                        bands,
                        dtype,
                    );
                    let source_before = source.clone();
                    let generic_source_before = generic_source.clone();
                    let mut source_validity =
                        vec![0xff; (source_width * source_height).div_ceil(8)];
                    source_validity[1] &= !(1 << 1);
                    let mut validity =
                        vec![0xa5; (destination_width * destination_height).div_ceil(8)];
                    let mut generic_validity = validity.clone();
                    let mut status = vec![
                        PixelStatus::SensorFailure;
                        destination_width * destination_height + 2
                    ];
                    let mut generic_status = status.clone();
                    let source_extent = source.len() - source_prefix;
                    let generic_source_extent = generic_source.len() - generic_prefix;
                    let destination_extent = destination.len() - destination_prefix;
                    let generic_destination_extent =
                        generic_destination.len() - generic_destination_prefix;
                    let receipt = unsafe {
                        plan.warp_host_with_receipt(
                            Raster::from_raw(
                                source.as_ptr().add(source_prefix),
                                source_extent,
                                source_width,
                                source_height,
                                bands,
                                source_strides.row,
                                source_strides.pixel,
                                source_strides.band,
                                dtype,
                            )
                            .unwrap(),
                            RasterMut::from_raw(
                                generic_mut_ptr(&mut destination, destination_prefix),
                                destination_extent,
                                destination_width,
                                destination_height,
                                bands,
                                destination_strides.row,
                                destination_strides.pixel,
                                destination_strides.band,
                                dtype,
                            )
                            .unwrap(),
                            Some(&source_validity),
                            Some(&mut validity),
                            &mut status,
                            (1, 1),
                        )
                        .unwrap()
                    };
                    let generic_receipt = unsafe {
                        plan.warp_host_with_receipt(
                            Raster::from_raw(
                                generic_source.as_ptr().add(generic_prefix),
                                generic_source_extent,
                                source_width,
                                source_height,
                                bands,
                                generic_strides.row,
                                generic_strides.pixel,
                                generic_strides.band,
                                dtype,
                            )
                            .unwrap(),
                            RasterMut::from_raw(
                                generic_mut_ptr(
                                    &mut generic_destination,
                                    generic_destination_prefix,
                                ),
                                generic_destination_extent,
                                destination_width,
                                destination_height,
                                bands,
                                generic_destination_strides.row,
                                generic_destination_strides.pixel,
                                generic_destination_strides.band,
                                dtype,
                            )
                            .unwrap(),
                            Some(&source_validity),
                            Some(&mut generic_validity),
                            &mut generic_status,
                            (1, 1),
                        )
                        .unwrap()
                    };
                    assert_eq!(source, source_before);
                    assert_eq!(generic_source, generic_source_before);
                    assert_eq!(status, generic_status);
                    assert_eq!(validity, generic_validity);
                    assert_eq!(
                        status[destination_width * destination_height],
                        PixelStatus::SensorFailure
                    );
                    assert_eq!(validity.last().unwrap() & 0x80, 0x80);
                    assert_eq!(receipt.backend, ComputeBackend::HostGeneric);
                    let expected_destination_layout = if bands == 1 {
                        Layout::SingleBandPacked
                    } else {
                        match destination_layout {
                            TestLayout::TightBip => Layout::TightlyPackedBip,
                            TestLayout::PitchedBip => Layout::PitchedBip,
                            TestLayout::TightBsq => Layout::TightlyPackedBsq,
                            TestLayout::PitchedBsq => Layout::PitchedBsq,
                            TestLayout::Bil | TestLayout::General => unreachable!(),
                        }
                    };
                    assert_eq!(receipt.destination_layout, expected_destination_layout);
                    assert_eq!(receipt.layout_conversion_bytes, 0);
                    assert_eq!(receipt.copy_bytes, 0);
                    assert_eq!(receipt.allocation_count, 0);
                    assert_eq!(
                        receipt.output_bytes,
                        destination_width * destination_height * bands * dtype.size()
                    );
                    assert_eq!(generic_receipt.route, ComputeRoute::Generic);
                    let expected_route = if bands == 1 {
                        ComputeRoute::SingleBand
                    } else if matches!(recognized, TestLayout::TightBip | TestLayout::PitchedBip) {
                        ComputeRoute::Bip
                    } else {
                        ComputeRoute::Bsq
                    };
                    assert_eq!(receipt.route, expected_route);
                    assert_eq!(
                        logical_bits(
                            &destination,
                            destination_prefix,
                            destination_strides,
                            destination_width,
                            destination_height,
                            bands,
                            dtype,
                        ),
                        logical_bits(
                            &generic_destination,
                            generic_destination_prefix,
                            generic_destination_strides,
                            destination_width,
                            destination_height,
                            bands,
                            dtype,
                        ),
                        "dtype={dtype:?} interpolation={interpolation:?} bands={bands} layout={recognized:?}",
                    );
                    assert_padding_unchanged(
                        &destination,
                        destination_prefix,
                        destination_strides,
                        destination_width,
                        destination_height,
                        bands,
                        dtype.size(),
                    );
                }
            }
        }
    }
}

fn generic_mut_ptr(bytes: &mut [u8], prefix: usize) -> *mut u8 {
    unsafe { bytes.as_mut_ptr().add(prefix) }
}

#[test]
fn bil_source_is_truthfully_generic() {
    let (source, prefix, strides) =
        initialized_source(TestLayout::Bil, 3, 2, 3, DataType::U16, 65_000.0);
    let (mut destination, destination_prefix, destination_strides) =
        destination_storage(TestLayout::TightBsq, 3, 2, 3, DataType::U16);
    let mut status = vec![PixelStatus::OutsideSource; 6];
    let plan = AffinePlan::new(
        3,
        2,
        3,
        2,
        3,
        DataType::U16,
        [0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        WarpOptions {
            nodata_policy: cugeo_raster::warp::NodataPolicy::AnyBand,
            invalid_output_policy: cugeo_raster::warp::InvalidOutputPolicy::Fill,
            interpolation: Interpolation::Nearest,
            source_nodata: None,
            output_fill: 0.0,
        },
    )
    .unwrap();
    let destination_extent = destination.len() - destination_prefix;
    let receipt = unsafe {
        plan.warp_host_with_receipt(
            Raster::from_raw(
                source.as_ptr().add(prefix),
                source.len() - prefix,
                3,
                2,
                3,
                strides.row,
                strides.pixel,
                strides.band,
                DataType::U16,
            )
            .unwrap(),
            RasterMut::from_raw(
                destination.as_mut_ptr().add(destination_prefix),
                destination_extent,
                3,
                2,
                3,
                destination_strides.row,
                destination_strides.pixel,
                destination_strides.band,
                DataType::U16,
            )
            .unwrap(),
            None,
            None,
            &mut status,
            (0, 0),
        )
        .unwrap()
    };
    assert_eq!(receipt.route, ComputeRoute::Generic);
    assert_eq!(receipt.layout_conversion_bytes, 0);
}

#[allow(dead_code)]
mod source_pixel_map;

#[test]
fn explicit_source_coordinates_match_gdal_nodata_oracle() {
    let mut compared = 0;
    for c in source_pixel_map::CASES {
        if c.empty {
            continue;
        }
        let dtype = match c.dtype {
            1 => DataType::U8,
            2 => DataType::U16,
            _ => DataType::F32,
        };
        let item = dtype.size();
        let mut source = vec![0u32; c.source.len().div_ceil(4)];
        unsafe {
            std::ptr::copy_nonoverlapping(
                c.source.as_ptr(),
                source.as_mut_ptr().cast(),
                c.source.len(),
            );
        }
        for i in 0..c.status.len() {
            if c.map_status[i] != 0 {
                continue;
            }
            let x = f64::from_bits(c.x[i]) - c.origin.0 as f64;
            let y = f64::from_bits(c.y[i]) - c.origin.1 as f64;
            let plan = AffinePlan::new(
                c.width,
                c.height,
                1,
                1,
                c.bands,
                dtype,
                [x - 0.5, 1., 0., y - 0.5, 0., 1.],
                WarpOptions {
                    nodata_policy: cugeo_raster::warp::NodataPolicy::AnyBand,
                    invalid_output_policy: cugeo_raster::warp::InvalidOutputPolicy::Fill,
                    interpolation: if c.bilinear {
                        Interpolation::Bilinear
                    } else {
                        Interpolation::Nearest
                    },
                    source_nodata: c.nodata,
                    output_fill: if c.dtype == 3 { -999. } else { 251. },
                },
            )
            .unwrap();
            let mut output = vec![0u32; (c.bands * item).div_ceil(4)];
            let mut validity = [0xa5];
            let mut status = [PixelStatus::CoordinateFailure];
            unsafe {
                plan.warp_host(
                    Raster::from_raw(
                        source.as_ptr().cast(),
                        c.source.len(),
                        c.width,
                        c.height,
                        c.bands,
                        c.width * c.bands * item,
                        c.bands * item,
                        item,
                        dtype,
                    )
                    .unwrap(),
                    RasterMut::from_raw(
                        output.as_mut_ptr().cast(),
                        c.bands * item,
                        1,
                        1,
                        c.bands,
                        c.bands * item,
                        c.bands * item,
                        item,
                        dtype,
                    )
                    .unwrap(),
                    Some(c.mask),
                    Some(&mut validity),
                    &mut status,
                    (0, 0),
                )
                .unwrap();
            }
            assert_eq!(status[0] as u8, c.status[i], "{} pixel {i}", c.name);
            assert_eq!(validity[0], 0xa4 | u8::from(c.status[i] == 0));
            let bytes =
                unsafe { std::slice::from_raw_parts(output.as_ptr().cast::<u8>(), c.bands * item) };
            for band in 0..c.bands {
                let offset = band * item;
                let got = match c.dtype {
                    1 => bytes[offset] as f64,
                    2 => u16::from_ne_bytes(bytes[offset..offset + 2].try_into().unwrap()) as f64,
                    _ => f32::from_ne_bytes(bytes[offset..offset + 4].try_into().unwrap()) as f64,
                };
                let want = f64::from_bits(c.pixels[i * c.bands + band]);
                assert!(
                    (got - want).abs() <= f64::from_bits(c.bounds[i]),
                    "{} pixel {i} band {band}: {got} != {want}",
                    c.name
                );
                compared += 1;
            }
        }
    }
    assert!(compared > 0);
    eprintln!("explicit source GDAL oracle: {compared} samples");
}
