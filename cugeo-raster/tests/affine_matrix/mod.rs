// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared AF0 affine cases and host-authoritative semantic fingerprints.
//!
//! Candidate tests should execute [`REFERENCE_CASES`] without changing their
//! inputs and compare canonical output bits, validity, and status through
//! [`fingerprint`]. Physical padding is checked separately and is deliberately
//! excluded from the semantic fingerprint.

use cugeo_raster::{
    AffinePlan, DataType, Interpolation, PixelStatus, Raster, RasterMut, WarpOptions,
};

pub const MATRIX_VERSION: u32 = 1;
pub const DETERMINANT_GAMMA_8: f64 = {
    let unit_roundoff = f64::EPSILON / 2.0;
    (8.0 * unit_roundoff) / (1.0 - 8.0 * unit_roundoff)
};
const SENTINEL: u8 = 0xa5;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MatrixLayout {
    TightBip,
    PitchedBip,
    Bil,
    Bsq,
    General,
}

#[derive(Clone, Copy, Debug)]
pub struct ReferenceCase {
    pub name: &'static str,
    pub seed: u64,
    pub source: (usize, usize),
    pub destination_grid: (usize, usize),
    pub tile: (usize, usize),
    pub origin: (usize, usize),
    pub bands: usize,
    pub dtype: DataType,
    pub interpolation: Interpolation,
    pub transform: [f64; 6],
    pub source_layout: MatrixLayout,
    pub destination_layout: MatrixLayout,
    pub nodata: Option<f64>,
    pub fill: f64,
    pub masked_pixel: Option<usize>,
    pub nodata_sample: Option<(usize, usize)>,
    pub expected_fingerprint: u64,
}

// Edge-sensitive fingerprints come from scripts/generate_bilinear_edges.py's
// independent input-weight model; other fingerprints retain the host baseline.
pub const REFERENCE_CASES: &[ReferenceCase] = &[
    case(
        "identity-u8-c1-bip",
        0x1001,
        (7, 5),
        (7, 5),
        (7, 5),
        (0, 0),
        1,
        DataType::U8,
        Interpolation::Nearest,
        [0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        MatrixLayout::TightBip,
        MatrixLayout::TightBip,
        None,
        253.0,
        None,
        None,
        0x8fd4_e1c7_f15a_2c2f,
    ),
    case(
        "integer-translation-u16-c3-pitched",
        0x1002,
        (8, 6),
        (7, 5),
        (7, 5),
        (0, 0),
        3,
        DataType::U16,
        Interpolation::Nearest,
        [1.0, 1.0, 0.0, -1.0, 0.0, 1.0],
        MatrixLayout::PitchedBip,
        MatrixLayout::PitchedBip,
        None,
        65531.0,
        None,
        None,
        0xad05_e19b_bbea_8fa1,
    ),
    case(
        "fractional-translation-f32-c4-bil",
        0x1003,
        (8, 7),
        (6, 5),
        (6, 5),
        (0, 0),
        4,
        DataType::F32,
        Interpolation::Nearest,
        [0.375, 1.0, 0.0, 0.625, 0.0, 1.0],
        MatrixLayout::Bil,
        MatrixLayout::Bil,
        None,
        -91.5,
        None,
        None,
        0x222a_e655_51b5_d276,
    ),
    case(
        "strict-bilinear-u8-c8-bsq",
        0x1004,
        (9, 7),
        (7, 5),
        (7, 5),
        (0, 0),
        8,
        DataType::U8,
        Interpolation::Bilinear,
        [0.25, 1.0, 0.0, 0.25, 0.0, 1.0],
        MatrixLayout::Bsq,
        MatrixLayout::Bsq,
        None,
        251.0,
        None,
        None,
        0x24f3_ef96_4c17_d446,
    ),
    case(
        "anisotropic-scale-u16-c1-general",
        0x1005,
        (11, 9),
        (7, 5),
        (7, 5),
        (0, 0),
        1,
        DataType::U16,
        Interpolation::Bilinear,
        [0.0, 1.375, 0.0, 0.0, 0.0, 0.75],
        MatrixLayout::General,
        MatrixLayout::General,
        None,
        65529.0,
        None,
        None,
        0x2470_2f82_c368_c7db,
    ),
    case(
        "rotation-f32-c3-bip",
        0x1006,
        (9, 9),
        (7, 7),
        (7, 7),
        (0, 0),
        3,
        DataType::F32,
        Interpolation::Bilinear,
        [
            3.5,
            0.8660254037844386,
            -0.5,
            -1.25,
            0.5,
            0.8660254037844386,
        ],
        MatrixLayout::TightBip,
        MatrixLayout::PitchedBip,
        None,
        -73.25,
        None,
        None,
        0xf759_e22c_3faa_64b2,
    ),
    case(
        "shear-u8-c4-pitched",
        0x1007,
        (10, 8),
        (7, 5),
        (7, 5),
        (0, 0),
        4,
        DataType::U8,
        Interpolation::Nearest,
        [-0.5, 1.0, 0.375, 0.25, -0.125, 1.0],
        MatrixLayout::PitchedBip,
        MatrixLayout::General,
        None,
        247.0,
        None,
        None,
        0x07a1_7e63_b62d_1719,
    ),
    case(
        "reflection-u16-c8-bsq",
        0x1008,
        (8, 6),
        (8, 6),
        (8, 6),
        (0, 0),
        8,
        DataType::U16,
        Interpolation::Nearest,
        [8.0, -1.0, 0.0, 0.0, 0.0, 1.0],
        MatrixLayout::Bsq,
        MatrixLayout::Bil,
        None,
        65527.0,
        None,
        None,
        0xafc0_c411_a2e8_69e0,
    ),
    case(
        "tile-origin-f32-c1-general",
        0x1009,
        (9, 8),
        (11, 9),
        (5, 3),
        (3, 2),
        1,
        DataType::F32,
        Interpolation::Nearest,
        [-2.0, 1.0, 0.0, -1.0, 0.0, 1.0],
        MatrixLayout::General,
        MatrixLayout::PitchedBip,
        None,
        -55.5,
        None,
        None,
        0x4c3b_5c05_4d72_3ed0,
    ),
    case(
        "awkward-extent-u8-c3-bil",
        0x100a,
        (11, 9),
        (7, 5),
        (7, 5),
        (0, 0),
        3,
        DataType::U8,
        Interpolation::Bilinear,
        [0.125, 1.125, 0.125, 0.375, 0.0, 1.0],
        MatrixLayout::Bil,
        MatrixLayout::General,
        None,
        245.0,
        None,
        None,
        0x1a29_0bf9_d13d_e5c9,
    ),
    case(
        "large-coordinate-u16-c4-bip",
        0x100b,
        (7, 5),
        ((1usize << 40) + 7, (1usize << 40) + 5),
        (7, 5),
        (1usize << 40, 1usize << 40),
        4,
        DataType::U16,
        Interpolation::Nearest,
        [
            -((1u64 << 40) as f64),
            1.0,
            0.0,
            -((1u64 << 40) as f64),
            0.0,
            1.0,
        ],
        MatrixLayout::TightBip,
        MatrixLayout::TightBip,
        None,
        65521.0,
        None,
        None,
        0x0064_a073_79fe_71ed,
    ),
    case(
        "mask-u16-c3-pitched",
        0x100c,
        (8, 6),
        (7, 5),
        (7, 5),
        (0, 0),
        3,
        DataType::U16,
        Interpolation::Bilinear,
        [0.25, 1.0, 0.0, 0.25, 0.0, 1.0],
        MatrixLayout::PitchedBip,
        MatrixLayout::Bsq,
        None,
        65519.0,
        Some(10),
        None,
        0x2487_2dd9_8de8_f493,
    ),
    case(
        "nodata-u8-c4-general",
        0x100d,
        (8, 6),
        (7, 5),
        (7, 5),
        (0, 0),
        4,
        DataType::U8,
        Interpolation::Nearest,
        [0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        MatrixLayout::General,
        MatrixLayout::Bil,
        Some(250.0),
        243.0,
        None,
        Some((17, 2)),
        0x083a_3e5f_69f8_14f5,
    ),
    case(
        "nan-nodata-f32-c8-bsq",
        0x100e,
        (8, 6),
        (7, 5),
        (7, 5),
        (0, 0),
        8,
        DataType::F32,
        Interpolation::Bilinear,
        [0.25, 1.0, 0.0, 0.25, 0.0, 1.0],
        MatrixLayout::Bsq,
        MatrixLayout::PitchedBip,
        Some(f64::NAN),
        -33.75,
        None,
        Some((18, 5)),
        0x424c_2e08_b412_3863,
    ),
    case(
        "zero-weight-edge-u16-c1-bip",
        0x100f,
        (2, 2),
        (1, 1),
        (1, 1),
        (0, 0),
        1,
        DataType::U16,
        Interpolation::Bilinear,
        [0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        MatrixLayout::TightBip,
        MatrixLayout::General,
        Some(65_000.0),
        65517.0,
        Some(1),
        Some((2, 0)),
        0xe6bc_cb38_0656_bddb,
    ),
    case(
        "fill-status-u8-c3-general",
        0x1010,
        (5, 4),
        (7, 5),
        (7, 5),
        (0, 0),
        3,
        DataType::U8,
        Interpolation::Bilinear,
        [-0.75, 1.0, 0.0, 0.5, 0.0, 1.0],
        MatrixLayout::General,
        MatrixLayout::PitchedBip,
        Some(250.0),
        241.0,
        Some(7),
        Some((12, 1)),
        0x2f15_9bd7_afe7_402e,
    ),
    case(
        "coordinate-nonfinite-status-f32-c3",
        0x1011,
        (1, 1),
        (3, 1),
        (1, 1),
        (2, 0),
        3,
        DataType::F32,
        Interpolation::Nearest,
        [0.0, 1.0e308, 0.0, 0.0, 0.0, 1.0],
        MatrixLayout::PitchedBip,
        MatrixLayout::General,
        None,
        -12.5,
        None,
        None,
        0xcb04_a7c5_e7a0_7871,
    ),
];

#[allow(clippy::too_many_arguments)]
const fn case(
    name: &'static str,
    seed: u64,
    source: (usize, usize),
    destination_grid: (usize, usize),
    tile: (usize, usize),
    origin: (usize, usize),
    bands: usize,
    dtype: DataType,
    interpolation: Interpolation,
    transform: [f64; 6],
    source_layout: MatrixLayout,
    destination_layout: MatrixLayout,
    nodata: Option<f64>,
    fill: f64,
    masked_pixel: Option<usize>,
    nodata_sample: Option<(usize, usize)>,
    expected_fingerprint: u64,
) -> ReferenceCase {
    ReferenceCase {
        name,
        seed,
        source,
        destination_grid,
        tile,
        origin,
        bands,
        dtype,
        interpolation,
        transform,
        source_layout,
        destination_layout,
        nodata,
        fill,
        masked_pixel,
        nodata_sample,
        expected_fingerprint,
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HostOutcome {
    pub output_bits: Vec<u32>,
    pub validity: Vec<u8>,
    pub status: Vec<u8>,
    pub fingerprint: u64,
}

#[derive(Clone, Copy)]
struct Strides {
    row: usize,
    pixel: usize,
    band: usize,
}

fn strides(
    layout: MatrixLayout,
    width: usize,
    height: usize,
    bands: usize,
    element: usize,
) -> Strides {
    match layout {
        MatrixLayout::TightBip => Strides {
            row: width * bands * element,
            pixel: bands * element,
            band: element,
        },
        MatrixLayout::PitchedBip => Strides {
            row: width * bands * element + 5 * element,
            pixel: bands * element,
            band: element,
        },
        MatrixLayout::Bil => Strides {
            row: width * bands * element + 3 * element,
            pixel: element,
            band: width * element,
        },
        MatrixLayout::Bsq => {
            let row = (width + 2) * element;
            Strides {
                row,
                pixel: element,
                band: (height + 1) * row,
            }
        }
        MatrixLayout::General => Strides {
            row: (width * (bands + 1) + 3) * element,
            pixel: (bands + 1) * element,
            band: element,
        },
    }
}

fn required_bytes(
    width: usize,
    height: usize,
    bands: usize,
    stride: Strides,
    element: usize,
) -> usize {
    (height - 1) * stride.row + (width - 1) * stride.pixel + (bands - 1) * stride.band + element
}

fn next_random(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

fn write_value(bytes: &mut [u8], offset: usize, dtype: DataType, bits: u64) {
    match dtype {
        DataType::U8 => bytes[offset] = (bits % 233) as u8 + 1,
        DataType::U16 => {
            bytes[offset..offset + 2].copy_from_slice(&((bits % 64_000) as u16).to_ne_bytes())
        }
        DataType::F32 => {
            let value = ((bits % 2_000_001) as f32 - 1_000_000.0) / 1024.0;
            bytes[offset..offset + 4].copy_from_slice(&value.to_ne_bytes());
        }
    }
}

fn write_f64(bytes: &mut [u8], offset: usize, dtype: DataType, value: f64) {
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

#[allow(clippy::too_many_arguments)]
fn assert_padding(
    bytes: &[u8],
    prefix: usize,
    stride: Strides,
    width: usize,
    height: usize,
    bands: usize,
    element: usize,
    name: &str,
) {
    let mut logical = vec![false; bytes.len()];
    for row in 0..height {
        for column in 0..width {
            for band in 0..bands {
                let offset = prefix + row * stride.row + column * stride.pixel + band * stride.band;
                logical[offset..offset + element].fill(true);
            }
        }
    }
    for (index, byte) in bytes.iter().copied().enumerate() {
        assert!(
            logical[index] || byte == SENTINEL,
            "{name}: padding changed at byte {index}"
        );
    }
}

fn source_storage(case: &ReferenceCase) -> (Vec<u8>, usize, Strides, Vec<u8>) {
    let element = case.dtype.size();
    let source_stride = strides(
        case.source_layout,
        case.source.0,
        case.source.1,
        case.bands,
        element,
    );
    let source_required = required_bytes(
        case.source.0,
        case.source.1,
        case.bands,
        source_stride,
        element,
    );
    let source_prefix = 2 * element;
    let mut source = vec![SENTINEL; source_prefix + source_required + 3 * element];
    let mut random = case.seed;
    for row in 0..case.source.1 {
        for column in 0..case.source.0 {
            for band in 0..case.bands {
                let offset = source_prefix
                    + row * source_stride.row
                    + column * source_stride.pixel
                    + band * source_stride.band;
                write_value(&mut source, offset, case.dtype, next_random(&mut random));
            }
        }
    }
    if let Some((pixel, band)) = case.nodata_sample {
        let row = pixel / case.source.0;
        let column = pixel % case.source.0;
        assert!(band < case.bands);
        let offset = source_prefix
            + row * source_stride.row
            + column * source_stride.pixel
            + band * source_stride.band;
        write_f64(&mut source, offset, case.dtype, case.nodata.unwrap());
    }
    let mut source_validity = vec![0xff; (case.source.0 * case.source.1).div_ceil(8)];
    if let Some(pixel) = case.masked_pixel {
        source_validity[pixel / 8] &= !(1 << (pixel % 8));
    }
    (source, source_prefix, source_stride, source_validity)
}

fn plan(case: &ReferenceCase) -> AffinePlan {
    AffinePlan::new(
        case.source.0,
        case.source.1,
        case.destination_grid.0,
        case.destination_grid.1,
        case.bands,
        case.dtype,
        case.transform,
        WarpOptions {
            nodata_policy: cugeo_raster::warp::NodataPolicy::AnyBand,
            invalid_output_policy: cugeo_raster::warp::InvalidOutputPolicy::Fill,
            interpolation: case.interpolation,
            source_nodata: case.nodata,
            output_fill: case.fill,
        },
    )
    .unwrap()
}

pub fn run_host(case: &ReferenceCase) -> HostOutcome {
    let element = case.dtype.size();
    let (source, source_prefix, source_stride, source_validity) = source_storage(case);
    let source_before = source.clone();
    let destination_stride = strides(
        case.destination_layout,
        case.tile.0,
        case.tile.1,
        case.bands,
        element,
    );
    let destination_required = required_bytes(
        case.tile.0,
        case.tile.1,
        case.bands,
        destination_stride,
        element,
    );
    let destination_prefix = 3 * element;
    let mut destination = vec![SENTINEL; destination_prefix + destination_required + 2 * element];
    let mut validity = vec![SENTINEL; (case.tile.0 * case.tile.1).div_ceil(8)];
    let mut statuses = vec![PixelStatus::SensorFailure; case.tile.0 * case.tile.1];
    let plan = plan(case);
    unsafe {
        plan.warp_host(
            Raster::from_raw(
                source.as_ptr().add(source_prefix),
                source.len() - source_prefix,
                case.source.0,
                case.source.1,
                case.bands,
                source_stride.row,
                source_stride.pixel,
                source_stride.band,
                case.dtype,
            )
            .unwrap(),
            RasterMut::from_raw(
                destination.as_mut_ptr().add(destination_prefix),
                destination.len() - destination_prefix,
                case.tile.0,
                case.tile.1,
                case.bands,
                destination_stride.row,
                destination_stride.pixel,
                destination_stride.band,
                case.dtype,
            )
            .unwrap(),
            Some(&source_validity),
            Some(&mut validity),
            &mut statuses,
            case.origin,
        )
        .unwrap();
    }
    assert_eq!(source, source_before, "{}: source mutated", case.name);
    assert_padding(
        &destination,
        destination_prefix,
        destination_stride,
        case.tile.0,
        case.tile.1,
        case.bands,
        element,
        case.name,
    );
    let mut output_bits = Vec::with_capacity(case.tile.0 * case.tile.1 * case.bands);
    for row in 0..case.tile.1 {
        for column in 0..case.tile.0 {
            for band in 0..case.bands {
                output_bits.push(read_bits(
                    &destination,
                    destination_prefix
                        + row * destination_stride.row
                        + column * destination_stride.pixel
                        + band * destination_stride.band,
                    case.dtype,
                ));
            }
        }
    }
    let status = statuses
        .into_iter()
        .map(|value| value as u8)
        .collect::<Vec<_>>();
    let fingerprint = fingerprint(case.dtype, case.bands, &output_bits, &validity, &status);
    HostOutcome {
        output_bits,
        validity,
        status,
        fingerprint,
    }
}

/// Execute one matrix case as partial tiles and assemble canonical semantics.
pub fn run_host_tiled(case: &ReferenceCase, tile_shape: (usize, usize)) -> HostOutcome {
    assert!(tile_shape.0 > 0 && tile_shape.1 > 0);
    let element = case.dtype.size();
    let (source, source_prefix, source_stride, source_validity) = source_storage(case);
    let source_before = source.clone();
    let plan = plan(case);
    let pixel_count = case.tile.0 * case.tile.1;
    let mut output_bits = vec![0; pixel_count * case.bands];
    let mut validity = vec![SENTINEL; pixel_count.div_ceil(8)];
    let mut status = vec![PixelStatus::SensorFailure as u8; pixel_count];
    for tile_y in (0..case.tile.1).step_by(tile_shape.1) {
        for tile_x in (0..case.tile.0).step_by(tile_shape.0) {
            let width = tile_shape.0.min(case.tile.0 - tile_x);
            let height = tile_shape.1.min(case.tile.1 - tile_y);
            let stride = strides(case.destination_layout, width, height, case.bands, element);
            let required = required_bytes(width, height, case.bands, stride, element);
            let prefix = 3 * element;
            let mut destination = vec![SENTINEL; prefix + required + 2 * element];
            let mut tile_validity = vec![SENTINEL; (width * height).div_ceil(8)];
            let mut tile_status = vec![PixelStatus::SensorFailure; width * height];
            unsafe {
                plan.warp_host(
                    Raster::from_raw(
                        source.as_ptr().add(source_prefix),
                        source.len() - source_prefix,
                        case.source.0,
                        case.source.1,
                        case.bands,
                        source_stride.row,
                        source_stride.pixel,
                        source_stride.band,
                        case.dtype,
                    )
                    .unwrap(),
                    RasterMut::from_raw(
                        destination.as_mut_ptr().add(prefix),
                        destination.len() - prefix,
                        width,
                        height,
                        case.bands,
                        stride.row,
                        stride.pixel,
                        stride.band,
                        case.dtype,
                    )
                    .unwrap(),
                    Some(&source_validity),
                    Some(&mut tile_validity),
                    &mut tile_status,
                    (case.origin.0 + tile_x, case.origin.1 + tile_y),
                )
                .unwrap();
            }
            let used = (width * height) % 8;
            if used != 0 {
                let unused_mask = !((1u8 << used) - 1);
                assert_eq!(
                    tile_validity.last().unwrap() & unused_mask,
                    SENTINEL & unused_mask,
                    "{} tile ({tile_x},{tile_y}) changed unused validity bits",
                    case.name,
                );
            }
            assert_padding(
                &destination,
                prefix,
                stride,
                width,
                height,
                case.bands,
                element,
                case.name,
            );
            for row in 0..height {
                for column in 0..width {
                    let tile_pixel = row * width + column;
                    let whole_pixel = (tile_y + row) * case.tile.0 + tile_x + column;
                    let valid = tile_validity[tile_pixel / 8] & (1 << (tile_pixel % 8)) != 0;
                    let bit = 1 << (whole_pixel % 8);
                    if valid {
                        validity[whole_pixel / 8] |= bit;
                    } else {
                        validity[whole_pixel / 8] &= !bit;
                    }
                    status[whole_pixel] = tile_status[tile_pixel] as u8;
                    for band in 0..case.bands {
                        output_bits[whole_pixel * case.bands + band] = read_bits(
                            &destination,
                            prefix + row * stride.row + column * stride.pixel + band * stride.band,
                            case.dtype,
                        );
                    }
                }
            }
        }
    }
    assert_eq!(source, source_before, "{}: tiled source mutated", case.name);
    let fingerprint = fingerprint(case.dtype, case.bands, &output_bits, &validity, &status);
    HostOutcome {
        output_bits,
        validity,
        status,
        fingerprint,
    }
}

/// Stable FNV-1a fingerprint over canonical semantic results, not host memory.
pub fn fingerprint(
    dtype: DataType,
    bands: usize,
    output_bits: &[u32],
    validity: &[u8],
    status: &[u8],
) -> u64 {
    let mut hash = 0xcbf29ce484222325u64;
    for byte in MATRIX_VERSION
        .to_le_bytes()
        .into_iter()
        .chain((dtype as u32).to_le_bytes())
        .chain((bands as u64).to_le_bytes())
        .chain((output_bits.len() as u64).to_le_bytes())
        .chain(output_bits.iter().flat_map(|value| value.to_le_bytes()))
        .chain((validity.len() as u64).to_le_bytes())
        .chain(validity.iter().copied())
        .chain((status.len() as u64).to_le_bytes())
        .chain(status.iter().copied())
    {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LifecycleExpectation {
    RejectBeforeSubmission,
    CompletesOnExplicitStream,
    RejectContextDrift,
    IndependentOwners,
    CloseDrainsOwnedChain,
    AsyncErrorObserved,
    CancellationNotSupported,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CudaLifecycleCase {
    pub name: &'static str,
    pub stream: usize,
    pub owners: usize,
    pub expectation: LifecycleExpectation,
    pub requires_gpu_runtime: bool,
}

pub const CUDA_LIFECYCLE_CASES: &[CudaLifecycleCase] = &[
    CudaLifecycleCase {
        name: "null-stream",
        stream: 0,
        owners: 1,
        expectation: LifecycleExpectation::RejectBeforeSubmission,
        requires_gpu_runtime: false,
    },
    CudaLifecycleCase {
        name: "legacy-default-stream",
        stream: 1,
        owners: 1,
        expectation: LifecycleExpectation::RejectBeforeSubmission,
        requires_gpu_runtime: false,
    },
    CudaLifecycleCase {
        name: "per-thread-default-stream",
        stream: 2,
        owners: 1,
        expectation: LifecycleExpectation::RejectBeforeSubmission,
        requires_gpu_runtime: false,
    },
    CudaLifecycleCase {
        name: "non-default-stream",
        stream: 7,
        owners: 1,
        expectation: LifecycleExpectation::CompletesOnExplicitStream,
        requires_gpu_runtime: true,
    },
    CudaLifecycleCase {
        name: "context-drift",
        stream: 7,
        owners: 1,
        expectation: LifecycleExpectation::RejectContextDrift,
        requires_gpu_runtime: true,
    },
    CudaLifecycleCase {
        name: "two-prepared-owners",
        stream: 11,
        owners: 2,
        expectation: LifecycleExpectation::IndependentOwners,
        requires_gpu_runtime: true,
    },
    CudaLifecycleCase {
        name: "release-before-wait",
        stream: 7,
        owners: 1,
        expectation: LifecycleExpectation::CloseDrainsOwnedChain,
        requires_gpu_runtime: true,
    },
    CudaLifecycleCase {
        name: "asynchronous-failure",
        stream: 7,
        owners: 1,
        expectation: LifecycleExpectation::AsyncErrorObserved,
        requires_gpu_runtime: true,
    },
    CudaLifecycleCase {
        name: "cancellation-limit",
        stream: 7,
        owners: 1,
        expectation: LifecycleExpectation::CancellationNotSupported,
        requires_gpu_runtime: true,
    },
];
