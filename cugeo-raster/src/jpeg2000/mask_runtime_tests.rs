// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! On-demand source/codec/common-mask qualification. This does not
//! qualify the ordinary Python mask bridge, explicit fill or retained publisher.

use super::{Jpeg2000Source, NativeSampleType};
use crate::cuda::test_runtime::{self as runtime, DeviceBuffer, PrimaryContext, Stream};
use crate::io::masks::cuda_compute::{enqueue_any_valid, CudaMaskInput};
use crate::io::{CudaMaskSampling, MaskGrid, MaskSourceKind, ReadSampling};
use crate::Sentinel2Product;
use crate::{
    Interpolation, Jpeg2000BackendPolicy, Jpeg2000DestinationSpec, Jpeg2000PrepareOptions,
    Jpeg2000ScratchLimit, Jpeg2000Submission, NativeDeviceRaster, NativeDeviceRasterMut,
    RasterExtent, ReadGeometryRequest,
};
use std::ffi::c_void;
use std::path::Path;

struct MaskCase {
    path: &'static str,
    product: Option<&'static str>,
    width: usize,
    height: usize,
    bands: usize,
    discard: u32,
    selected_width: usize,
    selected_height: usize,
    dtype: NativeSampleType,
    nodata: Option<f64>,
    pixels: &'static [u8],
    masks: &'static [u8],
}

include!("../../tests/data/jpeg2000_masks/native.rs");

fn source(case: &MaskCase) -> Jpeg2000Source {
    let corpus = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/jpeg2000_masks");
    if let Some(product) = case.product {
        let catalog = Sentinel2Product::open(corpus.join(product)).unwrap();
        return catalog.open_band("B02", Some(10)).unwrap().into_parts().0;
    }
    assert!(case.product.is_none());
    Jpeg2000Source::open(corpus.join(case.path)).unwrap()
}

fn initialize(buffer: &DeviceBuffer, stream: usize) {
    runtime::check_runtime(
        unsafe {
            runtime::cudaMemsetAsync(buffer.pointer, 93, buffer.bytes, stream as *mut c_void)
        },
        "initialize output on caller stream",
    );
}

fn expected(
    case: &MaskCase,
    request: ReadGeometryRequest,
    row: usize,
    col: usize,
    band: usize,
) -> u8 {
    let [mut x, mut y, width, height] = request.window;
    let (mut end_x, mut end_y) = (x + width, y + height);
    if !request.boundless {
        x = x.clamp(0.0, case.width as f64);
        y = y.clamp(0.0, case.height as f64);
        end_x = end_x.clamp(0.0, case.width as f64);
        end_y = end_y.clamp(0.0, case.height as f64);
    }
    let [h, w] = request.output_shape.unwrap();
    let x = x + (col as f64 + 0.5) * (end_x - x) / w as f64;
    let y = y + (row as f64 + 0.5) * (end_y - y) / h as f64;
    if x < 0.0 || y < 0.0 || x >= case.width as f64 || y >= case.height as f64 {
        return 0;
    }
    let divisor = (1u64 << case.discard) as f64;
    let c = ((x / divisor).floor() as usize).min(case.selected_width - 1);
    let r = ((y / divisor).floor() as usize).min(case.selected_height - 1);
    case.masks[(band * case.selected_height + r) * case.selected_width + c]
}

fn preflight(context: usize, stream: usize) {
    let case = MASK_CASES
        .iter()
        .find(|case| case.product.is_none() && case.nodata.is_none())
        .unwrap();
    let source = source(case);
    let facts = source.mask_source(0).unwrap();
    let sampling = ReadSampling::new(
        ReadGeometryRequest {
            window: [0.0, 0.0, case.width as f64, case.height as f64],
            image: RasterExtent::new(case.width, case.height).unwrap(),
            output_shape: Some([1, 1]),
            boundless: false,
            fill_value: None,
        },
        Interpolation::Nearest,
    )
    .unwrap();
    let output = DeviceBuffer::new(16);
    initialize(&output, stream);
    let options = Jpeg2000PrepareOptions::new(
        context,
        stream,
        Jpeg2000BackendPolicy::DirectNvJpeg2000,
        1,
        Jpeg2000ScratchLimit::Unknown,
        Jpeg2000ScratchLimit::Unknown,
    )
    .unwrap();
    assert!(matches!(
        source.prepare_device(options, None),
        Err(crate::Error::Buffer(_))
    ));
    for (dtype, bands, width) in [
        (NativeSampleType::U16, 1, 1),
        (NativeSampleType::U8, 2, 1),
        (NativeSampleType::U8, 1, 2),
    ] {
        let size = dtype.size();
        let destination = unsafe {
            NativeDeviceRasterMut::from_raw(
                output.pointer.cast(),
                output.bytes,
                width,
                1,
                bands,
                width * bands * size,
                bands * size,
                size,
                dtype,
            )
        }
        .unwrap();
        let grid = MaskGrid {
            width: case.width,
            height: case.height,
            scale: [1.0; 2],
            source: sampling.source,
        };
        let result = unsafe {
            CudaMaskInput::new(facts, grid, None).unwrap().enqueue(
                CudaMaskSampling::from_read_sampling(sampling).unwrap(),
                destination,
                context,
                stream,
            )
        };
        assert!(matches!(result, Err(crate::Error::InvalidArgument(_))));
    }
    runtime::check_runtime(
        unsafe { runtime::cudaStreamSynchronize(stream as *mut c_void) },
        "observe preflight output on caller stream",
    );
    assert!(output.to_bytes().iter().all(|&value| value == 93));
}

#[test]
#[ignore = "real nvJPEG2000/common mask CUDA; run through gpu_run"]
fn real_codec_native_selected_windows_and_retained_source_masks() {
    let context = PrimaryContext::retain(0);
    let explicit = Stream::non_blocking();
    let (mut pixel_samples, mut mask_samples, mut rows) = (0usize, 0usize, Vec::new());
    for stream in [0, explicit.raw()] {
        preflight(context.raw(), stream);
        for case in MASK_CASES {
            for (window, boundless, output) in [
                (
                    [0.0, 0.0, case.width as f64, case.height as f64],
                    false,
                    [case.selected_height, case.selected_width],
                ),
                (
                    [-1.25, 0.75, case.width as f64, case.height as f64 - 1.25],
                    false,
                    [5, 7],
                ),
                (
                    [
                        -2.0,
                        -1.0,
                        case.width as f64 + 4.0,
                        case.height as f64 + 2.0,
                    ],
                    true,
                    [case.height + 2, case.width + 4],
                ),
            ] {
                let source = source(case);
                assert_eq!(
                    (
                        source.info().width,
                        source.info().height,
                        source.info().components
                    ),
                    (case.width, case.height, case.bands)
                );
                let facts: Vec<_> = (0..case.bands)
                    .map(|band| source.mask_source(band).unwrap())
                    .collect();
                for fact in &facts {
                    assert_eq!(fact.nodata, case.nodata);
                }
                let request = ReadGeometryRequest {
                    window,
                    image: RasterExtent::new(case.width, case.height).unwrap(),
                    output_shape: Some(output),
                    boundless,
                    fill_value: None,
                };
                let image = source.info().image_spec().unwrap();
                let plan = crate::Jpeg2000AffinePlan::for_read(
                    image,
                    request,
                    Interpolation::Nearest,
                    case.discard,
                    None,
                    None,
                )
                .unwrap();
                let selection = plan.selection().expect("covered fixture decode");
                let source_region = plan.source_region().expect("ordinary source region");
                let mask_roi = source_region.window.map(|roi| {
                    crate::io::Window::new(roi.x, roi.y, roi.width, roi.height).unwrap()
                });
                let sampling = CudaMaskSampling {
                    image: RasterExtent::new(case.selected_width, case.selected_height).unwrap(),
                    output_shape: plan.geometry().unwrap().output_shape,
                    destination_origin: [0; 2],
                    destination_to_source: plan.sampling_destination_to_source(),
                    physical_bounds: source_region.bounds,
                    has_source: plan.selection().is_some(),
                };
                let roi = selection.window();
                let size = case.dtype.size();
                let pixel_stride = case.bands * size;
                let decode_row = (roi.width() + 3) * pixel_stride;
                let decoded = DeviceBuffer::new(decode_row * roi.height());
                initialize(&decoded, stream);
                let options = Jpeg2000PrepareOptions::new(
                    context.raw(),
                    stream,
                    Jpeg2000BackendPolicy::DirectNvJpeg2000,
                    1 << 24,
                    Jpeg2000ScratchLimit::Unknown,
                    Jpeg2000ScratchLimit::Unknown,
                )
                .unwrap();
                let mut prepared = source.prepare_device(options, None).unwrap();
                drop(source);
                let spec = Jpeg2000DestinationSpec::new(
                    roi.width(),
                    roi.height(),
                    case.bands,
                    image.dtype(),
                    decode_row,
                    pixel_stride,
                    size,
                    decoded.bytes,
                )
                .unwrap();
                let submission = unsafe {
                    prepared.enqueue_raw(selection, spec, decoded.pointer.cast(), stream)
                }
                .unwrap();
                let mut decode = match submission {
                    Jpeg2000Submission::Submitted(execution) => execution,
                    Jpeg2000Submission::Busy(_) => panic!("fresh source was busy"),
                };
                let [height, width] = output;
                let row_stride = width * 2 + 7;
                let band_stride = row_stride * height + 5;
                let masks = DeviceBuffer::new(band_stride * case.bands);
                let dataset = DeviceBuffer::new(row_stride * height);
                initialize(&masks, stream);
                initialize(&dataset, stream);
                let mut executions = Vec::new();
                for (band, fact) in facts.iter().enumerate() {
                    let input = if fact.kind == MaskSourceKind::AllValid {
                        None
                    } else {
                        Some(
                            unsafe {
                                NativeDeviceRaster::from_raw(
                                    decoded.pointer.cast(),
                                    decoded.bytes,
                                    roi.width(),
                                    roi.height(),
                                    case.bands,
                                    decode_row,
                                    pixel_stride,
                                    size,
                                    case.dtype,
                                )
                            }
                            .unwrap(),
                        )
                    };
                    let destination = unsafe {
                        NativeDeviceRasterMut::from_raw(
                            masks.pointer.cast::<u8>().add(band * band_stride),
                            masks.bytes - band * band_stride,
                            width,
                            height,
                            1,
                            row_stride,
                            2,
                            1,
                            NativeSampleType::U8,
                        )
                    }
                    .unwrap();
                    let grid = MaskGrid {
                        width: case.selected_width,
                        height: case.selected_height,
                        scale: [1.0; 2],
                        source: mask_roi,
                    };
                    executions.push(
                        unsafe {
                            CudaMaskInput::new(*fact, grid, input).unwrap().enqueue(
                                sampling,
                                destination,
                                context.raw(),
                                stream,
                            )
                        }
                        .unwrap(),
                    );
                }
                let input = unsafe {
                    NativeDeviceRaster::from_raw(
                        masks.pointer.cast(),
                        masks.bytes,
                        width,
                        height,
                        case.bands,
                        row_stride,
                        2,
                        band_stride,
                        NativeSampleType::U8,
                    )
                }
                .unwrap();
                let destination = unsafe {
                    NativeDeviceRasterMut::from_raw(
                        dataset.pointer.cast(),
                        dataset.bytes,
                        width,
                        height,
                        1,
                        row_stride,
                        2,
                        1,
                        NativeSampleType::U8,
                    )
                }
                .unwrap();
                let mut combine =
                    unsafe { enqueue_any_valid(input, destination, context.raw(), stream) }
                        .unwrap();
                combine.close().unwrap();
                for execution in &mut executions {
                    execution.close().unwrap();
                }
                decode.wait().unwrap();
                rows.push(format!(
                    "{{\"source\":\"{}\",\"discard\":{},\"stream\":{},\"decoder\":\"{}\"}}",
                    case.path,
                    case.discard,
                    stream,
                    crate::diagnostics::json_escape(&format!("{:?}", decode.receipt()))
                ));
                decode.close().unwrap();
                prepared.close().unwrap();
                let (sampled, combined, pixels) =
                    (masks.to_bytes(), dataset.to_bytes(), decoded.to_bytes());
                for band in 0..case.bands {
                    for row in 0..height {
                        for col in 0..width {
                            assert_eq!(
                                sampled[band * band_stride + row * row_stride + col * 2],
                                expected(case, request, row, col, band),
                                "{} discard{} band{band} ({row},{col})",
                                case.path,
                                case.discard
                            );
                            mask_samples += 1;
                        }
                    }
                    for offset in 0..band_stride {
                        let row = offset / row_stride;
                        let col = offset % row_stride;
                        if row >= height || col >= width * 2 || col % 2 != 0 {
                            assert_eq!(sampled[band * band_stride + offset], 93);
                        }
                    }
                }
                for row in 0..height {
                    for col in 0..width {
                        let any = (0..case.bands)
                            .any(|band| expected(case, request, row, col, band) != 0);
                        assert_eq!(
                            combined[row * row_stride + col * 2],
                            if any { 255 } else { 0 }
                        );
                        mask_samples += 1;
                    }
                    for col in 0..row_stride {
                        if col >= width * 2 || col % 2 != 0 {
                            assert_eq!(combined[row * row_stride + col], 93);
                        }
                    }
                }
                for row in 0..roi.height() {
                    for col in 0..roi.width() {
                        for band in 0..case.bands {
                            let sample = if case.discard == 0 {
                                ((roi.y() + row) * case.selected_width + roi.x() + col) * case.bands
                                    + band
                            } else {
                                (band * case.selected_height + roi.y() + row) * case.selected_width
                                    + roi.x()
                                    + col
                            };
                            let offset = row * decode_row + col * pixel_stride + band * size;
                            assert_eq!(
                                &pixels[offset..offset + size],
                                &case.pixels[sample * size..(sample + 1) * size]
                            );
                            pixel_samples += 1;
                        }
                    }
                    assert!(pixels
                        [row * decode_row + roi.width() * pixel_stride..(row + 1) * decode_row]
                        .iter()
                        .all(|&value| value == 93));
                }
            }
        }
    }
    assert!(!rows.is_empty());
    crate::jpeg2000_pool::shutdown_default().unwrap();
    let evidence = format!(
        "{{\"cases\":[{}],\"pixel_samples\":{},\"mask_samples\":{}}}\n",
        rows.join(","),
        pixel_samples,
        mask_samples
    );
    if let Some(path) = std::env::var_os("CUGEO_RASTER_JP2_MASK_NATIVE_EVIDENCE") {
        std::fs::write(path, &evidence).unwrap();
    }
    println!("{evidence}");
}

#[test]
fn nonzero_destination_mask_projection_preserves_global_origin() {
    let case = MASK_CASES
        .iter()
        .find(|case| case.path == "native_nodata.jp2")
        .unwrap();
    let source = source(case);
    let facts = source.mask_source(0).unwrap();
    let request = ReadGeometryRequest {
        window: [0.0, 0.0, case.width as f64, case.height as f64],
        image: RasterExtent::new(case.width, case.height).unwrap(),
        output_shape: Some([16, 31]),
        boundless: false,
        fill_value: None,
    };
    let image = source.info().image_spec().unwrap();
    let plan = crate::Jpeg2000AffinePlan::for_read(
        image,
        request,
        Interpolation::Nearest,
        0,
        None,
        Some(crate::PixelWindow::new(9, 0, 10, 16).unwrap()),
    )
    .unwrap();
    let (_, _, projection) = super::mask_lanes::project_affine(&plan, facts).unwrap();
    assert_eq!(projection.destination_origin, [9, 0]);
    assert_eq!(projection.output_shape, [16, 10]);
    assert_eq!(
        projection.destination_to_source,
        [0.0, 32.0 / 31.0, 0.0, 0.0, 0.0, 1.0]
    );
    let zero = crate::Jpeg2000AffinePlan::for_read(
        image,
        request,
        Interpolation::Nearest,
        0,
        None,
        Some(crate::PixelWindow::new(0, 0, 10, 16).unwrap()),
    )
    .unwrap();
    let (_, _, projection) = super::mask_lanes::project_affine(&zero, facts).unwrap();
    assert_eq!(projection.output_shape, [16, 10]);
    assert_eq!(
        projection.destination_to_source,
        [0.0, 32.0 / 31.0, 0.0, 0.0, 0.0, 1.0]
    );
}

#[test]
fn destination_window_rejection_precedes_codec_and_snapshot() {
    let case = MASK_CASES
        .iter()
        .find(|case| case.path == "native_nodata.jp2")
        .unwrap();
    let source = source(case);
    let request = ReadGeometryRequest {
        window: [0.0, 0.0, case.width as f64, case.height as f64],
        image: RasterExtent::new(case.width, case.height).unwrap(),
        output_shape: Some([16, 31]),
        boundless: false,
        fill_value: None,
    };
    let options = Jpeg2000PrepareOptions::new(
        1,
        0,
        Jpeg2000BackendPolicy::DirectNvJpeg2000,
        1,
        Jpeg2000ScratchLimit::Unknown,
        Jpeg2000ScratchLimit::Unknown,
    )
    .unwrap();
    for window in [
        crate::PixelWindow {
            x: 0,
            y: 0,
            width: 0,
            height: 1,
        },
        crate::PixelWindow {
            x: 31,
            y: 0,
            width: 1,
            height: 1,
        },
        crate::PixelWindow {
            x: 0,
            y: 16,
            width: 1,
            height: 1,
        },
    ] {
        assert!(matches!(
            source.prepare_window_device(
                options.clone(),
                request,
                Interpolation::Nearest,
                0,
                None,
                Some(window),
                None,
            ),
            Err(crate::Error::InvalidArgument(_))
        ));
        assert_eq!(source.retained_snapshot_record_cost().unwrap(), (0, 0));
    }
    assert!(matches!(
        source.prepare_window_device(
            options,
            request,
            Interpolation::Nearest,
            0,
            None,
            Some(crate::PixelWindow {
                x: usize::MAX,
                y: 0,
                width: 1,
                height: 1,
            }),
            None,
        ),
        Err(crate::Error::Buffer(_))
    ));
    assert_eq!(source.retained_snapshot_record_cost().unwrap(), (0, 0));
}

#[test]
fn destination_window_half_center_bound_precedes_codec_preparation() {
    let case = MASK_CASES
        .iter()
        .find(|case| case.path == "native_nodata.jp2")
        .unwrap();
    let source = source(case);
    let limit = crate::cuda::MAXIMUM_EXACT_HALF_INTEGER;
    let request = ReadGeometryRequest {
        window: [0.0, 0.0, case.width as f64, case.height as f64],
        image: RasterExtent::new(case.width, case.height).unwrap(),
        output_shape: Some([1, limit + 1]),
        boundless: false,
        fill_value: None,
    };
    let accepted = crate::Jpeg2000AffinePlan::for_read(
        source.info().image_spec().unwrap(),
        request,
        Interpolation::Nearest,
        0,
        None,
        Some(crate::PixelWindow::new(limit - 1, 0, 1, 1).unwrap()),
    )
    .unwrap();
    assert_eq!(accepted.destination_window().checked_end_x(), Some(limit));
    let options = Jpeg2000PrepareOptions::new(
        1,
        0,
        Jpeg2000BackendPolicy::DirectNvJpeg2000,
        1,
        Jpeg2000ScratchLimit::Unknown,
        Jpeg2000ScratchLimit::Unknown,
    )
    .unwrap();
    assert!(matches!(
        source.prepare_window_device(
            options,
            request,
            Interpolation::Nearest,
            0,
            None,
            Some(crate::PixelWindow::new(limit, 0, 1, 1).unwrap()),
            None,
        ),
        Err(crate::Error::InvalidArgument(_))
    ));
    assert_eq!(source.retained_snapshot_record_cost().unwrap(), (0, 0));
}

#[test]
#[ignore = "real nvJPEG2000 ordinary destination subwindows; run through gpu_run"]
fn real_codec_destination_subwindows_keep_global_samples_and_padding() {
    let context = PrimaryContext::retain(0);
    let explicit = Stream::non_blocking();
    let mut rows = 0;
    for case in MASK_CASES.iter().filter(|case| {
        (case.path == "native_nodata.jp2" && case.discard == 0)
            || (case.path == "native_nodata_u16.jp2" && case.discard == 1)
            || case.path == "raw_u8_c4.j2k"
            || matches!(
                case.product,
                Some("safe_absent.SAFE" | "safe_zero.SAFE" | "safe_finite.SAFE")
            )
    }) {
        for stream in [0, 1, 2, explicit.raw()] {
            // Pixel centers and copied bytes follow docs/pixel-contract.md;
            // a binary64 forward-map model supplies exact-floor source indices.
            for (frame, footprint, boundless, width) in [
                (
                    "bounded",
                    [0.0, 0.0, case.width as f64, case.height as f64],
                    false,
                    31,
                ),
                (
                    "boundless",
                    [-16.0, 0.0, (case.width + 16) as f64, case.height as f64],
                    true,
                    case.width + 16,
                ),
                (
                    "boundless_edges",
                    [
                        -16.0,
                        -1.0,
                        (case.width + 32) as f64,
                        (case.height + 2) as f64,
                    ],
                    true,
                    case.width + 32,
                ),
                (
                    "all_outside",
                    [
                        -2.0 * case.width as f64,
                        -2.0 * case.height as f64,
                        case.width as f64,
                        case.height as f64,
                    ],
                    true,
                    31,
                ),
                (
                    "clipped_right_bottom",
                    [case.width as f64 - 3.5, case.height as f64 - 2.5, 8.0, 7.0],
                    false,
                    31,
                ),
                (
                    "fractional",
                    [
                        1.25,
                        0.75,
                        case.width as f64 - 2.5,
                        case.height as f64 - 1.5,
                    ],
                    false,
                    31,
                ),
                (
                    "clipped",
                    [
                        -2.25,
                        -0.75,
                        case.width as f64 + 1.25,
                        case.height as f64 + 0.5,
                    ],
                    false,
                    31,
                ),
            ] {
                let height = 11;
                let request = ReadGeometryRequest {
                    window: footprint,
                    image: RasterExtent::new(case.width, case.height).unwrap(),
                    output_shape: Some([height, width]),
                    boundless,
                    fill_value: None,
                };
                let [mut x0, mut y0, w, h] = footprint;
                let (mut x1, mut y1) = (x0 + w, y0 + h);
                if !boundless {
                    x0 = x0.clamp(0.0, case.width as f64);
                    y0 = y0.clamp(0.0, case.height as f64);
                    x1 = x1.clamp(0.0, case.width as f64);
                    y1 = y1.clamp(0.0, case.height as f64);
                }
                for (x, lane_width) in [(0, 9), (9, 10), (19, width - 19)] {
                    let source = source(case);
                    let options = Jpeg2000PrepareOptions::new(
                        context.raw(),
                        stream,
                        Jpeg2000BackendPolicy::DirectNvJpeg2000,
                        1 << 24,
                        Jpeg2000ScratchLimit::Unknown,
                        Jpeg2000ScratchLimit::Unknown,
                    )
                    .unwrap();
                    let mut prepared = source
                        .prepare_window_device(
                            options,
                            request,
                            Interpolation::Nearest,
                            case.discard,
                            case.nodata,
                            Some(crate::PixelWindow::new(x, 0, lane_width, height).unwrap()),
                            None,
                        )
                        .unwrap();
                    drop(source);
                    assert_eq!(
                        prepared.receipt().destination_window,
                        crate::PixelWindow::new(x, 0, lane_width, height).unwrap()
                    );
                    let scratch = prepared.receipt().scratch;
                    let decoded = (scratch.required_bytes != 0)
                        .then(|| DeviceBuffer::new(scratch.required_bytes));
                    let size = case.dtype.size();
                    let pixel_stride = (case.bands + 1) * size;
                    let row_stride = (lane_width + 2) * pixel_stride;
                    let destination = DeviceBuffer::new(row_stride * height + 13);
                    let status = DeviceBuffer::new(lane_width * height + 7);
                    initialize(&destination, stream);
                    initialize(&status, stream);
                    let submission = unsafe {
                        prepared.enqueue(
                            crate::DecodeSamplingIo {
                                sampled_scratch: std::ptr::null_mut(),
                                sampled_scratch_extent: 0,
                                decode_scratch: decoded
                                    .as_ref()
                                    .map_or(std::ptr::null_mut(), |v| v.pointer),
                                decode_scratch_extent: decoded.as_ref().map_or(0, |v| v.bytes),
                                decode_scratch_row_stride: scratch.row_stride_bytes,
                                decode_scratch_pixel_stride: scratch.pixel_stride_bytes,
                                decode_scratch_band_stride: scratch.band_stride_bytes,
                                destination: destination.pointer,
                                destination_extent: destination.bytes,
                                destination_row_stride: row_stride,
                                destination_pixel_stride: pixel_stride,
                                destination_band_stride: size,
                                status: status.pointer.cast(),
                                status_extent: status.bytes,
                                destination_validity: std::ptr::null_mut(),
                                destination_validity_extent: 0,
                            },
                            stream,
                        )
                    }
                    .unwrap();
                    let mut execution = match submission {
                        crate::Jpeg2000AffineSubmission::Submitted(execution) => execution,
                        crate::Jpeg2000AffineSubmission::Busy(_) => panic!("fresh lane was busy"),
                    };
                    execution.wait().unwrap();
                    let receipt = execution.receipt();
                    assert_eq!(
                        receipt.destination_window,
                        crate::PixelWindow::new(x, 0, lane_width, height).unwrap()
                    );
                    assert_eq!(receipt.geometry.unwrap().requested, request.window);
                    execution.close().unwrap();
                    prepared.close().unwrap();
                    let mut expected = vec![93u8; destination.bytes];
                    let mut expected_status = vec![93u8; status.bytes];
                    let divisor = 1usize << case.discard;
                    for row in 0..height {
                        for col in 0..lane_width {
                            let source_x = x0 / divisor as f64
                                + ((x + col) as f64 + 0.5)
                                    * ((x1 - x0) / width as f64 / divisor as f64);
                            let source_y = y0 / divisor as f64
                                + (row as f64 + 0.5) * ((y1 - y0) / height as f64 / divisor as f64);
                            let outside = source_x < 0.0
                                || source_y < 0.0
                                || source_x >= case.width as f64 / divisor as f64
                                || source_y >= case.height as f64 / divisor as f64;
                            expected_status[row * lane_width + col] = if outside {
                                crate::PixelStatus::OutsideSource as u8
                            } else {
                                crate::PixelStatus::Valid as u8
                            };
                            let source_col = source_x.floor() as usize;
                            let source_row = source_y.floor() as usize;
                            for band in 0..case.bands {
                                let at = row * row_stride + col * pixel_stride + band * size;
                                if outside {
                                    let fill = (case.nodata.unwrap_or(0.0) as u16).to_le_bytes();
                                    expected[at..at + size].copy_from_slice(&fill[..size]);
                                } else {
                                    let c = source_col;
                                    let sample = if case.discard == 0 {
                                        (source_row * case.selected_width + c) * case.bands + band
                                    } else {
                                        (band * case.selected_height + source_row)
                                            * case.selected_width
                                            + c
                                    };
                                    expected[at..at + size].copy_from_slice(
                                        &case.pixels[sample * size..(sample + 1) * size],
                                    );
                                }
                            }
                        }
                    }
                    assert_eq!(
                        destination.to_bytes(),
                        expected,
                        "{} discard{} stream{stream} {frame} lane{x}",
                        case.path,
                        case.discard
                    );
                    assert_eq!(status.to_bytes(), expected_status);
                    rows += 1;
                }
            }
        }
    }
    assert!(rows > 0);
    println!("{{\"native_destination_subwindow_rows\":{rows}}}");
}
