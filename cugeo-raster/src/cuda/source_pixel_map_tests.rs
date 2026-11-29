// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! On-demand device qualification against generated GDAL and exact-rational oracles.

use super::*;
use crate::cuda::test_runtime as runtime;
use crate::{DataType, Interpolation, WarpOptions};
use runtime::{
    check_driver, check_runtime, cuCtxSetCurrent, cudaMemcpyAsync, DeviceBuffer, PrimaryContext,
    Stream, CUDA_MEMCPY_HOST_TO_DEVICE,
};

#[allow(dead_code)]
#[path = "../../tests/source_pixel_map/mod.rs"]
mod oracle;
use oracle::{Case, CASES};

fn upload<T>(buffer: &DeviceBuffer, values: &[T], stream: &Stream) {
    assert!(std::mem::size_of_val(values) <= buffer.bytes);
    check_runtime(
        unsafe {
            cudaMemcpyAsync(
                buffer.pointer,
                values.as_ptr().cast(),
                std::mem::size_of_val(values),
                CUDA_MEMCPY_HOST_TO_DEVICE,
                stream.as_ptr(),
            )
        },
        "upload sampler input",
    );
}

struct Io {
    source: DeviceBuffer,
    destination: DeviceBuffer,
    mask: DeviceBuffer,
    validity: DeviceBuffer,
    status: DeviceBuffer,
    input_status: DeviceBuffer,
    x: DeviceBuffer,
    y: DeviceBuffer,
    strides: (usize, usize, usize),
    item: usize,
}

impl Io {
    fn new(c: &Case, layout: usize) -> Self {
        let item = [0, 1, 2, 4][c.dtype as usize];
        let strides = match layout {
            0 => (c.width * c.bands * item, c.bands * item, item),
            1 => (c.width * item, item, c.width * c.height * item),
            _ => ((c.width * c.bands + 3) * item, c.bands * item, item),
        };
        let extent = (c.height - 1) * strides.0
            + (c.width - 1) * strides.1
            + (c.bands - 1) * strides.2
            + item;
        Self {
            source: DeviceBuffer::new(extent),
            destination: DeviceBuffer::new(c.pixels.len() * item),
            mask: DeviceBuffer::new((c.width * c.height).div_ceil(8)),
            validity: DeviceBuffer::new(2),
            status: DeviceBuffer::new(15),
            input_status: DeviceBuffer::new(15),
            x: DeviceBuffer::new(c.x.len() * 8),
            y: DeviceBuffer::new(c.y.len() * 8),
            strides,
            item,
        }
    }

    fn map(&self, offset: usize, count: usize, alias: bool) -> SourcePixelMap {
        SourcePixelMap {
            completion_event: 0,
            x: self.x.at(offset * 8).cast(),
            x_extent: count * 8,
            y: self.y.at(offset * 8).cast(),
            y_extent: count * 8,
            status: if alias {
                self.status.pointer
            } else {
                self.input_status.at(offset)
            }
            .cast(),
            status_extent: count,
        }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn submit(
        &self,
        p: &Prepared,
        c: &Case,
        stream: usize,
        map: SourcePixelMap,
        origin: (usize, usize),
        roi: Option<(usize, usize)>,
        rows: usize,
    ) -> Result<Execution> {
        unsafe {
            p.enqueue_coordinate_map_roi(
                if roi.is_some() {
                    self.source.pointer
                } else {
                    ptr::null()
                },
                if roi.is_some() { self.source.bytes } else { 0 },
                if roi.is_some() { c.width } else { 0 },
                if roi.is_some() { c.height } else { 0 },
                if roi.is_some() { self.strides.0 } else { 0 },
                if roi.is_some() { self.strides.1 } else { 0 },
                if roi.is_some() { self.strides.2 } else { 0 },
                self.destination.pointer,
                self.destination.bytes,
                5,
                rows,
                5 * c.bands * self.item,
                c.bands * self.item,
                self.item,
                if roi.is_some() {
                    self.mask.pointer.cast()
                } else {
                    ptr::null()
                },
                if roi.is_some() { self.mask.bytes } else { 0 },
                self.validity.pointer.cast(),
                self.validity.bytes,
                self.status.pointer.cast(),
                self.status.bytes,
                origin,
                roi,
                stream,
                map,
            )
        }
    }
}

fn prepared(c: &Case, context: usize) -> Prepared {
    let plan = AffinePlan::new(
        c.width + c.origin.0,
        c.height + c.origin.1,
        8,
        7,
        c.bands,
        match c.dtype {
            1 => DataType::U8,
            2 => DataType::U16,
            _ => DataType::F32,
        },
        [0., 1., 0., 0., 0., 1.],
        WarpOptions {
            nodata_policy: crate::warp::NodataPolicy::AnyBand,
            invalid_output_policy: crate::warp::InvalidOutputPolicy::Fill,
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
    Prepared::new(Arc::new(plan), context).unwrap()
}

#[test]
#[ignore = "requires a CUDA device"]
fn source_pixel_map_exact_oracle_streams_tiles_and_release() {
    let context = PrimaryContext::retain(0);
    let stream = Stream::non_blocking();
    let mut compared = 0;
    for c in CASES {
        assert_eq!(c.x.len(), c.status.len());
        assert_eq!(c.pixels.len(), c.status.len() * c.bands);
        for layout in 0..3 {
            let p = prepared(c, context.raw());
            let io = Io::new(c, layout);
            let mut source = vec![0; io.source.bytes];
            for row in 0..c.height {
                for col in 0..c.width {
                    for band in 0..c.bands {
                        let start = row * io.strides.0 + col * io.strides.1 + band * io.strides.2;
                        let input = ((row * c.width + col) * c.bands + band) * io.item;
                        source[start..start + io.item]
                            .copy_from_slice(&c.source[input..input + io.item]);
                    }
                }
            }
            upload(&io.source, &source, &stream);
            upload(&io.mask, c.mask, &stream);
            upload(&io.input_status, c.map_status, &stream);
            if !c.empty {
                upload(&io.x, c.x, &stream);
                upload(&io.y, c.y, &stream);
            }
            let mut whole = Vec::new();
            for tiled in [false, true] {
                for (offset, rows) in if tiled {
                    vec![(0, 2), (10, 1)]
                } else {
                    vec![(0, 3)]
                } {
                    let count = rows * 5;
                    let initial_validity = [0xa5u8; 2];
                    // Tiled runs exercise the RPC consumer's exact status alias.
                    upload(&io.status, &c.map_status[offset..offset + count], &stream);
                    upload(&io.validity, &initial_validity, &stream);
                    let map = io.map(offset, count, tiled);
                    let mut execution = unsafe {
                        io.submit(
                            &p,
                            c,
                            stream.raw(),
                            map,
                            (3, 4 + offset / 5),
                            (!c.empty).then_some(c.origin),
                            rows,
                        )
                    }
                    .unwrap();
                    let _ = execution.query().unwrap();
                    execution.wait().unwrap();
                    assert!(execution.query().unwrap());
                    execution.close_current().unwrap();
                    let raw = io.destination.to_bytes();
                    if tiled {
                        let start = offset * c.bands * io.item;
                        let bytes = count * c.bands * io.item;
                        assert_eq!(&raw[..bytes], &whole[start..start + bytes]);
                    } else {
                        whole.clone_from(&raw);
                    }
                    let status = io.status.to_bytes();
                    assert_eq!(
                        &status[..count],
                        &c.status[offset..offset + count],
                        "{}",
                        c.name
                    );
                    let validity = io.validity.to_bytes();
                    for i in 0..count {
                        assert_eq!(
                            (validity[i / 8] >> (i % 8)) & 1,
                            u8::from(c.status[offset + i] == 0)
                        );
                        for band in 0..c.bands {
                            let start = (i * c.bands + band) * io.item;
                            let value = match c.dtype {
                                1 => raw[start] as f64,
                                2 => u16::from_ne_bytes(raw[start..start + 2].try_into().unwrap())
                                    as f64,
                                _ => f32::from_ne_bytes(raw[start..start + 4].try_into().unwrap())
                                    as f64,
                            };
                            let want = f64::from_bits(c.pixels[(offset + i) * c.bands + band]);
                            assert!(
                                (value - want).abs() <= f64::from_bits(c.bounds[offset + i]),
                                "{} layout {layout} pixel {} band {band}: {value} != {want}",
                                c.name,
                                offset + i
                            );
                            compared += 1;
                        }
                    }
                    let tail = count % 8;
                    let preserve = !((1u8 << tail) - 1);
                    assert_eq!(validity[count / 8] & preserve, 0xa5 & preserve);
                }
            }
            upload(&io.status, c.map_status, &stream);
            let pending = unsafe {
                io.submit(
                    &p,
                    c,
                    stream.raw(),
                    io.map(0, 15, true),
                    (3, 4),
                    (!c.empty).then_some(c.origin),
                    3,
                )
            }
            .unwrap();
            drop(pending);
            assert_eq!(&io.status.to_bytes()[..15], c.status);
        }
    }
    assert!(compared > 0);
    eprintln!(
        "source-pixel-map: {} cases, {compared} compared samples",
        CASES.len()
    );
}

#[test]
#[ignore = "requires a CUDA device"]
fn source_pixel_map_admission_and_context() {
    let context = PrimaryContext::retain(0);
    let stream = Stream::non_blocking();
    let c = &CASES[0];
    let io = Io::new(c, 0);
    let p = prepared(c, context.raw());
    for kind in [0, 1, 2, 3, 6, 7, 8, 9] {
        let mut map = io.map(0, 15, true);
        let mut origin = (3, 4);
        let mut roi = Some(c.origin);
        match kind {
            0 => map.x = ptr::null(),
            1 => map.y_extent -= 1,
            2 => map.x = io.x.at(1).cast(),
            3 => map.x = (usize::MAX - 7) as *const f64,
            6 => map.status_extent = 14,
            7 => origin = (4, 4),
            8 => roi = Some((usize::MAX, 0)),
            _ => map.x_extent += 8,
        }
        let result = unsafe { io.submit(&p, c, stream.raw(), map, origin, roi, 3) };
        if kind == 7 || kind == 8 {
            assert!(matches!(result, Err(Error::InvalidArgument(_))));
        } else {
            assert!(matches!(result, Err(Error::Buffer(_))), "negative {kind}");
        }
    }
    check_driver(unsafe { cuCtxSetCurrent(ptr::null_mut()) }, "clear context");
    let wrong = unsafe {
        io.submit(
            &p,
            c,
            stream.raw(),
            io.map(0, 15, true),
            (3, 4),
            Some(c.origin),
            3,
        )
    };
    context.make_current();
    assert!(matches!(wrong, Err(Error::CudaUnavailable(_))));
    let (first, second) = unsafe { super::super::context_restore_tests::two_contexts() };
    let drift = unsafe {
        io.submit(
            &p,
            c,
            stream.raw(),
            io.map(0, 15, true),
            (3, 4),
            Some(c.origin),
            3,
        )
    };
    for handle in [second, first] {
        check_driver(
            unsafe { super::super::context_restore_tests::cu_ctx_destroy(handle) },
            "destroy temporary context",
        );
    }
    context.make_current();
    assert!(matches!(drift, Err(Error::CudaUnavailable(_))));
}

#[test]
#[ignore = "requires a CUDA device and deliberately provokes an API error"]
fn native_affine_enqueue_failure_cleanup() {
    let _context = PrimaryContext::retain(0);
    let stream = Stream::non_blocking();
    let io = Io::new(&CASES[0], 0);
    let mut params: Params = unsafe { std::mem::zeroed() };
    params.source = io.source.pointer;
    params.destination = io.destination.pointer;
    params.source_width = 5;
    params.source_height = 3;
    params.destination_width = 5;
    params.destination_height = 3;
    params.bands = 1;
    params.dtype = 1;
    params.source_row_stride = 1;
    params.source_pixel_stride = 1;
    params.source_band_stride = 1;
    params.destination_row_stride = 5;
    params.destination_pixel_stride = 1;
    params.destination_band_stride = 1;
    params.destination_to_source = [0., 1., 0., 0., 0., 1.];
    params.source_compute_route = ComputeRoute::Generic as u32;
    let mut event = ptr::null_mut();
    let mut backend = 0;
    // An invalid copy pitch fails after native event creation, before device access.
    let failed =
        unsafe { cugeo_raster_cuda_enqueue(&params, stream.raw(), &mut event, &mut backend) };
    assert_eq!(
        failed, 12,
        "expected cudaErrorInvalidPitchValue after event creation"
    );
    assert!(event.is_null());
    assert_eq!(backend, 0);
    stream.synchronize();
}
