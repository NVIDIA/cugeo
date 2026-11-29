// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

#[link(name = "cudart")]
extern "C" {
    fn cudaMemGetInfo(free: *mut usize, total: *mut usize) -> c_int;
}

type Merge = unsafe extern "C" fn(*const u8, *mut u8, usize, usize, *mut c_void) -> c_int;
type Summarize =
    unsafe extern "C" fn(*const f32, *const u8, *const u8, usize, *mut u64, *mut c_void) -> c_int;

/// Complete packed Float32 planes, byte statuses and LSB-first validity on one
/// borrowed context/stream. Buffers remain live through downstream submissions;
/// drop drains this stream before releasing them. Export requires completion.
struct DeviceResult<'a> {
    stream: &'a Stream,
    _context: &'a PrimaryContext,
    pixels: [DeviceBuffer; 2],
    status: [DeviceBuffer; 2],
    validity: [DeviceBuffer; 2],
    count: usize,
    complete: bool,
}
impl<'a> DeviceResult<'a> {
    fn new(count: usize, context: &'a PrimaryContext, stream: &'a Stream) -> Self {
        Self {
            stream,
            _context: context,
            pixels: std::array::from_fn(|_| DeviceBuffer::new(count.checked_mul(4).unwrap())),
            status: std::array::from_fn(|_| DeviceBuffer::new(count)),
            validity: std::array::from_fn(|_| DeviceBuffer::new(count.div_ceil(8))),
            count,
            complete: false,
        }
    }
    fn finish(&mut self) {
        self.stream.synchronize();
        self.complete = true;
    }
    fn bytes(&self) -> usize {
        self.pixels
            .iter()
            .chain(&self.status)
            .chain(&self.validity)
            .map(|b| b.bytes)
            .sum()
    }
    fn summarize(&self, helper: Summarize) -> [[u64; 4]; 2] {
        assert!(self.complete);
        let summary = DeviceBuffer::new(10 * 8);
        check_runtime(
            unsafe { cudaMemsetAsync(summary.pointer, 0, summary.bytes, self.stream.as_ptr()) },
            "clear downstream summary",
        );
        for mode in 0..2 {
            check_runtime(
                unsafe {
                    helper(
                        self.pixels[mode].pointer.cast(),
                        self.status[mode].pointer.cast(),
                        self.validity[mode].pointer.cast(),
                        self.count,
                        summary.at(mode * 5 * 8).cast(),
                        self.stream.as_ptr(),
                    )
                },
                "consume resident pixels/status/validity on device",
            );
        }
        self.stream.synchronize();
        let mut host = [0u64; 10];
        summary.copy_to(&mut host);
        std::array::from_fn(|mode| {
            assert_eq!(
                host[mode * 5 + 4],
                0,
                "resident payload/status/validity invariant"
            );
            let counts: [u64; 4] = host[mode * 5..mode * 5 + 4].try_into().unwrap();
            assert_eq!(counts.iter().sum::<u64>(), self.count as u64);
            counts
        })
    }
    fn export(&self, root: &std::path::Path, width: usize, height: usize) {
        assert!(self.complete);
        assert_eq!(width.checked_mul(height), Some(self.count));
        for (mode, name) in ["nearest", "bilinear"].iter().enumerate() {
            for (buffer, suffix, dtype, shape) in [
                (&self.pixels[mode], "", "<f4", vec![height, width]),
                (&self.status[mode], "-status", "|u1", vec![height, width]),
                (
                    &self.validity[mode],
                    "-validity",
                    "|u1",
                    vec![self.count.div_ceil(8)],
                ),
            ] {
                let bytes = buffer.to_bytes();
                sink(root, &format!("{name}{suffix}"), dtype, &shape)
                    .write_all(&bytes)
                    .unwrap();
            }
        }
    }
}
impl Drop for DeviceResult<'_> {
    fn drop(&mut self) {
        self.stream.synchronize();
    }
}

pub(super) fn run() {
    let started = Instant::now();
    let adapter = Adapter::new();
    let processing_range = adapter.range("device-resident processing");
    let root = PathBuf::from(std::env::var_os("CUGEO_FULL_PACKET").unwrap());
    let [sw, sh, gw, gh, dw, dh, rows, _threads]: [usize; 8] =
        numbers("CUGEO_FULL_SHAPE").try_into().unwrap();
    assert!([sw, sh, gw, gh, dw, dh, rows].iter().all(|&v| v > 0));
    let count = dw.checked_mul(dh).expect("destination extent overflows");
    let source_count = sw.checked_mul(sh).expect("source extent overflows");
    let grid_count = gw.checked_mul(gh).expect("geometry extent overflows");
    let capacity = dw.checked_mul(rows.min(dh)).unwrap();
    let xy_bytes = count.checked_mul(8).expect("coordinate extent overflows");
    let source_bytes = source_count
        .checked_mul(4)
        .expect("source byte extent overflows");
    let gt: [f64; 6] = numbers("CUGEO_FULL_GT").try_into().unwrap();
    let reg: [f64; 4] = numbers("CUGEO_FULL_REG").try_into().unwrap();
    let epsg: u32 = std::env::var("CUGEO_FULL_EPSG").unwrap().parse().unwrap();
    let diagnostics = std::env::var("CUGEO_FULL_DIAGNOSTICS").as_deref() != Ok("0");
    let verify = std::env::var("CUGEO_FULL_VERIFY_SOURCE").as_deref() != Ok("0");
    let longitude = read_f64(&root.join("longitude.npy"), grid_count);
    let latitude = read_f64(&root.join("latitude.npy"), grid_count);
    let crs = Crs::from_epsg(4326).unwrap();
    let geometry = GeolocationGrid::new(
        Coordinates::Dense {
            x: CoordinateView::from_slice(&longitude, gw, gh, gw.checked_mul(8).unwrap(), 8)
                .unwrap(),
            y: CoordinateView::from_slice(&latitude, gw, gh, gw.checked_mul(8).unwrap(), 8)
                .unwrap(),
        },
        sw,
        sh,
        &crs,
        Registration::new([reg[0], reg[1]], [reg[2], reg[3]], convention()).unwrap(),
        Some(-32768.),
    )
    .unwrap();
    let cells = cells(geometry);
    let cell_bytes = cells.len().checked_mul(size_of::<Cell>()).unwrap().max(1);
    let known_bytes = [
        cell_bytes,
        xy_bytes,
        xy_bytes,
        count,
        count,
        56,
        source_bytes,
        count.checked_mul(10).unwrap(),
        count.div_ceil(8).checked_mul(2).unwrap(),
        capacity.div_ceil(8).checked_mul(2).unwrap(),
        if diagnostics {
            xy_bytes.checked_mul(2).unwrap()
        } else {
            0
        },
    ]
    .into_iter()
    .try_fold(0usize, usize::checked_add)
    .expect("device workspace extent overflows");
    let context = PrimaryContext::retain(0);
    let stream = Stream::non_blocking();
    let mut free = 0;
    let mut total = 0;
    check_runtime(
        unsafe { cudaMemGetInfo(&mut free, &mut total) },
        "query device memory capacity",
    );
    assert!(known_bytes <= free, "resource exhaustion: known device allocations require {known_bytes} bytes, available {free}; codec/projector storage additional and opaque");
    let device_cells = adapter.prepare_inverse(&cells, stream.as_ptr()).unwrap();
    let known_bytes = known_bytes - cell_bytes + device_cells.bytes;
    let x = DeviceBuffer::new(xy_bytes);
    let y = DeviceBuffer::new(xy_bytes);
    let raw_status = DeviceBuffer::new(count);
    let map_status = DeviceBuffer::new(count);
    let inverse_counts = DeviceBuffer::new(56);
    let source_gpu = DeviceBuffer::new(source_bytes);
    let mut result = DeviceResult::new(count, &context, &stream);
    let tile_validity: [DeviceBuffer; 2] =
        std::array::from_fn(|_| DeviceBuffer::new(capacity.div_ceil(8)));
    let query = diagnostics.then(|| [DeviceBuffer::new(xy_bytes), DeviceBuffer::new(xy_bytes)]);
    let stage = CoordinateStage::between(&format!("EPSG:{epsg}"), "EPSG:4326", context.raw(), count)
        .unwrap();
    let plans = [Interpolation::Nearest, Interpolation::Bilinear].map(|interpolation| {
        Arc::new(
            AffinePlan::new(
                sw,
                sh,
                dw,
                dh,
                1,
                DataType::F32,
                [0., 1., 0., 0., 0., 1.],
                WarpOptions {
                    nodata_policy: crate::warp::NodataPolicy::AnyBand,
                    invalid_output_policy: crate::warp::InvalidOutputPolicy::Fill,
                    interpolation,
                    source_nodata: Some(0.),
                    output_fill: 0.,
                },
            )
            .unwrap(),
        )
    });
    let samplers = plans
        .each_ref()
        .map(|p| cuda::Prepared::new(Arc::clone(p), context.raw()).unwrap());
    let merge: Merge =
        unsafe { std::mem::transmute(adapter._helpers.symbol("cugeo_local_ortho_merge_validity")) };
    let summarize: Summarize =
        unsafe { std::mem::transmute(adapter._helpers.symbol("cugeo_local_ortho_summarize")) };
    let projection_events: [Event; 2] = std::array::from_fn(|_| Event::new());
    let mut tile_events = Vec::new();
    let mut sampling = Vec::new();
    let _drain = Drain(&stream);
    let mut free_after_prepare = 0;
    check_runtime(
        unsafe { cudaMemGetInfo(&mut free_after_prepare, &mut total) },
        "query prepared memory snapshot",
    );
    for buffer in [&inverse_counts, &result.validity[0], &result.validity[1]] {
        check_runtime(
            unsafe { cudaMemsetAsync(buffer.pointer, 0, buffer.bytes, stream.as_ptr()) },
            "clear resident counters/masks",
        );
    }
    let prepare_seconds = started.elapsed().as_secs_f64();
    let decode_tick = Instant::now();
    {
        let _range = adapter.range("native JPEG2000 decode and exact DN cast");
        let path = PathBuf::from(
            std::env::var_os("CUGEO_FULL_JP2").expect("CUDA route requires native JP2"),
        );
        #[cfg(feature = "nvjpeg2k")]
        super::super::native_decode::decode(
            &path,
            &source_gpu,
            None,
            sw,
            sh,
            context.raw(),
            &stream,
        );
        #[cfg(not(feature = "nvjpeg2k"))]
        panic!("native CUDA route needs nvjpeg2k: {path:?}");
    }
    let decode_seconds = decode_tick.elapsed().as_secs_f64();
    projection_events[0].record(&stream);
    cuda::generate_grid_coordinates(
        x.pointer.cast(),
        y.pointer.cast(),
        dw,
        dh,
        (0, 0),
        gt,
        stream.raw(),
    )
    .unwrap();
    let mut projection = {
        let _range = adapter.range("GPU destination projection");
        stage.as_ref().map(|stage| {
            stage
                .enqueue(
                    x.pointer.cast(),
                    y.pointer.cast(),
                    xy_bytes,
                    raw_status.pointer.cast(),
                    count,
                    stream.raw(),
                    "resident CUDA ortho",
                )
                .unwrap()
        })
    };
    if stage.is_none() {
        check_runtime(
            unsafe { cudaMemsetAsync(raw_status.pointer, 0, count, stream.as_ptr()) },
            "identity projection status",
        );
    }
    projection_events[1].record(&stream);
    if let Some(query) = &query {
        for (to, from) in query.iter().zip([&x, &y]) {
            check_runtime(
                unsafe { cudaMemcpyAsync(to.pointer, from.pointer, xy_bytes, 3, stream.as_ptr()) },
                "retain diagnostic query",
            );
        }
    }
    let enqueue_tick = Instant::now();
    for top in (0..dh).step_by(rows) {
        let height = rows.min(dh - top);
        let n = dw.checked_mul(height).unwrap();
        let offset = top.checked_mul(dw).unwrap();
        assert!(offset.checked_add(n).unwrap() <= count);
        let sx = x.at(offset * 8).cast();
        let sy = y.at(offset * 8).cast();
        let raw = raw_status.at(offset).cast();
        let codes = map_status.at(offset).cast();
        let events: [Event; 4] = std::array::from_fn(|_| Event::new());
        events[0].record(&stream);
        {
            let _range = adapter.range("GPU geolocation inverse and status classification");
            check_runtime(
                unsafe {
                    (adapter.inverse)(device_cells.pointer.cast(), sx, sy, raw, n, stream.as_ptr())
                },
                "resident inverse",
            );
            check_runtime(
                unsafe {
                    (adapter.status)(
                        raw,
                        codes,
                        n,
                        inverse_counts.pointer.cast(),
                        stream.as_ptr(),
                    )
                },
                "resident inverse status",
            );
        }
        events[1].record(&stream);
        for mode in 0..2 {
            let _range = adapter.range(if mode == 0 {
                "GPU nearest sampling"
            } else {
                "GPU bilinear sampling"
            });
            check_runtime(
                unsafe {
                    cudaMemsetAsync(
                        tile_validity[mode].pointer,
                        0,
                        n.div_ceil(8),
                        stream.as_ptr(),
                    )
                },
                "clear tile validity",
            );
            sampling.push(
                unsafe {
                    samplers[mode].enqueue_coordinate_map_roi(
                        source_gpu.pointer,
                        source_gpu.bytes,
                        sw,
                        sh,
                        sw * 4,
                        4,
                        4,
                        result.pixels[mode].at(offset * 4),
                        n * 4,
                        dw,
                        height,
                        dw * 4,
                        4,
                        4,
                        ptr::null(),
                        0,
                        tile_validity[mode].pointer.cast(),
                        n.div_ceil(8),
                        result.status[mode].at(offset).cast(),
                        n,
                        (0, top),
                        Some((0, 0)),
                        stream.raw(),
                        cuda::SourcePixelMap {
                            completion_event: 0,
                            x: sx,
                            x_extent: n * 8,
                            y: sy,
                            y_extent: n * 8,
                            status: codes,
                            status_extent: n,
                        },
                    )
                }
                .unwrap(),
            );
            check_runtime(
                unsafe {
                    merge(
                        tile_validity[mode].pointer.cast(),
                        result.validity[mode].pointer.cast(),
                        offset,
                        n,
                        stream.as_ptr(),
                    )
                },
                "merge global validity bits",
            );
            events[2 + mode].record(&stream);
        }
        tile_events.push(events);
    }
    let enqueue_seconds = enqueue_tick.elapsed().as_secs_f64();
    result.finish();
    let processing_seconds = started.elapsed().as_secs_f64();
    drop(processing_range);
    let mut free_after_completion = 0;
    check_runtime(
        unsafe { cudaMemGetInfo(&mut free_after_completion, &mut total) },
        "query completed memory snapshot",
    );
    if let Some(projection) = &mut projection {
        assert!(projection.finish(false).unwrap());
    }
    for execution in &mut sampling {
        assert!(execution.query().unwrap());
        execution.close_current().unwrap();
    }
    let mut device_seconds = [
        projection_events[0].seconds_until(&projection_events[1]),
        0.,
        0.,
        0.,
    ];
    for events in &tile_events {
        for k in 0..3 {
            device_seconds[1 + k] += events[k].seconds_until(&events[k + 1]);
        }
    }
    let export_tick = Instant::now();
    let counts = {
        let _range = adapter.range("downstream resident result summary; outside processing");
        result.summarize(summarize)
    };
    let mut inverse_host = [0u64; 7];
    inverse_counts.copy_to(&mut inverse_host);
    assert_eq!(inverse_host.iter().sum::<u64>(), count as u64);
    assert_eq!(inverse_host[6], 0, "unknown inverse status");
    {
        let _range = adapter.range("host result export and validation; outside processing");
        result.export(&root, dw, dh);
        if verify {
            let expected = fs::read(root.join("source.npy")).unwrap();
            assert_eq!(&expected[..8], b"\x93NUMPY\x01\x00");
            let header = 10 + u16::from_le_bytes(expected[8..10].try_into().unwrap()) as usize;
            assert_eq!(
                source_gpu.to_bytes(),
                expected[header..],
                "full native source decode/cast"
            );
        }
        if let Some(query) = &query {
            let mut sx = vec![0f64; count];
            let mut sy = vec![0f64; count];
            x.copy_to(&mut sx);
            y.copy_to(&mut sy);
            let map = sx
                .iter()
                .zip(&sy)
                .flat_map(|(&x, &y)| [x, y])
                .flat_map(f64::to_le_bytes)
                .collect::<Vec<_>>();
            for name in ["nearest-map", "bilinear-map"] {
                sink(&root, name, "<f8", &[dh, dw, 2])
                    .write_all(&map)
                    .unwrap();
            }
            let raw = raw_status.to_bytes();
            sink(&root, "inverse-status", "|u1", &[dh, dw])
                .write_all(&raw)
                .unwrap();
            let mut qx = vec![0f64; count];
            let mut qy = vec![0f64; count];
            query[0].copy_to(&mut qx);
            query[1].copy_to(&mut qy);
            let mut focused = Vec::new();
            for top in (0..dh).step_by(rows.saturating_mul(16)) {
                let begin = top * dw;
                let end = (top + rows).min(dh) * dw;
                let selected = [
                    Some((begin + end) / 2),
                    raw[begin..end]
                        .iter()
                        .position(|s| *s == 0)
                        .map(|i| begin + i),
                    raw[begin..end]
                        .iter()
                        .rposition(|s| *s == 0)
                        .map(|i| begin + i),
                ];
                for i in selected.into_iter().flatten() {
                    focused.extend_from_slice(&[i as f64, qx[i], qy[i]]);
                }
            }
            super::super::super::npy_f64(
                &root.join("focused-query.npy"),
                &[focused.len() / 3, 3],
                &focused,
            );
        }
    }
    let export_seconds = export_tick.elapsed().as_secs_f64();
    let result_bytes = result.bytes();
    fs::write(root.join("native-run.json"), format!("{{\"complete\":true,\"inverse_route\":\"cuda-local\",\"output_residency\":\"device\",\"processing_seconds\":{processing_seconds},\"host_export_validation_seconds\":{export_seconds},\"pixels\":{count},\"tile_rows\":{rows},\"diagnostics\":{diagnostics},\"source_verified\":{verify},\"counts\":{counts:?},\"inverse_status_counts\":{inverse_host:?},\"cell_count\":{},\"cell_upload_bytes\":{cell_bytes},\"driver_owned_device_bytes\":{known_bytes},\"resident_result_bytes\":{result_bytes},\"device_free_bytes_before_allocations\":{free},\"device_total_bytes\":{total},\"device_free_bytes_after_prepare\":{free_after_prepare},\"device_free_bytes_after_completion\":{free_after_completion},\"transient_u16_decode_bytes\":{},\"foreign_device_bytes\":null,\"raster_prepare_seconds\":{prepare_seconds},\"decode_cast_seconds\":{decode_seconds},\"device_stage_seconds\":{device_seconds:?},\"host_enqueue_seconds\":{enqueue_seconds},\"normal_query_d2h_bytes\":0,\"normal_map_h2d_bytes\":0,\"processing_output_d2h_bytes\":0,\"output_export_d2h_bytes\":{result_bytes},\"aggregate_d2h_bytes\":136,\"source_verification_d2h_bytes\":{},\"diagnostic_map_d2h_bytes\":{},\"diagnostic_query_d2h_bytes\":{},\"wall_seconds\":{}}}", cells.len(), source_count * 2, if verify {source_bytes} else {0}, if diagnostics {xy_bytes * 2} else {0}, if diagnostics {xy_bytes * 2} else {0}, started.elapsed().as_secs_f64())).unwrap();
}

#[test]
#[ignore = "on-demand CUDA result ownership, masks and partial tile qualification"]
fn native_ortho_resident_masks() {
    let adapter = Adapter::new();
    let merge: Merge =
        unsafe { std::mem::transmute(adapter._helpers.symbol("cugeo_local_ortho_merge_validity")) };
    let summarize: Summarize =
        unsafe { std::mem::transmute(adapter._helpers.symbol("cugeo_local_ortho_summarize")) };
    let context = PrimaryContext::retain(0);
    let stream = Stream::non_blocking();
    assert_ne!(stream.raw(), 0);
    let (width, height) = (19usize, 17usize);
    let count = width * height;
    let source: Vec<f32> = (0..count)
        .map(|i| if i % 23 == 0 { 0. } else { (i + 1) as f32 })
        .collect();
    let mut source_bits = vec![0u8; count.div_ceil(8)];
    for i in 0..count {
        if i % 13 != 0 {
            source_bits[i / 8] |= 1 << (i % 8);
        }
    }
    let x: Vec<f64> = (0..count)
        .map(|i| {
            if i % 11 == 0 {
                -1.
            } else {
                (i % width) as f64 + 0.5
            }
        })
        .collect();
    let y: Vec<f64> = (0..count).map(|i| (i / width) as f64 + 0.5).collect();
    let map_codes: Vec<u8> = (0..count)
        .map(|i| if i % 17 == 0 { 3 } else { 0 })
        .collect();
    let expected_codes: Vec<u8> = (0..count)
        .map(|i| {
            if map_codes[i] != 0 {
                3
            } else if x[i] < 0. {
                1
            } else if source[i] == 0. || i % 13 == 0 {
                2
            } else {
                0
            }
        })
        .collect();
    let expected_pixels: Vec<f32> = (0..count)
        .map(|i| {
            if expected_codes[i] == 0 {
                source[i]
            } else {
                0.
            }
        })
        .collect();
    assert!((0..4).all(|code| expected_codes.contains(&code)));
    let pixels = DeviceBuffer::new(count * 4);
    let source_mask = DeviceBuffer::new(source_bits.len());
    let map_x = DeviceBuffer::new(count * 8);
    let map_y = DeviceBuffer::new(count * 8);
    let map_status = DeviceBuffer::new(count);
    let _drain = Drain(&stream);
    super::super::prefix(&pixels, &source, &stream);
    super::super::prefix(&source_mask, &source_bits, &stream);
    super::super::prefix(&map_x, &x, &stream);
    super::super::prefix(&map_y, &y, &stream);
    super::super::prefix(&map_status, &map_codes, &stream);
    for rows in [3, height] {
        let plans = [Interpolation::Nearest, Interpolation::Bilinear].map(|interpolation| {
            Arc::new(
                AffinePlan::new(
                    width,
                    height,
                    width,
                    height,
                    1,
                    DataType::F32,
                    [0., 1., 0., 0., 0., 1.],
                    WarpOptions {
                        nodata_policy: crate::warp::NodataPolicy::AnyBand,
                        invalid_output_policy: crate::warp::InvalidOutputPolicy::Fill,
                        interpolation,
                        source_nodata: Some(0.),
                        output_fill: 0.,
                    },
                )
                .unwrap(),
            )
        });
        let samplers = plans
            .each_ref()
            .map(|p| cuda::Prepared::new(Arc::clone(p), context.raw()).unwrap());
        let mut result = DeviceResult::new(count, &context, &stream);
        let tiles: [DeviceBuffer; 2] =
            std::array::from_fn(|_| DeviceBuffer::new((rows * width).div_ceil(8)));
        let mut executions = Vec::new();
        let _drain = Drain(&stream);
        for buffer in &result.validity {
            check_runtime(
                unsafe { cudaMemsetAsync(buffer.pointer, 0xa5, buffer.bytes, stream.as_ptr()) },
                "initialize owned bitmap",
            );
        }
        for top in (0..height).step_by(rows) {
            let h = rows.min(height - top);
            let n = h * width;
            let offset = top * width;
            for mode in 0..2 {
                check_runtime(
                    unsafe {
                        cudaMemsetAsync(tiles[mode].pointer, 0, tiles[mode].bytes, stream.as_ptr())
                    },
                    "clear synthetic tile mask",
                );
                executions.push(
                    unsafe {
                        samplers[mode].enqueue_coordinate_map_roi(
                            pixels.pointer,
                            pixels.bytes,
                            width,
                            height,
                            width * 4,
                            4,
                            4,
                            result.pixels[mode].at(offset * 4),
                            n * 4,
                            width,
                            h,
                            width * 4,
                            4,
                            4,
                            source_mask.pointer.cast(),
                            source_mask.bytes,
                            tiles[mode].pointer.cast(),
                            n.div_ceil(8),
                            result.status[mode].at(offset).cast(),
                            n,
                            (0, top),
                            Some((0, 0)),
                            stream.raw(),
                            cuda::SourcePixelMap {
                                completion_event: 0,
                                x: map_x.at(offset * 8).cast(),
                                x_extent: n * 8,
                                y: map_y.at(offset * 8).cast(),
                                y_extent: n * 8,
                                status: map_status.at(offset).cast(),
                                status_extent: n,
                            },
                        )
                    }
                    .unwrap(),
                );
                check_runtime(
                    unsafe {
                        merge(
                            tiles[mode].pointer.cast(),
                            result.validity[mode].pointer.cast(),
                            offset,
                            n,
                            stream.as_ptr(),
                        )
                    },
                    "merge synthetic tile validity",
                );
            }
        }
        result.finish();
        for execution in &mut executions {
            execution.close_current().unwrap();
        }
        result.summarize(summarize);
        for mode in 0..2 {
            let mut actual = vec![0f32; count];
            result.pixels[mode].copy_to(&mut actual);
            assert_eq!(
                actual, expected_pixels,
                "identity samples with nodata, source mask and coordinate failures"
            );
            assert_eq!(result.status[mode].to_bytes(), expected_codes);
            let bits = result.validity[mode].to_bytes();
            for i in 0..count {
                assert_eq!(
                    (bits[i / 8] >> (i % 8)) & 1,
                    u8::from(expected_codes[i] == 0)
                );
            }
            for i in count..bits.len() * 8 {
                assert_eq!((bits[i / 8] >> (i % 8)) & 1, (0xa5 >> (i % 8)) & 1);
            }
        }
    }
}

#[cfg(feature = "nvjpeg2k")]
mod session {
    include!("session_driver.rs");
}

#[test]
#[cfg(feature = "nvjpeg2k")]
#[ignore = "on-demand ordered full-band session and CUDA device required"]
fn native_ortho_session() {
    session::run();
}

mod warp {
    include!("warp_driver.rs");
}
