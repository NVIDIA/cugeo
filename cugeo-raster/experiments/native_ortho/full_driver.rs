// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::{
    completion, search, AxisSample, CoordinateStage, CoordinateView, Coordinates, GeolocationGrid,
    Registration, RegistrationConvention, State,
};
use super::{npy, read_f64, upload};
use crate::cuda::test_runtime::{
    check_runtime, cudaMemcpyAsync, DeviceBuffer, PrimaryContext, Stream,
    CUDA_MEMCPY_HOST_TO_DEVICE,
};
use crate::{cuda, AffinePlan, Crs, DataType, Interpolation, WarpOptions};
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
    ptr,
    sync::Arc,
    time::Instant,
};

fn numbers<T: std::str::FromStr>(name: &str) -> Vec<T>
where
    T::Err: std::fmt::Debug,
{
    std::env::var(name)
        .unwrap()
        .split(',')
        .map(|s| s.parse().unwrap())
        .collect()
}
fn convention() -> RegistrationConvention {
    if std::env::var("CUGEO_FULL_CENTER").as_deref() == Ok("1") {
        RegistrationConvention::PixelCenter
    } else {
        RegistrationConvention::PixelCorner
    }
}
fn sink(root: &Path, name: &str, dtype: &str, shape: &[usize]) -> fs::File {
    let path = root.join(format!("{name}.npy"));
    npy(&path, dtype, shape, &[]);
    fs::OpenOptions::new().append(true).open(path).unwrap()
}
fn prefix<T>(device: &DeviceBuffer, values: &[T], stream: &Stream) {
    assert!(std::mem::size_of_val(values) <= device.bytes);
    check_runtime(
        unsafe {
            cudaMemcpyAsync(
                device.pointer,
                values.as_ptr().cast(),
                std::mem::size_of_val(values),
                CUDA_MEMCPY_HOST_TO_DEVICE,
                stream.as_ptr(),
            )
        },
        "upload tile",
    );
}
fn classify(state: State) -> (u8, Option<[AxisSample; 2]>) {
    match state {
        State::Sample(axes) => (0, Some(axes)),
        State::Absent | State::Outside => (1, None),
        State::Ambiguous | State::Unresolved(_) => (3, None),
    }
}

#[test]
#[ignore = "full authentic input packet and CUDA device required"]
fn native_ortho_full_band() {
    match std::env::var("CUGEO_FULL_INVERSE").as_deref() {
        Ok("cuda") => return native_cuda::run(),
        Ok("cpu") => (),
        _ => panic!("select CUGEO_FULL_INVERSE=cpu or cuda explicitly"),
    }
    let start = Instant::now();
    let root = PathBuf::from(std::env::var_os("CUGEO_FULL_PACKET").unwrap());
    let [sw, sh, gw, gh, dw, dh, rows, threads]: [usize; 8] =
        numbers("CUGEO_FULL_SHAPE").try_into().unwrap();
    assert!([sw, sh, gw, gh, dw, dh, rows, threads]
        .iter()
        .all(|&n| n > 0));
    let gt: [f64; 6] = numbers("CUGEO_FULL_GT").try_into().unwrap();
    let reg: [f64; 4] = numbers("CUGEO_FULL_REG").try_into().unwrap();
    let epsg: u32 = std::env::var("CUGEO_FULL_EPSG").unwrap().parse().unwrap();
    let longitude = read_f64(&root.join("longitude.npy"), gw * gh);
    let latitude = read_f64(&root.join("latitude.npy"), gw * gh);
    let diagnostics = std::env::var("CUGEO_FULL_DIAGNOSTICS").as_deref() != Ok("0");
    let verify = std::env::var("CUGEO_FULL_VERIFY_SOURCE").as_deref() != Ok("0");
    let native = std::env::var_os("CUGEO_FULL_JP2");
    assert!(native.is_some() || verify);
    let source = (verify || native.is_none()).then(|| fs::read(root.join("source.npy")).unwrap());
    let expected = source.as_ref().map(|source| {
        assert_eq!(&source[..8], b"\x93NUMPY\x01\x00");
        let header = 10 + u16::from_le_bytes(source[8..10].try_into().unwrap()) as usize;
        assert_eq!(source.len() - header, sw * sh * 4);
        &source[header..]
    });
    let raster_prepare_tick = Instant::now();
    let crs = Crs::from_epsg(4326).unwrap();
    let geometry = GeolocationGrid::new(
        Coordinates::Dense {
            x: CoordinateView::from_slice(&longitude, gw, gh, gw * 8, 8).unwrap(),
            y: CoordinateView::from_slice(&latitude, gw, gh, gw * 8, 8).unwrap(),
        },
        sw,
        sh,
        &crs,
        Registration::new([reg[0], reg[1]], [reg[2], reg[3]], convention()).unwrap(),
        Some(-32768.),
    )
    .unwrap();
    let prepared = search::Prepared::new(geometry).unwrap();
    let make_plan = |interpolation| {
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
    };
    let plans = [
        make_plan(Interpolation::Nearest),
        make_plan(Interpolation::Bilinear),
    ];
    let context = PrimaryContext::retain(0);
    let stream = Stream::non_blocking();
    let capacity = dw * rows.min(dh);
    let x = DeviceBuffer::new(capacity * 8);
    let y = DeviceBuffer::new(capacity * 8);
    let cs = DeviceBuffer::new(capacity);
    let source_gpu = DeviceBuffer::new(sw * sh * 4);
    let decode_tick = Instant::now();
    if let Some(path) = native {
        #[cfg(feature = "nvjpeg2k")]
        native_decode::decode(
            Path::new(&path),
            &source_gpu,
            expected,
            sw,
            sh,
            context.raw(),
            &stream,
        );
        #[cfg(not(feature = "nvjpeg2k"))]
        panic!("native JPEG2000 requested without nvjpeg2k: {path:?}");
    } else {
        upload(&source_gpu, expected.unwrap(), &stream);
    }
    let decode_seconds = decode_tick.elapsed().as_secs_f64();
    let destination = DeviceBuffer::new(capacity * 4);
    let status = DeviceBuffer::new(capacity);
    let validity = DeviceBuffer::new(capacity.div_ceil(8));
    let stage = CoordinateStage::between(&format!("EPSG:{epsg}"), "EPSG:4326", context.raw(), capacity)
        .unwrap()
        .unwrap();
    let samplers = plans
        .each_ref()
        .map(|p| cuda::Prepared::new(Arc::clone(p), context.raw()).unwrap());
    let mut outputs = [
        sink(&root, "nearest", "<f4", &[dh, dw]),
        sink(&root, "bilinear", "<f4", &[dh, dw]),
    ];
    let mut statuses = [
        sink(&root, "nearest-status", "|u1", &[dh, dw]),
        sink(&root, "bilinear-status", "|u1", &[dh, dw]),
    ];
    let mut maps = diagnostics.then(|| {
        [
            sink(&root, "nearest-map", "<f8", &[dh, dw, 2]),
            sink(&root, "bilinear-map", "<f8", &[dh, dw, 2]),
        ]
    });
    let mut errors = diagnostics.then(|| sink(&root, "bilinear-error", "<f8", &[dh, dw, 2, 2]));
    let mut counts = [[0u64; 4]; 2];
    let mut focused = Vec::new();
    let mut projection_seconds = 0.;
    let mut inverse_seconds = 0.;
    let mut sample_seconds = 0.;
    let mut map_cuda_seconds = 0.;
    let mut download_write_seconds = 0.;
    let mut download_check_seconds = 0.;
    let mut npy_write_seconds = 0.;
    let setup_seconds = start.elapsed().as_secs_f64();
    let raster_prepare_seconds = raster_prepare_tick.elapsed().as_secs_f64() - decode_seconds;
    for top in (0..dh).step_by(rows) {
        let height = rows.min(dh - top);
        let n = dw * height;
        let tick = Instant::now();
        cuda::generate_grid_coordinates(
            x.pointer.cast(),
            y.pointer.cast(),
            dw,
            height,
            (0, top),
            gt,
            stream.raw(),
        )
        .unwrap();
        let mut execution = stage
            .enqueue(
                x.pointer.cast(),
                y.pointer.cast(),
                n * 8,
                cs.pointer.cast(),
                n,
                stream.raw(),
                "full native ortho",
            )
            .unwrap();
        assert!(execution.finish(true).unwrap());
        drop(execution);
        let mut qx = vec![0.; capacity];
        let mut qy = vec![0.; capacity];
        x.copy_to(&mut qx);
        y.copy_to(&mut qy);
        let projection_status = cs.to_bytes();
        projection_seconds += tick.elapsed().as_secs_f64();
        let tick = Instant::now();
        let chunk = n.div_ceil(threads);
        let results = std::thread::scope(|scope| {
            let mut jobs = Vec::new();
            for first in (0..n).step_by(chunk) {
                let end = n.min(first + chunk);
                let prepared = &prepared;
                let plans = &plans;
                let qx = &qx;
                let qy = &qy;
                let ps = &projection_status;
                jobs.push(
                    std::thread::Builder::new()
                        .stack_size(8 * 1024 * 1024)
                        .spawn_scoped(scope, move || {
                            let mut values = Vec::with_capacity(end - first);
                            for i in first..end {
                                if ps[i] != 0 {
                                    values.push([(3, None); 2]);
                                    continue;
                                }
                                let search = prepared.query([qx[i], qy[i]]).unwrap();
                                let complete = completion::complete(search, &plans[1]);
                                let bilinear = classify(complete.state);
                                let nearest = if let Some(w) = complete.witness {
                                    classify(
                                        completion::complete(
                                            search::SearchResult::Unique(w),
                                            &plans[0],
                                        )
                                        .state,
                                    )
                                } else {
                                    bilinear
                                };
                                values.push([nearest, bilinear]);
                            }
                            values
                        })
                        .unwrap(),
                );
            }
            jobs.into_iter()
                .flat_map(|job| job.join().unwrap())
                .collect::<Vec<_>>()
        });
        inverse_seconds += tick.elapsed().as_secs_f64();
        if (top / rows) % 16 == 0 {
            let mut selected = vec![n / 2];
            if let Some(i) = results.iter().position(|v| v[1].0 == 0) {
                selected.push(i);
            }
            if let Some(i) = results.iter().rposition(|v| v[1].0 == 0) {
                selected.push(i);
            }
            selected.sort_unstable();
            selected.dedup();
            for i in selected {
                focused.extend_from_slice(&[(top * dw + i) as f64, qx[i], qy[i]]);
            }
        }
        let tick = Instant::now();
        for mode in 0..2 {
            let sample_tick = Instant::now();
            let mut sx = Vec::with_capacity(n);
            let mut sy = Vec::with_capacity(n);
            let mut ms = Vec::with_capacity(n);
            let mut map = Vec::with_capacity(if diagnostics { n * 16 } else { 0 });
            let mut err = Vec::with_capacity(if diagnostics { n * 32 } else { 0 });
            for pixel in &results {
                let (s, axes) = pixel[mode];
                ms.push(s);
                let coordinates = axes.map(|a| a.map(|v| v.coordinate)).unwrap_or([0.; 2]);
                sx.push(coordinates[0]);
                sy.push(coordinates[1]);
                if diagnostics {
                    for v in coordinates {
                        map.extend_from_slice(&v.to_le_bytes());
                    }
                }
                if diagnostics && mode == 1 {
                    for axis in 0..2 {
                        let e = axes
                            .map(|a| [a[axis].error.lo, a[axis].error.hi])
                            .unwrap_or([0.; 2]);
                        for v in e {
                            err.extend_from_slice(&v.to_le_bytes());
                        }
                    }
                }
            }
            prefix(&x, &sx, &stream);
            prefix(&y, &sy, &stream);
            prefix(&cs, &ms, &stream);
            let bits = vec![0u8; n.div_ceil(8)];
            prefix(&validity, &bits, &stream);
            let mut execution = unsafe {
                samplers[mode].enqueue_coordinate_map_roi(
                    source_gpu.pointer,
                    source_gpu.bytes,
                    sw,
                    sh,
                    sw * 4,
                    4,
                    4,
                    destination.pointer,
                    n * 4,
                    dw,
                    height,
                    dw * 4,
                    4,
                    4,
                    ptr::null(),
                    0,
                    validity.pointer.cast(),
                    n.div_ceil(8),
                    status.pointer.cast(),
                    n,
                    (0, top),
                    Some((0, 0)),
                    stream.raw(),
                    cuda::SourcePixelMap {
                        x: x.pointer.cast(),
                        x_extent: n * 8,
                        y: y.pointer.cast(),
                        y_extent: n * 8,
                        status: cs.pointer.cast(),
                        status_extent: n,
                    },
                )
            }
            .unwrap();
            execution.wait().unwrap();
            execution.close_current().unwrap();
            map_cuda_seconds += sample_tick.elapsed().as_secs_f64();
            let output_tick = Instant::now();
            let pixels = destination.to_bytes();
            let codes = status.to_bytes();
            let bits = validity.to_bytes();
            for i in 0..n {
                assert!(codes[i] < 4);
                assert_eq!((bits[i / 8] >> (i % 8)) & 1, u8::from(codes[i] == 0));
                counts[mode][codes[i] as usize] += 1;
            }
            download_check_seconds += output_tick.elapsed().as_secs_f64();
            let write_tick = Instant::now();
            outputs[mode].write_all(&pixels[..n * 4]).unwrap();
            statuses[mode].write_all(&codes[..n]).unwrap();
            if let Some(maps) = maps.as_mut() {
                maps[mode].write_all(&map).unwrap();
            }
            if let Some(errors) = errors.as_mut().filter(|_| mode == 1) {
                errors.write_all(&err).unwrap();
            }
            npy_write_seconds += write_tick.elapsed().as_secs_f64();
            download_write_seconds += output_tick.elapsed().as_secs_f64();
        }
        sample_seconds += tick.elapsed().as_secs_f64();
        let elapsed = start.elapsed().as_secs_f64();
        eprintln!(
            "FULL progress rows={}/{} pixels={} elapsed={:.3} inverse={:.3} rate={:.1} counts={:?}",
            top + height,
            dh,
            (top + height) * dw,
            elapsed,
            inverse_seconds,
            (top + height) as f64 * dw as f64 / elapsed,
            counts
        );
        fs::write(root.join("progress.json"),format!("{{\"rows\":{},\"height\":{dh},\"pixels\":{},\"wall_seconds\":{elapsed},\"inverse_seconds\":{inverse_seconds},\"counts\":{counts:?}}}",top+height,(top+height)*dw)).unwrap();
    }
    super::npy_f64(
        &root.join("focused-query.npy"),
        &[focused.len() / 3, 3],
        &focused,
    );
    fs::write(root.join("native-run.json"),format!("{{\"complete\":true,\"pixels\":{},\"threads\":{threads},\"tile_rows\":{rows},\"diagnostics\":{diagnostics},\"source_verified\":{verify},\"counts\":{counts:?},\"setup_seconds\":{setup_seconds},\"raster_prepare_seconds\":{raster_prepare_seconds},\"decode_cast_seconds\":{decode_seconds},\"projection_seconds\":{projection_seconds},\"cpu_inverse_completion_seconds\":{inverse_seconds},\"map_upload_cuda_sample_seconds\":{map_cuda_seconds},\"download_check_seconds\":{download_check_seconds},\"npy_write_seconds\":{npy_write_seconds},\"download_npy_write_seconds\":{download_write_seconds},\"cuda_sample_download_write_seconds\":{sample_seconds},\"wall_seconds\":{}}}",dw*dh,start.elapsed().as_secs_f64())).unwrap();
}

#[test]
#[ignore = "local native diagnostic input packet and CUDA device required"]
fn native_ortho_diagnose() {
    let root = PathBuf::from(std::env::var_os("CUGEO_FULL_PACKET").unwrap());
    let [sw, sh, gw, gh, _, _, _, _]: [usize; 8] = numbers("CUGEO_FULL_SHAPE").try_into().unwrap();
    let gt: [f64; 6] = numbers("CUGEO_FULL_GT").try_into().unwrap();
    let reg: [f64; 4] = numbers("CUGEO_FULL_REG").try_into().unwrap();
    let at: [usize; 2] = numbers("CUGEO_DIAG_AT").try_into().unwrap();
    let epsg: u32 = std::env::var("CUGEO_FULL_EPSG").unwrap().parse().unwrap();
    let longitude = read_f64(&root.join("longitude.npy"), gw * gh);
    let latitude = read_f64(&root.join("latitude.npy"), gw * gh);
    let crs = Crs::from_epsg(4326).unwrap();
    let geometry = GeolocationGrid::new(
        Coordinates::Dense {
            x: CoordinateView::from_slice(&longitude, gw, gh, gw * 8, 8).unwrap(),
            y: CoordinateView::from_slice(&latitude, gw, gh, gw * 8, 8).unwrap(),
        },
        sw,
        sh,
        &crs,
        Registration::new([reg[0], reg[1]], [reg[2], reg[3]], convention()).unwrap(),
        Some(-32768.),
    )
    .unwrap();
    let context = PrimaryContext::retain(0);
    let stream = Stream::non_blocking();
    let x = DeviceBuffer::new(8);
    let y = DeviceBuffer::new(8);
    let cs = DeviceBuffer::new(1);
    cuda::generate_grid_coordinates(
        x.pointer.cast(),
        y.pointer.cast(),
        1,
        1,
        (at[0], at[1]),
        gt,
        stream.raw(),
    )
    .unwrap();
    let stage = CoordinateStage::between(&format!("EPSG:{epsg}"), "EPSG:4326", context.raw(), 1)
        .unwrap()
        .unwrap();
    let mut e = stage
        .enqueue(
            x.pointer.cast(),
            y.pointer.cast(),
            8,
            cs.pointer.cast(),
            1,
            stream.raw(),
            "diagnose",
        )
        .unwrap();
    e.finish(true).unwrap();
    drop(e);
    let mut qx = [0.];
    let mut qy = [0.];
    x.copy_to(&mut qx);
    y.copy_to(&mut qy);
    let q = [qx[0], qy[0]];
    eprintln!("DIAG at={at:?} q={q:?} bits={:?}", q.map(f64::to_bits));
    let result = search::Prepared::new(geometry).unwrap().query(q).unwrap();
    eprintln!("SEARCH {result:?}");
    for cell in crate::geolocation::cell::Cells::new(geometry).unwrap() {
        let c = cell.unwrap();
        if matches!(
            crate::geolocation::cell::bounds::Bounds::new(&c).query(q),
            crate::geolocation::cell::bounds::Query::Candidate
        ) {
            eprintln!(
                "CELL {:?} affine={:?} bilinear={:?}",
                c.index,
                super::super::affine(&c, q),
                super::super::bilinear::solve(&c, q)
            );
        }
    }
    let p = AffinePlan::new(
        sw,
        sh,
        1,
        1,
        1,
        DataType::F32,
        [0., 1., 0., 0., 0., 1.],
        WarpOptions {
            nodata_policy: crate::warp::NodataPolicy::AnyBand,
            invalid_output_policy: crate::warp::InvalidOutputPolicy::Fill,
            interpolation: Interpolation::Bilinear,
            source_nodata: Some(0.),
            output_fill: 0.,
        },
    )
    .unwrap();
    eprintln!("COMPLETE {:?}", completion::complete(result, &p));
    if let Ok(repeats) = std::env::var("CUGEO_DIAG_REPEAT") {
        let repeats: usize = repeats.parse().unwrap();
        assert!(repeats > 0);
        let prepared = search::Prepared::new(geometry).unwrap();
        let mut query_ns = 0u128;
        let mut completion_ns = 0u128;
        for _ in 0..repeats {
            let t = Instant::now();
            let result = prepared.query(q).unwrap();
            query_ns += t.elapsed().as_nanos();
            let t = Instant::now();
            let result = completion::complete(result, &p);
            completion_ns += t.elapsed().as_nanos();
            assert!(matches!(result.state, State::Sample(_)));
        }
        eprintln!("MICRO actual_query={q:?} repeats={repeats} query_ns={query_ns} completion_ns={completion_ns}");
    }
}

#[cfg(feature = "nvjpeg2k")]
mod native_decode {
    include!("decode.rs");
}

mod native_cuda {
    include!("gpu_driver.rs");
}
