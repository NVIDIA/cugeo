// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::{convention, numbers, read_f64, sink};
use crate::cuda::test_runtime::{
    check_runtime, cudaMemcpyAsync, cudaMemsetAsync, DeviceBuffer, PrimaryContext, Stream,
};
use crate::cugeo_proj::coordinates::CoordinateStage;
use crate::geolocation::cell::{bounds::Bounds, Cells, Outcome};
use crate::geolocation::{CoordinateView, Coordinates, GeolocationGrid, Registration};
use crate::{cuda, AffinePlan, Crs, DataType, Interpolation, WarpOptions};
use std::{
    ffi::{c_char, c_int, c_void, CString},
    fs,
    io::Write,
    mem::size_of,
    path::PathBuf,
    ptr,
    sync::Arc,
    time::Instant,
};

#[repr(C)]
struct Cell {
    nodes: [[f64; 2]; 4],
    parameter_lo: [f64; 2],
    parameter_hi: [f64; 2],
    world_lo: [f64; 2],
    world_hi: [f64; 2],
    source_offset: [f64; 2],
    source_step: [f64; 2],
    index: [u64; 2],
    source_extent: [u64; 2],
    center: u32,
    kind: u32,
}

fn cells(geometry: GeolocationGrid<'_>) -> Vec<Cell> {
    assert_eq!(size_of::<Cell>(), 200, "local CUDA cell ABI");
    Cells::new(geometry)
        .unwrap()
        .map(|cell| {
            let cell = cell.unwrap();
            let axes = cell.domain.axes;
            let world = Bounds::new(&cell);
            let kind = match (cell.outcome, world, cell.domain.bounds) {
                (Outcome::Empty, _, _) => 1,
                (Outcome::Hole, _, _) => 2,
                (Outcome::Finite, Bounds::Finite(_), Ok(Some(_))) => 0,
                _ => 3,
            };
            let parameters = cell.domain.bounds.ok().flatten();
            let world = match world {
                Bounds::Finite(bounds) => Some(bounds),
                _ => None,
            };
            Cell {
                nodes: cell.nodes.unwrap_or([[0.; 2]; 4]),
                parameter_lo: parameters.map(|b| b.map(|e| e.lo)).unwrap_or([0.; 2]),
                parameter_hi: parameters.map(|b| b.map(|e| e.hi)).unwrap_or([0.; 2]),
                world_lo: world
                    .map(|b| b.map(|e| e.lo))
                    .unwrap_or([f64::NEG_INFINITY; 2]),
                world_hi: world.map(|b| b.map(|e| e.hi)).unwrap_or([f64::INFINITY; 2]),
                source_offset: axes.map(|a| a.offset),
                source_step: axes.map(|a| a.step),
                index: axes.map(|a| a.index),
                source_extent: axes.map(|a| a.extent),
                center: u32::from(axes[0].center),
                kind,
            }
        })
        .collect()
}

#[link(name = "dl")]
extern "C" {
    fn dlopen(path: *const c_char, mode: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}
#[link(name = "cudart")]
extern "C" {
    fn cudaEventCreateWithFlags(event: *mut *mut c_void, flags: u32) -> c_int;
    fn cudaEventRecord(event: *mut c_void, stream: *mut c_void) -> c_int;
    fn cudaEventElapsedTime(ms: *mut f32, start: *mut c_void, end: *mut c_void) -> c_int;
    fn cudaEventDestroy(event: *mut c_void) -> c_int;
}

struct Library(*mut c_void);
thread_local! {
    static CLEANUP_ERROR: std::cell::Cell<c_int> = const { std::cell::Cell::new(0) };
}
fn cleanup_status(code: c_int, operation: &str) {
    if code != 0 {
        CLEANUP_ERROR.with(|value| {
            if value.get() == 0 {
                value.set(code);
            }
        });
        eprintln!("{operation}: cleanup status {code}");
    }
}
fn take_cleanup_error() -> c_int {
    CLEANUP_ERROR.with(|value| value.replace(0))
}
impl Library {
    fn open(variable: &str) -> Self {
        let path = CString::new(std::env::var(variable).unwrap()).unwrap();
        let handle = unsafe { dlopen(path.as_ptr(), 2) };
        assert!(!handle.is_null(), "load local CUDA DSO from {variable}");
        Self(handle)
    }
    fn symbol(&self, name: &str) -> *mut c_void {
        let text = CString::new(name).unwrap();
        let address = unsafe { dlsym(self.0, text.as_ptr()) };
        assert!(!address.is_null(), "resolve local CUDA symbol {name}");
        address
    }
}
impl Drop for Library {
    fn drop(&mut self) {
        cleanup_status(unsafe { dlclose(self.0) }, "close local CUDA DSO");
    }
}

type Inverse =
    unsafe extern "C" fn(*const c_void, *mut f64, *mut f64, *mut u8, usize, *mut c_void) -> c_int;
type InversePrepare =
    unsafe extern "C" fn(*const Cell, usize, u32, *mut c_void, *mut *mut c_void) -> c_int;
#[repr(C)]
struct DeviceAxis {
    lo: f64,
    hi: f64,
    kind: u32,
    padding: u32,
}
type InversePrepareDevice =
    unsafe extern "C" fn(*const c_void, *const DeviceAxis, *mut c_void, *mut *mut c_void) -> c_int;
type InverseRelease = unsafe extern "C" fn(*mut *mut c_void) -> c_int;
type InverseInfo =
    unsafe extern "C" fn(*const c_void, *mut usize, *mut u32, *mut usize, *mut usize) -> c_int;

struct InverseGrid {
    pointer: *mut c_void,
    bytes: usize,
    temporary_bytes: usize,
    synchronizations: usize,
    indexed: bool,
    release: InverseRelease,
    _library: Arc<Library>,
}
impl Drop for InverseGrid {
    fn drop(&mut self) {
        if unsafe { (self.release)(&mut self.pointer) } != 0 {
            std::process::abort();
        }
    }
}
type Status = unsafe extern "C" fn(*const u8, *mut u8, usize, *mut u64, *mut c_void) -> c_int;
type Push = unsafe extern "C" fn(*const c_char);
type Pop = unsafe extern "C" fn();

struct Adapter {
    _inverse: Arc<Library>,
    _helpers: Library,
    inverse: Inverse,
    inverse_prepare: InversePrepare,
    inverse_prepare_device: InversePrepareDevice,
    inverse_release: InverseRelease,
    inverse_info: InverseInfo,
    status: Status,
    push: Push,
    pop: Pop,
}
impl Adapter {
    fn new() -> Self {
        let inverse = Library::open("CUGEO_FULL_INVERSE_LIBRARY");
        let helpers = Library::open("CUGEO_FULL_CAST_LIBRARY");
        Self {
            inverse: unsafe { std::mem::transmute(inverse.symbol("cugeo_local_ortho_inverse")) },
            inverse_prepare: unsafe {
                std::mem::transmute(inverse.symbol("cugeo_local_ortho_inverse_prepare"))
            },
            inverse_prepare_device: unsafe {
                std::mem::transmute(inverse.symbol("cugeo_local_ortho_inverse_prepare_device"))
            },
            inverse_release: unsafe {
                std::mem::transmute(inverse.symbol("cugeo_local_ortho_inverse_release"))
            },
            inverse_info: unsafe {
                std::mem::transmute(inverse.symbol("cugeo_local_ortho_inverse_info"))
            },
            status: unsafe { std::mem::transmute(helpers.symbol("cugeo_local_ortho_status")) },
            push: unsafe { std::mem::transmute(helpers.symbol("cugeo_local_ortho_range_push")) },
            pop: unsafe { std::mem::transmute(helpers.symbol("cugeo_local_ortho_range_pop")) },
            _inverse: Arc::new(inverse),
            _helpers: helpers,
        }
    }
    fn prepare_inverse(
        &self,
        cells: &[Cell],
        stream: *mut c_void,
    ) -> std::result::Result<InverseGrid, c_int> {
        let mut pointer = ptr::null_mut();
        let code =
            unsafe { (self.inverse_prepare)(cells.as_ptr(), cells.len(), 0, stream, &mut pointer) };
        if code != 0 {
            return Err(code);
        }
        let mut grid = InverseGrid {
            pointer,
            bytes: 0,
            temporary_bytes: 0,
            synchronizations: 0,
            indexed: false,
            release: self.inverse_release,
            _library: Arc::clone(&self._inverse),
        };
        let mut indexed = 0;
        let code = unsafe {
            (self.inverse_info)(
                grid.pointer,
                &mut grid.bytes,
                &mut indexed,
                &mut grid.temporary_bytes,
                &mut grid.synchronizations,
            )
        };
        if code != 0 {
            return Err(code);
        }
        grid.indexed = indexed != 0;
        Ok(grid)
    }
    fn prepare_inverse_device(
        &self,
        description: *const c_void,
        axes: &[DeviceAxis],
        stream: *mut c_void,
    ) -> std::result::Result<InverseGrid, c_int> {
        let mut pointer = ptr::null_mut();
        let code = unsafe {
            (self.inverse_prepare_device)(description, axes.as_ptr(), stream, &mut pointer)
        };
        if code != 0 {
            return Err(code);
        }
        let mut grid = InverseGrid {
            pointer,
            bytes: 0,
            temporary_bytes: 0,
            synchronizations: 0,
            indexed: false,
            release: self.inverse_release,
            _library: Arc::clone(&self._inverse),
        };
        let mut indexed = 0;
        let code = unsafe {
            (self.inverse_info)(
                grid.pointer,
                &mut grid.bytes,
                &mut indexed,
                &mut grid.temporary_bytes,
                &mut grid.synchronizations,
            )
        };
        if code != 0 {
            return Err(code);
        }
        grid.indexed = indexed != 0;
        Ok(grid)
    }
    fn range(&self, label: &str) -> Range<'_> {
        let text = CString::new(label).unwrap();
        unsafe { (self.push)(text.as_ptr()) };
        Range(self)
    }
}
struct Range<'a>(&'a Adapter);
impl Drop for Range<'_> {
    fn drop(&mut self) {
        unsafe { (self.0.pop)() };
    }
}
struct Event(*mut c_void);
impl Event {
    fn new() -> Self {
        let mut handle = ptr::null_mut();
        check_runtime(
            unsafe { cudaEventCreateWithFlags(&mut handle, 0) },
            "create stage event",
        );
        Self(handle)
    }
    fn record(&self, stream: &Stream) {
        check_runtime(
            unsafe { cudaEventRecord(self.0, stream.as_ptr()) },
            "record stage event",
        );
    }
    fn seconds_until(&self, end: &Self) -> f64 {
        let mut ms = 0.;
        check_runtime(
            unsafe { cudaEventElapsedTime(&mut ms, self.0, end.0) },
            "read stage event",
        );
        f64::from(ms) * 0.001
    }
}
impl Drop for Event {
    fn drop(&mut self) {
        cleanup_status(unsafe { cudaEventDestroy(self.0) }, "destroy stage event");
    }
}
struct Drain<'a>(&'a Stream);
impl Drop for Drain<'_> {
    fn drop(&mut self) {
        cleanup_status(
            unsafe { crate::cuda::test_runtime::cudaStreamSynchronize(self.0.as_ptr()) },
            "drain local stream",
        );
    }
}

mod resident {
    include!("resident_driver.rs");
}

pub(super) fn run() {
    match std::env::var("CUGEO_FULL_OUTPUT_RESIDENCY").as_deref() {
        Ok("device") => return resident::run(),
        Ok("host") | Err(_) => (),
        _ => panic!("select device or host output residency"),
    }
    let started = Instant::now();
    let root = PathBuf::from(std::env::var_os("CUGEO_FULL_PACKET").unwrap());
    let [sw, sh, gw, gh, dw, dh, rows, _threads]: [usize; 8] =
        numbers("CUGEO_FULL_SHAPE").try_into().unwrap();
    assert!([sw, sh, gw, gh, dw, dh, rows].iter().all(|&n| n > 0));
    let count = dw.checked_mul(dh).unwrap();
    let capacity = dw.checked_mul(rows.min(dh)).unwrap();
    let gt: [f64; 6] = numbers("CUGEO_FULL_GT").try_into().unwrap();
    let reg: [f64; 4] = numbers("CUGEO_FULL_REG").try_into().unwrap();
    let epsg: u32 = std::env::var("CUGEO_FULL_EPSG").unwrap().parse().unwrap();
    let diagnostics = std::env::var("CUGEO_FULL_DIAGNOSTICS").as_deref() != Ok("0");
    let verify = std::env::var("CUGEO_FULL_VERIFY_SOURCE").as_deref() != Ok("0");
    let longitude = read_f64(&root.join("longitude.npy"), gw * gh);
    let latitude = read_f64(&root.join("latitude.npy"), gw * gh);
    let source = verify.then(|| fs::read(root.join("source.npy")).unwrap());
    let expected = source.as_ref().map(|bytes| {
        assert_eq!(&bytes[..8], b"\x93NUMPY\x01\x00");
        let header = 10 + u16::from_le_bytes(bytes[8..10].try_into().unwrap()) as usize;
        assert_eq!(bytes.len() - header, sw * sh * 4);
        &bytes[header..]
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
    let cells = cells(geometry);
    let context = PrimaryContext::retain(0);
    let stream = Stream::non_blocking();
    let adapter = Adapter::new();
    let _band_range = adapter.range(&std::env::var("CUGEO_FULL_LABEL").unwrap());
    let device_cells = adapter.prepare_inverse(&cells, stream.as_ptr()).unwrap();
    let x = DeviceBuffer::new(capacity * 8);
    let y = DeviceBuffer::new(capacity * 8);
    let raw_status = DeviceBuffer::new(capacity);
    let map_status = DeviceBuffer::new(capacity);
    let inverse_counts = DeviceBuffer::new(7 * 8);
    check_runtime(
        unsafe {
            cudaMemsetAsync(
                inverse_counts.pointer,
                0,
                inverse_counts.bytes,
                stream.as_ptr(),
            )
        },
        "clear inverse counts",
    );
    let query = diagnostics.then(|| {
        [
            DeviceBuffer::new(capacity * 8),
            DeviceBuffer::new(capacity * 8),
        ]
    });
    let source_gpu = DeviceBuffer::new(sw * sh * 4);
    let outputs_gpu = [
        DeviceBuffer::new(capacity * 4),
        DeviceBuffer::new(capacity * 4),
    ];
    let statuses_gpu = [DeviceBuffer::new(capacity), DeviceBuffer::new(capacity)];
    let validity = [
        DeviceBuffer::new(capacity.div_ceil(8)),
        DeviceBuffer::new(capacity.div_ceil(8)),
    ];
    let stage = CoordinateStage::between(&format!("EPSG:{epsg}"), "EPSG:4326", context.raw(), capacity)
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
    let events: [Event; 5] = std::array::from_fn(|_| Event::new());
    let _drain = Drain(&stream);
    let raster_prepare_seconds = raster_prepare_tick.elapsed().as_secs_f64();
    let tick = Instant::now();
    {
        let _range = adapter.range("native JPEG2000 decode and exact DN cast");
        let path = PathBuf::from(
            std::env::var_os("CUGEO_FULL_JP2").expect("CUDA route requires native JP2"),
        );
        #[cfg(feature = "nvjpeg2k")]
        super::native_decode::decode(&path, &source_gpu, expected, sw, sh, context.raw(), &stream);
        #[cfg(not(feature = "nvjpeg2k"))]
        panic!("native CUDA route needs nvjpeg2k: {path:?}");
    }
    let decode_seconds = tick.elapsed().as_secs_f64();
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
    let mut raw_sink = diagnostics.then(|| sink(&root, "inverse-status", "|u1", &[dh, dw]));
    let mut counts = [[0u64; 4]; 2];
    let mut focused = Vec::new();
    let mut device_seconds = [0.; 4];
    let mut enqueue_seconds = 0.;
    let mut download_seconds = 0.;
    let mut write_seconds = 0.;
    let mut diagnostic_query_bytes = 0usize;
    let raster_start = Instant::now();
    for top in (0..dh).step_by(rows) {
        let height = rows.min(dh - top);
        let n = dw * height;
        let tick = Instant::now();
        events[0].record(&stream);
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
        let mut projection = {
            let _range = adapter.range("GPU destination projection");
            if let Some(stage) = &stage {
                Some(
                    stage
                        .enqueue(
                            x.pointer.cast(),
                            y.pointer.cast(),
                            n * 8,
                            raw_status.pointer.cast(),
                            n,
                            stream.raw(),
                            "local CUDA ortho",
                        )
                        .unwrap(),
                )
            } else {
                check_runtime(
                    unsafe { cudaMemsetAsync(raw_status.pointer, 0, n, stream.as_ptr()) },
                    "initialize identity projection status",
                );
                None
            }
        };
        events[1].record(&stream);
        if let Some(query) = &query {
            for (to, from) in query.iter().zip([&x, &y]) {
                check_runtime(
                    unsafe { cudaMemcpyAsync(to.pointer, from.pointer, n * 8, 3, stream.as_ptr()) },
                    "retain diagnostic query on device",
                );
            }
        }
        {
            let _range = adapter.range("GPU geolocation inverse and status classification");
            check_runtime(
                unsafe {
                    (adapter.inverse)(
                        device_cells.pointer.cast(),
                        x.pointer.cast(),
                        y.pointer.cast(),
                        raw_status.pointer.cast(),
                        n,
                        stream.as_ptr(),
                    )
                },
                "enqueue local CUDA inverse",
            );
            check_runtime(
                unsafe {
                    (adapter.status)(
                        raw_status.pointer.cast(),
                        map_status.pointer.cast(),
                        n,
                        inverse_counts.pointer.cast(),
                        stream.as_ptr(),
                    )
                },
                "count and normalize inverse status",
            );
        }
        events[2].record(&stream);
        let mut sampling = Vec::with_capacity(2);
        for mode in 0..2 {
            let _range = adapter.range(if mode == 0 {
                "GPU nearest sampling"
            } else {
                "GPU bilinear sampling"
            });
            check_runtime(
                unsafe {
                    cudaMemsetAsync(validity[mode].pointer, 0, n.div_ceil(8), stream.as_ptr())
                },
                "clear output validity",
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
                        outputs_gpu[mode].pointer,
                        n * 4,
                        dw,
                        height,
                        dw * 4,
                        4,
                        4,
                        ptr::null(),
                        0,
                        validity[mode].pointer.cast(),
                        n.div_ceil(8),
                        statuses_gpu[mode].pointer.cast(),
                        n,
                        (0, top),
                        Some((0, 0)),
                        stream.raw(),
                        cuda::SourcePixelMap {
                            completion_event: 0,
                            x: x.pointer.cast(),
                            x_extent: n * 8,
                            y: y.pointer.cast(),
                            y_extent: n * 8,
                            status: map_status.pointer.cast(),
                            status_extent: n,
                        },
                    )
                }
                .unwrap(),
            );
            events[3 + mode].record(&stream);
        }
        enqueue_seconds += tick.elapsed().as_secs_f64();
        stream.synchronize();
        if let Some(projection) = &mut projection {
            assert!(projection.finish(false).unwrap());
        }
        for execution in &mut sampling {
            assert!(execution.query().unwrap());
            execution.close_current().unwrap();
        }
        for k in 0..4 {
            device_seconds[k] += events[k].seconds_until(&events[k + 1]);
        }
        let tick = Instant::now();
        let mut payloads = Vec::new();
        for mode in 0..2 {
            let mut pixels = vec![0u8; n * 4];
            let mut codes = vec![0u8; n];
            let mut bits = vec![0u8; n.div_ceil(8)];
            outputs_gpu[mode].copy_to(&mut pixels);
            statuses_gpu[mode].copy_to(&mut codes);
            validity[mode].copy_to(&mut bits);
            for i in 0..n {
                assert!(codes[i] < 4);
                assert_eq!((bits[i / 8] >> (i % 8)) & 1, u8::from(codes[i] == 0));
                counts[mode][codes[i] as usize] += 1;
            }
            payloads.push((pixels, codes));
        }
        download_seconds += tick.elapsed().as_secs_f64();
        let tick = Instant::now();
        for (mode, (pixels, codes)) in payloads.iter().enumerate() {
            outputs[mode].write_all(pixels).unwrap();
            statuses[mode].write_all(codes).unwrap();
        }
        write_seconds += tick.elapsed().as_secs_f64();
        if let Some(maps) = maps.as_mut() {
            let mut sx = vec![0.; n];
            let mut sy = vec![0.; n];
            x.copy_to(&mut sx);
            y.copy_to(&mut sy);
            let map = sx
                .iter()
                .zip(&sy)
                .flat_map(|(&x, &y)| [x, y])
                .flat_map(f64::to_le_bytes)
                .collect::<Vec<_>>();
            for output in maps {
                output.write_all(&map).unwrap();
            }
            let mut raw = vec![0u8; n];
            raw_status.copy_to(&mut raw);
            raw_sink.as_mut().unwrap().write_all(&raw).unwrap();
            if (top / rows) % 16 == 0 {
                let query = query.as_ref().unwrap();
                let mut qx = vec![0.; n];
                let mut qy = vec![0.; n];
                query[0].copy_to(&mut qx);
                query[1].copy_to(&mut qy);
                diagnostic_query_bytes += n * 16;
                let mut selected = vec![n / 2];
                for i in [
                    raw.iter().position(|s| *s == 0),
                    raw.iter().rposition(|s| *s == 0),
                ]
                .into_iter()
                .flatten()
                {
                    selected.push(i);
                }
                selected.sort_unstable();
                selected.dedup();
                for i in selected {
                    focused.extend_from_slice(&[(top * dw + i) as f64, qx[i], qy[i]]);
                }
            }
        }
        eprintln!(
            "CUDA_FULL rows={}/{} pixels={} wall={:.3} device={device_seconds:?} counts={counts:?}",
            top + height,
            dh,
            (top + height) * dw,
            started.elapsed().as_secs_f64()
        );
    }
    let raster_seconds = raster_start.elapsed().as_secs_f64();
    let mut inverse_counts_host = [0u64; 7];
    inverse_counts.copy_to(&mut inverse_counts_host);
    assert_eq!(inverse_counts_host.iter().sum::<u64>(), count as u64);
    assert_eq!(inverse_counts_host[6], 0, "unknown inverse status");
    if diagnostics {
        super::super::npy_f64(
            &root.join("focused-query.npy"),
            &[focused.len() / 3, 3],
            &focused,
        );
    }
    let owned_device_bytes = device_cells.bytes
        + x.bytes
        + y.bytes
        + raw_status.bytes
        + map_status.bytes
        + inverse_counts.bytes
        + source_gpu.bytes
        + outputs_gpu.iter().map(|b| b.bytes).sum::<usize>()
        + statuses_gpu.iter().map(|b| b.bytes).sum::<usize>()
        + validity.iter().map(|b| b.bytes).sum::<usize>()
        + query
            .as_ref()
            .map_or(0, |b| b.iter().map(|b| b.bytes).sum());
    let diagnostic_map_bytes = if diagnostics { count * 16 } else { 0 };
    fs::write(root.join("native-run.json"), format!("{{\"complete\":true,\"inverse_route\":\"cuda-local\",\"pixels\":{count},\"tile_rows\":{rows},\"diagnostics\":{diagnostics},\"source_verified\":{verify},\"counts\":{counts:?},\"inverse_status_counts\":{inverse_counts_host:?},\"cell_count\":{},\"cell_upload_bytes\":{},\"driver_owned_device_bytes\":{owned_device_bytes},\"foreign_device_bytes\":null,\"raster_prepare_seconds\":{raster_prepare_seconds},\"decode_cast_seconds\":{decode_seconds},\"device_stage_seconds\":{device_seconds:?},\"host_enqueue_seconds\":{enqueue_seconds},\"download_check_seconds\":{download_seconds},\"npy_write_seconds\":{write_seconds},\"raster_wall_seconds\":{raster_seconds},\"normal_query_d2h_bytes\":0,\"normal_map_h2d_bytes\":0,\"diagnostic_query_d2h_bytes\":{diagnostic_query_bytes},\"diagnostic_map_d2h_bytes\":{diagnostic_map_bytes},\"wall_seconds\":{}}}", cells.len(), cells.len() * size_of::<Cell>(), started.elapsed().as_secs_f64())).unwrap();
}
