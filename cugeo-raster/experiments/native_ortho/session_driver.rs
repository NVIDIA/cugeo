// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::jpeg2000_pool::{Pool, PoolAcquisition, PoolConfig};
use crate::{
    Jpeg2000BackendPolicy, Jpeg2000DestinationSpec, Jpeg2000PrepareOptions, Jpeg2000Prepared,
    Jpeg2000ScratchLimit, Jpeg2000Selection, Jpeg2000Source, Jpeg2000Submission,
};
use std::collections::HashMap;

type Cast = unsafe extern "C" fn(*const u16, *mut f32, usize, *mut c_void) -> c_int;

#[repr(C)]
struct ResultView {
    width: usize,
    height: usize,
    pixels: [*const f32; 2],
    status: [*const u8; 2],
    validity: [*const u8; 2],
}
type Consumer = unsafe extern "C" fn(*const ResultView, usize, usize, *mut c_void) -> c_int;
struct Bridge {
    context: usize,
    device: c_int,
    event: usize,
    consume: Consumer,
    user: *mut c_void,
}
#[derive(Debug)]
enum SessionFailure {
    Cancelled = 1,
    Invalid = 2,
    Capacity = 4,
    Consumer = 5,
}
#[link(name = "cudart")]
extern "C" {
    fn cudaStreamWaitEvent(stream: *mut c_void, event: *mut c_void, flags: u32) -> c_int;
}
#[link(name = "cuda")]
extern "C" {
    fn cuCtxGetDevice(device: *mut c_int) -> c_int;
}

/// Private blocking experimental entry. Context/event and callback backing must
/// remain live through return. Views borrow complete GPU planes only during the
/// callback; queued consumers must use its stream. Zero permits deferred export,
/// one cancels, other callback codes fail. Returns 0 success, 1 cancelled,
/// 2 invalid context/arguments, 3 native failure, 4 capacity, 5 consumer failure,
/// or 6 busy. Diagnostics are NUL-terminated when capacity is nonzero.
#[no_mangle]
pub unsafe extern "C" fn cugeo_local_ortho_session(
    context: usize,
    event: usize,
    consume: Option<Consumer>,
    user: *mut c_void,
    error: *mut u8,
    capacity: usize,
) -> c_int {
    use std::sync::atomic::{AtomicBool, Ordering};
    static BUSY: AtomicBool = AtomicBool::new(false);
    struct Release;
    impl Drop for Release {
        fn drop(&mut self) {
            BUSY.store(false, Ordering::Release);
        }
    }
    let write_error = |message: &str| {
        if capacity != 0 && !error.is_null() {
            let n = message.len().min(capacity - 1);
            unsafe {
                ptr::copy_nonoverlapping(message.as_ptr(), error, n);
                *error.add(n) = 0;
            }
        }
    };
    write_error("");
    if context == 0 || event == 0 || consume.is_none() || (capacity != 0 && error.is_null()) {
        write_error("invalid private session arguments");
        return 2;
    }
    if BUSY
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        write_error("private session already active");
        return 6;
    }
    let _release = Release;
    take_cleanup_error();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut current = ptr::null_mut();
        if unsafe { crate::cuda::test_runtime::cuCtxGetCurrent(&mut current) } != 0
            || current as usize != context
        {
            return Err(SessionFailure::Invalid);
        }
        let mut device = 0;
        let mut primary = ptr::null_mut();
        assert_eq!(unsafe { cuCtxGetDevice(&mut device) }, 0);
        assert_eq!(
            unsafe { crate::cuda::test_runtime::cuDevicePrimaryCtxRetain(&mut primary, device) },
            0
        );
        let same = primary as usize == context;
        assert_eq!(
            unsafe { crate::cuda::test_runtime::cuDevicePrimaryCtxRelease(device) },
            0
        );
        if !same {
            return Err(SessionFailure::Invalid);
        }
        execute(Some(Bridge {
            context,
            device,
            event,
            consume: consume.unwrap(),
            user,
        }))
    }));
    let cleanup = take_cleanup_error();
    if cleanup != 0 {
        write_error(&format!("native cleanup failed with status {cleanup}"));
        return 3;
    }
    match result {
        Ok(Ok(())) => 0,
        Ok(Err(code)) => {
            write_error(&format!("private session {code:?}"));
            code as c_int
        }
        Err(payload) => {
            let message = payload
                .downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| payload.downcast_ref::<&str>().copied())
                .unwrap_or("native session panicked");
            write_error(message);
            3
        }
    }
}

struct Description {
    source: PathBuf,
    shape: [usize; 7],
    gt: [f64; 6],
    epsg: u32,
    cells: Vec<Cell>,
}
impl Description {
    fn load(root: PathBuf, source: PathBuf) -> Self {
        let data = read_f64(&root.join("session-meta.npy"), 19);
        let integer = |i: usize| {
            let v = data[i];
            assert!(v.is_finite() && v >= 0. && v < usize::MAX as f64 && v == (v as usize) as f64);
            v as usize
        };
        let shape: [usize; 7] = std::array::from_fn(integer);
        assert!(shape.iter().all(|&n| n > 0));
        let [sw, sh, gw, gh, dw, dh, _rows] = shape;
        sw.checked_mul(sh).and_then(|n| n.checked_mul(4)).unwrap();
        dw.checked_mul(dh).and_then(|n| n.checked_mul(8)).unwrap();
        let grid = gw.checked_mul(gh).unwrap();
        let longitude = read_f64(&root.join("longitude.npy"), grid);
        let latitude = read_f64(&root.join("latitude.npy"), grid);
        let crs = Crs::from_epsg(4326).unwrap();
        let center = integer(18);
        assert!(center <= 1);
        let convention = if center == 0 {
            crate::geolocation::RegistrationConvention::PixelCorner
        } else {
            crate::geolocation::RegistrationConvention::PixelCenter
        };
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
            Registration::new([data[14], data[15]], [data[16], data[17]], convention).unwrap(),
            Some(-32768.),
        )
        .unwrap();
        Self {
            source,
            shape,
            gt: data[7..13].try_into().unwrap(),
            epsg: integer(13).try_into().unwrap(),
            cells: cells(geometry),
        }
    }
    fn count(&self) -> usize {
        self.shape[4] * self.shape[5]
    }
    fn source_count(&self) -> usize {
        self.shape[0] * self.shape[1]
    }
    fn tile_count(&self) -> usize {
        self.shape[6].min(self.shape[5]) * self.shape[4]
    }
    fn result_bytes(&self) -> usize {
        self.count()
            .checked_mul(10)
            .unwrap()
            .checked_add(self.count().div_ceil(8).checked_mul(2).unwrap())
            .unwrap()
    }
}

struct Job<'a> {
    description: Description,
    decoder: Jpeg2000Prepared,
    cells: InverseGrid,
    counts: DeviceBuffer,
    source_f32: DeviceBuffer,
    result: DeviceResult<'a>,
    samplers: [cuda::Prepared; 2],
    events: [Event; 7],
}
impl Job<'_> {
    fn pool_handle(&self) -> usize {
        let shared = self.decoder.pool().unwrap().shared().unwrap();
        Arc::as_ptr(&shared) as usize
    }
}

fn memory_free() -> (usize, usize) {
    let (mut free, mut total) = (0, 0);
    check_runtime(
        unsafe { cudaMemGetInfo(&mut free, &mut total) },
        "query session device capacity",
    );
    (free, total)
}

pub(super) fn run() {
    take_cleanup_error();
    let result = execute(None);
    assert_eq!(take_cleanup_error(), 0, "native session cleanup");
    result.unwrap();
}

fn execute(bridge: Option<Bridge>) -> Result<(), SessionFailure> {
    let entry = Instant::now();
    let mut completion = std::env::var("CUGEO_SESSION_READY_FD").ok().map(|fd| {
        use std::os::fd::FromRawFd;
        let fd = fd.parse().unwrap();
        assert!(fd > 2);
        unsafe { fs::File::from_raw_fd(fd) }
    });
    let mut export_gate = std::env::var("CUGEO_SESSION_EXPORT_FD").ok().map(|fd| {
        use std::os::fd::FromRawFd;
        let fd = fd.parse().unwrap();
        assert!(fd > 2);
        unsafe { fs::File::from_raw_fd(fd) }
    });
    let root = PathBuf::from(std::env::var_os("CUGEO_SESSION_ROOT").unwrap());
    let directories = std::env::var("CUGEO_SESSION_JOBS").unwrap();
    let sources = std::env::var("CUGEO_SESSION_SOURCES").unwrap();
    let directory_list: Vec<_> = directories.lines().collect();
    let source_list: Vec<_> = sources.lines().collect();
    assert!(!directory_list.is_empty() && directory_list.len() == source_list.len());
    let adapter = Adapter::new();
    let prepare_tick = Instant::now();
    let input_range = adapter.range("native input and cell preparation");
    let descriptions: Vec<_> = directory_list
        .iter()
        .zip(&source_list)
        .map(|(root, source)| Description::load(PathBuf::from(root), PathBuf::from(source)))
        .collect();
    let input_seconds = prepare_tick.elapsed().as_secs_f64();
    drop(input_range);
    let epochs: usize = std::env::var("CUGEO_SESSION_EPOCHS")
        .unwrap()
        .parse()
        .unwrap();
    let warmups: usize = std::env::var("CUGEO_SESSION_WARMUPS")
        .unwrap()
        .parse()
        .unwrap();
    assert!(epochs > 0 && warmups <= epochs);
    let context_tick = Instant::now();
    let context_range = adapter.range("native context stream and codec pool");
    let context = PrimaryContext::retain(bridge.as_ref().map_or(0, |b| b.device));
    if let Some(bridge) = &bridge {
        if context.raw() != bridge.context {
            return Err(SessionFailure::Invalid);
        }
    }
    let stream = Stream::non_blocking();
    if let Some(bridge) = &bridge {
        check_runtime(
            unsafe { cudaStreamWaitEvent(stream.as_ptr(), bridge.event as *mut c_void, 0) },
            "wait physical producer event",
        );
    }
    let config = PoolConfig::automatic(context.raw()).unwrap();
    let config = PoolConfig::new(context.raw(), config.resources(), 1, 0, None).unwrap();
    let pool = match Pool::create(&config).unwrap() {
        PoolAcquisition::Acquired(pool) => pool,
        PoolAcquisition::WouldBlock => panic!("session codec resources unavailable"),
    };
    let context_seconds = context_tick.elapsed().as_secs_f64();
    drop(context_range);
    let workspace_tick = Instant::now();
    let workspace_range = adapter.range("native workspace planning and allocation");
    let maximum = descriptions.iter().map(Description::count).max().unwrap();
    let maximum_source = descriptions
        .iter()
        .map(Description::source_count)
        .max()
        .unwrap();
    let maximum_tile = descriptions
        .iter()
        .filter(|d| d.shape[6] < d.shape[5])
        .map(Description::tile_count)
        .max()
        .unwrap_or(1);
    let result_bytes = descriptions
        .iter()
        .try_fold(0usize, |sum, d| sum.checked_add(d.result_bytes()))
        .unwrap();
    let model_bytes = descriptions
        .iter()
        .try_fold(0usize, |sum, d| {
            sum.checked_add(d.cells.len().checked_mul(size_of::<Cell>()).unwrap().max(1))
                .and_then(|n| n.checked_add(56))
                .and_then(|n| n.checked_add(d.source_count().checked_mul(4).unwrap()))
        })
        .unwrap();
    let shared_bytes = maximum
        .checked_mul(18)
        .and_then(|n| n.checked_add(maximum_source.checked_mul(2)?))
        .and_then(|n| n.checked_add(maximum_tile.div_ceil(8).checked_mul(2)?))
        .unwrap();
    let known_bytes = result_bytes
        .checked_add(model_bytes)
        .and_then(|n| n.checked_add(shared_bytes))
        .unwrap();
    let (free, total) = memory_free();
    if known_bytes.checked_add(config.device_bytes()).unwrap() > free {
        return Err(SessionFailure::Capacity);
    }
    let x = DeviceBuffer::new(maximum * 8);
    let y = DeviceBuffer::new(maximum * 8);
    let raw = DeviceBuffer::new(maximum);
    let map = DeviceBuffer::new(maximum);
    let source_u16 = DeviceBuffer::new(maximum_source * 2);
    let tile_bits: [DeviceBuffer; 2] =
        std::array::from_fn(|_| DeviceBuffer::new(maximum_tile.div_ceil(8)));
    let workspace_seconds = workspace_tick.elapsed().as_secs_f64();
    drop(workspace_range);
    let prepared_tick = Instant::now();
    let prepared_range = adapter.range("native projectors codecs and samplers preparation");
    let cast: Cast = unsafe {
        std::mem::transmute::<*mut c_void, Cast>(adapter._helpers.symbol("cugeo_local_ortho_cast"))
    };
    let merge: Merge = unsafe {
        std::mem::transmute::<*mut c_void, Merge>(
            adapter._helpers.symbol("cugeo_local_ortho_merge_validity"),
        )
    };
    let summarize: Summarize = unsafe {
        std::mem::transmute::<*mut c_void, Summarize>(
            adapter._helpers.symbol("cugeo_local_ortho_summarize"),
        )
    };
    let mut stages = HashMap::new();
    let mut jobs = Vec::new();
    let total_executions = descriptions
        .iter()
        .try_fold(0usize, |sum, d| {
            sum.checked_add(d.shape[5].div_ceil(d.shape[6]).checked_mul(2).unwrap())
        })
        .unwrap();
    let mut executions = Vec::with_capacity(total_executions);
    let _drain = Drain(&stream);
    for description in descriptions {
        let _band_range = adapter.range("native band preparation");
        let [sw, sh, _, _, dw, dh, _rows] = description.shape;
        stages.entry(description.epsg).or_insert_with(|| {
            let _range = adapter.range("native projector preparation");
            CoordinateStage::between(
                &format!("EPSG:{}", description.epsg),
                "EPSG:4326",
                context.raw(),
                maximum,
            )
            .unwrap()
        });
        let source = Jpeg2000Source::open(&description.source).unwrap();
        let options = Jpeg2000PrepareOptions::new(
            context.raw(),
            stream.raw(),
            Jpeg2000BackendPolicy::DirectNvJpeg2000,
            128 << 20,
            Jpeg2000ScratchLimit::Unknown,
            Jpeg2000ScratchLimit::Unknown,
        )
        .unwrap()
        .with_pool(pool.clone());
        let decoder = source.prepare_device(options, None).unwrap();
        assert_eq!(
            (
                decoder.image().width(),
                decoder.image().height(),
                decoder.image().components()
            ),
            (sw, sh, 1)
        );
        let count = description.count();
        let model = adapter
            .prepare_inverse(&description.cells, stream.as_ptr())
            .unwrap();
        let samplers = [Interpolation::Nearest, Interpolation::Bilinear].map(|interpolation| {
            let plan = Arc::new(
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
            );
            cuda::Prepared::new(plan, context.raw()).unwrap()
        });
        let description_source_bytes = description.source_count() * 4;
        jobs.push(Job {
            description,
            decoder,
            cells: model,
            counts: DeviceBuffer::new(56),
            source_f32: DeviceBuffer::new(description_source_bytes),
            result: DeviceResult::new(count, &context, &stream),
            samplers,
            events: std::array::from_fn(|_| Event::new()),
        });
    }
    let prepared_seconds = prepared_tick.elapsed().as_secs_f64();
    drop(prepared_range);
    let upload_tick = Instant::now();
    let upload_range = adapter.range("native cell upload and preparation completion");
    let known_bytes = known_bytes
        + jobs
            .iter()
            .map(|job| job.cells.bytes - job.description.cells.len() * size_of::<Cell>())
            .sum::<usize>();
    stream.synchronize();
    let upload_seconds = upload_tick.elapsed().as_secs_f64();
    drop(upload_range);
    let decoder_pool_owner = jobs[0].pool_handle();
    assert!(jobs.iter().all(|j| j.pool_handle() == decoder_pool_owner));
    let setup_seconds = entry.elapsed().as_secs_f64();
    let (free_after_setup, _) = memory_free();
    let mut epoch_receipts = Vec::new();
    let mut decoder_receipts = Vec::with_capacity(jobs.len());
    for epoch in 0..epochs {
        decoder_receipts.clear();
        let tick = Instant::now();
        let range = adapter.range("persistent batch processing");
        for (index, job) in jobs.iter_mut().enumerate() {
            let _job_range = adapter.range(&format!("persistent job {index}"));
            let d = &job.description;
            let [sw, sh, _, _, dw, dh, rows] = d.shape;
            let count = d.count();
            job.result.complete = false;
            for buffer in [
                &job.counts,
                &job.result.validity[0],
                &job.result.validity[1],
            ] {
                check_runtime(
                    unsafe { cudaMemsetAsync(buffer.pointer, 0, buffer.bytes, stream.as_ptr()) },
                    "clear persistent result counters/validity",
                );
            }
            job.events[5].record(&stream);
            {
                let _range = adapter.range("native JPEG2000 decode and exact DN cast");
                let selection = Jpeg2000Selection::new(job.decoder.image(), 0, None).unwrap();
                let spec = Jpeg2000DestinationSpec::new(
                    sw,
                    sh,
                    1,
                    DataType::U16,
                    sw * 2,
                    2,
                    2,
                    source_u16.bytes,
                )
                .unwrap();
                let submitted = unsafe {
                    job.decoder.enqueue_raw(
                        selection,
                        spec,
                        source_u16.pointer.cast(),
                        stream.raw(),
                    )
                }
                .unwrap();
                let Jpeg2000Submission::Submitted(mut execution) = submitted else {
                    panic!("serial persistent decoder busy")
                };
                execution.close().unwrap();
                let receipt = execution.receipt();
                assert!(!receipt.fallback && receipt.logical_output_bytes == d.source_count() * 2);
                decoder_receipts.push(receipt);
                check_runtime(
                    unsafe {
                        cast(
                            source_u16.pointer.cast(),
                            job.source_f32.pointer.cast(),
                            d.source_count(),
                            stream.as_ptr(),
                        )
                    },
                    "persistent DN cast",
                );
            }
            job.events[6].record(&stream);
            job.events[0].record(&stream);
            let mut projection = {
                let _range = adapter.range("GPU destination projection");
                cuda::generate_grid_coordinates(
                    x.pointer.cast(),
                    y.pointer.cast(),
                    dw,
                    dh,
                    (0, 0),
                    d.gt,
                    stream.raw(),
                )
                .unwrap();
                stages[&d.epsg].as_ref().map(|stage| {
                    stage
                        .enqueue(
                            x.pointer.cast(),
                            y.pointer.cast(),
                            count * 8,
                            raw.pointer.cast(),
                            count,
                            stream.raw(),
                            "persistent native ortho",
                        )
                        .unwrap()
                })
            };
            if projection.is_none() {
                check_runtime(
                    unsafe { cudaMemsetAsync(raw.pointer, 0, count, stream.as_ptr()) },
                    "initialize identity CRS status",
                );
            }
            job.events[1].record(&stream);
            {
                let _range = adapter.range("GPU geolocation inverse and status classification");
                check_runtime(
                    unsafe {
                        (adapter.inverse)(
                            job.cells.pointer.cast(),
                            x.pointer.cast(),
                            y.pointer.cast(),
                            raw.pointer.cast(),
                            count,
                            stream.as_ptr(),
                        )
                    },
                    "persistent inverse",
                );
                check_runtime(
                    unsafe {
                        (adapter.status)(
                            raw.pointer.cast(),
                            map.pointer.cast(),
                            count,
                            job.counts.pointer.cast(),
                            stream.as_ptr(),
                        )
                    },
                    "persistent inverse status",
                );
            }
            job.events[2].record(&stream);
            for mode in 0..2 {
                let _range = adapter.range(if mode == 0 {
                    "GPU nearest sampling"
                } else {
                    "GPU bilinear sampling"
                });
                for top in (0..dh).step_by(rows) {
                    let height = rows.min(dh - top);
                    let n = dw * height;
                    let offset = top * dw;
                    assert!(offset.checked_add(n).unwrap() <= count);
                    let direct = height == dh;
                    let validity = if direct {
                        &job.result.validity[mode]
                    } else {
                        &tile_bits[mode]
                    };
                    if !direct {
                        check_runtime(
                            unsafe {
                                cudaMemsetAsync(validity.pointer, 0, n.div_ceil(8), stream.as_ptr())
                            },
                            "clear persistent tile validity",
                        );
                    }
                    executions.push(
                        unsafe {
                            job.samplers[mode].enqueue_coordinate_map_roi(
                                job.source_f32.pointer,
                                job.source_f32.bytes,
                                sw,
                                sh,
                                sw * 4,
                                4,
                                4,
                                job.result.pixels[mode].at(offset * 4),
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
                                job.result.status[mode].at(offset).cast(),
                                n,
                                (0, top),
                                Some((0, 0)),
                                stream.raw(),
                                cuda::SourcePixelMap {
                                    completion_event: 0,
                                    x: x.at(offset * 8).cast(),
                                    x_extent: n * 8,
                                    y: y.at(offset * 8).cast(),
                                    y_extent: n * 8,
                                    status: map.at(offset).cast(),
                                    status_extent: n,
                                },
                            )
                        }
                        .unwrap(),
                    );
                    if !direct {
                        check_runtime(
                            unsafe {
                                merge(
                                    tile_bits[mode].pointer.cast(),
                                    job.result.validity[mode].pointer.cast(),
                                    offset,
                                    n,
                                    stream.as_ptr(),
                                )
                            },
                            "merge persistent tile validity",
                        );
                    }
                }
                job.events[3 + mode].record(&stream);
            }
            if let Some(projection) = &mut projection {
                let _range = adapter.range("native projection lease finalization");
                assert!(projection.finish(true).unwrap());
            }
        }
        let wait_tick = Instant::now();
        {
            let _range = adapter.range("native final completion wait");
            stream.synchronize();
        }
        let wait_seconds = wait_tick.elapsed().as_secs_f64();
        let processing_seconds = tick.elapsed().as_secs_f64();
        let entry_to_completion_seconds = entry.elapsed().as_secs_f64();
        drop(range);
        for job in &mut jobs {
            job.result.complete = true;
        }
        if let Some(bridge) = &bridge {
            let views: Vec<_> = jobs
                .iter()
                .map(|job| ResultView {
                    width: job.description.shape[4],
                    height: job.description.shape[5],
                    pixels: job
                        .result
                        .pixels
                        .each_ref()
                        .map(|b| b.pointer.cast_const().cast()),
                    status: job
                        .result
                        .status
                        .each_ref()
                        .map(|b| b.pointer.cast_const().cast()),
                    validity: job
                        .result
                        .validity
                        .each_ref()
                        .map(|b| b.pointer.cast_const().cast()),
                })
                .collect();
            let code =
                unsafe { (bridge.consume)(views.as_ptr(), views.len(), stream.raw(), bridge.user) };
            let mut current = ptr::null_mut();
            let unchanged = unsafe { crate::cuda::test_runtime::cuCtxGetCurrent(&mut current) }
                == 0
                && current as usize == context.raw();
            context.make_current();
            if !unchanged {
                return Err(SessionFailure::Invalid);
            }
            stream.synchronize();
            if code != 0 {
                return Err(if code == 1 {
                    SessionFailure::Cancelled
                } else {
                    SessionFailure::Consumer
                });
            }
        }
        if let Some(channel) = &mut completion {
            writeln!(channel, "{epoch}").unwrap();
        }
        if let Some(channel) = &mut export_gate {
            use std::io::Read;
            let mut token = [0];
            channel.read_exact(&mut token).unwrap();
            assert_eq!(token, [1]);
        }
        let (free_at_completion, _) = memory_free();
        for execution in &mut executions {
            execution.close_current().unwrap();
        }
        executions.clear();
        let export_tick = Instant::now();
        let mut records = Vec::new();
        for (index, job) in jobs.iter().enumerate() {
            let d = &job.description;
            let out = root.join(format!("epoch-{epoch}/job-{index:03}"));
            fs::create_dir_all(&out).unwrap();
            let _range = adapter.range("persistent result downstream/export; outside processing");
            let counts = job.result.summarize(summarize);
            let mut inverse = [0u64; 7];
            job.counts.copy_to(&mut inverse);
            assert_eq!(inverse.iter().sum::<u64>(), d.count() as u64);
            assert_eq!(inverse[6], 0);
            job.result.export(&out, d.shape[4], d.shape[5]);
            if std::env::var("CUGEO_SESSION_VERIFY_SOURCE").as_deref() == Ok("1") {
                sink(&out, "source-decoded", "<f4", &[d.shape[1], d.shape[0]])
                    .write_all(&job.source_f32.to_bytes())
                    .unwrap();
            }
            let device_seconds: [f64; 4] =
                std::array::from_fn(|i| job.events[i].seconds_until(&job.events[i + 1]));
            let decode_device_seconds = job.events[5].seconds_until(&job.events[6]);
            let receipt = decoder_receipts[index];
            let text = format!("{{\"complete\":true,\"inverse_route\":\"cuda-local\",\"output_residency\":\"device\",\"session_pid\":{},\"session_context\":{},\"session_stream\":{},\"decoder_pool_owner\":{decoder_pool_owner},\"pixels\":{},\"tile_rows\":{},\"diagnostics\":false,\"source_verified\":false,\"counts\":{counts:?},\"inverse_status_counts\":{inverse:?},\"device_stage_seconds\":{device_seconds:?},\"decode_device_seconds\":{decode_device_seconds},\"decoded_source_bytes\":{},\"codec_device_peak_bytes\":{},\"codec_pinned_peak_bytes\":{},\"codec_device_allocation_calls\":{},\"codec_pinned_allocation_calls\":{},\"resident_result_bytes\":{},\"aggregate_d2h_bytes\":136,\"normal_query_d2h_bytes\":0,\"normal_map_h2d_bytes\":0}}", std::process::id(),context.raw(),stream.raw(), d.count(),d.shape[6],receipt.logical_output_bytes,receipt.device_scratch_high_water_bytes,receipt.pinned_scratch_high_water_bytes,receipt.device_scratch_allocation_calls,receipt.pinned_scratch_allocation_calls,job.result.bytes());
            fs::write(out.join("native-run.json"), &text).unwrap();
            records.push(text);
        }
        let export_seconds = export_tick.elapsed().as_secs_f64();
        let info = pool.info().unwrap();
        assert_eq!(
            info.warmed_states, 1,
            "serial session must reuse one decoder slot"
        );
        assert_eq!(info.leased_states, 0);
        assert_eq!(info.pending_banks, 0);
        assert!(jobs.iter().all(|j| j.pool_handle() == decoder_pool_owner));
        let json = format!("{{\"complete\":true,\"epoch\":{epoch},\"warmup\":{},\"processing_seconds\":{processing_seconds},\"entry_to_completion_seconds\":{entry_to_completion_seconds},\"export_seconds\":{export_seconds},\"final_wait_seconds\":{wait_seconds},\"free_at_completion\":{free_at_completion},\"decoder_pool_owner\":{decoder_pool_owner},\"warmed_decoder_states\":{},\"codec_device_allocation_calls\":{},\"codec_pinned_allocation_calls\":{},\"jobs\":[{}]}}",epoch < warmups, info.warmed_states,info.device.successful_allocations,info.pinned.successful_allocations, records.join(","));
        fs::write(root.join(format!("epoch-{epoch}.json")), &json).unwrap();
        epoch_receipts.push(json);
        eprintln!("SESSION epoch={epoch} jobs={} processing_seconds={processing_seconds:.6} full_gpu_result_bytes={result_bytes}", jobs.len());
    }
    for job in &mut jobs {
        job.decoder.close().unwrap();
    }
    drop(jobs);
    pool.trim().unwrap();
    let released = pool.info().unwrap();
    fs::write(root.join("session.json"),format!("{{\"complete\":true,\"pid\":{},\"context\":{},\"stream\":{},\"decoder_pool_owner\":{decoder_pool_owner},\"setup_seconds\":{setup_seconds},\"setup_breakdown_seconds\":{{\"inputs_cells\":{input_seconds},\"context_pool\":{context_seconds},\"workspace\":{workspace_seconds},\"projectors_codecs_samplers\":{prepared_seconds},\"cell_upload_wait\":{upload_seconds}}},\"known_device_bytes\":{known_bytes},\"result_device_bytes\":{result_bytes},\"codec_device_capacity\":{},\"codec_pinned_capacity\":{},\"free_before_allocations\":{free},\"total_device_bytes\":{total},\"free_after_setup\":{free_after_setup},\"released_decoder_states\":{},\"leased_after_trim\":{},\"epochs\":[{}]}}",std::process::id(),context.raw(),stream.raw(),config.device_bytes(),config.resources().1.info().unwrap().hard_capacity_bytes,released.warmed_states,released.leased_states,epoch_receipts.join(","))).unwrap();
    Ok(())
}

mod metadata {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/experiments/native_ortho/metadata_driver.rs"
    ));
}
