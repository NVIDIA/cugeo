// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
#[cfg(feature = "nvjpeg2k")]
use crate::jpeg2000_pool::{Pool, PoolAcquisition, PoolConfig};
#[cfg(feature = "nvjpeg2k")]
use crate::{
    Jpeg2000BackendPolicy, Jpeg2000DestinationSpec, Jpeg2000PrepareOptions, Jpeg2000ScratchLimit,
    Jpeg2000Selection, Jpeg2000Source, Jpeg2000Submission,
};
use std::collections::HashMap;
#[cfg(feature = "nvjpeg2k")]
type Cast = unsafe extern "C" fn(*const u16, *mut f32, usize, *mut c_void) -> c_int;
#[link(name = "cudart")]
extern "C" {
    fn cudaStreamWaitEvent(stream: *mut c_void, event: *mut c_void, flags: u32) -> c_int;
}
#[link(name = "cuda")]
extern "C" {
    fn cuCtxGetDevice(device: *mut c_int) -> c_int;
}
fn memory_free() -> (usize, usize) {
    let (mut free, mut total) = (0, 0);
    check_runtime(
        unsafe { cudaMemGetInfo(&mut free, &mut total) },
        "query warp memory",
    );
    (free, total)
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Buffer {
    pointer: usize,
    bytes: usize,
}
#[repr(C)]
pub struct Grid {
    size: usize,
    width: usize,
    height: usize,
    source_width: usize,
    source_height: usize,
    longitude: *const f64,
    latitude: *const f64,
    longitude_bytes: usize,
    latitude_bytes: usize,
    offset: [f64; 2],
    step: [f64; 2],
    epsg: u32,
    center: u32,
    has_nodata: u32,
    device: u32,
    x_nodata: f64,
}
#[repr(C)]
pub struct GridReceipt {
    size: usize,
    device_bytes: u64,
    temporary_device_bytes: u64,
    host_cell_bytes: u64,
    host_axis_bytes: u64,
    h2d_bytes: u64,
    stream_synchronizations: u64,
    indexed: u64,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Plane {
    pixels: Buffer,
    status: Buffer,
    validity: Buffer,
}
#[repr(C)]
pub struct Request {
    size: usize,
    source_width: usize,
    source_height: usize,
    width: usize,
    height: usize,
    source: Buffer,
    jp2: *const c_char,
    jp2_bytes: usize,
    transform: [f64; 6],
    epsg: u32,
    modes: u32,
    has_nodata: u32,
    reserved: u32,
    nodata: f64,
    fill: f64,
    producer_event: usize,
    output: [Plane; 2],
}
#[repr(C)]
pub struct Receipt {
    size: usize,
    preparation_seconds: f64,
    processing_seconds: f64,
    device_seconds: [f64; 4],
    decode_seconds: f64,
    inverse_counts: [u64; 7],
    map_reused: u64,
    projection_points: u64,
    inverse_points: u64,
    workspace_bytes: u64,
    retained_map_bytes: u64,
}

#[derive(Debug)]
struct Failure(c_int, String);
type Result<T> = std::result::Result<T, Failure>;
fn invalid(message: &str) -> Failure {
    Failure(2, message.into())
}
fn runtime<T>(value: crate::Result<T>) -> Result<T> {
    value.map_err(|e| {
        Failure(
            match &e {
                crate::Error::WouldBlock => 6,
                crate::Error::ResourceLimit(_) => 4,
                crate::Error::InvalidArgument(_) | crate::Error::Buffer(_) => 2,
                crate::Error::Unsupported(_) | crate::Error::CudaUnavailable(_) => 7,
                crate::Error::Io(_) | crate::Error::Cuda(_) | crate::Error::Internal(_) => 3,
                crate::Error::Jpeg2000Rejected { reason, .. } => match reason {
                    crate::Jpeg2000RejectionReason::CompressedFileTooLarge => 4,
                    crate::Jpeg2000RejectionReason::WindowOutOfBounds
                    | crate::Jpeg2000RejectionReason::DestinationMismatch => 2,
                    crate::Jpeg2000RejectionReason::None => 3,
                    _ => 7,
                },
            },
            e.to_string(),
        )
    })
}
fn cuda_ok(code: c_int, operation: &str) -> Result<()> {
    if code == 0 {
        Ok(())
    } else {
        Err(Failure(
            if code == 2 { 4 } else { 3 },
            format!("{operation}: CUDA code {code}"),
        ))
    }
}
fn cuda_pointer_ok(code: c_int, operation: &str) -> Result<()> {
    if code == 1 {
        Err(invalid(&format!(
            "{operation}: invalid device allocation pointer"
        )))
    } else {
        cuda_ok(code, operation)
    }
}
fn product(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b)
        .filter(|&n| n > 0 && n <= isize::MAX as usize)
        .ok_or_else(|| invalid("empty or overflowing extent"))
}
unsafe fn text_path(pointer: *const c_char, bytes: usize) -> Result<PathBuf> {
    if pointer.is_null() || bytes == 0 || bytes > isize::MAX as usize {
        return Err(invalid("empty path"));
    }
    let bytes = unsafe { std::slice::from_raw_parts(pointer.cast::<u8>(), bytes) };
    if bytes.contains(&0) {
        return Err(invalid("NUL in path"));
    }
    let path = std::str::from_utf8(bytes).map_err(|_| invalid("path must be UTF-8"))?;
    Ok(PathBuf::from(path))
}
unsafe fn library_path(pointer: *const c_char, bytes: usize) -> Result<Library> {
    let path = unsafe { text_path(pointer, bytes) }?;
    let path = CString::new(path.to_str().unwrap()).unwrap();
    let handle = unsafe { dlopen(path.as_ptr(), 2) };
    if handle.is_null() {
        return Err(Failure(7, "cannot load explicit CUDA helper DSO".into()));
    }
    Ok(Library(handle))
}
unsafe fn boundary(error: *mut u8, capacity: usize, f: impl FnOnce() -> Result<()>) -> c_int {
    if capacity != 0 && error.is_null() {
        return 2;
    }
    if capacity != 0 {
        unsafe { *error = 0 };
    }
    take_cleanup_error();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
    let failure = match result {
        Ok(Ok(())) => None,
        Ok(Err(e)) => Some(e),
        Err(e) => Some(Failure(
            3,
            e.downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| e.downcast_ref::<&str>().copied())
                .unwrap_or("native warp panic")
                .into(),
        )),
    };
    let cleanup = take_cleanup_error();
    let failure = if cleanup != 0 {
        Some(Failure(3, format!("cleanup CUDA code {cleanup}")))
    } else {
        failure
    };
    if let Some(Failure(code, message)) = failure {
        if capacity != 0 {
            let n = message.len().min(capacity - 1);
            unsafe {
                ptr::copy_nonoverlapping(message.as_ptr(), error, n);
                *error.add(n) = 0;
            }
        }
        code
    } else {
        0
    }
}

#[link(name = "cuda")]
extern "C" {
    fn cuStreamGetCtx(stream: *mut c_void, context: *mut *mut c_void) -> c_int;
    fn cuPointerGetAttributes(
        count: u32,
        attributes: *mut u32,
        data: *mut *mut c_void,
        pointer: u64,
    ) -> c_int;
    fn cuMemGetAddressRange_v2(base: *mut u64, bytes: *mut usize, pointer: u64) -> c_int;
    fn cuMemcpyDtoHAsync_v2(
        host: *mut c_void,
        device: u64,
        bytes: usize,
        stream: *mut c_void,
    ) -> c_int;
}
#[link(name = "cudart")]
extern "C" {
    fn cudaMalloc(pointer: *mut *mut c_void, bytes: usize) -> c_int;
    fn cudaFree(pointer: *mut c_void) -> c_int;
    fn cudaGetLastError() -> c_int;
}
struct Allocation {
    pointer: *mut c_void,
    stream: usize,
}
impl Allocation {
    fn new(bytes: usize, stream: usize) -> Result<Self> {
        let mut pointer = ptr::null_mut();
        let code = unsafe { cudaMalloc(&mut pointer, bytes) };
        if code != 0 {
            unsafe { cudaGetLastError() };
        }
        cuda_ok(code, "allocate context-attributed warp memory")?;
        Ok(Self { pointer, stream })
    }
}
impl Drop for Allocation {
    fn drop(&mut self) {
        let stream = self.stream as *mut c_void;
        if unsafe { cudaFree(self.pointer) } != 0
            || unsafe { crate::cuda::test_runtime::cudaStreamSynchronize(stream) } != 0
        {
            std::process::abort();
        }
    }
}
struct StreamDrain(usize);
impl Drop for StreamDrain {
    fn drop(&mut self) {
        let code =
            unsafe { crate::cuda::test_runtime::cudaStreamSynchronize(self.0 as *mut c_void) };
        // An unproved drain cannot release foreign leases safely.
        if code != 0 {
            std::process::abort();
        }
    }
}

pub struct Owner {
    context: usize,
    stream: usize,
    adapter: Adapter,
    #[cfg(feature = "nvjpeg2k")]
    pool: Option<Pool>,
    #[cfg(feature = "nvjpeg2k")]
    source_buffers: Option<SourceBuffers>,
    workspace: Option<Workspace>,
    stages: HashMap<u32, Option<CoordinateStage>>,
    mapping: Option<MappingKey>,
}
#[cfg(feature = "nvjpeg2k")]
struct SourceBuffers {
    count: usize,
    decoded: Allocation,
    u16_source: Allocation,
}
struct Workspace {
    count: usize,
    x: Allocation,
    y: Allocation,
    raw: Allocation,
    map: Allocation,
    counts: Allocation,
}
struct MappingKey {
    // Retaining the identity prevents reuse after a released grid address is recycled.
    grid: Arc<()>,
    shape: [usize; 2],
    epsg: u32,
    transform: [u64; 6],
}
impl MappingKey {
    fn matches(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.grid, &other.grid)
            && self.shape == other.shape
            && self.epsg == other.epsg
            && self.transform == other.transform
    }
}
pub struct PreparedGrid {
    identity: Arc<()>,
    context: usize,
    shape: [usize; 2],
    cells: InverseGrid,
}
impl Owner {
    fn check(&self) -> Result<()> {
        check_context(self.context, self.stream)
    }
    fn workspace(&mut self, count: usize) -> Result<()> {
        if self.workspace.as_ref().is_some_and(|w| w.count >= count) {
            return Ok(());
        }
        let bytes = product(count, 18)?;
        if bytes > memory_free().0 {
            return Err(Failure(4, "warp workspace resource limit".into()));
        }
        self.mapping = None;
        self.stages.clear();
        self.workspace = Some(Workspace {
            count,
            x: Allocation::new(count * 8, self.stream)?,
            y: Allocation::new(count * 8, self.stream)?,
            raw: Allocation::new(count, self.stream)?,
            map: Allocation::new(count, self.stream)?,
            counts: Allocation::new(56, self.stream)?,
        });
        Ok(())
    }
}
fn check_context(context: usize, stream: usize) -> Result<()> {
    let mut current = ptr::null_mut();
    cuda_ok(
        unsafe { crate::cuda::test_runtime::cuCtxGetCurrent(&mut current) },
        "current context",
    )?;
    if context == 0 || current as usize != context || stream <= 2 {
        return Err(invalid("current context or explicit stream mismatch"));
    }
    let mut bound = ptr::null_mut();
    cuda_ok(
        unsafe { cuStreamGetCtx(stream as *mut c_void, &mut bound) },
        "stream context",
    )?;
    if bound as usize != context {
        return Err(invalid("stream context mismatch"));
    }
    Ok(())
}
fn device_buffer(
    buffer: Buffer,
    needed: usize,
    alignment: usize,
    context: usize,
) -> Result<(usize, usize)> {
    if buffer.pointer == 0 || buffer.pointer % alignment != 0 || buffer.bytes < needed {
        return Err(invalid("device buffer alignment or extent"));
    }
    let end = buffer
        .pointer
        .checked_add(needed)
        .ok_or_else(|| invalid("device address overflow"))?;
    let mut bound: *mut c_void = ptr::null_mut();
    let mut attribute = 1u32;
    let mut data = (&mut bound as *mut *mut c_void).cast();
    cuda_pointer_ok(
        unsafe { cuPointerGetAttributes(1, &mut attribute, &mut data, buffer.pointer as u64) },
        "pointer context",
    )?;
    if bound.is_null() || bound as usize != context {
        return Err(invalid("device allocation context mismatch"));
    }
    let (mut base, mut bytes) = (0u64, 0usize);
    cuda_pointer_ok(
        unsafe { cuMemGetAddressRange_v2(&mut base, &mut bytes, buffer.pointer as u64) },
        "allocation extent",
    )?;
    if buffer.pointer < base as usize
        || buffer
            .pointer
            .checked_add(buffer.bytes)
            .is_none_or(|e| e > (base as usize).saturating_add(bytes))
    {
        return Err(invalid("device buffer exceeds allocation"));
    }
    Ok((buffer.pointer, end))
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_local_warp_open(
    context: usize,
    stream: usize,
    inverse: *const c_char,
    inverse_bytes: usize,
    helpers: *const c_char,
    helper_bytes: usize,
    out: *mut *mut Owner,
    error: *mut u8,
    capacity: usize,
) -> c_int {
    if !out.is_null() {
        unsafe { *out = ptr::null_mut() };
    }
    let mut pending = None;
    let code = unsafe {
        boundary(error, capacity, || {
            if out.is_null() {
                return Err(invalid("null owner output"));
            }
            check_context(context, stream)?;
            let mut device = 0;
            cuda_ok(cuCtxGetDevice(&mut device), "context device")?;
            let mut primary = ptr::null_mut();
            cuda_ok(
                crate::cuda::test_runtime::cuDevicePrimaryCtxRetain(&mut primary, device),
                "retain primary",
            )?;
            let same = primary as usize == context;
            cuda_ok(
                crate::cuda::test_runtime::cuDevicePrimaryCtxRelease(device),
                "release primary",
            )?;
            if !same {
                return Err(invalid("primary context required"));
            }
            let inverse = library_path(inverse, inverse_bytes)?;
            let helpers = library_path(helpers, helper_bytes)?;
            let adapter = Adapter {
                inverse: std::mem::transmute(inverse.symbol("cugeo_local_ortho_inverse")),
                inverse_prepare: std::mem::transmute(
                    inverse.symbol("cugeo_local_ortho_inverse_prepare"),
                ),
                inverse_prepare_device: std::mem::transmute(
                    inverse.symbol("cugeo_local_ortho_inverse_prepare_device"),
                ),
                inverse_release: std::mem::transmute(
                    inverse.symbol("cugeo_local_ortho_inverse_release"),
                ),
                inverse_info: std::mem::transmute(inverse.symbol("cugeo_local_ortho_inverse_info")),
                status: std::mem::transmute(helpers.symbol("cugeo_local_ortho_status")),
                push: std::mem::transmute(helpers.symbol("cugeo_local_ortho_range_push")),
                pop: std::mem::transmute(helpers.symbol("cugeo_local_ortho_range_pop")),
                _inverse: Arc::new(inverse),
                _helpers: helpers,
            };
            pending = Some(Box::new(Owner {
                context,
                stream,
                adapter,
                #[cfg(feature = "nvjpeg2k")]
                pool: None,
                #[cfg(feature = "nvjpeg2k")]
                source_buffers: None,
                workspace: None,
                stages: HashMap::new(),
                mapping: None,
            }));
            Ok(())
        })
    };
    if code == 0 {
        unsafe { *out = Box::into_raw(pending.take().unwrap()) };
    }
    code
}

fn device_axes(d: &Grid) -> Result<Vec<DeviceAxis>> {
    use crate::geolocation::numeric::{Enclosure, SourceAxis};
    let count = (d.width - 1)
        .checked_add(d.height - 1)
        .ok_or_else(|| invalid("axis count overflow"))?;
    product(count, size_of::<DeviceAxis>())?;
    let mut axes = Vec::new();
    axes.try_reserve_exact(count)
        .map_err(|_| Failure(4, "resource limit: device grid host axes".into()))?;
    for k in 0..2 {
        let n = if k == 0 { d.width } else { d.height };
        for i in 0..n - 1 {
            let center = d.center == 1;
            let axis = SourceAxis {
                offset: d.offset[k],
                step: d.step[k],
                index: i as u64,
                center,
                extent: if k == 0 {
                    d.source_width
                } else {
                    d.source_height
                } as u64,
            };
            let lo = if center && i == 0 { -0.5 } else { 0.0 };
            let hi = if i == n - 2 {
                if center {
                    1.5
                } else {
                    2.0
                }
            } else {
                1.0
            };
            let (lo, hi, kind) = match Enclosure::new(lo, hi).and_then(|b| axis.clip(b)) {
                Ok(Some(b)) => (b.lo, b.hi, 0),
                Ok(None) => (0.0, 0.0, 1),
                Err(_) => (0.0, 0.0, 3),
            };
            axes.push(DeviceAxis {
                lo,
                hi,
                kind,
                padding: 0,
            });
        }
    }
    Ok(axes)
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_local_warp_grid(
    owner: *mut Owner,
    description: *const Grid,
    out: *mut *mut PreparedGrid,
    receipt: *mut GridReceipt,
    error: *mut u8,
    capacity: usize,
) -> c_int {
    if !out.is_null() {
        unsafe { *out = ptr::null_mut() };
    }
    let mut pending = None;
    let code = unsafe {
        boundary(error, capacity, || {
            let owner = owner.as_ref().ok_or_else(|| invalid("null owner"))?;
            owner.check()?;
            let d = description.as_ref().ok_or_else(|| invalid("null grid"))?;
            let receipt = receipt
                .as_mut()
                .ok_or_else(|| invalid("null grid receipt"))?;
            if out.is_null()
                || d.size != size_of::<Grid>()
                || receipt.size != size_of::<GridReceipt>()
                || d.center > 1
                || d.has_nodata > 1
                || d.device > 1
            {
                return Err(invalid("grid descriptor"));
            }
            if d.epsg != 4326 {
                return Err(Failure(7, "grid chart requires EPSG:4326".into()));
            }
            let count = product(d.width, d.height)?;
            let bytes = product(count, 8)?;
            product(d.source_width, d.source_height)?;
            if d.width < 2
                || d.height < 2
                || d.longitude.is_null()
                || d.latitude.is_null()
                || d.longitude as usize % 8 != 0
                || d.latitude as usize % 8 != 0
                || d.longitude_bytes < bytes
                || d.latitude_bytes < bytes
            {
                return Err(invalid("grid shape, pointer or extent"));
            }
            let convention = if d.center == 1 {
                crate::geolocation::RegistrationConvention::PixelCenter
            } else {
                crate::geolocation::RegistrationConvention::PixelCorner
            };
            let registration = runtime(Registration::new(d.offset, d.step, convention))?;
            if d.device == 1 {
                product(product(d.width - 1, d.height - 1)?, size_of::<Cell>())?;
                for (pointer, extent) in [
                    (d.longitude, d.longitude_bytes),
                    (d.latitude, d.latitude_bytes),
                ] {
                    device_buffer(
                        Buffer {
                            pointer: pointer as usize,
                            bytes: extent,
                        },
                        bytes,
                        8,
                        owner.context,
                    )?;
                }
                let axes = device_axes(d)?;
                let buffer = owner
                    .adapter
                    .prepare_inverse_device(
                        (d as *const Grid).cast(),
                        &axes,
                        owner.stream as *mut c_void,
                    )
                    .map_err(|code| cuda_ok(code, "prepare device inverse").unwrap_err())?;
                let axis_bytes = (axes.len() * size_of::<DeviceAxis>()) as u64;
                *receipt = GridReceipt {
                    size: size_of::<GridReceipt>(),
                    device_bytes: buffer.bytes as u64,
                    temporary_device_bytes: buffer.temporary_bytes as u64,
                    host_cell_bytes: 0,
                    host_axis_bytes: axis_bytes,
                    h2d_bytes: axis_bytes,
                    stream_synchronizations: buffer.synchronizations as u64,
                    indexed: u64::from(buffer.indexed),
                };
                pending = Some(Box::new(PreparedGrid {
                    identity: Arc::new(()),
                    context: owner.context,
                    shape: [d.source_width, d.source_height],
                    cells: buffer,
                }));
                return Ok(());
            }
            let longitude = std::slice::from_raw_parts(d.longitude, count);
            let latitude = std::slice::from_raw_parts(d.latitude, count);
            let crs = runtime(Crs::from_epsg(4326))?;
            let geometry = runtime(GeolocationGrid::new(
                Coordinates::Dense {
                    x: runtime(CoordinateView::from_slice(
                        longitude,
                        d.width,
                        d.height,
                        d.width * 8,
                        8,
                    ))?,
                    y: runtime(CoordinateView::from_slice(
                        latitude,
                        d.width,
                        d.height,
                        d.width * 8,
                        8,
                    ))?,
                },
                d.source_width,
                d.source_height,
                &crs,
                registration,
                if d.has_nodata == 1 {
                    Some(d.x_nodata)
                } else {
                    None
                },
            ))?;
            let cells = cells(geometry);
            let buffer = owner
                .adapter
                .prepare_inverse(&cells, owner.stream as *mut c_void)
                .map_err(|code| cuda_ok(code, "prepare inverse").unwrap_err())?;
            *receipt = GridReceipt {
                size: size_of::<GridReceipt>(),
                device_bytes: buffer.bytes as u64,
                temporary_device_bytes: 0,
                host_cell_bytes: (cells.len() * size_of::<Cell>()) as u64,
                host_axis_bytes: 0,
                h2d_bytes: buffer.bytes as u64,
                stream_synchronizations: buffer.synchronizations as u64,
                indexed: u64::from(buffer.indexed),
            };
            pending = Some(Box::new(PreparedGrid {
                identity: Arc::new(()),
                context: owner.context,
                shape: [d.source_width, d.source_height],
                cells: buffer,
            }));
            Ok(())
        })
    };
    if code == 0 {
        unsafe { *out = Box::into_raw(pending.take().unwrap()) };
    } else if let Some(owner) = unsafe { owner.as_mut() } {
        owner.mapping = None;
    }
    code
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_local_warp_run(
    owner: *mut Owner,
    grid: *const PreparedGrid,
    request: *const Request,
    receipt: *mut Receipt,
    error: *mut u8,
    capacity: usize,
) -> c_int {
    let code = unsafe {
        boundary(error, capacity, || {
            let owner = owner.as_mut().ok_or_else(|| invalid("null owner"))?;
            let cached = owner.mapping.take();
            owner.check()?;
            let grid = grid.as_ref().ok_or_else(|| invalid("null prepared grid"))?;
            let d = request.as_ref().ok_or_else(|| invalid("null request"))?;
            let receipt = receipt.as_mut().ok_or_else(|| invalid("null receipt"))?;
            if d.size != size_of::<Request>()
                || receipt.size != size_of::<Receipt>()
                || d.reserved != 0
                || d.has_nodata > 1
                || d.modes == 0
                || d.modes > 3
                || d.epsg == 0
                || grid.context != owner.context
                || grid.shape != [d.source_width, d.source_height]
            {
                return Err(invalid("warp descriptor or grid source shape"));
            }
            let preparation = Instant::now();
            let count = product(d.width, d.height)?;
            let source_count = product(d.source_width, d.source_height)?;
            let bytes = product(count, 4)?;
            let source_bytes = product(source_count, 4)?;
            let stream = owner.stream as *mut c_void;
            let is_jp2 = !d.jp2.is_null();
            if is_jp2 && !cfg!(feature = "nvjpeg2k") {
                return Err(Failure(
                    7,
                    "JP2 requires the codec-enabled private build".into(),
                ));
            }
            if is_jp2 == (d.source.pointer != 0) || (!is_jp2 && d.jp2_bytes != 0) {
                return Err(invalid("exactly one source required"));
            }
            if !d.fill.is_finite() && !d.fill.is_nan()
                || (d.fill.is_finite() && !(d.fill as f32).is_finite())
                || (d.has_nodata == 1 && d.nodata.is_infinite())
            {
                return Err(invalid("fill/nodata must be Float32 finite or NaN"));
            }
            let mut ranges = Vec::new();
            if !is_jp2 {
                ranges.push(device_buffer(d.source, source_bytes, 4, owner.context)?);
            }
            let mut samplers = Vec::new();
            for mode in 0..2 {
                if d.modes & (1 << mode) == 0 {
                    continue;
                }
                let p = d.output[mode];
                ranges.push(device_buffer(p.pixels, bytes, 4, owner.context)?);
                ranges.push(device_buffer(p.status, count, 1, owner.context)?);
                ranges.push(device_buffer(
                    p.validity,
                    count.div_ceil(8),
                    1,
                    owner.context,
                )?);
                let plan = runtime(AffinePlan::new(
                    d.source_width,
                    d.source_height,
                    d.width,
                    d.height,
                    1,
                    DataType::F32,
                    [0., 1., 0., 0., 0., 1.],
                    WarpOptions {
                        nodata_policy: crate::warp::NodataPolicy::AnyBand,
                        invalid_output_policy: crate::warp::InvalidOutputPolicy::Fill,
                        interpolation: if mode == 0 {
                            Interpolation::Nearest
                        } else {
                            Interpolation::Bilinear
                        },
                        source_nodata: if d.has_nodata == 1 {
                            Some(d.nodata)
                        } else {
                            None
                        },
                        output_fill: d.fill,
                    },
                ))?;
                samplers.push((
                    mode,
                    runtime(cuda::Prepared::new(Arc::new(plan), owner.context))?,
                ));
            }
            for (i, a) in ranges.iter().enumerate() {
                if ranges[i + 1..].iter().any(|b| a.0 < b.1 && b.0 < a.1) {
                    return Err(invalid("source/output allocations overlap"));
                }
            }
            runtime(crate::AffinePlan::new(
                1,
                1,
                1,
                1,
                1,
                DataType::F32,
                d.transform,
                WarpOptions {
                    nodata_policy: crate::warp::NodataPolicy::AnyBand,
                    invalid_output_policy: crate::warp::InvalidOutputPolicy::Fill,
                    interpolation: Interpolation::Nearest,
                    source_nodata: None,
                    output_fill: 0.,
                },
            ))?;
            owner.workspace(count)?;
            if !owner.stages.contains_key(&d.epsg) {
                let stage = runtime(CoordinateStage::between(
                    &format!("EPSG:{}", d.epsg),
                    "EPSG:4326",
                    owner.context,
                    owner.workspace.as_ref().unwrap().count,
                ))?;
                owner.stages.insert(d.epsg, stage);
            }
            #[cfg(feature = "nvjpeg2k")]
            if is_jp2 && owner.pool.is_none() {
                let config = runtime(PoolConfig::automatic(owner.context))?;
                let config = runtime(PoolConfig::new(
                    owner.context,
                    config.resources(),
                    1,
                    0,
                    None,
                ))?;
                owner.pool = Some(match runtime(Pool::create(&config))? {
                    PoolAcquisition::Acquired(pool) => pool,
                    PoolAcquisition::WouldBlock => {
                        return Err(Failure(6, "codec pool busy".into()))
                    }
                });
            }
            let key = MappingKey {
                grid: Arc::clone(&grid.identity),
                shape: [d.width, d.height],
                epsg: d.epsg,
                transform: d.transform.map(f64::to_bits),
            };
            let reuse = cached.is_some_and(|cached| cached.matches(&key));
            let w = owner.workspace.as_ref().unwrap();
            let adapter = &owner.adapter;
            let _range = adapter.range("callable warp to resident");
            #[cfg(feature = "nvjpeg2k")]
            let mut decoder = None;
            #[cfg(feature = "nvjpeg2k")]
            if is_jp2 {
                let source = runtime(Jpeg2000Source::open(text_path(d.jp2, d.jp2_bytes)?))?;
                let options = runtime(Jpeg2000PrepareOptions::new(
                    owner.context,
                    owner.stream,
                    Jpeg2000BackendPolicy::DirectNvJpeg2000,
                    128 << 20,
                    Jpeg2000ScratchLimit::Unknown,
                    Jpeg2000ScratchLimit::Unknown,
                ))?
                .with_pool(owner.pool.as_ref().unwrap().clone());
                let prepared = runtime(source.prepare_device(options, None))?;
                if (
                    prepared.image().width(),
                    prepared.image().height(),
                    prepared.image().components(),
                    prepared.image().dtype(),
                ) != (d.source_width, d.source_height, 1, DataType::U16)
                {
                    return Err(Failure(7, "JP2 source requires matching UInt16 C1".into()));
                }
                decoder = Some(prepared);
                if !owner
                    .source_buffers
                    .as_ref()
                    .is_some_and(|buffers| buffers.count >= source_count)
                {
                    owner.source_buffers = Some(SourceBuffers {
                        count: source_count,
                        decoded: Allocation::new(source_bytes, owner.stream)?,
                        u16_source: Allocation::new(source_count * 2, owner.stream)?,
                    });
                }
            }
            receipt.preparation_seconds = preparation.elapsed().as_secs_f64();
            let tick = Instant::now();
            let events: [Event; 7] = std::array::from_fn(|_| Event::new());
            let mut executions = Vec::with_capacity(2);
            // Drop drains before any projection, sampler, decode or foreign lease.
            let _drain = StreamDrain(owner.stream);
            if d.producer_event != 0 {
                cuda_ok(
                    cudaStreamWaitEvent(stream, d.producer_event as *mut c_void, 0),
                    "producer event",
                )?;
            }
            let record = |i: usize| cuda_ok(cudaEventRecord(events[i].0, stream), "stage event");
            record(5)?;
            #[cfg(feature = "nvjpeg2k")]
            if let Some(decoder) = decoder.as_mut() {
                let buffers = owner.source_buffers.as_ref().unwrap();
                let _decode = adapter.range("native JPEG2000 decode and exact DN cast");
                let selection = runtime(Jpeg2000Selection::new(decoder.image(), 0, None))?;
                let spec = runtime(Jpeg2000DestinationSpec::new(
                    d.source_width,
                    d.source_height,
                    1,
                    DataType::U16,
                    d.source_width * 2,
                    2,
                    2,
                    source_count * 2,
                ))?;
                let submitted = runtime(decoder.enqueue_raw(
                    selection,
                    spec,
                    buffers.u16_source.pointer.cast(),
                    owner.stream,
                ))?;
                let Jpeg2000Submission::Submitted(mut execution) = submitted else {
                    return Err(Failure(6, "codec pool busy".into()));
                };
                runtime(execution.close())?;
                let cast: Cast =
                    std::mem::transmute(adapter._helpers.symbol("cugeo_local_ortho_cast"));
                cuda_ok(
                    cast(
                        buffers.u16_source.pointer.cast(),
                        buffers.decoded.pointer.cast(),
                        source_count,
                        stream,
                    ),
                    "DN cast",
                )?;
            }
            record(6)?;
            record(0)?;
            let source = d.source.pointer as *mut c_void;
            #[cfg(feature = "nvjpeg2k")]
            let source = if is_jp2 {
                owner.source_buffers.as_ref().unwrap().decoded.pointer
            } else {
                source
            };
            let mut projection = None;
            if !reuse {
                runtime(cuda::generate_grid_coordinates(
                    w.x.pointer.cast(),
                    w.y.pointer.cast(),
                    d.width,
                    d.height,
                    (0, 0),
                    d.transform,
                    owner.stream,
                ))?;
                projection = if let Some(stage) = owner.stages[&d.epsg].as_ref() {
                    Some(runtime(stage.enqueue(
                        w.x.pointer.cast(),
                        w.y.pointer.cast(),
                        count * 8,
                        w.raw.pointer.cast(),
                        count,
                        owner.stream,
                        "registered geolocation warp",
                    ))?)
                } else {
                    cuda_ok(
                        cudaMemsetAsync(w.raw.pointer, 0, count, stream),
                        "identity CRS status",
                    )?;
                    None
                };
                record(1)?;
                cuda_ok(
                    cudaMemsetAsync(w.counts.pointer, 0, 56, stream),
                    "inverse counts",
                )?;
                cuda_ok(
                    (adapter.inverse)(
                        grid.cells.pointer.cast(),
                        w.x.pointer.cast(),
                        w.y.pointer.cast(),
                        w.raw.pointer.cast(),
                        count,
                        stream,
                    ),
                    "inverse",
                )?;
                cuda_ok(
                    (adapter.status)(
                        w.raw.pointer.cast(),
                        w.map.pointer.cast(),
                        count,
                        w.counts.pointer.cast(),
                        stream,
                    ),
                    "inverse status",
                )?;
            } else {
                record(1)?;
            }
            record(2)?;
            for (mode, sampler) in &samplers {
                let _sample = adapter.range(if *mode == 0 {
                    "GPU nearest sampling"
                } else {
                    "GPU bilinear sampling"
                });
                let p = d.output[*mode];
                executions.push(runtime(sampler.enqueue_coordinate_map_roi(
                    source,
                    source_bytes,
                    d.source_width,
                    d.source_height,
                    d.source_width * 4,
                    4,
                    4,
                    p.pixels.pointer as *mut c_void,
                    bytes,
                    d.width,
                    d.height,
                    d.width * 4,
                    4,
                    4,
                    ptr::null(),
                    0,
                    p.validity.pointer as *mut u8,
                    count.div_ceil(8),
                    p.status.pointer as *mut u8,
                    count,
                    (0, 0),
                    Some((0, 0)),
                    owner.stream,
                    cuda::SourcePixelMap {
                        completion_event: 0,
                        x: w.x.pointer.cast(),
                        x_extent: count * 8,
                        y: w.y.pointer.cast(),
                        y_extent: count * 8,
                        status: w.map.pointer.cast(),
                        status_extent: count,
                    },
                ))?);
                record(3 + mode)?;
            }
            cuda_ok(
                crate::cuda::test_runtime::cudaStreamSynchronize(stream),
                "warp completion",
            )?;
            receipt.processing_seconds = tick.elapsed().as_secs_f64();
            if let Some(projection) = &mut projection {
                runtime(projection.finish(true))?;
            }
            for execution in &mut executions {
                runtime(execution.close_current())?;
            }
            receipt.device_seconds = [
                if reuse {
                    0.
                } else {
                    events[0].seconds_until(&events[1])
                },
                if reuse {
                    0.
                } else {
                    events[1].seconds_until(&events[2])
                },
                0.,
                0.,
            ];
            for (mode, _) in &samplers {
                receipt.device_seconds[2 + mode] = events
                    [if *mode == 1 && d.modes & 1 != 0 { 3 } else { 2 }]
                .seconds_until(&events[3 + mode]);
            }
            receipt.decode_seconds = events[5].seconds_until(&events[6]);
            cuda_ok(
                cuMemcpyDtoHAsync_v2(
                    receipt.inverse_counts.as_mut_ptr().cast(),
                    w.counts.pointer as u64,
                    56,
                    stream,
                ),
                "inverse count download",
            )?;
            cuda_ok(
                crate::cuda::test_runtime::cudaStreamSynchronize(stream),
                "receipt completion",
            )?;
            #[cfg(feature = "nvjpeg2k")]
            if let Some(decoder) = &mut decoder {
                runtime(decoder.close())?;
            }
            receipt.map_reused = u64::from(reuse);
            receipt.projection_points = if !reuse && owner.stages[&d.epsg].is_some() {
                count as u64
            } else {
                0
            };
            receipt.inverse_points = if reuse { 0 } else { count as u64 };
            receipt.workspace_bytes = (w.count * 18 + 56) as u64;
            receipt.retained_map_bytes = (count * 17 + 56) as u64;
            owner.mapping = Some(key);
            Ok(())
        })
    };
    if code != 0 {
        if let Some(owner) = unsafe { owner.as_mut() } {
            owner.mapping = None;
        }
    }
    code
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_local_warp_grid_close(
    grid: *mut *mut PreparedGrid,
    error: *mut u8,
    capacity: usize,
) -> c_int {
    unsafe {
        boundary(error, capacity, || {
            let slot = grid
                .as_mut()
                .ok_or_else(|| invalid("null grid handle slot"))?;
            if let Some(g) = (*slot).as_ref() {
                let mut current = ptr::null_mut();
                cuda_ok(
                    crate::cuda::test_runtime::cuCtxGetCurrent(&mut current),
                    "grid close context",
                )?;
                if current as usize != g.context {
                    return Err(invalid("grid close context mismatch"));
                }
                let consumed = *slot;
                *slot = ptr::null_mut();
                drop(Box::from_raw(consumed));
            }
            Ok(())
        })
    }
}
#[no_mangle]
pub unsafe extern "C" fn cugeo_local_warp_close(
    owner: *mut *mut Owner,
    error: *mut u8,
    capacity: usize,
) -> c_int {
    unsafe {
        boundary(error, capacity, || {
            let slot = owner
                .as_mut()
                .ok_or_else(|| invalid("null owner handle slot"))?;
            if let Some(o) = (*slot).as_ref() {
                o.check()?;
                cuda_ok(
                    crate::cuda::test_runtime::cudaStreamSynchronize(o.stream as *mut c_void),
                    "owner completion",
                )?;
                #[cfg(feature = "nvjpeg2k")]
                if let Some(pool) = &o.pool {
                    runtime(pool.trim())?;
                }
                let consumed = *slot;
                *slot = ptr::null_mut();
                drop(Box::from_raw(consumed));
            }
            Ok(())
        })
    }
}
