// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! C ABI for device execution of resolved routes.

use super::common::{call, prepared as admit_preparation, write_string, CError, CPreparationInfo};
use super::descriptors::CTransformIo3d;
#[cfg(feature = "cuda")]
use super::descriptors::{validate_io_3d, validate_io_3d_outputs, CStatus};
use super::resolution::{axis_order_value, handle, ResolutionHandle};
use crate::{Error, Result};
use std::ffi::{c_char, c_void};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

#[cfg(feature = "cuda")]
use crate::buffer::validate_bitmap_words;
#[cfg(feature = "cuda")]
use crate::cuda as gpu;
#[cfg(feature = "cuda")]
use crate::resolution::PreparedRoute;
#[cfg(feature = "cuda")]
use std::sync::Arc;

#[cfg(feature = "cuda")]
const DEVICE_ROUTE_API_VERSION: u32 = 3;

pub struct RoutePrepared {
    #[cfg(feature = "cuda")]
    inner: Arc<PreparedRoute>,
}

/// Scratch and completion storage. The workspace doubles as the execution
/// handle and retains the prepared route, so device grids outlive every
/// execution that reads them.
pub struct RouteWorkspace {
    #[cfg(feature = "cuda")]
    prepared: Arc<PreparedRoute>,
    #[cfg(feature = "cuda")]
    scratch: gpu::DeviceAllocation,
    #[cfg(feature = "cuda")]
    maximum_rows: usize,
    #[cfg(feature = "cuda")]
    event: *mut c_void,
    busy: AtomicBool,
    captured: AtomicBool,
    stream: AtomicUsize,
}

/// A prepared row choice as the route launch reads it. Mirrors
/// `RouteChoiceArgs` in `kernels/cuda/operations/route.cu`.
#[cfg(feature = "cuda")]
#[repr(C)]
struct CRouteChoice {
    /// Device memory.
    entries: *const c_void,
    entry_count: usize,
    longitude_axis: u32,
    fallback: u32,
    /// Host memory.
    segments: *const c_void,
    segment_count: usize,
}

#[cfg(feature = "cuda")]
unsafe extern "C" {
    fn cugeo_proj_route_validate_binding(
        io: *const CTransformIo3d,
        causes: *const CStatus,
        context: usize,
        stream: usize,
        captured: *mut i32,
        message: *mut c_char,
        capacity: usize,
    ) -> i32;
    fn cugeo_proj_route_launch(
        io: *const CTransformIo3d,
        has_z: i32,
        causes: *const CStatus,
        steps: *const c_void,
        step_count: usize,
        prefix_count: usize,
        choice: *const CRouteChoice,
        retry: *const CRouteChoice,
        grids: *const c_void,
        projections: *const c_void,
        projection_count: usize,
        scratch: *mut c_void,
        maximum_rows: usize,
        context: usize,
        stream: usize,
        submitted: *mut i32,
        message: *mut c_char,
        capacity: usize,
    ) -> i32;
}

#[cfg(not(feature = "cuda"))]
fn cuda_unavailable() -> Error {
    Error::CudaUnavailable("library was built without the cuda feature".into())
}

/// Prepare the resolved operation for device execution in `context`, which
/// must be current. A resolution loaded from a record verifies each grid
/// against the record's digest.
#[no_mangle]
pub unsafe extern "C" fn cugeo_proj_route_prepare_cuda(
    resolution: *const ResolutionHandle,
    axis_order: u32,
    context: usize,
    resource: *mut c_void,
    memory_budget_bytes: usize,
    retained_input_bytes: usize,
    memory_info: *mut CPreparationInfo,
    out: *mut *mut RoutePrepared,
    error: *mut CError,
) -> u32 {
    if !out.is_null() {
        *out = std::ptr::null_mut();
    }
    call(error, || {
        admit_preparation::<()>(
            memory_budget_bytes,
            retained_input_bytes,
            memory_info,
            |budget| {
                let _ = budget;
                (|| {
                    if out.is_null() {
                        return Err(Error::InvalidArgument("out pointer is null".into()));
                    }
                    *out = std::ptr::null_mut();
                    let resolution = handle(resolution, "resolution")?;
                    let axis_order = axis_order_value(axis_order)?;
                    #[cfg(feature = "cuda")]
                    {
                        let prepared = budget.scoped(|| {
                            resolution.resolution.prepare_route_cuda(
                                axis_order,
                                resolution.record_grids.as_deref(),
                                context,
                                gpu::DeviceResource::retain(resource),
                                budget,
                            )
                        })?;
                        *out = Box::into_raw(budget.boxed(RoutePrepared {
                            inner: budget.arc(prepared)?,
                        })?);
                        Ok(())
                    }
                    #[cfg(not(feature = "cuda"))]
                    {
                        let _ = (resolution, axis_order, context, resource);
                        Err(cuda_unavailable())
                    }
                })()
                .map(|value| (value, 0))
            },
        )
        .map(|_| ())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_proj_route_explain(
    prepared: *const RoutePrepared,
    buffer: *mut c_char,
    capacity: usize,
    required: *mut usize,
    error: *mut CError,
) -> u32 {
    call(error, || {
        let prepared = handle(prepared, "prepared route")?;
        #[cfg(feature = "cuda")]
        {
            write_string(&prepared.inner.explain, buffer, capacity, required)
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (prepared, buffer, capacity, required, write_string);
            Err(cuda_unavailable())
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_proj_route_prepared_release(prepared: *mut RoutePrepared) {
    if !prepared.is_null() {
        drop(Box::from_raw(prepared));
    }
}

/// `cugeo_proj_device_route_view_v1`.
#[repr(C)]
pub struct CDeviceRouteViewV1 {
    abi_size: u32,
    api_version: u32,
    step_count: u32,
    grid_count: u32,
    steps: *const std::ffi::c_void,
    grids: *const std::ffi::c_void,
    context: usize,
}

/// Retains the prepared route whose device tables a caller kernel reads.
pub struct DeviceRouteLease {
    #[cfg(feature = "cuda")]
    _prepared: Arc<PreparedRoute>,
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_proj_experimental_device_route_lease_v1(
    prepared: *const RoutePrepared,
    view: *mut CDeviceRouteViewV1,
    lease: *mut *mut DeviceRouteLease,
    error: *mut CError,
) -> u32 {
    call(error, || {
        if view.is_null() || lease.is_null() {
            return Err(Error::InvalidArgument(
                "device route view or lease pointer is null".into(),
            ));
        }
        *view = std::mem::zeroed();
        *lease = std::ptr::null_mut();
        let prepared = handle(prepared, "prepared route")?;
        #[cfg(feature = "cuda")]
        {
            let inner = &prepared.inner;
            if !inner.projections.is_empty() {
                return Err(Error::Unsupported(
                    "a route with a projection step has no device-callable form".into(),
                ));
            }
            if inner.choice.is_some() {
                return Err(Error::Unsupported(
                    "a route that runs PROJ's choice of operation for each row has no \
                     device-callable form"
                        .into(),
                ));
            }
            let count = |value: usize| {
                u32::try_from(value).map_err(|_| {
                    Error::Unsupported("the prepared route exceeds the device view".into())
                })
            };
            let described = CDeviceRouteViewV1 {
                abi_size: std::mem::size_of::<CDeviceRouteViewV1>() as u32,
                api_version: DEVICE_ROUTE_API_VERSION,
                step_count: count(inner.steps.len())?,
                grid_count: count(inner.grid_count)?,
                steps: inner.step_table.as_ptr(),
                grids: inner.grid_table.as_ptr(),
                context: inner.context,
            };
            super::resolution::store(
                lease,
                DeviceRouteLease {
                    _prepared: Arc::clone(inner),
                },
            )?;
            *view = described;
            Ok(())
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = prepared;
            Err(cuda_unavailable())
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_proj_experimental_device_route_lease_release_v1(
    lease: *mut DeviceRouteLease,
) {
    if !lease.is_null() {
        drop(Box::from_raw(lease));
    }
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_proj_route_workspace_create(
    prepared: *const RoutePrepared,
    maximum_rows: usize,
    memory_budget_bytes: usize,
    retained_input_bytes: usize,
    memory_info: *mut CPreparationInfo,
    out: *mut *mut RouteWorkspace,
    error: *mut CError,
) -> u32 {
    if !out.is_null() {
        *out = std::ptr::null_mut();
    }
    call(error, || {
        admit_preparation::<()>(
            memory_budget_bytes,
            retained_input_bytes,
            memory_info,
            |budget| {
                let _ = budget;
                (|| {
                    if out.is_null() {
                        return Err(Error::InvalidArgument("out pointer is null".into()));
                    }
                    *out = std::ptr::null_mut();
                    let prepared = handle(prepared, "prepared route")?;
                    #[cfg(feature = "cuda")]
                    {
                        gpu::validate_context(prepared.inner.context)?;
                        let bytes = maximum_rows
                            .checked_mul(prepared.inner.scratch_bytes_per_row)
                            .ok_or_else(|| {
                                Error::InvalidArgument(
                                    "workspace row capacity overflows size_t".into(),
                                )
                            })?;
                        prepared.inner.resource.admit(prepared.inner.context)?;
                        let _device = budget.reserve(bytes)?;
                        let scratch = prepared.inner.resource.allocate(bytes)?;
                        let event = gpu::event_create()?;
                        *out = Box::into_raw(budget.boxed(RouteWorkspace {
                            prepared: Arc::clone(&prepared.inner),
                            scratch,
                            maximum_rows,
                            event,
                            busy: AtomicBool::new(false),
                            captured: AtomicBool::new(false),
                            stream: AtomicUsize::new(0),
                        })?);
                        Ok(())
                    }
                    #[cfg(not(feature = "cuda"))]
                    {
                        let _ = (prepared, maximum_rows);
                        Err(cuda_unavailable())
                    }
                })()
                .map(|value| (value, 0))
            },
        )
        .map(|_| ())
    })
}

/// Enqueue rows on `stream`. `io.failure_causes` may be null; otherwise it
/// receives one `cugeo_proj_row_failure` byte per row. A route of a
/// two-dimensional pair takes zero-initialized `z` and `out_z`. On success, and on a
/// failure after submission, `*execution` receives the workspace, which stays
/// busy until `cugeo_proj_route_execution_release`.
#[no_mangle]
pub unsafe extern "C" fn cugeo_proj_route_enqueue(
    prepared: *const RoutePrepared,
    workspace: *mut RouteWorkspace,
    io: *const CTransformIo3d,
    stream: usize,
    execution: *mut *mut RouteWorkspace,
    error: *mut CError,
) -> u32 {
    call(error, || {
        if execution.is_null() {
            return Err(Error::InvalidArgument("execution pointer is null".into()));
        }
        *execution = std::ptr::null_mut();
        let prepared = handle(prepared, "prepared route")?;
        let workspace = workspace
            .as_mut()
            .ok_or_else(|| Error::InvalidArgument("workspace is null".into()))?;
        let io = io
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("transform IO is null".into()))?;
        #[cfg(feature = "cuda")]
        {
            let dimensions = prepared.inner.dimensions;
            let count = validate_io_3d(io, dimensions)?;
            validate_io_3d_outputs(io, count, dimensions)?;
            if count > workspace.maximum_rows {
                return Err(Error::Buffer(format!(
                    "workspace capacity is {} rows, but enqueue requires {count}",
                    workspace.maximum_rows
                )));
            }
            if !Arc::ptr_eq(&workspace.prepared, &prepared.inner) {
                return Err(Error::InvalidArgument(
                    "workspace was created for a different prepared route".into(),
                ));
            }
            if let Some(bitmap) = io.output_validity.as_ref() {
                validate_bitmap_words(
                    bitmap.data as usize,
                    bitmap.extent_bytes,
                    bitmap.bit_offset,
                    count,
                )?;
            }
            let route = &prepared.inner;
            let causes_pointer = io.failure_causes.cast_const();
            let mut message = [0 as c_char; 512];
            let mut captured = 0;
            gpu::classify(
                cugeo_proj_route_validate_binding(
                    io,
                    causes_pointer,
                    route.context,
                    stream,
                    &mut captured,
                    message.as_mut_ptr(),
                    message.len(),
                ),
                &message,
            )?;
            if workspace
                .busy
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                .is_err()
            {
                return Err(Error::Busy);
            }
            workspace.stream.store(stream, Ordering::Release);
            let mut submitted = 0;
            let wire = |choice: &crate::resolution::PreparedChoice| CRouteChoice {
                entries: choice.entries.as_ptr(),
                entry_count: choice.entry_count,
                longitude_axis: choice.longitude_axis,
                fallback: choice.fallback,
                segments: choice.segments.as_ptr().cast(),
                segment_count: choice.segments.len(),
            };
            let choice = route.choice.as_ref().map(wire);
            let alternatives = route.alternatives.as_ref().map(wire);
            let pointer = |choice: &Option<CRouteChoice>| {
                choice
                    .as_ref()
                    .map_or(std::ptr::null(), |choice| choice as *const CRouteChoice)
            };
            let launch = gpu::classify(
                cugeo_proj_route_launch(
                    io,
                    i32::from(dimensions == 3),
                    causes_pointer,
                    route.steps.as_ptr().cast(),
                    route.steps.len(),
                    route.prefix,
                    pointer(&choice),
                    if choice.is_some() {
                        pointer(&choice)
                    } else {
                        pointer(&alternatives)
                    },
                    route.grid_table.as_ptr(),
                    route.projections.as_ptr().cast(),
                    route.projections.len(),
                    workspace.scratch.as_ptr(),
                    workspace.maximum_rows,
                    route.context,
                    stream,
                    &mut submitted,
                    message.as_mut_ptr(),
                    message.len(),
                ),
                &message,
            )
            .and_then(|()| {
                if captured == 0 {
                    gpu::event_record(workspace.event, stream)
                } else {
                    Ok(())
                }
            });
            match launch {
                Ok(()) => {
                    workspace.captured.store(captured != 0, Ordering::Release);
                    *execution = workspace;
                    Ok(())
                }
                Err(failure) => {
                    if submitted != 0 {
                        workspace.captured.store(true, Ordering::Release);
                        *execution = workspace;
                    } else {
                        workspace.busy.store(false, Ordering::Release);
                    }
                    Err(failure)
                }
            }
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (prepared, workspace, io, stream);
            Err(cuda_unavailable())
        }
    })
}

#[cfg(feature = "cuda")]
fn finish(execution: &RouteWorkspace, wait: bool) -> Result<bool> {
    if !execution.busy.load(Ordering::Acquire) {
        return Ok(true);
    }
    let stream = execution.stream.load(Ordering::Acquire);
    if execution.captured.load(Ordering::Acquire) {
        if wait {
            gpu::stream_wait(stream)?;
            Ok(true)
        } else {
            gpu::stream_query(stream)
        }
    } else if wait {
        gpu::event_wait(execution.event)?;
        Ok(true)
    } else {
        gpu::event_query(execution.event)
    }
}

#[cfg(not(feature = "cuda"))]
fn finish(_execution: &RouteWorkspace, _wait: bool) -> Result<bool> {
    Err(cuda_unavailable())
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_proj_route_execution_query(
    execution: *mut RouteWorkspace,
    complete: *mut i32,
    error: *mut CError,
) -> u32 {
    call(error, || {
        if complete.is_null() {
            return Err(Error::InvalidArgument("complete is null".into()));
        }
        let execution = handle(execution.cast_const(), "execution")?;
        *complete = i32::from(finish(execution, false)?);
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_proj_route_execution_wait(
    execution: *mut RouteWorkspace,
    error: *mut CError,
) -> u32 {
    call(error, || {
        finish(handle(execution.cast_const(), "execution")?, true)?;
        Ok(())
    })
}

/// Wait for the execution and end its ownership of the workspace.
#[no_mangle]
pub unsafe extern "C" fn cugeo_proj_route_execution_release(execution: *mut RouteWorkspace) {
    if let Some(execution) = execution.as_ref() {
        let _ = finish(execution, true);
        execution.captured.store(false, Ordering::Release);
        execution.stream.store(0, Ordering::Release);
        execution.busy.store(false, Ordering::Release);
    }
}

/// Release a workspace. Pending work is waited for first.
#[no_mangle]
pub unsafe extern "C" fn cugeo_proj_route_workspace_release(workspace: *mut RouteWorkspace) {
    if workspace.is_null() {
        return;
    }
    cugeo_proj_route_execution_release(workspace);
    let workspace = Box::from_raw(workspace);
    #[cfg(feature = "cuda")]
    gpu::event_destroy(workspace.event);
    drop(workspace);
}

#[cfg(test)]
mod tests {
    use super::CDeviceRouteViewV1;
    use std::mem::{offset_of, size_of};

    #[test]
    fn device_view_layout_matches_the_header() {
        assert_eq!(size_of::<CDeviceRouteViewV1>(), 40);
        assert_eq!(offset_of!(CDeviceRouteViewV1, steps), 16);
        assert_eq!(offset_of!(CDeviceRouteViewV1, context), 32);
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn row_choice_layout_matches_the_launch() {
        use super::CRouteChoice;
        assert_eq!(size_of::<CRouteChoice>(), 40);
        assert_eq!(offset_of!(CRouteChoice, entry_count), 8);
        assert_eq!(offset_of!(CRouteChoice, longitude_axis), 16);
        assert_eq!(offset_of!(CRouteChoice, fallback), 20);
        assert_eq!(offset_of!(CRouteChoice, segments), 24);
        assert_eq!(offset_of!(CRouteChoice, segment_count), 32);
    }
}

#[cfg(all(test, feature = "cuda"))]
mod device_tests {
    use super::super::common::CError;
    use super::super::descriptors::{CBuffer, CStatus, CTransformIo3d};
    use super::*;
    use crate::resolution::{
        resolve, AxisOrder, ChoiceEntry, CrsBox, Resolution, ResolutionRequest,
    };
    use std::mem::size_of;

    const ROW_OK: u8 = 0;
    const ROW_OUT_OF_DOMAIN: u8 = 3;
    const MEMCPY_HOST_TO_DEVICE: i32 = 1;
    const MEMCPY_DEVICE_TO_HOST: i32 = 2;

    unsafe extern "C" {
        #[link_name = "cudaMalloc"]
        fn cuda_malloc(pointer: *mut *mut c_void, bytes: usize) -> i32;
        #[link_name = "cudaFree"]
        fn cuda_free(pointer: *mut c_void) -> i32;
        #[link_name = "cudaMemcpy"]
        fn cuda_memcpy(to: *mut c_void, from: *const c_void, bytes: usize, kind: i32) -> i32;
        #[link_name = "cuCtxGetCurrent"]
        fn cu_ctx_get_current(context: *mut usize) -> i32;
    }

    /// The primary context of the first device, made current.
    fn context() -> usize {
        let mut context = 0;
        unsafe {
            assert_eq!(cuda_free(std::ptr::null_mut()), 0, "a CUDA device");
            assert_eq!(cu_ctx_get_current(&mut context), 0);
        }
        assert_ne!(context, 0);
        context
    }

    struct Device(*mut c_void);

    impl Device {
        fn new(bytes: usize) -> Self {
            let mut pointer = std::ptr::null_mut();
            assert_eq!(unsafe { cuda_malloc(&mut pointer, bytes.max(1)) }, 0);
            Self(pointer)
        }

        fn upload(values: &[f64]) -> Self {
            let bytes = std::mem::size_of_val(values);
            let buffer = Self::new(bytes);
            let copied = unsafe {
                cuda_memcpy(
                    buffer.0,
                    values.as_ptr().cast(),
                    bytes,
                    MEMCPY_HOST_TO_DEVICE,
                )
            };
            assert_eq!(copied, 0);
            buffer
        }

        fn download<T: Copy + Default>(&self, count: usize) -> Vec<T> {
            let mut values = vec![T::default(); count];
            let copied = unsafe {
                cuda_memcpy(
                    values.as_mut_ptr().cast(),
                    self.0,
                    size_of::<T>() * count,
                    MEMCPY_DEVICE_TO_HOST,
                )
            };
            assert_eq!(copied, 0);
            values
        }
    }

    impl Drop for Device {
        fn drop(&mut self) {
            unsafe { cuda_free(self.0) };
        }
    }

    fn buffer(device: &Device, count: usize) -> CBuffer {
        CBuffer {
            abi_size: size_of::<CBuffer>() as u32,
            reserved: 0,
            data: device.0,
            extent_bytes: 8 * count,
            offset_bytes: 0,
            stride_bytes: 8,
            count,
        }
    }

    fn check(code: u32, error: &CError) {
        let message = unsafe { std::ffi::CStr::from_ptr(error.message.as_ptr()) };
        assert_eq!(code, 0, "{}", message.to_string_lossy());
    }

    /// Rows `(x, y)` through the device route of `resolution`: each output
    /// row and its status.
    fn run(
        resolution: &Resolution,
        axis_order: AxisOrder,
        context: usize,
        x: &[f64],
        y: &[f64],
    ) -> Vec<(f64, f64, u8)> {
        let prepared = RoutePrepared {
            inner: Arc::new(
                resolution
                    .prepare_route_cuda(
                        axis_order,
                        None,
                        context,
                        gpu::DeviceResource::builtin(),
                        &crate::proj::crs::preparation::Preparation::new(None, 0).unwrap(),
                    )
                    .unwrap(),
            ),
        };
        let count = x.len();
        let (input_x, input_y) = (Device::upload(x), Device::upload(y));
        let (out_x, out_y) = (Device::new(8 * count), Device::new(8 * count));
        let status = Device::new(count);
        let io = CTransformIo3d {
            abi_size: size_of::<CTransformIo3d>() as u32,
            reserved: 0,
            x: buffer(&input_x, count),
            y: buffer(&input_y, count),
            z: unsafe { std::mem::zeroed() },
            out_x: buffer(&out_x, count),
            out_y: buffer(&out_y, count),
            out_z: unsafe { std::mem::zeroed() },
            input_validity: std::ptr::null(),
            output_validity: std::ptr::null_mut(),
            status: CStatus {
                abi_size: size_of::<CStatus>() as u32,
                reserved: 0,
                data: status.0.cast(),
                extent_bytes: count,
                offset_bytes: 0,
                stride_bytes: 1,
                count,
            },
            failure_causes: std::ptr::null_mut(),
        };
        let mut error = CError {
            abi_size: size_of::<CError>() as u32,
            code: 0,
            message: [0; 512],
        };
        unsafe {
            let mut workspace = std::ptr::null_mut();
            check(
                cugeo_proj_route_workspace_create(
                    &prepared,
                    count,
                    0,
                    0,
                    std::ptr::null_mut(),
                    &mut workspace,
                    &mut error,
                ),
                &error,
            );
            let mut execution = std::ptr::null_mut();
            check(
                cugeo_proj_route_enqueue(&prepared, workspace, &io, 0, &mut execution, &mut error),
                &error,
            );
            check(
                cugeo_proj_route_execution_wait(execution, &mut error),
                &error,
            );
            cugeo_proj_route_execution_release(execution);
            cugeo_proj_route_workspace_release(workspace);
        }
        let (out_x, out_y) = (out_x.download::<f64>(count), out_y.download::<f64>(count));
        let status = status.download::<u8>(count);
        (0..count)
            .map(|row| (out_x[row], out_y[row], status[row]))
            .collect()
    }

    /// An entry over the longitude/latitude box `[west, south, east, north]`
    /// of a source CRS whose native axis order is latitude first.
    fn entry(candidate: Option<usize>, bounds: [f64; 4], accuracy: f64, area: f64) -> ChoiceEntry {
        let always_xy = CrsBox {
            min_x: bounds[0],
            min_y: bounds[1],
            max_x: bounds[2],
            max_y: bounds[3],
        };
        ChoiceEntry {
            candidate,
            rank: 0,
            native: CrsBox {
                min_x: bounds[1],
                min_y: bounds[0],
                max_x: bounds[3],
                max_y: bounds[2],
            },
            always_xy,
            pseudo_area: area,
            accuracy,
            offshore: false,
            unknown_area_name: false,
            priority: false,
        }
    }

    /// Entries that reach each rule of PROJ's choice: an offshore entry that
    /// never replaces, an unnamed area that a named one replaces and that
    /// never replaces a named one, a priority pick that a smaller area of
    /// equal accuracy does not replace, and an entry whose candidate rows do
    /// not run.
    fn synthetic_entries() -> Vec<ChoiceEntry> {
        vec![
            entry(Some(0), [12.0, 47.0, 23.0, 52.0], 6.0, 55.0),
            ChoiceEntry {
                offshore: true,
                ..entry(Some(1), [12.0, 48.0, 16.0, 51.0], 1.0, 12.0)
            },
            ChoiceEntry {
                unknown_area_name: true,
                ..entry(Some(1), [15.0, 48.0, 19.0, 50.0], 1.0, 8.0)
            },
            entry(Some(0), [17.0, 48.0, 21.0, 50.0], 1.0, 4.0),
            ChoiceEntry {
                unknown_area_name: true,
                ..entry(Some(1), [18.0, 48.5, 20.0, 49.5], 1.0, 2.0)
            },
            ChoiceEntry {
                priority: true,
                ..entry(Some(1), [20.0, 47.0, 23.0, 49.0], 3.0, 6.0)
            },
            entry(Some(0), [21.0, 47.5, 22.0, 48.5], 3.0, 1.0),
            entry(None, [10.0, 53.0, 12.0, 54.0], 0.5, 2.0),
        ]
    }

    /// Longitude/latitude rows over the entries, and the same rows 360
    /// degrees east and west.
    fn rows() -> Vec<(f64, f64)> {
        let mut rows = Vec::new();
        for shift in [0.0, 360.0, -360.0] {
            for column in 0..60 {
                for row in 0..32 {
                    rows.push((
                        9.875 + 0.25 * f64::from(column) + shift,
                        46.375 + 0.25 * f64::from(row),
                    ));
                }
            }
        }
        rows
    }

    /// Runs of `rows` with each candidate forced in turn: `forced[slot]`.
    fn forced_runs(
        resolution: &Resolution,
        axis_order: AxisOrder,
        context: usize,
        x: &[f64],
        y: &[f64],
    ) -> Vec<Vec<(f64, f64, u8)>> {
        let mut forced = resolution.clone();
        let count = resolution.row_choice.as_ref().unwrap().candidates.len();
        (0..count)
            .map(|slot| {
                let choice = forced.row_choice.as_mut().unwrap();
                choice.entries = Vec::new();
                choice.fallback = Some(slot);
                run(&forced, axis_order, context, x, y)
            })
            .collect()
    }

    /// Each device row has the outcome of the candidate `table` picks for it:
    /// bit for bit the run forced to that candidate and to no other, or, unless
    /// `transforms` requires every picked row to be `OK`, that run's failure
    /// status; a row without a pick fails `OUT_OF_DOMAIN`. Returns the picks.
    fn assert_rows_run_the_pick(
        table: &crate::resolution::OrderedChoice,
        rows: &[(f64, f64)],
        device: &[(f64, f64, u8)],
        forced: &[Vec<(f64, f64, u8)>],
        axis_order: AxisOrder,
        transforms: bool,
    ) -> std::collections::BTreeSet<Option<usize>> {
        let mut picks = std::collections::BTreeSet::new();
        for (row, &(x, y)) in rows.iter().enumerate() {
            let pick = table.choose(x, y);
            picks.insert(pick);
            let (out_x, out_y, status) = device[row];
            let Some(slot) = pick else {
                assert_eq!(status, ROW_OUT_OF_DOMAIN, "{axis_order:?} ({x}, {y})");
                continue;
            };
            if transforms {
                assert_eq!(status, ROW_OK, "{axis_order:?} ({x}, {y})");
            }
            assert_eq!(status, forced[slot][row].2, "{axis_order:?} ({x}, {y})");
            if status != ROW_OK {
                continue;
            }
            let ran: Vec<usize> = forced
                .iter()
                .enumerate()
                .filter(|(_, rows)| {
                    let (fx, fy, fstatus) = rows[row];
                    fstatus == ROW_OK
                        && fx.to_bits() == out_x.to_bits()
                        && fy.to_bits() == out_y.to_bits()
                })
                .map(|(candidate, _)| candidate)
                .collect();
            assert_eq!(ran, [slot], "{axis_order:?} ({x}, {y})");
        }
        picks
    }

    #[test]
    #[ignore = "needs a CUDA device; tools/test-gpu.sh runs it"]
    fn device_rows_on_entry_box_edges_run_the_candidate_the_host_choice_picks() {
        let context = context();
        let resolution = resolve(&ResolutionRequest {
            preparation: None,
            source: "EPSG:5514",
            target: "EPSG:4326",
            area_of_interest: None,
            resources: None,
            pin: None,
            epoch: None,
        })
        .unwrap();
        let choice = resolution
            .row_choice
            .as_ref()
            .expect("PROJ picks per point");
        for axis_order in [AxisOrder::AlwaysXy, AxisOrder::Native] {
            let table = choice.ordered(axis_order);
            let rows = table.edge_rows();
            let (x, y): (Vec<f64>, Vec<f64>) = rows.iter().copied().unzip();
            let forced = forced_runs(&resolution, axis_order, context, &x, &y);
            let device = run(&resolution, axis_order, context, &x, &y);
            // Outer edge rows fail under every candidate: they lie outside the
            // Krovak profile's limits after the datum shift.
            let picks =
                assert_rows_run_the_pick(&table, &rows, &device, &forced, axis_order, false);
            for slot in picks.into_iter().flatten() {
                let ran = rows.iter().zip(&device).any(|(&(x, y), &(_, _, status))| {
                    table.choose(x, y) == Some(slot) && status == ROW_OK
                });
                assert!(ran, "{axis_order:?}: an edge row runs candidate {slot}");
            }
        }
    }

    #[test]
    #[ignore = "needs a CUDA device; tools/test-gpu.sh runs it"]
    fn device_rows_run_the_candidate_the_host_choice_picks() {
        let context = context();
        let mut resolution = resolve(&ResolutionRequest {
            preparation: None,
            source: "EPSG:4156",
            target: "EPSG:4326",
            area_of_interest: None,
            resources: None,
            pin: None,
            epoch: None,
        })
        .unwrap();
        let real = resolution.row_choice.clone().expect("PROJ picks per point");
        assert!(real.candidates.len() > 1);
        assert_eq!(real.native_longitude_axis, Some(1));
        assert_eq!(real.always_xy_longitude_axis, Some(0));
        for axis_order in [AxisOrder::AlwaysXy, AxisOrder::Native] {
            let rows: Vec<(f64, f64)> = rows()
                .into_iter()
                .map(|(longitude, latitude)| match axis_order {
                    AxisOrder::AlwaysXy => (longitude, latitude),
                    AxisOrder::Native => (latitude, longitude),
                })
                .collect();
            let (x, y): (Vec<f64>, Vec<f64>) = rows.iter().copied().unzip();
            let forced = forced_runs(&resolution, axis_order, context, &x, &y);
            for fallback in [Some(0), None] {
                let choice = resolution.row_choice.as_mut().unwrap();
                choice.entries = synthetic_entries();
                choice.fallback = fallback;
                let table = choice.ordered(axis_order);
                let device = run(&resolution, axis_order, context, &x, &y);
                let picks =
                    assert_rows_run_the_pick(&table, &rows, &device, &forced, axis_order, true);
                assert!(picks.contains(&Some(0)) && picks.contains(&Some(1)));
                assert!(picks.contains(&None));
            }
        }
    }
}
