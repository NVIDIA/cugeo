// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::geolocation::{
    CoordinateType, CoordinateView, Coordinates, CudaExecution, CudaIo, CudaPlan, CudaPrepared,
    GeolocationGrid, Registration, RegistrationConvention,
};
use std::thread::ThreadId;

#[repr(C)]
pub struct CGeolocationField {
    pub(super) abi_size: u32,
    pub(super) dtype: u32,
    pub(super) residency: u32,
    pub(super) reserved: u32,
    pub(super) data: *const c_void,
    pub(super) extent_bytes: usize,
    pub(super) width: usize,
    pub(super) height: usize,
    pub(super) row_stride_bytes: usize,
    pub(super) column_stride_bytes: usize,
}

#[repr(C)]
pub struct CGeolocationOptions {
    pub(super) abi_size: u32,
    pub(super) form: u32,
    pub(super) source_width: usize,
    pub(super) source_height: usize,
    pub(super) x: CGeolocationField,
    pub(super) y: CGeolocationField,
    pub(super) crs: *const c_char,
    pub(super) offsets: [f64; 2],
    pub(super) steps: [f64; 2],
    pub(super) convention: u32,
    pub(super) has_x_nodata: u32,
    pub(super) x_nodata: f64,
    pub(super) host_memory_budget_bytes: usize,
    pub(super) retained_input_bytes: usize,
}

#[repr(C)]
pub struct CGeolocationPlanOptions {
    pub(super) abi_size: u32,
    pub(super) dtype: u32,
    pub(super) bands: usize,
    pub(super) destination: CGrid,
    pub(super) destination_crs: *const c_char,
    pub(super) interpolation: u32,
    pub(super) nodata_policy: u32,
    pub(super) invalid_output_policy: u32,
    pub(super) has_source_nodata: u32,
    pub(super) source_nodata: f64,
    pub(super) output_fill: f64,
    pub(super) host_memory_budget_bytes: usize,
    pub(super) retained_input_bytes: usize,
}

#[repr(C)]
pub struct CGeolocationPlanningOptions {
    pub(super) abi_size: u32,
    pub(super) budget_scope: u32,
    pub(super) budget_bytes: usize,
    pub(super) retained_input_bytes: usize,
    pub(super) retained_output_bytes: usize,
    pub(super) retained_output_known: u32,
    pub(super) reserved: u32,
}

#[repr(C)]
pub struct CGeolocationPlanningReceipt {
    pub(super) abi_size: u32,
    pub(super) reserved: u32,
    pub(super) allocation_count: u64,
    pub(super) allocated_bytes: u64,
    pub(super) host_to_device_bytes: u64,
    pub(super) device_to_host_bytes: u64,
    pub(super) wait_count: u64,
    pub(super) kernel_launches: u64,
    pub(super) forward_rows: u64,
    pub(super) inverse_rows: u64,
    pub(super) host_coordinate_rows: u64,
    pub(super) host_coordinate_calls: u64,
    pub(super) workspace_bytes: u64,
    pub(super) workers: u64,
    pub(super) host_report_bytes: u64,
    pub(super) retained_coordinate_bytes: u64,
    pub(super) borrowed_coordinate_span_bytes: u64,
    pub(super) metadata_reduction_bytes: u64,
    pub(super) query_capacity: u64,
    pub(super) seed_bytes: u64,
    pub(super) seed_construction_peak_bytes: u64,
    pub(super) peak_allocated_bytes: u64,
    pub(super) seed_sort_calls: u64,
    pub(super) seed_wave_samples: u64,
    pub(super) seed_resource_failures: u64,

    pub(super) compiled_seed_local_bytes_for_wave: u64,
    pub(super) compiled_inverse_local_bytes_for_wave: u64,
    pub(super) budget_scope: u32,
    pub(super) work_counts_complete: u32,
    pub(super) budget_bytes: u64,
    pub(super) known_peak_bytes: u64,
    pub(super) control_bytes: u64,
    pub(super) retained_input_bytes: u64,
    pub(super) retained_output_bytes: u64,
    pub(super) retained_output_known: u64,
    pub(super) preparation_attempts: u64,
    pub(super) resource_retries: u64,
    pub(super) admission_requests: u64,
    pub(super) admission_acquired: u64,
}

#[cfg(feature = "cuda")]
unsafe fn planning_receipt_output(
    output: *mut CGeolocationPlanningReceipt,
    facts: &crate::geolocation::planning_cuda::Counters,
) -> Result<()> {
    if let Some(output) = output.as_mut() {
        abi(
            output.abi_size,
            std::mem::size_of::<CGeolocationPlanningReceipt>(),
            "planning receipt",
        )?;
        if output.reserved != 0 {
            return Err(Error::InvalidArgument(
                "planning receipt reserved must be zero".into(),
            ));
        }
        macro_rules! counts {
            ($($field:ident),* $(,)?) => { $(output.$field = facts.$field as u64;)* };
        }
        counts!(
            allocation_count,
            allocated_bytes,
            host_to_device_bytes,
            device_to_host_bytes,
            wait_count,
            kernel_launches,
            forward_rows,
            inverse_rows,
            host_coordinate_rows,
            host_coordinate_calls,
            workspace_bytes,
            workers,
            host_report_bytes,
            retained_coordinate_bytes,
            borrowed_coordinate_span_bytes,
            metadata_reduction_bytes,
            query_capacity,
            seed_bytes,
            seed_construction_peak_bytes,
            peak_allocated_bytes,
            seed_sort_calls,
            seed_wave_samples,
            seed_resource_failures,
            compiled_seed_local_bytes_for_wave,
            compiled_inverse_local_bytes_for_wave
        );
    }
    Ok(())
}

struct Affinity {
    thread: ThreadId,
    process: u32,
}
impl Affinity {
    fn new() -> Self {
        Self {
            thread: std::thread::current().id(),
            process: std::process::id(),
        }
    }
    fn validate(&self) -> Result<()> {
        if self.process != std::process::id() || self.thread != std::thread::current().id() {
            return Err(Error::InvalidArgument(
                "geolocation handles are confined to their creating thread and process".into(),
            ));
        }
        Ok(())
    }
}

struct GridData {
    geometry: GeolocationGrid<'static>,
    _crs: Option<Box<Crs>>,
    _fields: Option<Arc<dyn Send + Sync>>,
    creation: Option<crate::io::host_memory::HostAdmission>,
    _host_leases: crate::tiff::writer_session::WriterVec<crate::MemoryAdmissionLease>,
}
impl GridData {
    fn retained_host_bytes(&self) -> Result<usize> {
        self.creation
            .as_ref()
            .map_or(Ok(0), |owner| Ok(owner.info()?.retained_bytes))
    }
}
impl GeolocationGridHandle {
    #[cfg(feature = "cuda")]
    pub(super) fn retained_device_control_bytes() -> usize {
        std::mem::size_of::<Self>()
            + std::mem::size_of::<GridData>()
            + 2 * std::mem::size_of::<usize>()
    }
    /// The retained owner keeps both immutable device fields alive through all
    /// consumers and the supplied stable CRS backing. The caller reserves
    /// retained_device_control_bytes and establishes context/readiness.
    #[cfg(feature = "cuda")]
    pub(super) unsafe fn from_retained_device(
        fields: [*const f64; 2],
        owner: Arc<dyn Send + Sync>,
        shape: [usize; 2],
        source: [usize; 2],
        registration: Registration,
        crs: &Crs,
        nodata: Option<f64>,
    ) -> Result<Self> {
        let count = shape[0]
            .checked_mul(shape[1])
            .ok_or_else(|| Error::ResourceLimit("owned coordinate extent".into()))?;
        let extent = count
            .checked_mul(8)
            .filter(|&n| n <= isize::MAX as usize)
            .ok_or_else(|| Error::ResourceLimit("owned coordinate bytes".into()))?;
        let row_stride = shape[1]
            .checked_mul(8)
            .ok_or_else(|| Error::ResourceLimit("owned coordinate row stride".into()))?;
        let view = |field: *const f64| unsafe {
            CoordinateView::from_raw(
                field.cast(),
                extent,
                shape[1],
                shape[0],
                row_stride,
                8,
                CoordinateType::F64,
                Residency::CudaDevice,
            )
        };
        // Heap backings remain stable; every derived plan/execution retains GridData.
        let geometry = GeolocationGrid::new(
            Coordinates::Dense {
                x: view(fields[0])?,
                y: view(fields[1])?,
            },
            source[1],
            source[0],
            unsafe { &*(crs as *const Crs) },
            registration,
            nodata,
        )?;
        Ok(Self {
            affinity: Affinity::new(),
            data: Rc::new(GridData {
                geometry,
                _crs: None,
                _fields: Some(owner),
                creation: None,
                _host_leases: crate::tiff::writer_session::writer_vec(0)?,
            }),
        })
    }
    fn admitted_host_bytes(&self) -> Result<usize> {
        if self.data.creation.is_some() {
            crate::io::host_memory::add(
                self.data.retained_host_bytes()?,
                std::mem::size_of::<Self>(),
            )
        } else {
            Ok(0)
        }
    }
}
pub struct GeolocationGridHandle {
    affinity: Affinity,
    data: Rc<GridData>,
}
pub struct GeolocationPlanHandle {
    affinity: Affinity,
    native: Rc<CudaPlan<'static>>,
    _grid: Rc<GridData>,
}
pub struct GeolocationPreparedHandle {
    affinity: Affinity,
    native: Rc<CudaPrepared<'static>>,
    _grid: Rc<GridData>,
}
pub struct GeolocationExecutionHandle {
    affinity: Affinity,
    native: CudaExecution<'static, 'static>,
    _grid: Rc<GridData>,
}

#[cfg(feature = "cuda")]
pub struct GeolocationFileExecution {
    affinity: Affinity,
    pub(super) native: crate::FileWarpCudaExecution<'static>,
    _grid: Rc<GridData>,
}

#[cfg(feature = "cuda")]
impl GeolocationFileExecution {
    pub(super) fn validate(&self) -> Result<()> {
        self.affinity.validate()
    }
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_geolocation_file_warp_cuda(
    plan: *const GeolocationPlanHandle,
    source: *const CFileSource,
    image_index: usize,
    indexes: *const u32,
    index_count: usize,
    options: *const CFileWarpOptions,
    io: *const CWarpIo,
    retained_output_known: u32,
    retained_output_bytes: usize,
    cancellation: *const CReadBatchCancellation,
    stream: usize,
    producer_events: *const usize,
    producer_count: usize,
    output: *mut *mut super::file_warp_abi::FileExecution,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases_opaque(error, plan)
        || ffi_error_aliases(error, source)
        || raw_ranges_overlap(source, 1, output, 1)
        || super::file_warp_abi::source_aliases(source, error, 1)
        || super::file_warp_abi::source_aliases(source, output, 1)
        || ffi_error_aliases(error, output)
        || ffi_opaque_alias(plan, output)
        || ffi_error_aliases(error, options)
        || ffi_error_aliases(error, io)
        || raw_ranges_overlap(options, 1, output, 1)
        || raw_ranges_overlap(io, 1, output, 1)
        || ffi_error_aliases_opaque(error, cancellation)
        || ffi_opaque_alias(cancellation, output)
    {
        return Code::InvalidArgument as u32;
    }
    if !output.is_null() {
        *output = ptr::null_mut();
    }
    call(error, || {
        let output = output
            .as_mut()
            .ok_or_else(|| Error::InvalidArgument("file execution output is null".into()))?;
        let plan = plan_ref(plan)?;
        let source = super::file_warp_abi::source_ref(source)?;
        let (options, indexes) = super::file_warp_abi::request(options, indexes, index_count)?;
        let io = super::file_warp_abi::file_io(io)?;
        let retained =
            super::file_warp_abi::retained(retained_output_known, retained_output_bytes)?;
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (
                plan,
                source,
                image_index,
                options,
                indexes,
                io,
                retained,
                cancellation,
                stream,
                producer_events,
                producer_count,
                output,
            );
            Err(Error::Unsupported(
                "missing capability: registered file warp requires CUDA".into(),
            ))
        }
        #[cfg(feature = "cuda")]
        {
            let events = events(producer_events, producer_count)?;
            crate::cuda::require_stream(crate::cuda::current_context()?, stream)?;
            crate::geolocation::order_producers(stream, events)?;
            let destination =
                layout_copy_raster_mut(&io.destination, Residency::CudaDevice, "file destination")?;
            let addressed = crate::io::host_memory::add(
                destination.extent_bytes(),
                crate::io::host_memory::add(io.status_bytes, io.destination_validity_bytes)?,
            )?;
            if retained.is_some_and(|bytes| bytes < addressed) {
                return Err(Error::Buffer(
                    "file retained output is below declared spans".into(),
                ));
            }
            let mut options = options;
            let wrapper = std::mem::size_of::<super::file_warp_abi::FileExecution>()
                .checked_sub(std::mem::size_of::<crate::FileWarpCudaExecution<'static>>())
                .ok_or_else(|| {
                    Error::Internal("file execution wrapper extent is invalid".into())
                })?;
            options.retained_auxiliary_bytes = crate::io::host_memory::add(
                options.retained_auxiliary_bytes,
                crate::io::host_memory::add(
                    wrapper,
                    crate::io::host_memory::add(
                        std::mem::size_of::<GeolocationPlanHandle>(),
                        plan._grid.retained_host_bytes()?,
                    )?,
                )?,
            )?;
            options.retained_creation_bytes =
                options
                    .retained_creation_bytes
                    .max(crate::io::host_memory::add(
                        retained.unwrap_or(addressed),
                        options.retained_auxiliary_bytes,
                    )?);
            let file = crate::geolocation::FileWarp::new(
                plan.native.clone(),
                source,
                image_index,
                indexes,
                options,
            )?;
            match file.enqueue_cuda(
                destination,
                io.status,
                io.status_bytes,
                io.destination_validity,
                io.destination_validity_bytes,
                retained,
                super::io::read_batch_cancellation_ref(cancellation),
                stream,
            ) {
                Ok(mut native) => {
                    native.set_grid_creation(
                        plan._grid
                            .creation
                            .as_ref()
                            .map(|owner| owner.info())
                            .transpose()?,
                    );
                    *output =
                        Box::into_raw(try_box(super::file_warp_abi::FileExecution::Geolocation(
                            GeolocationFileExecution {
                                affinity: Affinity::new(),
                                native,
                                _grid: plan._grid.clone(),
                            },
                        ))?);
                    Ok(())
                }
                Err(mut failure) => {
                    failure.receipt.grid_creation = plan
                        ._grid
                        .creation
                        .as_ref()
                        .map(|owner| owner.info())
                        .transpose()?;
                    *output = Box::into_raw(try_box(super::file_warp_abi::FileExecution::Host(
                        *failure.receipt,
                    ))?);
                    Err(failure.error)
                }
            }
        }
    })
}

macro_rules! owner_access {
    ($name:ident, $ty:ty) => {
        unsafe fn $name<'a>(pointer: *const $ty) -> Result<&'a $ty> {
            ffi_byte_span(pointer, 1, "geolocation handle")?;
            if pointer.is_null() {
                return Err(Error::InvalidArgument("geolocation handle is null".into()));
            }
            // Inspect the independent affinity field before borrowing an Rc owner.
            (&*std::ptr::addr_of!((*pointer).affinity)).validate()?;
            Ok(&*pointer)
        }
    };
}
owner_access!(grid_ref, GeolocationGridHandle);
owner_access!(plan_ref, GeolocationPlanHandle);
owner_access!(prepared_ref, GeolocationPreparedHandle);
owner_access!(execution_ref, GeolocationExecutionHandle);

unsafe fn field(value: &CGeolocationField) -> Result<CoordinateView<'static>> {
    abi(
        value.abi_size,
        std::mem::size_of::<CGeolocationField>(),
        "geolocation field",
    )?;
    if value.reserved != 0 {
        return Err(Error::InvalidArgument(
            "geolocation field reserved must be zero".into(),
        ));
    }
    let dtype = match value.dtype {
        0 => CoordinateType::F32,
        1 => CoordinateType::F64,
        _ => return Err(Error::InvalidArgument("unknown coordinate dtype".into())),
    };
    CoordinateView::from_raw(
        value.data.cast(),
        value.extent_bytes,
        value.width,
        value.height,
        value.row_stride_bytes,
        value.column_stride_bytes,
        dtype,
        raster_residency(value.residency, "coordinate")?,
    )
}
unsafe fn events<'a>(pointer: *const usize, count: usize) -> Result<&'a [usize]> {
    ffi_byte_span(pointer, count, "producer events")?;
    if count == 0 {
        Ok(&[])
    } else {
        Ok(slice::from_raw_parts(pointer, count))
    }
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_geolocation_grid_create(
    options: *const CGeolocationOptions,
    output: *mut *mut GeolocationGridHandle,
    retained_host_bytes: *mut usize,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases(error, options)
        || ffi_error_aliases(error, output)
        || ffi_control_alias(options, output)
        || ffi_error_aliases(error, retained_host_bytes)
        || ffi_control_alias(options, retained_host_bytes)
        || raw_ranges_overlap(output, 1, retained_host_bytes, 1)
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        if let Some(bytes) = retained_host_bytes.as_mut() {
            *bytes = 0;
        }
        let output = output
            .as_mut()
            .ok_or_else(|| Error::InvalidArgument("geolocation output is null".into()))?;
        *output = ptr::null_mut();
        let options = options
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("geolocation options are null".into()))?;
        abi(
            options.abi_size,
            std::mem::size_of::<CGeolocationOptions>(),
            "geolocation options",
        )?;
        if options.has_x_nodata > 1 {
            return Err(Error::InvalidArgument(
                "has_x_nodata must be boolean".into(),
            ));
        }
        let x = field(&options.x)?;
        let y = field(&options.y)?;
        if options.host_memory_budget_bytes == 0 && options.retained_input_bytes != 0 {
            return Err(Error::InvalidArgument(
                "grid retained input requires a host cap".into(),
            ));
        }
        let handle_bytes = std::mem::size_of::<GeolocationGridHandle>();
        let retained_input =
            crate::io::host_memory::add(options.retained_input_bytes, handle_bytes)?;
        if options.host_memory_budget_bytes != 0
            && retained_input > options.host_memory_budget_bytes
        {
            return Err(Error::ResourceLimit(
                "grid handle and retained input exceed capacity".into(),
            ));
        }
        let mut pending = try_box(std::mem::MaybeUninit::<GeolocationGridHandle>::uninit())?;
        let build = |fixed| -> Result<Rc<GridData>> {
            use crate::tiff::writer_session::writer_vec;
            let mut leases = writer_vec(0)?;
            if let Some(fixed) = fixed {
                leases.push(fixed)?;
            }
            let crs = try_box(Crs::scoped_from_definition(
                crate::crs::definition(options.crs)?,
                &mut leases,
            )?)?;
            // The boxed CRS has a stable address. Every consumer retains GridData,
            // whose geometry is destroyed before the CRS; raw fields remain borrowed.
            let borrowed_crs: &'static Crs = &*(crs.as_ref() as *const Crs);
            let geometry = match options.form {
                0 | 1 => {
                    let convention = match options.convention {
                        0 => RegistrationConvention::PixelCorner,
                        1 => RegistrationConvention::PixelCenter,
                        _ => {
                            return Err(Error::InvalidArgument(
                                "unknown geolocation registration convention".into(),
                            ))
                        }
                    };
                    let coordinates = if options.form == 0 {
                        Coordinates::Dense { x, y }
                    } else {
                        Coordinates::SeparableAxes { x, y }
                    };
                    GeolocationGrid::new(
                        coordinates,
                        options.source_width,
                        options.source_height,
                        borrowed_crs,
                        Registration::new(options.offsets, options.steps, convention)?,
                        (options.has_x_nodata == 1).then_some(options.x_nodata),
                    )?
                }
                2 if options.offsets == [0.; 2]
                    && options.steps == [0.; 2]
                    && options.convention == 0
                    && options.has_x_nodata == 0
                    && options.x_nodata == 0. =>
                {
                    GeolocationGrid::from_pair(
                        x,
                        y,
                        options.source_width,
                        options.source_height,
                        borrowed_crs,
                    )?
                }
                _ => {
                    return Err(Error::InvalidArgument(
                        "unknown geolocation form or nonzero inactive pair options".into(),
                    ))
                }
            };
            Ok(Rc::new(GridData {
                geometry,
                _crs: Some(crs),
                _fields: None,
                creation: None,
                _host_leases: leases,
            }))
        };
        let data = if options.host_memory_budget_bytes == 0 {
            build(None)?
        } else {
            let fixed = std::mem::size_of::<GridData>()
                + std::mem::size_of::<Crs>()
                + 2 * std::mem::size_of::<usize>();
            let (mut data, admission) = crate::io::host_memory::HostAdmission::prepare(
                options.host_memory_budget_bytes,
                retained_input,
                0,
                fixed,
                |lease, _| build(lease),
            )?;
            Rc::get_mut(&mut data)
                .ok_or_else(|| Error::Internal("grid construction has aliases".into()))?
                .creation = Some(admission);
            data
        };
        let handle = GeolocationGridHandle {
            affinity: Affinity::new(),
            data,
        };
        let retained = handle.admitted_host_bytes()?;
        pending.write(handle);
        *output = Box::into_raw(pending).cast();
        if let Some(bytes) = retained_host_bytes.as_mut() {
            *bytes = retained;
        }

        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_geolocation_grid_metadata(
    grid: *const GeolocationGridHandle,
    buffer: *mut c_char,
    capacity: usize,
    required: *mut usize,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases_opaque(error, grid)
        || ffi_opaque_alias(grid, required)
        || raw_ranges_overlap(grid, 1, buffer, capacity)
        || ffi_error_aliases(error, required)
        || raw_ranges_overlap(error, 1, buffer, capacity)
        || raw_ranges_overlap(required, 1, buffer, capacity)
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        initialize_string_output(buffer, capacity, required);
        let g = grid_ref(grid)?.data.geometry;
        let (form, x, y) = match g.coordinates() {
            Coordinates::Dense { x, y } => ("dense", x, y),
            Coordinates::SeparableAxes { x, y } => ("separable", x, y),
        };
        let describe = |f: CoordinateView<'_>| {
            serde_json::json!({"shape":f.shape(), "strides":f.strides_bytes(),
            "extent_bytes":f.extent_bytes(), "dtype":match f.dtype() { CoordinateType::F32=>"float32",CoordinateType::F64=>"float64" },
            "residency":match f.residency() {Residency::Host=>"host",Residency::PinnedHost=>"pinned_host",Residency::CudaDevice=>"cuda"}})
        };
        write_string(&serde_json::json!({"source_shape":g.source_shape(),"node_shape":g.node_shape(),"form":form,
            "x":describe(x),"y":describe(y),"crs":g.crs().definition()?,"offsets":g.registration().offsets(),
            "steps":g.registration().steps(),"convention":match g.registration().convention() {RegistrationConvention::PixelCorner=>"corner",RegistrationConvention::PixelCenter=>"center"},
            "x_nodata":g.x_nodata(),"x_nodata_bits":g.x_nodata().map(f64::to_bits)}).to_string(), buffer,capacity,required)
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_geolocation_grid_suggested_output(
    grid: *const GeolocationGridHandle,
    destination_crs: *const c_char,
    request: *const CGridOverride,
    context: usize,
    stream: usize,
    options: *const CGeolocationPlanningOptions,
    producer_events: *const usize,
    producer_count: usize,
    output: *mut CGrid,
    receipt: *mut CGeolocationPlanningReceipt,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases(error, receipt)
        || ffi_opaque_alias(grid, receipt)
        || ffi_control_alias(output, receipt)
        || ffi_control_alias(request, receipt)
        || raw_ranges_overlap(receipt, 1, producer_events, producer_count)
        || ffi_error_aliases_opaque(error, grid)
        || ffi_opaque_alias(grid, output)
        || ffi_error_aliases(error, output)
        || ffi_error_aliases(error, request)
        || ffi_control_alias(request, output)
        || raw_ranges_overlap(error, 1, producer_events, producer_count)
        || raw_ranges_overlap(output, 1, producer_events, producer_count)
        || ffi_control_alias(options, receipt)
        || ffi_control_alias(options, output)
        || ffi_error_aliases(error, options)
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        let grid = grid_ref(grid)?;
        let geometry = grid.data.geometry;
        if let Some(receipt) = receipt.as_mut() {
            abi(
                receipt.abi_size,
                std::mem::size_of::<CGeolocationPlanningReceipt>(),
                "planning receipt",
            )?;
            if receipt.reserved != 0 {
                return Err(Error::InvalidArgument(
                    "planning receipt reserved must be zero".into(),
                ));
            }
            ptr::write_bytes(receipt, 0, 1);
            receipt.abi_size = std::mem::size_of::<CGeolocationPlanningReceipt>() as u32;
            receipt.work_counts_complete = 1;
        }
        let options = options
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("planning options are null".into()))?;
        abi(
            options.abi_size,
            std::mem::size_of::<CGeolocationPlanningOptions>(),
            "planning options",
        )?;
        if options.budget_scope > 1
            || options.retained_output_known > 1
            || options.reserved != 0
            || (options.budget_scope == 0
                && (options.retained_input_bytes != 0
                    || options.retained_output_bytes != 0
                    || options.retained_output_known != 0))
            || (options.budget_scope == 1 && options.budget_bytes == 0)
            || (options.retained_output_known == 0 && options.retained_output_bytes != 0)
        {
            return Err(Error::InvalidArgument(
                "invalid planning budget options".into(),
            ));
        }
        let output = grid_utilities::grid_output(output)?;
        let target = crate::crs::definition(destination_crs)?;
        let request = grid_utilities::grid_override(request)?;
        let producers = events(producer_events, producer_count)?;
        #[cfg(feature = "cuda")]
        {
            use crate::geolocation::{planning_budget, planning_cuda::Planning};
            let (result, facts) = if options.budget_scope == 1 {
                let mut facts = planning_budget::Receipt::default();
                let result = planning_budget::suggested_output(
                    planning_budget::Request {
                        geometry,
                        destination_crs: target,
                        grid_override: request,
                        context,
                        stream,
                        producer_events: producers,
                        budget_bytes: options.budget_bytes,
                        retained_input_bytes: crate::io::host_memory::add(
                            options.retained_input_bytes,
                            grid.admitted_host_bytes()?,
                        )?,
                        retained_output_bytes: (options.retained_output_known != 0)
                            .then_some(options.retained_output_bytes),
                    },
                    &mut facts,
                );
                if let Some(receipt) = receipt.as_mut() {
                    receipt.budget_scope = 1;
                    receipt.work_counts_complete = u32::from(facts.work_counts_complete);
                    receipt.budget_bytes = facts.budget_bytes as u64;
                    receipt.known_peak_bytes = facts.known_peak_bytes as u64;
                    receipt.control_bytes = facts.control_bytes as u64;
                    receipt.retained_input_bytes = facts.retained_input_bytes as u64;
                    receipt.retained_output_bytes = facts.retained_output_bytes.unwrap_or(0) as u64;
                    receipt.retained_output_known =
                        u64::from(facts.retained_output_bytes.is_some());
                    receipt.preparation_attempts = facts.attempts as u64;
                    receipt.resource_retries = facts.resource_retries as u64;
                    receipt.admission_requests = facts.admission_requests;
                    receipt.admission_acquired = facts.admission_acquired;
                }
                result?
            } else {
                let mut planning = if options.budget_bytes == 0 {
                    Planning::new_auto(geometry, context, stream, producers)?
                } else {
                    Planning::new(geometry, context, options.budget_bytes, stream, producers)?
                };
                planning.prepare_inverse()?;
                (
                    planning.suggested_output(target, request)?,
                    planning.counters()?,
                )
            };
            planning_receipt_output(receipt, &facts)?;
            output.width = result.width;
            output.height = result.height;
            output.transform = result.transform;
            Ok(())
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (
                geometry, target, request, context, stream, producers, output,
            );
            Err(Error::Unsupported(
                "missing capability: geolocation CUDA feature is not built".into(),
            ))
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_geolocation_plan_create(
    grid: *const GeolocationGridHandle,
    options: *const CGeolocationPlanOptions,
    output: *mut *mut GeolocationPlanHandle,
    retained_host_bytes: *mut usize,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases_opaque(error, grid)
        || ffi_error_aliases(error, options)
        || ffi_error_aliases(error, output)
        || ffi_opaque_alias(grid, output)
        || ffi_control_alias(options, output)
        || ffi_error_aliases(error, retained_host_bytes)
        || ffi_opaque_alias(grid, retained_host_bytes)
        || ffi_control_alias(options, retained_host_bytes)
        || raw_ranges_overlap(output, 1, retained_host_bytes, 1)
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        if let Some(bytes) = retained_host_bytes.as_mut() {
            *bytes = 0;
        }
        let output = output
            .as_mut()
            .ok_or_else(|| Error::InvalidArgument("geolocation plan output is null".into()))?;
        *output = ptr::null_mut();
        let grid = grid_ref(grid)?;
        let o = options
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("geolocation plan options are null".into()))?;
        abi(
            o.abi_size,
            std::mem::size_of::<CGeolocationPlanOptions>(),
            "geolocation plan options",
        )?;
        abi(
            o.destination.abi_size,
            std::mem::size_of::<CGrid>(),
            "destination grid",
        )?;
        if o.destination.reserved != 0 || o.has_source_nodata > 1 {
            return Err(Error::InvalidArgument(
                "invalid destination reserved or nodata flag".into(),
            ));
        }
        if o.host_memory_budget_bytes == 0 && o.retained_input_bytes != 0 {
            return Err(Error::InvalidArgument(
                "plan retained input requires a host cap".into(),
            ));
        }
        let host_budget = if o.host_memory_budget_bytes == 0 {
            None
        } else {
            let retained = crate::io::host_memory::add(
                crate::io::host_memory::add(o.retained_input_bytes, grid.admitted_host_bytes()?)?,
                std::mem::size_of::<GeolocationPlanHandle>(),
            )?;
            if retained > o.host_memory_budget_bytes {
                return Err(Error::ResourceLimit(
                    "plan handle and retained input exceed capacity".into(),
                ));
            }
            Some((o.host_memory_budget_bytes, retained))
        };
        let mut pending = try_box(std::mem::MaybeUninit::<GeolocationPlanHandle>::uninit())?;
        let native = CudaPlan::new(
            grid.data.geometry,
            GeoGrid::new(
                o.destination.width,
                o.destination.height,
                o.destination.transform,
            )?,
            crate::crs::definition(o.destination_crs)?,
            o.bands,
            DataType::from_u32(o.dtype)?,
            WarpOptions {
                interpolation: Interpolation::from_u32(o.interpolation)?,
                nodata_policy: crate::warp::NodataPolicy::from_u32(o.nodata_policy)?,
                invalid_output_policy: crate::warp::InvalidOutputPolicy::from_u32(
                    o.invalid_output_policy,
                )?,
                source_nodata: (o.has_source_nodata == 1).then_some(o.source_nodata),
                output_fill: o.output_fill,
            },
            host_budget,
        )?;
        let retained = crate::io::host_memory::add(
            native.retained_host_bytes()?,
            crate::io::host_memory::add(
                std::mem::size_of::<GeolocationPlanHandle>(),
                grid.data.retained_host_bytes()?,
            )?,
        )?;
        pending.write(GeolocationPlanHandle {
            affinity: Affinity::new(),
            native,
            _grid: Rc::clone(&grid.data),
        });
        *output = Box::into_raw(pending).cast();
        if let Some(bytes) = retained_host_bytes.as_mut() {
            *bytes = retained;
        }
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_geolocation_prepare_cuda(
    plan: *const GeolocationPlanHandle,
    context: usize,
    maximum_pixels: usize,
    budget: usize,
    stream: usize,
    output: *mut *mut GeolocationPreparedHandle,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases_opaque(error, plan)
        || ffi_error_aliases(error, output)
        || ffi_opaque_alias(plan, output)
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        let plan = plan_ref(plan)?;
        let output = output.as_mut().ok_or_else(|| {
            Error::InvalidArgument("geolocation preparation output is null".into())
        })?;
        *output = ptr::null_mut();
        let native = if budget == 0 {
            plan.native.prepare_auto(context, maximum_pixels, stream)?
        } else {
            plan.native
                .prepare(context, maximum_pixels, budget, stream)?
        };
        *output = Box::into_raw(Box::new(GeolocationPreparedHandle {
            affinity: Affinity::new(),
            native,
            _grid: Rc::clone(&plan._grid),
        }));
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_geolocation_prepared_memory(
    prepared: *const GeolocationPreparedHandle,
    buffer: *mut c_char,
    capacity: usize,
    required: *mut usize,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases_opaque(error, prepared)
        || ffi_error_aliases(error, required)
        || ffi_opaque_alias(prepared, required)
        || raw_ranges_overlap(error, 1, buffer, capacity)
        || raw_ranges_overlap(prepared, 1, buffer, capacity)
        || raw_ranges_overlap(required, 1, buffer, capacity)
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        initialize_string_output(buffer, capacity, required);
        write_string(
            &prepared_ref(prepared)?.native.memory().facts().to_string(),
            buffer,
            capacity,
            required,
        )
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_geolocation_enqueue_cuda(
    prepared: *const GeolocationPreparedHandle,
    io: *const CWarpIo,
    stream: usize,
    producer_events: *const usize,
    producer_count: usize,
    output: *mut *mut GeolocationExecutionHandle,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases_opaque(error, prepared)
        || ffi_error_aliases(error, io)
        || ffi_error_aliases(error, output)
        || ffi_opaque_alias(prepared, output)
        || ffi_control_alias(io, output)
        || raw_ranges_overlap(error, 1, producer_events, producer_count)
        || raw_ranges_overlap(output, 1, producer_events, producer_count)
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        let prepared = prepared_ref(prepared)?;
        let output = output
            .as_mut()
            .ok_or_else(|| Error::InvalidArgument("geolocation execution output is null".into()))?;
        *output = ptr::null_mut();
        let io = io
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("geolocation IO is null".into()))?;
        abi(
            io.abi_size,
            std::mem::size_of::<CWarpIo>(),
            "geolocation IO",
        )?;
        if io.reserved != 0 {
            return Err(Error::InvalidArgument("IO reserved must be zero".into()));
        }
        let source = layout_copy_raster_ref(&io.source, Residency::CudaDevice, "source")?;
        let destination =
            layout_copy_raster_mut(&io.destination, Residency::CudaDevice, "destination")?;
        let native = prepared.native.enqueue(
            CudaIo {
                source,
                destination,
                source_validity: io.source_validity,
                source_validity_extent: io.source_validity_bytes,
                destination_validity: io.destination_validity,
                destination_validity_extent: io.destination_validity_bytes,
                status: io.status,
                status_extent: io.status_bytes,
                destination_origin: (io.destination_x, io.destination_y),
            },
            stream,
            events(producer_events, producer_count)?,
        )?;
        *output = Box::into_raw(Box::new(GeolocationExecutionHandle {
            affinity: Affinity::new(),
            native,
            _grid: Rc::clone(&prepared._grid),
        }));
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_geolocation_execution_query(
    execution: *mut GeolocationExecutionHandle,
    complete: *mut i32,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases_opaque(error, execution)
        || ffi_error_aliases(error, complete)
        || ffi_opaque_alias(execution, complete)
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        execution_ref(execution)?;
        let complete = complete
            .as_mut()
            .ok_or_else(|| Error::InvalidArgument("completion output is null".into()))?;
        *complete = i32::from((*execution).native.query()?);
        Ok(())
    })
}
#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_geolocation_execution_wait(
    execution: *mut GeolocationExecutionHandle,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases_opaque(error, execution) {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        execution_ref(execution)?;
        (*execution).native.wait()
    })
}
#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_geolocation_execution_receipt(
    execution: *const GeolocationExecutionHandle,
    receipt: *mut CComputeReceiptV1,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases_opaque(error, execution)
        || ffi_error_aliases(error, receipt)
        || ffi_opaque_alias(execution, receipt)
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        let execution = execution_ref(execution)?;
        validate_compute_receipt_output(receipt)?;
        let r = execution.native.receipt().ok_or(Error::WouldBlock)?;
        let mut value = compute_receipt_value(r.sampler);
        value.device_to_host_transfer_bytes = value
            .device_to_host_transfer_bytes
            .checked_add(r.device_to_host_transfer_bytes as u64)
            .ok_or_else(|| Error::ResourceLimit("geolocation transfer count overflows".into()))?;
        *receipt = value;
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_geolocation_grid_close(
    owner: *mut *mut GeolocationGridHandle,
    error: *mut CError,
) -> u32 {
    if owner_slot_aliases_error(owner, error) {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        let owner = owner
            .as_mut()
            .ok_or_else(|| Error::InvalidArgument("geolocation owner slot is null".into()))?;
        if !owner.is_null() {
            grid_ref(*owner)?;
            drop(Box::from_raw(*owner));
            *owner = ptr::null_mut();
        }
        Ok(())
    })
}
#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_geolocation_plan_close(
    owner: *mut *mut GeolocationPlanHandle,
    error: *mut CError,
) -> u32 {
    if owner_slot_aliases_error(owner, error) {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        let owner = owner
            .as_mut()
            .ok_or_else(|| Error::InvalidArgument("geolocation owner slot is null".into()))?;
        if !owner.is_null() {
            plan_ref(*owner)?;
            drop(Box::from_raw(*owner));
            *owner = ptr::null_mut();
        }
        Ok(())
    })
}
#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_geolocation_prepared_close(
    owner: *mut *mut GeolocationPreparedHandle,
    error: *mut CError,
) -> u32 {
    if owner_slot_aliases_error(owner, error) {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        let owner = owner
            .as_mut()
            .ok_or_else(|| Error::InvalidArgument("geolocation owner slot is null".into()))?;
        if !owner.is_null() {
            prepared_ref(*owner)?;
            drop(Box::from_raw(*owner));
            *owner = ptr::null_mut();
        }
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_geolocation_execution_close(
    owner: *mut *mut GeolocationExecutionHandle,
    error: *mut CError,
) -> u32 {
    if owner_slot_aliases_error(owner, error) {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        let owner = owner
            .as_mut()
            .ok_or_else(|| Error::InvalidArgument("geolocation execution slot is null".into()))?;
        if owner.is_null() {
            return Ok(());
        }
        execution_ref(*owner)?;
        let closed = (**owner).native.close();
        if (**owner).native.is_closed() {
            drop(Box::from_raw(*owner));
            *owner = ptr::null_mut();
        }
        closed
    })
}

#[cfg(test)]
include!("../../tests/abi/generated/src_ffi_geolocation.rs");
