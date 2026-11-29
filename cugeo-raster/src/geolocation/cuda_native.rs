// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::cuda_plan::{
    CudaExecution, CudaIo, CudaMemory, CudaPlan, CudaPrepared, CudaReceipt, InverseStorage,
    WorkspaceLayout, ARENA_ALIGNMENT,
};
use super::{CoordinateType, CoordinateView, Coordinates, RegistrationConvention};
use crate::cuda::{self, ContextIdentity, OneInFlight, SourcePixelMap};
use crate::cugeo_proj::coordinates::CoordinateStage;
use crate::memory::Residency;
use crate::{CudaBipAllocation, CudaBipAllocationPlan, DataType, Error, Result};
use std::cell::RefCell;
use std::ffi::c_void;
use std::mem::{align_of, offset_of, size_of};
use std::rc::Rc;
use std::sync::Arc;

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Field {
    pub(super) data: *const c_void,
    pub(super) row_stride: usize,
    pub(super) column_stride: usize,
    pub(super) dtype: u32,
    reserved: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Grid {
    x: Field,
    y: Field,
    node_width: usize,
    node_height: usize,
    source_width: usize,
    source_height: usize,
    offsets: [f64; 2],
    steps: [f64; 2],
    x_nodata: f64,
    center: u32,
    separable: u32,
    has_x_nodata: u32,
    reserved: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct InverseDetail {
    pub(super) reason: u32,
    pub(super) classification: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct WorkerReport {
    pub(super) exhausted: u32,
    pub(super) peak_slots: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct Resources {
    pub(super) local_bytes_per_thread: usize,
    pub(super) registers: u32,
    pub(super) block_threads: u32,
    pub(super) multiprocessors: u32,
    pub(super) active_blocks_per_multiprocessor: u32,
}
extern "C" {
    fn cugeo_raster_geolocation_inverse_layout(values: *mut usize);
    fn cugeo_raster_geolocation_inverse_resources(out: *mut Resources) -> i32;
    fn cugeo_raster_geolocation_inverse_preload(workers: usize, stream: usize) -> i32;
    fn cugeo_raster_geolocation_inverse_worker_bytes() -> usize;
    pub(super) fn cugeo_raster_geolocation_inverse_launch(
        grid: *const Grid,
        x: *mut f64,
        y: *mut f64,
        status: *mut u8,
        source_bounds: *mut f64,
        details: *mut InverseDetail,
        count: usize,
        workers: usize,
        arena: *mut c_void,
        reports: *mut WorkerReport,
        interpolation: u32,
        stream: usize,
    ) -> i32;
    fn cudaMemsetAsync(data: *mut c_void, value: i32, bytes: usize, stream: *mut c_void) -> i32;
    fn cudaStreamWaitEvent(stream: *mut c_void, event: *mut c_void, flags: u32) -> i32;
}

pub(super) fn check_wire() -> Result<()> {
    let expected = [
        size_of::<Field>(),
        align_of::<Field>(),
        offset_of!(Field, data),
        offset_of!(Field, row_stride),
        offset_of!(Field, column_stride),
        offset_of!(Field, dtype),
        offset_of!(Field, reserved),
        size_of::<Grid>(),
        align_of::<Grid>(),
        offset_of!(Grid, x),
        offset_of!(Grid, y),
        offset_of!(Grid, node_width),
        offset_of!(Grid, node_height),
        offset_of!(Grid, source_width),
        offset_of!(Grid, source_height),
        offset_of!(Grid, offsets),
        offset_of!(Grid, steps),
        offset_of!(Grid, x_nodata),
        offset_of!(Grid, center),
        offset_of!(Grid, separable),
        offset_of!(Grid, has_x_nodata),
        offset_of!(Grid, reserved),
        size_of::<WorkerReport>(),
        align_of::<WorkerReport>(),
        offset_of!(WorkerReport, exhausted),
        offset_of!(WorkerReport, peak_slots),
        size_of::<Resources>(),
        align_of::<Resources>(),
        offset_of!(Resources, local_bytes_per_thread),
        offset_of!(Resources, registers),
        offset_of!(Resources, block_threads),
        offset_of!(Resources, multiprocessors),
        offset_of!(Resources, active_blocks_per_multiprocessor),
        size_of::<InverseDetail>(),
        align_of::<InverseDetail>(),
        offset_of!(InverseDetail, reason),
        offset_of!(InverseDetail, classification),
        ARENA_ALIGNMENT,
    ];
    let mut actual = [usize::MAX; 38];
    unsafe { cugeo_raster_geolocation_inverse_layout(actual.as_mut_ptr()) };
    if actual != expected || size_of::<WorkerReport>() != super::cuda_plan::WORKER_REPORT_BYTES {
        return Err(Error::Internal(
            "geolocation inverse private wire layout differs".into(),
        ));
    }
    Ok(())
}

impl<'a> CudaPlan<'a> {
    /// Uploads each host field's admitted span independently, retaining native
    /// dtype/strides and separable axes. Device fields are only metadata-checked.
    /// Preparation may allocate and wait for its uploads on the resolved stream.
    /// The budget limits inverse map/report/arithmetic workspace, excluding
    /// explicit uploaded fields and the coordinate owner's reported allocations.
    pub fn prepare(
        self: &Rc<Self>,
        context: usize,
        maximum_pixels: usize,
        budget: usize,
        stream: usize,
    ) -> Result<Rc<CudaPrepared<'a>>> {
        self.prepare_impl(context, maximum_pixels, Some(budget), stream, None)
    }

    /// Chooses the wave from actual free device memory, compiled occupancy and
    /// query capacity after retaining uploads and coordinate/sampling resources.
    /// Allocation pressure reduces the wave down to one arithmetic worker.
    pub fn prepare_auto(
        self: &Rc<Self>,
        context: usize,
        maximum_pixels: usize,
        stream: usize,
    ) -> Result<Rc<CudaPrepared<'a>>> {
        self.prepare_impl(context, maximum_pixels, None, stream, None)
    }

    pub(super) unsafe fn prepare_file(
        self: &Rc<Self>,
        context: usize,
        maximum_pixels: usize,
        storage: (*mut u8, usize),
        resource: &crate::MemoryResource,
        host_budget: usize,
        stream: usize,
    ) -> Result<Rc<CudaPrepared<'a>>> {
        let (storage, storage_bytes) = storage;
        cuda::require_device_span(context, storage as usize, storage_bytes)?;
        let live = usize::try_from(resource.info()?.current_bytes)
            .map_err(|_| Error::ResourceLimit("file resource bytes overflow".into()))?;
        let (mut value, creation) =
            crate::io::host_memory::HostAdmission::prepare(host_budget, live, 0, 0, |_, _| {
                let mut value = self.prepare_impl(
                    context,
                    maximum_pixels,
                    Some(storage_bytes),
                    stream,
                    Some((storage, resource, host_budget)),
                )?;
                if let Some(stage) = &mut Rc::get_mut(&mut value)
                    .expect("unshared preparation")
                    .coordinates
                {
                    stage.finish_preparation();
                }
                Ok(value)
            })?;
        Rc::get_mut(&mut value)
            .expect("unshared preparation")
            .file_creation = Some(creation);
        Ok(value)
    }

    fn prepare_impl(
        self: &Rc<Self>,
        context: usize,
        maximum_pixels: usize,
        budget: Option<usize>,
        stream: usize,
        external: Option<(*mut u8, &crate::MemoryResource, usize)>,
    ) -> Result<Rc<CudaPrepared<'a>>> {
        check_wire()?;
        cuda::require_context(context)?;
        cuda::require_stream(context, stream)?;
        let identity = ContextIdentity::capture()?;
        let minimum = self.minimum_workspace_bytes(maximum_pixels)?;
        if budget.is_some_and(|b| b < minimum) {
            return Err(Error::ResourceLimit(format!(
                "CUDA geolocation inverse workspace needs {minimum} bytes"
            )));
        }
        let worker_bytes = unsafe { cugeo_raster_geolocation_inverse_worker_bytes() };
        if worker_bytes != super::cuda_plan::ARITHMETIC_BYTES_PER_WORKER {
            return Err(Error::Internal(
                "geolocation arithmetic workspace ABI differs".into(),
            ));
        }
        let mut resources = Resources::default();
        cuda::check_raw(
            unsafe { cugeo_raster_geolocation_inverse_resources(&mut resources) },
            "prepare geolocation inverse kernel resources",
        )?;
        let resident_workers = mul(
            mul(
                resources.multiprocessors as usize,
                resources.active_blocks_per_multiprocessor as usize,
            )?,
            resources.block_threads as usize,
        )?;
        if resident_workers == 0 {
            return Err(Error::ResourceLimit(
                "CUDA geolocation kernel has no resident worker capacity".into(),
            ));
        }
        let GeometryUpload {
            grid,
            uploads,
            uploaded_coordinate_bytes,
            borrowed_coordinate_span_bytes,
        } = upload_geometry(&self.geometry, context, stream, None)?;
        let coordinates = if let Some((_, resource, _)) = external {
            CoordinateStage::between_resource(
                &self.destination_crs,
                &self.source_crs,
                context,
                maximum_pixels,
                resource,
                stream,
            )?
        } else {
            CoordinateStage::between(
                &self.destination_crs,
                &self.source_crs,
                context,
                maximum_pixels,
            )?
        };
        let file_facts = if let Some((_, resource, host_budget)) = external {
            let live = usize::try_from(resource.info()?.current_bytes)
                .map_err(|_| Error::ResourceLimit("coordinate resource bytes overflow".into()))?;
            let available = host_budget.checked_sub(live).ok_or_else(|| {
                Error::ResourceLimit("coordinate resources exceed file capacity".into())
            })?;
            coordinates
                .as_ref()
                .map(|stage| stage.bounded_facts(available))
                .transpose()?
        } else {
            None
        };
        let (coordinate_workspace_bytes, coordinate_preparation) = if external.is_some() {
            (
                file_facts.map_or(0, |facts| facts.workspace_bytes),
                serde_json::Value::Null,
            )
        } else {
            coordinates
                .as_ref()
                .map(CoordinateStage::memory)
                .transpose()?
                .unwrap_or((0, serde_json::Value::Null))
        };
        let sampler = cuda::Prepared::new(Arc::clone(&self.sampler), context)?;
        let maximum_workers = maximum_pixels.min(resident_workers);
        sampler.preload_source_pixel_map(stream)?;
        let completion = cuda::CudaEvent::create(context, "prepare geolocation completion event")?;
        let available = if external.is_some() {
            budget.expect("borrowed workspace capacity")
        } else {
            let free = cuda::available_memory(context)?;
            budget.map_or(free, |bytes| bytes.min(free))
        };
        let (mut workers, mut layout) =
            WorkspaceLayout::within_budget(maximum_pixels, maximum_workers, available)?;
        let workspace = if let Some((pointer, _, _)) = external {
            InverseStorage::Borrowed(pointer)
        } else {
            loop {
                match allocate(context, layout.bytes, None) {
                    Ok(allocation) => break InverseStorage::Owned(allocation),
                    Err(Error::ResourceLimit(_)) if workers > 1 => {
                        workers = (workers / 2).max(1);
                        layout = WorkspaceLayout::new(maximum_pixels, workers)?;
                    }
                    Err(error) => return Err(error),
                }
            }
        };
        cuda::check_raw(
            unsafe { cugeo_raster_geolocation_inverse_preload(workers, stream) },
            "preload complete geolocation inverse wave",
        )?;
        let WorkspaceLayout {
            reports_offset,
            arena_offset,
            bytes,
        } = layout;
        let mut host_reports = Vec::new();
        host_reports.try_reserve_exact(workers).map_err(|_| {
            Error::ResourceLimit("geolocation worker report allocation failed".into())
        })?;
        host_reports.resize(workers, WorkerReport::default());
        let host_report_bytes = mul(host_reports.capacity(), size_of::<WorkerReport>())?;
        let retained_coordinate_bytes = uploads.iter().try_fold(0usize, |bytes, allocation| {
            add(bytes, allocation.plan().requested_bytes())
        })?;
        let preparation_uploads = uploads.len();
        Ok(Rc::new(CudaPrepared {
            plan: Rc::clone(self),
            file_creation: None,
            identity,
            grid,
            sampler,
            completion: RefCell::new(completion),
            coordinates,
            file_facts,
            _uploads: uploads,
            workspace,
            workers,
            maximum_pixels,
            reports_offset,
            arena_offset,
            gate: OneInFlight::new(),
            host_reports: RefCell::new(host_reports),
            memory: CudaMemory {
                workspace_bytes: bytes,
                arithmetic_bytes_per_worker: worker_bytes,
                workers,
                uploaded_coordinate_bytes,
                retained_coordinate_bytes,
                borrowed_coordinate_span_bytes,
                preparation_uploads,
                preparation_kernel_launches: 6,
                preparation_waits: preparation_uploads + 2,
                local_bytes_per_thread: resources.local_bytes_per_thread,
                local_bytes_for_wave: mul(
                    mul(
                        workers.div_ceil(resources.block_threads as usize),
                        resources.block_threads as usize,
                    )?,
                    resources.local_bytes_per_thread,
                )?,
                kernel_registers: resources.registers,
                host_report_bytes,
                coordinate_workspace_bytes,
                coordinate_preparation,
            },
        }))
    }
}

pub(super) struct GeometryUpload {
    pub(super) grid: Grid,
    pub(super) uploads: Vec<CudaBipAllocation>,
    pub(super) uploaded_coordinate_bytes: usize,
    pub(super) borrowed_coordinate_span_bytes: usize,
}

pub(super) fn upload_geometry(
    geometry: &super::GeolocationGrid<'_>,
    context: usize,
    stream: usize,
    admission: Option<&crate::MemoryAdmission>,
) -> Result<GeometryUpload> {
    let mut uploads = Vec::new();
    uploads
        .try_reserve_exact(2)
        .map_err(|_| Error::ResourceLimit("geolocation upload owners allocation failed".into()))?;
    let mut uploaded_coordinate_bytes = 0;
    let mut field = |view: CoordinateView<'_>| -> Result<Field> {
        let pointer = if view.residency().is_host_accessible() {
            let allocation = allocate(context, view.extent_bytes(), admission)?;
            let transfer = cuda::cuda_copy_async(
                allocation.as_ptr() as *mut c_void,
                view.as_ptr().cast(),
                view.extent_bytes(),
                1,
                stream,
                "upload geolocation coordinate field",
            );
            // Uploads are explicit preparation work. Drain before a fallible
            // subsequent preparation step can destroy the queued allocation.
            if cuda::check(
                unsafe { cuda::synchronize(stream as *mut c_void) },
                "complete geolocation field upload",
            )
            .is_err()
            {
                std::process::abort();
            }
            transfer?;
            let pointer = allocation.as_ptr();
            uploaded_coordinate_bytes = add(uploaded_coordinate_bytes, view.extent_bytes())?;
            uploads.push(allocation);
            pointer
        } else {
            cuda::require_device_span(context, view.as_ptr() as usize, view.extent_bytes())?;
            view.as_ptr()
        };
        let [row_stride, column_stride] = view.strides_bytes();
        Ok(Field {
            data: pointer.cast(),
            row_stride,
            column_stride,
            dtype: match view.dtype() {
                CoordinateType::F32 => 0,
                CoordinateType::F64 => 1,
            },
            reserved: 0,
        })
    };
    let (Coordinates::Dense { x, y } | Coordinates::SeparableAxes { x, y }) =
        geometry.coordinates();
    let registration = geometry.registration();
    let [node_height, node_width] = geometry.node_shape();
    let [source_height, source_width] = geometry.source_shape();
    let grid = Grid {
        x: field(x)?,
        y: field(y)?,
        node_width,
        node_height,
        source_width,
        source_height,
        offsets: registration.offsets(),
        steps: registration.steps(),
        x_nodata: geometry.x_nodata().unwrap_or_default(),
        center: u32::from(registration.convention() == RegistrationConvention::PixelCenter),
        separable: u32::from(matches!(
            geometry.coordinates(),
            Coordinates::SeparableAxes { .. }
        )),
        has_x_nodata: u32::from(geometry.x_nodata().is_some()),
        reserved: 0,
    };
    let borrowed_coordinate_span_bytes = add(x.extent_bytes(), y.extent_bytes())?;
    Ok(GeometryUpload {
        grid,
        uploads,
        uploaded_coordinate_bytes,
        borrowed_coordinate_span_bytes,
    })
}

pub(super) fn allocate(
    context: usize,
    bytes: usize,
    admission: Option<&crate::MemoryAdmission>,
) -> Result<CudaBipAllocation> {
    let plan = CudaBipAllocationPlan::new(context, bytes, 1, 1, DataType::U8, 8, align8(bytes)?)?;
    match admission {
        Some(admission) => plan.allocate_admitted(admission),
        None => plan.allocate(),
    }
}
pub(super) fn mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b)
        .filter(|v| *v <= isize::MAX as usize)
        .ok_or_else(|| Error::ResourceLimit("CUDA geolocation size overflows".into()))
}
fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b)
        .filter(|v| *v <= isize::MAX as usize)
        .ok_or_else(|| Error::ResourceLimit("CUDA geolocation size overflows".into()))
}
fn align8(bytes: usize) -> Result<usize> {
    Ok(add(bytes, 7)? & !7)
}

#[cfg(test)]
static FAIL_AFTER_STAGE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
#[cfg(test)]
fn fail_after_stage(stage: usize) -> Result<()> {
    if FAIL_AFTER_STAGE
        .compare_exchange(
            stage,
            0,
            std::sync::atomic::Ordering::AcqRel,
            std::sync::atomic::Ordering::Acquire,
        )
        .is_ok()
    {
        return Err(Error::Internal(
            "injected geolocation submission boundary failure".into(),
        ));
    }
    Ok(())
}

impl<'g> CudaPrepared<'g> {
    pub fn memory(&self) -> &CudaMemory {
        &self.memory
    }
    pub fn context(&self) -> usize {
        self.identity.context()
    }

    /// Submit one destination tile on an explicitly resolved native stream.
    /// Legacy and per-thread defaults are valid. Each supplied producer event
    /// is waited on, including when producer/consumer numeric stream tags match.
    ///
    /// # Safety
    /// Raster, validity and status allocations and the context/stream remain live
    /// through successful close. Device geometry remains alive for `'g` and
    /// immutable after its declared production. Producer events must be live
    /// recorded events in this context; their
    /// recordings must follow every input write this sequence depends on.
    /// Mutable spans are disjoint from all other inputs/outputs and geometry.
    /// Callers of raw views retain their foreign owners for these borrows.
    pub unsafe fn enqueue<'a>(
        self: &Rc<Self>,
        io: CudaIo<'a>,
        stream: usize,
        producer_events: &[usize],
    ) -> Result<CudaExecution<'a, 'g>> {
        self.identity.validate()?;
        cuda::require_stream(self.context(), stream)?;
        if io.source.residency() != Residency::CudaDevice
            || io.destination.residency() != Residency::CudaDevice
        {
            return Err(Error::Unsupported(
                "CUDA geolocation imagery requires device residency".into(),
            ));
        }
        if io.source.width() != self.grid.source_width
            || io.source.height() != self.grid.source_height
            || io.source.dtype() != self.plan.sampler.dtype
            || io.destination.dtype() != self.plan.sampler.dtype
            || io.source.bands() != self.plan.sampler.bands
            || io.destination.bands() != self.plan.sampler.bands
        {
            return Err(Error::InvalidArgument(
                "CUDA geolocation raster differs from plan".into(),
            ));
        }
        let count = mul(io.destination.width(), io.destination.height())?;
        if count == 0 || count > self.maximum_pixels {
            return Err(Error::ResourceLimit(
                "CUDA geolocation tile exceeds prepared capacity".into(),
            ));
        }
        for &(pointer, extent) in &[
            (io.source.as_ptr(), io.source.extent_bytes()),
            (io.destination.as_ptr(), io.destination.extent_bytes()),
            (io.status.cast_const(), io.status_extent),
        ] {
            cuda::require_device_span(self.context(), pointer as usize, extent)?;
        }
        if io.status_extent < count {
            return Err(Error::Buffer("CUDA geolocation status is too short".into()));
        }
        if producer_events.contains(&0) {
            return Err(Error::InvalidArgument("producer event is null".into()));
        }
        let borrowed_io_span_bytes = [
            io.source.extent_bytes(),
            io.destination.extent_bytes(),
            io.source_validity_extent,
            io.destination_validity_extent,
            io.status_extent,
        ]
        .into_iter()
        .try_fold(0, add)?;
        self.gate
            .try_acquire("CUDA geolocation preparation already has a live execution")?;
        let mut execution = CudaExecution {
            prepared: Rc::clone(self),
            sampler: None,
            coordinate_execution: None,
            io: Some(io),
            stream,
            complete: false,
            closed: false,
            pixels: count,
            borrowed_io_span_bytes,
            inverse_submitted: false,
            resource_failed: false,
            receipt: None,
        };
        let io = execution.io.as_ref().expect("retained raster IO");
        let (width, height, origin) = (
            io.destination.width(),
            io.destination.height(),
            io.destination_origin,
        );
        self.submit_map(&mut execution, width, height, origin, producer_events)?;
        let io = execution.io.as_mut().expect("retained raster IO");
        let sampler = self.sampler.enqueue_coordinate_map_roi(
            io.source.as_ptr().cast(),
            io.source.extent_bytes(),
            io.source.width(),
            io.source.height(),
            io.source.row_stride_bytes(),
            io.source.pixel_stride_bytes(),
            io.source.band_stride_bytes(),
            io.destination.as_mut_ptr().cast(),
            io.destination.extent_bytes(),
            io.destination.width(),
            io.destination.height(),
            io.destination.row_stride_bytes(),
            io.destination.pixel_stride_bytes(),
            io.destination.band_stride_bytes(),
            io.source_validity,
            io.source_validity_extent,
            io.destination_validity,
            io.destination_validity_extent,
            io.status,
            io.status_extent,
            io.destination_origin,
            Some((0, 0)),
            stream,
            self.source_pixel_map(count)?,
        )?;
        execution.receipt = Some(sampler.receipt().clone());
        execution.sampler = Some(sampler);
        #[cfg(test)]
        fail_after_stage(4)?;
        Ok(execution)
    }
    pub(super) fn source_pixel_map(&self, count: usize) -> Result<SourcePixelMap> {
        let base = self.workspace.as_ptr();
        let plane = mul(self.maximum_pixels, size_of::<f64>())?;
        Ok(SourcePixelMap {
            completion_event: self.completion.borrow().raw() as usize,
            x: base.cast(),
            x_extent: mul(count, 8)?,
            y: unsafe { base.add(plane) }.cast(),
            y_extent: mul(count, 8)?,
            status: unsafe { base.add(2 * plane) },
            status_extent: count,
        })
    }

    unsafe fn submit_map(
        &self,
        execution: &mut CudaExecution<'_, 'g>,
        width: usize,
        height: usize,
        origin: (usize, usize),
        producer_events: &[usize],
    ) -> Result<()> {
        let count = execution.pixels;
        let stream = execution.stream;
        let base = self.workspace.as_ptr() as *mut u8;
        let plane_bytes = mul(self.maximum_pixels, size_of::<f64>())?;
        let x = base.cast::<f64>();
        let y = base.add(plane_bytes).cast::<f64>();
        let map_status = base.add(2 * plane_bytes);
        order_producers(stream, producer_events)?;
        cuda::generate_grid_coordinates(
            x,
            y,
            width,
            height,
            origin,
            self.plan.destination.transform,
            stream,
        )?;
        #[cfg(test)]
        fail_after_stage(1)?;
        cuda::check(
            cudaMemsetAsync(map_status.cast(), 0, count, stream as *mut c_void),
            "initialize geolocation coordinate status",
        )?;
        if let Some(coordinates) = &self.coordinates {
            execution.coordinate_execution = Some(coordinates.enqueue(
                x,
                y,
                count * size_of::<f64>(),
                map_status,
                count,
                stream,
                "geolocation destination to grid CRS",
            )?);
        }
        #[cfg(test)]
        fail_after_stage(2)?;
        cuda::check(
            cugeo_raster_geolocation_inverse_launch(
                &self.grid,
                x,
                y,
                map_status,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                count,
                self.workers,
                base.add(self.arena_offset).cast(),
                base.add(self.reports_offset).cast(),
                self.plan.sampler.sampling() as u32,
                stream,
            ),
            "enqueue complete CUDA geolocation inverse",
        )?;
        execution.inverse_submitted = true;
        #[cfg(test)]
        fail_after_stage(3)?;
        Ok(())
    }

    pub(super) unsafe fn enqueue_geometry(
        self: &Rc<Self>,
        tile: crate::PixelWindow,
        stream: usize,
    ) -> Result<CudaExecution<'static, 'g>> {
        self.identity.validate()?;
        cuda::require_stream(self.context(), stream)?;
        let count = mul(tile.width, tile.height)?;
        if count == 0
            || count > self.maximum_pixels
            || tile
                .x
                .checked_add(tile.width)
                .is_none_or(|n| n > self.plan.destination.width)
            || tile
                .y
                .checked_add(tile.height)
                .is_none_or(|n| n > self.plan.destination.height)
        {
            return Err(Error::InvalidArgument(
                "file geolocation tile differs from plan".into(),
            ));
        }
        self.gate
            .try_acquire("CUDA geolocation preparation already has a live execution")?;
        let mut execution = CudaExecution {
            prepared: Rc::clone(self),
            sampler: None,
            coordinate_execution: None,
            io: None,
            stream,
            complete: false,
            closed: false,
            pixels: count,
            borrowed_io_span_bytes: 0,
            inverse_submitted: false,
            resource_failed: false,
            receipt: None,
        };
        self.submit_map(
            &mut execution,
            tile.width,
            tile.height,
            (tile.x, tile.y),
            &[],
        )?;
        self.completion
            .borrow_mut()
            .record(stream, "record geolocation map completion")?;
        Ok(execution)
    }
}

pub(crate) unsafe fn order_producers(stream: usize, producer_events: &[usize]) -> Result<()> {
    if producer_events.contains(&0) {
        return Err(Error::InvalidArgument("producer event is null".into()));
    }
    for &event in producer_events {
        cuda::check(
            cudaStreamWaitEvent(stream as *mut c_void, event as *mut c_void, 0),
            "order geolocation producer event",
        )?;
    }
    Ok(())
}

impl CudaExecution<'_, '_> {
    /// Nonblocking observation of the downstream sampler event. Workspace
    /// exhaustion, if any, is reported at the explicit `wait` boundary.
    pub fn query(&mut self) -> Result<bool> {
        self.prepared.identity.validate()?;
        if self.complete {
            self.resource_result()?;
            return Ok(true);
        }
        match &mut self.sampler {
            Some(sampler) => sampler.query(),
            None => self
                .prepared
                .completion
                .borrow_mut()
                .query("query geolocation map"),
        }
    }

    /// Complete this sequence and read its bounded worker reports. Numerical
    /// uncertainty is already status 3; actual arena exhaustion is ResourceLimit.
    pub fn wait(&mut self) -> Result<()> {
        self.prepared.identity.validate()?;
        if self.complete {
            return self.resource_result();
        }
        if let Some(sampler) = &mut self.sampler {
            sampler.wait()?;
        } else {
            cuda::check(
                unsafe { cuda::synchronize(self.stream as *mut c_void) },
                "drain partial geolocation submission",
            )?;
        }
        if let Some(coordinates) = &mut self.coordinate_execution {
            coordinates.finish(true)?;
        }
        if !self.inverse_submitted {
            self.complete = true;
            return Ok(());
        }
        let mut reports = self.prepared.host_reports.borrow_mut();
        cuda::cuda_copy_async(
            reports.as_mut_ptr().cast(),
            unsafe {
                self.prepared
                    .workspace
                    .as_ptr()
                    .add(self.prepared.reports_offset)
            }
            .cast(),
            reports.len() * size_of::<WorkerReport>(),
            2,
            self.stream,
            "read geolocation worker reports",
        )?;
        cuda::check(
            unsafe { cuda::synchronize(self.stream as *mut c_void) },
            "complete geolocation reports",
        )?;
        self.complete = true;
        self.resource_failed = reports.iter().any(|r| r.exhausted != 0);
        self.resource_result()
    }

    fn resource_result(&self) -> Result<()> {
        if self.resource_failed {
            Err(Error::ResourceLimit(
                "CUDA geolocation arithmetic workspace exhausted".into(),
            ))
        } else {
            Ok(())
        }
    }

    pub fn receipt(&self) -> Option<CudaReceipt<'_>> {
        Some(CudaReceipt {
            sampler: self.receipt.as_ref()?,
            memory: &self.prepared.memory,
            coordinate_operations: usize::from(self.prepared.coordinates.is_some()),
            destination_pixels: self.pixels,
            borrowed_io_span_bytes: self.borrowed_io_span_bytes,
            device_to_host_transfer_bytes: if self.complete {
                self.prepared.workers * size_of::<WorkerReport>()
            } else {
                0
            },
            complete: self.complete,
        })
    }

    pub fn close(&mut self) -> Result<()> {
        self.prepared.identity.validate()?;
        if self.closed {
            return self.resource_result();
        }
        let completed = self.wait();
        if !self.complete {
            return completed;
        }
        if let Some(sampler) = &mut self.sampler {
            sampler.close_current()?;
        }
        self.sampler.take();
        self.coordinate_execution.take();
        self.io.take();
        self.closed = true;
        self.prepared.gate.release();
        completed
    }
}
impl Drop for CudaExecution<'_, '_> {
    fn drop(&mut self) {
        if self.closed {
            return;
        }
        let Ok(guard) = cuda::activate_context(self.prepared.context()) else {
            std::process::abort();
        };
        let closed = self.close();
        if (closed.is_err() && !self.closed) || guard.restore().is_err() {
            std::process::abort();
        }
    }
}

#[cfg(test)]
mod tests {
    include!("cuda_native_tests.rs");
}
