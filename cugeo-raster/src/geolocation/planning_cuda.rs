// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::cuda_native::{
    allocate, check_wire, mul, upload_geometry, Grid, Resources, WorkerReport,
};
use super::cuda_plan::WorkspaceLayout;
use super::GeolocationGrid;
use crate::cuda::{self, ContextIdentity, OneInFlight};
use crate::tiff::writer_session::{writer_repeat, writer_vec, WriterVec};
use crate::{CudaBipAllocation, Error, Result};
use std::cell::{Cell, RefCell};
use std::ffi::c_void;
use std::mem::size_of;

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub(crate) struct Info {
    pub(crate) extrema: [[f64; 2]; 4],
    transform: [f64; 6],
    width: usize,
    height: usize,
    geographic: u32,
    reason: u32,
}

extern "C" {
    fn cugeo_raster_geolocation_planning_wire_layout(values: *mut usize);
    fn cugeo_raster_geolocation_planning_resources(
        seeds: *mut Resources,
        inverse: *mut Resources,
    ) -> i32;
    fn cudaStreamWaitEvent(stream: *mut c_void, event: *mut c_void, flags: u32) -> i32;
    fn cugeo_raster_geolocation_planning_layout(
        grid: *const Grid,
        blocks: *mut usize,
        bytes: *mut usize,
    ) -> i32;
    fn cugeo_raster_geolocation_planning_metadata(
        grid: *const Grid,
        info: *mut Info,
        scratch: *mut c_void,
        blocks: usize,
        geographic: u32,
        stream: usize,
    ) -> i32;
    fn cugeo_raster_geolocation_planning_forward(
        grid: *const Grid,
        info: *const Info,
        x: *mut f64,
        y: *mut f64,
        status: *mut u8,
        reasons: *mut u32,
        count: usize,
        stream: usize,
    ) -> i32;
    fn cugeo_raster_geolocation_planning_axis(
        count: usize,
        values: *mut f64,
        offsets: *mut usize,
        lengths: *mut usize,
        capacity: *mut usize,
    ) -> i32;
    fn cugeo_raster_geolocation_planning_seed_bytes(samples: usize, bytes: *mut usize) -> i32;
    fn cugeo_raster_geolocation_planning_preload(
        workers: usize,
        launches: *mut usize,
        stream: usize,
    ) -> i32;
    fn cugeo_raster_geolocation_planning_seed_finish(
        seeds: *mut c_void,
        weights: *mut f32,
        count: usize,
        initialize: bool,
        stream: usize,
    ) -> i32;
    fn cugeo_raster_geolocation_planning_seeds(
        grid: *const Grid,
        info: *const Info,
        seeds: *mut c_void,
        weights: *mut f32,
        count: usize,
        axes: *const f64,
        spans: *const LatticeSpan,
        span_count: usize,
        first: usize,
        samples: usize,
        scratch: *mut c_void,
        scratch_bytes: usize,
        workers: usize,
        workspace: *mut c_void,
        reports: *mut WorkerReport,
        submitted: *mut usize,
        stream: usize,
    ) -> i32;
    fn cugeo_raster_geolocation_planning_inverse(
        grid: *const Grid,
        info: *const Info,
        seeds: *const c_void,
        x: *mut f64,
        y: *mut f64,
        status: *mut u8,
        reasons: *mut u32,
        count: usize,
        workers: usize,
        workspace: *mut c_void,
        reports: *mut WorkerReport,
        stream: usize,
    ) -> i32;
}

fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b)
        .filter(|v| *v <= isize::MAX as usize)
        .ok_or_else(|| Error::ResourceLimit("geolocation planning size overflows".into()))
}
fn aligned(bytes: usize) -> Result<usize> {
    Ok(add(bytes, 7)? & !7)
}
fn increase(value: &Cell<usize>, amount: usize) -> Result<()> {
    value.set(add(value.get(), amount)?);
    Ok(())
}
fn filled<T: Clone>(count: usize, value: T) -> Result<WriterVec<T>> {
    writer_repeat(value, count)
}

#[repr(C)]
#[derive(Clone, Copy)]
struct LatticeSpan {
    first: usize,
    width: usize,
    height: usize,
    x: usize,
    y: usize,
}
struct Lattice {
    axes: WriterVec<f64>,
    spans: WriterVec<LatticeSpan>,
    count: usize,
}
impl Lattice {
    fn new(width: usize, height: usize) -> Result<Self> {
        fn axis(count: usize, values: &mut WriterVec<f64>) -> Result<WriterVec<(usize, usize)>> {
            let blocks = (count - 1) / 1024 + 1;
            let mut size = 0;
            cuda::check_raw(
                unsafe {
                    cugeo_raster_geolocation_planning_axis(
                        count,
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        &mut size,
                    )
                },
                "size planning sample axis",
            )?;
            let mut offsets = filled(blocks, 0)?;
            let mut lengths = filled(blocks, 0)?;
            let mut axis = filled(size, 0.0)?;
            cuda::check_raw(
                unsafe {
                    cugeo_raster_geolocation_planning_axis(
                        count,
                        axis.as_mut_ptr(),
                        offsets.as_mut_ptr(),
                        lengths.as_mut_ptr(),
                        &mut size,
                    )
                },
                "construct planning sample axis",
            )?;
            let mut spans = writer_vec(blocks)?;
            let base = values.len();
            values.extend_from_slice(&axis)?;
            for (offset, length) in offsets.into_iter().zip(lengths) {
                spans.push((add(base, offset)?, length))?;
            }
            Ok(spans)
        }
        let mut axes = writer_vec(0)?;
        let x = axis(width, &mut axes)?;
        let y = axis(height, &mut axes)?;
        let mut spans = writer_vec(mul(x.len(), y.len())?)?;
        let mut count = 0;
        for &(v, ny) in &y {
            for &(u, nx) in &x {
                spans.push(LatticeSpan {
                    first: count,
                    width: nx,
                    height: ny,
                    x: u,
                    y: v,
                })?;
                count = add(count, mul(nx, ny)?)?;
            }
        }
        Ok(Self { axes, spans, count })
    }
    fn bytes(&self) -> Result<usize> {
        add(
            mul(self.axes.len(), 8)?,
            mul(self.spans.len(), size_of::<LatticeSpan>())?,
        )
    }
}
fn seed_scratch_bytes(samples: usize) -> Result<usize> {
    let mut bytes = 0;
    cuda::check_raw(
        unsafe { cugeo_raster_geolocation_planning_seed_bytes(samples, &mut bytes) },
        "size ordered planning seed wave",
    )?;
    if bytes == 0 {
        return Err(Error::Internal("empty planning sort scratch".into()));
    }
    aligned(bytes)
}

struct QueryLayout {
    y: usize,
    status: usize,
    reasons: usize,
    bytes: usize,
}
impl QueryLayout {
    fn new(capacity: usize) -> Result<Self> {
        let y = mul(capacity, 8)?;
        let status = mul(capacity, 16)?;
        let reasons = add(mul(capacity, 17)?, 3)? & !3;
        let bytes = aligned(add(reasons, mul(capacity, 4)?)?)?;
        Ok(Self {
            y,
            status,
            reasons,
            bytes,
        })
    }
}

struct Fence<'a> {
    identity: ContextIdentity,
    gate: &'a OneInFlight,
    stream: usize,
    armed: bool,
}
impl<'a> Fence<'a> {
    fn new(identity: ContextIdentity, gate: &'a OneInFlight, stream: usize) -> Result<Self> {
        identity.validate()?;
        cuda::require_stream(identity.context(), stream)?;
        gate.try_acquire("geolocation planning workspace is already in flight")?;
        Ok(Self {
            identity,
            gate,
            stream,
            armed: true,
        })
    }
    fn finish(mut self) -> Result<()> {
        cuda::check(
            unsafe { cuda::synchronize(self.stream as *mut c_void) },
            "complete geolocation planning batch",
        )?;
        self.armed = false;
        Ok(())
    }
}
impl Drop for Fence<'_> {
    fn drop(&mut self) {
        if self.armed {
            let Ok(context) = cuda::activate_context(self.identity.context()) else {
                std::process::abort()
            };
            if unsafe { cuda::synchronize(self.stream as *mut c_void) } != 0
                || context.restore().is_err()
            {
                std::process::abort();
            }
        }
        self.gate.release();
    }
}

#[derive(Default)]
struct Counts {
    h2d: Cell<usize>,
    d2h: Cell<usize>,
    waits: Cell<usize>,
    kernels: Cell<usize>,
    forward_rows: Cell<usize>,
    inverse_rows: Cell<usize>,
    coordinate_rows: Cell<usize>,
    coordinate_calls: Cell<usize>,
    sort_calls: Cell<usize>,
    seed_peak_bytes: Cell<usize>,
    seed_resource_failures: Cell<usize>,
}

fn optional_seed_call(code: i32, operation: &str, counts: &Counts) -> Result<bool> {
    match cuda::check_raw(code, operation) {
        Ok(()) => Ok(true),
        Err(Error::ResourceLimit(_)) => {
            increase(&counts.seed_resource_failures, 1)?;
            Ok(false)
        }
        Err(error) => Err(error),
    }
}

struct MetadataStage {
    info: CudaBipAllocation,
    scratch: CudaBipAllocation,
    blocks: usize,
}
impl MetadataStage {
    #[allow(clippy::too_many_arguments)]
    fn read(
        &self,
        grid: &Grid,
        identity: ContextIdentity,
        gate: &OneInFlight,
        stream: usize,
        geographic: bool,
        producer_events: &[usize],
    ) -> Result<Info> {
        let mut info = Info::default();
        let fence = Fence::new(identity, gate, stream)?;
        for &event in producer_events {
            cuda::check(
                unsafe { cudaStreamWaitEvent(stream as *mut c_void, event as *mut c_void, 0) },
                "order geolocation planning producer event",
            )?;
        }
        cuda::cuda_copy_async(
            self.info.as_ptr() as *mut c_void,
            (&info as *const Info).cast(),
            size_of::<Info>(),
            1,
            stream,
            "initialize geolocation planning metadata",
        )?;
        cuda::check_raw(
            unsafe {
                cugeo_raster_geolocation_planning_metadata(
                    grid,
                    self.info.as_ptr() as *mut Info,
                    self.scratch.as_ptr() as *mut c_void,
                    self.blocks,
                    u32::from(geographic),
                    stream,
                )
            },
            "reduce geolocation planning metadata",
        )?;
        cuda::cuda_copy_async(
            (&mut info as *mut Info).cast(),
            self.info.as_ptr().cast(),
            size_of::<Info>(),
            2,
            stream,
            "read reduced geolocation planning metadata",
        )?;
        fence.finish()?;
        Ok(info)
    }
}

pub(crate) struct Planning<'g> {
    geometry: GeolocationGrid<'g>,
    identity: ContextIdentity,
    gate: OneInFlight,
    grid: Grid,
    _uploads: Vec<CudaBipAllocation>,
    metadata: MetadataStage,
    query: CudaBipAllocation,
    workspace: CudaBipAllocation,
    reports_offset: usize,
    arena_offset: usize,
    workers: usize,
    host_reports: RefCell<WriterVec<WorkerReport>>,
    seeds: Option<CudaBipAllocation>,
    seed_capacity_bytes: usize,
    seed_weight_bytes: usize,
    lattice: Option<Lattice>,
    seed_wave_samples: usize,
    seed_scratch_bytes: usize,
    capacity: usize,
    stream: usize,
    uploaded_bytes: usize,
    borrowed_bytes: usize,
    resources: [Resources; 2],
    counts: Counts,
    admission: Option<crate::MemoryAdmission>,
    pub(crate) info: Info,
}

pub(crate) struct Counters {
    pub(crate) allocation_count: usize,
    pub(crate) allocated_bytes: usize,
    pub(crate) host_to_device_bytes: usize,
    pub(crate) device_to_host_bytes: usize,
    pub(crate) wait_count: usize,
    pub(crate) kernel_launches: usize,
    pub(crate) forward_rows: usize,
    pub(crate) inverse_rows: usize,
    pub(crate) host_coordinate_rows: usize,
    pub(crate) host_coordinate_calls: usize,
    pub(crate) workspace_bytes: usize,
    pub(crate) workers: usize,
    pub(crate) host_report_bytes: usize,
    pub(crate) retained_coordinate_bytes: usize,
    pub(crate) borrowed_coordinate_span_bytes: usize,
    pub(crate) metadata_reduction_bytes: usize,
    pub(crate) query_capacity: usize,
    pub(crate) seed_bytes: usize,
    pub(crate) seed_construction_peak_bytes: usize,
    pub(crate) peak_allocated_bytes: usize,
    pub(crate) seed_sort_calls: usize,
    pub(crate) seed_wave_samples: usize,
    pub(crate) seed_resource_failures: usize,
    pub(crate) compiled_seed_local_bytes_for_wave: usize,
    pub(crate) compiled_inverse_local_bytes_for_wave: usize,
}

pub(super) struct Limits {
    pub(super) workers: usize,
    pub(super) queries: usize,
    pub(super) metadata: usize,
    pub(super) seeds: bool,
    pub(super) selected: bool,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            workers: usize::MAX,
            queries: 256,
            metadata: usize::MAX,
            seeds: true,
            selected: false,
        }
    }
}

impl Limits {
    pub(super) fn reduce(&mut self) -> bool {
        if !self.selected {
            return false;
        }
        self.selected = false;
        if self.seeds {
            self.seeds = false;
        } else if self.workers > 1 {
            self.workers /= 2;
        } else if self.queries > 1 {
            self.queries /= 2;
        } else if self.metadata > 1 {
            self.metadata /= 2;
        } else {
            return false;
        }
        true
    }
}

impl<'g> Planning<'g> {
    fn metadata_unit() -> Result<usize> {
        let mut wire = [0; 17];
        unsafe { cugeo_raster_geolocation_planning_wire_layout(wire.as_mut_ptr()) };
        if wire[..9]
            != [
                size_of::<Info>(),
                std::mem::align_of::<Info>(),
                0,
                64,
                112,
                120,
                128,
                132,
                12,
            ]
            || wire[9] == 0
            || wire[10..]
                != [
                    size_of::<LatticeSpan>(),
                    std::mem::align_of::<LatticeSpan>(),
                    0,
                    8,
                    16,
                    24,
                    32,
                ]
        {
            return Err(Error::Internal(
                "geolocation planning workspace ABI differs".into(),
            ));
        }
        Ok(wire[9])
    }
    pub(crate) fn minimum_workspace_bytes() -> Result<usize> {
        add(
            WorkspaceLayout::new(0, 1)?.bytes,
            add(
                aligned(size_of::<Info>())?,
                add(Self::metadata_unit()?, QueryLayout::new(1)?.bytes)?,
            )?,
        )
    }

    pub(crate) fn new(
        geometry: GeolocationGrid<'g>,
        context: usize,
        budget: usize,
        stream: usize,
        producer_events: &[usize],
    ) -> Result<Self> {
        Self::new_impl(
            geometry,
            context,
            Some(budget),
            stream,
            producer_events,
            None,
            &mut Limits::default(),
        )
    }

    pub(crate) fn new_auto(
        geometry: GeolocationGrid<'g>,
        context: usize,
        stream: usize,
        producer_events: &[usize],
    ) -> Result<Self> {
        Self::new_impl(
            geometry,
            context,
            None,
            stream,
            producer_events,
            None,
            &mut Limits::default(),
        )
    }

    pub(super) fn new_impl(
        geometry: GeolocationGrid<'g>,
        context: usize,
        budget: Option<usize>,
        stream: usize,
        producer_events: &[usize],
        admission: Option<crate::MemoryAdmission>,
        limits: &mut Limits,
    ) -> Result<Self> {
        check_wire()?;
        cuda::require_context(context)?;
        cuda::require_stream(context, stream)?;
        let identity = ContextIdentity::capture()?;
        let metadata_unit = Self::metadata_unit()?;
        let minimum_worker = WorkspaceLayout::new(0, 1)?.bytes;
        let minimum = Self::minimum_workspace_bytes()?;
        if budget.is_some_and(|b| b < minimum) {
            return Err(Error::ResourceLimit(format!(
                "geolocation planning needs {minimum} bytes"
            )));
        }
        let [height, width] = geometry.node_shape();
        mul(width, height)?;
        let edges = add(add(width, height)?, 2)?;
        mul(
            edges,
            if geometry.registration().convention() == super::RegistrationConvention::PixelCenter {
                2
            } else {
                1
            },
        )?;
        if producer_events.contains(&0) {
            return Err(Error::InvalidArgument("producer event is null".into()));
        }
        let upload = upload_geometry(&geometry, context, stream, admission.as_ref())?;
        let budget = if let Some(admission) = &admission {
            let info = admission.info()?;
            Some(info.capacity_bytes - info.current_bytes)
        } else {
            budget
        };
        if budget.is_some_and(|bytes| bytes < minimum) {
            return Err(Error::ResourceLimit(format!(
                "geolocation planning needs {minimum} bytes after uploads"
            )));
        }
        let mut resources = [Resources::default(); 2];
        let (left, right) = resources.split_at_mut(1);
        cuda::check_raw(
            unsafe { cugeo_raster_geolocation_planning_resources(&mut left[0], &mut right[0]) },
            "inspect geolocation planning kernel resources",
        )?;
        let maximum_workers = resources.iter().try_fold(usize::MAX, |limit, r| {
            Ok::<_, Error>(limit.min(mul(
                mul(
                    r.multiprocessors as usize,
                    r.active_blocks_per_multiprocessor as usize,
                )?,
                r.block_threads as usize,
            )?))
        })?;
        let saturation_wave = resources.iter().try_fold(0usize, |work, r| {
            Ok::<_, Error>(work.max(mul(r.multiprocessors as usize, r.block_threads as usize)?))
        })?;
        let mut warm_workers = maximum_workers
            .min(256.max(saturation_wave))
            .min(limits.workers);
        if let Some(bytes) = budget {
            warm_workers = WorkspaceLayout::within_budget(
                0,
                warm_workers,
                bytes - (minimum - minimum_worker),
            )?
            .0;
        }
        let mut warm_attempts = 0;
        let mut warm_launches = 0;
        loop {
            warm_attempts += 1;
            let mut launched = 0;
            let code = unsafe {
                cugeo_raster_geolocation_planning_preload(warm_workers, &mut launched, stream)
            };
            warm_launches = add(warm_launches, launched)?;
            match cuda::check_raw(code, "warm geolocation planning kernels") {
                Ok(()) => break,
                Err(Error::ResourceLimit(_)) if warm_workers > 1 => {
                    warm_workers = (warm_workers / 2).max(1)
                }
                Err(error) => return Err(error),
            }
        }
        limits.workers = warm_workers;
        let automatic = budget.is_none();
        let budget = match budget {
            Some(bytes) => bytes,
            None => cuda::available_memory(context)?,
        };
        if budget < minimum {
            return Err(Error::ResourceLimit(format!(
                "geolocation planning needs {minimum} bytes"
            )));
        }

        let mut blocks = 0;
        let mut metadata_bytes = 0;
        cuda::check_raw(
            unsafe {
                cugeo_raster_geolocation_planning_layout(
                    &upload.grid,
                    &mut blocks,
                    &mut metadata_bytes,
                )
            },
            "size geolocation planning metadata reduction",
        )?;
        if blocks == 0 || metadata_bytes == 0 {
            return Err(Error::Internal(
                "empty geolocation planning reduction".into(),
            ));
        }
        if metadata_bytes != mul(blocks, metadata_unit)? {
            return Err(Error::Internal("planning reduction layout differs".into()));
        }
        blocks = blocks.min(limits.metadata).min(
            (budget - minimum_worker - aligned(size_of::<Info>())? - QueryLayout::new(1)?.bytes)
                / metadata_unit,
        );
        metadata_bytes = mul(blocks, metadata_unit)?;
        let remaining = budget - minimum_worker - aligned(size_of::<Info>())? - metadata_bytes;
        let mut capacity = 256.min(limits.queries);
        while capacity > 0 && QueryLayout::new(capacity)?.bytes > remaining {
            capacity -= 1;
        }
        if capacity == 0 {
            return Err(Error::Internal("empty planning query capacity".into()));
        }
        limits.metadata = blocks;
        limits.queries = capacity;
        limits.selected = true;
        let info_device = allocate(context, size_of::<Info>(), admission.as_ref())?;
        let scratch = loop {
            match allocate(context, metadata_bytes, admission.as_ref()) {
                Ok(allocation) => break allocation,
                Err(Error::ResourceLimit(_)) if automatic && blocks > 1 => {
                    blocks = (blocks / 2).max(1);
                    limits.metadata = blocks;
                    metadata_bytes = mul(blocks, metadata_unit)?;
                }
                Err(error) => return Err(error),
            }
        };
        let query = loop {
            match allocate(
                context,
                QueryLayout::new(capacity)?.bytes,
                admission.as_ref(),
            ) {
                Ok(allocation) => break allocation,
                Err(Error::ResourceLimit(_)) if automatic && capacity > 1 => {
                    capacity = (capacity / 2).max(1);
                    limits.queries = capacity;
                }
                Err(error) => return Err(error),
            }
        };
        let query_bytes = QueryLayout::new(capacity)?.bytes;
        let base_bytes = add(
            add(aligned(size_of::<Info>())?, metadata_bytes)?,
            query_bytes,
        )?;
        let metadata = MetadataStage {
            info: info_device,
            scratch,
            blocks,
        };
        let gate = OneInFlight::new();
        let crs = crate::crs::NativeCrs::new(&geometry.crs().scoped_definition()?)?;
        let geographic = crs.horizontal_kind()? == crate::crs::GEOGRAPHIC_2D_CRS;
        let info = metadata.read(
            &upload.grid,
            identity,
            &gate,
            stream,
            geographic,
            producer_events,
        )?;
        if info.reason != 0 {
            return Err(Error::Unsupported(
                "geolocation planning extent has no finite seed grid".into(),
            ));
        }
        let seed_count = info.width.checked_mul(info.height);
        let remaining_budget = if automatic {
            add(cuda::available_memory(context)?, base_bytes)?
        } else {
            budget
        };
        let mut lattice_failures = 0;
        let mut lattice = if admission.is_none() || limits.seeds {
            match Lattice::new(width, height) {
                Ok(lattice) => Some(lattice),
                Err(Error::ResourceLimit(_)) if admission.is_some() => {
                    lattice_failures += 1;
                    None
                }
                Err(error) => return Err(error),
            }
        } else {
            None
        };
        let lattice_bytes = lattice.as_ref().map_or(Ok(0), Lattice::bytes)?;
        let seed_capacity_bytes = seed_count
            .filter(|_| lattice.is_some())
            .and_then(|n| n.checked_mul(12))
            .filter(|&n| n <= isize::MAX as usize - 7)
            .map(|n| (n + 7) & !7)
            .unwrap_or(0);
        let seed_weight_bytes = seed_count
            .and_then(|v| v.checked_mul(4))
            .filter(|&n| n <= isize::MAX as usize - 7)
            .map(|n| (n + 7) & !7)
            .unwrap_or(0);
        let seed_budget = remaining_budget
            .saturating_sub(base_bytes)
            .saturating_sub(seed_capacity_bytes)
            .saturating_sub(seed_weight_bytes)
            .saturating_sub(lattice_bytes);
        let seed_work = seed_count.unwrap_or(0).max(capacity);
        let minimum_seed_wave = seed_scratch_bytes(1)?;
        let reserved_workers =
            if seed_capacity_bytes != 0 && seed_budget >= add(minimum_worker, minimum_seed_wave)? {
                WorkspaceLayout::within_budget(
                    0,
                    warm_workers.min(seed_work),
                    seed_budget - minimum_seed_wave,
                )?
                .1
                .bytes
            } else {
                minimum_worker
            };
        let seed_available = seed_budget.saturating_sub(reserved_workers);
        let mut seed_wave_samples = 0;
        let mut lo = 1;
        let mut hi = lattice
            .as_ref()
            .map_or(0, |l| l.count)
            .min(i32::MAX as usize / 4);
        while lo <= hi {
            let mid = lo + (hi - lo) / 2;
            if seed_capacity_bytes != 0 && seed_scratch_bytes(mid)? <= seed_available {
                seed_wave_samples = mid;
                lo = mid + 1;
            } else {
                hi = mid - 1;
            }
        }
        let seed_capacity_bytes = if seed_wave_samples > 0 {
            seed_capacity_bytes
        } else {
            0
        };
        let seed_scratch_bytes = if seed_wave_samples > 0 {
            seed_scratch_bytes(seed_wave_samples)?
        } else {
            0
        };
        let seed_reserved = if seed_wave_samples > 0 {
            add(
                add(
                    add(seed_capacity_bytes, seed_weight_bytes)?,
                    seed_scratch_bytes,
                )?,
                lattice_bytes,
            )?
        } else {
            0
        };
        limits.seeds = seed_capacity_bytes != 0;
        if admission.is_some() && !limits.seeds {
            lattice = None;
        }
        let work = if seed_capacity_bytes > 0 {
            seed_count.unwrap().max(capacity)
        } else {
            capacity
        };
        let (mut workers, mut layout) = WorkspaceLayout::within_budget(
            0,
            warm_workers.min(work),
            remaining_budget
                .saturating_sub(base_bytes)
                .saturating_sub(seed_reserved),
        )?;
        limits.workers = workers;
        let workspace = loop {
            match allocate(context, layout.bytes, admission.as_ref()) {
                Ok(allocation) => break allocation,
                Err(Error::ResourceLimit(_)) if automatic && workers > 1 => {
                    workers = (workers / 2).max(1);
                    limits.workers = workers;
                    layout = WorkspaceLayout::new(0, workers)?;
                }
                Err(error) => return Err(error),
            }
        };
        let host_reports = RefCell::new(filled(workers, WorkerReport::default())?);
        let counts = Counts::default();
        counts.seed_resource_failures.set(lattice_failures);
        counts
            .h2d
            .set(add(upload.uploaded_coordinate_bytes, size_of::<Info>())?);
        counts.d2h.set(size_of::<Info>());
        counts
            .waits
            .set(add(upload.uploads.len() + 1, warm_attempts)?);
        counts.kernels.set(add(4, warm_launches)?);
        Ok(Self {
            geometry,
            identity,
            gate,
            grid: upload.grid,
            _uploads: upload.uploads,
            metadata,
            query,
            workspace,
            reports_offset: layout.reports_offset,
            arena_offset: layout.arena_offset,
            workers,
            host_reports,
            seeds: None,
            seed_capacity_bytes,
            seed_weight_bytes,
            lattice,
            seed_wave_samples,
            seed_scratch_bytes,
            capacity,
            stream,
            uploaded_bytes: upload.uploaded_coordinate_bytes,
            borrowed_bytes: upload.borrowed_coordinate_span_bytes,
            resources,
            counts,
            admission,
            info,
        })
    }

    pub(crate) fn prepare_inverse(&mut self) -> Result<()> {
        self.identity.validate()?;
        if self.seed_capacity_bytes == 0 || self.seeds.is_some() {
            return Ok(());
        }
        let schedule = self
            .lattice
            .as_ref()
            .ok_or_else(|| Error::Internal("planning seed schedule is absent".into()))?;
        let count = mul(self.info.width, self.info.height)?;
        let seeds = match allocate(
            self.identity.context(),
            self.seed_capacity_bytes,
            self.admission.as_ref(),
        ) {
            Ok(allocation) => allocation,
            Err(Error::ResourceLimit(_)) => {
                self.seed_capacity_bytes = 0;
                increase(&self.counts.seed_resource_failures, 1)?;
                return Ok(());
            }
            Err(error) => return Err(error),
        };
        self.counts
            .seed_peak_bytes
            .set(seeds.plan().requested_bytes());
        let optional = (|| {
            let weights = allocate(
                self.identity.context(),
                self.seed_weight_bytes,
                self.admission.as_ref(),
            )?;
            self.counts.seed_peak_bytes.set(add(
                seeds.plan().requested_bytes(),
                weights.plan().requested_bytes(),
            )?);
            let scratch = allocate(
                self.identity.context(),
                self.seed_scratch_bytes,
                self.admission.as_ref(),
            )?;
            let live = add(
                add(
                    seeds.plan().requested_bytes(),
                    weights.plan().requested_bytes(),
                )?,
                scratch.plan().requested_bytes(),
            )?;
            self.counts.seed_peak_bytes.set(live);
            let lattice = allocate(
                self.identity.context(),
                schedule.bytes()?,
                self.admission.as_ref(),
            )?;
            self.counts
                .seed_peak_bytes
                .set(add(live, lattice.plan().requested_bytes())?);
            Ok((weights, scratch, lattice))
        })();
        let (weights, scratch, lattice) = match optional {
            Ok(value) => value,
            Err(Error::ResourceLimit(_)) => {
                self.seed_capacity_bytes = 0;
                increase(&self.counts.seed_resource_failures, 1)?;
                return Ok(());
            }
            Err(error) => return Err(error),
        };
        let mut reports = self
            .host_reports
            .try_borrow_mut()
            .map_err(|_| Error::InvalidArgument("planning workspace is already borrowed".into()))?;
        reports.fill(WorkerReport::default());
        let base = self.workspace.as_ptr() as *mut u8;
        let axes_bytes = mul(schedule.axes.len(), 8)?;
        let fence = Fence::new(self.identity, &self.gate, self.stream)?;
        for (host, device, bytes) in [
            (
                schedule.axes.as_ptr().cast::<c_void>(),
                lattice.as_ptr() as *mut c_void,
                axes_bytes,
            ),
            (
                schedule.spans.as_ptr().cast::<c_void>(),
                lattice.as_ptr().wrapping_add(axes_bytes) as *mut c_void,
                mul(schedule.spans.len(), size_of::<LatticeSpan>())?,
            ),
            (
                reports.as_ptr().cast::<c_void>(),
                unsafe { base.add(self.reports_offset).cast() },
                std::mem::size_of_val(&reports[..]),
            ),
        ] {
            cuda::cuda_copy_async(
                device,
                host,
                bytes,
                1,
                self.stream,
                "upload planning lattice schedule and reports",
            )?;
            increase(&self.counts.h2d, bytes)?;
        }
        let retained = (|| -> Result<bool> {
            if !optional_seed_call(
                unsafe {
                    cugeo_raster_geolocation_planning_seed_finish(
                        seeds.as_ptr() as *mut c_void,
                        weights.as_ptr() as *mut f32,
                        count,
                        true,
                        self.stream,
                    )
                },
                "initialize ordered planning seeds",
                &self.counts,
            )? {
                return Ok(false);
            }
            increase(&self.counts.kernels, 1)?;
            for first in (0..schedule.count).step_by(self.seed_wave_samples) {
                let samples = self.seed_wave_samples.min(schedule.count - first);
                let mut submitted = [0; 3];
                let code = unsafe {
                    cugeo_raster_geolocation_planning_seeds(
                        &self.grid,
                        self.metadata.info.as_ptr().cast(),
                        seeds.as_ptr() as *mut c_void,
                        weights.as_ptr() as *mut f32,
                        count,
                        lattice.as_ptr().cast(),
                        lattice.as_ptr().wrapping_add(axes_bytes).cast(),
                        schedule.spans.len(),
                        first,
                        samples,
                        scratch.as_ptr() as *mut c_void,
                        scratch.plan().requested_bytes(),
                        self.workers,
                        base.add(self.arena_offset).cast(),
                        base.add(self.reports_offset).cast(),
                        submitted.as_mut_ptr(),
                        self.stream,
                    )
                };
                increase(&self.counts.kernels, add(submitted[0], submitted[2])?)?;
                increase(&self.counts.sort_calls, submitted[1])?;
                if !optional_seed_call(
                    code,
                    "prepare ordered geolocation planning seeds",
                    &self.counts,
                )? {
                    return Ok(false);
                }
            }
            if !optional_seed_call(
                unsafe {
                    cugeo_raster_geolocation_planning_seed_finish(
                        seeds.as_ptr() as *mut c_void,
                        weights.as_ptr() as *mut f32,
                        count,
                        false,
                        self.stream,
                    )
                },
                "complete ordered planning seeds",
                &self.counts,
            )? {
                return Ok(false);
            }
            increase(&self.counts.kernels, 1)?;
            Ok(true)
        })()?;
        self.read_reports(&mut reports)?;
        fence.finish()?;
        increase(&self.counts.waits, 1)?;
        if reports.iter().any(|r| r.exhausted != 0) {
            return Err(Error::ResourceLimit(
                "planning arithmetic storage exhausted".into(),
            ));
        }
        if retained {
            self.seeds = Some(seeds);
        } else {
            self.seed_capacity_bytes = 0;
        }
        Ok(())
    }
    fn read_reports(&self, reports: &mut [WorkerReport]) -> Result<()> {
        let bytes = std::mem::size_of_val(reports);
        cuda::cuda_copy_async(
            reports.as_mut_ptr().cast(),
            self.workspace
                .as_ptr()
                .wrapping_add(self.reports_offset)
                .cast(),
            bytes,
            2,
            self.stream,
            "read geolocation planning arithmetic reports",
        )?;
        increase(&self.counts.d2h, bytes)
    }
    pub(super) fn release_unused_schedule(&mut self) {
        if self.admission.is_some() && self.seeds.is_none() {
            self.lattice = None;
        }
    }
    pub(crate) fn record_coordinates(&self, rows: usize) -> Result<()> {
        increase(&self.counts.coordinate_rows, rows)?;
        increase(&self.counts.coordinate_calls, 1)
    }
    pub(crate) fn counters(&self) -> Result<Counters> {
        self.identity.validate()?;
        let retained_coordinates = self
            ._uploads
            .iter()
            .try_fold(0, |n, a| add(n, a.plan().requested_bytes()))?;
        let mut owned = 0;
        let mut allocations = 0;
        for allocation in self
            ._uploads
            .iter()
            .chain([
                &self.metadata.info,
                &self.metadata.scratch,
                &self.query,
                &self.workspace,
            ])
            .chain(self.seeds.iter())
        {
            owned = add(owned, allocation.plan().requested_bytes())?;
            allocations += 1;
        }
        let seed_bytes = self
            .seeds
            .as_ref()
            .map_or(0, |a| a.plan().requested_bytes());
        let local_bytes = |r: Resources| {
            mul(
                mul(
                    self.workers.div_ceil(r.block_threads as usize),
                    r.block_threads as usize,
                )?,
                r.local_bytes_per_thread,
            )
        };
        Ok(Counters {
            allocation_count: allocations,
            allocated_bytes: owned,
            host_to_device_bytes: self.counts.h2d.get(),
            device_to_host_bytes: self.counts.d2h.get(),
            wait_count: self.counts.waits.get(),
            kernel_launches: self.counts.kernels.get(),
            forward_rows: self.counts.forward_rows.get(),
            inverse_rows: self.counts.inverse_rows.get(),
            host_coordinate_rows: self.counts.coordinate_rows.get(),
            host_coordinate_calls: self.counts.coordinate_calls.get(),
            workspace_bytes: self.workspace.plan().requested_bytes(),
            workers: self.workers,
            host_report_bytes: mul(
                self.host_reports.borrow().capacity(),
                size_of::<WorkerReport>(),
            )?,
            retained_coordinate_bytes: retained_coordinates,
            borrowed_coordinate_span_bytes: self.borrowed_bytes,
            metadata_reduction_bytes: self.metadata.scratch.plan().requested_bytes(),
            query_capacity: self.capacity,
            seed_bytes,
            seed_construction_peak_bytes: self.counts.seed_peak_bytes.get(),
            peak_allocated_bytes: add(
                owned.saturating_sub(seed_bytes),
                self.counts.seed_peak_bytes.get().max(seed_bytes),
            )?,
            seed_sort_calls: self.counts.sort_calls.get(),
            seed_wave_samples: self.seed_wave_samples,
            seed_resource_failures: self.counts.seed_resource_failures.get(),
            compiled_seed_local_bytes_for_wave: local_bytes(self.resources[0])?,
            compiled_inverse_local_bytes_for_wave: local_bytes(self.resources[1])?,
        })
    }

    pub(crate) fn memory(&self) -> Result<serde_json::Value> {
        let m = self.counters()?;
        let resource = |r: Resources| {
            serde_json::json!({"local_bytes_per_thread":r.local_bytes_per_thread,
            "registers":r.registers,"block_threads":r.block_threads,"multiprocessors":r.multiprocessors,
            "active_blocks_per_multiprocessor":r.active_blocks_per_multiprocessor})
        };
        Ok(
            serde_json::json!({"allocation_count":m.allocation_count,"allocated_bytes":m.allocated_bytes,
            "uploaded_coordinate_bytes":self.uploaded_bytes,"retained_coordinate_bytes":m.retained_coordinate_bytes,"borrowed_coordinate_span_bytes":m.borrowed_coordinate_span_bytes,
            "workspace_bytes":m.workspace_bytes,"workers":m.workers,
            "host_report_bytes":m.host_report_bytes,
            "host_lattice_bytes":self.lattice.as_ref().map_or(Ok(0), |l| add(mul(l.axes.capacity(),8)?,mul(l.spans.capacity(),size_of::<LatticeSpan>())?))?,
            "metadata_reduction_bytes":m.metadata_reduction_bytes,"query_capacity":m.query_capacity,
            "seed_bytes":m.seed_bytes,
            "seed_strategy":if self.seeds.is_some(){"ordered transient table"}else{"tiled device reconstruction"},
            "seed_sort_calls":m.seed_sort_calls,"seed_resource_failures":m.seed_resource_failures,"opaque_sort_kernel_launches":serde_json::Value::Null,
            "seed_construction_peak_bytes":m.seed_construction_peak_bytes,"seed_wave_samples":m.seed_wave_samples,
            "peak_allocated_bytes":m.peak_allocated_bytes,
            "host_to_device_bytes":m.host_to_device_bytes,"device_to_host_bytes":m.device_to_host_bytes,
            "wait_count":m.wait_count,"kernel_launches":m.kernel_launches,
            "forward_rows":m.forward_rows,"inverse_rows":m.inverse_rows,
            "host_coordinate_rows":m.host_coordinate_rows,"host_coordinate_calls":m.host_coordinate_calls,
            "seed_kernel":resource(self.resources[0]),"inverse_kernel":resource(self.resources[1]),
            "compiled_seed_local_bytes_for_wave":m.compiled_seed_local_bytes_for_wave,
            "compiled_inverse_local_bytes_for_wave":m.compiled_inverse_local_bytes_for_wave}),
        )
    }
    pub(crate) fn suggested_output(
        &self,
        target_crs: &str,
        request: crate::raster_grid::GridOverride,
    ) -> Result<crate::GeoGrid> {
        let [height, width] = self.geometry.source_shape();
        crate::raster_grid::suggestion::with_geolocation(
            self,
            width,
            height,
            &self.geometry.crs().scoped_definition()?,
            target_crs,
            request,
        )
    }
    pub(crate) fn forward(&self, points: &mut [[f64; 2]]) -> Result<WriterVec<bool>> {
        self.map(points, false)
    }
    pub(crate) fn inverse(&self, points: &mut [[f64; 2]]) -> Result<WriterVec<bool>> {
        self.map(points, true)
    }
    fn map(&self, points: &mut [[f64; 2]], inverse: bool) -> Result<WriterVec<bool>> {
        self.identity.validate()?;
        let mut valid = writer_vec(points.len())?;
        for chunk in points.chunks_mut(self.capacity) {
            let mut x = filled(chunk.len(), 0.)?;
            let mut y = filled(chunk.len(), 0.)?;
            let mut status = filled(chunk.len(), u8::MAX)?;
            let mut reasons = filled(chunk.len(), u32::MAX)?;
            for (i, p) in chunk.iter().enumerate() {
                x[i] = p[0];
                y[i] = p[1];
            }
            let layout = QueryLayout::new(self.capacity)?;
            let base_query = self.query.as_ptr();
            let dx = base_query as *mut f64;
            let dy = base_query.wrapping_add(layout.y) as *mut f64;
            let ds = base_query.wrapping_add(layout.status) as *mut u8;
            let dr = base_query.wrapping_add(layout.reasons) as *mut u32;
            let mut reports = self.host_reports.try_borrow_mut().map_err(|_| {
                Error::InvalidArgument("planning workspace is already borrowed".into())
            })?;
            let base = self.workspace.as_ptr() as *mut u8;
            let fence = Fence::new(self.identity, &self.gate, self.stream)?;
            for (host, device) in [(x.as_mut_ptr(), dx), (y.as_mut_ptr(), dy)] {
                cuda::cuda_copy_async(
                    device.cast(),
                    host.cast(),
                    mul(chunk.len(), 8)?,
                    1,
                    self.stream,
                    "upload planning query",
                )?;
            }
            cuda::check_raw(
                unsafe {
                    if inverse {
                        cugeo_raster_geolocation_planning_inverse(
                            &self.grid,
                            self.metadata.info.as_ptr().cast(),
                            self.seeds
                                .as_ref()
                                .map_or(std::ptr::null(), |s| s.as_ptr().cast()),
                            dx,
                            dy,
                            ds,
                            dr,
                            chunk.len(),
                            self.workers,
                            base.add(self.arena_offset).cast(),
                            base.add(self.reports_offset).cast(),
                            self.stream,
                        )
                    } else {
                        cugeo_raster_geolocation_planning_forward(
                            &self.grid,
                            self.metadata.info.as_ptr().cast(),
                            dx,
                            dy,
                            ds,
                            dr,
                            chunk.len(),
                            self.stream,
                        )
                    }
                },
                "evaluate geolocation planning coordinates",
            )?;
            for (host, device) in [(x.as_mut_ptr(), dx), (y.as_mut_ptr(), dy)] {
                cuda::cuda_copy_async(
                    host.cast(),
                    device.cast(),
                    mul(chunk.len(), 8)?,
                    2,
                    self.stream,
                    "read planning coordinates",
                )?;
            }
            cuda::cuda_copy_async(
                status.as_mut_ptr().cast(),
                ds.cast(),
                chunk.len(),
                2,
                self.stream,
                "read planning row status",
            )?;
            cuda::cuda_copy_async(
                reasons.as_mut_ptr().cast(),
                dr.cast(),
                mul(chunk.len(), 4)?,
                2,
                self.stream,
                "read planning arithmetic reasons",
            )?;
            if inverse {
                self.read_reports(&mut reports)?;
            }
            fence.finish()?;
            increase(&self.counts.h2d, mul(chunk.len(), 16)?)?;
            increase(&self.counts.d2h, mul(chunk.len(), 21)?)?;
            increase(&self.counts.waits, 1)?;
            increase(&self.counts.kernels, 1)?;
            increase(
                if inverse {
                    &self.counts.inverse_rows
                } else {
                    &self.counts.forward_rows
                },
                chunk.len(),
            )?;
            if inverse && reports.iter().any(|r| r.exhausted != 0) {
                return Err(Error::ResourceLimit(
                    "planning arithmetic storage exhausted".into(),
                ));
            }
            if status.contains(&3) {
                let reason = reasons[status.iter().position(|&s| s == 3).unwrap()];
                return Err(Error::Unsupported(format!("geolocation planning coordinate is numerically unestablished (reason {reason})")));
            }
            for (i, point) in chunk.iter_mut().enumerate() {
                *point = [x[i], y[i]];
                valid.push(status[i] == 0)?;
            }
        }
        Ok(valid)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec_test_support::TestStream;
    use crate::cuda::test_runtime::{DeviceBuffer, PrimaryContext};
    use crate::geolocation::{
        CoordinateType, CoordinateView, Coordinates, GeolocationGrid, Registration,
        RegistrationConvention,
    };
    use crate::memory::Residency;
    use crate::Crs;
    use serde_json::Value;

    fn number(value: &Value) -> f64 {
        let text = value.as_str().unwrap();
        let mut bytes = [0; 8];
        for (i, byte) in bytes.iter_mut().enumerate() {
            *byte = u8::from_str_radix(&text[2 * i..2 * i + 2], 16).unwrap();
        }
        f64::from_le_bytes(bytes)
    }

    struct Field {
        storage: Vec<u64>,
        device: Option<DeviceBuffer>,
        width: usize,
        height: usize,
        row: usize,
        column: usize,
        dtype: CoordinateType,
    }

    impl Field {
        fn new(case: &Value, axis: usize, device: bool, stream: usize) -> Self {
            let rows = case[if axis == 0 { "x" } else { "y" }].as_array().unwrap();
            let width = rows[0].as_array().unwrap().len();
            let height = rows.len();
            let dtype = if case["coordinate_types"][axis] == "float32" {
                CoordinateType::F32
            } else {
                CoordinateType::F64
            };
            let item = dtype.size();
            let column = if case["strided"] == true {
                3 * item
            } else {
                item
            };
            let row = width * column + 5 * item;
            let mut storage = vec![0x3ff000003f800000_u64; (row * height).div_ceil(8)];
            let bytes = unsafe {
                std::slice::from_raw_parts_mut(storage.as_mut_ptr().cast::<u8>(), storage.len() * 8)
            };
            for (j, values) in rows.iter().enumerate() {
                for (i, v) in values.as_array().unwrap().iter().enumerate() {
                    let at = j * row + i * column;
                    if dtype == CoordinateType::F32 {
                        bytes[at..at + item].copy_from_slice(&(number(v) as f32).to_ne_bytes());
                    } else {
                        bytes[at..at + item].copy_from_slice(&number(v).to_ne_bytes());
                    }
                }
            }
            let device = device.then(|| {
                let buffer = DeviceBuffer::new(bytes.len());
                cuda::cuda_copy_async(
                    buffer.pointer,
                    bytes.as_ptr().cast(),
                    bytes.len(),
                    1,
                    stream,
                    "upload independent planning field",
                )
                .unwrap();
                cuda::check(
                    unsafe { cuda::synchronize(stream as *mut c_void) },
                    "complete independent planning field",
                )
                .unwrap();
                buffer
            });
            Self {
                storage,
                device,
                width,
                height,
                row,
                column,
                dtype,
            }
        }

        fn view(&self) -> CoordinateView<'_> {
            unsafe {
                CoordinateView::from_raw(
                    self.device
                        .as_ref()
                        .map_or(self.storage.as_ptr().cast(), |p| p.pointer.cast()),
                    self.storage.len() * 8,
                    self.width,
                    self.height,
                    self.row,
                    self.column,
                    self.dtype,
                    if self.device.is_some() {
                        Residency::CudaDevice
                    } else {
                        Residency::Host
                    },
                )
                .unwrap()
            }
        }
    }

    #[test]
    #[ignore = "requires CUDA; independent registered forward geometry and metadata"]
    fn reference_forward_fields_and_failed_extents() {
        qualify(false, false);
    }

    #[test]
    #[ignore = "requires CUDA; independent registered planning inverse and finite seed domain"]
    fn reference_inverse_fields_and_reconstruction() {
        qualify(true, false);
    }

    #[test]
    #[ignore = "requires CUDA; planning storage, reduction and coordinate certificates"]
    fn bounded_workspace_metadata_and_completion() {
        qualify(true, true);
    }

    mod producer {
        include!("planning_producer_tests.rs");
    }

    struct PhaseTiming<'a> {
        enabled: bool,
        case: &'a Value,
        residency: usize,
        inverse: bool,
        memory: bool,
    }

    impl PhaseTiming<'_> {
        fn run<T>(&self, phase: &str, action: impl FnOnce() -> T) -> T {
            let start = self.enabled.then(std::time::Instant::now);
            let result = action();
            if let Some(start) = start {
                eprintln!(
                    "Geolocation planning phase: {}",
                    serde_json::json!({"case": self.case["name"], "residency": self.residency,
                        "inverse": self.inverse, "memory": self.memory,
                        "phase": phase, "seconds": start.elapsed().as_secs_f64()})
                );
            }
            result
        }
    }

    fn qualify(inverse: bool, memory: bool) {
        const WORKSPACE_BUDGET_BYTES: usize = 1 << 30;
        let timing = std::env::var_os("CUGEO_RASTER_GEOLOCATION_PHASE_TIMING")
            .map(|value| {
                assert_eq!(value, "1", "phase timing must be absent or 1");
                true
            })
            .unwrap_or(false);
        let context = PrimaryContext::retain(0);
        let stream = TestStream::non_blocking();
        let cases: Value = serde_json::from_str(include_str!(
            "../../tests/data/geolocation_planning/cases.json"
        ))
        .unwrap();
        let cases = cases.as_array().unwrap();
        let (begin, end) = std::env::var("CUGEO_RASTER_GEOLOCATION_CASE_RANGE")
            .map(|value| {
                let (begin, end) = value.split_once(':').unwrap();
                (
                    begin.parse::<usize>().unwrap(),
                    end.parse::<usize>().unwrap(),
                )
            })
            .unwrap_or((0, cases.len()));
        assert!(
            begin < end && end <= cases.len(),
            "invalid planning case range"
        );
        let mut compared = 0;
        let mut declined = 0;
        let mut inverse_components = 0;
        let mut inverse_flags = 0;
        let mut defects = 0;
        let mut reconstructed = 0;
        let mut grids = 0;
        let mut failed_grids = 0;
        let mut exercised = 0;
        let selected: Vec<_> = cases[begin..end]
            .iter()
            .filter(|case| {
                !memory
                    || [
                        "full-pair",
                        "multi-block-center",
                        "multi-block-dense",
                        "nonaffine-center-signed",
                        "separable",
                    ]
                    .contains(&case["name"].as_str().unwrap())
            })
            .collect();
        assert!(!selected.is_empty());
        eprintln!(
            "Planning case selection: {}",
            serde_json::json!({"begin": begin, "end": end, "total": cases.len(),
                "inverse": inverse, "memory": memory,
                "names": selected.iter().map(|case| &case["name"]).collect::<Vec<_>>()})
        );
        let expected_population = selected.len() * 4;
        for case in selected {
            for residency in 0..4 {
                exercised += 1;
                let phases = PhaseTiming {
                    enabled: timing,
                    case,
                    residency,
                    inverse,
                    memory,
                };
                let (x, y, crs) = phases.run("field_setup", || {
                    (
                        Field::new(case, 0, residency & 1 != 0, stream.raw()),
                        Field::new(case, 1, residency & 2 != 0, stream.raw()),
                        Crs::from_epsg(case["crs"].as_u64().unwrap() as u32).unwrap(),
                    )
                });
                let coordinates = if case["separable"] == true {
                    Coordinates::SeparableAxes {
                        x: x.view(),
                        y: y.view(),
                    }
                } else {
                    Coordinates::Dense {
                        x: x.view(),
                        y: y.view(),
                    }
                };
                let registration = Registration::new(
                    std::array::from_fn(|k| case["offsets"][k].as_f64().unwrap()),
                    std::array::from_fn(|k| case["steps"][k].as_f64().unwrap()),
                    if case["center"] == true {
                        RegistrationConvention::PixelCenter
                    } else {
                        RegistrationConvention::PixelCorner
                    },
                )
                .unwrap();
                let geometry = GeolocationGrid::new(
                    coordinates,
                    case["source_shape"][1].as_u64().unwrap() as usize,
                    case["source_shape"][0].as_u64().unwrap() as usize,
                    &crs,
                    registration,
                    (!case["x_nodata"].is_null()).then(|| number(&case["x_nodata"])),
                )
                .unwrap();
                let result = phases.run("construction", || {
                    Planning::new(
                        geometry,
                        context.raw(),
                        WORKSPACE_BUDGET_BYTES,
                        stream.raw(),
                        &[],
                    )
                });
                if case["expected"]["created"] == false {
                    assert!(
                        matches!(result, Err(Error::Unsupported(_))),
                        "{}",
                        case["name"]
                    );
                    declined += 1;
                    continue;
                }
                let mut planning = result.unwrap();
                let mut points: Vec<[f64; 2]> = case["source_query_bits"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|p| [number(&p[0]), number(&p[1])])
                    .collect();
                let statuses = phases.run("forward", || planning.forward(&mut points));
                if case["expected"]["forward"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|r| {
                        r["ok"] == true
                            && r["xy"]
                                .as_array()
                                .unwrap()
                                .iter()
                                .any(|v| !number(v).is_finite())
                    })
                {
                    assert!(
                        matches!(statuses, Err(Error::Unsupported(_))),
                        "{}",
                        case["name"]
                    );
                    declined += 1;
                    continue;
                }
                let statuses = statuses.unwrap();
                for ((observed, status), expected) in points
                    .iter()
                    .zip(statuses)
                    .zip(case["expected"]["forward"].as_array().unwrap())
                {
                    let target = [number(&expected["xy"][0]), number(&expected["xy"][1])];
                    let usable = expected["ok"] == true && target.iter().all(|v| v.is_finite());
                    assert_eq!(status, usable, "{} residency{residency}", case["name"]);
                    if usable {
                        for k in 0..2 {
                            assert!(
                                (observed[k] - target[k]).abs() <= 1e-9,
                                "{} residency{residency}: {observed:?} != {target:?}",
                                case["name"]
                            );
                            compared += 1;
                        }
                    }
                }
                if inverse {
                    phases
                        .run("seed_preparation", || planning.prepare_inverse())
                        .unwrap();
                    let reference_defect = case["expected"]["inverse"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .any(|row| {
                            row["ok"] == true
                                && row["xy"]
                                    .as_array()
                                    .unwrap()
                                    .iter()
                                    .any(|v| !number(v).is_finite())
                        });
                    for fixed in [false, true] {
                        if fixed && case["analytic"] != true {
                            continue;
                        }
                        let mut queries: Vec<[f64; 2]> = if fixed {
                            case["ground_expected_bits"]
                                .as_array()
                                .unwrap()
                                .iter()
                                .map(|p| [number(&p[0]), number(&p[1])])
                                .collect()
                        } else {
                            case["expected"]["forward"]
                                .as_array()
                                .unwrap()
                                .iter()
                                .map(|p| [number(&p["xy"][0]), number(&p["xy"][1])])
                                .collect()
                        };
                        let observed = phases.run(
                            if fixed {
                                "inverse_fixed"
                            } else {
                                "inverse_reference_forward"
                            },
                            || planning.inverse(&mut queries),
                        );
                        if reference_defect {
                            assert!(
                                matches!(observed, Err(Error::Unsupported(_))),
                                "{}",
                                case["name"]
                            );
                            defects += 1;
                            continue;
                        }
                        let statuses = observed
                            .unwrap_or_else(|e| panic!("{} fixed{fixed}: {e}", case["name"]));
                        let expected =
                            &case["expected"][if fixed { "fixed_inverse" } else { "inverse" }];
                        assert!(!statuses.is_empty());
                        assert_eq!(statuses.len(), expected.as_array().unwrap().len());
                        for (row, ((point, valid), expected)) in queries
                            .iter()
                            .zip(statuses)
                            .zip(expected.as_array().unwrap())
                            .enumerate()
                        {
                            let target = [number(&expected["xy"][0]), number(&expected["xy"][1])];
                            assert_eq!(
                                valid,
                                expected["ok"] == true,
                                "{} fixed{fixed} residency{residency} row{row}: {point:?} != {target:?}",
                                case["name"]
                            );
                            inverse_flags += 1;
                            if valid {
                                for k in 0..2 {
                                    assert!(target[k].is_finite() && point[k].is_finite() && (point[k]-target[k]).abs()<1e-7,
                                    "{} fixed{fixed} residency{residency}: {point:?} != {target:?}",case["name"]);
                                    inverse_components += 1;
                                }
                            }
                        }
                    }
                    if case["name"] == "full-pair" {
                        let table = planning.seeds.take();
                        let mut query = [[500060., 50.]];
                        assert_eq!(
                            &phases
                                .run("reconstruction", || planning.inverse(&mut query))
                                .unwrap()[..],
                            &[true]
                        );
                        assert_eq!(query, [[3., 2.]]);
                        reconstructed += 1;
                        planning.seeds = table;
                        let minimum = Planning::minimum_workspace_bytes().unwrap();
                        assert!(matches!(
                            Planning::new(geometry, context.raw(), minimum - 1, stream.raw(), &[]),
                            Err(Error::ResourceLimit(_))
                        ));
                        let mut small = phases
                            .run("minimum_construction", || {
                                Planning::new(geometry, context.raw(), minimum, stream.raw(), &[])
                            })
                            .unwrap();
                        phases
                            .run("minimum_seed_preparation", || small.prepare_inverse())
                            .unwrap();
                        assert!(small.seeds.is_none());
                        let mut point = [[500060., 50.]];
                        assert_eq!(
                            &phases
                                .run("minimum_inverse", || small.inverse(&mut point))
                                .unwrap()[..],
                            &[true]
                        );
                        assert_eq!(point, [[3., 2.]]);
                        let facts = small.memory().unwrap();
                        assert_eq!(facts["workers"], 1);
                        assert_eq!(facts["query_capacity"], 1);
                        assert_eq!(facts["seed_bytes"], 0);
                        assert_eq!(
                            facts["allocated_bytes"].as_u64().unwrap()
                                - facts["retained_coordinate_bytes"].as_u64().unwrap(),
                            minimum as u64
                        );
                        assert!(facts["device_to_host_bytes"].as_u64().unwrap() > 0);
                        reconstructed += 1;
                    }
                    let expected = &case["expected"]["suggestion"];
                    let target_crs = Crs::from_epsg(
                        case["target_crs"]
                            .as_u64()
                            .unwrap_or(case["crs"].as_u64().unwrap())
                            as u32,
                    )
                    .unwrap();
                    let grid = phases.run("suggested_output", || {
                        planning.suggested_output(
                            &target_crs.definition().unwrap(),
                            crate::raster_grid::GridOverride::None,
                        )
                    });
                    if case["expected"]["inverse"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .any(|r| {
                            r["ok"] == true
                                && r["xy"]
                                    .as_array()
                                    .unwrap()
                                    .iter()
                                    .any(|v| !number(v).is_finite())
                        })
                    {
                        assert!(
                            matches!(grid, Err(Error::Unsupported(_))),
                            "{}",
                            case["name"]
                        );
                    } else if expected["usable"] != true {
                        assert!(
                            matches!(grid, Err(Error::Unsupported(_))),
                            "{}",
                            case["name"]
                        );
                        failed_grids += 1;
                    } else {
                        let grid = grid.unwrap_or_else(|e| panic!("suggest {}: {e}", case["name"]));
                        assert_eq!(
                            [grid.width, grid.height],
                            [
                                expected["width"].as_u64().unwrap() as usize,
                                expected["height"].as_u64().unwrap() as usize
                            ],
                            "{}",
                            case["name"]
                        );
                        for k in 0..6 {
                            assert!(
                                (grid.transform[k] - number(&expected["transform"][k])).abs()
                                    < 1e-9 + 1e-12 * number(&expected["transform"][k]).abs(),
                                "{}: {:?}",
                                case["name"],
                                grid
                            );
                        }
                        let facts = planning.memory().unwrap();
                        assert!(facts["host_coordinate_calls"].as_u64().unwrap() > 0);
                        assert!(facts["host_coordinate_rows"].as_u64().unwrap() > 0);
                        assert!(
                            facts["allocated_bytes"].as_u64().unwrap()
                                - facts["retained_coordinate_bytes"].as_u64().unwrap()
                                <= WORKSPACE_BUDGET_BYTES as u64
                        );
                        assert!(facts["seed_kernel"]["local_bytes_per_thread"]
                            .as_u64()
                            .is_some());
                        grids += 1;
                    }
                }
                drop(points);
                phases.run("close", || drop(planning));
            }
        }
        assert!(compared > 0);
        assert_eq!(exercised, expected_population);
        if memory {
            assert_eq!(declined, 0);
        } else if begin == 0 && end == cases.len() {
            assert!(declined > 0);
        }
        if inverse {
            assert!(inverse_components > 0 && inverse_flags > 0 && grids > 0);
            if begin == 0 && end == cases.len() {
                assert!(reconstructed > 0);
                if !memory {
                    assert!(defects > 0 && failed_grids > 0);
                }
            }
        }
        println!("Independent CUDA planning forward components {compared}, failed planning cases {declined}, inverse components {inverse_components}, inverse flags {inverse_flags}, reference defects {defects}, reconstructed queries {reconstructed}, suggested grids {grids}, failed grids {failed_grids}");
    }
}
