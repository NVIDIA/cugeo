// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::RpcTransformer;
use crate::cuda::{self, CudaEvent, PinnedPoolBacking, StreamBinding};
use crate::cugeo_proj::coordinates::{CoordinateExecution, CoordinateStage};
use crate::memory_resource::GrowingPool;
use crate::ortho_vertical::VerticalStage;
use crate::{Error, MemoryResource, Result};
use std::ffi::{c_int, c_void};
use std::sync::Arc;

#[repr(C)]
#[derive(Clone, Copy)]
struct Params {
    x: *const f64,
    y: *const f64,
    z: *const f64,
    out_x: *mut f64,
    out_y: *mut f64,
    status: *mut u8,
    dem_x: *mut f64,
    dem_y: *mut f64,
    heights: *mut f64,
    coordinate_status: *mut u8,
    nodes: *const f64,
    count: usize,
    width: usize,
    height: usize,
    inverse: [f64; 6],
    rpc: [f64; 92],
    correction: [f64; 6],
    height_offset: f64,
    height_scale: f64,
    nodata: f64,
    missing: f64,
    flags: u32,
    interpolation: u32,
    nodes_aux: *const f64,
    node_windows: [usize; 8],
}
include!("rpc_dem_cuda.rs");
extern "C" {
    fn cugeo_raster_rpc_cuda_launch_impl(params: *const Params, stage: u32, stream: usize)
        -> c_int;
    fn cugeo_raster_rpc_dem_bounds_impl(
        params: *const Params,
        scratch: *mut c_void,
        bytes: *mut usize,
        result: *mut c_void,
        stream: usize,
    ) -> c_int;
}

struct Admission(Option<Arc<cuda::OneInFlight>>);
impl Drop for Admission {
    fn drop(&mut self) {
        if let Some(gate) = &self.0 {
            gate.release();
        }
    }
}

struct Storage {
    context: usize,
    resource: MemoryResource,
    pointer: *mut c_void,
    bytes: usize,
    retirement: Arc<StreamBinding>,
}
impl Storage {
    fn retire(&mut self) -> Result<()> {
        if !self.pointer.is_null() {
            unsafe {
                self.resource
                    .retire(self.pointer, self.bytes, 256, self.retirement.raw())?;
            }
            self.pointer = std::ptr::null_mut();
        }
        Ok(())
    }
}
impl Drop for Storage {
    fn drop(&mut self) {
        let Ok(guard) = cuda::activate_context(self.context) else {
            std::process::abort();
        };
        if self.retire().is_err() || guard.restore().is_err() {
            std::process::abort();
        }
    }
}

/// Retains native RPC/DEM resources through device completion. Query/wait
/// require the captured context; close/drop activate and restore it.
pub struct RpcCudaExecution {
    event: CudaEvent,
    coordinates: Option<CoordinateStage>,
    vertical: Option<VerticalStage>,
    coordinate_execution: Option<CoordinateExecution>,
    vertical_execution: Option<CoordinateExecution>,
    staging: Option<PinnedPoolBacking>,
    storage: Storage,
    binding: Arc<StreamBinding>,
    gate: Arc<cuda::OneInFlight>,
    released: bool,
    _owner: Arc<RpcTransformer>,
    pub(crate) memory: crate::mapped_file::WorkingMemory,
    host_memory: crate::mapped_file::WorkingMemory,
    pub(crate) composed_peak_bytes: usize,
    pub(crate) base_owned_bytes: usize,
    pub(crate) h2d_bytes: usize,
    pub(crate) d2h_bytes: usize,
    pub(crate) waits: usize,
}
impl RpcCudaExecution {
    pub(crate) fn close_wait_count(&self) -> usize {
        if self.released {
            return 0;
        }
        4 + 2 * usize::from(
            self.coordinate_execution
                .as_ref()
                .is_some_and(CoordinateExecution::pending),
        ) + 2 * usize::from(
            self.vertical_execution
                .as_ref()
                .is_some_and(CoordinateExecution::pending),
        )
    }
    pub fn query(&mut self) -> Result<bool> {
        self.event.query("query RPC point completion")
    }
    pub fn wait(&mut self) -> Result<()> {
        self.event.wait("wait for RPC point completion")?;
        self.waits += 1;
        if let Some(execution) = &mut self.coordinate_execution {
            self.waits += 2 * usize::from(execution.pending());
            execution.finish(true)?;
        }
        if let Some(execution) = &mut self.vertical_execution {
            self.waits += 2 * usize::from(execution.pending());
            execution.finish(true)?;
        }
        Ok(())
    }
    pub fn close(&mut self) -> Result<()> {
        if self.released {
            return Ok(());
        }
        let guard = cuda::activate_context(self.event.context())?;
        self.wait()?;
        self.event
            .close_current("wait RPC points", "close RPC point event")?;
        self.waits += 2;
        self.coordinates.take();
        self.vertical.take();
        self.staging.take();
        self.storage.retire()?;
        self.waits += 1;
        self.gate.release();
        self.released = true;
        guard.restore()
    }
}
impl Drop for RpcCudaExecution {
    fn drop(&mut self) {
        if self.close().is_err() {
            std::process::abort();
        }
    }
}

impl RpcTransformer {
    /// Enqueue contiguous device Float64 ground points into caller-owned outputs.
    ///
    /// # Safety
    /// All buffers have count elements and live in the current context. Outputs
    /// and status are disjoint from all other buffers and writable; their owners,
    /// input owners and the context outlive the returned execution. Input arrays
    /// may alias. Completion, close or drop drains work before resource release.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn enqueue_cuda(
        self: &Arc<Self>,
        count: usize,
        x: *const f64,
        y: *const f64,
        z: *const f64,
        out_x: *mut f64,
        out_y: *mut f64,
        status: *mut u8,
        stream: usize,
        budget: usize,
    ) -> Result<RpcCudaExecution> {
        self.enqueue_cuda_resource(
            count,
            x,
            y,
            z,
            out_x,
            out_y,
            status,
            stream,
            budget,
            None,
            &mut Default::default(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn enqueue_cuda_resource(
        self: &Arc<Self>,
        count: usize,
        x: *const f64,
        y: *const f64,
        z: *const f64,
        out_x: *mut f64,
        out_y: *mut f64,
        status: *mut u8,
        stream: usize,
        budget: usize,
        shared: Option<&MemoryResource>,
        work: &mut crate::mapped_file::GeometryWork,
    ) -> Result<RpcCudaExecution> {
        let bounded_dem = self
            .dem
            .as_ref()
            .is_some_and(|dem| dem.snapshot().is_none());
        let context = cuda::current_context()?;
        self.gate
            .try_acquire("RPC transformer already has in-flight CUDA points")
            .map_err(|_| Error::WouldBlock)?;
        let mut admission = Admission(Some(self.gate.clone()));
        let bytes = count
            .checked_mul(8)
            .filter(|n| *n <= isize::MAX as usize)
            .ok_or_else(|| Error::Buffer("RPC point bytes overflow".into()))?;
        let mut retained = std::collections::BTreeMap::new();
        let mut device = 0;
        for (pointer, extent) in [
            (x as usize, bytes),
            (y as usize, bytes),
            (z as usize, bytes),
            (out_x as usize, bytes),
            (out_y as usize, bytes),
            (status as usize, count),
        ] {
            if extent == 0 {
                continue;
            }
            if extent == bytes && pointer % 8 != 0 {
                return Err(Error::Buffer("unaligned RPC device coordinate".into()));
            }
            cuda::require_device_span(context, pointer, extent)?;
            let facts = cuda::device_allocation_facts(context, pointer)?;
            retained.insert(facts.base, facts.bytes);
            device = facts.device;
        }
        let external = retained
            .values()
            .try_fold(0usize, |sum, n| sum.checked_add(*n))
            .ok_or_else(|| Error::ResourceLimit("RPC retained buffers overflow".into()))?;
        let resident_nodes = if bounded_dem {
            0
        } else {
            self.dem
                .as_ref()
                .and_then(|dem| dem.snapshot())
                .map_or(Some(0), |nodes| nodes.nodes.len().checked_mul(8))
                .ok_or_else(|| Error::ResourceLimit("RPC DEM bytes overflow".into()))?
        };
        let retained_nodes = self
            .dem
            .as_ref()
            .and_then(|dem| dem.snapshot())
            .map_or(0, |nodes| nodes.nodes.capacity() * 8);
        let arrays_bytes = bytes
            .checked_mul(3)
            .and_then(|n| n.checked_add(count))
            .and_then(|n| n.checked_add(7))
            .map(|n| n & !7)
            .ok_or_else(|| Error::ResourceLimit("RPC CUDA scratch overflows".into()))?
            .max(8);
        let mut bounds_bytes = 0;
        if self.dem.is_some() && bounded_dem {
            let mut query: Params = std::mem::zeroed();
            query.count = count;
            cuda::check(
                cugeo_raster_rpc_dem_bounds_impl(
                    &query,
                    std::ptr::null_mut(),
                    &mut bounds_bytes,
                    std::ptr::null_mut(),
                    stream,
                ),
                "query RPC DEM reduction storage",
            )?;
        }
        let bounds_offset = arrays_bytes
            .checked_add(255)
            .map(|n| n & !255)
            .ok_or_else(|| Error::ResourceLimit("RPC CUDA alignment overflows".into()))?;
        let scratch = if self.dem.is_some() && bounded_dem {
            bounds_offset
                .checked_add(256)
                .and_then(|n| n.checked_add(bounds_bytes))
                .ok_or_else(|| Error::ResourceLimit("RPC DEM reduction storage overflows".into()))?
        } else {
            arrays_bytes
                .checked_add(resident_nodes)
                .ok_or_else(|| Error::ResourceLimit("RPC resident storage overflows".into()))?
        };
        let records = if self.dem.is_some() && bounded_dem {
            2
        } else {
            1
        };
        let control = if shared.is_some() {
            0
        } else {
            MemoryResource::control_bytes(records)?
        };
        let staging_control = if resident_nodes != 0 {
            MemoryResource::control_bytes(1)?
        } else {
            0
        };
        let retirement_control =
            std::mem::size_of::<StreamBinding>() + std::mem::size_of::<Option<GrowingPool>>();
        let mut total = external
            .checked_add(scratch)
            .and_then(|n| n.checked_add(control))
            .and_then(|n| n.checked_add(resident_nodes))
            .and_then(|n| n.checked_add(retained_nodes))
            .and_then(|n| n.checked_add(std::mem::size_of::<Option<PinnedPoolBacking>>()))
            .and_then(|n| n.checked_add(staging_control))
            .and_then(|n| n.checked_add(retirement_control))
            .ok_or_else(|| Error::ResourceLimit("RPC CUDA budget overflow".into()))?;
        if total > budget {
            return Err(Error::ResourceLimit(format!(
                "RPC CUDA requires {total} bytes, budget {budget}"
            )));
        }
        let mut host_memory = crate::mapped_file::WorkingMemory::default();
        let staging = if resident_nodes != 0 {
            let dem = self.dem.as_ref().expect("resident DEM source");
            let nodes = dem.snapshot().expect("immutable point DEM nodes");
            let pinned_peak = resident_nodes
                .checked_add(retained_nodes)
                .and_then(|n| n.checked_add(std::mem::size_of::<Option<PinnedPoolBacking>>()))
                .and_then(|n| n.checked_add(staging_control))
                .ok_or_else(|| Error::ResourceLimit("RPC pinned staging overflows".into()))?;
            let peak = pinned_peak;
            if peak > budget - external {
                return Err(Error::ResourceLimit(
                    "RPC host staging exceeds budget".into(),
                ));
            }
            let backing = PinnedPoolBacking::new(context, device, resident_nodes)?;
            std::ptr::copy_nonoverlapping(
                nodes.nodes.as_ptr().cast::<u8>(),
                backing.as_ptr().cast::<u8>(),
                resident_nodes,
            );
            host_memory.record(peak, 1, resident_nodes)?;
            Some(backing)
        } else {
            None
        };
        let binding = StreamBinding::new(context, stream)?;
        let retirement = Arc::new(StreamBinding::new(context, 0)?);
        let mut pool = if shared.is_none() {
            Some(GrowingPool::new(
                context,
                device,
                retirement.raw(),
                budget
                    - external
                    - resident_nodes
                    - retained_nodes
                    - staging_control
                    - std::mem::size_of::<Option<PinnedPoolBacking>>()
                    - retirement_control,
                records,
            )?)
        } else {
            None
        };
        let (storage, coordinates, vertical) = loop {
            let resource = match &pool {
                Some(pool) => pool.resource()?,
                None => shared.expect("borrowed RPC resource"),
            };
            let attempt = (|| {
                let pointer = resource.allocate(scratch, 256, retirement.raw())?;
                let storage = Storage {
                    context,
                    resource: resource.clone(),
                    pointer,
                    bytes: scratch,
                    retirement: retirement.clone(),
                };
                let coordinates = self
                    .dem
                    .as_ref()
                    .map(|dem| {
                        CoordinateStage::between_resource(
                            "EPSG:4326",
                            &dem.horizontal_crs,
                            context,
                            count.max(1),
                            resource,
                            retirement.raw(),
                        )
                    })
                    .transpose()?
                    .flatten();
                let vertical = self
                    .dem
                    .as_ref()
                    .and_then(|dem| dem.vertical.as_ref())
                    .map(|route| {
                        route.prepare_cuda_resource(
                            context,
                            count.max(1),
                            Some((resource, retirement.raw())),
                        )
                    })
                    .transpose()?;
                Ok((storage, coordinates, vertical))
            })();
            match attempt {
                Ok(stages) => break stages,
                Err(error) => {
                    if let Some(pool) = &mut pool {
                        if pool.grow_tracking()? {
                            continue;
                        }
                    }
                    return Err(error);
                }
            }
        };
        let control = if let Some(pool) = &pool {
            let grown = pool.control_bytes()?;
            total = total - control + grown;
            grown
        } else {
            control
        };
        storage
            .resource
            .order_allocation(storage.pointer, binding.raw())?;
        let event = CudaEvent::create(context, "create RPC point event")?;
        let mut coordinate_memory = crate::mapped_file::WorkingMemory::default();
        let (mut preparation_h2d, mut preparation_waits) = (0, 0);
        if let Some(stage) = &vertical {
            let memory = stage.requested_memory()?;
            coordinate_memory.record(0, memory.allocations, memory.allocated_bytes)?;
            let (h2d, waits) = stage.preparation_counters()?;
            preparation_h2d += h2d;
            preparation_waits += waits;
        }
        if let Some(stage) = &coordinates {
            let memory = stage.requested_memory()?;
            coordinate_memory.record(0, memory.allocations, memory.allocated_bytes)?;
            let (h2d, waits) = stage.preparation_counters()?;
            preparation_h2d += h2d;
            preparation_waits += waits;
        }
        let extra = coordinate_memory.allocated_bytes;
        if shared.is_none() && total.checked_add(extra).is_none_or(|n| n > budget) {
            return Err(Error::ResourceLimit(
                "RPC coordinate resources exceed budget".into(),
            ));
        }
        let mut execution = RpcCudaExecution {
            event,
            coordinates,
            vertical,
            coordinate_execution: None,
            vertical_execution: None,
            staging,
            storage,
            binding: Arc::new(binding),
            gate: self.gate.clone(),
            released: false,
            _owner: self.clone(),
            memory: crate::mapped_file::WorkingMemory {
                temporary_bytes: 0,
                peak: scratch + control + extra + retirement_control,
                allocations: 1 + coordinate_memory.allocations,
                allocated_bytes: scratch + extra,
            },
            host_memory,
            composed_peak_bytes: 0,
            base_owned_bytes: scratch + control + extra + retirement_control,
            h2d_bytes: preparation_h2d,
            d2h_bytes: 0,
            waits: preparation_waits,
        };
        admission.0 = None;
        execution.composed_peak_bytes = if shared.is_some() {
            execution.storage.resource.info()?.peak_bytes as usize
        } else {
            total + extra
        };
        let base = execution.storage.pointer.cast::<u8>();
        let mut params = Params {
            x,
            y,
            z,
            out_x,
            out_y,
            status,
            dem_x: base.cast(),
            dem_y: base.add(bytes).cast(),
            heights: base.add(bytes * 2).cast(),
            coordinate_status: base.add(bytes * 3),
            nodes: if resident_nodes == 0 {
                std::ptr::null()
            } else {
                base.add(arrays_bytes).cast()
            },
            count,
            width: 0,
            height: 0,
            inverse: [0.; 6],
            rpc: *self.model.geotiff_tag(),
            correction: *self.correction.parameters(),
            height_offset: self.height,
            height_scale: self.height_scale,
            nodata: 0.,
            missing: 0.,
            flags: 0,
            interpolation: 0,
            nodes_aux: std::ptr::null(),
            node_windows: [0; 8],
        };
        let ordering = execution.binding.clone();
        let submission = ordering.submission()?;
        let stream = execution.binding.raw();
        let result = (|| {
            let launch = |stage| {
                cuda::check(
                    cugeo_raster_rpc_cuda_launch_impl(&params, stage, stream),
                    "enqueue RPC point stage",
                )
            };
            launch(0)?;
            if let Some(dem) = &self.dem {
                if let Some(staging) = &execution.staging {
                    cuda::cuda_copy_async(
                        params.nodes as *mut c_void,
                        staging.as_ptr(),
                        resident_nodes,
                        1,
                        stream,
                        "upload RPC DEM nodes",
                    )?;
                    execution.h2d_bytes += resident_nodes;
                }
                if let Some(stage) = &execution.coordinates {
                    execution.coordinate_execution = Some(stage.enqueue(
                        params.dem_x,
                        params.dem_y,
                        bytes,
                        params.coordinate_status,
                        count,
                        stream,
                        "project RPC DEM coordinates",
                    )?);
                }
                params.width = dem.width;
                params.height = dem.height;
                params.inverse = dem.inverse;
                params.nodata = dem.nodata.unwrap_or(0.);
                params.missing = dem.missing.unwrap_or(0.);
                let wrap = dem.horizontal.is_none()
                    && (dem.transform[0] + 180.).abs() < 0.1
                    && (dem.transform[0] + dem.width as f64 * dem.transform[1] - 180.).abs() < 0.1;
                params.flags = u32::from(dem.nodata.is_some())
                    | (u32::from(dem.missing.is_some()) << 1)
                    | (u32::from(wrap) << 2);
                params.interpolation = dem.interpolation as u32;
                let base_bytes = if shared.is_some() {
                    execution.storage.resource.info()?.current_bytes as usize
                } else {
                    total + extra
                };
                if bounded_dem {
                    execution.sample_dem(
                        &mut params,
                        bounds_offset,
                        bounds_bytes,
                        base_bytes,
                        budget,
                    )?;
                } else {
                    params.node_windows = [0, 0, dem.width, dem.height, 0, 0, 0, 0];
                    cuda::check(
                        cugeo_raster_rpc_cuda_launch_impl(&params, 1, stream),
                        "sample RPC DEM",
                    )?;
                }
                if let Some(stage) = &execution.vertical {
                    let (handle, result) = stage.enqueue(
                        params.dem_x,
                        params.dem_y,
                        params.heights,
                        params.coordinate_status,
                        count,
                        stream,
                    );
                    if !handle.is_null() {
                        execution.vertical_execution =
                            Some(CoordinateExecution::adopt_route(handle, context));
                    }
                    result?;
                }
            }
            cuda::check(
                cugeo_raster_rpc_cuda_launch_impl(&params, 2, stream),
                "evaluate RPC points",
            )?;
            execution
                .event
                .record(stream, "record RPC point completion")
        })();
        let result = result.and(submission.finish());
        if let Err(error) = result {
            if cuda::check(
                cuda::synchronize(stream as *mut c_void),
                "drain failed RPC point enqueue",
            )
            .is_err()
            {
                std::process::abort();
            }
            execution.waits += 1;
            execution.close()?;
            work.host_memory.record(
                execution.host_memory.peak,
                execution.host_memory.allocations,
                execution.host_memory.allocated_bytes,
            )?;
            work.host_to_device_bytes += execution.h2d_bytes;
            work.device_to_host_bytes += execution.d2h_bytes;
            work.waits += execution.waits;
            return Err(error);
        }
        work.host_memory.record(
            execution.host_memory.peak,
            execution.host_memory.allocations,
            execution.host_memory.allocated_bytes,
        )?;
        work.host_to_device_bytes += execution.h2d_bytes;
        work.device_to_host_bytes += execution.d2h_bytes;
        work.waits += execution.waits;
        Ok(execution)
    }
}
