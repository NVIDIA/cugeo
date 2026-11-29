// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::cuda::{self, CudaEvent, StreamBinding};
use crate::memory::Residency;
use crate::proj_abi as proj;
use crate::{
    Error, MemoryResource, MemoryResourceKind, MemoryResourceOptions, Result,
    RpcUncertaintyOptions, SensorModelHandle,
};
use std::ffi::{c_int, c_void};
use std::ptr;

#[repr(C)]
struct Params {
    points: *const f64,
    noise: *const f64,
    known: *const u8,
    values: *mut f64,
    statuses: *mut u32,
    coordinates: *mut f64,
    coordinate_status: *mut u8,
    count: usize,
    rpc: [f64; 92],
    correction: [f64; 6],
    basis: [f64; 9],
    step: f64,
    footprint: [f64; 4],
    has_footprint: u32,
}
extern "C" {
    fn cugeo_raster_uncertainty_cuda_impl(
        params: *const Params,
        stage: u32,
        stream: usize,
    ) -> c_int;
}

/// Native completion owns coordinate preparation, device scratch and the sensor.
/// Query/wait require the submitting context current. Close/drop activate and
/// restore it, drain this operation, and release storage only after completion.
pub struct RpcUncertaintyExecution {
    event: CudaEvent,
    resource: MemoryResource,
    binding: StreamBinding,
    storage: *mut c_void,
    bytes: usize,
    prepared: *mut c_void,
    workspace: *mut c_void,
    coordinate_execution: *mut c_void,
    _sensor: SensorModelHandle,
    closed: bool,
}
impl RpcUncertaintyExecution {
    pub fn query(&self) -> Result<bool> {
        if self.closed {
            Ok(true)
        } else {
            self.event.query("query RPC uncertainty")
        }
    }
    pub fn wait(&self) -> Result<()> {
        self.event.wait_readonly("wait RPC uncertainty")
    }
    pub fn close(&mut self) -> Result<()> {
        if self.closed {
            return Ok(());
        }
        let guard = cuda::activate_context(self.event.context())?;
        self.event
            .close_current("drain RPC uncertainty", "close RPC uncertainty completion")?;
        unsafe {
            if !self.coordinate_execution.is_null() {
                proj::cugeo_proj_geocentric_execution_release_v1(self.coordinate_execution);
                self.coordinate_execution = ptr::null_mut();
            }
            if !self.workspace.is_null() {
                proj::cugeo_proj_geocentric_workspace_release_v1(self.workspace);
                self.workspace = ptr::null_mut();
            }
            if !self.prepared.is_null() {
                proj::cugeo_proj_geocentric_prepared_release_v1(self.prepared);
                self.prepared = ptr::null_mut();
            }
            if !self.storage.is_null() {
                self.resource
                    .free(self.storage, self.bytes, 256, self.binding.raw())?;
                self.storage = ptr::null_mut();
            }
        }
        self.closed = true;
        guard.restore()
    }
}
impl Drop for RpcUncertaintyExecution {
    fn drop(&mut self) {
        if self.close().is_err() {
            std::process::abort();
        }
    }
}

impl SensorModelHandle {
    /// Enqueue packed device XYZ/count*3, covariance/count*41, known/count,
    /// values/count*37 and statuses/count*3 on the caller stream.
    /// Budget covers retained caller backings, native resource control and
    /// device payload; driver/runtime-private allocations are not measured.
    ///
    /// # Safety
    /// All pointers address the stated extents in the current context; writable
    /// buffers are disjoint from every input and output. Inputs, outputs, stream
    /// and context remain live through close/drop. Input buffers may alias.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn enqueue_uncertainty_cuda(
        &self,
        options: &RpcUncertaintyOptions,
        count: usize,
        points: *const f64,
        noise: *const f64,
        known: *const u8,
        values: *mut f64,
        statuses: *mut u32,
        stream: usize,
        budget: usize,
    ) -> Result<RpcUncertaintyExecution> {
        let context = cuda::current_context()?;
        let row_bytes = count
            .checked_mul(7)
            .and_then(|n| n.checked_mul(8))
            .filter(|n| *n <= isize::MAX as usize)
            .ok_or_else(|| {
                Error::ResourceLimit("RPC uncertainty stencil extent overflows".into())
            })?;
        let mut retained = std::collections::BTreeMap::new();
        let mut device = cuda::current_device()?;
        for (pointer, per_row, alignment) in [
            (points as usize, 24, 8),
            (noise as usize, 328, 8),
            (known as usize, 1, 1),
            (values as usize, 296, 8),
            (statuses as usize, 12, 4),
        ] {
            let bytes = count
                .checked_mul(per_row)
                .filter(|n| *n <= isize::MAX as usize)
                .ok_or_else(|| Error::Buffer("RPC uncertainty device extent overflows".into()))?;
            if bytes == 0 {
                continue;
            }
            if pointer % alignment != 0 {
                return Err(Error::Buffer(
                    "RPC uncertainty device array is unaligned".into(),
                ));
            }
            cuda::require_device_span(context, pointer, bytes)?;
            let facts = cuda::device_allocation_facts(context, pointer)?;
            retained.insert(facts.base, facts.bytes);
            device = facts.device;
        }
        let external = retained
            .values()
            .try_fold(0usize, |a, b| a.checked_add(*b))
            .ok_or_else(|| {
                Error::ResourceLimit("RPC uncertainty retained bytes overflow".into())
            })?;
        let bytes = row_bytes
            .checked_mul(6)
            .and_then(|n| n.checked_add(count.checked_mul(7)?))
            .ok_or_else(|| Error::ResourceLimit("RPC uncertainty device scratch overflows".into()))?
            .max(8);
        let control = MemoryResource::control_bytes(2)?
            .checked_add(std::mem::size_of::<RpcUncertaintyExecution>())
            .ok_or_else(|| Error::ResourceLimit("RPC uncertainty control bytes overflow".into()))?;
        let required = external
            .checked_add(bytes)
            .and_then(|n| n.checked_add(control))
            .ok_or_else(|| Error::ResourceLimit("RPC uncertainty budget overflows".into()))?;
        if budget < required {
            return Err(Error::ResourceLimit(format!(
                "RPC uncertainty needs {required} retained bytes; budget is {budget}"
            )));
        }
        let binding = StreamBinding::new(context, stream)?;
        let resource = MemoryResource::cuda_async_pool(MemoryResourceOptions::new(
            MemoryResourceKind::CudaAsyncPool,
            Residency::CudaDevice,
            context,
            device,
            256,
            budget - external - control,
            2,
        )?)?;
        let event = CudaEvent::create(context, "create RPC uncertainty completion")?;
        let mut execution = RpcUncertaintyExecution {
            event,
            binding,
            resource,
            storage: ptr::null_mut(),
            bytes,
            prepared: ptr::null_mut(),
            workspace: ptr::null_mut(),
            coordinate_execution: ptr::null_mut(),
            _sensor: self.clone(),
            closed: false,
        };
        execution.storage = execution
            .resource
            .allocate(bytes, 256, execution.binding.raw())?;
        let plan = crate::rpc_uncertainty::inverse_plan()?;
        let adapter = crate::cugeo_proj::ProjDeviceResource::new(
            &execution.resource,
            context,
            execution.binding.raw(),
            0,
            &mut crate::crs::preparation_info(),
            "bind RPC uncertainty coordinate resource",
        )?;
        let mut error = proj::error_record();
        proj::check(
            proj::cugeo_proj_geocentric_prepare_cuda(
                &plan,
                context,
                adapter.pointer(),
                &mut execution.prepared,
                &mut error,
            ),
            &error,
            "prepare RPC uncertainty device coordinates",
        )?;
        cuda::require_submission_postcondition_or_abort(!execution.prepared.is_null());
        proj::check(
            proj::cugeo_proj_geocentric_workspace_create_for_count_v1(
                execution.prepared,
                count * 7,
                &mut execution.workspace,
                &mut error,
            ),
            &error,
            "prepare RPC uncertainty coordinate workspace",
        )?;
        cuda::require_submission_postcondition_or_abort(!execution.workspace.is_null());
        let (model, correction) = self.rpc_parts();
        let footprint = model
            .explicit_footprint()
            .map(|f| [f.west(), f.south(), f.east(), f.north()]);
        let coordinates = execution.storage.cast::<f64>();
        let params = Params {
            points,
            noise,
            known,
            values,
            statuses,
            coordinates,
            coordinate_status: execution.storage.cast::<u8>().add(row_bytes * 6),
            count,
            rpc: *model.geotiff_tag(),
            correction: *correction.parameters(),
            basis: options.basis,
            step: options.step_metres,
            footprint: footprint.unwrap_or([0.; 4]),
            has_footprint: u32::from(footprint.is_some()),
        };
        let submission = execution.binding.submission()?;
        let actual_stream = execution.binding.raw();
        let result = (|| {
            cuda::check(
                cugeo_raster_uncertainty_cuda_impl(&params, 0, actual_stream),
                "prepare RPC uncertainty stencil",
            )?;
            if count != 0 {
                let input = [
                    coordinates,
                    coordinates.add(count * 7),
                    coordinates.add(count * 14),
                ];
                let output = [
                    coordinates.add(count * 21),
                    coordinates.add(count * 28),
                    coordinates.add(count * 35),
                ];
                let io = crate::rpc_uncertainty::coordinate_io(
                    input,
                    output,
                    params.coordinate_status,
                    count * 7,
                );
                let code = proj::cugeo_proj_geocentric_enqueue_v1(
                    execution.prepared,
                    execution.workspace,
                    &io,
                    actual_stream,
                    &mut execution.coordinate_execution,
                    &mut error,
                );
                proj::check(code, &error, "execute RPC uncertainty device coordinates")?;
                cuda::require_submission_postcondition_or_abort(
                    !execution.coordinate_execution.is_null(),
                );
            }
            cuda::check(
                cugeo_raster_uncertainty_cuda_impl(&params, 1, actual_stream),
                "evaluate RPC derivatives and uncertainty",
            )?;
            execution
                .event
                .record(actual_stream, "record RPC uncertainty completion")
        })();
        let result = result.and(submission.finish());
        if let Err(error) = result {
            if cuda::check(
                cuda::synchronize(actual_stream as *mut c_void),
                "drain failed RPC uncertainty submission",
            )
            .is_err()
            {
                std::process::abort();
            }
            execution.close()?;
            return Err(error);
        }
        Ok(execution)
    }
}
