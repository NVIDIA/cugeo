// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! In-place complete-CRS transforms of contiguous binary64 X/Y rows in CRS units, with
//! one u8 cugeo-proj status per row. A validated AlwaysXY identity returns no stage and leaves status
//! unwritten; the caller initializes bypassed status. Preparation, enqueue and
//! finish require the bound context current; work uses the caller's stream. The
//! caller retains the stage and buffers until execution completion. Finalizers
//! activate/restore the bound context; execution drop waits. Unproved completion,
//! context activation/restoration or cleanup aborts the process.

use super::coordinate_facts::{Facts, Preparation};
use crate::cuda;
use crate::proj_abi::{
    self, cugeo_proj_enqueue, cugeo_proj_execution_query, cugeo_proj_execution_release,
    cugeo_proj_execution_wait, cugeo_proj_plan_release, cugeo_proj_prepare_cuda,
    cugeo_proj_prepared_release, cugeo_proj_route_execution_query,
    cugeo_proj_route_execution_release, cugeo_proj_route_execution_wait,
    cugeo_proj_workspace_create_for_count, cugeo_proj_workspace_release, ProjBuffer, StatusBuffer,
    TransformIo,
};
use crate::{Error, Result};
use std::ffi::c_void;
use std::mem::size_of;
use std::ptr;

pub(crate) struct CoordinateStage {
    plan: *mut c_void,
    _plan_lease: Option<crate::MemoryAdmissionLease>,
    _preparation_lease: Option<crate::MemoryAdmissionLease>,
    _workspace_lease: Option<crate::MemoryAdmissionLease>,
    _resource_lease: Option<crate::MemoryAdmissionLease>,
    _resource_owner_lease: Option<crate::MemoryAdmissionLease>,
    construction_device_leases: [Option<crate::MemoryAdmissionLease>; 2],
    prepared: *mut c_void,
    workspace: *mut c_void,
    context: usize,
    route: bool,
    maximum_rows: usize,
}

pub(crate) struct CoordinateExecution {
    handle: *mut c_void,
    context: usize,
    route: bool,
}

impl CoordinateStage {
    pub(crate) fn between(
        source_crs: &str,
        target_crs: &str,
        context: usize,
        maximum_rows: usize,
    ) -> Result<Option<Self>> {
        let (plan, lease) = crate::crs::coordinate_plan(source_crs, target_crs)?;
        if plan.is_null() {
            return Ok(None);
        }
        let mut stage = Self::prepare(plan, ptr::null_mut(), true, context, maximum_rows)?;
        stage._plan_lease = lease;
        Ok(Some(stage))
    }

    pub(crate) fn between_resource(
        source_crs: &str,
        target_crs: &str,
        context: usize,
        maximum_rows: usize,
        resource: &crate::MemoryResource,
        stream: usize,
    ) -> Result<Option<Self>> {
        let (plan, lease) = crate::crs::coordinate_plan(source_crs, target_crs)?;
        if plan.is_null() {
            return Ok(None);
        }
        let mut stage = Self::prepare_resource(
            plan,
            ptr::null_mut(),
            true,
            context,
            maximum_rows,
            Some((resource, stream)),
        )?;
        stage._plan_lease = lease;
        Ok(Some(stage))
    }

    pub(crate) fn selected(
        projection: *mut c_void,
        resolution: *mut c_void,
        context: usize,
        maximum_rows: usize,
    ) -> Result<Self> {
        Self::prepare(projection, resolution, false, context, maximum_rows)
    }

    pub(crate) fn selected_resource(
        projection: *mut c_void,
        resolution: *mut c_void,
        context: usize,
        maximum_rows: usize,
        resource: &crate::MemoryResource,
        stream: usize,
    ) -> Result<Self> {
        Self::prepare_resource(
            projection,
            resolution,
            false,
            context,
            maximum_rows,
            Some((resource, stream)),
        )
    }

    fn prepare(
        projection: *mut c_void,
        resolution: *mut c_void,
        owns_plan: bool,
        context: usize,
        maximum_rows: usize,
    ) -> Result<Self> {
        Self::prepare_resource(
            projection,
            resolution,
            owns_plan,
            context,
            maximum_rows,
            None,
        )
    }

    fn prepare_resource(
        projection: *mut c_void,
        resolution: *mut c_void,
        owns_plan: bool,
        context: usize,
        maximum_rows: usize,
        resource: Option<(&crate::MemoryResource, usize)>,
    ) -> Result<Self> {
        let resource_memory = resource.map(|(resource, _)| resource);
        let resource_before = resource_memory
            .map(|r| r.info().map(|i| i.current_bytes as usize))
            .transpose()?
            .unwrap_or(0);
        let mut stage = Self {
            plan: if owns_plan {
                projection
            } else {
                ptr::null_mut()
            },
            _plan_lease: None,
            _preparation_lease: None,
            _workspace_lease: None,
            _resource_lease: None,
            _resource_owner_lease: None,
            construction_device_leases: [None, None],
            prepared: ptr::null_mut(),
            workspace: ptr::null_mut(),
            context,
            route: projection.is_null(),
            maximum_rows,
        };
        let mut error = proj_abi::error_record();
        let resource = resource
            .map(|(resource, stream)| {
                stage._resource_owner_lease =
                    crate::tiff::writer_session::writer_workspace(std::mem::size_of::<
                        crate::MemoryResource,
                    >())?;
                let (owner, lease) = crate::crs::prepare(
                    "bind coordinate memory resource",
                    |capacity, facts, operation| {
                        super::device_resource::ProjDeviceResource::new(
                            resource, context, stream, capacity, facts, operation,
                        )
                    },
                )?;
                stage._resource_lease = lease;
                Ok::<_, Error>(owner)
            })
            .transpose()?;
        let resource_pointer = resource
            .as_ref()
            .map_or(ptr::null_mut(), |owner| owner.pointer());
        let (_, lease) = crate::crs::prepare(
            "prepare selected CUDA coordinates",
            |capacity, facts, operation| {
                let code = unsafe {
                    if stage.route {
                        proj_abi::cugeo_proj_route_prepare_cuda(
                            resolution,
                            0,
                            context,
                            resource_pointer,
                            capacity,
                            0,
                            facts,
                            &mut stage.prepared,
                            &mut error,
                        )
                    } else {
                        cugeo_proj_prepare_cuda(
                            projection,
                            context,
                            resource_pointer,
                            capacity,
                            0,
                            facts,
                            &mut stage.prepared,
                            &mut error,
                        )
                    }
                };
                proj_abi::check(code, &error, operation)
            },
        )?;
        stage._preparation_lease = lease;
        let resource_prepared = resource_memory
            .map(|r| r.info().map(|i| i.current_bytes as usize))
            .transpose()?
            .unwrap_or(0);
        stage.construction_device_leases[0] = crate::tiff::writer_session::writer_workspace(
            resource_prepared.saturating_sub(resource_before),
        )?;
        cuda::require_submission_postcondition_or_abort(!stage.prepared.is_null());
        let (_, lease) = crate::crs::prepare(
            "create selected CUDA coordinate workspace",
            |capacity, facts, operation| {
                let code = unsafe {
                    if stage.route {
                        proj_abi::cugeo_proj_route_workspace_create(
                            stage.prepared,
                            maximum_rows,
                            capacity,
                            0,
                            facts,
                            &mut stage.workspace,
                            &mut error,
                        )
                    } else {
                        cugeo_proj_workspace_create_for_count(
                            stage.prepared,
                            maximum_rows,
                            capacity,
                            0,
                            facts,
                            &mut stage.workspace,
                            &mut error,
                        )
                    }
                };
                proj_abi::check(code, &error, operation)
            },
        )?;
        stage._workspace_lease = lease;
        let resource_workspace = resource_memory
            .map(|r| r.info().map(|i| i.current_bytes as usize))
            .transpose()?
            .unwrap_or(0);
        stage.construction_device_leases[1] = crate::tiff::writer_session::writer_workspace(
            resource_workspace.saturating_sub(resource_prepared),
        )?;
        cuda::require_submission_postcondition_or_abort(!stage.workspace.is_null());
        Ok(stage)
    }

    pub(crate) fn finish_preparation(&mut self) {
        self.construction_device_leases = [None, None];
    }

    pub(crate) fn memory(&self) -> Result<(usize, serde_json::Value)> {
        let (text, _, _lease) = self.explanation(usize::MAX)?;
        let preparation: serde_json::Value = serde_json::from_slice(&text[..text.len() - 1])
            .map_err(|e| Error::Internal(e.to_string()))?;
        let facts = <Facts as serde::Deserialize>::deserialize(&preparation).map_err(|e| {
            Error::Unsupported(format!(
                "missing capability: coordinate preparation facts: {e}"
            ))
        })?;
        Ok((self.workspace_bytes(&facts)?, preparation))
    }

    pub(crate) fn bounded_facts(&self, budget: usize) -> Result<Preparation> {
        let (text, host_working_bound, _lease) = self.explanation(budget)?;
        let facts: Facts = serde_json::from_slice(&text[..text.len() - 1]).map_err(|e| {
            Error::Unsupported(format!(
                "missing capability: coordinate preparation facts: {e}"
            ))
        })?;
        Ok(Preparation {
            workspace_bytes: self.workspace_bytes(&facts)?,
            facts,
            text_bytes: text.capacity(),
            host_working_bound,
        })
    }

    fn explanation(
        &self,
        budget: usize,
    ) -> Result<(Vec<u8>, usize, Option<crate::MemoryAdmissionLease>)> {
        let mut error = proj_abi::error_record();
        let explain = if self.route {
            proj_abi::cugeo_proj_route_explain
        } else {
            proj_abi::cugeo_proj_prepared_explain
        };
        let mut length = 0;
        proj_abi::check(
            unsafe { explain(self.prepared, ptr::null_mut(), 0, &mut length, &mut error) },
            &error,
            "size coordinate preparation facts",
        )?;
        // The text remains live during parsing. Escaped keys can use N bytes
        // of decoded scratch, whose Vec growth overlaps at most 3N requested
        // bytes on the pinned Rust toolchain; values are skipped by IgnoredAny.
        let bound = length
            .checked_mul(4)
            .and_then(|n| {
                n.checked_add(std::mem::size_of::<
                    serde_json::Deserializer<serde_json::de::SliceRead<'_>>,
                >())
            })
            .and_then(|n| n.checked_add(std::mem::size_of::<Facts>()))
            .filter(|&n| n <= budget)
            .ok_or_else(|| {
                Error::ResourceLimit("coordinate facts text/parser exceed capacity".into())
            })?;
        if length == 0 {
            return Err(Error::Unsupported(
                "missing capability: empty coordinate preparation facts".into(),
            ));
        }
        let lease = crate::tiff::writer_session::writer_workspace(bound)?;
        let mut text = Vec::new();
        text.try_reserve_exact(length)
            .map_err(|_| Error::ResourceLimit("coordinate facts text allocation".into()))?;
        text.resize(length, 0u8);
        let expected_length = length;
        proj_abi::check(
            unsafe {
                explain(
                    self.prepared,
                    text.as_mut_ptr().cast(),
                    length,
                    &mut length,
                    &mut error,
                )
            },
            &error,
            "query coordinate preparation facts",
        )?;
        if length != expected_length {
            return Err(Error::Unsupported(
                "missing capability: coordinate facts length changed".into(),
            ));
        }
        std::ffi::CStr::from_bytes_with_nul(&text)
            .map_err(|_| Error::Internal("invalid coordinate explanation".into()))?;
        Ok((text, bound, lease))
    }

    fn workspace_bytes(&self, preparation: &Facts) -> Result<usize> {
        let mut bytes = 0;
        if self.route {
            let per_row = preparation
                .workspace_bytes_per_row
                .ok_or_else(|| Error::Internal("missing route workspace bytes".into()))?;
            bytes = self.maximum_rows.checked_mul(per_row).ok_or_else(|| {
                Error::ResourceLimit("route workspace bytes overflow size_t".into())
            })?;
        } else {
            let mut error = proj_abi::error_record();
            proj_abi::check(
                unsafe {
                    proj_abi::cugeo_proj_workspace_requested_bytes(
                        self.workspace,
                        &mut bytes,
                        &mut error,
                    )
                },
                &error,
                "query coordinate workspace bytes",
            )?;
        }
        Ok(bytes)
    }

    pub(crate) fn requested_memory(&self) -> Result<crate::mapped_file::WorkingMemory> {
        let preparation = self.bounded_facts(usize::MAX)?;
        let total = preparation
            .workspace_bytes
            .checked_add(preparation.facts.allocated_bytes)
            .ok_or_else(|| Error::ResourceLimit("coordinate working bytes overflow".into()))?;
        Ok(crate::mapped_file::WorkingMemory {
            temporary_bytes: 0,
            peak: total,
            allocations: preparation.facts.allocation_count
                + usize::from(preparation.workspace_bytes != 0),
            allocated_bytes: total,
        })
    }

    pub(crate) fn preparation_counters(&self) -> Result<(usize, usize)> {
        let preparation = self.bounded_facts(usize::MAX)?;
        Ok((
            preparation.facts.host_to_device_bytes,
            preparation.facts.waits,
        ))
    }

    pub(crate) fn convergence(&self, io: &proj_abi::ConvergenceIo, stream: usize) -> Result<()> {
        let binding = cuda::StreamBinding::new(self.context, stream)?;
        let submission = binding.submission()?;
        let mut error = proj_abi::error_record();
        let result = proj_abi::check(
            unsafe {
                proj_abi::cugeo_proj_utm_convergence_enqueue(
                    self.prepared,
                    io,
                    binding.raw(),
                    &mut error,
                )
            },
            &error,
            "surface grid convergence",
        );
        result?;
        submission.finish()
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn enqueue(
        &self,
        x: *mut f64,
        y: *mut f64,
        coordinate_bytes: usize,
        status: *mut u8,
        count: usize,
        stream: usize,
        operation: &str,
    ) -> Result<CoordinateExecution> {
        let buffer = |data: *mut f64| ProjBuffer {
            abi_size: size_of::<ProjBuffer>() as u32,
            reserved: 0,
            data: data.cast(),
            extent_bytes: coordinate_bytes,
            offset_bytes: 0,
            stride_bytes: size_of::<f64>(),
            count,
        };
        let io = TransformIo {
            abi_size: size_of::<TransformIo>() as u32,
            reserved: 0,
            x: buffer(x),
            y: buffer(y),
            out_x: buffer(x),
            out_y: buffer(y),
            input_validity: ptr::null(),
            output_validity: ptr::null_mut(),
            status: StatusBuffer {
                abi_size: size_of::<StatusBuffer>() as u32,
                reserved: 0,
                data: status,
                extent_bytes: count,
                offset_bytes: 0,
                stride_bytes: 1,
                count,
            },
            failure_causes: ptr::null_mut(),
        };
        self.enqueue_io(&io, stream, operation)
    }

    pub(crate) fn enqueue_io(
        &self,
        io: &TransformIo,
        stream: usize,
        operation: &str,
    ) -> Result<CoordinateExecution> {
        let io3d = proj_abi::TransformIo3d::from_xy(io);
        self.enqueue_native(io, &io3d, stream, operation)
    }

    pub(crate) fn enqueue_route_3d(
        &self,
        io: &proj_abi::TransformIo3d,
        stream: usize,
    ) -> (*mut c_void, Result<()>) {
        let mut handle = ptr::null_mut();
        let mut error = proj_abi::error_record();
        let code = unsafe {
            proj_abi::cugeo_proj_route_enqueue(
                self.prepared,
                self.workspace,
                io,
                stream,
                &mut handle,
                &mut error,
            )
        };
        (
            handle,
            proj_abi::check(code, &error, "enqueue CUDA coordinate route"),
        )
    }

    fn enqueue_native(
        &self,
        io: &TransformIo,
        io3d: &proj_abi::TransformIo3d,
        stream: usize,
        operation: &str,
    ) -> Result<CoordinateExecution> {
        let mut handle = ptr::null_mut();
        let mut error = proj_abi::error_record();
        let enqueue_status = unsafe {
            if self.route {
                proj_abi::cugeo_proj_route_enqueue(
                    self.prepared,
                    self.workspace,
                    io3d,
                    stream,
                    &mut handle,
                    &mut error,
                )
            } else {
                cugeo_proj_enqueue(
                    self.prepared,
                    self.workspace,
                    io,
                    stream,
                    &mut handle,
                    &mut error,
                )
            }
        };
        // Capture even an error-path output before interpreting the status.
        // cugeo-proj may have submitted stream work and published a finalization
        // owner despite reporting a later error.
        let mut execution = CoordinateExecution {
            handle,
            context: self.context,
            route: self.route,
        };
        if let Err(error) = proj_abi::check(enqueue_status, &error, operation) {
            if cuda::check(
                unsafe { cuda::synchronize(stream as *mut c_void) },
                "drain failed cugeo-proj coordinate submission",
            )
            .is_err()
                || execution.finish(true).is_err()
            {
                std::process::abort();
            }
            return Err(error);
        }
        if handle.is_null() {
            if cuda::check(
                unsafe { cuda::synchronize(stream as *mut c_void) },
                "drain ownerless cugeo-proj coordinate submission",
            )
            .is_err()
            {
                std::process::abort();
            }
            return Err(Error::Internal(format!(
                "cugeo-proj returned a null {operation} execution"
            )));
        }
        Ok(execution)
    }
}

impl Drop for CoordinateStage {
    fn drop(&mut self) {
        let Ok(guard) = cuda::activate_context(self.context) else {
            std::process::abort();
        };
        unsafe {
            if !self.workspace.is_null() {
                if self.route {
                    proj_abi::cugeo_proj_route_workspace_release(self.workspace);
                } else {
                    cugeo_proj_workspace_release(self.workspace);
                }
                self.workspace = ptr::null_mut();
            }
            if !self.prepared.is_null() {
                if self.route {
                    proj_abi::cugeo_proj_route_prepared_release(self.prepared);
                } else {
                    cugeo_proj_prepared_release(self.prepared);
                }
                self.prepared = ptr::null_mut();
            }
            if !self.plan.is_null() {
                cugeo_proj_plan_release(self.plan);
                self.plan = ptr::null_mut();
            }
        }
        if guard.restore().is_err() {
            std::process::abort();
        }
    }
}

impl CoordinateExecution {
    /// Take ownership of a route execution, including one published on error.
    ///
    /// # Safety
    /// `handle` must be a non-null, uniquely owned execution returned by
    /// `cugeo_proj_route_enqueue` in `context`, never a plain `cugeo_proj_enqueue`
    /// execution. Its prepared route, workspace and caller buffers must remain
    /// valid until this owner proves completion, including during drop.
    pub(crate) unsafe fn adopt_route(handle: *mut c_void, context: usize) -> Self {
        Self {
            handle,
            context,
            route: true,
        }
    }

    pub(crate) fn pending(&self) -> bool {
        !self.handle.is_null()
    }

    pub(crate) fn finish(&mut self, wait: bool) -> Result<bool> {
        if self.handle.is_null() {
            return Ok(true);
        }
        cuda::require_context(self.context)?;
        if self.route {
            return self.finish_route(wait);
        }
        let mut error = proj_abi::error_record();
        let complete = if wait {
            proj_abi::check(
                unsafe { cugeo_proj_execution_wait(self.handle, &mut error) },
                &error,
                "wait for cugeo-proj coordinates",
            )?;
            true
        } else {
            let mut complete = 0;
            proj_abi::check(
                unsafe { cugeo_proj_execution_query(self.handle, &mut complete, &mut error) },
                &error,
                "query cugeo-proj coordinates",
            )?;
            complete != 0
        };
        if complete {
            unsafe { cugeo_proj_execution_release(self.handle) };
            self.handle = ptr::null_mut();
        }
        Ok(complete)
    }
}

impl CoordinateExecution {
    fn finish_route(&mut self, wait: bool) -> Result<bool> {
        let mut error = proj_abi::error_record();
        let complete = if wait {
            proj_abi::check(
                unsafe { cugeo_proj_route_execution_wait(self.handle, &mut error) },
                &error,
                "wait for the CUDA coordinate route",
            )?;
            true
        } else {
            let mut complete = 0;
            proj_abi::check(
                unsafe { cugeo_proj_route_execution_query(self.handle, &mut complete, &mut error) },
                &error,
                "query the CUDA coordinate route",
            )?;
            complete != 0
        };
        if complete {
            unsafe { cugeo_proj_route_execution_release(self.handle) };
            self.handle = ptr::null_mut();
        }
        Ok(complete)
    }
}

impl Drop for CoordinateExecution {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            let Ok(guard) = cuda::activate_context(self.context) else {
                std::process::abort();
            };
            if self.finish(true).is_err() || guard.restore().is_err() {
                std::process::abort();
            }
        }
    }
}
