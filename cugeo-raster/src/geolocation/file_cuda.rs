// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::{CudaPlan, FileWarp};
use crate::cuda::SourcePixelMap;
use crate::geolocation::cuda_plan::{WorkspaceLayout, WORKER_REPORT_BYTES};
use crate::geolocation::{CudaExecution, CudaPrepared};
use crate::mapped_file::{
    DeviceGeometry, DeviceGeometryIo, DeviceMap, GeometryWork, HostGeometry, HostMap,
    PreparedGeometry, WorkingMemory,
};
use crate::{Error, FileWarpCudaExecution, FileWarpError, MemoryResource, PixelWindow, Result};
use std::cell::Cell;
use std::mem::size_of;
use std::rc::Rc;

struct Geometry {
    plan: Rc<CudaPlan<'static>>,
    upload_bytes: usize,
    coordinate_spans: usize,
    worker_limit: Cell<usize>,
    last_workers: Cell<usize>,
    cancellation: Option<crate::io::ReadCancellation>,
}
struct Prepared {
    plan: Rc<CudaPlan<'static>>,
    context: usize,
    pixels: usize,
    resource: MemoryResource,
    host_report_extra: usize,
}
struct Map {
    execution: CudaExecution<'static, 'static>,
    preparation_peak: usize,
}

impl<'g> FileWarp<'g> {
    /// Submit complete geometry/decode/sampling waves on the current context.
    /// Field uploads, inverse scratch and native decode share the file cap.
    /// Each geometry query traverses the full registered candidate domain.
    /// Cancellation is checked before the first and between complete waves.
    /// It drains submitted work and leaves unsubmitted outputs untouched; a
    /// cancelled receipt distinguishes partial coverage from full completion.
    ///
    /// # Safety
    /// Output/status/validity and borrowed fields are disjoint, ready on
    /// `stream`, and retained unchanged as applicable until successful close.
    /// The context and stream outlive completion. Errors may leave partial
    /// output after safely draining submitted work.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn enqueue_cuda<'a>(
        &self,
        destination: crate::memory::RasterViewMut<'a>,
        status: *mut u8,
        status_bytes: usize,
        validity: *mut u8,
        validity_bytes: usize,
        retained_output_bytes: Option<usize>,
        cancellation: Option<&crate::io::ReadCancellation>,
        stream: usize,
    ) -> std::result::Result<FileWarpCudaExecution<'a>, FileWarpError>
    where
        'g: 'a,
    {
        let (super::Coordinates::Dense { x, y } | super::Coordinates::SeparableAxes { x, y }) =
            self.plan.geometry.coordinates();
        let mut upload_bytes = 0usize;
        let mut coordinate_spans = 0usize;
        for field in [x, y] {
            coordinate_spans = coordinate_spans.saturating_add(field.extent_bytes());
            if field.residency().is_host_accessible() {
                upload_bytes =
                    upload_bytes.saturating_add(field.extent_bytes().saturating_add(7) & !7);
            }
        }
        // The result's 'a borrow is bounded by 'g. The controller retains
        // every erased plan through its wave, including partial-failure drain.
        let plan =
            std::mem::transmute::<Rc<CudaPlan<'g>>, Rc<CudaPlan<'static>>>(self.plan.clone());
        let geometry = Geometry {
            plan,
            upload_bytes,
            coordinate_spans,
            worker_limit: Cell::new(usize::MAX),
            last_workers: Cell::new(0),
            cancellation: cancellation.cloned(),
        };
        self.controller.enqueue_cuda(
            &geometry,
            destination,
            status,
            status_bytes,
            validity,
            validity_bytes,
            retained_output_bytes,
            stream,
        )
    }
}

impl HostGeometry for Geometry {
    fn creation_memory(&self) -> Result<Option<crate::io::HostMemoryInfo>> {
        self.plan.host_memory()
    }
    fn cancelled(&self) -> bool {
        self.cancellation
            .as_ref()
            .is_some_and(crate::io::ReadCancellation::is_cancelled)
    }
    fn sampler(&self) -> &crate::AffinePlan {
        &self.plan.sampler
    }
    fn retained_host_bytes(&self) -> usize {
        self.last_workers.get().saturating_sub(1) * WORKER_REPORT_BYTES
    }
    fn host_scratch_bytes(&self, _tile: PixelWindow) -> Result<usize> {
        Err(Error::Unsupported(
            "missing capability: registered file geometry requires CUDA".into(),
        ))
    }
    fn host_map<'a>(
        &self,
        _tile: PixelWindow,
        _scratch: &'a mut [u8],
        _pixels: &mut crate::mapped_file::host_storage::AlignedBytes,
        _budget: usize,
        _memory: &mut WorkingMemory,
    ) -> Result<HostMap<'a>> {
        Err(Error::Unsupported(
            "missing capability: registered file geometry requires CUDA".into(),
        ))
    }
}
impl DeviceGeometry for Geometry {
    fn prepare_device(
        &self,
        context: usize,
        pixels: usize,
        resource: Option<&MemoryResource>,
        _stream: usize,
        _budget: usize,
    ) -> Result<Box<dyn PreparedGeometry>> {
        Ok(Box::new(Prepared {
            plan: self.plan.clone(),
            context,
            pixels,
            host_report_extra: self.retained_host_bytes(),
            resource: resource
                .ok_or_else(|| Error::Internal("registered file resource is absent".into()))?
                .clone(),
        }))
    }
    fn device_scratch_bytes(&self, tile: PixelWindow, budget: usize) -> Result<usize> {
        self.last_workers.set(0);
        let count = tile
            .width
            .checked_mul(tile.height)
            .ok_or_else(|| Error::ResourceLimit("registered file tile overflows".into()))?;
        let (mut workers, mut layout) =
            WorkspaceLayout::within_budget(count, count.min(self.worker_limit.get()), budget)?;
        while layout
            .bytes
            .checked_add((workers - 1) * WORKER_REPORT_BYTES)
            .is_none_or(|bytes| bytes > budget)
        {
            (workers, layout) = WorkspaceLayout::within_budget(count, workers - 1, budget)?;
        }
        self.last_workers.set(workers);
        Ok(layout.bytes)
    }
    fn retry_device_storage(&self) -> bool {
        let workers = self.last_workers.get();
        if workers > 1 && self.worker_limit.get() >= workers {
            self.worker_limit.set(workers / 2);
            true
        } else {
            false
        }
    }
    fn preparation_device_bytes(&self) -> usize {
        self.upload_bytes
    }
    fn preparation_host_bytes(&self, _tile: PixelWindow) -> Result<usize> {
        let strings = self
            .plan
            .destination_crs
            .len()
            .checked_add(self.plan.source_crs.len())
            .and_then(|n| n.checked_add(2))
            .ok_or_else(|| Error::ResourceLimit("registered file CRS storage overflows".into()))?;
        WORKER_REPORT_BYTES
            .checked_add(
                size_of::<CudaPrepared<'static>>()
                    + size_of::<Geometry>()
                    + 2 * size_of::<usize>()
                    + size_of::<Prepared>()
                    + size_of::<Map>()
                    + self.plan.retained_host_bytes()?
                    + 2 * size_of::<crate::CudaBipAllocation>()
                    + size_of::<MemoryResource>()
                    + strings,
            )
            .ok_or_else(|| Error::ResourceLimit("registered file host storage overflows".into()))
    }
    fn coordinate_storage(&self) -> (usize, usize) {
        (self.upload_bytes, self.coordinate_spans)
    }
}
impl PreparedGeometry for Prepared {
    fn preparation_counters(&self) -> Result<(usize, usize)> {
        Ok((0, 0))
    }
    unsafe fn enqueue(
        &self,
        io: DeviceGeometryIo,
        work: &mut GeometryWork,
    ) -> Result<Box<dyn DeviceMap>> {
        let prepared = self.plan.prepare_file(
            self.context,
            self.pixels,
            (io.scratch.cast(), io.scratch_bytes),
            &self.resource,
            io.budget
                .checked_sub(self.host_report_extra)
                .ok_or_else(|| {
                    Error::ResourceLimit("registered host reports exceed file capacity".into())
                })?,
            io.stream,
        )?;
        let memory = prepared.memory();
        work.device_memory.record(
            memory.retained_coordinate_bytes,
            memory.preparation_uploads,
            memory.retained_coordinate_bytes,
        )?;
        work.host_to_device_bytes += memory.uploaded_coordinate_bytes;
        work.waits += memory.preparation_waits;
        let mut preparation_peak = usize::try_from(self.resource.info()?.current_bytes)
            .map_err(|_| Error::ResourceLimit("file resource bytes overflow".into()))?;
        preparation_peak = preparation_peak
            .checked_add(self.host_report_extra)
            .ok_or_else(|| Error::ResourceLimit("file host report peak overflows".into()))?;
        if let Some(creation) = &prepared.file_creation {
            let info = creation.info()?;
            preparation_peak = preparation_peak
                .checked_add(info.retained_bytes)
                .map(|bytes| {
                    bytes.max(info.known_peak_bytes.saturating_add(self.host_report_extra))
                })
                .ok_or_else(|| Error::ResourceLimit("file preparation peak overflows".into()))?;
            work.host_memory.record(info.known_peak_bytes, 0, 0)?;
        }
        if let Some(preparation) = prepared.file_facts {
            work.host_to_device_bytes += preparation.facts.host_to_device_bytes;
            work.waits += preparation.facts.waits;
            work.host_memory
                .record(preparation.host_working_bound, 1, preparation.text_bytes)?;
        }
        Ok(Box::new(Map {
            execution: prepared.enqueue_geometry(io.tile, io.stream)?,
            preparation_peak,
        }))
    }
}
impl DeviceMap for Map {
    fn retained_host_bytes(&self) -> Result<usize> {
        self.execution
            .prepared
            .file_creation
            .as_ref()
            .map(|c| c.info().map(|i| i.retained_bytes))
            .transpose()
            .map(|n| n.unwrap_or(0))
    }

    fn source_pixel_map(&self) -> Result<SourcePixelMap> {
        self.execution
            .prepared
            .source_pixel_map(self.execution.pixels)
    }
    fn composed_peak_bytes(&self) -> usize {
        self.preparation_peak
    }
    fn geometry_result(&mut self, work: &mut GeometryWork) -> Result<()> {
        let result = self.execution.wait();
        if self.execution.complete {
            work.device_to_host_bytes += self.execution.prepared.memory().host_report_bytes;
            work.waits += 2 + usize::from(self.execution.prepared.coordinates.is_some()) * 2;
        }
        result
    }
    fn close(&mut self) -> Result<usize> {
        let result = self.execution.close();
        if self.execution.is_closed() {
            Ok(0)
        } else {
            result.map(|()| 0)
        }
    }
}

#[cfg(test)]
mod file_tests {
    include!("file_cuda_tests.rs");
}
