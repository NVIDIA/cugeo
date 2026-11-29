// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::GeolocationGrid;
use crate::io::host_memory::HostAdmission;
use crate::memory::{RasterView, RasterViewMut};
use crate::tiff::writer_session::{writer_text, writer_vec, WriterVec};
use crate::{AffinePlan, ComputeReceipt, DataType, GeoGrid, Result, WarpOptions};
use std::rc::Rc;
use std::sync::Arc;

#[cfg(feature = "cuda")]
use super::cuda_native::{Grid, WorkerReport};
#[cfg(feature = "cuda")]
use crate::cuda::{self, ContextIdentity, OneInFlight};
#[cfg(feature = "cuda")]
use crate::cugeo_proj::coordinates::{CoordinateExecution, CoordinateStage};
#[cfg(feature = "cuda")]
use crate::CudaBipAllocation;
#[cfg(feature = "cuda")]
use std::cell::RefCell;

/// Context-bound reusable geometry, coordinate operation and bounded workspace.
/// Exactly one execution may retain this workspace. Separate preparations permit
/// concurrency. After declared production, borrowed device fields remain
/// immutable and alive for `'a`.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub struct CudaPrepared<'a> {
    pub(super) plan: Rc<CudaPlan<'a>>,
    pub(super) file_creation: Option<HostAdmission>,
    #[cfg(feature = "cuda")]
    pub(super) identity: ContextIdentity,
    #[cfg(feature = "cuda")]
    pub(super) grid: Grid,
    #[cfg(feature = "cuda")]
    pub(super) sampler: cuda::Prepared,
    #[cfg(feature = "cuda")]
    pub(super) completion: RefCell<cuda::CudaEvent>,
    #[cfg(feature = "cuda")]
    pub(super) coordinates: Option<CoordinateStage>,
    #[cfg(feature = "cuda")]
    pub(super) file_facts: Option<crate::cugeo_proj::coordinate_facts::Preparation>,
    #[cfg(feature = "cuda")]
    pub(super) _uploads: Vec<CudaBipAllocation>,
    #[cfg(feature = "cuda")]
    pub(super) workspace: InverseStorage,
    pub(super) workers: usize,
    pub(super) maximum_pixels: usize,
    pub(super) reports_offset: usize,
    pub(super) arena_offset: usize,
    #[cfg(feature = "cuda")]
    pub(super) gate: OneInFlight,
    #[cfg(feature = "cuda")]
    pub(super) host_reports: RefCell<Vec<WorkerReport>>,
    pub(super) memory: CudaMemory,
}

/// Pending native grid/CRS/inverse/sampling sequence. Drop drains its stream
/// before ending buffer borrows; explicit wait reports numerical storage errors.
/// Dropping public plan/prepared aliases cannot end this execution's resources.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub struct CudaExecution<'a, 'g> {
    pub(super) prepared: Rc<CudaPrepared<'g>>,
    #[cfg(feature = "cuda")]
    pub(super) sampler: Option<cuda::Execution>,
    #[cfg(feature = "cuda")]
    pub(super) coordinate_execution: Option<CoordinateExecution>,
    pub(super) io: Option<CudaIo<'a>>,
    pub(super) stream: usize,
    pub(super) complete: bool,
    pub(super) closed: bool,
    pub(super) pixels: usize,
    pub(super) borrowed_io_span_bytes: usize,
    pub(super) inverse_submitted: bool,
    pub(super) resource_failed: bool,
    pub(super) receipt: Option<ComputeReceipt>,
}

#[cfg(feature = "cuda")]
pub(super) enum InverseStorage {
    Owned(CudaBipAllocation),
    Borrowed(*mut u8),
}

#[cfg(feature = "cuda")]
impl InverseStorage {
    pub(super) fn as_ptr(&self) -> *const u8 {
        match self {
            Self::Owned(owner) => owner.as_ptr(),
            Self::Borrowed(pointer) => *pointer,
        }
    }
}

/// Native CUDA geolocation plan. Metadata admission reads no coordinate nodes.
/// Destination pixel centers are transformed from `destination_crs` into the
/// lattice's literal CRS chart before complete inversion and shared sampling.
/// Imagery dtype, strides, nodata, fill and validity policies use `AffinePlan`.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub struct CudaPlan<'a> {
    pub(super) geometry: GeolocationGrid<'a>,
    pub(super) destination: GeoGrid,
    pub(super) destination_crs: String,
    pub(super) source_crs: String,
    pub(super) sampler: Arc<AffinePlan>,
    pub(super) creation: Option<HostAdmission>,
    _host_leases: WriterVec<crate::MemoryAdmissionLease>,
}

/// Requested storage and actual preparation work. Driver-managed kernel local
/// storage and coordinate-owner preparation facts are reported separately.
#[derive(Clone, Debug)]
pub struct CudaMemory {
    pub workspace_bytes: usize,
    pub arithmetic_bytes_per_worker: usize,
    pub workers: usize,
    pub uploaded_coordinate_bytes: usize,
    /// Owned device upload payload, including allocation alignment.
    pub retained_coordinate_bytes: usize,
    /// Sum of original X/Y accessible spans; aliased views count separately.
    pub borrowed_coordinate_span_bytes: usize,
    pub preparation_uploads: usize,
    /// Raster zero-work kernel warm-ups, excluding coordinate-owner work.
    pub preparation_kernel_launches: usize,
    /// Raster upload and warm-up stream waits, excluding coordinate-owner work.
    pub preparation_waits: usize,
    pub host_report_bytes: usize,
    pub local_bytes_per_thread: usize,
    /// Compiled local bytes times the full launched thread population. Driver
    /// backing reservations and allocator overhead are not measured by this sum.
    pub local_bytes_for_wave: usize,
    pub kernel_registers: u32,
    pub coordinate_workspace_bytes: usize,
    pub coordinate_preparation: serde_json::Value,
}

/// Borrowed raster/map status buffers. The unsafe enqueue boundary retains their
/// Rust views through completion; foreign owners must satisfy the same lifetime.
pub struct CudaIo<'a> {
    pub source: RasterView<'a>,
    pub destination: RasterViewMut<'a>,
    pub source_validity: *const u8,
    pub source_validity_extent: usize,
    pub destination_validity: *mut u8,
    pub destination_validity_extent: usize,
    pub status: *mut u8,
    pub status_extent: usize,
    pub destination_origin: (usize, usize),
}

pub(super) const ARITHMETIC_BYTES_PER_WORKER: usize = 5633 * 64 * std::mem::size_of::<f64>();

pub(super) const ARENA_ALIGNMENT: usize = 16;
pub(super) const WORKER_REPORT_BYTES: usize = 2 * std::mem::size_of::<u32>();

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[derive(Debug)]
pub(super) struct WorkspaceLayout {
    pub reports_offset: usize,
    pub arena_offset: usize,
    pub bytes: usize,
}
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
impl WorkspaceLayout {
    pub(super) fn new(pixels: usize, workers: usize) -> Result<Self> {
        let overflow = || {
            crate::Error::ResourceLimit("CUDA geolocation workspace byte count overflows".into())
        };
        let reports_offset = pixels
            .checked_mul(17)
            .and_then(|v| v.checked_add(7))
            .map(|v| v & !7)
            .ok_or_else(overflow)?;
        let arena_offset = workers
            .checked_mul(WORKER_REPORT_BYTES)
            .and_then(|v| v.checked_add(reports_offset))
            .and_then(|v| v.checked_add(ARENA_ALIGNMENT - 1))
            .map(|v| v & !(ARENA_ALIGNMENT - 1))
            .ok_or_else(overflow)?;
        let bytes = workers
            .checked_mul(ARITHMETIC_BYTES_PER_WORKER)
            .and_then(|v| v.checked_add(arena_offset))
            .filter(|v| *v <= isize::MAX as usize)
            .ok_or_else(overflow)?;
        Ok(Self {
            reports_offset,
            arena_offset,
            bytes,
        })
    }
    pub(super) fn within_budget(
        pixels: usize,
        maximum_workers: usize,
        budget: usize,
    ) -> Result<(usize, Self)> {
        let reports_offset = Self::new(pixels, 0)?.reports_offset;
        let mut workers = ((budget.saturating_sub(reports_offset))
            / (ARITHMETIC_BYTES_PER_WORKER + WORKER_REPORT_BYTES))
            .min(maximum_workers);
        while workers > 0 {
            let layout = Self::new(pixels, workers)?;
            if layout.bytes <= budget {
                return Ok((workers, layout));
            }
            workers -= 1;
        }
        Err(crate::Error::ResourceLimit(
            "CUDA geolocation needs at least one arithmetic worker".into(),
        ))
    }
}

impl<'a> CudaPlan<'a> {
    /// Construct metadata without scanning fields. `host_budget` is optionally
    /// `(requested_payload_cap, simultaneously_retained_input_bytes)`; it
    /// admits native text, controls and overlapping growth before allocation.
    /// Opaque provider storage remains unknown.
    pub fn new(
        geometry: GeolocationGrid<'a>,
        destination: GeoGrid,
        destination_crs: &str,
        bands: usize,
        dtype: DataType,
        options: WarpOptions,
        host_budget: Option<(usize, usize)>,
    ) -> Result<Rc<Self>> {
        let destination =
            GeoGrid::new(destination.width, destination.height, destination.transform)?;
        let [height, width] = geometry.source_shape();
        let build = |fixed| {
            let mut leases = writer_vec(0)?;
            if let Some(lease) = fixed {
                leases.push(lease)?;
            }
            let source_crs = geometry
                .crs()
                .scoped_definition()?
                .into_retained(&mut leases)?;
            let destination_crs = writer_text(destination_crs)?.into_retained(&mut leases)?;
            let sampler = Arc::new(AffinePlan::new(
                width,
                height,
                destination.width,
                destination.height,
                bands,
                dtype,
                [0., 1., 0., 0., 0., 1.],
                options,
            )?);
            Ok(Rc::new(Self {
                geometry,
                destination,
                destination_crs,
                source_crs,
                sampler,
                creation: None,
                _host_leases: leases,
            }))
        };
        match host_budget {
            None => build(None),
            Some((budget, retained)) => {
                let fixed = std::mem::size_of::<Self>()
                    + std::mem::size_of::<AffinePlan>()
                    + 4 * std::mem::size_of::<usize>();
                let (mut plan, admission) =
                    HostAdmission::prepare(budget, retained, 0, fixed, |lease, _admission| {
                        build(lease)
                    })?;
                Rc::get_mut(&mut plan)
                    .ok_or_else(|| {
                        crate::Error::Internal("plan construction returned a shared owner".into())
                    })?
                    .creation = Some(admission);
                Ok(plan)
            }
        }
    }

    /// Native host construction facts, including retained text and controls.
    /// None means construction used no owned-payload cap. Opaque provider
    /// internals remain unknown.
    pub fn host_memory(&self) -> Result<Option<crate::io::HostMemoryInfo>> {
        self.creation.as_ref().map(HostAdmission::info).transpose()
    }

    pub(crate) fn retained_host_bytes(&self) -> Result<usize> {
        if let Some(memory) = self.host_memory()? {
            return Ok(memory.retained_bytes);
        }
        let fixed = std::mem::size_of::<Self>()
            + std::mem::size_of::<AffinePlan>()
            + 4 * std::mem::size_of::<usize>();
        crate::io::host_memory::add(
            fixed,
            crate::io::host_memory::add(
                self.source_crs.capacity(),
                self.destination_crs.capacity(),
            )?,
        )
    }

    /// Minimum inverse workspace payload for `maximum_pixels`, with one
    /// arithmetic worker. Excludes explicit field uploads, coordinate-operation
    /// resources, host bookkeeping and driver-managed local-memory backing.
    /// This query reads metadata only and is available in feature-off builds.
    pub fn minimum_workspace_bytes(&self, maximum_pixels: usize) -> Result<usize> {
        let maximum = self
            .destination
            .width
            .checked_mul(self.destination.height)
            .ok_or_else(|| {
                crate::Error::ResourceLimit("destination pixel count overflows".into())
            })?;
        if maximum_pixels == 0 || maximum_pixels > maximum {
            return Err(crate::Error::InvalidArgument(
                "CUDA geolocation capacity is outside destination size".into(),
            ));
        }
        Ok(WorkspaceLayout::new(maximum_pixels, 1)?.bytes)
    }

    /// Whether this native build contains the CUDA geolocation strategy.
    pub const fn is_available() -> bool {
        cfg!(feature = "cuda")
    }

    #[cfg(not(feature = "cuda"))]
    pub fn prepare_auto(
        self: &Rc<Self>,
        context: usize,
        maximum_pixels: usize,
        stream: usize,
    ) -> Result<Rc<CudaPrepared<'a>>> {
        self.prepare(context, maximum_pixels, 0, stream)
    }

    #[cfg(not(feature = "cuda"))]
    pub fn prepare(
        self: &Rc<Self>,
        context: usize,
        maximum_pixels: usize,
        budget: usize,
        stream: usize,
    ) -> Result<Rc<CudaPrepared<'a>>> {
        let _ = (context, maximum_pixels, budget, stream);
        Err(crate::Error::Unsupported(
            "missing capability: geolocation CUDA feature is not built".into(),
        ))
    }
}

/// Execution diagnostics borrow the retained preparation. Transfer counts are
/// actual submitted bytes; driver allocator overhead is outside requested bytes.
pub struct CudaReceipt<'a> {
    pub sampler: &'a ComputeReceipt,
    pub memory: &'a CudaMemory,
    pub coordinate_operations: usize,
    pub destination_pixels: usize,
    /// Sum of borrowed raster, validity and status accessible spans. This is
    /// neither an allocation count nor a physical-memory peak.
    pub borrowed_io_span_bytes: usize,
    pub device_to_host_transfer_bytes: usize,
    pub complete: bool,
}

impl CudaExecution<'_, '_> {
    pub(crate) fn is_closed(&self) -> bool {
        self.closed
    }
}

impl CudaMemory {
    pub(crate) fn facts(&self) -> serde_json::Value {
        serde_json::json!({
            "workspace_bytes": self.workspace_bytes,
            "arithmetic_bytes_per_worker": self.arithmetic_bytes_per_worker,
            "workers": self.workers,
            "uploaded_coordinate_bytes": self.uploaded_coordinate_bytes,
            "retained_coordinate_bytes": self.retained_coordinate_bytes,
            "borrowed_coordinate_span_bytes": self.borrowed_coordinate_span_bytes,
            "preparation_uploads": self.preparation_uploads,
            "preparation_kernel_launches": self.preparation_kernel_launches,
            "preparation_waits": self.preparation_waits,
            "host_report_bytes": self.host_report_bytes,
            "local_bytes_per_thread": self.local_bytes_per_thread,
            "local_bytes_for_wave": self.local_bytes_for_wave,
            "kernel_registers": self.kernel_registers,
            "coordinate_workspace_bytes": self.coordinate_workspace_bytes,
            "coordinate_preparation": self.coordinate_preparation,
            "execution_close_wait_count": 2
        })
    }
}

#[cfg(test)]
mod layout_tests {
    use super::*;
    #[test]
    fn aligned_layout_and_exact_budget_boundaries() {
        for pixels in 1..=100 {
            for workers in 1..=8 {
                let layout = WorkspaceLayout::new(pixels, workers).unwrap();
                assert_eq!(layout.reports_offset % 8, 0);
                assert_eq!(layout.arena_offset % ARENA_ALIGNMENT, 0);
                assert!(layout.reports_offset >= 17 * pixels);
                assert!(layout.reports_offset - 17 * pixels < 8);
                assert!(layout.arena_offset >= layout.reports_offset + 8 * workers);
                assert!(layout.arena_offset - layout.reports_offset - 8 * workers < 16);
                assert_eq!(
                    layout.bytes,
                    layout.arena_offset + workers * ARITHMETIC_BYTES_PER_WORKER
                );
                assert_eq!(
                    WorkspaceLayout::within_budget(pixels, workers + 1, layout.bytes)
                        .unwrap()
                        .0,
                    workers
                );
                if workers == 1 {
                    assert!(WorkspaceLayout::within_budget(pixels, 2, layout.bytes - 1).is_err());
                } else {
                    assert_eq!(
                        WorkspaceLayout::within_budget(pixels, workers + 1, layout.bytes - 1)
                            .unwrap()
                            .0,
                        workers - 1
                    );
                }
            }
        }
        assert_eq!(WorkspaceLayout::new(42, 1).unwrap().arena_offset, 736);
        assert_eq!(WorkspaceLayout::new(1, 1).unwrap().bytes, 2_884_128);
        assert!(WorkspaceLayout::new(usize::MAX, 1).is_err());
        assert!(WorkspaceLayout::new(1, usize::MAX).is_err());
    }
}
