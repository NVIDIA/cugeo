// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

pub struct NvTiffDecode {
    handle: *mut c_void,
    creator_pid: u32,
    context: usize,
    source_window: Option<[usize; 4]>,
    setup_reused: bool,
    // A prepared decoder's native Decode owns a shared DecoderState containing
    // raw external-resource handles. Keep the Rust resource owners alive until
    // native close has destroyed that state or another prepared owner remains.
    external_resources: Option<(MemoryResource, MemoryResource)>,
    pool_lease: Option<PoolLease>,
    _source: NvTiffSourceView,
}

/// Retains the original root and resolves its selected immutable source on use.
#[derive(Clone)]
pub(crate) struct NvTiffSourceView {
    dataset: Arc<Dataset>,
    selected: NvTiffSourceSelection,
}

#[derive(Clone)]
enum NvTiffSourceSelection {
    Image(usize),
    External(crate::io::BandMaskInfo),
}

impl NvTiffSourceView {
    pub(crate) fn admit(&self) -> Result<()> {
        validate_qualified_nvtiff_source(self)
    }

    pub(crate) fn image(dataset: Arc<Dataset>, image_index: usize) -> Result<Self> {
        dataset.image_info(image_index)?;
        Ok(Self {
            dataset,
            selected: NvTiffSourceSelection::Image(image_index),
        })
    }

    pub(crate) fn mask(dataset: Arc<Dataset>, source: crate::io::BandMaskInfo) -> Result<Self> {
        if source.kind != crate::io::MaskSourceKind::External {
            return Err(Error::Unsupported(
                "nvTIFF mask decoding requires resolved external byte storage".into(),
            ));
        }
        let view = Self {
            dataset,
            selected: NvTiffSourceSelection::External(source),
        };
        view.info()?;
        Ok(view)
    }

    fn storage(&self) -> Result<&crate::io::RasterSource> {
        let root = self.dataset.as_raster_source();
        match &self.selected {
            NvTiffSourceSelection::External(mask) => root.mask_storage(mask),
            NvTiffSourceSelection::Image(_) => Ok(root),
        }
    }

    pub(crate) fn info(&self) -> Result<&ImageInfo> {
        self.storage()?
            .dataset_info()
            .image(self.image_index())
            .ok_or_else(|| {
                Error::InvalidArgument("selected TIFF storage image is unavailable".into())
            })
    }

    fn image_index(&self) -> usize {
        match self.selected {
            NvTiffSourceSelection::Image(index) => index,
            NvTiffSourceSelection::External(mask) => mask.storage_image,
        }
    }

    fn is_mask(&self) -> bool {
        matches!(self.selected, NvTiffSourceSelection::External(_))
    }

    fn ifd_offset(&self) -> Result<usize> {
        usize::try_from(self.info()?.ifd_offset())
            .map_err(|_| Error::Unsupported("TIFF IFD offset exceeds address space".into()))
    }
}

struct NvTiffSlot {
    handle: *mut c_void,
    context: usize,
    stream: usize,
    source: NvTiffSourceView,
    allocator_at_prepare: Option<NativeAllocatorStats>,
    external_resources: Option<(MemoryResource, MemoryResource)>,
}

/// Requested native scalar binding, sampling-plan and execution payloads.
/// Shared decoder-pool state, allocator/provider payloads, reference-count
/// control blocks, source metadata and opaque SDK/CUDA event storage are
/// excluded. Identities deduplicate the same
/// prepared or sampling-plan record; zero sampling identity means no plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NvTiffRecordCost {
    pub prepared_identity: usize,
    pub sampling_plan_identity: usize,
    pub prepared_bytes: usize,
    pub sampling_plan_bytes: usize,
    pub execution_bytes: usize,
}

impl NvTiffRecordCost {
    pub fn total_bytes(self) -> Result<usize> {
        [self.sampling_plan_bytes, self.execution_bytes]
            .into_iter()
            .try_fold(self.prepared_bytes, |total, bytes| {
                total
                    .checked_add(bytes)
                    .ok_or_else(|| Error::ResourceLimit("nvTIFF known record sum overflows".into()))
            })
    }
}

/// Source binding borrowing a shared decoder slot only during execution.
pub struct NvTiffPrepared {
    context: usize,
    stream: usize,
    source: NvTiffSourceView,
    pool: Option<NvTiffPool>,
    resource_key: Option<(usize, usize)>,
    scalar_record_bytes: usize,
    in_flight: Arc<crate::cuda::OneInFlight>,
}

impl NvTiffPrepared {
    /// Returns this binding's captured descriptor quote without CUDA or SDK work.
    /// Includes one Rust/C++ decode record with inline scalar descriptor storage.
    /// Shared pool and source metadata payloads are excluded.
    /// A closed binding returns InvalidArgument; no decoder slot is acquired.
    pub fn record_cost(&self) -> Result<NvTiffRecordCost> {
        self.pool
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("nvTIFF binding is closed".into()))?
            .require_process()?;
        let cost = NvTiffRecordCost {
            prepared_identity: self as *const Self as usize,
            sampling_plan_identity: 0,
            prepared_bytes: std::mem::size_of::<Self>()
                + std::mem::size_of::<crate::cuda::OneInFlight>(),
            sampling_plan_bytes: 0,
            execution_bytes: std::mem::size_of::<NvTiffDecode>()
                .checked_add(self.scalar_record_bytes)
                .ok_or_else(|| {
                    Error::ResourceLimit("nvTIFF execution record bytes overflow".into())
                })?,
        };
        cost.total_bytes()?;
        Ok(cost)
    }

    pub(crate) fn retained_dataset(&self) -> &Arc<Dataset> {
        &self.source.dataset
    }

    pub(crate) fn mask_plan_image_index(&self) -> Result<usize> {
        if self.source.is_mask() {
            return Err(Error::Unsupported(
                "mask planning requires an image binding, not external mask storage".into(),
            ));
        }
        Ok(self.source.image_index())
    }
}

pub type NvTiffBatchRequest<'a> = DeviceReadRequest<'a>;
pub type NvTiffBatchResult = DeviceReadResult;
pub type NvTiffBatchRequestStatus = DeviceReadStatus;

/// Explicit hard capacities for one nvTIFF prepared decoder.
///
/// These are requested-byte ceilings enforced by the installed nvTIFF device
/// and pinned-host callbacks. CUDA pool reservation granularity and unknown
/// foreign allocations are reported separately and are never represented as
/// known zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NvTiffBatchPrepareOptions {
    device_capacity_bytes: usize,
    pinned_capacity_bytes: usize,
    allocation_record_capacity: usize,
}

impl NvTiffBatchPrepareOptions {
    pub fn new(
        device_capacity_bytes: usize,
        pinned_capacity_bytes: usize,
        allocation_record_capacity: usize,
    ) -> Result<Self> {
        if device_capacity_bytes == 0
            || pinned_capacity_bytes == 0
            || allocation_record_capacity == 0
        {
            return Err(Error::InvalidArgument(
                "nvTIFF device, pinned-host, and allocation-record capacities must be nonzero"
                    .into(),
            ));
        }
        Ok(Self {
            device_capacity_bytes,
            pinned_capacity_bytes,
            allocation_record_capacity,
        })
    }

    pub const fn device_capacity_bytes(self) -> usize {
        self.device_capacity_bytes
    }

    pub const fn pinned_capacity_bytes(self) -> usize {
        self.pinned_capacity_bytes
    }

    pub const fn allocation_record_capacity(self) -> usize {
        self.allocation_record_capacity
    }
}

/// Immutable, pointer-free nvTIFF multi-region plan.
pub struct NvTiffBatchPlan {
    native_dataset: Arc<Dataset>,
    specifications: Vec<DeviceReadRequestSpec>,
    logical_output_bytes: usize,
    addressed_output_bytes: usize,
    caller_output_capacity_bytes: usize,
    planning_time_ns: u64,
}

impl NvTiffBatchPlan {
    /// Open `path`, retain authoritative native TIFF metadata, and validate the
    /// complete pointer-free request array before any CUDA or codec call.
    pub fn open(
        path: impl AsRef<Path>,
        specifications: Vec<DeviceReadRequestSpec>,
    ) -> Result<Self> {
        let started = Instant::now();
        let dataset = Arc::new(Dataset::open(path)?);
        Self::from_dataset_inner(dataset, specifications, started)
    }

    /// Plan against an already-open dataset owner. The returned plan retains
    /// that owner, so callers may release their other references immediately.
    pub fn from_dataset(
        dataset: Arc<Dataset>,
        specifications: Vec<DeviceReadRequestSpec>,
    ) -> Result<Self> {
        let started = Instant::now();
        Self::from_dataset_inner(dataset, specifications, started)
    }

    fn from_dataset_inner(
        dataset: Arc<Dataset>,
        specifications: Vec<DeviceReadRequestSpec>,
        started: Instant,
    ) -> Result<Self> {
        validate_qualified_nvtiff_dataset(dataset.info())?;
        let base = dataset.info().image(0).ok_or_else(|| {
            Error::Unsupported("nvTIFF batch requires a native TIFF base image".into())
        })?;
        validate_batch_base(base)?;
        if specifications.is_empty() {
            return Err(Error::InvalidArgument(
                "nvTIFF batch request specification array must be non-empty".into(),
            ));
        }
        u32::try_from(specifications.len()).map_err(|_| {
            Error::InvalidArgument("nvTIFF batch request count exceeds uint32_t".into())
        })?;
        let mut request_ids = HashSet::new();
        request_ids.try_reserve(specifications.len()).map_err(|_| {
            Error::ResourceLimit("nvTIFF batch request-id table is too large".into())
        })?;
        let mut logical_output_bytes = 0usize;
        let mut addressed_output_bytes = 0usize;
        let mut caller_output_capacity_bytes = 0usize;
        for (index, specification) in specifications.iter().copied().enumerate() {
            if !request_ids.insert(specification.request_id()) {
                return Err(Error::InvalidArgument(format!(
                    "nvTIFF batch request {index} duplicates request id {}",
                    specification.request_id()
                )));
            }
            validate_batch_specification(base, specification, index)?;
            let destination = specification.destination();
            let logical = destination
                .width()
                .checked_mul(destination.height())
                .and_then(|value| value.checked_mul(destination.bands()))
                .and_then(|value| value.checked_mul(destination.dtype().size()))
                .ok_or_else(|| {
                    Error::ResourceLimit(format!(
                        "nvTIFF batch request {index} logical output bytes overflow"
                    ))
                })?;
            logical_output_bytes = logical_output_bytes.checked_add(logical).ok_or_else(|| {
                Error::ResourceLimit("nvTIFF batch logical output byte sum overflows".into())
            })?;
            addressed_output_bytes = addressed_output_bytes
                .checked_add(destination.minimum_extent_bytes())
                .ok_or_else(|| {
                    Error::ResourceLimit("nvTIFF batch addressed output byte sum overflows".into())
                })?;
            caller_output_capacity_bytes = caller_output_capacity_bytes
                .checked_add(destination.declared_extent_bytes())
                .ok_or_else(|| {
                    Error::ResourceLimit("nvTIFF batch caller output capacity sum overflows".into())
                })?;
        }
        Ok(Self {
            native_dataset: dataset,
            specifications,
            logical_output_bytes,
            addressed_output_bytes,
            caller_output_capacity_bytes,
            planning_time_ns: started.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64,
        })
    }

    pub fn native_metadata(&self) -> &DatasetInfo {
        self.native_dataset.info()
    }

    pub fn specifications(&self) -> &[DeviceReadRequestSpec] {
        &self.specifications
    }

    pub const fn logical_output_bytes(&self) -> usize {
        self.logical_output_bytes
    }

    pub const fn addressed_output_bytes(&self) -> usize {
        self.addressed_output_bytes
    }

    pub const fn caller_output_capacity_bytes(&self) -> usize {
        self.caller_output_capacity_bytes
    }

    pub const fn planning_time_ns(&self) -> u64 {
        self.planning_time_ns
    }

    pub fn explain_json(&self) -> String {
        format!(
            concat!(
                "{{\"schema_version\":1,\"backend\":\"nvtiff\",",
                "\"request_count\":{},\"image_index\":0,",
                "\"output_residency\":\"cuda-device\",",
                "\"output_layout_detail\":\"pitched-bip\",",
                "\"sample_type\":\"{}\",\"bands\":3,",
                "\"allow_subbatches\":false,\"conversion_bytes\":0,",
                "\"fallback\":null,\"logical_output_bytes\":{},",
                "\"addressed_output_bytes\":{},\"caller_output_capacity_bytes\":{},",
                "\"planning_time_ns\":{}}}"
            ),
            self.specifications.len(),
            self.native_dataset
                .info()
                .image(0)
                .unwrap()
                .sample_type()
                .name(),
            self.logical_output_bytes,
            self.addressed_output_bytes,
            self.caller_output_capacity_bytes,
            self.planning_time_ns,
        )
    }

    /// Prepare one hard-capped nvTIFF decoder on an explicit
    /// caller stream in the current CUDA context.
    ///
    /// # Safety
    /// `stream` must be valid in the current CUDA context and remain alive
    /// until prepared close and completion of every execution. The CUDA
    /// context must outlive all native owners.
    pub unsafe fn prepare(
        self: &Arc<Self>,
        stream: usize,
        options: NvTiffBatchPrepareOptions,
    ) -> Result<NvTiffBatchPrepared> {
        NvTiffBatchPrepared::new(Arc::clone(self), stream, options)
    }

    /// Prepare with generic retained resources used directly by nvTIFF's
    /// device and pinned allocator callbacks.
    ///
    /// # Safety
    /// The explicit stream must remain alive until prepared close and
    /// completion of every execution; the context must outlive all owners.
    pub unsafe fn prepare_with_resources(
        self: &Arc<Self>,
        stream: usize,
        device_resource: MemoryResource,
        pinned_resource: MemoryResource,
    ) -> Result<NvTiffBatchPrepared> {
        NvTiffBatchPrepared::new_resources(
            Arc::clone(self),
            stream,
            device_resource,
            pinned_resource,
        )
    }
}
