// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Backend-neutral request, destination, and result vocabulary for explicit
// asynchronous device reads. These records contain no codec handles or
// foreign descriptors. A plan retains pointer-free request specifications,
// while an execution owns exclusive destination borrows through close.

use crate::io::Window;
use crate::memory::{required_extent_bytes, Layout, RasterViewMut, Residency};
use crate::memory_resource::{
    MemoryAdmission, MemoryResource, MemoryResourceInfo, MemoryResourceKind,
};
use crate::{DataType, Error, Result};
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

static NEXT_DEVICE_READ_OPERATION_ID: AtomicU64 = AtomicU64::new(1);

fn next_device_read_operation_id() -> u64 {
    let id = NEXT_DEVICE_READ_OPERATION_ID.fetch_add(1, Ordering::Relaxed);
    if id == u64::MAX {
        std::process::abort();
    }
    id
}

/// Pointer-free description of one caller-owned device destination.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceReadDestinationSpec {
    width: usize,
    height: usize,
    bands: usize,
    dtype: DataType,
    residency: Residency,
    row_stride_bytes: usize,
    pixel_stride_bytes: usize,
    band_stride_bytes: usize,
    minimum_extent_bytes: usize,
    declared_extent_bytes: usize,
    layout: Layout,
}

impl DeviceReadDestinationSpec {
    /// Validate and freeze a pointer-free destination description.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        width: usize,
        height: usize,
        bands: usize,
        dtype: DataType,
        residency: Residency,
        row_stride_bytes: usize,
        pixel_stride_bytes: usize,
        band_stride_bytes: usize,
        declared_extent_bytes: usize,
    ) -> Result<Self> {
        let layout = Layout::classify(
            width,
            height,
            bands,
            row_stride_bytes,
            pixel_stride_bytes,
            band_stride_bytes,
            dtype,
        )?;
        let minimum_extent_bytes = required_extent_bytes(
            width,
            height,
            bands,
            row_stride_bytes,
            pixel_stride_bytes,
            band_stride_bytes,
            dtype,
        )?;
        if declared_extent_bytes < minimum_extent_bytes {
            return Err(Error::Buffer(format!(
                "device-read destination requires {minimum_extent_bytes} bytes but declares {declared_extent_bytes}"
            )));
        }
        Ok(Self {
            width,
            height,
            bands,
            dtype,
            residency,
            row_stride_bytes,
            pixel_stride_bytes,
            band_stride_bytes,
            minimum_extent_bytes,
            declared_extent_bytes,
            layout,
        })
    }

    /// Derive a pointer-free description from an already validated view.
    pub fn from_view(view: &RasterViewMut<'_>) -> Self {
        Self {
            width: view.width(),
            height: view.height(),
            bands: view.bands(),
            dtype: view.dtype(),
            residency: view.residency(),
            row_stride_bytes: view.row_stride_bytes(),
            pixel_stride_bytes: view.pixel_stride_bytes(),
            band_stride_bytes: view.band_stride_bytes(),
            minimum_extent_bytes: required_extent_bytes(
                view.width(),
                view.height(),
                view.bands(),
                view.row_stride_bytes(),
                view.pixel_stride_bytes(),
                view.band_stride_bytes(),
                view.dtype(),
            )
            .expect("RasterViewMut already validated its addressed extent"),
            declared_extent_bytes: view.extent_bytes(),
            layout: view.layout(),
        }
    }

    pub const fn width(self) -> usize {
        self.width
    }

    pub const fn height(self) -> usize {
        self.height
    }

    pub const fn bands(self) -> usize {
        self.bands
    }

    pub const fn dtype(self) -> DataType {
        self.dtype
    }

    pub const fn residency(self) -> Residency {
        self.residency
    }

    pub const fn row_stride_bytes(self) -> usize {
        self.row_stride_bytes
    }

    pub const fn pixel_stride_bytes(self) -> usize {
        self.pixel_stride_bytes
    }

    pub const fn band_stride_bytes(self) -> usize {
        self.band_stride_bytes
    }

    pub const fn minimum_extent_bytes(self) -> usize {
        self.minimum_extent_bytes
    }

    /// Caller-declared allocation capacity retained in the immutable plan.
    pub const fn declared_extent_bytes(self) -> usize {
        self.declared_extent_bytes
    }

    pub const fn layout(self) -> Layout {
        self.layout
    }
}

/// Pointer-free specification for one ordered device-read request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceReadRequestSpec {
    request_id: u64,
    image_index: usize,
    window: Window,
    destination: DeviceReadDestinationSpec,
}

impl DeviceReadRequestSpec {
    pub const fn new(
        request_id: u64,
        image_index: usize,
        window: Window,
        destination: DeviceReadDestinationSpec,
    ) -> Self {
        Self {
            request_id,
            image_index,
            window,
            destination,
        }
    }

    pub const fn request_id(self) -> u64 {
        self.request_id
    }

    pub const fn image_index(self) -> usize {
        self.image_index
    }

    pub const fn window(self) -> Window {
        self.window
    }

    pub const fn destination(self) -> DeviceReadDestinationSpec {
        self.destination
    }
}

/// One ordered request with an exclusive caller-owned destination borrow.
pub struct DeviceReadRequest<'a> {
    pub(crate) request_id: u64,
    pub(crate) image_index: usize,
    pub(crate) window: Window,
    pub(crate) destination: RasterViewMut<'a>,
}

impl<'a> DeviceReadRequest<'a> {
    pub const fn new(
        request_id: u64,
        image_index: usize,
        window: Window,
        destination: RasterViewMut<'a>,
    ) -> Self {
        Self {
            request_id,
            image_index,
            window,
            destination,
        }
    }

    pub const fn request_id(&self) -> u64 {
        self.request_id
    }

    pub const fn image_index(&self) -> usize {
        self.image_index
    }

    pub const fn window(&self) -> Window {
        self.window
    }

    pub fn destination(&self) -> &RasterViewMut<'a> {
        &self.destination
    }

    pub fn specification(&self) -> DeviceReadRequestSpec {
        DeviceReadRequestSpec::new(
            self.request_id,
            self.image_index,
            self.window,
            DeviceReadDestinationSpec::from_view(&self.destination),
        )
    }
}

/// Normalized state for a request accepted by an asynchronous device batch.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DeviceReadStatus {
    Pending = 0,
    Submitted = 1,
    Completed = 2,
    CancelledBeforeSubmit = 3,
    Unsupported = 4,
    BatchIncompatible = 5,
    CapacityExhausted = 6,
    WouldBlock = 7,
    BackendRejected = 8,
    DecodeFailed = 9,
}

impl DeviceReadStatus {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::Submitted => "submitted",
            Self::Completed => "completed",
            Self::CancelledBeforeSubmit => "cancelled-before-submit",
            Self::Unsupported => "unsupported",
            Self::BatchIncompatible => "batch-incompatible",
            Self::CapacityExhausted => "capacity-exhausted",
            Self::WouldBlock => "would-block",
            Self::BackendRejected => "backend-rejected",
            Self::DecodeFailed => "decode-failed",
        }
    }
}

/// Ordered per-request result retained by a device-read execution.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceReadResult {
    pub(crate) request_id: u64,
    pub(crate) request_index: usize,
    pub(crate) window: Window,
    pub(crate) status: DeviceReadStatus,
    pub(crate) output_bytes: usize,
    pub(crate) raw_backend_status: Option<i32>,
}

/// Backend-neutral diagnostics for one submitted device-read batch.
///
/// Optional byte/timing values are `None` when the selected backend cannot
/// observe the quantity. In particular, an unknown foreign transfer or
/// allocation is never reported as a measured zero. Once `device_complete` is
/// true, generic resource fields are cumulative shared-ledger snapshots taken
/// during the first successful completion observation and frozen for this
/// execution. They are not per-execution attribution or an exact
/// device-event-time sample and may include other work completed before that
/// observation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceReadReceipt {
    backend: DeviceReadBackendPolicy,
    output_residency: Residency,
    output_layout_detail: Layout,
    has_fallback: bool,
    context: usize,
    stream: usize,
    request_count: usize,
    support_probe_calls: usize,
    decode_calls: usize,
    subbatch_count: usize,
    logical_output_bytes: usize,
    addressed_output_bytes: usize,
    caller_output_capacity_bytes: usize,
    caller_output_allocation_calls: usize,
    conversion_bytes: usize,
    plan_construction_time_ns: u64,
    backend_prepare_time_ns: u64,
    support_probe_time_ns: Option<u64>,
    device_execution_time_ns: Option<u64>,
    enqueue_to_wait_time_ns: Option<u64>,
    h2d_bytes: Option<u64>,
    d2h_bytes: Option<u64>,
    d2d_bytes: Option<u64>,
    storage_read_bytes: Option<u64>,
    foreign_device_bytes: Option<u64>,
    foreign_pinned_bytes: Option<u64>,
    allocator_bypass_count: Option<u64>,
    device_resource: Option<MemoryResourceInfo>,
    pinned_resource: Option<MemoryResourceInfo>,
    admission_bytes: usize,
    admission_alignment_bytes: usize,
    caller_output_charged_to_admission: bool,
    host_submission_time_ns: u64,
    device_complete: bool,
}

impl DeviceReadReceipt {
    pub const fn backend(&self) -> DeviceReadBackendPolicy {
        self.backend
    }

    pub const fn output_residency(&self) -> Residency {
        self.output_residency
    }

    pub const fn output_layout_detail(&self) -> Layout {
        self.output_layout_detail
    }

    pub const fn has_fallback(&self) -> bool {
        self.has_fallback
    }

    pub const fn context(&self) -> usize {
        self.context
    }

    pub const fn stream(&self) -> usize {
        self.stream
    }

    pub const fn request_count(&self) -> usize {
        self.request_count
    }

    pub const fn support_probe_calls(&self) -> usize {
        self.support_probe_calls
    }

    pub const fn decode_calls(&self) -> usize {
        self.decode_calls
    }

    pub const fn subbatch_count(&self) -> usize {
        self.subbatch_count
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

    pub const fn caller_output_allocation_calls(&self) -> usize {
        self.caller_output_allocation_calls
    }

    pub const fn conversion_bytes(&self) -> usize {
        self.conversion_bytes
    }

    pub const fn plan_construction_time_ns(&self) -> u64 {
        self.plan_construction_time_ns
    }

    pub const fn backend_prepare_time_ns(&self) -> u64 {
        self.backend_prepare_time_ns
    }

    pub const fn support_probe_time_ns(&self) -> Option<u64> {
        self.support_probe_time_ns
    }

    pub const fn device_execution_time_ns(&self) -> Option<u64> {
        self.device_execution_time_ns
    }

    pub const fn enqueue_to_wait_time_ns(&self) -> Option<u64> {
        self.enqueue_to_wait_time_ns
    }

    pub const fn h2d_bytes(&self) -> Option<u64> {
        self.h2d_bytes
    }

    pub const fn d2h_bytes(&self) -> Option<u64> {
        self.d2h_bytes
    }

    pub const fn d2d_bytes(&self) -> Option<u64> {
        self.d2d_bytes
    }

    pub const fn storage_read_bytes(&self) -> Option<u64> {
        self.storage_read_bytes
    }

    pub const fn foreign_device_bytes(&self) -> Option<u64> {
        self.foreign_device_bytes
    }

    pub const fn foreign_pinned_bytes(&self) -> Option<u64> {
        self.foreign_pinned_bytes
    }

    pub const fn allocator_bypass_count(&self) -> Option<u64> {
        self.allocator_bypass_count
    }

    /// Cumulative device-resource ledger. A completed execution freezes its
    /// first successful completion observation.
    pub const fn device_resource(&self) -> Option<MemoryResourceInfo> {
        self.device_resource
    }

    /// Cumulative pinned-resource ledger. A completed execution freezes its
    /// first successful completion observation.
    pub const fn pinned_resource(&self) -> Option<MemoryResourceInfo> {
        self.pinned_resource
    }

    /// Conservative scheduler reservation retained through device completion.
    /// This includes both codec-resource hard capacities and the full declared
    /// capacity of every caller-owned output allocation.
    pub const fn admission_bytes(&self) -> usize {
        self.admission_bytes
    }

    pub const fn admission_alignment_bytes(&self) -> usize {
        self.admission_alignment_bytes
    }

    pub const fn caller_output_charged_to_admission(&self) -> bool {
        self.caller_output_charged_to_admission
    }

    pub const fn host_submission_time_ns(&self) -> u64 {
        self.host_submission_time_ns
    }

    pub const fn device_complete(&self) -> bool {
        self.device_complete
    }

    /// Backend-neutral diagnostic JSON. Timing and byte quantities that the
    /// backend cannot observe remain JSON `null`, never measured zero.
    pub fn explain_json(&self) -> String {
        fn optional(value: Option<u64>) -> String {
            value.map_or_else(|| "null".into(), |value| value.to_string())
        }
        fn resource(value: Option<MemoryResourceInfo>) -> String {
            let Some(value) = value else {
                return "null".into();
            };
            let kind = match value.kind {
                MemoryResourceKind::Preallocated => "preallocated",
                MemoryResourceKind::CudaAsyncPool => "cuda-async-pool",
                MemoryResourceKind::Callback => "callback",
            };
            let residency = match value.residency {
                Residency::Host => "host",
                Residency::PinnedHost => "pinned-host",
                Residency::CudaDevice => "cuda-device",
            };
            format!(
                concat!(
                    "{{\"kind\":\"{}\",\"residency\":\"{}\",",
                    "\"context\":{},\"device_ordinal\":{},\"creator_pid\":{},",
                    "\"guaranteed_alignment_bytes\":{},\"hard_capacity_bytes\":{},",
                    "\"record_capacity\":{},\"allocation_requests\":{},",
                    "\"successful_allocations\":{},\"allocation_failures\":{},",
                    "\"requested_bytes\":{},\"current_bytes\":{},\"peak_bytes\":{},",
                    "\"largest_request_bytes\":{},\"free_requests\":{},",
                    "\"successful_frees\":{},\"free_failures\":{},\"freed_bytes\":{},",
                    "\"capacity_failures\":{},\"tracker_failures\":{},",
                    "\"invalid_free_count\":{},\"pending_free_count\":{},",
                    "\"live_allocation_count\":{},\"closed\":{}}}"
                ),
                kind,
                residency,
                value.cuda_context,
                value.device_ordinal,
                value.creator_pid,
                value.guaranteed_alignment_bytes,
                value.hard_capacity_bytes,
                value.record_capacity,
                value.allocation_requests,
                value.successful_allocations,
                value.allocation_failures,
                value.requested_bytes,
                value.current_bytes,
                value.peak_bytes,
                value.largest_request_bytes,
                value.free_requests,
                value.successful_frees,
                value.free_failures,
                value.freed_bytes,
                value.capacity_failures,
                value.tracker_failures,
                value.invalid_free_count,
                value.pending_free_count,
                value.live_allocation_count,
                value.closed,
            )
        }
        let output_residency = match self.output_residency {
            Residency::Host => "host",
            Residency::PinnedHost => "pinned-host",
            Residency::CudaDevice => "cuda-device",
        };
        let output_layout_detail = match self.output_layout_detail {
            Layout::TightlyPackedBip => "tightly-packed-bip",
            Layout::PitchedBip => "pitched-bip",
            Layout::TightlyPackedBil => "tightly-packed-bil",
            Layout::PitchedBil => "pitched-bil",
            Layout::TightlyPackedBsq => "tightly-packed-bsq",
            Layout::PitchedBsq => "pitched-bsq",
            Layout::SingleBandPacked => "single-band-packed",
            Layout::GeneralStrided => "general-strided",
        };
        let host_submission_boundary = match self.backend {
            DeviceReadBackendPolicy::NvTiff => {
                "device-read-enqueue-entry-through-preflight-support-probe-decode-enqueue-event-record-and-execution-owner"
            }
            DeviceReadBackendPolicy::NvImageCodec => {
                "device-read-enqueue-entry-through-preflight-support-probe-future-host-wait-event-record-and-execution-owner"
            }
        };
        format!(
            concat!(
                "{{\"schema_version\":1,\"backend\":\"{}\",",
                "\"output_residency\":\"{}\",\"output_layout_detail\":\"{}\",",
                "\"has_fallback\":{},\"context\":{},\"stream\":{},",
                "\"request_count\":{},\"support_probe_calls\":{},",
                "\"decode_calls\":{},\"subbatch_count\":{},",
                "\"logical_output_bytes\":{},\"addressed_output_bytes\":{},",
                "\"caller_output_capacity_bytes\":{},",
                "\"caller_output_allocation_calls\":{},\"conversion_bytes\":{},",
                "\"admission_bytes\":{},\"admission_alignment_bytes\":{},",
                "\"caller_output_charged_to_admission\":{},",
                "\"plan_construction_time_ns\":{},\"backend_prepare_time_ns\":{},",
                "\"host_submission_time_ns\":{},",
                "\"host_submission_boundary\":\"{}\",",
                "\"support_probe_time_ns\":{},\"device_execution_time_ns\":{},",
                "\"enqueue_to_wait_time_ns\":{},\"h2d_bytes\":{},",
                "\"d2h_bytes\":{},\"d2d_bytes\":{},\"storage_read_bytes\":{},",
                "\"foreign_device_bytes\":{},\"foreign_pinned_bytes\":{},",
                "\"allocator_bypass_count\":{},\"device_resource\":{},",
                "\"pinned_resource\":{},\"device_complete\":{}}}"
            ),
            self.backend.as_str(),
            output_residency,
            output_layout_detail,
            self.has_fallback,
            self.context,
            self.stream,
            self.request_count,
            self.support_probe_calls,
            self.decode_calls,
            self.subbatch_count,
            self.logical_output_bytes,
            self.addressed_output_bytes,
            self.caller_output_capacity_bytes,
            self.caller_output_allocation_calls,
            self.conversion_bytes,
            self.admission_bytes,
            self.admission_alignment_bytes,
            self.caller_output_charged_to_admission,
            self.plan_construction_time_ns,
            self.backend_prepare_time_ns,
            self.host_submission_time_ns,
            host_submission_boundary,
            optional(self.support_probe_time_ns),
            optional(self.device_execution_time_ns),
            optional(self.enqueue_to_wait_time_ns),
            optional(self.h2d_bytes),
            optional(self.d2h_bytes),
            optional(self.d2d_bytes),
            optional(self.storage_read_bytes),
            optional(self.foreign_device_bytes),
            optional(self.foreign_pinned_bytes),
            optional(self.allocator_bypass_count),
            resource(self.device_resource),
            resource(self.pinned_resource),
            self.device_complete,
        )
    }

    #[cfg(feature = "nvtiff")]
    fn from_nvtiff(
        receipt: &crate::nvtiff::NvTiffBatchReceipt,
        resources: Option<(MemoryResourceInfo, MemoryResourceInfo)>,
        admission_bytes: usize,
        admission_alignment_bytes: usize,
        host_submission_time_ns: u64,
    ) -> Self {
        let allocator = receipt.allocator();
        let (device_resource, pinned_resource) = resources
            .map(|(device, pinned)| (Some(device), Some(pinned)))
            .unwrap_or((None, None));
        Self {
            backend: DeviceReadBackendPolicy::NvTiff,
            output_residency: receipt.output_residency(),
            output_layout_detail: Layout::PitchedBip,
            has_fallback: receipt.has_fallback(),
            context: receipt.context(),
            stream: receipt.stream(),
            request_count: receipt.request_count(),
            support_probe_calls: receipt.support_probe_calls(),
            decode_calls: receipt.decode_calls(),
            subbatch_count: receipt.subbatch_count(),
            logical_output_bytes: receipt.decoded_output_bytes(),
            addressed_output_bytes: receipt.addressed_output_bytes(),
            caller_output_capacity_bytes: receipt.caller_output_capacity_bytes(),
            caller_output_allocation_calls: receipt.caller_output_allocation_calls(),
            conversion_bytes: receipt.conversion_bytes(),
            plan_construction_time_ns: receipt.plan_construction_time_ns(),
            backend_prepare_time_ns: receipt.backend_prepare_time_ns(),
            support_probe_time_ns: receipt.support_probe_time_ns(),
            device_execution_time_ns: receipt.device_execution_time_ns(),
            enqueue_to_wait_time_ns: receipt.enqueue_to_wait_time_ns(),
            h2d_bytes: receipt.h2d_bytes(),
            d2h_bytes: receipt.d2h_bytes(),
            d2d_bytes: receipt.d2d_bytes(),
            storage_read_bytes: receipt.storage_read_bytes(),
            foreign_device_bytes: allocator.unknown_foreign_device_bytes(),
            foreign_pinned_bytes: allocator.unknown_foreign_pinned_bytes(),
            allocator_bypass_count: allocator.allocator_bypass_count(),
            device_resource,
            pinned_resource,
            admission_bytes,
            admission_alignment_bytes,
            caller_output_charged_to_admission: true,
            host_submission_time_ns,
            device_complete: receipt.device_complete(),
        }
    }
}

impl DeviceReadResult {
    pub const fn request_id(&self) -> u64 {
        self.request_id
    }

    pub const fn request_index(&self) -> usize {
        self.request_index
    }

    pub const fn window(&self) -> Window {
        self.window
    }

    pub const fn status(&self) -> DeviceReadStatus {
        self.status
    }

    pub const fn output_bytes(&self) -> usize {
        self.output_bytes
    }

    /// Backend-native per-request status when the selected codec exposes one.
    /// nvTIFF reports only batch-level submission/completion, so this is
    /// `None` for its successful executions.
    pub const fn raw_backend_status(&self) -> Option<i32> {
        self.raw_backend_status
    }
}

/// Explicit codec policy for a device-read plan. There is deliberately no
/// automatic route in the first public contract: an unavailable or rejected
/// backend fails without retry or fallback.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DeviceReadBackendPolicy {
    NvTiff = 1,
    NvImageCodec = 2,
}

impl DeviceReadBackendPolicy {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NvTiff => "nvtiff",
            Self::NvImageCodec => "nvimagecodec",
        }
    }
}

/// Retained backend-neutral preparation controls.
///
/// The device and pinned resources are used directly by codec callbacks. The
/// independent admission gate conservatively reserves both resource hard caps
/// plus caller-declared output capacity before an execution may be submitted.
#[derive(Clone, Debug)]
pub struct DeviceReadPrepareOptions {
    device_resource: MemoryResource,
    pinned_resource: MemoryResource,
    admission: MemoryAdmission,
}

/// Explicit scheduling policy for a prepared decoder pool.
///
/// There is intentionally no `Default` implementation.  A concurrency count
/// and policy are caller decisions until a correctness-qualified throughput
/// per retained-GiB baseline supports a library default.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DeviceReadPoolPolicy {
    ExplicitRoundRobin = 1,
}

impl DeviceReadPoolPolicy {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ExplicitRoundRobin => "explicit-round-robin",
        }
    }
}

/// One explicitly owned decoder-pool member.
///
/// Each member has a distinct CUDA stream and distinct context-bound
/// resource owners. Tokens 0 and 1 name the same legacy stream. The resource
/// hard capacities contribute to the exact
/// retained-capacity bound checked before any decoder is prepared.
#[derive(Clone)]
pub struct DeviceReadPoolMember {
    stream: usize,
    device_resource: MemoryResource,
    pinned_resource: MemoryResource,
}

impl DeviceReadPoolMember {
    pub fn new(
        stream: usize,
        device_resource: MemoryResource,
        pinned_resource: MemoryResource,
    ) -> Self {
        Self {
            stream,
            device_resource,
            pinned_resource,
        }
    }

    pub const fn stream(&self) -> usize {
        self.stream
    }

    pub fn device_resource(&self) -> &MemoryResource {
        &self.device_resource
    }

    pub fn pinned_resource(&self) -> &MemoryResource {
        &self.pinned_resource
    }
}

/// Explicit bounded preparation controls for a decoder pool.
pub struct DeviceReadPoolPrepareOptions {
    members: Vec<DeviceReadPoolMember>,
    admission: MemoryAdmission,
    policy: DeviceReadPoolPolicy,
    retained_capacity_limit_bytes: usize,
}

impl DeviceReadPoolPrepareOptions {
    pub fn new(
        members: Vec<DeviceReadPoolMember>,
        admission: MemoryAdmission,
        policy: DeviceReadPoolPolicy,
        retained_capacity_limit_bytes: usize,
    ) -> Result<Self> {
        if members.is_empty() {
            return Err(Error::InvalidArgument(
                "device-read decoder pool must contain at least one explicit member".into(),
            ));
        }
        if retained_capacity_limit_bytes == 0 {
            return Err(Error::InvalidArgument(
                "device-read decoder-pool retained-capacity limit must be nonzero".into(),
            ));
        }
        Ok(Self {
            members,
            admission,
            policy,
            retained_capacity_limit_bytes,
        })
    }

    pub fn members(&self) -> &[DeviceReadPoolMember] {
        &self.members
    }

    pub fn admission(&self) -> &MemoryAdmission {
        &self.admission
    }

    pub const fn policy(&self) -> DeviceReadPoolPolicy {
        self.policy
    }

    pub const fn retained_capacity_limit_bytes(&self) -> usize {
        self.retained_capacity_limit_bytes
    }
}

/// Typed immutable and live facts for one prepared decoder pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceReadPoolInfo {
    policy: DeviceReadPoolPolicy,
    context: usize,
    device_ordinal: i32,
    decoder_count: usize,
    retained_capacity_limit_bytes: usize,
    retained_capacity_bytes: usize,
    prepared_retained_bytes: usize,
    preparation_time_ns: u64,
    available_decoders: usize,
    live_executions: usize,
    live_executions_high_water: usize,
    submission_requests: u64,
    acquired_submissions: u64,
    would_block_submissions: u64,
    admission: crate::memory_resource::MemoryAdmissionInfo,
}

impl DeviceReadPoolInfo {
    pub const fn policy(self) -> DeviceReadPoolPolicy {
        self.policy
    }
    pub const fn context(self) -> usize {
        self.context
    }
    pub const fn device_ordinal(self) -> i32 {
        self.device_ordinal
    }
    pub const fn decoder_count(self) -> usize {
        self.decoder_count
    }
    pub const fn retained_capacity_limit_bytes(self) -> usize {
        self.retained_capacity_limit_bytes
    }
    pub const fn retained_capacity_bytes(self) -> usize {
        self.retained_capacity_bytes
    }
    pub const fn prepared_retained_bytes(self) -> usize {
        self.prepared_retained_bytes
    }
    pub const fn preparation_time_ns(self) -> u64 {
        self.preparation_time_ns
    }
    pub const fn available_decoders(self) -> usize {
        self.available_decoders
    }
    pub const fn live_executions(self) -> usize {
        self.live_executions
    }
    pub const fn live_executions_high_water(self) -> usize {
        self.live_executions_high_water
    }
    pub const fn submission_requests(self) -> u64 {
        self.submission_requests
    }
    pub const fn acquired_submissions(self) -> u64 {
        self.acquired_submissions
    }
    pub const fn would_block_submissions(self) -> u64 {
        self.would_block_submissions
    }
    pub const fn admission(self) -> crate::memory_resource::MemoryAdmissionInfo {
        self.admission
    }

    pub fn explain_json(self) -> String {
        format!(
            concat!(
                "{{\"schema_version\":1,\"backend\":\"nvtiff\",",
                "\"selection_policy\":\"{}\",\"default_selection\":false,",
                "\"context\":{},\"device_ordinal\":{},\"decoder_count\":{},",
                "\"retained_capacity_limit_bytes\":{},",
                "\"retained_capacity_bytes\":{},\"prepared_retained_bytes\":{},",
                "\"retained_capacity_accounting_is_exact\":true,",
                "\"prepared_retained_accounting_is_exact\":true,",
                "\"available_decoders\":{},\"live_executions\":{},",
                "\"live_executions_high_water\":{},\"submission_requests\":{},",
                "\"acquired_submissions\":{},\"would_block_submissions\":{},",
                "\"admission_capacity_bytes\":{},\"admission_current_bytes\":{},",
                "\"admission_peak_bytes\":{},\"admission_would_block\":{},",
                "\"preparation_time_ns\":{}}}"
            ),
            self.policy.as_str(),
            self.context,
            self.device_ordinal,
            self.decoder_count,
            self.retained_capacity_limit_bytes,
            self.retained_capacity_bytes,
            self.prepared_retained_bytes,
            self.available_decoders,
            self.live_executions,
            self.live_executions_high_water,
            self.submission_requests,
            self.acquired_submissions,
            self.would_block_submissions,
            self.admission.capacity_bytes,
            self.admission.current_bytes,
            self.admission.peak_bytes,
            self.admission.would_block,
            self.preparation_time_ns,
        )
    }
}

/// Pool-selection facts retained by an execution after its pool is closed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceReadPoolSelectionReceipt {
    policy: DeviceReadPoolPolicy,
    decoder_index: usize,
    decoder_count: usize,
    stream: usize,
    retained_capacity_limit_bytes: usize,
    retained_capacity_bytes: usize,
    prepared_retained_bytes: usize,
}

impl DeviceReadPoolSelectionReceipt {
    pub const fn policy(self) -> DeviceReadPoolPolicy {
        self.policy
    }
    pub const fn decoder_index(self) -> usize {
        self.decoder_index
    }
    pub const fn decoder_count(self) -> usize {
        self.decoder_count
    }
    pub const fn stream(self) -> usize {
        self.stream
    }
    pub const fn retained_capacity_limit_bytes(self) -> usize {
        self.retained_capacity_limit_bytes
    }
    pub const fn retained_capacity_bytes(self) -> usize {
        self.retained_capacity_bytes
    }
    pub const fn prepared_retained_bytes(self) -> usize {
        self.prepared_retained_bytes
    }

    pub fn explain_json(self) -> String {
        format!(
            concat!(
                "{{\"schema_version\":1,\"selection_policy\":\"{}\",",
                "\"default_selection\":false,\"decoder_index\":{},",
                "\"decoder_count\":{},\"stream\":{},",
                "\"retained_capacity_limit_bytes\":{},",
                "\"retained_capacity_bytes\":{},\"prepared_retained_bytes\":{}}}"
            ),
            self.policy.as_str(),
            self.decoder_index,
            self.decoder_count,
            self.stream,
            self.retained_capacity_limit_bytes,
            self.retained_capacity_bytes,
            self.prepared_retained_bytes,
        )
    }
}

impl DeviceReadPrepareOptions {
    pub fn new(
        device_resource: MemoryResource,
        pinned_resource: MemoryResource,
        admission: MemoryAdmission,
    ) -> Self {
        Self {
            device_resource,
            pinned_resource,
            admission,
        }
    }

    pub fn device_resource(&self) -> &MemoryResource {
        &self.device_resource
    }

    pub fn pinned_resource(&self) -> &MemoryResource {
        &self.pinned_resource
    }

    pub fn admission(&self) -> &MemoryAdmission {
        &self.admission
    }
}
