// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Additive C ABI for the generic prepared device-read lifecycle.

#[cfg(feature = "nvtiff")]
use super::super::{
    c_layout_detail, c_residency, raster_residency, try_box, validate_v1_header,
    validate_zero_reserved, write_string,
};
use super::super::{
    call, close_owned_ffi_slot, raw_ranges_overlap, release_boxed, CError, CMemoryAdmission,
    CMemoryResource, CMemoryResourceInfoV1, CRaster, CWindow, Code,
};
use crate::Error;
#[cfg(feature = "nvtiff")]
use crate::Result;
use std::ffi::c_char;
use std::ptr;
#[cfg(feature = "nvtiff")]
use std::time::Instant;

#[cfg(feature = "nvtiff")]
use super::super::memory::{memory_resource_info_value, optional_memory_resource_info};
#[cfg(feature = "nvtiff")]
use crate::device_read::{
    DeviceReadBackendPolicy, DeviceReadDestinationSpec, DeviceReadExecution, DeviceReadPlan,
    DeviceReadPoolInfo, DeviceReadPoolMember, DeviceReadPoolPolicy, DeviceReadPoolPrepareOptions,
    DeviceReadPoolSelectionReceipt, DeviceReadPrepareOptions, DeviceReadPrepared,
    DeviceReadPreparedPool, DeviceReadReceipt, DeviceReadRequest, DeviceReadRequestSpec,
    DeviceReadResult, DeviceReadStatus,
};
#[cfg(feature = "nvtiff")]
use crate::memory::Residency;
#[cfg(feature = "nvtiff")]
use crate::{DataType, Window};
#[cfg(feature = "nvtiff")]
use std::slice;
#[cfg(feature = "nvtiff")]
use std::sync::Arc;

pub struct CDeviceReadPlan {
    #[cfg(feature = "nvtiff")]
    plan: Arc<DeviceReadPlan>,
}

pub struct CDeviceReadPrepared {
    #[cfg(feature = "nvtiff")]
    prepared: DeviceReadPrepared,
}

pub struct CDeviceReadPool {
    #[cfg(feature = "nvtiff")]
    pool: DeviceReadPreparedPool,
}

pub struct CDeviceReadExecution {
    #[cfg(feature = "nvtiff")]
    execution: DeviceReadExecution<'static>,
    #[cfg(feature = "nvtiff")]
    host_submission_time_ns: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CDeviceReadBackendPolicyV1 {
    abi_size: u32,
    flags: u32,
    backend: u32,
    allow_fallback: u32,
    allow_subbatches: u32,
    reserved0: u32,
    reserved: [u64; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CDeviceReadDestinationSpecV1 {
    abi_size: u32,
    flags: u32,
    width: u64,
    height: u64,
    bands: u64,
    dtype: u32,
    residency: u32,
    row_stride_bytes: u64,
    pixel_stride_bytes: u64,
    band_stride_bytes: u64,
    extent_bytes: u64,
    reserved: [u64; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CDeviceReadRequestSpecV1 {
    abi_size: u32,
    flags: u32,
    request_id: u64,
    image_index: u64,
    source_window: CWindow,
    destination: CDeviceReadDestinationSpecV1,
    reserved: [u64; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CDeviceReadRequestV1 {
    abi_size: u32,
    flags: u32,
    request_id: u64,
    image_index: u64,
    source_window: CWindow,
    destination: CRaster,
    reserved: [u64; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CDeviceReadResultV1 {
    abi_size: u32,
    flags: u32,
    request_id: u64,
    request_index: u64,
    source_window: CWindow,
    status: u32,
    raw_backend_status_known: u32,
    raw_backend_status: i32,
    reserved0: u32,
    output_bytes: u64,
    reserved: [u64; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CDeviceReadPlanInfoV1 {
    abi_size: u32,
    flags: u32,
    backend_policy: u32,
    planned_backend: u32,
    output_residency: u32,
    output_layout_detail: u32,
    has_fallback: u32,
    caller_output_charged_to_admission: u32,
    request_count: u64,
    logical_output_bytes: u64,
    addressed_output_bytes: u64,
    caller_output_capacity_bytes: u64,
    caller_output_allocation_calls: u64,
    conversion_bytes: u64,
    plan_construction_time_ns: u64,
    reserved: [u64; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CDeviceReadPrepareOptionsV1 {
    abi_size: u32,
    flags: u32,
    device_resource: *const CMemoryResource,
    pinned_resource: *const CMemoryResource,
    admission: *const CMemoryAdmission,
    reserved: [u64; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CDeviceReadPrepareReceiptV1 {
    abi_size: u32,
    flags: u32,
    backend: u32,
    output_residency: u32,
    output_layout_detail: u32,
    has_fallback: u32,
    caller_output_charged_to_admission: u32,
    reserved0: u32,
    context: u64,
    stream: u64,
    request_count: u64,
    logical_output_bytes: u64,
    addressed_output_bytes: u64,
    caller_output_capacity_bytes: u64,
    conversion_bytes: u64,
    admission_bytes: u64,
    admission_alignment_bytes: u64,
    plan_construction_time_ns: u64,
    backend_prepare_time_ns: u64,
    device_resource: CMemoryResourceInfoV1,
    pinned_resource: CMemoryResourceInfoV1,
    reserved: [u64; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CDeviceReadPoolMemberV1 {
    abi_size: u32,
    flags: u32,
    stream: u64,
    device_resource: *const CMemoryResource,
    pinned_resource: *const CMemoryResource,
    reserved: [u64; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CDeviceReadPoolOptionsV1 {
    abi_size: u32,
    flags: u32,
    selection_policy: u32,
    reserved0: u32,
    members: *const CDeviceReadPoolMemberV1,
    member_count: u64,
    admission: *const CMemoryAdmission,
    retained_capacity_limit_bytes: u64,
    reserved: [u64; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CDeviceReadPoolInfoV1 {
    abi_size: u32,
    flags: u32,
    backend: u32,
    selection_policy: u32,
    default_selection: u32,
    retained_capacity_accounting_is_exact: u32,
    prepared_retained_accounting_is_exact: u32,
    reserved0: u32,
    context: u64,
    device_ordinal: i32,
    reserved1: u32,
    decoder_count: u64,
    available_decoders: u64,
    live_executions: u64,
    live_executions_high_water: u64,
    retained_capacity_limit_bytes: u64,
    retained_capacity_bytes: u64,
    prepared_retained_bytes: u64,
    preparation_time_ns: u64,
    submission_requests: u64,
    acquired_submissions: u64,
    would_block_submissions: u64,
    admission_capacity_bytes: u64,
    admission_current_bytes: u64,
    admission_peak_bytes: u64,
    admission_would_block: u64,
    reserved: [u64; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CDeviceReadPoolReceiptV1 {
    abi_size: u32,
    flags: u32,
    selection_policy: u32,
    default_selection: u32,
    decoder_index: u64,
    decoder_count: u64,
    stream: u64,
    retained_capacity_limit_bytes: u64,
    retained_capacity_bytes: u64,
    prepared_retained_bytes: u64,
    reserved: [u64; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CDeviceReadReceiptV1 {
    abi_size: u32,
    flags: u32,
    backend: u32,
    output_residency: u32,
    output_layout_detail: u32,
    has_fallback: u32,
    device_complete: u32,
    caller_output_charged_to_admission: u32,
    context: u64,
    stream: u64,
    request_count: u64,
    support_probe_calls: u64,
    decode_calls: u64,
    subbatch_count: u64,
    logical_output_bytes: u64,
    addressed_output_bytes: u64,
    caller_output_capacity_bytes: u64,
    caller_output_allocation_calls: u64,
    conversion_bytes: u64,
    admission_bytes: u64,
    admission_alignment_bytes: u64,
    plan_construction_time_ns: u64,
    backend_prepare_time_ns: u64,
    host_submission_time_ns: u64,
    support_probe_time_ns_known: u32,
    device_execution_time_ns_known: u32,
    enqueue_to_wait_time_ns_known: u32,
    h2d_bytes_known: u32,
    d2h_bytes_known: u32,
    d2d_bytes_known: u32,
    storage_read_bytes_known: u32,
    foreign_device_bytes_known: u32,
    foreign_pinned_bytes_known: u32,
    allocator_bypass_count_known: u32,
    device_resource_known: u32,
    pinned_resource_known: u32,
    support_probe_time_ns: u64,
    device_execution_time_ns: u64,
    enqueue_to_wait_time_ns: u64,
    h2d_bytes: u64,
    d2h_bytes: u64,
    d2d_bytes: u64,
    storage_read_bytes: u64,
    foreign_device_bytes: u64,
    foreign_pinned_bytes: u64,
    allocator_bypass_count: u64,
    device_resource: CMemoryResourceInfoV1,
    pinned_resource: CMemoryResourceInfoV1,
    reserved: [u64; 4],
}

const _: [(); 56] = [(); std::mem::size_of::<CDeviceReadBackendPolicyV1>()];
const _: [(); 104] = [(); std::mem::size_of::<CDeviceReadDestinationSpecV1>()];
const _: [(); 200] = [(); std::mem::size_of::<CDeviceReadRequestSpecV1>()];
const _: [(); 168] = [(); std::mem::size_of::<CDeviceReadRequestV1>()];
const _: [(); 120] = [(); std::mem::size_of::<CDeviceReadResultV1>()];
const _: [(); 120] = [(); std::mem::size_of::<CDeviceReadPlanInfoV1>()];
const _: [(); 64] = [(); std::mem::size_of::<CDeviceReadPrepareOptionsV1>()];
const _: [(); 616] = [(); std::mem::size_of::<CDeviceReadPrepareReceiptV1>()];
const _: [(); 64] = [(); std::mem::size_of::<CDeviceReadPoolMemberV1>()];
const _: [(); 80] = [(); std::mem::size_of::<CDeviceReadPoolOptionsV1>()];
const _: [(); 200] = [(); std::mem::size_of::<CDeviceReadPoolInfoV1>()];
const _: [(); 96] = [(); std::mem::size_of::<CDeviceReadPoolReceiptV1>()];
const _: [(); 784] = [(); std::mem::size_of::<CDeviceReadReceiptV1>()];

#[cfg(feature = "nvtiff")]
fn checked_usize(value: u64, name: &str) -> Result<usize> {
    usize::try_from(value).map_err(|_| Error::ResourceLimit(format!("{name} does not fit size_t")))
}

#[cfg(feature = "nvtiff")]
fn checked_u64(value: usize, name: &str) -> Result<u64> {
    u64::try_from(value).map_err(|_| Error::ResourceLimit(format!("{name} does not fit uint64_t")))
}

#[cfg(feature = "nvtiff")]
fn window_from_c(value: &CWindow, name: &str) -> Result<Window> {
    if value.abi_size as usize != std::mem::size_of::<CWindow>() || value.reserved != 0 {
        return Err(Error::InvalidArgument(format!(
            "{name} has an invalid ABI header"
        )));
    }
    Window::new(value.x, value.y, value.width, value.height)
}

#[cfg(feature = "nvtiff")]
fn window_to_c(value: Window) -> CWindow {
    CWindow {
        abi_size: std::mem::size_of::<CWindow>() as u32,
        reserved: 0,
        x: value.x(),
        y: value.y(),
        width: value.width(),
        height: value.height(),
    }
}

#[cfg(feature = "nvtiff")]
fn policy_from_c(value: &CDeviceReadBackendPolicyV1) -> Result<DeviceReadBackendPolicy> {
    validate_v1_header(
        value.abi_size,
        std::mem::size_of::<CDeviceReadBackendPolicyV1>(),
        value.flags,
        "device_read_backend_policy_v1",
    )?;
    validate_zero_reserved(&value.reserved, "device_read_backend_policy_v1")?;
    if value.reserved0 != 0 || value.allow_fallback != 0 || value.allow_subbatches != 0 {
        return Err(Error::InvalidArgument(
            "device-read v1 requires reserved0=0, allow_fallback=0, and allow_subbatches=0".into(),
        ));
    }
    match value.backend {
        1 => Ok(DeviceReadBackendPolicy::NvTiff),
        2 => Ok(DeviceReadBackendPolicy::NvImageCodec),
        other => Err(Error::InvalidArgument(format!(
            "unknown device-read backend policy {other}"
        ))),
    }
}

#[cfg(feature = "nvtiff")]
fn destination_spec_from_c(
    value: &CDeviceReadDestinationSpecV1,
) -> Result<DeviceReadDestinationSpec> {
    validate_v1_header(
        value.abi_size,
        std::mem::size_of::<CDeviceReadDestinationSpecV1>(),
        value.flags,
        "device_read_destination_spec_v1",
    )?;
    validate_zero_reserved(&value.reserved, "device_read_destination_spec_v1")?;
    DeviceReadDestinationSpec::new(
        checked_usize(value.width, "destination width")?,
        checked_usize(value.height, "destination height")?,
        checked_usize(value.bands, "destination bands")?,
        DataType::from_u32(value.dtype)?,
        raster_residency(value.residency, "device-read destination")?,
        checked_usize(value.row_stride_bytes, "destination row stride")?,
        checked_usize(value.pixel_stride_bytes, "destination pixel stride")?,
        checked_usize(value.band_stride_bytes, "destination band stride")?,
        checked_usize(value.extent_bytes, "destination extent")?,
    )
}

#[cfg(feature = "nvtiff")]
fn request_spec_from_c(value: &CDeviceReadRequestSpecV1) -> Result<DeviceReadRequestSpec> {
    validate_v1_header(
        value.abi_size,
        std::mem::size_of::<CDeviceReadRequestSpecV1>(),
        value.flags,
        "device_read_request_spec_v1",
    )?;
    validate_zero_reserved(&value.reserved, "device_read_request_spec_v1")?;
    Ok(DeviceReadRequestSpec::new(
        value.request_id,
        checked_usize(value.image_index, "device-read image index")?,
        window_from_c(&value.source_window, "device-read source window")?,
        destination_spec_from_c(&value.destination)?,
    ))
}

#[cfg(feature = "nvtiff")]
fn request_from_c(value: &CDeviceReadRequestV1) -> Result<DeviceReadRequest<'static>> {
    validate_v1_header(
        value.abi_size,
        std::mem::size_of::<CDeviceReadRequestV1>(),
        value.flags,
        "device_read_request_v1",
    )?;
    validate_zero_reserved(&value.reserved, "device_read_request_v1")?;
    let destination = unsafe {
        super::super::layout_copy_raster_mut(
            &value.destination,
            Residency::CudaDevice,
            "device_read_request_v1.destination",
        )?
    };
    Ok(DeviceReadRequest::new(
        value.request_id,
        checked_usize(value.image_index, "device-read image index")?,
        window_from_c(&value.source_window, "device-read source window")?,
        destination,
    ))
}

#[cfg(feature = "nvtiff")]
fn validate_request_ranges(values: &[CDeviceReadRequestV1]) -> Result<()> {
    for (index, value) in values.iter().enumerate() {
        if value.destination.data.is_null() {
            return Err(Error::Buffer(format!(
                "device-read destination {index} is null"
            )));
        }
        let start = value.destination.data as usize;
        let _end = start
            .checked_add(value.destination.extent_bytes)
            .ok_or_else(|| Error::Buffer("device-read destination address overflows".into()))?;
        if value.destination.extent_bytes > isize::MAX as usize {
            return Err(Error::Buffer(
                "device-read destination extent exceeds isize::MAX".into(),
            ));
        }
    }
    Ok(())
}

#[cfg(feature = "nvtiff")]
fn validate_output<T>(
    output: *mut T,
    abi_size: u32,
    flags: u32,
    reserved: &[u64],
    name: &str,
) -> Result<()> {
    if output.is_null() {
        return Err(Error::InvalidArgument(format!("{name} is null")));
    }
    validate_v1_header(abi_size, std::mem::size_of::<T>(), flags, name)?;
    validate_zero_reserved(reserved, name)
}

#[cfg(feature = "nvtiff")]
fn optional_u64(value: Option<u64>) -> (u32, u64) {
    value.map(|value| (1, value)).unwrap_or((0, 0))
}

#[cfg(feature = "nvtiff")]
fn result_value(value: &DeviceReadResult) -> Result<CDeviceReadResultV1> {
    Ok(CDeviceReadResultV1 {
        abi_size: std::mem::size_of::<CDeviceReadResultV1>() as u32,
        flags: 0,
        request_id: value.request_id(),
        request_index: checked_u64(value.request_index(), "device-read request index")?,
        source_window: window_to_c(value.window()),
        status: value.status() as u32,
        raw_backend_status_known: u32::from(value.raw_backend_status().is_some()),
        raw_backend_status: value.raw_backend_status().unwrap_or(0),
        reserved0: 0,
        output_bytes: checked_u64(value.output_bytes(), "device-read output bytes")?,
        reserved: [0; 4],
    })
}

#[cfg(feature = "nvtiff")]
fn pending_result_value(
    specification: DeviceReadRequestSpec,
    index: usize,
) -> Result<CDeviceReadResultV1> {
    let destination = specification.destination();
    let logical_bytes = destination
        .width()
        .checked_mul(destination.height())
        .and_then(|value| value.checked_mul(destination.bands()))
        .and_then(|value| value.checked_mul(destination.dtype().size()))
        .ok_or_else(|| Error::ResourceLimit("device-read logical output bytes overflow".into()))?;
    Ok(CDeviceReadResultV1 {
        abi_size: std::mem::size_of::<CDeviceReadResultV1>() as u32,
        flags: 0,
        request_id: specification.request_id(),
        request_index: checked_u64(index, "device-read request index")?,
        source_window: window_to_c(specification.window()),
        status: DeviceReadStatus::Pending as u32,
        raw_backend_status_known: 0,
        raw_backend_status: 0,
        reserved0: 0,
        output_bytes: checked_u64(logical_bytes, "device-read output bytes")?,
        reserved: [0; 4],
    })
}

#[cfg(feature = "nvtiff")]
fn plan_info_value(plan: &DeviceReadPlan) -> Result<CDeviceReadPlanInfoV1> {
    Ok(CDeviceReadPlanInfoV1 {
        abi_size: std::mem::size_of::<CDeviceReadPlanInfoV1>() as u32,
        flags: 0,
        backend_policy: plan.backend_policy() as u32,
        planned_backend: plan.backend_policy() as u32,
        output_residency: c_residency(Residency::CudaDevice),
        output_layout_detail: c_layout_detail(crate::memory::Layout::PitchedBip),
        has_fallback: 0,
        caller_output_charged_to_admission: 1,
        request_count: checked_u64(plan.specifications().len(), "device-read request count")?,
        logical_output_bytes: checked_u64(plan.logical_output_bytes(), "logical output bytes")?,
        addressed_output_bytes: checked_u64(
            plan.addressed_output_bytes(),
            "addressed output bytes",
        )?,
        caller_output_capacity_bytes: checked_u64(
            plan.caller_output_capacity_bytes(),
            "caller output capacity",
        )?,
        caller_output_allocation_calls: 0,
        conversion_bytes: 0,
        plan_construction_time_ns: plan.planning_time_ns(),
        reserved: [0; 4],
    })
}

#[cfg(feature = "nvtiff")]
fn prepare_receipt_value(prepared: &DeviceReadPrepared) -> Result<CDeviceReadPrepareReceiptV1> {
    let plan = prepared.plan();
    let (device, pinned) = prepared.memory_resource_info()?;
    Ok(CDeviceReadPrepareReceiptV1 {
        abi_size: std::mem::size_of::<CDeviceReadPrepareReceiptV1>() as u32,
        flags: 0,
        backend: plan.backend_policy() as u32,
        output_residency: c_residency(Residency::CudaDevice),
        output_layout_detail: c_layout_detail(crate::memory::Layout::PitchedBip),
        has_fallback: 0,
        caller_output_charged_to_admission: 1,
        reserved0: 0,
        context: checked_u64(prepared.context(), "CUDA context")?,
        stream: checked_u64(prepared.stream(), "CUDA stream")?,
        request_count: checked_u64(plan.specifications().len(), "device-read request count")?,
        logical_output_bytes: checked_u64(plan.logical_output_bytes(), "logical output bytes")?,
        addressed_output_bytes: checked_u64(
            plan.addressed_output_bytes(),
            "addressed output bytes",
        )?,
        caller_output_capacity_bytes: checked_u64(
            plan.caller_output_capacity_bytes(),
            "caller output capacity",
        )?,
        conversion_bytes: 0,
        admission_bytes: checked_u64(prepared.admission_bytes(), "admission bytes")?,
        admission_alignment_bytes: checked_u64(
            prepared.admission_alignment_bytes(),
            "admission alignment",
        )?,
        plan_construction_time_ns: plan.planning_time_ns(),
        backend_prepare_time_ns: prepared.backend_prepare_time_ns(),
        device_resource: memory_resource_info_value(device),
        pinned_resource: memory_resource_info_value(pinned),
        reserved: [0; 4],
    })
}

#[cfg(feature = "nvtiff")]
fn pool_info_value(value: DeviceReadPoolInfo) -> Result<CDeviceReadPoolInfoV1> {
    let admission = value.admission();
    Ok(CDeviceReadPoolInfoV1 {
        abi_size: std::mem::size_of::<CDeviceReadPoolInfoV1>() as u32,
        flags: 0,
        backend: DeviceReadBackendPolicy::NvTiff as u32,
        selection_policy: value.policy() as u32,
        default_selection: 0,
        retained_capacity_accounting_is_exact: 1,
        prepared_retained_accounting_is_exact: 1,
        reserved0: 0,
        context: checked_u64(value.context(), "decoder-pool CUDA context")?,
        device_ordinal: value.device_ordinal(),
        reserved1: 0,
        decoder_count: checked_u64(value.decoder_count(), "decoder count")?,
        available_decoders: checked_u64(value.available_decoders(), "available decoders")?,
        live_executions: checked_u64(value.live_executions(), "live executions")?,
        live_executions_high_water: checked_u64(
            value.live_executions_high_water(),
            "live-execution high water",
        )?,
        retained_capacity_limit_bytes: checked_u64(
            value.retained_capacity_limit_bytes(),
            "retained-capacity limit",
        )?,
        retained_capacity_bytes: checked_u64(value.retained_capacity_bytes(), "retained capacity")?,
        prepared_retained_bytes: checked_u64(
            value.prepared_retained_bytes(),
            "prepared retained bytes",
        )?,
        preparation_time_ns: value.preparation_time_ns(),
        submission_requests: value.submission_requests(),
        acquired_submissions: value.acquired_submissions(),
        would_block_submissions: value.would_block_submissions(),
        admission_capacity_bytes: checked_u64(admission.capacity_bytes, "admission capacity")?,
        admission_current_bytes: checked_u64(admission.current_bytes, "admission current bytes")?,
        admission_peak_bytes: checked_u64(admission.peak_bytes, "admission peak bytes")?,
        admission_would_block: admission.would_block,
        reserved: [0; 4],
    })
}

#[cfg(feature = "nvtiff")]
fn pool_receipt_value(value: DeviceReadPoolSelectionReceipt) -> Result<CDeviceReadPoolReceiptV1> {
    Ok(CDeviceReadPoolReceiptV1 {
        abi_size: std::mem::size_of::<CDeviceReadPoolReceiptV1>() as u32,
        flags: 0,
        selection_policy: value.policy() as u32,
        default_selection: 0,
        decoder_index: checked_u64(value.decoder_index(), "decoder index")?,
        decoder_count: checked_u64(value.decoder_count(), "decoder count")?,
        stream: checked_u64(value.stream(), "decoder stream")?,
        retained_capacity_limit_bytes: checked_u64(
            value.retained_capacity_limit_bytes(),
            "retained-capacity limit",
        )?,
        retained_capacity_bytes: checked_u64(value.retained_capacity_bytes(), "retained capacity")?,
        prepared_retained_bytes: checked_u64(
            value.prepared_retained_bytes(),
            "prepared retained bytes",
        )?,
        reserved: [0; 4],
    })
}

#[cfg(feature = "nvtiff")]
fn receipt_value(
    receipt: DeviceReadReceipt,
    host_submission_time_ns: u64,
) -> Result<CDeviceReadReceiptV1> {
    let (support_probe_time_ns_known, support_probe_time_ns) =
        optional_u64(receipt.support_probe_time_ns());
    let (device_execution_time_ns_known, device_execution_time_ns) =
        optional_u64(receipt.device_execution_time_ns());
    let (enqueue_to_wait_time_ns_known, enqueue_to_wait_time_ns) =
        optional_u64(receipt.enqueue_to_wait_time_ns());
    let (h2d_bytes_known, h2d_bytes) = optional_u64(receipt.h2d_bytes());
    let (d2h_bytes_known, d2h_bytes) = optional_u64(receipt.d2h_bytes());
    let (d2d_bytes_known, d2d_bytes) = optional_u64(receipt.d2d_bytes());
    let (storage_read_bytes_known, storage_read_bytes) = optional_u64(receipt.storage_read_bytes());
    let (foreign_device_bytes_known, foreign_device_bytes) =
        optional_u64(receipt.foreign_device_bytes());
    let (foreign_pinned_bytes_known, foreign_pinned_bytes) =
        optional_u64(receipt.foreign_pinned_bytes());
    let (allocator_bypass_count_known, allocator_bypass_count) =
        optional_u64(receipt.allocator_bypass_count());
    let (device_resource_known, device_resource) =
        optional_memory_resource_info(receipt.device_resource());
    let (pinned_resource_known, pinned_resource) =
        optional_memory_resource_info(receipt.pinned_resource());
    Ok(CDeviceReadReceiptV1 {
        abi_size: std::mem::size_of::<CDeviceReadReceiptV1>() as u32,
        flags: 0,
        backend: receipt.backend() as u32,
        output_residency: c_residency(receipt.output_residency()),
        output_layout_detail: c_layout_detail(receipt.output_layout_detail()),
        has_fallback: u32::from(receipt.has_fallback()),
        device_complete: u32::from(receipt.device_complete()),
        caller_output_charged_to_admission: u32::from(receipt.caller_output_charged_to_admission()),
        context: checked_u64(receipt.context(), "CUDA context")?,
        stream: checked_u64(receipt.stream(), "CUDA stream")?,
        request_count: checked_u64(receipt.request_count(), "device-read request count")?,
        support_probe_calls: checked_u64(receipt.support_probe_calls(), "support-probe calls")?,
        decode_calls: checked_u64(receipt.decode_calls(), "decode calls")?,
        subbatch_count: checked_u64(receipt.subbatch_count(), "subbatch count")?,
        logical_output_bytes: checked_u64(receipt.logical_output_bytes(), "logical output bytes")?,
        addressed_output_bytes: checked_u64(
            receipt.addressed_output_bytes(),
            "addressed output bytes",
        )?,
        caller_output_capacity_bytes: checked_u64(
            receipt.caller_output_capacity_bytes(),
            "caller output capacity",
        )?,
        caller_output_allocation_calls: checked_u64(
            receipt.caller_output_allocation_calls(),
            "caller output allocation calls",
        )?,
        conversion_bytes: checked_u64(receipt.conversion_bytes(), "conversion bytes")?,
        admission_bytes: checked_u64(receipt.admission_bytes(), "admission bytes")?,
        admission_alignment_bytes: checked_u64(
            receipt.admission_alignment_bytes(),
            "admission alignment",
        )?,
        plan_construction_time_ns: receipt.plan_construction_time_ns(),
        backend_prepare_time_ns: receipt.backend_prepare_time_ns(),
        host_submission_time_ns,
        support_probe_time_ns_known,
        device_execution_time_ns_known,
        enqueue_to_wait_time_ns_known,
        h2d_bytes_known,
        d2h_bytes_known,
        d2d_bytes_known,
        storage_read_bytes_known,
        foreign_device_bytes_known,
        foreign_pinned_bytes_known,
        allocator_bypass_count_known,
        device_resource_known,
        pinned_resource_known,
        support_probe_time_ns,
        device_execution_time_ns,
        enqueue_to_wait_time_ns,
        h2d_bytes,
        d2h_bytes,
        d2d_bytes,
        storage_read_bytes,
        foreign_device_bytes,
        foreign_pinned_bytes,
        allocator_bypass_count,
        device_resource,
        pinned_resource,
        reserved: [0; 4],
    })
}

#[cfg(feature = "nvtiff")]
unsafe fn result_slice_mut<'a>(
    output: *mut CDeviceReadResultV1,
    capacity: usize,
    required: usize,
) -> Result<&'a mut [CDeviceReadResultV1]> {
    if output.is_null() {
        return Err(Error::InvalidArgument(
            "device-read result array is null".into(),
        ));
    }
    if capacity < required
        || capacity > isize::MAX as usize / std::mem::size_of::<CDeviceReadResultV1>()
    {
        return Err(Error::Buffer(format!(
            "device-read result capacity {capacity} is invalid for {required} requests"
        )));
    }
    let values = unsafe { slice::from_raw_parts_mut(output, capacity) };
    for value in values.iter() {
        validate_v1_header(
            value.abi_size,
            std::mem::size_of::<CDeviceReadResultV1>(),
            value.flags,
            "device_read_result_v1",
        )?;
        if value.reserved0 != 0 {
            return Err(Error::InvalidArgument(
                "device_read_result_v1.reserved0 must be zero".into(),
            ));
        }
        validate_zero_reserved(&value.reserved, "device_read_result_v1")?;
    }
    Ok(values)
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_dataset_plan_device_reads_v1(
    dataset: *const super::super::NativeRasterSource,
    specifications: *const CDeviceReadRequestSpecV1,
    specification_count: usize,
    policy: *const CDeviceReadBackendPolicyV1,
    output: *mut *mut CDeviceReadPlan,
    error: *mut CError,
) -> u32 {
    if raw_ranges_overlap(specifications, specification_count, output, 1)
        || raw_ranges_overlap(policy, 1, output, 1)
        || raw_ranges_overlap(dataset, 1, output, 1)
        || raw_ranges_overlap(error, 1, output, 1)
        || raw_ranges_overlap(error, 1, specifications, specification_count)
        || raw_ranges_overlap(error, 1, policy, 1)
        || raw_ranges_overlap(error, 1, dataset, 1)
    {
        return Code::InvalidArgument as u32;
    }
    if let Some(output) = unsafe { output.as_mut() } {
        *output = ptr::null_mut();
    }
    call(error, || {
        #[cfg(feature = "nvtiff")]
        {
            if output.is_null() || dataset.is_null() || policy.is_null() {
                return Err(Error::InvalidArgument(
                    "device-read plan requires non-null dataset, policy, and output".into(),
                ));
            }
            if specification_count == 0
                || specifications.is_null()
                || specification_count
                    > isize::MAX as usize / std::mem::size_of::<CDeviceReadRequestSpecV1>()
            {
                return Err(Error::InvalidArgument(
                    "device-read request-spec array is null, empty, or too large".into(),
                ));
            }
            let source = unsafe { &*dataset };
            let c_specs = unsafe { slice::from_raw_parts(specifications, specification_count) };
            let mut specs = Vec::new();
            specs.try_reserve_exact(specification_count).map_err(|_| {
                Error::ResourceLimit("reserve device-read request specifications".into())
            })?;
            for value in c_specs {
                specs.push(request_spec_from_c(value)?);
            }
            let policy = policy_from_c(unsafe { &*policy })?;
            let dataset = Arc::new(crate::io::Dataset::open(source.path())?);
            let plan = Arc::new(DeviceReadPlan::from_dataset(dataset, specs, policy)?);
            unsafe { *output = Box::into_raw(try_box(CDeviceReadPlan { plan })?) };
            Ok(())
        }
        #[cfg(not(feature = "nvtiff"))]
        {
            let _ = (dataset, specifications, specification_count, policy, output);
            Err(Error::Unsupported(
                "device-read planning requires the nvtiff feature".into(),
            ))
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_device_read_plan_get_info_v1(
    plan: *const CDeviceReadPlan,
    output: *mut CDeviceReadPlanInfoV1,
    error: *mut CError,
) -> u32 {
    if raw_ranges_overlap(plan, 1, output, 1)
        || raw_ranges_overlap(error, 1, plan, 1)
        || raw_ranges_overlap(error, 1, output, 1)
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        #[cfg(feature = "nvtiff")]
        {
            let plan = unsafe { plan.as_ref() }
                .ok_or_else(|| Error::InvalidArgument("device-read plan is null".into()))?;
            let value = unsafe { output.as_ref() }
                .ok_or_else(|| Error::InvalidArgument("device-read plan info is null".into()))?;
            validate_output(
                output,
                value.abi_size,
                value.flags,
                &value.reserved,
                "device_read_plan_info_v1",
            )?;
            let replacement = plan_info_value(plan.plan.as_ref())?;
            unsafe { *output = replacement };
            Ok(())
        }
        #[cfg(not(feature = "nvtiff"))]
        {
            let _ = (plan, output);
            Err(Error::Unsupported(
                "device-read planning requires the nvtiff feature".into(),
            ))
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_device_read_plan_explain_v1(
    plan: *const CDeviceReadPlan,
    buffer: *mut c_char,
    capacity: usize,
    required: *mut usize,
    error: *mut CError,
) -> u32 {
    if raw_ranges_overlap(plan, 1, buffer, capacity)
        || raw_ranges_overlap(plan, 1, required, 1)
        || raw_ranges_overlap(buffer, capacity, required, 1)
        || raw_ranges_overlap(error, 1, plan, 1)
        || raw_ranges_overlap(error, 1, buffer, capacity)
        || raw_ranges_overlap(error, 1, required, 1)
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        #[cfg(feature = "nvtiff")]
        {
            let plan = unsafe { plan.as_ref() }
                .ok_or_else(|| Error::InvalidArgument("device-read plan is null".into()))?;
            unsafe { write_string(&plan.plan.explain_json(), buffer, capacity, required) }
        }
        #[cfg(not(feature = "nvtiff"))]
        {
            let _ = (plan, buffer, capacity, required);
            Err(Error::Unsupported(
                "device-read planning requires the nvtiff feature".into(),
            ))
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_device_read_plan_prepare_v1(
    plan: *const CDeviceReadPlan,
    stream: usize,
    options: *const CDeviceReadPrepareOptionsV1,
    output: *mut *mut CDeviceReadPrepared,
    receipt: *mut CDeviceReadPrepareReceiptV1,
    error: *mut CError,
) -> u32 {
    if raw_ranges_overlap(plan, 1, output, 1)
        || raw_ranges_overlap(options, 1, output, 1)
        || raw_ranges_overlap(receipt, 1, output, 1)
        || raw_ranges_overlap(error, 1, plan, 1)
        || raw_ranges_overlap(error, 1, options, 1)
        || raw_ranges_overlap(error, 1, output, 1)
        || raw_ranges_overlap(error, 1, receipt, 1)
        || raw_ranges_overlap(receipt, 1, plan, 1)
        || raw_ranges_overlap(receipt, 1, options, 1)
    {
        return Code::InvalidArgument as u32;
    }
    if let Some(output) = unsafe { output.as_mut() } {
        *output = ptr::null_mut();
    }
    call(error, || {
        #[cfg(feature = "nvtiff")]
        {
            if output.is_null() {
                return Err(Error::InvalidArgument(
                    "device-read prepared output is null".into(),
                ));
            }
            let plan = unsafe { plan.as_ref() }
                .ok_or_else(|| Error::InvalidArgument("device-read plan is null".into()))?;
            let options = unsafe { options.as_ref() }.ok_or_else(|| {
                Error::InvalidArgument("device-read prepare options are null".into())
            })?;
            validate_v1_header(
                options.abi_size,
                std::mem::size_of::<CDeviceReadPrepareOptionsV1>(),
                options.flags,
                "device_read_prepare_options_v1",
            )?;
            validate_zero_reserved(&options.reserved, "device_read_prepare_options_v1")?;
            let receipt_header = unsafe { receipt.as_ref() }.ok_or_else(|| {
                Error::InvalidArgument("device-read prepare receipt is null".into())
            })?;
            validate_output(
                receipt,
                receipt_header.abi_size,
                receipt_header.flags,
                &receipt_header.reserved,
                "device_read_prepare_receipt_v1",
            )?;
            let device =
                unsafe { super::super::memory::clone_memory_resource(options.device_resource)? };
            let pinned =
                unsafe { super::super::memory::clone_memory_resource(options.pinned_resource)? };
            let admission =
                unsafe { super::super::memory::clone_memory_admission(options.admission)? };
            let prepared = unsafe {
                plan.plan.prepare(
                    stream,
                    DeviceReadPrepareOptions::new(device, pinned, admission),
                )?
            };
            let receipt_value = prepare_receipt_value(&prepared)?;
            let owner = try_box(CDeviceReadPrepared { prepared })?;
            unsafe {
                *receipt = receipt_value;
                *output = Box::into_raw(owner);
            }
            Ok(())
        }
        #[cfg(not(feature = "nvtiff"))]
        {
            let _ = (plan, stream, options, output, receipt);
            Err(Error::Unsupported(
                "device-read preparation requires the nvtiff feature".into(),
            ))
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_device_read_plan_prepare_pool_v1(
    plan: *const CDeviceReadPlan,
    options: *const CDeviceReadPoolOptionsV1,
    output: *mut *mut CDeviceReadPool,
    info: *mut CDeviceReadPoolInfoV1,
    error: *mut CError,
) -> u32 {
    if raw_ranges_overlap(plan, 1, output, 1)
        || raw_ranges_overlap(options, 1, output, 1)
        || raw_ranges_overlap(info, 1, output, 1)
        || raw_ranges_overlap(error, 1, output, 1)
        || raw_ranges_overlap(error, 1, info, 1)
        || raw_ranges_overlap(error, 1, plan, 1)
        || raw_ranges_overlap(error, 1, options, 1)
    {
        return Code::InvalidArgument as u32;
    }
    if let Some(output) = unsafe { output.as_mut() } {
        *output = ptr::null_mut();
    }
    call(error, || {
        #[cfg(feature = "nvtiff")]
        {
            if output.is_null() {
                return Err(Error::InvalidArgument(
                    "device-read decoder-pool output is null".into(),
                ));
            }
            let plan = unsafe { plan.as_ref() }
                .ok_or_else(|| Error::InvalidArgument("device-read plan is null".into()))?;
            let options = unsafe { options.as_ref() }.ok_or_else(|| {
                Error::InvalidArgument("device-read decoder-pool options are null".into())
            })?;
            validate_v1_header(
                options.abi_size,
                std::mem::size_of::<CDeviceReadPoolOptionsV1>(),
                options.flags,
                "device_read_pool_options_v1",
            )?;
            validate_zero_reserved(&options.reserved, "device_read_pool_options_v1")?;
            if options.reserved0 != 0 {
                return Err(Error::InvalidArgument(
                    "device_read_pool_options_v1.reserved0 must be zero".into(),
                ));
            }
            let info_header = unsafe { info.as_ref() }.ok_or_else(|| {
                Error::InvalidArgument("device-read decoder-pool info is null".into())
            })?;
            validate_output(
                info,
                info_header.abi_size,
                info_header.flags,
                &info_header.reserved,
                "device_read_pool_info_v1",
            )?;
            if info_header.reserved0 != 0 || info_header.reserved1 != 0 {
                return Err(Error::InvalidArgument(
                    "device_read_pool_info_v1 reserved fields must be zero".into(),
                ));
            }
            let count = checked_usize(options.member_count, "decoder-pool member count")?;
            if count == 0
                || options.members.is_null()
                || count > isize::MAX as usize / std::mem::size_of::<CDeviceReadPoolMemberV1>()
            {
                return Err(Error::InvalidArgument(
                    "device-read decoder-pool member array is invalid".into(),
                ));
            }
            if raw_ranges_overlap(options.members, count, output, 1)
                || raw_ranges_overlap(options.members, count, info, 1)
                || raw_ranges_overlap(error, 1, options.members, count)
            {
                return Err(Error::InvalidArgument(
                    "device-read decoder-pool arguments overlap".into(),
                ));
            }
            let policy = match options.selection_policy {
                1 => DeviceReadPoolPolicy::ExplicitRoundRobin,
                other => {
                    return Err(Error::InvalidArgument(format!(
                        "unknown device-read decoder-pool policy {other}"
                    )))
                }
            };
            let c_members = unsafe { slice::from_raw_parts(options.members, count) };
            let mut members = Vec::new();
            members
                .try_reserve_exact(count)
                .map_err(|_| Error::ResourceLimit("reserve decoder-pool members".into()))?;
            for (index, member) in c_members.iter().enumerate() {
                validate_v1_header(
                    member.abi_size,
                    std::mem::size_of::<CDeviceReadPoolMemberV1>(),
                    member.flags,
                    "device_read_pool_member_v1",
                )?;
                validate_zero_reserved(&member.reserved, "device_read_pool_member_v1")?;
                let stream = checked_usize(member.stream, "decoder-pool stream")?;
                let device =
                    unsafe { super::super::memory::clone_memory_resource(member.device_resource)? };
                let pinned =
                    unsafe { super::super::memory::clone_memory_resource(member.pinned_resource)? };
                if member.device_resource.is_null() || member.pinned_resource.is_null() {
                    return Err(Error::InvalidArgument(format!(
                        "device-read decoder-pool member {index} resource is null"
                    )));
                }
                members.push(DeviceReadPoolMember::new(stream, device, pinned));
            }
            let admission =
                unsafe { super::super::memory::clone_memory_admission(options.admission)? };
            let retained_limit = checked_usize(
                options.retained_capacity_limit_bytes,
                "decoder-pool retained-capacity limit",
            )?;
            let pool = unsafe {
                plan.plan.prepare_pool(DeviceReadPoolPrepareOptions::new(
                    members,
                    admission,
                    policy,
                    retained_limit,
                )?)?
            };
            let info_value = pool_info_value(pool.info()?)?;
            let owner = try_box(CDeviceReadPool { pool })?;
            unsafe {
                *info = info_value;
                *output = Box::into_raw(owner);
            }
            Ok(())
        }
        #[cfg(not(feature = "nvtiff"))]
        {
            let _ = (plan, options, output, info);
            Err(Error::Unsupported(
                "device-read decoder pools require the nvtiff feature".into(),
            ))
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_device_read_pool_get_info_v1(
    pool: *const CDeviceReadPool,
    info: *mut CDeviceReadPoolInfoV1,
    error: *mut CError,
) -> u32 {
    if raw_ranges_overlap(pool, 1, info, 1)
        || raw_ranges_overlap(error, 1, pool, 1)
        || raw_ranges_overlap(error, 1, info, 1)
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        #[cfg(feature = "nvtiff")]
        {
            let pool = unsafe { pool.as_ref() }
                .ok_or_else(|| Error::InvalidArgument("device-read decoder pool is null".into()))?;
            let header = unsafe { info.as_ref() }.ok_or_else(|| {
                Error::InvalidArgument("device-read decoder-pool info is null".into())
            })?;
            validate_output(
                info,
                header.abi_size,
                header.flags,
                &header.reserved,
                "device_read_pool_info_v1",
            )?;
            if header.reserved0 != 0 || header.reserved1 != 0 {
                return Err(Error::InvalidArgument(
                    "device_read_pool_info_v1 reserved fields must be zero".into(),
                ));
            }
            unsafe { *info = pool_info_value(pool.pool.info()?)? };
            Ok(())
        }
        #[cfg(not(feature = "nvtiff"))]
        {
            let _ = (pool, info);
            Err(Error::Unsupported(
                "device-read decoder pools require the nvtiff feature".into(),
            ))
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_device_read_pool_configure_default_v1(
    pool: *const CDeviceReadPool,
    error: *mut CError,
) -> u32 {
    call(error, || {
        #[cfg(feature = "nvtiff")]
        {
            pool.as_ref()
                .ok_or_else(|| Error::InvalidArgument("device-read pool is null".into()))?
                .pool
                .configure_default()
        }
        #[cfg(not(feature = "nvtiff"))]
        {
            let _ = pool;
            Err(Error::Unsupported(
                "device-read pools require nvtiff".into(),
            ))
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_device_read_pool_explain_v1(
    pool: *const CDeviceReadPool,
    buffer: *mut c_char,
    capacity: usize,
    required: *mut usize,
    error: *mut CError,
) -> u32 {
    if raw_ranges_overlap(pool, 1, buffer, capacity)
        || raw_ranges_overlap(pool, 1, required, 1)
        || raw_ranges_overlap(buffer, capacity, required, 1)
        || raw_ranges_overlap(error, 1, pool, 1)
        || raw_ranges_overlap(error, 1, buffer, capacity)
        || raw_ranges_overlap(error, 1, required, 1)
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        #[cfg(feature = "nvtiff")]
        {
            let pool = unsafe { pool.as_ref() }
                .ok_or_else(|| Error::InvalidArgument("device-read decoder pool is null".into()))?;
            unsafe { write_string(&pool.pool.explain_json()?, buffer, capacity, required) }
        }
        #[cfg(not(feature = "nvtiff"))]
        {
            let _ = (pool, buffer, capacity, required);
            Err(Error::Unsupported(
                "device-read decoder pools require the nvtiff feature".into(),
            ))
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_device_read_prepared_enqueue_v1(
    prepared: *const CDeviceReadPrepared,
    requests: *const CDeviceReadRequestV1,
    request_count: usize,
    results: *mut CDeviceReadResultV1,
    result_capacity: usize,
    receipt: *mut CDeviceReadReceiptV1,
    output: *mut *mut CDeviceReadExecution,
    error: *mut CError,
) -> u32 {
    #[cfg(feature = "nvtiff")]
    let started = Instant::now();
    if raw_ranges_overlap(requests, request_count, results, result_capacity)
        || raw_ranges_overlap(prepared, 1, requests, request_count)
        || raw_ranges_overlap(prepared, 1, results, result_capacity)
        || raw_ranges_overlap(prepared, 1, receipt, 1)
        || raw_ranges_overlap(prepared, 1, output, 1)
        || raw_ranges_overlap(requests, request_count, receipt, 1)
        || raw_ranges_overlap(requests, request_count, output, 1)
        || raw_ranges_overlap(results, result_capacity, receipt, 1)
        || raw_ranges_overlap(results, result_capacity, output, 1)
        || raw_ranges_overlap(receipt, 1, output, 1)
        || raw_ranges_overlap(error, 1, requests, request_count)
        || raw_ranges_overlap(error, 1, results, result_capacity)
        || raw_ranges_overlap(error, 1, receipt, 1)
        || raw_ranges_overlap(error, 1, output, 1)
        || raw_ranges_overlap(error, 1, prepared, 1)
    {
        return Code::InvalidArgument as u32;
    }
    if let Some(output) = unsafe { output.as_mut() } {
        *output = ptr::null_mut();
    }
    call(error, || {
        #[cfg(feature = "nvtiff")]
        {
            if output.is_null() || prepared.is_null() || requests.is_null() {
                return Err(Error::InvalidArgument(
                    "device-read enqueue requires non-null prepared, requests, and output".into(),
                ));
            }
            let prepared = unsafe { &*prepared };
            let expected = prepared.prepared.plan().specifications().len();
            if request_count != expected
                || request_count > isize::MAX as usize / std::mem::size_of::<CDeviceReadRequestV1>()
            {
                return Err(Error::InvalidArgument(format!(
                    "device-read enqueue received {request_count} requests, expected {expected}"
                )));
            }
            let receipt_header = unsafe { receipt.as_ref() }
                .ok_or_else(|| Error::InvalidArgument("device-read receipt is null".into()))?;
            validate_output(
                receipt,
                receipt_header.abi_size,
                receipt_header.flags,
                &receipt_header.reserved,
                "device_read_receipt_v1",
            )?;
            let result_output = unsafe { result_slice_mut(results, result_capacity, expected)? };
            let c_requests = unsafe { slice::from_raw_parts(requests, request_count) };
            validate_request_ranges(c_requests)?;
            let mut native_requests = Vec::new();
            native_requests
                .try_reserve_exact(request_count)
                .map_err(|_| Error::ResourceLimit("reserve device-read requests".into()))?;
            for request in c_requests {
                native_requests.push(request_from_c(request)?);
            }
            let mut initial = Vec::new();
            initial
                .try_reserve_exact(expected)
                .map_err(|_| Error::ResourceLimit("reserve device-read initial results".into()))?;
            for (index, specification) in prepared
                .prepared
                .plan()
                .specifications()
                .iter()
                .copied()
                .enumerate()
            {
                initial.push(pending_result_value(specification, index)?);
            }
            result_output[..expected].copy_from_slice(&initial);
            match unsafe { prepared.prepared.enqueue(native_requests) } {
                Ok(execution) => {
                    let current = execution
                        .results()
                        .iter()
                        .map(result_value)
                        .collect::<Result<Vec<_>>>()?;
                    let mut receipt_value = receipt_value(execution.receipt()?, 0)?;
                    let mut owner = try_box(CDeviceReadExecution {
                        execution,
                        host_submission_time_ns: 0,
                    })?;
                    let host_submission_time_ns =
                        started.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64;
                    receipt_value.host_submission_time_ns = host_submission_time_ns;
                    owner.host_submission_time_ns = host_submission_time_ns;
                    owner
                        .execution
                        .set_host_submission_time_ns(host_submission_time_ns);
                    result_output[..expected].copy_from_slice(&current);
                    unsafe {
                        *receipt = receipt_value;
                        *output = Box::into_raw(owner);
                    }
                    Ok(())
                }
                Err(submission) => {
                    let status = submission.status() as u32;
                    let raw = submission.raw_backend_status();
                    for value in &mut result_output[..expected] {
                        value.status = status;
                        value.raw_backend_status_known = u32::from(raw.is_some());
                        value.raw_backend_status = raw.unwrap_or(0);
                    }
                    Err(submission.into_source())
                }
            }
        }
        #[cfg(not(feature = "nvtiff"))]
        {
            let _ = (
                prepared,
                requests,
                request_count,
                results,
                result_capacity,
                receipt,
                output,
            );
            Err(Error::Unsupported(
                "device-read enqueue requires the nvtiff feature".into(),
            ))
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_device_read_pool_enqueue_v1(
    pool: *const CDeviceReadPool,
    requests: *const CDeviceReadRequestV1,
    request_count: usize,
    results: *mut CDeviceReadResultV1,
    result_capacity: usize,
    receipt: *mut CDeviceReadReceiptV1,
    pool_receipt: *mut CDeviceReadPoolReceiptV1,
    output: *mut *mut CDeviceReadExecution,
    error: *mut CError,
) -> u32 {
    #[cfg(feature = "nvtiff")]
    let started = Instant::now();
    if raw_ranges_overlap(requests, request_count, results, result_capacity)
        || raw_ranges_overlap(pool, 1, requests, request_count)
        || raw_ranges_overlap(pool, 1, results, result_capacity)
        || raw_ranges_overlap(pool, 1, receipt, 1)
        || raw_ranges_overlap(pool, 1, pool_receipt, 1)
        || raw_ranges_overlap(pool, 1, output, 1)
        || raw_ranges_overlap(requests, request_count, receipt, 1)
        || raw_ranges_overlap(requests, request_count, pool_receipt, 1)
        || raw_ranges_overlap(requests, request_count, output, 1)
        || raw_ranges_overlap(results, result_capacity, receipt, 1)
        || raw_ranges_overlap(results, result_capacity, pool_receipt, 1)
        || raw_ranges_overlap(results, result_capacity, output, 1)
        || raw_ranges_overlap(receipt, 1, pool_receipt, 1)
        || raw_ranges_overlap(receipt, 1, output, 1)
        || raw_ranges_overlap(pool_receipt, 1, output, 1)
        || raw_ranges_overlap(error, 1, requests, request_count)
        || raw_ranges_overlap(error, 1, results, result_capacity)
        || raw_ranges_overlap(error, 1, receipt, 1)
        || raw_ranges_overlap(error, 1, pool_receipt, 1)
        || raw_ranges_overlap(error, 1, output, 1)
        || raw_ranges_overlap(error, 1, pool, 1)
    {
        return Code::InvalidArgument as u32;
    }
    if let Some(output) = unsafe { output.as_mut() } {
        *output = ptr::null_mut();
    }
    call(error, || {
        #[cfg(feature = "nvtiff")]
        {
            if output.is_null() || pool.is_null() || requests.is_null() {
                return Err(Error::InvalidArgument(
                    "device-read pool enqueue requires non-null pool, requests, and output".into(),
                ));
            }
            let pool = unsafe { &*pool };
            let expected = pool.pool.plan().specifications().len();
            if request_count != expected
                || request_count > isize::MAX as usize / std::mem::size_of::<CDeviceReadRequestV1>()
            {
                return Err(Error::InvalidArgument(format!(
                    "device-read pool enqueue received {request_count} requests, expected {expected}"
                )));
            }
            let receipt_header = unsafe { receipt.as_ref() }
                .ok_or_else(|| Error::InvalidArgument("device-read receipt is null".into()))?;
            validate_output(
                receipt,
                receipt_header.abi_size,
                receipt_header.flags,
                &receipt_header.reserved,
                "device_read_receipt_v1",
            )?;
            let pool_receipt_header = unsafe { pool_receipt.as_ref() }
                .ok_or_else(|| Error::InvalidArgument("device-read pool receipt is null".into()))?;
            validate_output(
                pool_receipt,
                pool_receipt_header.abi_size,
                pool_receipt_header.flags,
                &pool_receipt_header.reserved,
                "device_read_pool_receipt_v1",
            )?;
            let result_output = unsafe { result_slice_mut(results, result_capacity, expected)? };
            let c_requests = unsafe { slice::from_raw_parts(requests, request_count) };
            validate_request_ranges(c_requests)?;
            let mut native_requests = Vec::new();
            native_requests
                .try_reserve_exact(request_count)
                .map_err(|_| Error::ResourceLimit("reserve device-read pool requests".into()))?;
            for request in c_requests {
                native_requests.push(request_from_c(request)?);
            }
            let mut initial = Vec::new();
            initial.try_reserve_exact(expected).map_err(|_| {
                Error::ResourceLimit("reserve device-read pool initial results".into())
            })?;
            for (index, specification) in pool
                .pool
                .plan()
                .specifications()
                .iter()
                .copied()
                .enumerate()
            {
                initial.push(pending_result_value(specification, index)?);
            }
            result_output[..expected].copy_from_slice(&initial);
            match unsafe { pool.pool.enqueue(native_requests) } {
                Ok(execution) => {
                    let selection = execution.pool_selection().ok_or_else(|| {
                        Error::Internal("pool execution omitted its selection receipt".into())
                    })?;
                    let current = execution
                        .results()
                        .iter()
                        .map(result_value)
                        .collect::<Result<Vec<_>>>()?;
                    let mut receipt_value = receipt_value(execution.receipt()?, 0)?;
                    let pool_receipt_value = pool_receipt_value(selection)?;
                    let mut owner = try_box(CDeviceReadExecution {
                        execution,
                        host_submission_time_ns: 0,
                    })?;
                    let host_submission_time_ns =
                        started.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64;
                    receipt_value.host_submission_time_ns = host_submission_time_ns;
                    owner.host_submission_time_ns = host_submission_time_ns;
                    owner
                        .execution
                        .set_host_submission_time_ns(host_submission_time_ns);
                    result_output[..expected].copy_from_slice(&current);
                    unsafe {
                        *receipt = receipt_value;
                        *pool_receipt = pool_receipt_value;
                        *output = Box::into_raw(owner);
                    }
                    Ok(())
                }
                Err(submission) => {
                    let status = submission.status() as u32;
                    let raw = submission.raw_backend_status();
                    for value in &mut result_output[..expected] {
                        value.status = status;
                        value.raw_backend_status_known = u32::from(raw.is_some());
                        value.raw_backend_status = raw.unwrap_or(0);
                    }
                    Err(submission.into_source())
                }
            }
        }
        #[cfg(not(feature = "nvtiff"))]
        {
            let _ = (
                pool,
                requests,
                request_count,
                results,
                result_capacity,
                receipt,
                pool_receipt,
                output,
            );
            Err(Error::Unsupported(
                "device-read pool enqueue requires the nvtiff feature".into(),
            ))
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_device_read_execution_query_v1(
    execution: *mut CDeviceReadExecution,
    complete: *mut u32,
    error: *mut CError,
) -> u32 {
    if raw_ranges_overlap(execution, 1, complete, 1)
        || raw_ranges_overlap(error, 1, execution, 1)
        || raw_ranges_overlap(error, 1, complete, 1)
    {
        return Code::InvalidArgument as u32;
    }
    if let Some(complete) = unsafe { complete.as_mut() } {
        *complete = 0;
    }
    call(error, || {
        #[cfg(feature = "nvtiff")]
        {
            let execution = unsafe { execution.as_mut() }
                .ok_or_else(|| Error::InvalidArgument("device-read execution is null".into()))?;
            if complete.is_null() {
                return Err(Error::InvalidArgument(
                    "device-read query completion pointer is null".into(),
                ));
            }
            let ready = execution.execution.query()?;
            unsafe { *complete = u32::from(ready) };
            Ok(())
        }
        #[cfg(not(feature = "nvtiff"))]
        {
            let _ = (execution, complete);
            Err(Error::Unsupported(
                "device-read query requires the nvtiff feature".into(),
            ))
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_device_read_execution_wait_v1(
    execution: *mut CDeviceReadExecution,
    results: *mut CDeviceReadResultV1,
    result_capacity: usize,
    receipt: *mut CDeviceReadReceiptV1,
    error: *mut CError,
) -> u32 {
    if raw_ranges_overlap(execution, 1, results, result_capacity)
        || raw_ranges_overlap(execution, 1, receipt, 1)
        || raw_ranges_overlap(results, result_capacity, receipt, 1)
        || raw_ranges_overlap(error, 1, execution, 1)
        || raw_ranges_overlap(error, 1, results, result_capacity)
        || raw_ranges_overlap(error, 1, receipt, 1)
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        #[cfg(feature = "nvtiff")]
        {
            let execution = unsafe { execution.as_mut() }
                .ok_or_else(|| Error::InvalidArgument("device-read execution is null".into()))?;
            let expected = execution.execution.results().len();
            let result_output = unsafe { result_slice_mut(results, result_capacity, expected)? };
            let receipt_header = unsafe { receipt.as_ref() }
                .ok_or_else(|| Error::InvalidArgument("device-read receipt is null".into()))?;
            validate_output(
                receipt,
                receipt_header.abi_size,
                receipt_header.flags,
                &receipt_header.reserved,
                "device_read_receipt_v1",
            )?;
            execution.execution.wait()?;
            let result_values = execution
                .execution
                .results()
                .iter()
                .map(result_value)
                .collect::<Result<Vec<_>>>()?;
            let receipt_value = receipt_value(
                execution.execution.receipt()?,
                execution.host_submission_time_ns,
            )?;
            result_output[..expected].copy_from_slice(&result_values);
            unsafe { *receipt = receipt_value };
            Ok(())
        }
        #[cfg(not(feature = "nvtiff"))]
        {
            let _ = (execution, results, result_capacity, receipt);
            Err(Error::Unsupported(
                "device-read wait requires the nvtiff feature".into(),
            ))
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_device_read_execution_explain_v1(
    execution: *const CDeviceReadExecution,
    buffer: *mut c_char,
    capacity: usize,
    required: *mut usize,
    error: *mut CError,
) -> u32 {
    if raw_ranges_overlap(execution, 1, buffer, capacity)
        || raw_ranges_overlap(execution, 1, required, 1)
        || raw_ranges_overlap(buffer, capacity, required, 1)
        || raw_ranges_overlap(error, 1, execution, 1)
        || raw_ranges_overlap(error, 1, buffer, capacity)
        || raw_ranges_overlap(error, 1, required, 1)
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        #[cfg(feature = "nvtiff")]
        {
            let execution = unsafe { execution.as_ref() }
                .ok_or_else(|| Error::InvalidArgument("device-read execution is null".into()))?;
            unsafe {
                write_string(
                    &execution.execution.explain_json()?,
                    buffer,
                    capacity,
                    required,
                )
            }
        }
        #[cfg(not(feature = "nvtiff"))]
        {
            let _ = (execution, buffer, capacity, required);
            Err(Error::Unsupported(
                "device-read explain requires the nvtiff feature".into(),
            ))
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_device_read_execution_chronology_v1(
    execution: *const CDeviceReadExecution,
    buffer: *mut c_char,
    capacity: usize,
    required: *mut usize,
    error: *mut CError,
) -> u32 {
    if raw_ranges_overlap(execution, 1, buffer, capacity)
        || raw_ranges_overlap(execution, 1, required, 1)
        || raw_ranges_overlap(buffer, capacity, required, 1)
        || raw_ranges_overlap(error, 1, execution, 1)
        || raw_ranges_overlap(error, 1, buffer, capacity)
        || raw_ranges_overlap(error, 1, required, 1)
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        #[cfg(feature = "nvtiff")]
        {
            let execution = unsafe { execution.as_ref() }
                .ok_or_else(|| Error::InvalidArgument("device-read execution is null".into()))?;
            unsafe {
                write_string(
                    &execution.execution.chronology_json()?,
                    buffer,
                    capacity,
                    required,
                )
            }
        }
        #[cfg(not(feature = "nvtiff"))]
        {
            let _ = (execution, buffer, capacity, required);
            Err(Error::Unsupported(
                "device-read chronology requires the nvtiff feature".into(),
            ))
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_device_read_execution_pool_receipt_v1(
    execution: *const CDeviceReadExecution,
    receipt: *mut CDeviceReadPoolReceiptV1,
    error: *mut CError,
) -> u32 {
    if raw_ranges_overlap(execution, 1, receipt, 1)
        || raw_ranges_overlap(error, 1, execution, 1)
        || raw_ranges_overlap(error, 1, receipt, 1)
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        #[cfg(feature = "nvtiff")]
        {
            let execution = unsafe { execution.as_ref() }
                .ok_or_else(|| Error::InvalidArgument("device-read execution is null".into()))?;
            let header = unsafe { receipt.as_ref() }
                .ok_or_else(|| Error::InvalidArgument("device-read pool receipt is null".into()))?;
            validate_output(
                receipt,
                header.abi_size,
                header.flags,
                &header.reserved,
                "device_read_pool_receipt_v1",
            )?;
            let selection = execution.execution.pool_selection().ok_or_else(|| {
                Error::InvalidArgument("device-read execution did not originate from a pool".into())
            })?;
            unsafe { *receipt = pool_receipt_value(selection)? };
            Ok(())
        }
        #[cfg(not(feature = "nvtiff"))]
        {
            let _ = (execution, receipt);
            Err(Error::Unsupported(
                "device-read pool receipts require the nvtiff feature".into(),
            ))
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_device_read_prepared_close_v1(
    prepared: *mut *mut CDeviceReadPrepared,
    error: *mut CError,
) -> u32 {
    if raw_ranges_overlap(prepared, 1, error, 1) {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        if prepared.is_null() {
            return Err(Error::InvalidArgument(
                "device-read prepared owner pointer is null".into(),
            ));
        }
        let owner = unsafe { *prepared };
        if owner.is_null() {
            return Ok(());
        }
        #[cfg(feature = "nvtiff")]
        unsafe {
            (*owner).prepared.close()?;
            release_boxed(owner);
            *prepared = ptr::null_mut();
            Ok(())
        }
        #[cfg(not(feature = "nvtiff"))]
        Err(Error::Unsupported(
            "device-read close requires the nvtiff feature".into(),
        ))
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_device_read_pool_close_v1(
    pool: *mut *mut CDeviceReadPool,
    error: *mut CError,
) -> u32 {
    if raw_ranges_overlap(pool, 1, error, 1) {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        if pool.is_null() {
            return Err(Error::InvalidArgument(
                "device-read decoder-pool owner pointer is null".into(),
            ));
        }
        let owner = unsafe { *pool };
        if owner.is_null() {
            return Ok(());
        }
        #[cfg(feature = "nvtiff")]
        unsafe {
            (*owner).pool.close()?;
            release_boxed(owner);
            *pool = ptr::null_mut();
            Ok(())
        }
        #[cfg(not(feature = "nvtiff"))]
        Err(Error::Unsupported(
            "device-read decoder-pool close requires the nvtiff feature".into(),
        ))
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_device_read_execution_close_v1(
    execution: *mut *mut CDeviceReadExecution,
    error: *mut CError,
) -> u32 {
    if raw_ranges_overlap(execution, 1, error, 1) {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        if execution.is_null() {
            return Err(Error::InvalidArgument(
                "device-read execution owner pointer is null".into(),
            ));
        }
        let owner = unsafe { *execution };
        if owner.is_null() {
            return Ok(());
        }
        #[cfg(feature = "nvtiff")]
        unsafe {
            (*owner).execution.close()?;
            release_boxed(owner);
            *execution = ptr::null_mut();
            Ok(())
        }
        #[cfg(not(feature = "nvtiff"))]
        Err(Error::Unsupported(
            "device-read close requires the nvtiff feature".into(),
        ))
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_device_read_plan_release(plan: *mut CDeviceReadPlan) {
    release_boxed(plan);
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_device_read_plan_close_v1(
    plan: *mut *mut CDeviceReadPlan,
    error: *mut CError,
) -> u32 {
    close_owned_ffi_slot(
        plan,
        error,
        "device-read plan owner slot is null",
        release_boxed,
    )
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_device_read_prepared_release(
    prepared: *mut CDeviceReadPrepared,
) {
    release_boxed(prepared);
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_device_read_pool_release(pool: *mut CDeviceReadPool) {
    release_boxed(pool);
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_device_read_execution_release(
    execution: *mut CDeviceReadExecution,
) {
    release_boxed(execution);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn public_record_sizes_are_stable() {
        assert_eq!(std::mem::size_of::<CDeviceReadBackendPolicyV1>(), 56);
        assert_eq!(std::mem::size_of::<CDeviceReadDestinationSpecV1>(), 104);
        assert_eq!(std::mem::size_of::<CDeviceReadRequestSpecV1>(), 200);
        assert_eq!(std::mem::size_of::<CDeviceReadRequestV1>(), 168);
        assert_eq!(std::mem::size_of::<CDeviceReadResultV1>(), 120);
        assert_eq!(std::mem::size_of::<CDeviceReadPlanInfoV1>(), 120);
        assert_eq!(std::mem::size_of::<CDeviceReadPrepareOptionsV1>(), 64);
        assert_eq!(std::mem::size_of::<CDeviceReadPrepareReceiptV1>(), 616);
        assert_eq!(std::mem::size_of::<CDeviceReadPoolMemberV1>(), 64);
        assert_eq!(std::mem::size_of::<CDeviceReadPoolOptionsV1>(), 80);
        assert_eq!(std::mem::size_of::<CDeviceReadPoolInfoV1>(), 200);
        assert_eq!(std::mem::size_of::<CDeviceReadPoolReceiptV1>(), 96);
        assert_eq!(std::mem::size_of::<CDeviceReadReceiptV1>(), 784);
    }

    #[test]
    fn plan_close_validates_slots_and_is_idempotent() {
        let mut error = CError {
            abi_size: std::mem::size_of::<CError>() as u32,
            code: 0,
            message: [0; 512],
        };
        unsafe {
            assert_eq!(
                cugeo_raster_device_read_plan_close_v1(ptr::null_mut(), &mut error),
                Code::InvalidArgument as u32
            );
            let alias = (&raw mut error).cast::<*mut CDeviceReadPlan>();
            assert_eq!(
                cugeo_raster_device_read_plan_close_v1(alias, &mut error),
                Code::InvalidArgument as u32
            );
            let mut plan = ptr::null_mut();
            assert_eq!(
                cugeo_raster_device_read_plan_close_v1(&mut plan, &mut error),
                Code::Success as u32
            );
        }
    }

    #[test]
    fn overlap_preflight_is_overflow_safe_and_half_open() {
        let values = [0_u64; 4];
        let start = values.as_ptr();
        assert!(raw_ranges_overlap(start, 2, unsafe { start.add(1) }, 2));
        assert!(!raw_ranges_overlap(start, 1, unsafe { start.add(1) }, 1));
        assert!(!raw_ranges_overlap(start, 0, start, usize::MAX));
        assert!(raw_ranges_overlap(start, usize::MAX, start, 1));
    }

    #[test]
    fn pool_enqueue_alias_preflight_preserves_output_and_array_tails() {
        use std::mem::MaybeUninit;

        let sentinel = 1usize as *mut CDeviceReadExecution;

        let mut receipt_storage = MaybeUninit::<CDeviceReadReceiptV1>::uninit();
        let mut output = sentinel;
        let status = unsafe {
            cugeo_raster_device_read_pool_enqueue_v1(
                ptr::null(),
                receipt_storage.as_ptr().cast(),
                1,
                ptr::null_mut(),
                0,
                receipt_storage.as_mut_ptr(),
                ptr::null_mut(),
                &mut output,
                ptr::null_mut(),
            )
        };
        assert_eq!(status, Code::InvalidArgument as u32);
        assert_eq!(output, sentinel);

        let mut pool_receipt_storage = MaybeUninit::<CDeviceReadPoolReceiptV1>::uninit();
        output = sentinel;
        let status = unsafe {
            cugeo_raster_device_read_pool_enqueue_v1(
                ptr::null(),
                pool_receipt_storage.as_ptr().cast(),
                1,
                ptr::null_mut(),
                0,
                ptr::null_mut(),
                pool_receipt_storage.as_mut_ptr(),
                &mut output,
                ptr::null_mut(),
            )
        };
        assert_eq!(status, Code::InvalidArgument as u32);
        assert_eq!(output, sentinel);

        let mut request_storage = MaybeUninit::<CDeviceReadRequestV1>::uninit();
        unsafe { request_storage.as_mut_ptr().write_bytes(0xa5, 1) };
        let request_prefix = unsafe { request_storage.as_ptr().cast::<u64>().read() };
        let status = unsafe {
            cugeo_raster_device_read_pool_enqueue_v1(
                ptr::null(),
                request_storage.as_ptr(),
                1,
                ptr::null_mut(),
                0,
                ptr::null_mut(),
                ptr::null_mut(),
                request_storage.as_mut_ptr().cast(),
                ptr::null_mut(),
            )
        };
        assert_eq!(status, Code::InvalidArgument as u32);
        assert_eq!(
            unsafe { request_storage.as_ptr().cast::<u64>().read() },
            request_prefix
        );

        let mut result_storage = [MaybeUninit::<CDeviceReadResultV1>::uninit(); 2];
        unsafe { result_storage.as_mut_ptr().write_bytes(0x5a, 2) };
        let tail = unsafe { result_storage.as_ptr().add(1).cast::<u64>().read() };
        let status = unsafe {
            cugeo_raster_device_read_pool_enqueue_v1(
                ptr::null(),
                ptr::null(),
                0,
                result_storage.as_mut_ptr().cast(),
                result_storage.len(),
                ptr::null_mut(),
                ptr::null_mut(),
                result_storage.as_mut_ptr().add(1).cast(),
                ptr::null_mut(),
            )
        };
        assert_eq!(status, Code::InvalidArgument as u32);
        assert_eq!(
            unsafe { result_storage.as_ptr().add(1).cast::<u64>().read() },
            tail
        );
    }

    #[cfg(feature = "nvtiff")]
    #[test]
    fn result_capacity_tail_is_validated_but_not_written() {
        let template = CDeviceReadResultV1 {
            abi_size: std::mem::size_of::<CDeviceReadResultV1>() as u32,
            flags: 0,
            request_id: 0,
            request_index: 0,
            source_window: CWindow {
                abi_size: std::mem::size_of::<CWindow>() as u32,
                reserved: 0,
                x: 0,
                y: 0,
                width: 1,
                height: 1,
            },
            status: DeviceReadStatus::Pending as u32,
            raw_backend_status_known: 0,
            raw_backend_status: 0,
            reserved0: 0,
            output_bytes: 0,
            reserved: [0; 4],
        };
        let mut values = [template; 3];
        values[2].request_id = 0xfeed_face;
        let tail = values[2];
        let output = unsafe { result_slice_mut(values.as_mut_ptr(), values.len(), 2) }.unwrap();
        output[..2].copy_from_slice(&[template; 2]);
        assert_eq!(values[2].request_id, tail.request_id);
        assert_eq!(values[2].status, tail.status);
        assert_eq!(values[2].reserved, tail.reserved);

        values[2].reserved[3] = 1;
        assert!(unsafe { result_slice_mut(values.as_mut_ptr(), values.len(), 2) }.is_err());
    }

    #[cfg(not(feature = "nvtiff"))]
    #[test]
    fn feature_disabled_plan_is_a_stable_unsupported_stub() {
        let mut output = 1usize as *mut CDeviceReadPlan;
        let status = unsafe {
            cugeo_raster_dataset_plan_device_reads_v1(
                ptr::null(),
                ptr::null(),
                0,
                ptr::null(),
                &mut output,
                ptr::null_mut(),
            )
        };
        assert_eq!(status, Code::Unsupported as u32);
        assert!(output.is_null());
    }

    #[cfg(not(feature = "nvtiff"))]
    #[test]
    fn feature_disabled_async_symbols_initialize_outputs_and_remain_callable() {
        assert_eq!(
            unsafe {
                cugeo_raster_device_read_pool_configure_default_v1(ptr::null(), ptr::null_mut())
            },
            Code::Unsupported as u32
        );
        let mut prepared = 1usize as *mut CDeviceReadPrepared;
        let mut execution = 1usize as *mut CDeviceReadExecution;
        let mut complete = u32::MAX;
        assert_eq!(
            unsafe {
                cugeo_raster_device_read_plan_prepare_v1(
                    ptr::null(),
                    0,
                    ptr::null(),
                    &mut prepared,
                    ptr::null_mut(),
                    ptr::null_mut(),
                )
            },
            Code::Unsupported as u32
        );
        assert!(prepared.is_null());
        assert_eq!(
            unsafe {
                cugeo_raster_device_read_prepared_enqueue_v1(
                    ptr::null(),
                    ptr::null(),
                    0,
                    ptr::null_mut(),
                    0,
                    ptr::null_mut(),
                    &mut execution,
                    ptr::null_mut(),
                )
            },
            Code::Unsupported as u32
        );
        assert!(execution.is_null());
        assert_eq!(
            unsafe {
                cugeo_raster_device_read_execution_query_v1(
                    ptr::null_mut(),
                    &mut complete,
                    ptr::null_mut(),
                )
            },
            Code::Unsupported as u32
        );
        assert_eq!(complete, 0);

        assert_eq!(
            unsafe { cugeo_raster_device_read_prepared_close_v1(&mut prepared, ptr::null_mut()) },
            Code::Success as u32
        );
        assert_eq!(
            unsafe { cugeo_raster_device_read_execution_close_v1(&mut execution, ptr::null_mut()) },
            Code::Success as u32
        );
    }
}

#[cfg(test)]
include!("../../../tests/abi/generated/src_ffi_codecs_device_read.rs");
