// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

#[cfg(not(feature = "cuda"))]
pub struct Prepared;
#[cfg(not(feature = "cuda"))]
pub struct Execution;
#[cfg(not(feature = "nvimagecodec"))]
pub struct NvImageCodecDecode;
#[cfg(not(feature = "nvjpeg2k"))]
pub struct Jpeg2000Prepared;
#[cfg(not(feature = "nvjpeg2k"))]
pub struct Jpeg2000Execution<'a>(std::marker::PhantomData<&'a mut [u8]>);
#[cfg(not(feature = "nvjpeg2k"))]
pub struct Jpeg2000AffinePrepared;
#[cfg(not(feature = "nvjpeg2k"))]
pub struct Jpeg2000AffineExecution<'a>(std::marker::PhantomData<&'a mut [u8]>);
#[cfg(not(feature = "nvtiff"))]
pub struct NvTiffDecode;
#[cfg(not(feature = "nvtiff"))]
pub struct NvTiffPrepared;
#[cfg(not(feature = "nvtiff"))]
pub struct NvTiffWindowPrepared;
#[cfg(not(feature = "nvtiff"))]
pub struct NvTiffWindowExecution<'a>(std::marker::PhantomData<&'a mut [u8]>);

#[cfg(not(feature = "cuda"))]
pub struct ReprojectPrepared;
#[cfg(not(feature = "cuda"))]
pub struct ReprojectExecution;
#[cfg(not(feature = "cuda"))]
pub struct CudaLayoutCopyPrepared;
#[cfg(not(feature = "cuda"))]
pub struct CudaBipAllocation;

pub struct CMemoryResource {
    pub(super) resource: MemoryResource,
}

pub struct CMemoryAdmission {
    pub(super) owner: Arc<CMemoryAdmissionOwner>,
}

pub(super) struct CMemoryAdmissionOwner {
    pub(super) admission: MemoryAdmission,
    pub(super) leases: Box<[CMemoryLease]>,
}

pub struct CMemoryLease {
    pub(super) owner: *const CMemoryAdmissionOwner,
    pub(super) state: std::sync::atomic::AtomicU8,
    pub(super) lease: std::cell::UnsafeCell<Option<MemoryAdmissionLease>>,
}

// SAFETY: a lease slot is activated and retired with atomic state transitions;
// its payload is accessed only by the thread owning that active state.
unsafe impl Send for CMemoryLease {}
unsafe impl Sync for CMemoryLease {}

#[cfg(feature = "cuda")]
pub struct CLayoutCudaExecution {
    pub(super) execution: CudaLayoutCopyExecution<'static>,
    pub(super) source_owner: Option<CudaForeignOwnerLease>,
    pub(super) destination_owner: Option<CudaForeignOwnerLease>,
}

#[cfg(feature = "cuda")]
impl CLayoutCudaExecution {
    pub(super) fn release_foreign_owners_current(&mut self) {
        // Foreign retain/release callbacks are part of the CUDA ownership
        // boundary and therefore run while the prepared context is current.
        // Taking each lease makes a retry after successful CUDA teardown
        // idempotent and prevents Box::drop after context restoration from
        // invoking either callback a second time.
        drop(self.source_owner.take());
        drop(self.destination_owner.take());
    }
}

#[cfg(not(feature = "cuda"))]
pub struct CLayoutCudaExecution;

#[cfg(feature = "cuda")]
pub(super) struct CudaForeignOwnerLease {
    pub(super) owner: *mut c_void,
    pub(super) release: unsafe extern "C" fn(*mut c_void),
}

#[cfg(feature = "cuda")]
impl CudaForeignOwnerLease {
    pub(super) unsafe fn retain(descriptor: &CCudaOwnerV1, name: &str) -> Result<Self> {
        let (retain, release) = validate_cuda_owner_descriptor(descriptor, name)?;
        unsafe { retain(descriptor.owner) };
        Ok(Self {
            owner: descriptor.owner,
            release,
        })
    }
}

#[cfg(feature = "cuda")]
pub(super) fn validate_cuda_owner_descriptor(
    descriptor: &CCudaOwnerV1,
    name: &str,
) -> Result<(
    unsafe extern "C" fn(*mut c_void),
    unsafe extern "C" fn(*mut c_void),
)> {
    validate_v1_header(
        descriptor.abi_size,
        std::mem::size_of::<CCudaOwnerV1>(),
        descriptor.flags,
        name,
    )?;
    validate_zero_reserved(&descriptor.reserved, name)?;
    if descriptor.owner.is_null() {
        return Err(Error::InvalidArgument(format!("{name}.owner is null")));
    }
    let retain = descriptor
        .retain
        .ok_or_else(|| Error::InvalidArgument(format!("{name}.retain is null")))?;
    let release = descriptor
        .release
        .ok_or_else(|| Error::InvalidArgument(format!("{name}.release is null")))?;
    Ok((retain, release))
}

#[cfg(feature = "cuda")]
impl Drop for CudaForeignOwnerLease {
    fn drop(&mut self) {
        unsafe { (self.release)(self.owner) };
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CMemoryResourceOptionsV1 {
    pub(super) abi_size: u32,
    pub(super) flags: u32,
    pub(super) kind: u32,
    pub(super) residency: u32,
    pub(super) cuda_context: usize,
    pub(super) device_ordinal: i32,
    pub(super) reserved0: u32,
    pub(super) guaranteed_alignment_bytes: usize,
    pub(super) hard_capacity_bytes: usize,
    pub(super) record_capacity: usize,
    pub(super) reserved: [u64; 4],
}

pub(super) type CMemoryOwnerCallbackV1 = unsafe extern "C" fn(*mut c_void);
pub(super) type CMemoryAllocateCallbackV1 = unsafe extern "C" fn(
    *mut c_void,
    usize,
    i32,
    u32,
    usize,
    usize,
    usize,
    *mut *mut c_void,
) -> u32;
pub(super) type CMemoryFreeCallbackV1 =
    unsafe extern "C" fn(*mut c_void, usize, i32, u32, *mut c_void, usize, usize, usize) -> u32;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CMemoryCallbacksV1 {
    pub(super) abi_size: u32,
    pub(super) flags: u32,
    pub(super) owner: *mut c_void,
    pub(super) retain: Option<CMemoryOwnerCallbackV1>,
    pub(super) release: Option<CMemoryOwnerCallbackV1>,
    pub(super) allocate: Option<CMemoryAllocateCallbackV1>,
    pub(super) free: Option<CMemoryFreeCallbackV1>,
    pub(super) reserved: [u64; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CPreallocatedMemoryV1 {
    pub(super) abi_size: u32,
    pub(super) flags: u32,
    pub(super) data: *mut c_void,
    pub(super) extent_bytes: usize,
    pub(super) allocation_alignment_bytes: usize,
    pub(super) owner: *mut c_void,
    pub(super) retain: Option<CMemoryOwnerCallbackV1>,
    pub(super) release: Option<CMemoryOwnerCallbackV1>,
    pub(super) reserved: [u64; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CMemoryResourceInfoV1 {
    pub(super) abi_size: u32,
    pub(super) flags: u32,
    pub(super) kind: u32,
    pub(super) residency: u32,
    pub(super) cuda_context: usize,
    pub(super) device_ordinal: i32,
    pub(super) closed: u32,
    pub(super) creator_pid: u64,
    pub(super) guaranteed_alignment_bytes: u64,
    pub(super) hard_capacity_bytes: u64,
    pub(super) record_capacity: u64,
    pub(super) allocation_requests: u64,
    pub(super) successful_allocations: u64,
    pub(super) allocation_failures: u64,
    pub(super) requested_bytes: u64,
    pub(super) current_bytes: u64,
    pub(super) peak_bytes: u64,
    pub(super) largest_request_bytes: u64,
    pub(super) free_requests: u64,
    pub(super) successful_frees: u64,
    pub(super) free_failures: u64,
    pub(super) freed_bytes: u64,
    pub(super) capacity_failures: u64,
    pub(super) tracker_failures: u64,
    pub(super) invalid_free_count: u64,
    pub(super) pending_free_count: u64,
    pub(super) live_allocation_count: u64,
    pub(super) requested_byte_accounting_is_exact: u32,
    pub(super) reserved0: u32,
    pub(super) reserved: [u64; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CRmmResourceOptionsV1 {
    pub(super) abi_size: u32,
    pub(super) flags: u32,
    pub(super) initial_pool_size_bytes: u64,
    pub(super) reserved: [u64; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CRmmResourceInfoV1 {
    pub(super) abi_size: u32,
    pub(super) flags: u32,
    pub(super) version_major: u32,
    pub(super) version_minor: u32,
    pub(super) version_patch: u32,
    pub(super) cccl_version: u32,
    pub(super) cuda_context: usize,
    pub(super) device_ordinal: i32,
    pub(super) reserved0: u32,
    pub(super) initial_pool_size_bytes: u64,
    pub(super) maximum_pool_size_bytes: u64,
    pub(super) current_pool_size_bytes: u64,
    pub(super) allocation_calls: u64,
    pub(super) deallocation_calls: u64,
    pub(super) allocation_failures: u64,
    pub(super) git_commit: [c_char; 41],
    pub(super) license: [c_char; 16],
    pub(super) reserved: [u64; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CMemoryAdmissionOptionsV1 {
    pub(super) abi_size: u32,
    pub(super) flags: u32,
    pub(super) capacity_bytes: u64,
    pub(super) record_capacity: u64,
    pub(super) reserved: [u64; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CMemoryAdmissionInfoV1 {
    pub(super) abi_size: u32,
    pub(super) flags: u32,
    pub(super) capacity_bytes: u64,
    pub(super) record_capacity: u64,
    pub(super) requested_bytes: u64,
    pub(super) current_bytes: u64,
    pub(super) peak_bytes: u64,
    pub(super) requests: u64,
    pub(super) acquired: u64,
    pub(super) would_block: u64,
    pub(super) tracker_failures: u64,
    pub(super) live_leases: u64,
    pub(super) requested_byte_accounting_is_exact: u32,
    pub(super) reserved0: u32,
    pub(super) reserved: [u64; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CMemoryLeaseInfoV1 {
    pub(super) abi_size: u32,
    pub(super) flags: u32,
    pub(super) bytes: u64,
    pub(super) alignment_bytes: u64,
    pub(super) reserved: [u64; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CValidityIo {
    pub(super) abi_size: u32,
    pub(super) direction: u32,
    pub(super) residency: u32,
    pub(super) reserved: u32,
    pub(super) booleans: *mut u8,
    pub(super) extent_bytes: usize,
    pub(super) width: usize,
    pub(super) height: usize,
    pub(super) row_stride_bytes: usize,
    pub(super) pixel_stride_bytes: usize,
    pub(super) bitmap: *mut u8,
    pub(super) bitmap_bytes: usize,
    pub(super) cuda_context: usize,
    pub(super) stream: usize,
}

#[repr(C)]
pub struct CWarpOptions {
    pub(super) abi_size: u32,
    pub(super) source_width: usize,
    pub(super) source_height: usize,
    pub(super) destination_width: usize,
    pub(super) destination_height: usize,
    pub(super) bands: usize,
    pub(super) dtype: u32,
    pub(super) interpolation: u32,
    pub(super) destination_to_source: [f64; 6],
    pub(super) has_source_nodata: u32,
    pub(super) reserved: u32,
    pub(super) source_nodata: f64,
    pub(super) output_fill: f64,
    pub(super) nodata_policy: u32,
    pub(super) invalid_output_policy: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CRaster {
    pub(super) abi_size: u32,
    pub(super) dtype: u32,
    pub(super) data: *mut c_void,
    pub(super) extent_bytes: usize,
    pub(super) width: usize,
    pub(super) height: usize,
    pub(super) bands: usize,
    pub(super) row_stride_bytes: usize,
    pub(super) pixel_stride_bytes: usize,
    pub(super) band_stride_bytes: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CLayoutCopyIoV1 {
    pub(super) abi_size: u32,
    pub(super) flags: u32,
    pub(super) source_residency: u32,
    pub(super) destination_residency: u32,
    pub(super) source: CRaster,
    pub(super) destination: CRaster,
    pub(super) reserved: [u64; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CLayoutCopyReceiptV1 {
    pub(super) abi_size: u32,
    pub(super) flags: u32,
    pub(super) source_layout: u32,
    pub(super) destination_layout: u32,
    pub(super) source_residency: u32,
    pub(super) destination_residency: u32,
    pub(super) backend: u32,
    pub(super) path: u32,
    pub(super) logical_bytes: u64,
    pub(super) output_bytes: u64,
    pub(super) conversion_bytes: u64,
    pub(super) copy_bytes: u64,
    pub(super) allocation_count: u64,
    pub(super) allocated_bytes: u64,
    pub(super) host_to_device_transfer_bytes: u64,
    pub(super) device_to_host_transfer_bytes: u64,
    pub(super) device_to_device_copy_bytes: u64,
    pub(super) execution_time_ns: u64,
    pub(super) reserved: [u64; 4],
}

pub(super) type CCudaOwnerCallbackV1 = Option<unsafe extern "C" fn(*mut c_void)>;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CCudaOwnerV1 {
    pub(super) abi_size: u32,
    pub(super) flags: u32,
    pub(super) owner: *mut c_void,
    pub(super) retain: CCudaOwnerCallbackV1,
    pub(super) release: CCudaOwnerCallbackV1,
    pub(super) reserved: [u64; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CLayoutCudaOptionsV1 {
    pub(super) abi_size: u32,
    pub(super) flags: u32,
    pub(super) cuda_context: usize,
    pub(super) width: usize,
    pub(super) height: usize,
    pub(super) source_bands: usize,
    pub(super) dtype: u32,
    pub(super) reserved0: u32,
    pub(super) band_indexes: *const u32,
    pub(super) band_index_count: usize,
    pub(super) reserved: [u64; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CLayoutCudaIoV1 {
    pub(super) abi_size: u32,
    pub(super) flags: u32,
    pub(super) source: CRaster,
    pub(super) destination: CRaster,
    pub(super) source_owner: CCudaOwnerV1,
    pub(super) destination_owner: CCudaOwnerV1,
    pub(super) reserved: [u64; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CLayoutCudaReceiptV1 {
    pub(super) abi_size: u32,
    pub(super) flags: u32,
    pub(super) source_layout: u32,
    pub(super) destination_layout: u32,
    pub(super) source_residency: u32,
    pub(super) destination_residency: u32,
    pub(super) backend: u32,
    pub(super) path: u32,
    pub(super) device_complete: u32,
    pub(super) memory_resource: u32,
    pub(super) logical_bytes: u64,
    pub(super) output_bytes: u64,
    pub(super) copy_bytes: u64,
    pub(super) layout_conversion_bytes: u64,
    pub(super) allocation_count: u64,
    pub(super) allocated_bytes: u64,
    pub(super) host_to_device_transfer_bytes: u64,
    pub(super) device_to_host_transfer_bytes: u64,
    pub(super) device_to_device_copy_bytes: u64,
    pub(super) enqueue_time_ns: u64,
    pub(super) device_execution_time_ns: u64,
    pub(super) reserved: [u64; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CCudaBipAllocationOptionsV1 {
    pub(super) abi_size: u32,
    pub(super) flags: u32,
    pub(super) cuda_context: usize,
    pub(super) width: usize,
    pub(super) height: usize,
    pub(super) bands: usize,
    pub(super) dtype: u32,
    pub(super) reserved0: u32,
    pub(super) row_pitch_alignment_bytes: usize,
    pub(super) capacity_bytes: usize,
    pub(super) reserved: [u64; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CCudaBipAllocationInfoV1 {
    pub(super) abi_size: u32,
    pub(super) flags: u32,
    pub(super) cuda_context: usize,
    pub(super) device_ordinal: c_int,
    pub(super) reserved0: u32,
    pub(super) width: usize,
    pub(super) height: usize,
    pub(super) bands: usize,
    pub(super) dtype: u32,
    pub(super) layout: u32,
    pub(super) device_pointer: usize,
    pub(super) row_pitch_bytes: usize,
    pub(super) row_pitch_alignment_bytes: usize,
    pub(super) minimum_extent_bytes: usize,
    pub(super) requested_bytes: usize,
    pub(super) capacity_bytes: usize,
    pub(super) allocation_high_water_bytes: usize,
    pub(super) allocation_count: u32,
    pub(super) memory_resource: u32,
    pub(super) control_budget_bytes: usize,
    pub(super) reserved: [u64; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CComputeReceiptV1 {
    pub(super) abi_size: u32,
    pub(super) flags: u32,
    pub(super) source_layout: u32,
    pub(super) destination_layout: u32,
    pub(super) route: u32,
    pub(super) backend: u32,
    pub(super) timing_boundary: u32,
    pub(super) has_execution_time: u32,
    pub(super) logical_bytes: u64,
    pub(super) output_bytes: u64,
    pub(super) copy_bytes: u64,
    pub(super) layout_conversion_bytes: u64,
    pub(super) allocation_count: u64,
    pub(super) allocated_bytes: u64,
    pub(super) host_to_device_transfer_bytes: u64,
    pub(super) device_to_host_transfer_bytes: u64,
    pub(super) device_to_device_transfer_bytes: u64,
    pub(super) preparation_time_ns: u64,
    pub(super) submission_time_ns: u64,
    pub(super) execution_time_ns: u64,
    pub(super) total_time_ns: u64,
    pub(super) reserved: [u64; 4],
}

const _: [(); 192] = [(); std::mem::size_of::<CLayoutCopyIoV1>()];
const _: [(); 144] = [(); std::mem::size_of::<CLayoutCopyReceiptV1>()];
const _: [(); 64] = [(); std::mem::size_of::<CCudaOwnerV1>()];
const _: [(); 96] = [(); std::mem::size_of::<CLayoutCudaOptionsV1>()];
const _: [(); 312] = [(); std::mem::size_of::<CLayoutCudaIoV1>()];
const _: [(); 160] = [(); std::mem::size_of::<CLayoutCudaReceiptV1>()];
const _: [(); 96] = [(); std::mem::size_of::<CCudaBipAllocationOptionsV1>()];
const _: [(); 160] = [(); std::mem::size_of::<CCudaBipAllocationInfoV1>()];
const _: [(); 168] = [(); std::mem::size_of::<CComputeReceiptV1>()];

pub struct CPreparedLayoutCopyHost {
    pub(super) plan: PreparedLayoutCopyHost,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CPreparedLayoutCopyOptionsV1 {
    pub(super) abi_size: u32,
    pub(super) flags: u32,
    pub(super) policy: u32,
    pub(super) max_workers: u32,
    pub(super) parallel_threshold_bytes: u64,
    pub(super) memory_budget_bytes: u64,
    pub(super) reserved: [u64; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CPreparedLayoutCopyMemoryV1 {
    pub(super) abi_size: u32,
    pub(super) flags: u32,
    pub(super) route: u32,
    pub(super) worker_count: u32,
    pub(super) worker_thread_count: u32,
    pub(super) worker_stack_count: u32,
    pub(super) memory_resource: u32,
    pub(super) requested_byte_accounting_is_exact: u32,
    pub(super) allocator_bytes_are_exact: u32,
    pub(super) allocator_bytes_are_measured: u32,
    pub(super) owner_control_requested_bytes: u64,
    pub(super) worker_stack_bytes: u64,
    pub(super) worker_handle_requested_bytes: u64,
    pub(super) shared_control_requested_bytes: u64,
    pub(super) queue_requested_bytes: u64,
    pub(super) retained_allocation_count: u64,
    pub(super) retained_heap_requested_bytes: u64,
    pub(super) total_retained_host_requested_bytes: u64,
    pub(super) minimum_memory_budget_bytes: u64,
    pub(super) required_alignment: u64,
    pub(super) reserved: [u64; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CPreparedLayoutCopyReceiptV1 {
    pub(super) abi_size: u32,
    pub(super) flags: u32,
    pub(super) route: u32,
    pub(super) worker_count: u32,
    pub(super) copy: CLayoutCopyReceiptV1,
    pub(super) retained_host_requested_bytes: u64,
    pub(super) retained_host_high_water_bytes: u64,
    pub(super) execution_allocation_count: u64,
    pub(super) execution_allocated_bytes: u64,
    pub(super) memory_resource: u32,
    pub(super) requested_byte_accounting_is_exact: u32,
    pub(super) allocator_bytes_are_exact: u32,
    pub(super) allocator_bytes_are_measured: u32,
    pub(super) reserved: [u64; 4],
}

const _: [(); 64] = [(); std::mem::size_of::<CPreparedLayoutCopyOptionsV1>()];
const _: [(); 152] = [(); std::mem::size_of::<CPreparedLayoutCopyMemoryV1>()];
const _: [(); 240] = [(); std::mem::size_of::<CPreparedLayoutCopyReceiptV1>()];

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CNativeRasterV1 {
    pub(super) abi_size: u32,
    pub(super) flags: u32,
    pub(super) sample_type: u32,
    pub(super) residency: u32,
    pub(super) data: *mut c_void,
    pub(super) extent_bytes: usize,
    pub(super) width: usize,
    pub(super) height: usize,
    pub(super) bands: usize,
    pub(super) row_stride_bytes: usize,
    pub(super) pixel_stride_bytes: usize,
    pub(super) band_stride_bytes: usize,
    pub(super) reserved: [u64; 4],
}

const _: [(); 112] = [(); std::mem::size_of::<CNativeRasterV1>()];

pub struct CWriterSession {
    pub(super) session: crate::RasterWriteSession,
    pub(super) creator_pid: u32,
    pub(super) _handle_lease: Option<MemoryAdmissionLease>,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CWriterValue {
    pub(super) kind: u32,
    pub(super) reserved: u32,
    pub(super) integer: i64,
    pub(super) number: f64,
    pub(super) text: *const c_char,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CWriterOption {
    pub(super) key: *const c_char,
    pub(super) values: *const CWriterValue,
    pub(super) value_count: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CWriterSessionOptions {
    pub(super) abi_size: u32,
    pub(super) flags: u32,
    pub(super) admission: *const CMemoryAdmission,
    pub(super) staging_buffer_bytes: u64,
    pub(super) reserved: [u64; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CWriterProfileInfo {
    pub(super) abi_size: u32,
    pub(super) flags: u32,
    pub(super) driver: u32,
    pub(super) sample_type: u32,
    pub(super) width: u64,
    pub(super) height: u64,
    pub(super) band_count: u64,
    pub(super) is_open: u32,
    pub(super) transform_present: u32,
    pub(super) crs_kind: u32,
    pub(super) epsg: u32,
    pub(super) pixel_interpretation: u32,
    pub(super) nodata_status: u32,
    pub(super) compression: u32,
    pub(super) block_layout: u32,
    pub(super) tiff_variant: u32,
    pub(super) overview_resampling: u32,
    pub(super) overview_factor_count: u64,
    pub(super) rpc_coefficient_count: u64,
    pub(super) block_width: u64,
    pub(super) block_height: u64,
    pub(super) rows_per_strip: u64,
    pub(super) transform: [f64; 6],
    pub(super) nodata: f64,
    pub(super) reserved: [u64; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CWriterBudget {
    pub(super) abi_size: u32,
    pub(super) flags: u32,
    pub(super) resource_capacity_bytes: u64,
    pub(super) resource_record_capacity: u64,
    pub(super) admission_control_known_bytes: u64,
    pub(super) admission_peak_bytes: u64,
    pub(super) codec_workspace_reservation_peak_bytes: u64,
    pub(super) codec_stack_record_peak_bytes: u64,
    pub(super) backend_resource_control_peak_bytes: u64,
    pub(super) backend_device_capacity_bytes: u64,
    pub(super) backend_device_peak_bytes: u64,
    pub(super) borrowed_host_backing_peak_bytes: u64,
    pub(super) borrowed_device_backing_peak_bytes: u64,
    pub(super) sample_disk_bytes: u64,
    pub(super) sample_allocated_bytes: u64,
    pub(super) mask_disk_bytes: u64,
    pub(super) mask_allocated_bytes: u64,
    pub(super) mask_resource_control_peak_bytes: u64,
    pub(super) mask_device_capacity_bytes: u64,
    pub(super) mask_pinned_capacity_bytes: u64,
    pub(super) output_disk_available: u32,
    pub(super) encoded_spool_available: u32,
    pub(super) output_disk_bytes: u64,
    pub(super) output_allocated_bytes: u64,
    pub(super) encoded_spool_bytes: u64,
    pub(super) encoded_spool_allocated_bytes: u64,
    pub(super) reserved: [u64; 4],
}
pub struct CRasterWritePlan {
    pub(super) plan: RasterWritePlan,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CWriteBandMetadataV1 {
    pub(super) abi_size: u32,
    pub(super) flags: u32,
    pub(super) color_interpretation: u32,
    pub(super) extra_sample_status: u32,
    pub(super) extra_sample: u32,
    pub(super) scale_status: u32,
    pub(super) offset_status: u32,
    pub(super) reserved0: u32,
    pub(super) scale: f64,
    pub(super) offset: f64,
    pub(super) description: *const c_char,
    pub(super) unit: *const c_char,
    pub(super) reserved: [u64; 2],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CRasterWriteProfileV1 {
    pub(super) abi_size: u32,
    pub(super) flags: u32,
    pub(super) driver: u32,
    pub(super) sample_type: u32,
    pub(super) width: u64,
    pub(super) height: u64,
    pub(super) band_count: u64,
    pub(super) band_metadata: *const CWriteBandMetadataV1,
    pub(super) transform_present: u32,
    pub(super) crs: *const c_char,
    pub(super) pixel_interpretation: u32,
    pub(super) nodata_status: u32,
    pub(super) compression: u32,
    pub(super) block_layout: u32,
    pub(super) tiff_variant: u32,
    pub(super) block_width: u64,
    pub(super) block_height: u64,
    pub(super) rows_per_strip: u64,
    pub(super) transform: [f64; 6],
    pub(super) nodata: f64,
    pub(super) rpc_coefficients: *const f64,
    pub(super) rpc_coefficient_count: u64,
    pub(super) overview_factors: *const u64,
    pub(super) overview_factor_count: u64,
    pub(super) overview_resampling: u32,
    pub(super) reserved0: u32,
    pub(super) metadata: *const crate::io::catalog::OwnedCatalog,
    pub(super) reserved: [u64; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CRasterWriteReceiptV1 {
    pub(super) abi_size: u32,
    pub(super) flags: u32,
    pub(super) driver: u32,
    pub(super) tiff_variant: u32,
    pub(super) compression: u32,
    pub(super) block_layout: u32,
    pub(super) reopened: u32,
    pub(super) atomically_published: u32,
    pub(super) logical_bytes: u64,
    pub(super) encoded_payload_bytes: u64,
    pub(super) metadata_bytes: u64,
    pub(super) file_bytes: u64,
    pub(super) chunk_count: u64,
    pub(super) mask_payload_bytes: u64,
    pub(super) mask_chunk_count: u64,
    pub(super) mask_device_to_host_bytes: u64,
    pub(super) mask_completion_host_waits: u64,
    pub(super) mask_resource_host_waits: u64,
    pub(super) peak_host_staging_bytes: u64,
    pub(super) layout_conversion_bytes: u64,
    pub(super) host_to_device_bytes: u64,
    pub(super) device_to_host_bytes: u64,
    pub(super) device_to_device_bytes: u64,
    pub(super) overview_count: u64,
    pub(super) overview_resampling: u32,
    pub(super) backend: u32,
    pub(super) codec_setup_ns: u64,
    pub(super) codec_encode_ns: u64,
    pub(super) codec_finalize_ns: u64,
    pub(super) encoded_write_ns: u64,
    pub(super) codec_cleanup_ns: u64,
    pub(super) staging_parse_ns: u64,
    pub(super) container_assembly_ns: u64,
    pub(super) file_sync_ns: u64,
    pub(super) verification_ns: u64,
    pub(super) publication_ns: u64,
    pub(super) budget: CWriterBudget,
    pub(super) reserved: [u64; 2],
}

const _: [(); 80] = [(); std::mem::size_of::<CWriteBandMetadataV1>()];
const _: [(); 248] = [(); std::mem::size_of::<CRasterWriteProfileV1>()];

pub struct CReadBatchPlan {
    pub(super) plan: ReadBatchPlan,
}

pub struct CReadBatchCancellation {
    pub(super) cancellation: ReadCancellation,
}

#[repr(C)]
pub struct CWarpIo {
    pub(super) abi_size: u32,
    pub(super) reserved: u32,
    pub(super) source: CRaster,
    pub(super) destination: CRaster,
    pub(super) source_validity: *const u8,
    pub(super) source_validity_bytes: usize,
    pub(super) destination_validity: *mut u8,
    pub(super) destination_validity_bytes: usize,
    pub(super) status: *mut u8,
    pub(super) status_bytes: usize,
    pub(super) destination_x: usize,
    pub(super) destination_y: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CReadGeometryRequest {
    pub(super) abi_size: u32,
    pub(super) flags: u32,
    pub(super) window: [f64; 4],
    pub(super) image_width: usize,
    pub(super) image_height: usize,
    pub(super) output_height: usize,
    pub(super) output_width: usize,
    pub(super) boundless: u32,
    pub(super) has_fill_value: u32,
    pub(super) fill_value: f64,
    pub(super) reserved: [u64; 2],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CReadGeometry {
    pub(super) abi_size: u32,
    pub(super) flags: u32,
    pub(super) requested: [f64; 4],
    pub(super) effective: [f64; 4],
    pub(super) coverage: [f64; 4],
    pub(super) output_height: usize,
    pub(super) output_width: usize,
    pub(super) destination_to_source: [f64; 6],
    pub(super) has_source_map: u32,
    pub(super) boundless: u32,
    pub(super) has_fill_value: u32,
    pub(super) reserved0: u32,
    pub(super) fill_value: f64,
    pub(super) reserved: [u64; 2],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CScalarReadReceipt {
    pub(super) abi_size: u32,
    pub(super) flags: u32,
    pub(super) geometry: CReadGeometry,
    pub(super) decode_window: CWindow,
    pub(super) has_decode: u32,
    pub(super) sampling_executed: u32,
    pub(super) completion: u32,
    pub(super) executed_interpolation: u32,
    pub(super) staging_bytes: u64,
    pub(super) selection_bytes: u64,
    pub(super) output_bytes: u64,
    pub(super) decode: CReadBatchReceiptV1,
    pub(super) reserved: [u64; 2],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CWindow {
    pub(super) abi_size: u32,
    pub(super) reserved: u32,
    pub(super) x: usize,
    pub(super) y: usize,
    pub(super) width: usize,
    pub(super) height: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CDatasetInfoV1 {
    pub(super) abi_size: u32,
    pub(super) flags: u32,
    pub(super) container: u32,
    pub(super) byte_order: u32,
    pub(super) file_size_bytes: u64,
    pub(super) image_count: u64,
    pub(super) path_bytes: u64,
    pub(super) geo_key_count: u64,
    pub(super) geo_double_count: u64,
    pub(super) geo_ascii_bytes: u64,
    pub(super) reserved: [u64; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CImageInfoV1 {
    pub(super) abi_size: u32,
    pub(super) flags: u32,
    pub(super) image_index: u64,
    pub(super) role: u32,
    pub(super) sample_type: u32,
    pub(super) width: u64,
    pub(super) height: u64,
    pub(super) bands: u64,
    pub(super) ifd_offset: u64,
    pub(super) compression: u32,
    pub(super) tiff_compression: u32,
    pub(super) photometric: u32,
    pub(super) tiff_photometric: u32,
    pub(super) planar_configuration: u32,
    pub(super) tiff_planar_configuration: u32,
    pub(super) orientation: u32,
    pub(super) predictor: u32,
    pub(super) properties: u32,
    pub(super) block_layout: u32,
    pub(super) block_width: u64,
    pub(super) block_height: u64,
    pub(super) rows_per_strip: u64,
    pub(super) chunk_count: u64,
    pub(super) sub_ifd_count: u64,
    pub(super) overview_count: u64,
    pub(super) band_metadata_count: u64,
    pub(super) extra_sample_count: u64,
    pub(super) reserved: [u64; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CBandInfoV1 {
    pub(super) abi_size: u32,
    pub(super) flags: u32,
    pub(super) band_index: u64,
    pub(super) sample_type: u32,
    pub(super) bits_per_sample: u32,
    pub(super) tiff_sample_format: u32,
    pub(super) color_interpretation: u32,
    pub(super) tiff_extra_sample: u32,
    pub(super) has_nodata: u32,
    pub(super) scale_status: u32,
    pub(super) offset_status: u32,
    pub(super) nodata: f64,
    pub(super) scale: f64,
    pub(super) offset: f64,
    pub(super) reserved: [u64; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CGdsReadReceiptV1 {
    pub(super) abi_size: u32,
    pub(super) flags: u32,
    pub(super) backend: u32,
    pub(super) dtype: u32,
    pub(super) image_index: u64,
    pub(super) chunk_index: u64,
    pub(super) block_x: u64,
    pub(super) block_y: u64,
    pub(super) file_offset: u64,
    pub(super) storage_read_bytes: u64,
    pub(super) logical_output_bytes: u64,
    pub(super) caller_output_capacity_bytes: u64,
    pub(super) width: u64,
    pub(super) height: u64,
    pub(super) bands: u64,
    pub(super) cufile_driver_major: u32,
    pub(super) cufile_driver_minor: u32,
    pub(super) cufile_driver_control_flags: u32,
    pub(super) device_complete: u32,
    pub(super) host_blocking_waits: u32,
    pub(super) fallback: u32,
    pub(super) source_open_flags: u32,
    pub(super) reserved0: u32,
    pub(super) source_device: u64,
    pub(super) source_inode: u64,
    pub(super) cufile_allow_compat_mode: u32,
    pub(super) cufile_force_compat_mode: u32,
    pub(super) cufile_prefer_io_uring: u32,
    pub(super) destination_buffer_registered: u32,
    pub(super) cufile_driver_shared: u32,
    pub(super) destination_device: i32,
    pub(super) context_switched: u32,
    pub(super) reserved1: u32,
    pub(super) destination_context: u64,
    pub(super) route_total_reads_delta: u64,
    pub(super) route_read_bytes_delta: u64,
    pub(super) route_nvfs_reads_delta: u64,
    pub(super) route_p2p_reads_delta: u64,
    pub(super) route_posix_reads_delta: u64,
    pub(super) route_error_reads_delta: u64,
    pub(super) route_unaligned_reads_delta: u64,
    pub(super) route_dynamic_reads_delta: u64,
    pub(super) route_sparse_regions_delta: u64,
    pub(super) route_inline_regions_delta: u64,
    pub(super) global_read_ok_delta: u64,
    pub(super) global_read_error_delta: u64,
    pub(super) global_read_bytes_delta: u64,
    pub(super) destination_gpu_uuid: [u8; 16],
    pub(super) reserved: [u64; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CGeoreferenceV1 {
    pub(super) abi_size: u32,
    pub(super) flags: u32,
    pub(super) has_transform: u32,
    pub(super) crs_kind: u32,
    pub(super) pixel_interpretation: u32,
    pub(super) geotiff_raster_type: u32,
    pub(super) has_epsg: u32,
    pub(super) epsg: u32,
    pub(super) has_nodata: u32,
    pub(super) has_rpc: u32,
    pub(super) transform: [f64; 6],
    pub(super) nodata: f64,
    pub(super) crs_text_bytes: u64,
    pub(super) geo_key_count: u64,
    pub(super) geo_double_count: u64,
    pub(super) rpc_coefficient_count: u64,
    pub(super) reserved: [u64; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CJpeg2000InfoV1 {
    pub(super) abi_size: u32,
    pub(super) flags: u32,
    pub(super) container: u32,
    pub(super) metadata_authority: u32,
    pub(super) dtype: u32,
    pub(super) precision: u32,
    pub(super) width: u64,
    pub(super) height: u64,
    pub(super) components: u64,
    pub(super) codec: u32,
    pub(super) resolution_levels: u32,
    pub(super) tile_width: u64,
    pub(super) tile_height: u64,
    pub(super) tile_x_origin: u64,
    pub(super) tile_y_origin: u64,
    pub(super) tiles_x: u64,
    pub(super) tiles_y: u64,
}

const _: [(); 104] = [(); std::mem::size_of::<CJpeg2000InfoV1>()];

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CJpeg2000PrepareOptionsV1 {
    pub(super) abi_size: u32,
    pub(super) flags: u32,
    pub(super) backend_policy: u32,
    pub(super) device_scratch_kind: u32,
    pub(super) pinned_scratch_kind: u32,
    pub(super) reserved0: u32,
    pub(super) context: usize,
    pub(super) stream: usize,
    pub(super) max_compressed_bytes: u64,
    pub(super) device_scratch_capacity_bytes: u64,
    pub(super) pinned_scratch_capacity_bytes: u64,
    pub(super) reserved: [u64; 4],
    pub(super) pool: *const super::codecs::jpeg2000_pool::CJpeg2000Pool,
    pub(super) band_indexes: *const u32,
    pub(super) band_index_count: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CJpeg2000SelectionV1 {
    pub(super) abi_size: u32,
    pub(super) flags: u32,
    pub(super) discard_levels: u32,
    pub(super) has_window: u32,
    pub(super) window_x: u64,
    pub(super) window_y: u64,
    pub(super) window_width: u64,
    pub(super) window_height: u64,
    pub(super) reserved: [u64; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CJpeg2000PrepareReceiptV1 {
    pub(super) abi_size: u32,
    pub(super) flags: u32,
    pub(super) schema_version: u32,
    pub(super) parser: u32,
    pub(super) container: u32,
    pub(super) metadata_authority: u32,
    pub(super) codec: u32,
    pub(super) backend_policy: u32,
    pub(super) first_rejection: u32,
    pub(super) fallback: u32,
    pub(super) source_components: u32,
    pub(super) source_precision: u32,
    pub(super) source_dtype: u32,
    pub(super) resolution_levels: u32,
    pub(super) requested_device_scratch_kind: u32,
    pub(super) requested_pinned_scratch_kind: u32,
    pub(super) context: usize,
    pub(super) stream: usize,
    pub(super) source_x_origin: u64,
    pub(super) source_y_origin: u64,
    pub(super) source_x_limit: u64,
    pub(super) source_y_limit: u64,
    pub(super) source_width: u64,
    pub(super) source_height: u64,
    pub(super) requested_device_scratch_capacity_bytes: u64,
    pub(super) requested_pinned_scratch_capacity_bytes: u64,
    pub(super) source_file_bytes: u64,
    pub(super) storage_read_bytes: u64,
    pub(super) retained_compressed_bytes: u64,
    pub(super) compressed_host_allocation_calls: u64,
    pub(super) cugeo_raster_retained_host_bytes: u64,
    pub(super) preparation_duration_ns: u64,
    pub(super) known_flags: u64,
    pub(super) reserved: [u64; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CJpeg2000ExecutionReceiptV1 {
    pub(super) abi_size: u32,
    pub(super) flags: u32,
    pub(super) backend_policy: u32,
    pub(super) first_rejection: u32,
    pub(super) fallback: u32,
    pub(super) device_completion: u32,
    pub(super) discard_levels: u32,
    pub(super) reserved0: u32,
    pub(super) resolution_x_origin: u64,
    pub(super) resolution_y_origin: u64,
    pub(super) resolution_x_limit: u64,
    pub(super) resolution_y_limit: u64,
    pub(super) resolution_width: u64,
    pub(super) resolution_height: u64,
    pub(super) source_window_x: u64,
    pub(super) source_window_y: u64,
    pub(super) source_window_width: u64,
    pub(super) source_window_height: u64,
    pub(super) logical_output_bytes: u64,
    pub(super) addressed_output_bytes: u64,
    pub(super) caller_output_capacity_bytes: u64,
    pub(super) cugeo_raster_output_allocation_calls: u64,
    pub(super) device_scratch_capacity_bytes: u64,
    pub(super) device_scratch_high_water_bytes: u64,
    pub(super) device_scratch_allocation_calls: u64,
    pub(super) pinned_scratch_capacity_bytes: u64,
    pub(super) pinned_scratch_high_water_bytes: u64,
    pub(super) pinned_scratch_allocation_calls: u64,
    pub(super) foreign_device_capacity_bytes: u64,
    pub(super) foreign_device_high_water_bytes: u64,
    pub(super) foreign_pinned_capacity_bytes: u64,
    pub(super) foreign_pinned_high_water_bytes: u64,
    pub(super) compressed_h2d_bytes: u64,
    pub(super) d2h_bytes: u64,
    pub(super) d2d_bytes: u64,
    pub(super) conversion_bytes: u64,
    pub(super) intermediate_bytes: u64,
    pub(super) band_map_upload_bytes: u64,
    pub(super) host_controller_wait_ns: u64,
    pub(super) host_submission_ns: u64,
    pub(super) raw_processing_status: u32,
    pub(super) reserved1: u32,
    pub(super) known_flags: u64,
    pub(super) reserved: [u64; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CJpeg2000PoolOptionsV1 {
    pub(super) abi_size: u32,
    pub(super) flags: u32,
    pub(super) context: usize,
    pub(super) device_resource: *const CMemoryResource,
    pub(super) pinned_resource: *const CMemoryResource,
    pub(super) admission: *const CMemoryAdmission,
    pub(super) decoder_lanes: u32,
    pub(super) reserved0: u32,
    pub(super) arena_capacity_bytes: u64,
    pub(super) reserved: [u64; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CJpeg2000PoolInfoV1 {
    pub(super) abi_size: u32,
    pub(super) flags: u32,
    pub(super) device_resource: CMemoryResourceInfoV1,
    pub(super) pinned_resource: CMemoryResourceInfoV1,
    pub(super) decoder_lanes: u32,
    pub(super) lane_ceiling: u32,
    pub(super) warmed_lanes: u32,
    pub(super) state_capacity: u32,
    pub(super) warmed_states: u32,
    pub(super) leased_states: u32,
    pub(super) pending_banks: u32,
    pub(super) shutdown: u32,
    pub(super) reserved0: u32,
    pub(super) admission_capacity_bytes: u64,
    pub(super) reserved: [u64; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CJpeg2000BatchOptionsV1 {
    pub(super) abi_size: u32,
    pub(super) flags: u32,
    pub(super) context: usize,
    pub(super) stream: usize,
    pub(super) max_compressed_bytes: u64,
    pub(super) device_scratch_kind: u32,
    pub(super) pinned_scratch_kind: u32,
    pub(super) decoder_lanes: u32,
    pub(super) reserved0: u32,
    pub(super) device_scratch_capacity_bytes: u64,
    pub(super) pinned_scratch_capacity_bytes: u64,
    pub(super) arena_capacity_bytes: u64,
    pub(super) native_capacity_bytes: u64,
    pub(super) band_indexes: *const u32,
    pub(super) band_index_count: usize,
    pub(super) reserved: [u64; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CJpeg2000BatchOutputV1 {
    pub(super) abi_size: u32,
    pub(super) flags: u32,
    pub(super) dtype: u32,
    pub(super) layout: u32,
    pub(super) data: *mut c_void,
    pub(super) request_count: u64,
    pub(super) width: u64,
    pub(super) height: u64,
    pub(super) bands: u64,
    pub(super) batch_stride_bytes: u64,
    pub(super) row_stride_bytes: u64,
    pub(super) pixel_stride_bytes: u64,
    pub(super) band_stride_bytes: u64,
    pub(super) extent_bytes: u64,
    pub(super) reserved: [u64; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CJpeg2000BatchReceiptV1 {
    pub(super) abi_size: u32,
    pub(super) flags: u32,
    pub(super) schema_version: u32,
    pub(super) route: u32,
    pub(super) decoder_lanes: u32,
    pub(super) wave_count: u32,
    pub(super) blocking_wait_count: u32,
    pub(super) fallback: u32,
    pub(super) request_count: u64,
    pub(super) decode_count: u64,
    pub(super) reused_request_count: u64,
    pub(super) arena_bytes: u64,
    pub(super) output_bytes: u64,
    pub(super) device_to_device_bytes: u64,
    pub(super) host_to_device_bytes: u64,
    pub(super) retained_compressed_bytes: u64,
    pub(super) storage_read_bytes: u64,
    pub(super) device_scratch_high_water_bytes: u64,
    pub(super) pinned_scratch_high_water_bytes: u64,
    pub(super) duration_ns: u64,
    pub(super) known_flags: u64,
    pub(super) reserved: [u64; 4],
    pub(super) decoder_reused: u32,
    pub(super) lanes_reused: u32,
    pub(super) device_allocation_calls: u64,
    pub(super) pinned_allocation_calls: u64,
    pub(super) native_capacity_bytes: u64,
    pub(super) native_retained_bytes: u64,
    pub(super) native_peak_bytes: u64,
    pub(super) mapping_bytes: u64,
    pub(super) conversion_bytes: u64,
    pub(super) requested_bytes: u64,
    pub(super) decoded_bytes: u64,
}

#[repr(C)]
pub struct CJpeg2000WindowOptions {
    pub(super) abi_size: u32,
    pub(super) flags: u32,
    pub(super) decoder: CJpeg2000PrepareOptionsV1,
    pub(super) geometry: CReadGeometryRequest,
    pub(super) interpolation: u32,
    pub(super) discard_levels: u32,
    pub(super) has_source_nodata: u32,
    pub(super) reserved: u32,
    pub(super) source_nodata: f64,
    pub(super) band_indexes: *const u32,
    pub(super) band_index_count: usize,
}

#[repr(C)]
pub struct CReadSampleValues {
    pub(super) abi_size: u32,
    pub(super) has_source_nodata: u32,
    pub(super) source_nodata: f64,
    pub(super) output_fill: f64,
}

#[repr(C)]
pub struct CReadSamplingGrid {
    pub(super) abi_size: u32,
    pub(super) has_geometry: u32,
    pub(super) geometry: CReadGeometry,
    pub(super) source_width: usize,
    pub(super) source_height: usize,
    pub(super) destination_to_source: [f64; 6],
    pub(super) interpolation: u32,
    pub(super) reserved: u32,
}

#[repr(C)]
pub struct CJpeg2000AffineOptionsV1 {
    pub(super) abi_size: u32,
    pub(super) flags: u32,
    pub(super) decoder: CJpeg2000PrepareOptionsV1,
    pub(super) warp: CWarpOptions,
    pub(super) discard_levels: u32,
    pub(super) reserved0: u32,
    pub(super) reserved: [u64; 4],
    pub(super) band_indexes: *const u32,
    pub(super) band_index_count: usize,
}

#[repr(C)]
pub struct CDecodeSamplingIo {
    pub(super) abi_size: u32,
    pub(super) flags: u32,
    pub(super) decode_scratch: CRaster,
    pub(super) destination: CRaster,
    pub(super) status: *mut u8,
    pub(super) status_bytes: usize,
    pub(super) destination_validity: *mut u8,
    pub(super) destination_validity_bytes: usize,
    pub(super) reserved: [u64; 4],
    pub(super) sampled_scratch: *mut c_void,
    pub(super) sampled_scratch_bytes: usize,
}

#[repr(C)]
pub struct CNvTiffWindowReceipt {
    pub(super) abi_size: u32,
    pub(super) flags: u32,
    pub(super) completion: u32,
    pub(super) reserved0: u32,
    pub(super) sampling: CReadSamplingGrid,
    pub(super) scratch: CRaster,
    pub(super) decode_window: [usize; 4],
    pub(super) context: usize,
    pub(super) stream: usize,
    pub(super) decode_required: u32,
    pub(super) has_compute: u32,
    pub(super) compute: CComputeReceiptV1,
    pub(super) destination_capacity_bytes: u64,
    pub(super) status_capacity_bytes: u64,
    pub(super) public_wait_count: u64,
    pub(super) reserved: [u64; 4],
}

#[repr(C)]
pub struct CJpeg2000AffinePrepareReceiptV1 {
    pub(super) abi_size: u32,
    pub(super) flags: u32,
    pub(super) decode_required: u32,
    pub(super) discard_levels: u32,
    pub(super) allocator_calls_may_block_host: u32,
    pub(super) allocator_calls_may_synchronize_device: u32,
    pub(super) decoder: CJpeg2000PrepareReceiptV1,
    pub(super) scratch: CRaster,
    pub(super) sampled_scratch: CRaster,
    pub(super) sampling: CReadSamplingGrid,
    pub(super) destination_window: CWindow,
    pub(super) reserved: [u64; 4],
}

#[repr(C)]
pub struct CJpeg2000AffineExecutionReceiptV1 {
    pub(super) abi_size: u32,
    pub(super) flags: u32,
    pub(super) completion: u32,
    pub(super) fallback: u32,
    pub(super) decode_required: u32,
    pub(super) discard_levels: u32,
    pub(super) allocator_calls_may_block_host: u32,
    pub(super) allocator_calls_may_synchronize_device: u32,
    pub(super) decoder: CJpeg2000ExecutionReceiptV1,
    pub(super) compute: CComputeReceiptV1,
    pub(super) decode_scratch_capacity_bytes: u64,
    pub(super) destination_capacity_bytes: u64,
    pub(super) status_capacity_bytes: u64,
    pub(super) destination_validity_capacity_bytes: u64,
    pub(super) decoded_pixel_host_round_trip_bytes: u64,
    pub(super) public_wait_count: u64,
    pub(super) sampling: CReadSamplingGrid,
    pub(super) destination_window: CWindow,
    pub(super) reserved: [u64; 4],
    pub(super) sampled_scratch_capacity_bytes: u64,
    pub(super) band_map_upload_bytes: u64,
    pub(super) gather_bytes: u64,
}

const _: [(); 120] = [(); std::mem::size_of::<CJpeg2000PrepareOptionsV1>()];
const _: [(); 80] = [(); std::mem::size_of::<CJpeg2000SelectionV1>()];
const _: [(); 232] = [(); std::mem::size_of::<CJpeg2000PrepareReceiptV1>()];
const _: [(); 336] = [(); std::mem::size_of::<CJpeg2000ExecutionReceiptV1>()];
const _: [(); 128] = [(); std::mem::size_of::<CJpeg2000BatchOptionsV1>()];
const _: [(); 128] = [(); std::mem::size_of::<CJpeg2000BatchOutputV1>()];
const _: [(); 248] = [(); std::mem::size_of::<CJpeg2000BatchReceiptV1>()];
const _: [(); 320] = [(); std::mem::size_of::<CJpeg2000AffineOptionsV1>()];
const _: [(); 232] = [(); std::mem::size_of::<CDecodeSamplingIo>()];

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CReadPlanV1 {
    pub(super) abi_size: u32,
    pub(super) flags: u32,
    pub(super) executable: u32,
    pub(super) backend: u32,
    pub(super) output_residency: u32,
    pub(super) storage_layout: u32,
    pub(super) compression: u32,
    pub(super) io_strategy: u32,
    pub(super) destination_layout: u32,
    pub(super) conversions: u32,
    pub(super) image_index: u64,
    pub(super) window: CWindow,
    pub(super) sample_type: u32,
    pub(super) has_decoded_bytes: u32,
    pub(super) has_read_amplification: u32,
    pub(super) destination_layout_detail: u32,
    pub(super) block_width: u64,
    pub(super) block_height: u64,
    pub(super) selected_chunks: u64,
    pub(super) selected_bytes: u64,
    pub(super) decoded_bytes: u64,
    pub(super) temporary_bytes: u64,
    pub(super) cached_selected_chunks: u64,
    pub(super) chunk_cache_capacity_bytes: u64,
    pub(super) chunk_cache_resident_bytes: u64,
    pub(super) chunk_cache_high_water_bytes: u64,
    pub(super) working_memory_high_water_bytes: u64,
    pub(super) read_amplification: f64,
    pub(super) unsupported_reason_bytes: u64,
    pub(super) reserved: [u64; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CReadPolicyV1 {
    pub(super) abi_size: u32,
    pub(super) flags: u32,
    pub(super) backend: u32,
    pub(super) allow_sub_batches: u32,
    pub(super) max_workers: u32,
    pub(super) reserved0: u32,
    pub(super) memory_budget_bytes: u64,
    pub(super) reserved: [u64; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CReadRequestSpecV1 {
    pub(super) abi_size: u32,
    pub(super) flags: u32,
    pub(super) request_id: u64,
    pub(super) image_index: u64,
    pub(super) window: CWindow,
    pub(super) destination_sample_type: u32,
    pub(super) destination_residency: u32,
    pub(super) destination_width: u64,
    pub(super) destination_height: u64,
    pub(super) destination_bands: u64,
    pub(super) destination_row_stride_bytes: u64,
    pub(super) destination_pixel_stride_bytes: u64,
    pub(super) destination_band_stride_bytes: u64,
    pub(super) minimum_extent_bytes: u64,
    pub(super) reserved: [u64; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CReadRequestV1 {
    pub(super) abi_size: u32,
    pub(super) flags: u32,
    pub(super) request_id: u64,
    pub(super) image_index: u64,
    pub(super) window: CWindow,
    pub(super) destination: CNativeRasterV1,
    pub(super) reserved: [u64; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CReadBatchPlanInfoV1 {
    pub(super) abi_size: u32,
    pub(super) flags: u32,
    pub(super) plan_id: u64,
    pub(super) request_count: u64,
    pub(super) backend_policy: u32,
    pub(super) planned_backend: u32,
    pub(super) planned_io_strategy: u32,
    pub(super) allow_sub_batches: u32,
    pub(super) max_workers: u32,
    pub(super) worker_count: u32,
    pub(super) memory_budget_bytes: u64,
    pub(super) payload_arena_required_bytes: u64,
    pub(super) payload_arena_alignment_bytes: u64,
    pub(super) peak_encoded_staging_bytes: u64,
    pub(super) peak_endian_conversion_scratch_bytes: u64,
    pub(super) schedule_bytes: u64,
    pub(super) workspace_io_scratch_bytes: u64,
    pub(super) worker_stack_count: u64,
    pub(super) worker_stack_bytes: u64,
    pub(super) worker_queue_requested_bytes: u64,
    pub(super) worker_queue_capacity: u64,
    pub(super) total_retained_host_requested_bytes: u64,
    pub(super) retained_allocation_count: u64,
    pub(super) retained_heap_memory_resource: u32,
    pub(super) worker_stack_memory_resource: u32,
    pub(super) requested_byte_accounting_is_exact: u32,
    pub(super) allocator_bytes_are_exact: u32,
    pub(super) allocator_bytes_are_measured: u32,
    pub(super) reserved_memory0: u32,
    pub(super) chunk_cache_capacity_bytes: u64,
    pub(super) chunk_cache_resident_bytes: u64,
    pub(super) chunk_cache_high_water_bytes: u64,
    pub(super) device_bytes: u64,
    pub(super) pinned_host_bytes: u64,
    pub(super) host_to_device_transfer_bytes: u64,
    pub(super) device_to_host_transfer_bytes: u64,
    pub(super) codec_scratch_bytes: u64,
    pub(super) planned_subbatch_count: u64,
    pub(super) unique_blocks: u64,
    pub(super) duplicate_blocks: u64,
    pub(super) requested_bytes: u64,
    pub(super) stored_bytes: u64,
    pub(super) decoded_bytes: u64,
    pub(super) output_bytes: u64,
    pub(super) conversion_bytes: u64,
    pub(super) minimum_required_bytes: u64,
    pub(super) peak_planned_live_bytes: u64,
    pub(super) has_read_amplification: u32,
    pub(super) reserved1: u32,
    pub(super) read_amplification: f64,
    pub(super) reserved: [u64; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CReadResultV1 {
    pub(super) abi_size: u32,
    pub(super) flags: u32,
    pub(super) request_id: u64,
    pub(super) status: u32,
    pub(super) actual_backend: u32,
    pub(super) actual_io_strategy: u32,
    pub(super) reserved0: u32,
    pub(super) selected_blocks: u64,
    pub(super) requested_bytes: u64,
    pub(super) stored_bytes: u64,
    pub(super) decoded_bytes: u64,
    pub(super) output_bytes: u64,
    pub(super) conversion_bytes: u64,
    pub(super) reserved: [u64; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CReadWorkerDecisionV1 {
    pub(super) abi_size: u32,
    pub(super) flags: u32,
    pub(super) selection: u32,
    pub(super) worker_count: u32,
    pub(super) output_bytes: u64,
    pub(super) automatic_threshold_bytes: u64,
    pub(super) candidate_jobs: u64,
    pub(super) reserved: [u64; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CReadBatchReceiptV1 {
    pub(super) abi_size: u32,
    pub(super) flags: u32,
    pub(super) plan_id: u64,
    pub(super) completion: u32,
    pub(super) actual_backend: u32,
    pub(super) actual_io_strategy: u32,
    pub(super) worker_count: u32,
    pub(super) request_count: u64,
    pub(super) completed_requests: u64,
    pub(super) completed_prefix: u64,
    pub(super) cancelled_requests: u64,
    pub(super) failed_requests: u64,
    pub(super) system_calls: u64,
    pub(super) storage_read_time_ns: u64,
    pub(super) decode_endian_predictor_time_ns: u64,
    pub(super) scatter_conversion_time_ns: u64,
    pub(super) unique_blocks: u64,
    pub(super) duplicate_blocks: u64,
    pub(super) requested_bytes: u64,
    pub(super) stored_bytes: u64,
    pub(super) decoded_bytes: u64,
    pub(super) output_bytes: u64,
    pub(super) conversion_bytes: u64,
    pub(super) cache_hits: u64,
    pub(super) subbatch_count: u64,
    pub(super) peak_planned_live_bytes: u64,
    pub(super) active_payload_high_water_bytes: u64,
    pub(super) transient_host_high_water_bytes: u64,
    pub(super) retained_plan_requested_bytes: u64,
    pub(super) execution_allocation_count: u64,
    pub(super) execution_allocation_bytes: u64,
    pub(super) execution_memory_resource: u32,
    pub(super) execution_requested_byte_accounting_is_exact: u32,
    pub(super) execution_allocator_bytes_are_exact: u32,
    pub(super) execution_allocator_bytes_are_measured: u32,
    pub(super) physical_storage_range_count: u64,
    pub(super) device_bytes: u64,
    pub(super) pinned_host_bytes: u64,
    pub(super) host_to_device_transfer_bytes: u64,
    pub(super) device_to_host_transfer_bytes: u64,
    pub(super) codec_scratch_bytes: u64,
    pub(super) has_read_amplification: u32,
    pub(super) reserved1: u32,
    pub(super) read_amplification: f64,
    pub(super) reserved: [u64; 4],
}

const _: [(); 96] = [(); std::mem::size_of::<CDatasetInfoV1>()];
const _: [(); 192] = [(); std::mem::size_of::<CImageInfoV1>()];
const _: [(); 104] = [(); std::mem::size_of::<CBandInfoV1>()];
const _: [(); 344] = [(); std::mem::size_of::<CGdsReadReceiptV1>()];
const _: [(); 160] = [(); std::mem::size_of::<CGeoreferenceV1>()];
const _: [(); 240] = [(); std::mem::size_of::<CReadPlanV1>()];
const _: [(); 64] = [(); std::mem::size_of::<CReadPolicyV1>()];
const _: [(); 160] = [(); std::mem::size_of::<CReadRequestSpecV1>()];
const _: [(); 208] = [(); std::mem::size_of::<CReadRequestV1>()];
const _: [(); 368] = [(); std::mem::size_of::<CReadBatchPlanInfoV1>()];
const _: [(); 72] = [(); std::mem::size_of::<CReadWorkerDecisionV1>()];
const _: [(); 112] = [(); std::mem::size_of::<CReadResultV1>()];
const _: [(); 336] = [(); std::mem::size_of::<CReadBatchReceiptV1>()];

#[repr(C)]
pub struct CGrid {
    pub(super) abi_size: u32,
    pub(super) reserved: u32,
    pub(super) width: usize,
    pub(super) height: usize,
    pub(super) transform: [f64; 6],
}

#[repr(C)]
pub struct CGridOverride {
    pub(super) abi_size: u32,
    pub(super) kind: u32,
    pub(super) resolution: [f64; 2],
    pub(super) width: usize,
    pub(super) height: usize,
}

#[repr(C)]
pub struct CReprojectOptions {
    pub(super) abi_size: u32,
    pub(super) source_crs: *const c_char,
    pub(super) destination_crs: *const c_char,
    pub(super) dtype: u32,
    pub(super) interpolation: u32,
    pub(super) has_source_nodata: u32,
    pub(super) reserved: u32,
    pub(super) bands: usize,
    pub(super) source_nodata: f64,
    pub(super) output_fill: f64,
    pub(super) source_grid: CGrid,
    pub(super) destination_grid: CGrid,
    pub(super) nodata_policy: u32,
    pub(super) invalid_output_policy: u32,
}

#[repr(C)]
pub struct CFileWarpOptions {
    pub(super) abi_size: u32,
    pub(super) flags: u32,
    pub(super) memory_budget_bytes: usize,
    pub(super) preferred_width: usize,
    pub(super) preferred_height: usize,
    pub(super) minimum_width: usize,
    pub(super) minimum_height: usize,
    pub(super) retained_auxiliary_bytes: usize,
    pub(super) retained_creation_bytes: usize,
}

#[repr(C)]
pub struct CFileSource {
    pub abi_size: u32,
    pub kind: u32,
    pub handle: *const c_void,
}

#[repr(C)]
pub struct CRpcModelV1 {
    pub(super) abi_size: u32,
    pub(super) flags: u32,
    pub(super) values: [f64; 92],
    pub(super) reserved: [u64; 4],
}

const _: [(); 776] = [(); std::mem::size_of::<CRpcModelV1>()];

#[repr(C)]
pub struct CReducerOptionsV1 {
    pub(super) abi_size: u32,
    pub(super) flags: u32,
    pub(super) kind: u32,
    pub(super) bands: u32,
    pub(super) dtype: u32,
    pub(super) key_dtype: u32,
    pub(super) accumulation_precision: u32,
    pub(super) output_precision: u32,
    pub(super) variance_mode: u32,
    pub(super) key_direction: u32,
    pub(super) tie_time: u32,
    pub(super) tie_ordinal: u32,
    pub(super) qa_direction: u32,
    pub(super) score_direction: u32,
    pub(super) metric_direction: u32,
    pub(super) has_target_timestamp: u32,
    pub(super) quantile: f64,
    pub(super) target_timestamp: i64,
    pub(super) fill: f64,
    pub(super) reserved: [u64; 4],
}

const _: [(); 120] = [(); std::mem::size_of::<CReducerOptionsV1>()];

#[repr(C)]
pub struct CCompositeOptionsV1 {
    pub(super) abi_size: u32,
    pub(super) flags: u32,
    pub(super) output_width: usize,
    pub(super) output_height: usize,
    pub(super) output_bands: usize,
    pub(super) output_dtype: u32,
    pub(super) candidate_dtype: u32,
    pub(super) candidate_bands: usize,
    pub(super) output_transform: [f64; 6],
    pub(super) has_output_epsg: u32,
    pub(super) output_epsg: u32,
    pub(super) scene_order: u32,
    pub(super) duplicate_scenes: u32,
    pub(super) upstream_failures: u32,
    pub(super) products: u32,
    pub(super) has_max_workspace_bytes: u32,
    pub(super) max_workspace_bytes: usize,
    pub(super) reserved: [u64; 4],
}

const _: [(); 168] = [(); std::mem::size_of::<CCompositeOptionsV1>()];

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CCompositeTileV1 {
    pub(super) abi_size: u32,
    pub(super) flags: u32,
    pub(super) x: usize,
    pub(super) y: usize,
    pub(super) width: usize,
    pub(super) height: usize,
    pub(super) reserved: [u64; 4],
}

const _: [(); 72] = [(); std::mem::size_of::<CCompositeTileV1>()];

#[repr(C)]
pub struct CCompositeCandidateV1 {
    pub(super) abi_size: u32,
    pub(super) flags: u32,
    pub(super) values: CRaster,
    pub(super) validity: *const u8,
    pub(super) validity_bytes: usize,
    pub(super) status: *const u8,
    pub(super) status_bytes: usize,
    pub(super) key: *const f64,
    pub(super) key_bytes: usize,
    pub(super) qa_class: *const u32,
    pub(super) qa_class_bytes: usize,
    pub(super) score: *const f64,
    pub(super) score_bytes: usize,
    pub(super) metric: *const f64,
    pub(super) metric_bytes: usize,
    pub(super) scene_id: u64,
    pub(super) timestamp: i64,
    pub(super) scene_ordinal: u64,
    pub(super) reserved: [u64; 4],
}

const _: [(); 232] = [(); std::mem::size_of::<CCompositeCandidateV1>()];

#[repr(C)]
pub struct CCompositeOutputV1 {
    pub(super) abi_size: u32,
    pub(super) flags: u32,
    pub(super) destination: CRaster,
    pub(super) validity: *mut u8,
    pub(super) validity_bytes: usize,
    pub(super) status: *mut u8,
    pub(super) status_bytes: usize,
    pub(super) count: *mut u64,
    pub(super) count_bytes: usize,
    pub(super) scene_id: *mut u64,
    pub(super) scene_id_bytes: usize,
    pub(super) timestamp: *mut i64,
    pub(super) timestamp_bytes: usize,
    pub(super) scene_ordinal: *mut u64,
    pub(super) scene_ordinal_bytes: usize,
    pub(super) selected_key: *mut f64,
    pub(super) selected_key_bytes: usize,
    pub(super) uncertainty: CRaster,
    pub(super) reserved: [u64; 4],
}

const _: [(); 296] = [(); std::mem::size_of::<CCompositeOutputV1>()];

pub struct CCompositeHostSession {
    pub(super) session: NativeCompositeHostSession<'static>,
    pub(super) bands: usize,
    pub(super) dtype: DataType,
    pub(super) output_f64: bool,
    pub(super) products: OutputProducts,
    pub(super) f64_staging_receipt: CompositeF64StagingReceipt,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct CCompositeComputeReceiptV2 {
    pub(crate) abi_size: u32,
    pub(crate) flags: u32,
    pub(crate) schema_version: u32,
    pub(crate) backend: u32,
    pub(crate) phase: u32,
    pub(crate) cuda_backend_built: u32,
    pub(crate) source_present: u32,
    pub(crate) destination_present: u32,
    pub(crate) completion_observed: u32,
    pub(crate) semantic_conversion_bytes_exact: u32,
    pub(crate) memory_scope: u32,
    pub(crate) library_allocation_count_exact: u32,
    pub(crate) library_allocated_bytes_exact: u32,
    pub(crate) active_memory_high_water_exact: u32,
    pub(crate) source_layout: u32,
    pub(crate) source_route: u32,
    pub(crate) destination_layout: u32,
    pub(crate) destination_route: u32,
    pub(crate) candidate_dtype: u32,
    pub(crate) output_dtype: u32,
    pub(crate) bands: u64,
    pub(crate) passes: u64,
    pub(crate) source_element_bytes: u64,
    pub(crate) source_row_stride_bytes: u64,
    pub(crate) source_pixel_stride_bytes: u64,
    pub(crate) source_band_stride_bytes: u64,
    pub(crate) source_logical_bytes: u64,
    pub(crate) source_addressed_bytes: u64,
    pub(crate) destination_element_bytes: u64,
    pub(crate) destination_row_stride_bytes: u64,
    pub(crate) destination_pixel_stride_bytes: u64,
    pub(crate) destination_band_stride_bytes: u64,
    pub(crate) destination_logical_bytes: u64,
    pub(crate) destination_addressed_bytes: u64,
    pub(crate) f64_source_submissions: u64,
    pub(crate) single_band_submissions: u64,
    pub(crate) bip_submissions: u64,
    pub(crate) bsq_submissions: u64,
    pub(crate) bil_submissions: u64,
    pub(crate) general_submissions: u64,
    pub(crate) layout_conversion_bytes: u64,
    pub(crate) copy_bytes: u64,
    pub(crate) native_to_f64_input_bytes: u64,
    pub(crate) native_to_f64_output_bytes: u64,
    pub(crate) accumulator_to_native_input_bytes: u64,
    pub(crate) accumulator_to_native_output_bytes: u64,
    pub(crate) host_to_device_transfer_bytes: u64,
    pub(crate) device_to_host_transfer_bytes: u64,
    pub(crate) device_to_device_copy_bytes: u64,
    pub(crate) caller_state_bytes: u64,
    pub(crate) caller_state_extent_bytes: u64,
    pub(crate) caller_scratch_bytes: u64,
    pub(crate) caller_scratch_extent_bytes: u64,
    pub(crate) library_allocation_count: u64,
    pub(crate) library_allocated_bytes: u64,
    pub(crate) active_memory_high_water_bytes: u64,
    pub(crate) cuda_event_count: u64,
    pub(crate) enqueue_time_ns: u64,
    pub(crate) completion_time_ns: u64,
    pub(crate) reserved: [u64; 8],
}

#[cfg(target_pointer_width = "64")]
const _: [(); 456] = [(); std::mem::size_of::<CCompositeComputeReceiptV2>()];

#[derive(Clone, Copy, Default)]
pub(super) struct CompositeF64StagingReceipt {
    pub(super) destination: Option<CompositeRasterLayoutReceipt>,
    pub(super) layout_conversion_bytes: u64,
    pub(super) copy_bytes: u64,
    pub(super) allocation_count: u64,
    pub(super) allocated_bytes: usize,
    pub(super) completion_time_ns: u64,
}

#[repr(C)]
pub struct CTerrainOptionsV1 {
    pub(super) abi_size: u32,
    pub(super) flags: u32,
    pub(super) width: usize,
    pub(super) height: usize,
    pub(super) transform: [f64; 6],
    pub(super) crs: *const c_char,
    pub(super) interpolation: u32,
    pub(super) dtype: u32,
    pub(super) has_nodata: u32,
    pub(super) units: u32,
    pub(super) vertical_reference: u32,
    pub(super) reserved0: u32,
    pub(super) reserved1: u32,
    pub(super) scale: f64,
    pub(super) offset: f64,
    pub(super) nodata: f64,
    pub(super) reserved: [u64; 4],
}

const _: [(); 168] = [(); std::mem::size_of::<CTerrainOptionsV1>()];

#[repr(C)]
pub struct COrthorectOptionsV1 {
    pub(super) abi_size: u32,
    pub(super) flags: u32,
    pub(super) source_width: usize,
    pub(super) source_height: usize,
    pub(super) source_bands: usize,
    pub(super) source_dtype: u32,
    pub(super) interpolation: u32,
    pub(super) destination_width: usize,
    pub(super) destination_height: usize,
    pub(super) destination_transform: [f64; 6],
    pub(super) destination_crs: *const c_char,
    pub(super) has_source_nodata: u32,
    pub(super) source_nodata: f64,
    pub(super) output_fill: f64,
    pub(super) terrain_grid_directory: *const c_char,
    pub(super) terrain_coordinate_epoch: f64,
    pub(super) terrain_vertical_crs: *const c_char,
    pub(super) has_terrain_coordinate_epoch: u32,
    pub(super) reserved: [u64; 1],
}

const _: [(); 176] = [(); std::mem::size_of::<COrthorectOptionsV1>()];

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CTerrainIoV1 {
    pub(super) abi_size: u32,
    pub(super) flags: u32,
    pub(super) data: *mut c_void,
    pub(super) extent_bytes: usize,
    pub(super) origin_x: usize,
    pub(super) origin_y: usize,
    pub(super) width: usize,
    pub(super) height: usize,
    pub(super) row_stride_bytes: usize,
    pub(super) pixel_stride_bytes: usize,
    pub(super) dtype: u32,
    pub(super) reserved0: u32,
    pub(super) validity: *const u8,
    pub(super) validity_bytes: usize,
    pub(super) reserved: [u64; 4],
}

const _: [(); 128] = [(); std::mem::size_of::<CTerrainIoV1>()];

#[repr(C)]
#[derive(Clone, Copy)]
pub struct COrthorectTileV1 {
    pub(super) abi_size: u32,
    pub(super) flags: u32,
    pub(super) x: usize,
    pub(super) y: usize,
    pub(super) width: usize,
    pub(super) height: usize,
    pub(super) reserved: [u64; 4],
}

const _: [(); 72] = [(); std::mem::size_of::<COrthorectTileV1>()];

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CGeometryResultV1 {
    pub(super) abi_size: u32,
    pub(super) flags: u32,
    pub(super) tile_x: usize,
    pub(super) tile_y: usize,
    pub(super) tile_width: usize,
    pub(super) tile_height: usize,
    pub(super) has_source_window: u32,
    pub(super) reserved0: u32,
    pub(super) source_x: usize,
    pub(super) source_y: usize,
    pub(super) source_width: usize,
    pub(super) source_height: usize,
    pub(super) eligible_pixels: u64,
    pub(super) rejected_pixels: u64,
    pub(super) horizontal_coordinate_failures: u64,
    pub(super) terrain_coordinate_failures: u64,
    pub(super) terrain_coverage_failures: u64,
    pub(super) terrain_nodata_failures: u64,
    pub(super) terrain_vertical_failures: u64,
    pub(super) sensor_footprint_failures: u64,
    pub(super) sensor_numerical_failures: u64,
    pub(super) source_coverage_failures: u64,
    pub(super) source_nodata_failures: u64,
    pub(super) reserved: [u64; 4],
}

const _: [(); 200] = [(); std::mem::size_of::<CGeometryResultV1>()];

#[repr(C)]
#[derive(Clone, Copy)]
pub struct COrthorectResultV1 {
    pub(super) abi_size: u32,
    pub(super) flags: u32,
    pub(super) tile_x: usize,
    pub(super) tile_y: usize,
    pub(super) tile_width: usize,
    pub(super) tile_height: usize,
    pub(super) has_source_window: u32,
    pub(super) has_source_origin: u32,
    pub(super) source_x: usize,
    pub(super) source_y: usize,
    pub(super) source_width: usize,
    pub(super) source_height: usize,
    pub(super) source_origin_x: usize,
    pub(super) source_origin_y: usize,
    pub(super) valid_pixels: u64,
    pub(super) horizontal_coordinate_failures: u64,
    pub(super) terrain_coordinate_failures: u64,
    pub(super) terrain_coverage_failures: u64,
    pub(super) terrain_nodata_failures: u64,
    pub(super) terrain_vertical_failures: u64,
    pub(super) sensor_footprint_failures: u64,
    pub(super) sensor_numerical_failures: u64,
    pub(super) source_coverage_failures: u64,
    pub(super) source_nodata_failures: u64,
    pub(super) reserved: [u64; 4],
}

const _: [(); 208] = [(); std::mem::size_of::<COrthorectResultV1>()];

#[repr(C)]
pub struct COrthorectIoV1 {
    pub(super) abi_size: u32,
    pub(super) flags: u32,
    pub(super) has_source: u32,
    pub(super) reserved0: u32,
    pub(super) source: CRaster,
    pub(super) source_origin_x: usize,
    pub(super) source_origin_y: usize,
    pub(super) destination: CRaster,
    pub(super) source_validity: *const u8,
    pub(super) source_validity_bytes: usize,
    pub(super) destination_validity: *mut u8,
    pub(super) destination_validity_bytes: usize,
    pub(super) status: *mut u8,
    pub(super) status_bytes: usize,
    pub(super) reserved: [u64; 4],
}

const _: [(); 256] = [(); std::mem::size_of::<COrthorectIoV1>()];

#[repr(C)]
pub struct COrthorectFileOptionsV1 {
    pub(super) abi_size: u32,
    pub(super) flags: u32,
    pub(super) image_index: usize,
    pub(super) dem_image_index: usize,
    pub(super) preferred_width: usize,
    pub(super) preferred_height: usize,
    pub(super) minimum_width: usize,
    pub(super) minimum_height: usize,
    pub(super) budget_bytes: usize,
    pub(super) dem_decoder: u32,
    pub(super) image_decoder: u32,
    pub(super) geometry_backend: u32,
    pub(super) sampler_backend: u32,
    pub(super) allocator: u32,
    pub(super) buffers: u32,
    pub(super) reserved: [u64; 5],
}

const _: [(); 128] = [(); std::mem::size_of::<COrthorectFileOptionsV1>()];

#[repr(C)]
pub struct COrthorectFileOutputV1 {
    pub(super) abi_size: u32,
    pub(super) flags: u32,
    pub(super) destination: CRaster,
    pub(super) destination_validity: *mut u8,
    pub(super) destination_validity_bytes: usize,
    pub(super) status: *mut u8,
    pub(super) status_bytes: usize,
    pub(super) reserved: [u64; 4],
}

const _: [(); 144] = [(); std::mem::size_of::<COrthorectFileOutputV1>()];

#[cfg(feature = "orthorect")]
pub(super) enum COrthorectGeometryInner {
    Host {
        geometry: Box<OrthorectifyGeometryView<'static>>,
        plan_start: usize,
        scratch_start: usize,
        scratch_bytes: usize,
    },
    #[cfg(feature = "cuda")]
    Cuda(OrthorectifyCudaGeometry),
}

#[cfg(feature = "orthorect")]
pub struct COrthorectGeometry {
    pub(super) inner: COrthorectGeometryInner,
}

#[cfg(not(feature = "orthorect"))]
pub struct COrthorectGeometry;

#[cfg(all(feature = "cuda", feature = "orthorect"))]
pub struct COrthorectPrepared {
    pub(super) prepared: Rc<OrthorectifyPrepared>,
}

#[cfg(not(all(feature = "cuda", feature = "orthorect")))]
pub struct COrthorectPrepared;

#[cfg(all(feature = "cuda", feature = "orthorect"))]
#[repr(transparent)]
pub struct COrthorectExecution {
    pub(super) execution: OrthorectifyCudaExecution,
}

#[cfg(not(all(feature = "cuda", feature = "orthorect")))]
pub struct COrthorectExecution;

#[cfg(feature = "orthorect")]
pub(super) enum COrthorectFileExecutionReceipt {
    Host(OrthorectifyFileReceipt),
    #[cfg(feature = "cuda")]
    Device(OrthorectifyDeviceFileReceiptV2),
}

#[cfg(feature = "orthorect")]
pub struct COrthorectFileExecution {
    pub(super) receipt: COrthorectFileExecutionReceipt,
}

#[cfg(not(feature = "orthorect"))]
pub struct COrthorectFileExecution;

#[cfg(feature = "orthorect")]
pub struct COrthorectFilePlan {
    pub(super) plan: Arc<OrthorectifyFilePlan>,
}

#[cfg(not(feature = "orthorect"))]
pub struct COrthorectFilePlan;

#[cfg(feature = "orthorect")]
pub struct COrthorectCancellation {
    pub(super) cancellation: OrthorectifyCancellation,
}

#[cfg(not(feature = "orthorect"))]
pub struct COrthorectCancellation;

#[cfg(feature = "orthorect")]
pub struct COrthorectHostBuffers {
    pub(super) buffers: OrthorectifyHostBuffers,
}

#[cfg(not(feature = "orthorect"))]
pub struct COrthorectHostBuffers;

#[repr(C)]
pub struct COrthorectCudaFileArenaV1 {
    pub(super) abi_size: u32,
    pub(super) flags: u32,
    pub(super) terrain: *mut c_void,
    pub(super) terrain_extent_bytes: usize,
    pub(super) scratch: *mut c_void,
    pub(super) scratch_extent_bytes: usize,
    pub(super) image: *mut c_void,
    pub(super) image_extent_bytes: usize,
    pub(super) image_row_stride_bytes: usize,
    pub(super) image_pixel_stride_bytes: usize,
    pub(super) image_band_stride_bytes: usize,
    pub(super) status: *mut u8,
    pub(super) status_extent_bytes: usize,
    pub(super) validity: *mut u8,
    pub(super) validity_extent_bytes: usize,
    pub(super) reserved: [u64; 4],
}

const _: [(); 144] = [(); std::mem::size_of::<COrthorectCudaFileArenaV1>()];

#[repr(u32)]
pub(super) enum CSensorResult {
    Success = 0,
    OutsideFootprint = 1,
    NumericalFailure = 2,
}

#[cfg(test)]
std::thread_local! {
    /* These synchronous C-boundary injections belong to the test that arms
     * them. Process-global "fail next" flags let an unrelated parallel test
     * consume the failure before the arming test reaches its call. */
    pub(super) static FAIL_NEXT_PHASE2_HANDLE_ALLOCATION: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    pub(super) static FAIL_NEXT_PHASE2_EXECUTION_ALLOCATION: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    pub(super) static PANIC_NEXT_PHASE2_EXECUTION_AFTER_REQUEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}
#[cfg(test)]
pub(super) static PHASE2_EXECUTION_STORAGE_DROPS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

pub(crate) fn try_box<T>(value: T) -> Result<Box<T>> {
    #[cfg(test)]
    if FAIL_NEXT_PHASE2_HANDLE_ALLOCATION.with(|flag| flag.replace(false)) {
        return Err(Error::ResourceLimit(String::new()));
    }
    let layout = std::alloc::Layout::new::<T>();
    if layout.size() == 0 {
        return Ok(Box::new(value));
    }
    let pointer = unsafe { std::alloc::alloc(layout).cast::<T>() };
    if pointer.is_null() {
        return Err(Error::ResourceLimit(String::new()));
    }
    unsafe {
        ptr::write(pointer, value);
        Ok(Box::from_raw(pointer))
    }
}

pub(super) unsafe fn plan_ref<'a>(plan: *const Arc<AffinePlan>) -> Result<&'a Arc<AffinePlan>> {
    plan.as_ref()
        .ok_or_else(|| Error::InvalidArgument("plan is null".into()))
}

pub(super) unsafe fn raster_ref<'a>(raster: &CRaster) -> Result<Raster<'a>> {
    abi(raster.abi_size, std::mem::size_of::<CRaster>(), "raster")?;
    Raster::from_raw(
        raster.data.cast(),
        raster.extent_bytes,
        raster.width,
        raster.height,
        raster.bands,
        raster.row_stride_bytes,
        raster.pixel_stride_bytes,
        raster.band_stride_bytes,
        DataType::from_u32(raster.dtype)?,
    )
}

pub(super) unsafe fn raster_mut<'a>(raster: &CRaster) -> Result<RasterMut<'a>> {
    abi(raster.abi_size, std::mem::size_of::<CRaster>(), "raster")?;
    RasterMut::from_raw(
        raster.data.cast(),
        raster.extent_bytes,
        raster.width,
        raster.height,
        raster.bands,
        raster.row_stride_bytes,
        raster.pixel_stride_bytes,
        raster.band_stride_bytes,
        DataType::from_u32(raster.dtype)?,
    )
}

pub(super) fn raster_residency(value: u32, name: &str) -> Result<Residency> {
    match value {
        C_RESIDENCY_HOST => Ok(Residency::Host),
        C_RESIDENCY_PINNED_HOST => Ok(Residency::PinnedHost),
        C_RESIDENCY_CUDA_DEVICE => Ok(Residency::CudaDevice),
        _ => Err(Error::InvalidArgument(format!(
            "{name} residency code {value} is invalid"
        ))),
    }
}

pub(super) unsafe fn layout_copy_raster_ref<'a>(
    raster: &CRaster,
    residency: Residency,
    name: &str,
) -> Result<RasterView<'a>> {
    abi(raster.abi_size, std::mem::size_of::<CRaster>(), name)?;
    unsafe {
        RasterView::from_raw(
            raster.data.cast(),
            raster.extent_bytes,
            raster.width,
            raster.height,
            raster.bands,
            raster.row_stride_bytes,
            raster.pixel_stride_bytes,
            raster.band_stride_bytes,
            DataType::from_u32(raster.dtype)?,
            residency,
        )
    }
}

pub(super) unsafe fn layout_copy_raster_mut<'a>(
    raster: &CRaster,
    residency: Residency,
    name: &str,
) -> Result<RasterViewMut<'a>> {
    abi(raster.abi_size, std::mem::size_of::<CRaster>(), name)?;
    unsafe {
        RasterViewMut::from_raw(
            raster.data.cast(),
            raster.extent_bytes,
            raster.width,
            raster.height,
            raster.bands,
            raster.row_stride_bytes,
            raster.pixel_stride_bytes,
            raster.band_stride_bytes,
            DataType::from_u32(raster.dtype)?,
            residency,
        )
    }
}

pub(super) unsafe fn native_raster_mut_with_extent<'a>(
    raster: &CNativeRasterV1,
    extent_bytes: usize,
) -> Result<NativeRasterMut<'a>> {
    abi(
        raster.abi_size,
        std::mem::size_of::<CNativeRasterV1>(),
        "native_raster_v1",
    )?;
    if raster.flags != 0 {
        return Err(Error::InvalidArgument(
            "native_raster_v1.flags must be zero".into(),
        ));
    }
    if raster.reserved.iter().any(|reserved| *reserved != 0) {
        return Err(Error::InvalidArgument(
            "native_raster_v1.reserved fields must be zero".into(),
        ));
    }
    if raster.residency != C_RESIDENCY_HOST {
        return Err(Error::Unsupported(
            "native_raster_v1 requires host residency in ABI v1".into(),
        ));
    }
    if extent_bytes > raster.extent_bytes {
        return Err(Error::Buffer(format!(
            "native_raster_v1 requires {extent_bytes} bytes but its declared extent is {}",
            raster.extent_bytes
        )));
    }
    let sample_type = c_native_sample_type(raster.sample_type)?;
    NativeRasterMut::from_raw(
        raster.data.cast(),
        extent_bytes,
        raster.width,
        raster.height,
        raster.bands,
        raster.row_stride_bytes,
        raster.pixel_stride_bytes,
        raster.band_stride_bytes,
        sample_type,
    )
}

pub(super) unsafe fn native_raster_mut<'a>(
    raster: &CNativeRasterV1,
) -> Result<NativeRasterMut<'a>> {
    native_raster_mut_with_extent(raster, raster.extent_bytes)
}

pub(super) unsafe fn native_raster<'a>(raster: &CNativeRasterV1) -> Result<NativeRaster<'a>> {
    abi(
        raster.abi_size,
        std::mem::size_of::<CNativeRasterV1>(),
        "native_raster_v1",
    )?;
    if raster.flags != 0 {
        return Err(Error::InvalidArgument(
            "native_raster_v1.flags must be zero".into(),
        ));
    }
    if raster.reserved.iter().any(|reserved| *reserved != 0) {
        return Err(Error::InvalidArgument(
            "native_raster_v1.reserved fields must be zero".into(),
        ));
    }
    if raster.residency != C_RESIDENCY_HOST {
        return Err(Error::Unsupported(
            "native_raster_v1 requires host residency in ABI v1".into(),
        ));
    }
    NativeRaster::from_raw(
        raster.data.cast_const().cast(),
        raster.extent_bytes,
        raster.width,
        raster.height,
        raster.bands,
        raster.row_stride_bytes,
        raster.pixel_stride_bytes,
        raster.band_stride_bytes,
        c_native_sample_type(raster.sample_type)?,
    )
}

pub(super) unsafe fn native_device_raster<'a>(
    raster: &CNativeRasterV1,
) -> Result<NativeDeviceRaster<'a>> {
    abi(
        raster.abi_size,
        std::mem::size_of::<CNativeRasterV1>(),
        "native_raster_v1",
    )?;
    if raster.flags != 0 {
        return Err(Error::InvalidArgument(
            "native_raster_v1.flags must be zero".into(),
        ));
    }
    if raster.reserved.iter().any(|reserved| *reserved != 0) {
        return Err(Error::InvalidArgument(
            "native_raster_v1.reserved fields must be zero".into(),
        ));
    }
    if raster.residency != C_RESIDENCY_CUDA_DEVICE {
        return Err(Error::Unsupported(
            "native device raster requires CUDA-device residency".into(),
        ));
    }
    NativeDeviceRaster::from_raw(
        raster.data.cast_const().cast(),
        raster.extent_bytes,
        raster.width,
        raster.height,
        raster.bands,
        raster.row_stride_bytes,
        raster.pixel_stride_bytes,
        raster.band_stride_bytes,
        c_native_sample_type(raster.sample_type)?,
    )
}

pub(super) fn c_native_sample_type(value: u32) -> Result<NativeSampleType> {
    match value {
        C_SAMPLE_UINT8 => Ok(NativeSampleType::U8),
        C_SAMPLE_UINT16 => Ok(NativeSampleType::U16),
        C_SAMPLE_INT16 => Ok(NativeSampleType::I16),
        C_SAMPLE_INT32 => Ok(NativeSampleType::I32),
        C_SAMPLE_FLOAT32 => Ok(NativeSampleType::F32),
        C_SAMPLE_FLOAT64 => Ok(NativeSampleType::F64),
        value => Err(Error::Unsupported(format!(
            "native TIFF sample type code {value}"
        ))),
    }
}

pub(super) unsafe fn optional_slice<'a>(
    pointer: *const u8,
    length: usize,
    name: &str,
) -> Result<Option<&'a [u8]>> {
    if pointer.is_null() {
        if length == 0 {
            Ok(None)
        } else {
            Err(Error::Buffer(format!("{name} is null with nonzero extent")))
        }
    } else {
        Ok(Some(slice::from_raw_parts(pointer, length)))
    }
}

pub(super) unsafe fn optional_slice_mut<'a>(
    pointer: *mut u8,
    length: usize,
    name: &str,
) -> Result<Option<&'a mut [u8]>> {
    if pointer.is_null() {
        if length == 0 {
            Ok(None)
        } else {
            Err(Error::Buffer(format!("{name} is null with nonzero extent")))
        }
    } else {
        Ok(Some(slice::from_raw_parts_mut(pointer, length)))
    }
}

pub(super) unsafe fn write_string(
    value: &str,
    buffer: *mut c_char,
    capacity: usize,
    required: *mut usize,
) -> Result<()> {
    if required.is_null() {
        return Err(Error::InvalidArgument(
            "required-size pointer is null".into(),
        ));
    }
    *required = value.len() + 1;
    if buffer.is_null() {
        return if capacity == 0 {
            Ok(())
        } else {
            Err(Error::InvalidArgument(
                "string buffer is null with nonzero capacity".into(),
            ))
        };
    }
    if capacity < value.len() + 1 {
        return Err(Error::Buffer(format!(
            "string buffer needs {} bytes",
            value.len() + 1
        )));
    }
    ptr::copy_nonoverlapping(value.as_ptr(), buffer.cast(), value.len());
    *buffer.add(value.len()) = 0;
    Ok(())
}

/// Demanded primary-image metadata and known source admission payload.
#[repr(C)]
pub struct CFileSourceFacts {
    pub abi_size: u32,
    pub flags: u32,
    pub width: usize,
    pub height: usize,
    pub bands: usize,
    pub sample_type: u32,
    pub has_nodata: u32,
    pub nodata: f64,
    pub has_transform: u32,
    pub reserved: u32,
    pub transform: [f64; 6],
    pub retained_bytes: usize,
    pub opening_peak_bytes: usize,
    pub budget_bytes: usize,
    pub retained_input_bytes: usize,
    pub crs_bytes: usize,
    pub query_peak_bytes: usize,
}

#[cfg(test)]
include!("../../tests/abi/generated/src_ffi_descriptors.rs");

#[cfg(feature = "cuda")]
pub(super) unsafe fn native_device_raster_mut<'a>(
    value: *const CNativeRasterV1,
) -> Result<crate::tiff::NativeDeviceRasterMut<'a>> {
    let value = value
        .as_ref()
        .ok_or_else(|| Error::InvalidArgument("null native device output".into()))?;
    let view = native_device_raster(value)?;
    crate::tiff::NativeDeviceRasterMut::from_raw(
        view.as_ptr().cast_mut(),
        view.extent_bytes(),
        view.width(),
        view.height(),
        view.bands(),
        view.row_stride(),
        view.pixel_stride(),
        view.band_stride(),
        view.sample_type(),
    )
}
