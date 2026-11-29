// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

pub(in crate::ffi) unsafe fn fill_read_plan(output: *mut CReadPlanV1, plan: &ReadPlan) {
    let window = plan.window();
    (*output).executable = u32::from(plan.is_executable());
    (*output).backend = c_backend(plan.backend());
    (*output).output_residency = c_residency(plan.output_residency());
    (*output).storage_layout = block_layout(plan.storage_layout());
    (*output).compression = compression(plan.compression());
    (*output).io_strategy = c_io_strategy(plan.io_strategy());
    (*output).destination_layout = c_layout(plan.destination_layout());
    (*output).destination_layout_detail = c_layout_detail(plan.destination_layout_detail());
    (*output).conversions = c_conversions(plan.conversions());
    (*output).image_index = plan.image_index() as u64;
    (*output).window = CWindow {
        abi_size: std::mem::size_of::<CWindow>() as u32,
        reserved: 0,
        x: window.x(),
        y: window.y(),
        width: window.width(),
        height: window.height(),
    };
    (*output).sample_type = native_sample_type(plan.sample_type());
    if let Some(decoded_bytes) = plan.decoded_bytes() {
        (*output).has_decoded_bytes = 1;
        (*output).decoded_bytes = decoded_bytes as u64;
    }
    if let Some(amplification) = plan.read_amplification() {
        (*output).has_read_amplification = 1;
        (*output).read_amplification = amplification;
    }
    (*output).block_width = plan.block_width() as u64;
    (*output).block_height = plan.block_height() as u64;
    (*output).selected_chunks = plan.selected_chunks() as u64;
    (*output).selected_bytes = plan.selected_bytes();
    (*output).temporary_bytes = plan.temporary_bytes() as u64;
    (*output).cached_selected_chunks = plan.cached_selected_chunks() as u64;
    (*output).chunk_cache_capacity_bytes = plan.chunk_cache_capacity_bytes() as u64;
    (*output).chunk_cache_resident_bytes = plan.chunk_cache_resident_bytes() as u64;
    (*output).chunk_cache_high_water_bytes = plan.chunk_cache_high_water_bytes() as u64;
    (*output).working_memory_high_water_bytes = plan.working_memory_high_water_bytes() as u64;
    (*output).unsupported_reason_bytes = plan
        .unsupported_reason()
        .map_or(0, |reason| (reason.len() + 1) as u64);
}

pub(in crate::ffi) unsafe fn read_batch_plan_ref<'a>(
    plan: *const CReadBatchPlan,
) -> Result<&'a CReadBatchPlan> {
    plan.as_ref()
        .ok_or_else(|| Error::InvalidArgument("read batch plan is null".into()))
}

pub(in crate::ffi) unsafe fn read_batch_cancellation_ref<'a>(
    cancellation: *const CReadBatchCancellation,
) -> Option<&'a ReadCancellation> {
    cancellation.as_ref().map(|value| &value.cancellation)
}

pub(in crate::ffi) unsafe fn c_read_policy(policy: *const CReadPolicyV1) -> Result<ReadPolicy> {
    let policy = policy
        .as_ref()
        .ok_or_else(|| Error::InvalidArgument("read_policy_v1 is null".into()))?;
    validate_versioned_output(policy, "read_policy_v1", |value: &CReadPolicyV1| {
        value.reserved0 == 0 && value.reserved.iter().all(|reserved| *reserved == 0)
    })?;
    if policy.allow_sub_batches > 1 {
        return Err(Error::InvalidArgument(
            "read_policy_v1.allow_sub_batches must be zero or one".into(),
        ));
    }
    let backend = match policy.backend {
        C_READ_BACKEND_AUTO => IoBackendPolicy::Auto,
        C_READ_BACKEND_NATIVE_TIFF => IoBackendPolicy::NativeTiff,
        value => {
            return Err(Error::Unsupported(format!(
                "read backend policy code {value}"
            )))
        }
    };
    ReadPolicy::with_max_workers(
        backend,
        usize::try_from(policy.memory_budget_bytes)
            .map_err(|_| Error::InvalidArgument("read-many memory budget exceeds size_t".into()))?,
        policy.allow_sub_batches != 0,
        policy.max_workers as usize,
    )
}

pub(in crate::ffi) unsafe fn c_read_request_specs(
    values: *const CReadRequestSpecV1,
    count: usize,
) -> Result<Vec<ReadRequestSpec>> {
    let values = ffi_input_slice(values, count, "read request specifications")?;
    let mut specifications = Vec::new();
    specifications.try_reserve_exact(count).map_err(|_| {
        Error::ResourceLimit("read request specification count is too large".into())
    })?;
    for (index, value) in values.iter().enumerate() {
        validate_versioned_output(
            value,
            &format!("read_request_spec_v1[{index}]"),
            |value: &CReadRequestSpecV1| value.reserved.iter().all(|reserved| *reserved == 0),
        )?;
        if value.destination_residency != C_RESIDENCY_HOST {
            return Err(Error::Unsupported(format!(
                "read_request_spec_v1[{index}] requires host residency in ABI v1"
            )));
        }
        let destination = ReadDestinationSpec::new(
            usize::try_from(value.destination_width).map_err(|_| {
                Error::InvalidArgument(format!(
                    "read_request_spec_v1[{index}].destination_width exceeds size_t"
                ))
            })?,
            usize::try_from(value.destination_height).map_err(|_| {
                Error::InvalidArgument(format!(
                    "read_request_spec_v1[{index}].destination_height exceeds size_t"
                ))
            })?,
            usize::try_from(value.destination_bands).map_err(|_| {
                Error::InvalidArgument(format!(
                    "read_request_spec_v1[{index}].destination_bands exceeds size_t"
                ))
            })?,
            c_native_sample_type(value.destination_sample_type)?,
            usize::try_from(value.destination_row_stride_bytes).map_err(|_| {
                Error::InvalidArgument(format!(
                    "read_request_spec_v1[{index}].destination_row_stride_bytes exceeds size_t"
                ))
            })?,
            usize::try_from(value.destination_pixel_stride_bytes).map_err(|_| {
                Error::InvalidArgument(format!(
                    "read_request_spec_v1[{index}].destination_pixel_stride_bytes exceeds size_t"
                ))
            })?,
            usize::try_from(value.destination_band_stride_bytes).map_err(|_| {
                Error::InvalidArgument(format!(
                    "read_request_spec_v1[{index}].destination_band_stride_bytes exceeds size_t"
                ))
            })?,
            usize::try_from(value.minimum_extent_bytes).map_err(|_| {
                Error::InvalidArgument(format!(
                    "read_request_spec_v1[{index}].minimum_extent_bytes exceeds size_t"
                ))
            })?,
        )?;
        specifications.push(ReadRequestSpec::new(
            value.request_id,
            checked_image_index(value.image_index)?,
            c_window_value(
                &value.window,
                &format!("read_request_spec_v1[{index}].window"),
            )?,
            destination,
        ));
    }
    Ok(specifications)
}

pub(in crate::ffi) unsafe fn fill_read_batch_plan_info(
    output: *mut CReadBatchPlanInfoV1,
    plan: &ReadBatchPlan,
) {
    let policy = plan.policy();
    let memory = plan.memory_info();
    (*output).plan_id = plan.plan_id();
    (*output).request_count = plan.request_count() as u64;
    (*output).backend_policy = c_backend_policy(policy.backend());
    (*output).planned_backend = c_backend(plan.backend());
    (*output).planned_io_strategy = c_io_strategy(plan.io_strategy());
    (*output).allow_sub_batches = u32::from(policy.allow_sub_batches());
    (*output).max_workers = policy.max_workers() as u32;
    (*output).worker_count = plan.worker_count() as u32;
    (*output).memory_budget_bytes = policy.memory_budget_bytes() as u64;
    (*output).payload_arena_required_bytes = memory.payload_arena_required_bytes() as u64;
    (*output).payload_arena_alignment_bytes = memory.payload_arena_alignment_bytes() as u64;
    (*output).peak_encoded_staging_bytes = memory.peak_encoded_staging_bytes() as u64;
    (*output).peak_endian_conversion_scratch_bytes =
        memory.peak_endian_conversion_scratch_bytes() as u64;
    (*output).schedule_bytes = memory.schedule_bytes() as u64;
    (*output).workspace_io_scratch_bytes = memory.workspace_io_scratch_bytes() as u64;
    (*output).worker_stack_count = memory.worker_stack_count() as u64;
    (*output).worker_stack_bytes = memory.worker_stack_bytes() as u64;
    (*output).worker_queue_requested_bytes = memory.worker_queue_requested_bytes() as u64;
    (*output).worker_queue_capacity = plan.worker_queue_capacity() as u64;
    (*output).total_retained_host_requested_bytes =
        memory.total_retained_host_requested_bytes() as u64;
    (*output).retained_allocation_count = memory.retained_allocation_count() as u64;
    (*output).retained_heap_memory_resource =
        c_read_batch_memory_resource(memory.retained_heap_memory_resource());
    (*output).worker_stack_memory_resource =
        c_read_batch_memory_resource(memory.worker_stack_memory_resource());
    (*output).requested_byte_accounting_is_exact =
        u32::from(memory.requested_byte_accounting_is_exact());
    (*output).allocator_bytes_are_exact = u32::from(memory.allocator_bytes_are_exact());
    (*output).allocator_bytes_are_measured = u32::from(memory.allocator_bytes_are_measured());
    (*output).chunk_cache_capacity_bytes = memory.chunk_cache_capacity_bytes() as u64;
    (*output).chunk_cache_resident_bytes = memory.chunk_cache_resident_bytes() as u64;
    (*output).chunk_cache_high_water_bytes = memory.chunk_cache_high_water_bytes() as u64;
    (*output).device_bytes = memory.device_bytes() as u64;
    (*output).pinned_host_bytes = memory.pinned_host_bytes() as u64;
    (*output).host_to_device_transfer_bytes = memory.host_to_device_transfer_bytes() as u64;
    (*output).device_to_host_transfer_bytes = memory.device_to_host_transfer_bytes() as u64;
    (*output).codec_scratch_bytes = memory.codec_scratch_bytes() as u64;
    (*output).planned_subbatch_count = plan.subbatch_count() as u64;
    (*output).unique_blocks = plan.unique_blocks() as u64;
    (*output).duplicate_blocks = plan.duplicate_blocks() as u64;
    (*output).requested_bytes = plan.requested_bytes() as u64;
    (*output).stored_bytes = plan.stored_bytes();
    (*output).decoded_bytes = plan.decoded_bytes() as u64;
    (*output).output_bytes = plan.output_bytes() as u64;
    (*output).conversion_bytes = plan.conversion_bytes() as u64;
    (*output).minimum_required_bytes = plan.minimum_required_bytes() as u64;
    (*output).peak_planned_live_bytes = plan.peak_planned_live_bytes() as u64;
    if let Some(amplification) = plan.read_amplification() {
        (*output).has_read_amplification = 1;
        (*output).read_amplification = amplification;
    }
}

pub(in crate::ffi) unsafe fn fill_read_result(output: *mut CReadResultV1, result: &ReadResult) {
    (*output).request_id = result.request_id();
    (*output).status = c_read_status(result.status());
    (*output).actual_backend = c_backend(result.backend());
    (*output).actual_io_strategy = c_io_strategy(result.io_strategy());
    (*output).selected_blocks = result.selected_blocks() as u64;
    (*output).requested_bytes = result.requested_bytes() as u64;
    (*output).stored_bytes = result.stored_bytes();
    (*output).decoded_bytes = result.decoded_bytes() as u64;
    (*output).output_bytes = result.output_bytes() as u64;
    (*output).conversion_bytes = result.conversion_bytes() as u64;
}

pub(in crate::ffi) unsafe fn fill_read_batch_receipt(
    output: *mut CReadBatchReceiptV1,
    receipt: &crate::io::ReadBatchReceipt,
) {
    (*output).plan_id = receipt.plan_id();
    (*output).completion = c_read_batch_completion(receipt.completion());
    (*output).actual_backend = c_backend(receipt.backend());
    (*output).actual_io_strategy = c_io_strategy(receipt.io_strategy());
    (*output).worker_count = receipt.worker_count() as u32;
    (*output).request_count = receipt.request_count() as u64;
    (*output).completed_requests = receipt.completed_requests() as u64;
    (*output).completed_prefix = receipt.completed_prefix_count() as u64;
    (*output).cancelled_requests = receipt.cancelled_requests() as u64;
    (*output).failed_requests = receipt.failed_requests() as u64;
    (*output).system_calls = receipt.system_calls();
    (*output).storage_read_time_ns = receipt.storage_read_time_ns();
    (*output).decode_endian_predictor_time_ns = receipt.decode_endian_predictor_time_ns();
    (*output).scatter_conversion_time_ns = receipt.scatter_conversion_time_ns();
    (*output).unique_blocks = receipt.unique_blocks() as u64;
    (*output).duplicate_blocks = receipt.duplicate_blocks() as u64;
    (*output).requested_bytes = receipt.requested_bytes() as u64;
    (*output).stored_bytes = receipt.stored_bytes();
    (*output).decoded_bytes = receipt.decoded_bytes() as u64;
    (*output).output_bytes = receipt.output_bytes() as u64;
    (*output).conversion_bytes = receipt.conversion_bytes() as u64;
    (*output).cache_hits = receipt.cache_hits() as u64;
    (*output).subbatch_count = receipt.subbatch_count() as u64;
    (*output).peak_planned_live_bytes = receipt.peak_planned_live_bytes() as u64;
    (*output).active_payload_high_water_bytes = receipt.active_payload_high_water_bytes() as u64;
    (*output).transient_host_high_water_bytes = receipt.transient_host_high_water_bytes() as u64;
    (*output).retained_plan_requested_bytes = receipt.retained_plan_requested_bytes() as u64;
    (*output).execution_allocation_count = receipt.execution_allocation_count() as u64;
    (*output).execution_allocation_bytes = receipt.execution_allocation_bytes() as u64;
    (*output).physical_storage_range_count = receipt.physical_storage_range_count() as u64;
    (*output).device_bytes = receipt.device_bytes() as u64;
    (*output).pinned_host_bytes = receipt.pinned_host_bytes() as u64;
    (*output).host_to_device_transfer_bytes = receipt.host_to_device_transfer_bytes() as u64;
    (*output).device_to_host_transfer_bytes = receipt.device_to_host_transfer_bytes() as u64;
    (*output).codec_scratch_bytes = receipt.codec_scratch_bytes() as u64;
    if let Some(amplification) = receipt.read_amplification() {
        (*output).has_read_amplification = 1;
        (*output).read_amplification = amplification;
    }
}

pub(in crate::ffi) struct CReadManyPreflight<'a> {
    pub(super) storage: CReadManyStorage<'a>,
    pub(super) allocation_count: usize,
    pub(super) allocation_requested_bytes: usize,
    pub(super) transient_high_water_bytes: usize,
    pub(super) execution_live_requested_bytes: usize,
}

/* One allocation keeps the two variable-sized typed regions disjoint and
 * correctly aligned. Only initialized Rust values are dropped. The request
 * region carries the caller-buffer lifetime without extending it or storing
 * it in a reusable plan. */
pub(in crate::ffi) struct CReadManyStorage<'a> {
    pub(in crate::ffi) allocation: Option<(std::ptr::NonNull<u8>, std::alloc::Layout)>,
    rust_requests_offset: usize,
    rust_results_offset: usize,
    pub(super) count: usize,
    initialized_request_count: usize,
    initialized_result_count: usize,
    _lifetime: std::marker::PhantomData<ReadRequest<'a>>,
}

impl<'a> CReadManyStorage<'a> {
    pub(in crate::ffi) fn layout(count: usize) -> Result<(std::alloc::Layout, usize, usize)> {
        let rust_requests = std::alloc::Layout::array::<ReadRequest<'a>>(count)
            .map_err(|_| Error::ResourceLimit(String::new()))?;
        let rust_results = std::alloc::Layout::array::<ReadResult>(count)
            .map_err(|_| Error::ResourceLimit(String::new()))?;
        let (layout, rust_results_offset) = rust_requests
            .extend(rust_results)
            .map_err(|_| Error::ResourceLimit(String::new()))?;
        Ok((layout.pad_to_align(), 0, rust_results_offset))
    }

    pub(in crate::ffi) fn try_new(count: usize) -> Result<Self> {
        let (layout, rust_requests_offset, rust_results_offset) = Self::layout(count)?;
        let allocation = if layout.size() == 0 {
            None
        } else {
            #[cfg(test)]
            if FAIL_NEXT_PHASE2_EXECUTION_ALLOCATION.with(|flag| flag.replace(false)) {
                return Err(Error::ResourceLimit(String::new()));
            }
            let pointer = unsafe { std::alloc::alloc(layout) };
            let pointer = std::ptr::NonNull::new(pointer)
                .ok_or_else(|| Error::ResourceLimit(String::new()))?;
            Some((pointer, layout))
        };
        Ok(Self {
            allocation,
            rust_requests_offset,
            rust_results_offset,
            count,
            initialized_request_count: 0,
            initialized_result_count: 0,
            _lifetime: std::marker::PhantomData,
        })
    }

    pub(in crate::ffi) fn rust_requests_pointer(&self) -> *mut ReadRequest<'a> {
        match self.allocation {
            Some((pointer, _)) => unsafe { pointer.as_ptr().add(self.rust_requests_offset).cast() },
            None => std::ptr::NonNull::<ReadRequest<'a>>::dangling().as_ptr(),
        }
    }

    pub(in crate::ffi) fn rust_results_pointer(&self) -> *mut ReadResult {
        match self.allocation {
            Some((pointer, _)) => unsafe { pointer.as_ptr().add(self.rust_results_offset).cast() },
            None => std::ptr::NonNull::<ReadResult>::dangling().as_ptr(),
        }
    }

    unsafe fn push_request(&mut self, value: ReadRequest<'a>) {
        debug_assert!(self.initialized_request_count < self.count);
        ptr::write(
            self.rust_requests_pointer()
                .add(self.initialized_request_count),
            value,
        );
        self.initialized_request_count += 1;
    }

    unsafe fn initialize_results(&mut self) {
        while self.initialized_result_count < self.count {
            ptr::write(
                self.rust_results_pointer()
                    .add(self.initialized_result_count),
                ReadResult::default(),
            );
            self.initialized_result_count += 1;
        }
    }

    pub(super) unsafe fn execution_slices(
        &mut self,
    ) -> (&mut [ReadRequest<'a>], &mut [ReadResult]) {
        debug_assert_eq!(self.initialized_request_count, self.count);
        debug_assert_eq!(self.initialized_result_count, self.count);
        (
            slice::from_raw_parts_mut(self.rust_requests_pointer(), self.count),
            slice::from_raw_parts_mut(self.rust_results_pointer(), self.count),
        )
    }

    pub(super) unsafe fn results(&self) -> &[ReadResult] {
        debug_assert_eq!(self.initialized_result_count, self.count);
        slice::from_raw_parts(self.rust_results_pointer(), self.count)
    }
}

impl Drop for CReadManyStorage<'_> {
    fn drop(&mut self) {
        unsafe {
            for index in 0..self.initialized_request_count {
                ptr::drop_in_place(self.rust_requests_pointer().add(index));
            }
            for index in 0..self.initialized_result_count {
                ptr::drop_in_place(self.rust_results_pointer().add(index));
            }
            if let Some((pointer, layout)) = self.allocation {
                std::alloc::dealloc(pointer.as_ptr(), layout);
                #[cfg(test)]
                PHASE2_EXECUTION_STORAGE_DROPS.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
            }
        }
    }
}

pub(in crate::ffi) fn c_read_many_marshalling_accounting(
    count: usize,
) -> Result<(usize, usize, usize)> {
    let requested_bytes = CReadManyStorage::layout(count)?.0.size();
    Ok((
        usize::from(requested_bytes != 0),
        requested_bytes,
        requested_bytes,
    ))
}

pub(in crate::ffi) struct CReadManyPreflightFailure {
    pub(super) error: Error,
    pub(super) error_output_safe: bool,
    pub(super) initialize_receipt: bool,
    pub(super) initialize_results: bool,
    pub(super) result_count: usize,
}

impl CReadManyPreflightFailure {
    const fn new(error: Error, error_output_safe: bool) -> Self {
        Self {
            error,
            error_output_safe,
            initialize_receipt: false,
            initialize_results: false,
            result_count: 0,
        }
    }

    const fn after_receipt(error: Error, error_output_safe: bool, result_count: usize) -> Self {
        Self {
            error,
            error_output_safe,
            initialize_receipt: true,
            initialize_results: false,
            result_count,
        }
    }

    const fn after_results(error: Error, error_output_safe: bool, result_count: usize) -> Self {
        Self {
            error,
            error_output_safe,
            initialize_receipt: true,
            initialize_results: true,
            result_count,
        }
    }
}

pub(in crate::ffi) fn staged_ffi_byte_span<T>(
    pointer: *const T,
    count: usize,
    name: &str,
) -> Result<(Option<FfiByteSpan>, Option<Error>)> {
    match ffi_byte_span(pointer, count, name) {
        Ok(span) => Ok((span, None)),
        Err(error) if pointer.is_null() => Ok((None, Some(error))),
        Err(error) => Err(error),
    }
}

#[allow(clippy::too_many_arguments)]
pub(in crate::ffi) unsafe fn preflight_c_read_many<'a>(
    dataset: *const NativeRasterSource,
    plan: *const CReadBatchPlan,
    requests: *const CReadRequestV1,
    request_count: u64,
    results: *mut CReadResultV1,
    result_capacity: u64,
    cancellation: *const CReadBatchCancellation,
    receipt: *mut CReadBatchReceiptV1,
    error: *mut CError,
) -> std::result::Result<CReadManyPreflight<'a>, CReadManyPreflightFailure> {
    let count = checked_ffi_count::<CReadRequestV1>(request_count, "read request count")
        .map_err(|error| CReadManyPreflightFailure::new(error, false))?;
    let (allocation_count, allocation_requested_bytes, execution_live_requested_bytes) =
        c_read_many_marshalling_accounting(count)
            .map_err(|error| CReadManyPreflightFailure::new(error, false))?;
    checked_ffi_count::<CReadResultV1>(request_count, "read result count")
        .map_err(|error| CReadManyPreflightFailure::new(error, false))?;
    let capacity = usize::try_from(result_capacity).map_err(|_| {
        CReadManyPreflightFailure::new(
            Error::InvalidArgument("read result capacity exceeds size_t".into()),
            false,
        )
    })?;

    let error_span = ffi_byte_span(error, usize::from(!error.is_null()), "error")
        .map_err(|error| CReadManyPreflightFailure::new(error, false))?;

    let (request_span, request_pointer_error) =
        staged_ffi_byte_span(requests, count, "read requests")
            .map_err(|error| CReadManyPreflightFailure::new(error, false))?;
    let (result_span, result_pointer_error) = staged_ffi_byte_span(results, count, "read results")
        .map_err(|error| CReadManyPreflightFailure::new(error, false))?;
    let (receipt_span, receipt_pointer_error) =
        staged_ffi_byte_span(receipt, 1, "read batch receipt")
            .map_err(|error| CReadManyPreflightFailure::new(error, false))?;
    let (dataset_span, dataset_pointer_error) = staged_ffi_byte_span(dataset, 1, "dataset handle")
        .map_err(|error| CReadManyPreflightFailure::new(error, false))?;
    let (plan_span, plan_pointer_error) =
        staged_ffi_byte_span(plan, 1, "read batch plan handle")
            .map_err(|error| CReadManyPreflightFailure::new(error, false))?;
    let cancellation_span = if cancellation.is_null() {
        None
    } else {
        ffi_byte_span(cancellation, 1, "read batch cancellation handle")
            .map_err(|error| CReadManyPreflightFailure::new(error, false))?
    };

    let fixed_spans = [
        (request_span, "read requests"),
        (result_span, "read results"),
        (receipt_span, "read batch receipt"),
        (dataset_span, "dataset handle"),
        (plan_span, "read batch plan handle"),
        (cancellation_span, "read batch cancellation handle"),
        (error_span, "error"),
    ];

    let mut fixed_overlap = None;
    let mut error_output_safe = true;
    for left in 0..fixed_spans.len() {
        for right in left + 1..fixed_spans.len() {
            let (Some(left_span), left_name) = fixed_spans[left] else {
                continue;
            };
            let (Some(right_span), right_name) = fixed_spans[right] else {
                continue;
            };
            if left_span.overlaps(right_span) {
                if left_name == "error" || right_name == "error" {
                    error_output_safe = false;
                }
                fixed_overlap.get_or_insert_with(|| {
                    Error::Buffer(format!(
                        "read-many control regions {} and {} overlap",
                        left_name, right_name
                    ))
                });
            }
        }
    }
    if let Some(error) = fixed_overlap {
        return Err(CReadManyPreflightFailure::new(error, error_output_safe));
    }

    let mut storage = CReadManyStorage::try_new(count)
        .map_err(|error| CReadManyPreflightFailure::new(error, false))?;

    let requests_available = request_pointer_error.is_none();
    let mut request_error = request_pointer_error;
    for index in 0..count {
        if !requests_available {
            break;
        }
        let request = ptr::read(requests.add(index));
        if let Err(error) = validate_versioned_output(
            &request,
            "read_request_v1 element",
            |value: &CReadRequestV1| value.reserved.iter().all(|reserved| *reserved == 0),
        ) {
            if request_error.is_none() {
                request_error = Some(error);
            }
        }
        if let Err(error) = c_window_value(&request.window, "read_request_v1 element.window") {
            if request_error.is_none() {
                request_error = Some(error);
            }
        }
        let required_extent = match native_raster_mut(&request.destination)
            .and_then(|destination| ReadDestinationSpec::from_native(&destination))
        {
            Ok(destination) => Some(destination.required_extent_bytes()),
            Err(error) => {
                if request_error.is_none() {
                    request_error = Some(error);
                }
                None
            }
        };
        let start = request.destination.data as usize;
        let protected_extent = required_extent.unwrap_or(request.destination.extent_bytes);
        if start == 0 || protected_extent == 0 {
            continue;
        }
        if protected_extent > isize::MAX as usize {
            return Err(CReadManyPreflightFailure::new(
                Error::Buffer(format!(
                    "read_request_v1[{index}] destination extent exceeds the maximum C object size"
                )),
                false,
            ));
        }
        let end = start.checked_add(protected_extent).ok_or_else(|| {
            CReadManyPreflightFailure::new(
                Error::Buffer(format!(
                    "read_request_v1[{index}] destination address range overflows"
                )),
                false,
            )
        })?;
        let destination_span = FfiByteSpan { start, end };
        let mut control_overlap = None;
        let mut error_output_safe = true;
        for (control_span, name) in fixed_spans {
            let Some(control_span) = control_span else {
                continue;
            };
            if destination_span.overlaps(control_span) {
                if name == "error" {
                    error_output_safe = false;
                }
                control_overlap.get_or_insert_with(|| {
                    Error::Buffer(format!(
                        "read_request_v1[{index}] destination overlaps {name}"
                    ))
                });
            }
        }
        if let Some(error) = control_overlap {
            return Err(CReadManyPreflightFailure::new(error, error_output_safe));
        }
    }
    let error_output_safe = true;
    if let Some(error) = receipt_pointer_error {
        return Err(CReadManyPreflightFailure::new(error, error_output_safe));
    }
    abi(
        ptr::read(receipt.cast::<u32>()),
        std::mem::size_of::<CReadBatchReceiptV1>(),
        "read_batch_receipt_v1",
    )
    .map_err(|error| CReadManyPreflightFailure::new(error, error_output_safe))?;
    validate_versioned_output(
        receipt,
        "read_batch_receipt_v1",
        |value: &CReadBatchReceiptV1| {
            value.reserved1 == 0 && value.reserved.iter().all(|reserved| *reserved == 0)
        },
    )
    .map_err(|error| CReadManyPreflightFailure::after_receipt(error, error_output_safe, count))?;
    if capacity < count {
        return Err(CReadManyPreflightFailure::after_receipt(
            Error::Buffer(format!(
                "read result array needs {count} elements but capacity is {capacity}"
            )),
            error_output_safe,
            count,
        ));
    }
    if let Some(error) = result_pointer_error {
        return Err(CReadManyPreflightFailure::after_receipt(
            error,
            error_output_safe,
            count,
        ));
    }
    for index in 0..count {
        validate_versioned_output(
            results.add(index),
            "read_result_v1 element",
            |value: &CReadResultV1| {
                value.reserved0 == 0 && value.reserved.iter().all(|reserved| *reserved == 0)
            },
        )
        .map_err(|error| {
            CReadManyPreflightFailure::after_receipt(error, error_output_safe, count)
        })?;
    }
    if let Some(error) = request_error {
        return Err(CReadManyPreflightFailure::after_results(
            error,
            error_output_safe,
            count,
        ));
    }
    if let Some(error) = dataset_pointer_error {
        return Err(CReadManyPreflightFailure::after_results(
            error,
            error_output_safe,
            count,
        ));
    }
    if let Some(error) = plan_pointer_error {
        return Err(CReadManyPreflightFailure::after_results(
            error,
            error_output_safe,
            count,
        ));
    }

    for index in 0..count {
        let request = ptr::read(requests.add(index));
        let required_extent = native_raster_mut(&request.destination)
            .and_then(|destination| ReadDestinationSpec::from_native(&destination))
            .map_err(|error| {
                CReadManyPreflightFailure::after_results(error, error_output_safe, count)
            })?
            .required_extent_bytes();
        storage.push_request(ReadRequest::new(
            request.request_id,
            checked_image_index(request.image_index).map_err(|error| {
                CReadManyPreflightFailure::after_results(error, error_output_safe, count)
            })?,
            c_window_value(&request.window, "read_request_v1 element.window").map_err(|error| {
                CReadManyPreflightFailure::after_results(error, error_output_safe, count)
            })?,
            /* NativeRasterMut's safety contract exclusively borrows its
             * complete declared extent. C allocation extents may overlap
             * even when their exact addressed spans do not, so execution
             * views borrow only the preflighted required extent. */
            native_raster_mut_with_extent(&request.destination, required_extent).map_err(
                |error| CReadManyPreflightFailure::after_results(error, error_output_safe, count),
            )?,
        ));
        #[cfg(test)]
        if PANIC_NEXT_PHASE2_EXECUTION_AFTER_REQUEST.with(|flag| flag.replace(false)) {
            panic!("injected read-many preflight panic after request initialization");
        }
    }
    storage.initialize_results();

    Ok(CReadManyPreflight {
        storage,
        allocation_count,
        allocation_requested_bytes,
        transient_high_water_bytes: allocation_requested_bytes,
        execution_live_requested_bytes,
    })
}
