// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NvTiffAllocatorResourceReceipt {
    pub(crate) name: &'static str,
    pub(crate) hard_capacity_bytes: u64,
    pub(crate) configured_pool_max_size_bytes: u64,
    pub(crate) record_capacity: u64,
    pub(crate) allocation_calls: u64,
    pub(crate) successful_allocations: u64,
    pub(crate) free_calls: u64,
    pub(crate) successful_frees: u64,
    pub(crate) requested_bytes: u64,
    pub(crate) freed_bytes: u64,
    pub(crate) current_bytes: u64,
    pub(crate) peak_bytes: u64,
    pub(crate) largest_request_bytes: u64,
    pub(crate) allocation_failures: u64,
    pub(crate) free_failures: u64,
    pub(crate) tracker_failures: u64,
    pub(crate) invalid_free_count: u64,
    pub(crate) pending_frees: u64,
    pub(crate) epoch_start_bytes: u64,
    pub(crate) epoch_allocation_calls: u64,
    pub(crate) epoch_free_calls: u64,
    pub(crate) epoch_requested_bytes: u64,
    pub(crate) epoch_peak_bytes: u64,
    pub(crate) epoch_failures: u64,
    pub(crate) epoch_tracker_failures: u64,
    pub(crate) pool_reserved_current: u64,
    pub(crate) pool_reserved_high: u64,
    pub(crate) pool_used_current: u64,
    pub(crate) pool_used_high: u64,
    pub(crate) pool_attribute_failures: u64,
    pub(crate) pool_max_size_enabled: bool,
    pub(crate) pool_max_size_exact_bytes: bool,
    pub(crate) location: &'static str,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NvTiffAllocatorReceipt {
    pub(crate) name: &'static str,
    pub(crate) context: u64,
    pub(crate) device_ordinal: u64,
    pub(crate) stream: u64,
    pub(crate) execution_generation: u64,
    pub(crate) active_generation_at_snapshot: u64,
    pub(crate) completion_snapshot: bool,
    pub(crate) device: NvTiffAllocatorResourceReceipt,
    pub(crate) pinned: NvTiffAllocatorResourceReceipt,
    pub(crate) prepared_create_retained_device_bytes: u64,
    pub(crate) prepared_create_retained_pinned_bytes: u64,
    pub(crate) execution_start_retained_device_bytes: u64,
    pub(crate) execution_start_retained_pinned_bytes: u64,
    pub(crate) execution_transient_device_peak_bytes: u64,
    pub(crate) execution_transient_pinned_peak_bytes: u64,
    pub(crate) completion_retained_device_bytes: Option<u64>,
    pub(crate) completion_retained_pinned_bytes: Option<u64>,
    pub(crate) allocator_bypass_count: Option<u64>,
    pub(crate) unknown_foreign_device_bytes: Option<u64>,
    pub(crate) unknown_foreign_pinned_bytes: Option<u64>,
}

impl NvTiffAllocatorResourceReceipt {
    fn from_native(name: &'static str, value: NativeAllocatorResourceStats) -> Self {
        Self {
            name,
            hard_capacity_bytes: value.hard_capacity_bytes,
            configured_pool_max_size_bytes: value.configured_pool_max_size_bytes,
            record_capacity: value.record_capacity,
            allocation_calls: value.allocation_calls,
            successful_allocations: value.successful_allocations,
            free_calls: value.free_calls,
            successful_frees: value.successful_frees,
            requested_bytes: value.requested_bytes,
            freed_bytes: value.freed_bytes,
            current_bytes: value.current_bytes,
            peak_bytes: value.peak_bytes,
            largest_request_bytes: value.largest_request_bytes,
            allocation_failures: value.allocation_failures,
            free_failures: value.free_failures,
            tracker_failures: value.tracker_failures,
            invalid_free_count: value.invalid_free_count,
            pending_frees: value.pending_frees,
            epoch_start_bytes: value.epoch_start_bytes,
            epoch_allocation_calls: value.epoch_allocation_calls,
            epoch_free_calls: value.epoch_free_calls,
            epoch_requested_bytes: value.epoch_requested_bytes,
            epoch_peak_bytes: value.epoch_peak_bytes,
            epoch_failures: value.epoch_failures,
            epoch_tracker_failures: value.epoch_tracker_failures,
            pool_reserved_current: value.pool_reserved_current,
            pool_reserved_high: value.pool_reserved_high,
            pool_used_current: value.pool_used_current,
            pool_used_high: value.pool_used_high,
            pool_attribute_failures: value.pool_attribute_failures,
            pool_max_size_enabled: value.pool_max_size_enabled != 0,
            pool_max_size_exact_bytes: value.pool_max_size_exact_bytes != 0,
            location: if value.location_kind == 2 {
                "cuda-host-location"
            } else {
                "cuda-device-location"
            },
        }
    }

    pub const fn name(self) -> &'static str {
        self.name
    }

    pub const fn hard_capacity_bytes(self) -> u64 {
        self.hard_capacity_bytes
    }

    pub const fn allocation_calls(self) -> u64 {
        self.allocation_calls
    }

    pub const fn successful_allocations(self) -> u64 {
        self.successful_allocations
    }

    pub const fn free_calls(self) -> u64 {
        self.free_calls
    }

    pub const fn current_bytes(self) -> u64 {
        self.current_bytes
    }

    pub const fn peak_bytes(self) -> u64 {
        self.peak_bytes
    }

    pub const fn largest_request_bytes(self) -> u64 {
        self.largest_request_bytes
    }

    pub const fn allocation_failures(self) -> u64 {
        self.allocation_failures
    }

    pub const fn tracker_failures(self) -> u64 {
        self.tracker_failures
    }

    pub const fn pending_frees(self) -> u64 {
        self.pending_frees
    }

    pub const fn pool_reserved_current(self) -> u64 {
        self.pool_reserved_current
    }

    pub const fn pool_reserved_high(self) -> u64 {
        self.pool_reserved_high
    }

    pub const fn pool_used_current(self) -> u64 {
        self.pool_used_current
    }

    pub const fn pool_used_high(self) -> u64 {
        self.pool_used_high
    }

    pub const fn pool_max_size_exact_bytes(self) -> bool {
        self.pool_max_size_exact_bytes
    }

    pub const fn location(self) -> &'static str {
        self.location
    }

    pub fn explain_json(self) -> String {
        format!(
            concat!(
                "{{\"name\":\"{}\",\"location\":\"{}\",",
                "\"hard_capacity_bytes\":{},\"configured_pool_max_size_bytes\":{},",
                "\"record_capacity\":{},\"allocation_calls\":{},",
                "\"successful_allocations\":{},\"free_calls\":{},",
                "\"successful_frees\":{},\"requested_bytes\":{},",
                "\"freed_bytes\":{},\"current_bytes\":{},\"peak_bytes\":{},",
                "\"largest_request_bytes\":{},\"allocation_failures\":{},",
                "\"free_failures\":{},\"tracker_failures\":{},",
                "\"invalid_free_count\":{},\"pending_frees\":{},",
                "\"epoch_start_bytes\":{},\"epoch_allocation_calls\":{},",
                "\"epoch_free_calls\":{},\"epoch_requested_bytes\":{},",
                "\"epoch_peak_bytes\":{},\"epoch_failures\":{},",
                "\"epoch_tracker_failures\":{},\"pool_reserved_current\":{},",
                "\"pool_reserved_high\":{},\"pool_used_current\":{},",
                "\"pool_used_high\":{},\"pool_attribute_failures\":{},",
                "\"pool_max_size_enabled\":{},\"pool_max_size_exact_bytes\":{}}}"
            ),
            self.name,
            self.location,
            self.hard_capacity_bytes,
            self.configured_pool_max_size_bytes,
            self.record_capacity,
            self.allocation_calls,
            self.successful_allocations,
            self.free_calls,
            self.successful_frees,
            self.requested_bytes,
            self.freed_bytes,
            self.current_bytes,
            self.peak_bytes,
            self.largest_request_bytes,
            self.allocation_failures,
            self.free_failures,
            self.tracker_failures,
            self.invalid_free_count,
            self.pending_frees,
            self.epoch_start_bytes,
            self.epoch_allocation_calls,
            self.epoch_free_calls,
            self.epoch_requested_bytes,
            self.epoch_peak_bytes,
            self.epoch_failures,
            self.epoch_tracker_failures,
            self.pool_reserved_current,
            self.pool_reserved_high,
            self.pool_used_current,
            self.pool_used_high,
            self.pool_attribute_failures,
            self.pool_max_size_enabled,
            self.pool_max_size_exact_bytes,
        )
    }
}

impl NvTiffAllocatorReceipt {
    fn from_snapshots(prepared: NativeAllocatorStats, current: NativeAllocatorStats) -> Self {
        let device =
            NvTiffAllocatorResourceReceipt::from_native("cuda-private-device-pool", current.device);
        let pinned = NvTiffAllocatorResourceReceipt::from_native(
            "cuda-private-host-location-pool",
            current.pinned,
        );
        Self {
            name: "nvtiff-custom-hard-capped",
            context: current.context,
            device_ordinal: current.device_ordinal,
            stream: current.stream,
            execution_generation: current.generation,
            active_generation_at_snapshot: current.active_generation,
            completion_snapshot: current.completion_snapshot != 0,
            device,
            pinned,
            prepared_create_retained_device_bytes: prepared.device.current_bytes,
            prepared_create_retained_pinned_bytes: prepared.pinned.current_bytes,
            execution_start_retained_device_bytes: current.device.epoch_start_bytes,
            execution_start_retained_pinned_bytes: current.pinned.epoch_start_bytes,
            execution_transient_device_peak_bytes: current
                .device
                .epoch_peak_bytes
                .saturating_sub(current.device.epoch_start_bytes),
            execution_transient_pinned_peak_bytes: current
                .pinned
                .epoch_peak_bytes
                .saturating_sub(current.pinned.epoch_start_bytes),
            completion_retained_device_bytes: None,
            completion_retained_pinned_bytes: None,
            // nvTIFF exposes callbacks but no API enumerating all internal or
            // foreign allocations. Isolated cudaMemGetInfo/Nsight evidence is
            // reported by qualification; absence cannot be asserted here.
            allocator_bypass_count: None,
            unknown_foreign_device_bytes: None,
            unknown_foreign_pinned_bytes: None,
        }
    }

    fn update_completion(&mut self, current: NativeAllocatorStats) {
        self.device =
            NvTiffAllocatorResourceReceipt::from_native("cuda-private-device-pool", current.device);
        self.pinned = NvTiffAllocatorResourceReceipt::from_native(
            "cuda-private-host-location-pool",
            current.pinned,
        );
        self.execution_transient_device_peak_bytes = current
            .device
            .epoch_peak_bytes
            .saturating_sub(current.device.epoch_start_bytes);
        self.execution_transient_pinned_peak_bytes = current
            .pinned
            .epoch_peak_bytes
            .saturating_sub(current.pinned.epoch_start_bytes);
        self.completion_retained_device_bytes = Some(current.device.current_bytes);
        self.completion_retained_pinned_bytes = Some(current.pinned.current_bytes);
        self.active_generation_at_snapshot = current.active_generation;
        self.completion_snapshot = current.completion_snapshot != 0;
    }

    pub const fn context(self) -> u64 {
        self.context
    }

    pub const fn device_ordinal(self) -> u64 {
        self.device_ordinal
    }

    /// Actual owned work stream supplied to nvTIFF allocator callbacks.
    pub const fn stream(self) -> u64 {
        self.stream
    }

    pub const fn execution_generation(self) -> u64 {
        self.execution_generation
    }

    pub const fn completion_snapshot(self) -> bool {
        self.completion_snapshot
    }

    pub const fn device(self) -> NvTiffAllocatorResourceReceipt {
        self.device
    }

    pub const fn pinned(self) -> NvTiffAllocatorResourceReceipt {
        self.pinned
    }

    pub const fn prepared_create_retained_device_bytes(self) -> u64 {
        self.prepared_create_retained_device_bytes
    }

    pub const fn prepared_create_retained_pinned_bytes(self) -> u64 {
        self.prepared_create_retained_pinned_bytes
    }

    pub const fn execution_transient_device_peak_bytes(self) -> u64 {
        self.execution_transient_device_peak_bytes
    }

    pub const fn execution_transient_pinned_peak_bytes(self) -> u64 {
        self.execution_transient_pinned_peak_bytes
    }

    pub const fn completion_retained_device_bytes(self) -> Option<u64> {
        self.completion_retained_device_bytes
    }

    pub const fn completion_retained_pinned_bytes(self) -> Option<u64> {
        self.completion_retained_pinned_bytes
    }

    pub const fn allocator_bypass_count(self) -> Option<u64> {
        self.allocator_bypass_count
    }

    pub const fn unknown_foreign_device_bytes(self) -> Option<u64> {
        self.unknown_foreign_device_bytes
    }

    pub const fn unknown_foreign_pinned_bytes(self) -> Option<u64> {
        self.unknown_foreign_pinned_bytes
    }

    pub fn explain_json(self) -> String {
        fn optional(value: Option<u64>) -> String {
            value.map_or_else(|| "null".into(), |value| value.to_string())
        }
        format!(
            concat!(
                "{{\"name\":\"{}\",\"context\":{},\"device_ordinal\":{},",
                "\"stream\":{},\"execution_generation\":{},",
                "\"active_generation_at_snapshot\":{},",
                "\"completion_snapshot\":{},\"device\":{},\"pinned\":{},",
                "\"prepared_create_retained_device_bytes\":{},",
                "\"prepared_create_retained_pinned_bytes\":{},",
                "\"execution_start_retained_device_bytes\":{},",
                "\"execution_start_retained_pinned_bytes\":{},",
                "\"execution_transient_device_peak_bytes\":{},",
                "\"execution_transient_pinned_peak_bytes\":{},",
                "\"completion_retained_device_bytes\":{},",
                "\"completion_retained_pinned_bytes\":{},",
                "\"allocator_bypass_count\":{},",
                "\"unknown_foreign_device_bytes\":{},",
                "\"unknown_foreign_pinned_bytes\":{}}}"
            ),
            self.name,
            self.context,
            self.device_ordinal,
            self.stream,
            self.execution_generation,
            self.active_generation_at_snapshot,
            self.completion_snapshot,
            self.device.explain_json(),
            self.pinned.explain_json(),
            self.prepared_create_retained_device_bytes,
            self.prepared_create_retained_pinned_bytes,
            self.execution_start_retained_device_bytes,
            self.execution_start_retained_pinned_bytes,
            self.execution_transient_device_peak_bytes,
            self.execution_transient_pinned_peak_bytes,
            optional(self.completion_retained_device_bytes),
            optional(self.completion_retained_pinned_bytes),
            optional(self.allocator_bypass_count),
            optional(self.unknown_foreign_device_bytes),
            optional(self.unknown_foreign_pinned_bytes),
        )
    }
}
