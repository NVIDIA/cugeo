// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NvTiffBatchReceipt {
    pub(crate) native_image_index: usize,
    pub(crate) native_ifd_offset: u64,
    pub(crate) native_metadata_authoritative: bool,
    pub(crate) storage: &'static str,
    pub(crate) container_parser: &'static str,
    pub(crate) codec_backend: &'static str,
    pub(crate) output_residency: Residency,
    pub(crate) output_layout_detail: &'static str,
    pub(crate) conversion_bytes: usize,
    pub(crate) fallback: Option<&'static str>,
    pub(crate) context: usize,
    pub(crate) stream: usize,
    pub(crate) support_probe_calls: usize,
    pub(crate) decode_calls: usize,
    pub(crate) subbatch_count: usize,
    pub(crate) decoded_output_bytes: usize,
    pub(crate) addressed_output_bytes: usize,
    pub(crate) caller_output_capacity_bytes: usize,
    pub(crate) caller_output_allocation_calls: usize,
    pub(crate) plan_construction_time_ns: u64,
    pub(crate) backend_prepare_time_ns: u64,
    pub(crate) support_probe_time_ns: Option<u64>,
    pub(crate) device_execution_time_ns: Option<u64>,
    pub(crate) enqueue_to_wait_time_ns: Option<u64>,
    pub(crate) h2d_bytes: Option<u64>,
    pub(crate) d2h_bytes: Option<u64>,
    pub(crate) d2d_bytes: Option<u64>,
    pub(crate) storage_read_bytes: Option<u64>,
    pub(crate) host_submission_time_ns: u64,
    pub(crate) device_complete: bool,
    pub(crate) allocator: NvTiffAllocatorReceipt,
    pub(crate) results: Vec<NvTiffBatchResult>,
}

impl NvTiffBatchReceipt {
    pub const fn native_image_index(&self) -> usize {
        self.native_image_index
    }

    pub const fn native_ifd_offset(&self) -> u64 {
        self.native_ifd_offset
    }

    pub fn request_count(&self) -> usize {
        self.results.len()
    }

    pub const fn output_residency(&self) -> Residency {
        self.output_residency
    }

    pub const fn output_layout_detail(&self) -> &'static str {
        self.output_layout_detail
    }

    pub const fn has_fallback(&self) -> bool {
        self.fallback.is_some()
    }

    pub const fn context(&self) -> usize {
        self.context
    }

    /// Caller stream carrying the producer and completion dependencies.
    pub const fn stream(&self) -> usize {
        self.stream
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

    pub const fn decoded_output_bytes(&self) -> usize {
        self.decoded_output_bytes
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

    /// Host wall time from Rust enqueue entry through validation, upstream
    /// support probe/decode submission, event record, and allocator snapshot.
    pub const fn host_submission_time_ns(&self) -> u64 {
        self.host_submission_time_ns
    }

    pub const fn device_complete(&self) -> bool {
        self.device_complete
    }

    pub const fn conversion_bytes(&self) -> usize {
        self.conversion_bytes
    }

    pub const fn allocator(&self) -> NvTiffAllocatorReceipt {
        self.allocator
    }

    pub fn results(&self) -> &[NvTiffBatchResult] {
        &self.results
    }

    pub fn explain_json(&self) -> String {
        fn optional(value: Option<u64>) -> String {
            value.map_or_else(|| "null".into(), |value| value.to_string())
        }
        let allocator = self.allocator.explain_json();
        let statuses = self
            .results
            .iter()
            .map(|result| {
                let status = match result.status {
                    NvTiffBatchRequestStatus::Submitted => "submitted",
                    NvTiffBatchRequestStatus::Completed => "completed",
                    NvTiffBatchRequestStatus::DecodeFailed => "decode-failed",
                    NvTiffBatchRequestStatus::Pending => "pending",
                    NvTiffBatchRequestStatus::CancelledBeforeSubmit => "cancelled-before-submit",
                    NvTiffBatchRequestStatus::Unsupported => "unsupported",
                    NvTiffBatchRequestStatus::BatchIncompatible => "batch-incompatible",
                    NvTiffBatchRequestStatus::CapacityExhausted => "capacity-exhausted",
                    NvTiffBatchRequestStatus::WouldBlock => "would-block",
                    NvTiffBatchRequestStatus::BackendRejected => "backend-rejected",
                };
                let [x, y, width, height] = result.window.as_array();
                format!(
                    concat!(
                        "{{\"request_id\":{},\"request_index\":{},",
                        "\"source_window\":[{},{},{},{}],\"status\":\"{}\",",
                        "\"output_bytes\":{}}}"
                    ),
                    result.request_id,
                    result.request_index,
                    x,
                    y,
                    width,
                    height,
                    status,
                    result.output_bytes,
                )
            })
            .collect::<Vec<_>>()
            .join(",");
        format!(
            concat!(
                "{{\"schema_version\":1,\"storage\":\"{}\",",
                "\"container_parser\":\"{}\",\"codec_backend\":\"{}\",",
                "\"native_image_index\":{},\"native_ifd_offset\":{},",
                "\"native_metadata_authoritative\":{},",
                "\"output_residency\":\"{}\",\"output_layout_detail\":\"{}\",",
                "\"conversion_bytes\":{},\"fallback\":null,",
                "\"context\":{},\"stream\":{},\"support_probe_calls\":{},",
                "\"decode_calls\":{},\"subbatch_count\":{},",
                "\"logical_output_bytes\":{},\"addressed_output_bytes\":{},",
                "\"caller_output_capacity_bytes\":{},",
                "\"caller_output_allocation_calls\":{},",
                "\"plan_construction_time_ns\":{},\"backend_prepare_time_ns\":{},",
                "\"support_probe_time_ns\":{},\"device_execution_time_ns\":{},",
                "\"enqueue_to_wait_time_ns\":{},",
                "\"h2d_bytes\":{},\"d2h_bytes\":{},\"d2d_bytes\":{},",
                "\"storage_read_bytes\":{},\"host_submission_time_ns\":{},",
                "\"device_complete\":{},\"allocator\":{},\"results\":[{}]}}"
            ),
            self.storage,
            self.container_parser,
            self.codec_backend,
            self.native_image_index,
            self.native_ifd_offset,
            self.native_metadata_authoritative,
            self.output_residency,
            self.output_layout_detail,
            self.conversion_bytes,
            self.context,
            self.stream,
            self.support_probe_calls,
            self.decode_calls,
            self.subbatch_count,
            self.decoded_output_bytes,
            self.addressed_output_bytes,
            self.caller_output_capacity_bytes,
            self.caller_output_allocation_calls,
            self.plan_construction_time_ns,
            self.backend_prepare_time_ns,
            optional(self.support_probe_time_ns),
            optional(self.device_execution_time_ns),
            optional(self.enqueue_to_wait_time_ns),
            optional(self.h2d_bytes),
            optional(self.d2h_bytes),
            optional(self.d2d_bytes),
            optional(self.storage_read_bytes),
            self.host_submission_time_ns,
            self.device_complete,
            allocator,
            statuses,
        )
    }
}
