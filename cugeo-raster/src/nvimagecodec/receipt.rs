// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[allow(dead_code)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct NvImageCodecBatchReceipt {
    pub(crate) native_image_index: usize,
    pub(crate) native_ifd_offset: u64,
    pub(crate) native_metadata_authoritative: bool,
    pub(crate) storage: &'static str,
    pub(crate) container_parser: &'static str,
    pub(crate) backend: &'static str,
    pub(crate) output_residency: Residency,
    pub(crate) output_layout_detail: &'static str,
    pub(crate) has_fallback: bool,
    pub(crate) context: u64,
    pub(crate) stream: u64,
    pub(crate) request_count: u64,
    pub(crate) support_probe_calls: u64,
    pub(crate) decode_calls: u64,
    pub(crate) subbatch_count: u64,
    pub(crate) logical_output_bytes: u64,
    pub(crate) addressed_output_bytes: u64,
    pub(crate) caller_output_capacity_bytes: u64,
    pub(crate) cugeo_raster_output_allocation_calls: u64,
    pub(crate) conversion_bytes: u64,
    pub(crate) plan_construction_time_ns: u64,
    pub(crate) backend_prepare_time_ns: u64,
    pub(crate) host_submission_time_ns: u64,
    pub(crate) host_submission_boundary: &'static str,
    pub(crate) support_probe_time_known: bool,
    pub(crate) support_probe_time_ns: u64,
    pub(crate) device_execution_time_known: bool,
    pub(crate) device_execution_time_ns: u64,
    pub(crate) enqueue_to_wait_time_known: bool,
    pub(crate) enqueue_to_wait_time_ns: u64,
    pub(crate) h2d_known: bool,
    pub(crate) h2d_bytes: u64,
    pub(crate) d2h_known: bool,
    pub(crate) d2h_bytes: u64,
    pub(crate) d2d_known: bool,
    pub(crate) d2d_bytes: u64,
    pub(crate) storage_read_bytes_known: bool,
    pub(crate) storage_read_bytes: u64,
    pub(crate) device_complete: bool,
    pub(crate) processing_status_observation: NvImageCodecProcessingStatusObservation,
    pub(crate) explicit_extension_module: &'static str,
    pub(crate) nvimagecodec_runtime_version: u32,
    pub(crate) extension_id: &'static str,
    pub(crate) extension_version: u32,
    pub(crate) extension_api_version: u32,
    pub(crate) extension_canonical_path: String,
    pub(crate) extension_sha256: String,
    pub(crate) automatic_extension_discovery: bool,
    pub(crate) allocator: &'static str,
    pub(crate) bounded_allocator_reused: bool,
    pub(crate) bounded_allocator_reuse_reason: &'static str,
    pub(crate) foreign_device_bytes_known: bool,
    pub(crate) foreign_device_bytes: u64,
    pub(crate) foreign_pinned_bytes_known: bool,
    pub(crate) foreign_pinned_bytes: u64,
    pub(crate) allocator_bypass_count_known: bool,
    pub(crate) allocator_bypass_count: u64,
    pub(crate) results: Vec<NvImageCodecBatchResult>,
}

#[allow(dead_code)]
impl NvImageCodecBatchReceipt {
    pub(crate) fn explain_json(&self) -> String {
        let results = self
            .results
            .iter()
            .map(|result| {
                let status = result.status.as_str();
                let processing_status = result
                    .processing_status
                    .map_or_else(|| "null".into(), |value| value.to_string());
                let [x, y, width, height] = result.window.as_array();
                format!(
                    concat!(
                        "{{\"request_id\":{},\"request_index\":{},",
                        "\"source_window\":[{},{},{},{}],\"status\":\"{}\",",
                        "\"support_status\":{},\"processing_status\":{},",
                        "\"output_bytes\":{}}}"
                    ),
                    result.request_id,
                    result.request_index,
                    x,
                    y,
                    width,
                    height,
                    status,
                    result.support_status,
                    processing_status,
                    result.output_bytes,
                )
            })
            .collect::<Vec<_>>()
            .join(",");
        let processing_status_observation = match self.processing_status_observation {
            NvImageCodecProcessingStatusObservation::Pending => "pending",
            NvImageCodecProcessingStatusObservation::Observed => "observed",
            NvImageCodecProcessingStatusObservation::Unavailable => "unavailable",
        };
        format!(
            concat!(
                "{{\"schema_version\":1,\"storage\":\"{}\",",
                "\"container_parser\":\"{}\",\"backend\":\"{}\",",
                "\"native_image_index\":{},\"native_ifd_offset\":{},",
                "\"native_metadata_authoritative\":{},",
                "\"output_residency\":\"{}\",\"output_layout_detail\":\"{}\",",
                "\"has_fallback\":{},\"fallback\":null,",
                "\"context\":{},\"stream\":{},\"request_count\":{},",
                "\"support_probe_calls\":{},",
                "\"decode_calls\":{},\"subbatch_count\":{},",
                "\"logical_output_bytes\":{},\"addressed_output_bytes\":{},",
                "\"caller_output_capacity_bytes\":{},",
                "\"cugeo_raster_output_allocation_calls\":{},\"conversion_bytes\":{},",
                "\"plan_construction_time_ns\":{},\"backend_prepare_time_ns\":{},",
                "\"host_submission_time_ns\":{},",
                "\"host_submission_boundary\":\"{}\",",
                "\"support_probe_time_known\":{},\"support_probe_time_ns\":{},",
                "\"device_execution_time_known\":{},\"device_execution_time_ns\":{},",
                "\"enqueue_to_wait_time_known\":{},\"enqueue_to_wait_time_ns\":{},",
                "\"h2d_known\":{},\"h2d_bytes\":{},",
                "\"d2h_known\":{},\"d2h_bytes\":{},",
                "\"d2d_known\":{},\"d2d_bytes\":{},",
                "\"storage_read_bytes_known\":{},\"storage_read_bytes\":{},",
                "\"device_complete\":{},",
                "\"processing_status_observation\":\"{}\",",
                "\"explicit_extension_module\":\"{}\",",
                "\"nvimagecodec_runtime_version\":{},\"extension_id\":\"{}\",",
                "\"extension_version\":{},\"extension_api_version\":{},",
                "\"extension_canonical_path\":\"{}\",\"extension_sha256\":\"{}\",",
                "\"automatic_extension_discovery\":{},\"allocator\":\"{}\",",
                "\"bounded_allocator_reused\":{},",
                "\"bounded_allocator_reuse_reason\":\"{}\",",
                "\"foreign_device_bytes_known\":{},\"foreign_device_bytes\":{},",
                "\"foreign_pinned_bytes_known\":{},\"foreign_pinned_bytes\":{},",
                "\"allocator_bypass_count_known\":{},\"allocator_bypass_count\":{},",
                "\"results\":[{}]}}"
            ),
            self.storage,
            self.container_parser,
            self.backend,
            self.native_image_index,
            self.native_ifd_offset,
            self.native_metadata_authoritative,
            self.output_residency,
            self.output_layout_detail,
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
            self.cugeo_raster_output_allocation_calls,
            self.conversion_bytes,
            self.plan_construction_time_ns,
            self.backend_prepare_time_ns,
            self.host_submission_time_ns,
            self.host_submission_boundary,
            self.support_probe_time_known,
            self.support_probe_time_ns,
            self.device_execution_time_known,
            self.device_execution_time_ns,
            self.enqueue_to_wait_time_known,
            self.enqueue_to_wait_time_ns,
            self.h2d_known,
            self.h2d_bytes,
            self.d2h_known,
            self.d2h_bytes,
            self.d2d_known,
            self.d2d_bytes,
            self.storage_read_bytes_known,
            self.storage_read_bytes,
            self.device_complete,
            processing_status_observation,
            self.explicit_extension_module,
            self.nvimagecodec_runtime_version,
            self.extension_id,
            self.extension_version,
            self.extension_api_version,
            json_escape(&self.extension_canonical_path),
            self.extension_sha256,
            self.automatic_extension_discovery,
            self.allocator,
            self.bounded_allocator_reused,
            self.bounded_allocator_reuse_reason,
            self.foreign_device_bytes_known,
            self.foreign_device_bytes,
            self.foreign_pinned_bytes_known,
            self.foreign_pinned_bytes,
            self.allocator_bypass_count_known,
            self.allocator_bypass_count,
            results,
        )
    }

    fn mark_device_completion_failed(&mut self) {
        self.device_complete = false;
        self.processing_status_observation = NvImageCodecProcessingStatusObservation::Unavailable;
        for result in &mut self.results {
            result.status = NvImageCodecBatchRequestStatus::DecodeFailed;
            result.processing_status = None;
        }
    }

    fn mark_processing_status_unavailable(&mut self) {
        // The execution-stream event is an independent device boundary. A future
        // status-query failure must not erase a completion already observed
        // from that event or invent a normalized completed/failed request
        // status. Leave each request submitted and report the unavailable
        // backend-status observation separately.
        self.processing_status_observation = NvImageCodecProcessingStatusObservation::Unavailable;
        for result in &mut self.results {
            result.processing_status = None;
        }
    }
}
