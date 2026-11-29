// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

fn validate_request_array(
    requests: &[DeviceReadRequest<'_>],
    specifications: &[DeviceReadRequestSpec],
) -> Result<()> {
    if requests.len() != specifications.len() {
        return Err(Error::InvalidArgument(format!(
            "device-read enqueue received {} requests, expected {}",
            requests.len(),
            specifications.len()
        )));
    }
    for (index, (request, specification)) in requests.iter().zip(specifications).enumerate() {
        if request.specification() != *specification {
            return Err(Error::InvalidArgument(format!(
                "device-read request {index} does not exactly match its immutable plan"
            )));
        }
        let start = request.destination().as_ptr() as usize;
        start
            .checked_add(request.destination().extent_bytes())
            .ok_or_else(|| {
                Error::Buffer(format!(
                    "device-read destination {index} range overflows the address space"
                ))
            })?;
    }
    Ok(())
}

enum DeviceReadExecutionBackend<'a> {
    #[cfg(feature = "nvtiff")]
    NvTiff(crate::nvtiff::NvTiffBatchExecution<'a>),
    #[cfg(not(feature = "nvtiff"))]
    #[allow(dead_code)]
    Unavailable(std::marker::PhantomData<&'a mut ()>),
}

/// Asynchronous generic device-read execution retaining every destination
/// borrow, source/plan owner, decoder, stream contract, and native descriptor.
pub struct DeviceReadExecution<'a> {
    operation_id: OnceLock<u64>,
    backend: DeviceReadExecutionBackend<'a>,
    #[cfg_attr(not(feature = "nvtiff"), allow(dead_code))]
    admission_bytes: usize,
    #[cfg_attr(not(feature = "nvtiff"), allow(dead_code))]
    admission_alignment: usize,
    #[cfg_attr(not(feature = "nvtiff"), allow(dead_code))]
    host_submission_time_ns: u64,
    pool_selection: Option<DeviceReadPoolSelectionReceipt>,
}

impl DeviceReadExecution<'_> {
    /// Process-local correlation identifier for diagnostic chronology. It is
    /// not a reusable native handle and is never recycled within a process.
    pub fn operation_id(&self) -> u64 {
        *self.operation_id.get_or_init(next_device_read_operation_id)
    }

    pub fn backend_policy(&self) -> DeviceReadBackendPolicy {
        match &self.backend {
            #[cfg(feature = "nvtiff")]
            DeviceReadExecutionBackend::NvTiff(_) => DeviceReadBackendPolicy::NvTiff,
            #[cfg(not(feature = "nvtiff"))]
            DeviceReadExecutionBackend::Unavailable(_) => {
                unreachable!("unavailable device-read executions cannot be constructed")
            }
        }
    }

    pub fn results(&self) -> &[DeviceReadResult] {
        match &self.backend {
            #[cfg(feature = "nvtiff")]
            DeviceReadExecutionBackend::NvTiff(execution) => execution.receipt().results(),
            #[cfg(not(feature = "nvtiff"))]
            DeviceReadExecutionBackend::Unavailable(_) => &[],
        }
    }

    pub fn receipt(&self) -> Result<DeviceReadReceipt> {
        match &self.backend {
            #[cfg(feature = "nvtiff")]
            DeviceReadExecutionBackend::NvTiff(execution) => Ok(DeviceReadReceipt::from_nvtiff(
                execution.receipt(),
                execution.memory_resource_info()?,
                self.admission_bytes,
                self.admission_alignment,
                self.host_submission_time_ns,
            )),
            #[cfg(not(feature = "nvtiff"))]
            DeviceReadExecutionBackend::Unavailable(_) => {
                unreachable!("unavailable device-read executions cannot be constructed")
            }
        }
    }

    pub fn explain_json(&self) -> Result<String> {
        match &self.backend {
            #[cfg(feature = "nvtiff")]
            DeviceReadExecutionBackend::NvTiff(_) => Ok(self.receipt()?.explain_json()),
            #[cfg(not(feature = "nvtiff"))]
            DeviceReadExecutionBackend::Unavailable(_) => {
                unreachable!("unavailable device-read executions cannot be constructed")
            }
        }
    }

    /// Deterministic, on-demand chronology over the authoritative execution
    /// receipt and ordered request results. Calling this method only formats
    /// already-owned state: it does not query CUDA, synchronize, emit a range,
    /// or alter the execution path.
    pub fn chronology_json(&self) -> Result<String> {
        use std::fmt::Write;

        let receipt = self.receipt()?;
        let phase_status = if receipt.device_complete() {
            "completed"
        } else {
            "submitted"
        };
        let optional =
            |value: Option<u64>| value.map_or_else(|| "null".to_owned(), |value| value.to_string());
        let mut json = String::new();
        write!(
            json,
            concat!(
                "{{\"schema_version\":1,\"operation_id\":{},",
                "\"source\":\"device-read-receipt-v1\",",
                "\"backend\":\"{}\",\"context\":{},\"stream\":{},",
                "\"events\":[",
                "{{\"phase_index\":0,\"phase\":\"plan\",",
                "\"status\":\"completed\",\"provenance\":\"host-monotonic\",",
                "\"elapsed_time_ns\":{}}},",
                "{{\"phase_index\":1,\"phase\":\"codec-prepare\",",
                "\"status\":\"completed\",\"provenance\":\"host-monotonic\",",
                "\"elapsed_time_ns\":{}}},",
                "{{\"phase_index\":2,\"phase\":\"submit\",",
                "\"status\":\"completed\",\"provenance\":\"host-monotonic\",",
                "\"elapsed_time_ns\":{},\"support_probe_calls\":{},",
                "\"decode_calls\":{},\"fallback\":{}}},",
                "{{\"phase_index\":3,\"phase\":\"decode\",",
                "\"status\":\"{}\",\"provenance\":\"cuda-event\",",
                "\"elapsed_time_ns\":{},\"logical_output_bytes\":{}}},",
                "{{\"phase_index\":4,\"phase\":\"conversion-layout\",",
                "\"status\":\"{}\",\"provenance\":\"derived\",",
                "\"conversion_bytes\":{},\"output_layout\":\"{}\"}},",
                "{{\"phase_index\":5,\"phase\":\"completion\",",
                "\"status\":\"{}\",\"provenance\":\"cuda-event\",",
                "\"elapsed_time_ns\":{}}}],\"results\":["
            ),
            self.operation_id(),
            receipt.backend().as_str(),
            receipt.context(),
            receipt.stream(),
            receipt.plan_construction_time_ns(),
            receipt.backend_prepare_time_ns(),
            receipt.host_submission_time_ns(),
            receipt.support_probe_calls(),
            receipt.decode_calls(),
            receipt.has_fallback(),
            phase_status,
            optional(receipt.device_execution_time_ns()),
            receipt.logical_output_bytes(),
            phase_status,
            receipt.conversion_bytes(),
            receipt.output_layout_detail().as_str(),
            phase_status,
            optional(receipt.enqueue_to_wait_time_ns()),
        )
        .expect("writing diagnostic JSON to a String cannot fail");
        for (index, result) in self.results().iter().enumerate() {
            if index != 0 {
                json.push(',');
            }
            write!(
                json,
                concat!(
                    "{{\"request_id\":{},\"request_index\":{},",
                    "\"status\":\"{}\",\"output_bytes\":{}}}"
                ),
                result.request_id(),
                result.request_index(),
                result.status().as_str(),
                result.output_bytes(),
            )
            .expect("writing diagnostic JSON to a String cannot fail");
        }
        write!(json, "],\"receipt\":{}}}", receipt.explain_json())
            .expect("writing diagnostic JSON to a String cannot fail");
        Ok(json)
    }

    /// Pool selection facts, or `None` for the preserved single-decoder path.
    pub const fn pool_selection(&self) -> Option<DeviceReadPoolSelectionReceipt> {
        self.pool_selection
    }

    pub fn query(&mut self) -> Result<bool> {
        #[cfg(feature = "nvtiff")]
        {
            let complete = match &mut self.backend {
                DeviceReadExecutionBackend::NvTiff(execution) => execution.query(),
            }?;
            Ok(complete)
        }
        #[cfg(not(feature = "nvtiff"))]
        match &mut self.backend {
            DeviceReadExecutionBackend::Unavailable(_) => {
                unreachable!("unavailable device-read executions cannot be constructed")
            }
        }
    }

    pub fn wait(&mut self) -> Result<()> {
        #[cfg(feature = "nvtiff")]
        {
            match &mut self.backend {
                DeviceReadExecutionBackend::NvTiff(execution) => execution.wait()?,
            }
            Ok(())
        }
        #[cfg(not(feature = "nvtiff"))]
        match &mut self.backend {
            DeviceReadExecutionBackend::Unavailable(_) => {
                unreachable!("unavailable device-read executions cannot be constructed")
            }
        }
    }

    /// Fallibly wait and destroy backend completion state. A failure leaves
    /// the execution and retained destination owners valid for retry.
    pub fn close(&mut self) -> Result<()> {
        #[cfg(feature = "nvtiff")]
        {
            match &mut self.backend {
                DeviceReadExecutionBackend::NvTiff(execution) => execution.close()?,
            }
            Ok(())
        }
        #[cfg(not(feature = "nvtiff"))]
        match &mut self.backend {
            DeviceReadExecutionBackend::Unavailable(_) => {
                unreachable!("unavailable device-read executions cannot be constructed")
            }
        }
    }

    #[cfg(feature = "nvtiff")]
    pub(crate) fn set_host_submission_time_ns(&mut self, value: u64) {
        self.host_submission_time_ns = value;
    }
}

/// Typed classification for a submission that failed before an execution
/// handle could be returned. Destinations remain caller-owned. Preflight and
/// support failures are non-mutating, while a failure after the backend starts
/// submission makes every destination in the batch unusable.
#[derive(Debug)]
pub struct DeviceReadSubmissionError {
    status: DeviceReadStatus,
    raw_backend_status: Option<i32>,
    source: Error,
}

impl DeviceReadSubmissionError {
    pub const fn status(&self) -> DeviceReadStatus {
        self.status
    }

    pub const fn raw_backend_status(&self) -> Option<i32> {
        self.raw_backend_status
    }

    pub fn source_error(&self) -> &Error {
        &self.source
    }

    pub fn into_source(self) -> Error {
        self.source
    }
}

impl fmt::Display for DeviceReadSubmissionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}: {}", self.status.as_str(), self.source)
    }
}

impl std::error::Error for DeviceReadSubmissionError {}

fn classify_submission_error(
    backend: DeviceReadBackendPolicy,
    error: Error,
) -> DeviceReadSubmissionError {
    let raw_backend_status = None;
    if matches!(error, Error::WouldBlock) {
        return DeviceReadSubmissionError {
            status: DeviceReadStatus::WouldBlock,
            raw_backend_status: None,
            source: error,
        };
    }
    let (status, raw_backend_status) = match backend {
        DeviceReadBackendPolicy::NvTiff if matches!(&error, Error::ResourceLimit(_)) => {
            (DeviceReadStatus::CapacityExhausted, raw_backend_status)
        }
        _ if matches!(&error, Error::Unsupported(_)) => {
            (DeviceReadStatus::Unsupported, raw_backend_status)
        }
        _ if matches!(
            &error,
            Error::InvalidArgument(_) | Error::Buffer(_) | Error::ResourceLimit(_)
        ) =>
        {
            (DeviceReadStatus::BackendRejected, raw_backend_status)
        }
        _ => (DeviceReadStatus::DecodeFailed, raw_backend_status),
    };
    DeviceReadSubmissionError {
        status,
        raw_backend_status,
        source: error,
    }
}

#[cfg(feature = "nvtiff")]
pub(crate) fn classify_nvtiff_submission_error(
    error: crate::nvtiff::NvTiffSubmissionError,
) -> DeviceReadSubmissionError {
    let mut failure = classify_submission_error(DeviceReadBackendPolicy::NvTiff, error.source);
    failure.raw_backend_status = error.raw_status;
    if failure.status != DeviceReadStatus::CapacityExhausted && error.raw_status == Some(14) {
        failure.status = DeviceReadStatus::BatchIncompatible;
    }
    failure
}
