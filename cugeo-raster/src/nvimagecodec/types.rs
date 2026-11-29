// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NvImageCodecInfo {
    pub library_version: u32,
    pub cudart_version: u32,
    pub width: u32,
    pub height: u32,
    pub planes: u32,
    pub channels: u32,
    pub sample_type: u32,
    pub sample_format: u32,
    pub precision: u32,
    pub codec: String,
}

pub struct NvImageCodecDecode {
    handle: *mut c_void,
    context: usize,
    selected: Option<(
        Option<crate::layout_cuda::CudaLayoutCopyExecution<'static>>,
        crate::layout_cuda::CudaBipAllocation,
    )>,
    _stream_binding: Arc<crate::cuda::StreamBinding>,
    processing_status: u32,
    source_window: Option<[usize; 4]>,
    device_complete: bool,
    container: &'static str,
    metadata_authority: &'static str,
    codec: &'static str,
    backend: &'static str,
    layout: &'static str,
}

/// Crate-private owner for the experimental exact-native nvImageCodec batch
/// path. It is deliberately not exported until broader runtime qualification.
#[allow(dead_code)]
pub(crate) struct NvImageCodecPrepared {
    stream_binding: Arc<crate::cuda::StreamBinding>,
    handle: *mut c_void,
    context: usize,
    stream: usize,
    native_dataset: Arc<Dataset>,
    module_identity: NvImageCodecModuleIdentity,
    plan_construction_time_ns: u64,
    backend_prepare_time_ns: u64,
}

#[allow(dead_code)]
#[derive(Clone, Debug, PartialEq, Eq)]
struct NvImageCodecModuleIdentity {
    runtime_version: u32,
    extension_version: u32,
    extension_api_version: u32,
    canonical_path: String,
    sha256: String,
}

#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub(crate) enum NvImageCodecBatchRequestStatus {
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

impl NvImageCodecBatchRequestStatus {
    const fn as_str(self) -> &'static str {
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

#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NvImageCodecProcessingStatusObservation {
    Pending,
    Observed,
    Unavailable,
}

#[allow(dead_code)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct NvImageCodecBatchResult {
    pub(crate) request_id: u64,
    pub(crate) request_index: u64,
    pub(crate) window: Window,
    pub(crate) status: NvImageCodecBatchRequestStatus,
    pub(crate) support_status: u32,
    pub(crate) processing_status: Option<u32>,
    pub(crate) output_bytes: u64,
}

/// Ordered request diagnostics for a private batch that failed before an
/// execution owner could be returned. A support-probe rejection retains one
/// result per input request; failures before the probe leave `results` empty.
#[allow(dead_code)]
#[derive(Debug)]
pub(crate) struct NvImageCodecBatchSubmissionError {
    source: Error,
    results: Vec<NvImageCodecBatchResult>,
}

#[allow(dead_code)]
impl NvImageCodecBatchSubmissionError {
    pub(crate) fn source_error(&self) -> &Error {
        &self.source
    }

    pub(crate) fn results(&self) -> &[NvImageCodecBatchResult] {
        &self.results
    }

    pub(crate) fn into_source(self) -> Error {
        self.source
    }
}

impl From<Error> for NvImageCodecBatchSubmissionError {
    fn from(source: Error) -> Self {
        Self {
            source,
            results: Vec::new(),
        }
    }
}

impl fmt::Display for NvImageCodecBatchSubmissionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.results.is_empty() {
            write!(formatter, "{}", self.source)
        } else {
            write!(
                formatter,
                "{} ({} ordered support results retained)",
                self.source,
                self.results.len()
            )
        }
    }
}

impl std::error::Error for NvImageCodecBatchSubmissionError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.source)
    }
}
