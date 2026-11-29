// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/// One source window and its caller-owned six-type native C1 CUDA destination.
pub struct DeflateTiffRequest<'s, 'd> {
    pub source: &'s RasterSource,
    pub image_index: usize,
    pub window: Window,
    pub destination: NativeDeviceRasterMut<'d>,
}

/// Explicit construction options for [`DeflateTiffReader`].
#[derive(Clone, Debug, Default)]
pub struct DeflateTiffReaderOptions {
    /// CUDA stream, including defaults, valid in the current context.
    pub stream: usize,
    /// Hard cap on the reader's retained pinned staging, if any.
    pub max_pinned_bytes: Option<usize>,
    /// Hard cap on the reader's retained device scratch, if any.
    pub max_device_bytes: Option<usize>,
    /// Host threads used to read compressed tiles; zero means one.
    pub host_threads: usize,
    /// Open CUDA-device resource bound to the current context,
    /// with at least 256-byte guaranteed alignment. When present, all device
    /// scratch is allocated from it and charged to its ledger; when absent,
    /// device scratch comes from `cudaMalloc`. The reader and each pending
    /// batch retain a clone; its frees have completed once both are dropped.
    pub device_resource: Option<MemoryResource>,
    /// Open pinned-host resource bound to the current context,
    /// with at least 64-byte guaranteed alignment. When present, all pinned
    /// staging is allocated from it and charged to its ledger; when absent,
    /// pinned staging comes from `cudaHostAlloc`. The reader and each pending
    /// batch retain a clone; its frees have completed once both are dropped.
    pub pinned_resource: Option<MemoryResource>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeflateTiffStatus {
    Completed,
    ZlibHeaderInvalid,
    StreamTooShort,
    DecompressFailed,
    SizeMismatch,
    ChecksumMismatch,
}

impl DeflateTiffStatus {
    fn from_code(code: u32) -> Result<Self> {
        Ok(match code {
            CODE_OK => Self::Completed,
            CODE_ZLIB_HEADER_INVALID => Self::ZlibHeaderInvalid,
            CODE_STREAM_TOO_SHORT => Self::StreamTooShort,
            CODE_NVCOMP_STATUS => Self::DecompressFailed,
            CODE_SIZE_MISMATCH => Self::SizeMismatch,
            CODE_CHECKSUM_MISMATCH => Self::ChecksumMismatch,
            other => {
                return Err(Error::Internal(format!(
                    "nvCOMP Deflate returned unknown tile code {other}"
                )))
            }
        })
    }

    pub const fn code(self) -> u32 {
        match self {
            Self::Completed => CODE_OK,
            Self::ZlibHeaderInvalid => CODE_ZLIB_HEADER_INVALID,
            Self::StreamTooShort => CODE_STREAM_TOO_SHORT,
            Self::DecompressFailed => CODE_NVCOMP_STATUS,
            Self::SizeMismatch => CODE_SIZE_MISMATCH,
            Self::ChecksumMismatch => CODE_CHECKSUM_MISMATCH,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Completed => "completed",
            Self::ZlibHeaderInvalid => "zlib-header-invalid",
            Self::StreamTooShort => "stream-too-short",
            Self::DecompressFailed => "decompress-failed",
            Self::SizeMismatch => "size-mismatch",
            Self::ChecksumMismatch => "checksum-mismatch",
        }
    }
}

/// Final per-request outcome. Destinations of failed requests are unchanged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeflateTiffRequestResult {
    pub status: DeflateTiffStatus,
    pub failed_tile_count: u32,
    /// Image tile index of the first failing tile in row-major tile order.
    pub first_failed_tile: Option<u64>,
    /// Raw nvCOMP status of the first failing tile when nvCOMP rejected it.
    pub nvcomp_status: Option<i32>,
}

#[derive(Clone, Debug)]
pub struct DeflateTiffReceipt {
    pub results: Vec<DeflateTiffRequestResult>,
    pub request_count: usize,
    pub failed_request_count: usize,
    /// Distinct tiles decoded once and shared by every overlapping request.
    pub tile_count: usize,
    pub failed_tile_count: usize,
    pub piece_count: usize,
    pub storage_read_bytes: u64,
    pub host_to_device_bytes: u64,
    pub device_to_host_bytes: u64,
    pub decompressed_bytes: u64,
    pub output_bytes: u64,
    pub conversion_bytes: u64,
    pub pinned_capacity_bytes: usize,
    pub device_capacity_bytes: usize,
    pub nvcomp_temp_bytes: usize,
    pub host_read_ns: u64,
    pub host_prepare_ns: u64,
    pub device_ns: u64,
    pub total_ns: u64,
    pub bank_index: usize,
    pub bank_reused: bool,
    pub device_allocation_calls: usize,
    pub pinned_allocation_calls: usize,
    /// Device resource ledger observed when completion was first observed;
    /// `None` when the reader allocates device scratch with `cudaMalloc`.
    pub device_resource: Option<MemoryResourceInfo>,
    /// Pinned resource ledger observed when completion was first observed;
    /// `None` when the reader allocates pinned staging with `cudaHostAlloc`.
    pub pinned_resource: Option<MemoryResourceInfo>,
}
