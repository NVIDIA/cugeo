// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::memory::{Layout, LayoutClass, Residency};

use super::values::{BlockLayout, Compression, SampleType, Window};

/// Parser/decoder backend selected by a read plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    Unavailable,
    NativeTiff,
    NvTiff,
    NvImageCodec,
}

impl Backend {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Unavailable => "unavailable",
            Self::NativeTiff => "native-tiff-uncompressed",
            Self::NvTiff => "nvtiff",
            Self::NvImageCodec => "nvimagecodec",
        }
    }
}

/// Explicit conversion represented in a read plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Conversion {
    Endian,
    Predictor,
    Layout,
    DType,
    Color,
    Radiometric,
}

impl Conversion {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Endian => "endian",
            Self::Predictor => "predictor",
            Self::Layout => "layout",
            Self::DType => "dtype",
            Self::Color => "color",
            Self::Radiometric => "radiometric",
        }
    }
}

/// Executability of a read plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlanStatus {
    Executable,
    Unsupported,
}

/// Native host I/O route selected by a read plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IoStrategy {
    Unavailable,
    DirectPread,
    DirectPreadvScatter,
    BoundedRowStaging,
    BoundedChunkCache,
    BoundedCacheAndRowStaging,
    /// Physically ordered/coalesced source reads into a reusable bounded
    /// native-chunk arena, followed by scatter to every caller destination.
    BoundedChunkStaging,
}

impl IoStrategy {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Unavailable => "unavailable",
            Self::DirectPread => "direct-pread",
            Self::DirectPreadvScatter => "direct-preadv-scatter",
            Self::BoundedRowStaging => "bounded-row-staging",
            Self::BoundedChunkCache => "bounded-chunk-cache",
            Self::BoundedCacheAndRowStaging => "bounded-cache-and-row-staging",
            Self::BoundedChunkStaging => "bounded-chunk-staging",
        }
    }
}

/// Immutable, owned plan for one native dataset read.
#[derive(Clone, Debug, PartialEq)]
pub struct ReadPlan {
    pub(crate) backend: Backend,
    pub(crate) output_residency: Residency,
    pub(crate) status: PlanStatus,
    pub(crate) unsupported_reason: Option<String>,
    pub(crate) image_index: usize,
    pub(crate) window: Window,
    pub(crate) sample_type: SampleType,
    pub(crate) sample_type_name: String,
    pub(crate) storage_layout: BlockLayout,
    pub(crate) compression: Compression,
    pub(crate) block_width: usize,
    pub(crate) block_height: usize,
    pub(crate) selected_chunks: usize,
    pub(crate) selected_bytes: u64,
    pub(crate) decoded_bytes: Option<usize>,
    pub(crate) read_amplification: Option<f64>,
    pub(crate) io_strategy: IoStrategy,
    pub(crate) destination_layout: LayoutClass,
    pub(crate) destination_layout_detail: Layout,
    pub(crate) conversions: Vec<Conversion>,
    pub(crate) temporary_bytes: usize,
    pub(crate) cached_selected_chunks: usize,
    pub(crate) chunk_cache_capacity_bytes: usize,
    pub(crate) chunk_cache_resident_bytes: usize,
    pub(crate) chunk_cache_high_water_bytes: usize,
    pub(crate) working_memory_high_water_bytes: usize,
}

impl ReadPlan {
    pub const fn backend(&self) -> Backend {
        self.backend
    }

    pub const fn output_residency(&self) -> Residency {
        self.output_residency
    }

    pub const fn status(&self) -> PlanStatus {
        self.status
    }

    pub const fn is_executable(&self) -> bool {
        matches!(self.status, PlanStatus::Executable)
    }

    pub fn unsupported_reason(&self) -> Option<&str> {
        self.unsupported_reason.as_deref()
    }

    pub const fn image_index(&self) -> usize {
        self.image_index
    }

    pub const fn window(&self) -> Window {
        self.window
    }

    pub const fn sample_type(&self) -> SampleType {
        self.sample_type
    }

    pub fn sample_type_name(&self) -> &str {
        &self.sample_type_name
    }

    pub const fn storage_layout(&self) -> BlockLayout {
        self.storage_layout
    }

    pub const fn compression(&self) -> Compression {
        self.compression
    }

    pub const fn block_width(&self) -> usize {
        self.block_width
    }

    pub const fn block_height(&self) -> usize {
        self.block_height
    }

    pub const fn selected_chunks(&self) -> usize {
        self.selected_chunks
    }

    pub const fn selected_bytes(&self) -> u64 {
        self.selected_bytes
    }

    pub const fn decoded_bytes(&self) -> Option<usize> {
        self.decoded_bytes
    }

    pub const fn read_amplification(&self) -> Option<f64> {
        self.read_amplification
    }

    pub const fn io_strategy(&self) -> IoStrategy {
        self.io_strategy
    }

    pub const fn destination_layout(&self) -> LayoutClass {
        self.destination_layout
    }

    /// Exact stride-derived destination layout. The coarse C-facing class is
    /// available through [`Self::destination_layout`].
    pub const fn destination_layout_detail(&self) -> Layout {
        self.destination_layout_detail
    }

    pub fn conversions(&self) -> &[Conversion] {
        &self.conversions
    }

    /// Exact peak transient payload bytes projected in execution order.
    /// This includes persistent row staging capacity and a cache-miss read
    /// buffer while it is transient, but excludes cache-retained bytes and
    /// caller-owned output storage.
    pub const fn temporary_bytes(&self) -> usize {
        self.temporary_bytes
    }

    pub const fn cached_selected_chunks(&self) -> usize {
        self.cached_selected_chunks
    }

    pub const fn chunk_cache_capacity_bytes(&self) -> usize {
        self.chunk_cache_capacity_bytes
    }

    pub const fn chunk_cache_resident_bytes(&self) -> usize {
        self.chunk_cache_resident_bytes
    }

    /// Maximum cache-retained bytes projected while executing this plan.
    /// This is separate from transient [`Self::temporary_bytes`].
    pub const fn chunk_cache_high_water_bytes(&self) -> usize {
        self.chunk_cache_high_water_bytes
    }

    /// Exact maximum concurrent transient and cache-retained payload bytes
    /// projected during execution, excluding caller-owned output storage.
    pub const fn working_memory_high_water_bytes(&self) -> usize {
        self.working_memory_high_water_bytes
    }
}
