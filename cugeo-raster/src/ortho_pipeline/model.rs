// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/// Decoder selected for one file input. There is deliberately no automatic
/// selection or fallback variant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FileDecoderBackend {
    /// Native uncompressed TIFF host reads. The file convenience qualifies
    /// U8/U16/F32 imagery and I16/I32/F32/F64 terrain inputs.
    NativeTiff,
    NvTiff,
    NvImageCodec,
}

/// Compute residency selected for geometry and sampling.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OrthorectifyComputeBackend {
    Host,
    Cuda,
}

/// Stage-by-stage backend policy retained by an immutable file plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OrthorectifyBackendPolicy {
    pub dem_decoder: FileDecoderBackend,
    pub image_decoder: FileDecoderBackend,
    pub geometry: OrthorectifyComputeBackend,
    pub sampler: OrthorectifyComputeBackend,
}

impl OrthorectifyBackendPolicy {
    pub const fn host_native() -> Self {
        Self {
            dem_decoder: FileDecoderBackend::NativeTiff,
            image_decoder: FileDecoderBackend::NativeTiff,
            geometry: OrthorectifyComputeBackend::Host,
            sampler: OrthorectifyComputeBackend::Host,
        }
    }

    /// Capability report for the synchronous file convenience path. `None`
    /// means the selected stage combination is executable. A reason is
    /// returned before any destination mutation, and never implies fallback.
    pub const fn host_unsupported_reason(&self) -> Option<&'static str> {
        if !matches!(self.geometry, OrthorectifyComputeBackend::Host)
            || !matches!(self.sampler, OrthorectifyComputeBackend::Host)
        {
            Some(
                "CUDA file orthorectification is not connected to a prepared device geometry/sample owner; no host fallback was attempted",
            )
        } else if !matches!(self.dem_decoder, FileDecoderBackend::NativeTiff) {
            Some(
                "GPU DEM decode is not qualified for the native I16/I32/F32/F64 terrain lane; no native fallback was attempted",
            )
        } else if !matches!(self.image_decoder, FileDecoderBackend::NativeTiff) {
            Some(
                "device image decode cannot feed the current host sampler without an explicit transfer owner; no native fallback was attempted",
            )
        } else {
            None
        }
    }

    pub const fn supports_host_execution(&self) -> bool {
        self.host_unsupported_reason().is_none()
    }
}

/// Closed allocator policy. New qualified allocators can be added without an
/// arbitrary callback or an unsafe downstream allocation contract.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OrthorectifyAllocatorPolicy {
    RustGlobal,
    /// Every device allocation is supplied as a validated arena by the caller.
    CallerOwnedDevice,
    /// Reserved capability name for an RMM-backed arena. No RMM owner is
    /// currently compiled into cugeo-raster, so selection is visibly unsupported.
    RmmDevice,
}

/// Ownership and reuse policy for intermediate host buffers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OrthorectifyBufferPolicy {
    /// The convenience execution method creates one pool and reuses it across
    /// every tile in that execution.
    LibraryReusable,
    /// The caller supplies a safe [`OrthorectifyHostBuffers`] value, allowing
    /// capacity reuse across executions.
    CallerReusable,
}

/// Immutable file-orchestration configuration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OrthorectifyFileOptions {
    pub image_index: usize,
    pub dem_image_index: usize,
    pub preferred_tile: TileShape,
    pub minimum_tile: TileShape,
    pub budget_bytes: usize,
    pub backends: OrthorectifyBackendPolicy,
    pub allocator: OrthorectifyAllocatorPolicy,
    pub buffers: OrthorectifyBufferPolicy,
}

impl OrthorectifyFileOptions {
    pub fn host_native(
        preferred_tile: TileShape,
        minimum_tile: TileShape,
        budget_bytes: usize,
    ) -> Result<Self> {
        let options = Self {
            image_index: 0,
            dem_image_index: 0,
            preferred_tile,
            minimum_tile,
            budget_bytes,
            backends: OrthorectifyBackendPolicy::host_native(),
            allocator: OrthorectifyAllocatorPolicy::RustGlobal,
            buffers: OrthorectifyBufferPolicy::LibraryReusable,
        };
        options.validate()?;
        Ok(options)
    }

    fn validate(&self) -> Result<()> {
        if self.preferred_tile.width == 0
            || self.preferred_tile.height == 0
            || self.minimum_tile.width == 0
            || self.minimum_tile.height == 0
        {
            return Err(Error::InvalidArgument(
                "preferred and minimum file-pipeline tiles must be non-empty".into(),
            ));
        }
        if self.minimum_tile.width > self.preferred_tile.width
            || self.minimum_tile.height > self.preferred_tile.height
        {
            return Err(Error::InvalidArgument(
                "minimum file-pipeline tile must fit the preferred tile".into(),
            ));
        }
        if self.budget_bytes == 0 {
            return Err(Error::InvalidArgument(
                "file-pipeline byte budget must be nonzero".into(),
            ));
        }
        Ok(())
    }
}

/// Cooperative cancellation observed only between tiles. A tile already in a
/// synchronous host phase is completed before cancellation is reported.
#[derive(Clone, Debug, Default)]
pub struct OrthorectifyCancellation {
    cancelled: Arc<AtomicBool>,
}

impl OrthorectifyCancellation {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }
}
