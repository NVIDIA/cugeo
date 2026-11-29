// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Exact four-scene UInt16/C3 CUDA affine sample-to-minimum operation.
//!
//! Samples four three-band UInt16 sources and writes the per-band minimum.
//! This entry point does not select another backend for unsupported requests.
//! Compose separate affine and reducer operations for other schemas.

use crate::cuda::{check, require_context, CudaEvent};
use crate::memory::{Layout, RasterView, RasterViewMut, Residency};
use crate::{DataType, Error, Interpolation, Result};
use std::ffi::{c_int, c_void};
use std::marker::PhantomData;
use std::ptr;
use std::sync::Arc;
use std::time::Instant;

pub const SAMPLE_MINIMUM_SCENE_COUNT: usize = 4;

#[repr(C)]
struct NativeParams {
    sources: [*const u16; SAMPLE_MINIMUM_SCENE_COUNT],
    source_widths: [usize; SAMPLE_MINIMUM_SCENE_COUNT],
    source_heights: [usize; SAMPLE_MINIMUM_SCENE_COUNT],
    source_row_strides: [usize; SAMPLE_MINIMUM_SCENE_COUNT],
    destination_to_source: [[f64; 6]; SAMPLE_MINIMUM_SCENE_COUNT],
    destination: *mut u16,
    destination_width: usize,
    destination_height: usize,
    destination_row_stride: usize,
    status: *mut u8,
    interpolation: u32,
}

extern "C" {
    fn cugeo_raster_sample_minimum_cuda_enqueue(
        params: *const NativeParams,
        stream: usize,
        event: *mut *mut c_void,
    ) -> c_int;
}

/// Pointer-free semantics for the exact four-scene fusion leaf.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SampleMinimumSpec {
    destination_width: usize,
    destination_height: usize,
    destination_to_source: [[f64; 6]; SAMPLE_MINIMUM_SCENE_COUNT],
    interpolation: Interpolation,
}

impl SampleMinimumSpec {
    pub fn new(
        destination_width: usize,
        destination_height: usize,
        destination_to_source: [[f64; 6]; SAMPLE_MINIMUM_SCENE_COUNT],
        interpolation: Interpolation,
    ) -> Result<Self> {
        if destination_width == 0 || destination_height == 0 {
            return Err(Error::InvalidArgument(
                "sample-minimum destination dimensions must be nonzero".into(),
            ));
        }
        destination_width
            .checked_mul(destination_height)
            .and_then(|pixels| pixels.checked_mul(6))
            .ok_or_else(|| {
                Error::ResourceLimit("sample-minimum output size overflows usize".into())
            })?;
        if destination_to_source
            .iter()
            .flatten()
            .any(|coefficient| !coefficient.is_finite())
        {
            return Err(Error::InvalidArgument(
                "sample-minimum transforms must contain only finite coefficients".into(),
            ));
        }
        Ok(Self {
            destination_width,
            destination_height,
            destination_to_source,
            interpolation,
        })
    }

    pub const fn destination_width(&self) -> usize {
        self.destination_width
    }

    pub const fn destination_height(&self) -> usize {
        self.destination_height
    }

    pub const fn destination_to_source(&self) -> &[[f64; 6]; SAMPLE_MINIMUM_SCENE_COUNT] {
        &self.destination_to_source
    }

    pub const fn interpolation(&self) -> Interpolation {
        self.interpolation
    }

    pub fn prepare_cuda(self, context: usize) -> Result<SampleMinimumPrepared> {
        require_context(context)?;
        Ok(SampleMinimumPrepared {
            inner: Arc::new(PreparedInner {
                spec: self,
                context,
            }),
        })
    }
}

/// A reusable sampling specification bound to one CUDA context.
#[derive(Clone)]
pub struct SampleMinimumPrepared {
    inner: Arc<PreparedInner>,
}

struct PreparedInner {
    spec: SampleMinimumSpec,
    context: usize,
}

impl SampleMinimumPrepared {
    pub fn spec(&self) -> &SampleMinimumSpec {
        &self.inner.spec
    }

    pub fn context(&self) -> usize {
        self.inner.context
    }

    /// Enqueue exactly four CUDA-device UInt16/C3 pitched-BIP sources.
    ///
    /// # Safety
    ///
    /// Every view and the status range must name live CUDA-device memory in
    /// this prepared context, ordered for access on `stream`. The status range
    /// must remain exclusively borrowed until the returned execution closes.
    /// Destination and status samples are disjoint from each other and every
    /// source sample. Read-only sources may share storage. Aliasing is not checked.
    pub unsafe fn enqueue<'a>(
        &self,
        sources: [RasterView<'a>; SAMPLE_MINIMUM_SCENE_COUNT],
        mut destination: RasterViewMut<'a>,
        status: *mut u8,
        status_extent: usize,
        stream: usize,
    ) -> Result<SampleMinimumExecution<'a>> {
        let started = Instant::now();
        crate::cuda::require_stream(self.inner.context, stream)?;
        validate_view_contract(
            &sources,
            &destination,
            status,
            status_extent,
            &self.inner.spec,
        )?;

        let source_addressed_bytes = sources.iter().try_fold(0usize, |total, source| {
            total.checked_add(addressed_bytes(source)).ok_or_else(|| {
                Error::ResourceLimit("sample-minimum source addressed bytes overflow usize".into())
            })
        })?;
        let destination_addressed_bytes = addressed_bytes_mut(&destination);
        let output_logical_bytes = self
            .inner
            .spec
            .destination_width
            .checked_mul(self.inner.spec.destination_height)
            .and_then(|pixels| pixels.checked_mul(6))
            .ok_or_else(|| {
                Error::ResourceLimit("sample-minimum output bytes overflow usize".into())
            })?;
        let status_bytes = self.inner.spec.destination_width * self.inner.spec.destination_height;
        let known_peak_bytes = source_addressed_bytes
            .checked_add(destination_addressed_bytes)
            .and_then(|value| value.checked_add(status_bytes))
            .ok_or_else(|| {
                Error::ResourceLimit("sample-minimum known peak overflows usize".into())
            })?;

        let params = NativeParams {
            sources: sources.map(|source| source.as_ptr().cast()),
            source_widths: sources.map(|source| source.width()),
            source_heights: sources.map(|source| source.height()),
            source_row_strides: sources.map(|source| source.row_stride_bytes()),
            destination_to_source: self.inner.spec.destination_to_source,
            destination: destination.as_mut_ptr().cast(),
            destination_width: destination.width(),
            destination_height: destination.height(),
            destination_row_stride: destination.row_stride_bytes(),
            status,
            interpolation: self.inner.spec.interpolation as u32,
        };
        let mut event = ptr::null_mut();
        check(
            unsafe { cugeo_raster_sample_minimum_cuda_enqueue(&params, stream, &mut event) },
            "enqueue four-scene sample-minimum",
        )?;
        if event.is_null() {
            std::process::abort();
        }
        Ok(SampleMinimumExecution {
            event: CudaEvent::new(event, self.inner.context),
            context: self.inner.context,
            stream,
            _prepared: self.clone(),
            _sources: sources,
            _destination: destination,
            _status: PhantomData,
            receipt: SampleMinimumReceipt {
                backend: SampleMinimumBackend::CudaU16C3FourScene,
                scene_count: SAMPLE_MINIMUM_SCENE_COUNT,
                kernel_launches: SAMPLE_MINIMUM_SCENE_COUNT,
                source_addressed_bytes,
                output_logical_bytes,
                output_addressed_bytes: destination_addressed_bytes,
                status_bytes,
                intermediate_bytes: 0,
                scratch_bytes: 0,
                known_peak_bytes,
                foreign_device_bytes: 0,
                foreign_pinned_bytes: 0,
                host_to_device_transfer_bytes: 0,
                device_to_host_transfer_bytes: 0,
                device_to_device_transfer_bytes: 0,
                operation_allocation_count: 0,
                fallback: false,
                host_submission_time_ns: started.elapsed().as_nanos().min(u128::from(u64::MAX))
                    as u64,
                device_complete: false,
            },
        })
    }
}

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SampleMinimumBackend {
    CudaU16C3FourScene = 1,
}

impl SampleMinimumBackend {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CudaU16C3FourScene => "cuda-u16-c3-four-scene-sample-minimum",
        }
    }
}

/// Exact facts for one fused execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SampleMinimumReceipt {
    backend: SampleMinimumBackend,
    scene_count: usize,
    kernel_launches: usize,
    source_addressed_bytes: usize,
    output_logical_bytes: usize,
    output_addressed_bytes: usize,
    status_bytes: usize,
    intermediate_bytes: usize,
    scratch_bytes: usize,
    known_peak_bytes: usize,
    foreign_device_bytes: usize,
    foreign_pinned_bytes: usize,
    host_to_device_transfer_bytes: usize,
    device_to_host_transfer_bytes: usize,
    device_to_device_transfer_bytes: usize,
    operation_allocation_count: usize,
    fallback: bool,
    host_submission_time_ns: u64,
    device_complete: bool,
}

impl SampleMinimumReceipt {
    pub const fn backend(&self) -> SampleMinimumBackend {
        self.backend
    }

    pub const fn scene_count(&self) -> usize {
        self.scene_count
    }

    pub const fn kernel_launches(&self) -> usize {
        self.kernel_launches
    }

    pub const fn source_addressed_bytes(&self) -> usize {
        self.source_addressed_bytes
    }

    pub const fn output_logical_bytes(&self) -> usize {
        self.output_logical_bytes
    }

    pub const fn output_addressed_bytes(&self) -> usize {
        self.output_addressed_bytes
    }

    pub const fn status_bytes(&self) -> usize {
        self.status_bytes
    }

    pub const fn intermediate_bytes(&self) -> usize {
        self.intermediate_bytes
    }

    pub const fn scratch_bytes(&self) -> usize {
        self.scratch_bytes
    }

    pub const fn known_peak_bytes(&self) -> usize {
        self.known_peak_bytes
    }

    pub const fn foreign_device_bytes(&self) -> usize {
        self.foreign_device_bytes
    }

    pub const fn foreign_pinned_bytes(&self) -> usize {
        self.foreign_pinned_bytes
    }

    pub const fn host_to_device_transfer_bytes(&self) -> usize {
        self.host_to_device_transfer_bytes
    }

    pub const fn device_to_host_transfer_bytes(&self) -> usize {
        self.device_to_host_transfer_bytes
    }

    pub const fn device_to_device_transfer_bytes(&self) -> usize {
        self.device_to_device_transfer_bytes
    }

    pub const fn operation_allocation_count(&self) -> usize {
        self.operation_allocation_count
    }

    pub const fn fallback(&self) -> bool {
        self.fallback
    }

    pub const fn host_submission_time_ns(&self) -> u64 {
        self.host_submission_time_ns
    }

    pub const fn device_complete(&self) -> bool {
        self.device_complete
    }

    pub fn explain_json(&self) -> String {
        format!(
            concat!(
                "{{\"schema_version\":1,\"backend\":\"{}\",",
                "\"scene_count\":{},\"kernel_launches\":{},",
                "\"source_addressed_bytes\":{},\"output_logical_bytes\":{},",
                "\"output_addressed_bytes\":{},\"status_bytes\":{},",
                "\"intermediate_bytes\":{},\"scratch_bytes\":{},",
                "\"known_peak_bytes\":{},\"foreign_device_bytes\":{},",
                "\"foreign_pinned_bytes\":{},\"h2d_bytes\":{},",
                "\"d2h_bytes\":{},\"d2d_bytes\":{},",
                "\"operation_allocation_count\":{},\"fallback\":{},",
                "\"host_submission_time_ns\":{},\"device_complete\":{}}}"
            ),
            self.backend.as_str(),
            self.scene_count,
            self.kernel_launches,
            self.source_addressed_bytes,
            self.output_logical_bytes,
            self.output_addressed_bytes,
            self.status_bytes,
            self.intermediate_bytes,
            self.scratch_bytes,
            self.known_peak_bytes,
            self.foreign_device_bytes,
            self.foreign_pinned_bytes,
            self.host_to_device_transfer_bytes,
            self.device_to_host_transfer_bytes,
            self.device_to_device_transfer_bytes,
            self.operation_allocation_count,
            self.fallback,
            self.host_submission_time_ns,
            self.device_complete,
        )
    }
}

/// In-flight execution retaining every Rust view borrow and completion event.
pub struct SampleMinimumExecution<'a> {
    event: CudaEvent,
    context: usize,
    stream: usize,
    _prepared: SampleMinimumPrepared,
    _sources: [RasterView<'a>; SAMPLE_MINIMUM_SCENE_COUNT],
    _destination: RasterViewMut<'a>,
    _status: PhantomData<&'a mut [u8]>,
    receipt: SampleMinimumReceipt,
}

impl SampleMinimumExecution<'_> {
    pub const fn receipt(&self) -> SampleMinimumReceipt {
        self.receipt
    }

    pub const fn stream(&self) -> usize {
        self.stream
    }

    pub const fn context(&self) -> usize {
        self.context
    }

    pub fn query(&mut self) -> Result<bool> {
        if self.event.is_closed() {
            return Ok(true);
        }
        let complete = self.event.query("query sample-minimum completion")?;
        if complete {
            self.receipt.device_complete = true;
        }
        Ok(complete)
    }

    pub fn wait(&mut self) -> Result<()> {
        self.event.wait("wait for sample-minimum")?;
        self.receipt.device_complete = true;
        Ok(())
    }

    pub fn close(&mut self) -> Result<()> {
        self.event.close_current(
            "wait for sample-minimum",
            "destroy sample-minimum completion event",
        )?;
        self.receipt.device_complete = true;
        Ok(())
    }
}

fn addressed_bytes(view: &RasterView<'_>) -> usize {
    (view.height() - 1) * view.row_stride_bytes()
        + (view.width() - 1) * view.pixel_stride_bytes()
        + (view.bands() - 1) * view.band_stride_bytes()
        + view.dtype().size()
}

fn addressed_bytes_mut(view: &RasterViewMut<'_>) -> usize {
    (view.height() - 1) * view.row_stride_bytes()
        + (view.width() - 1) * view.pixel_stride_bytes()
        + (view.bands() - 1) * view.band_stride_bytes()
        + view.dtype().size()
}

fn validate_view_contract(
    sources: &[RasterView<'_>; SAMPLE_MINIMUM_SCENE_COUNT],
    destination: &RasterViewMut<'_>,
    status: *mut u8,
    status_extent: usize,
    spec: &SampleMinimumSpec,
) -> Result<()> {
    let supported = |dtype: DataType, bands: usize, residency: Residency, layout: Layout| {
        dtype == DataType::U16
            && bands == 3
            && residency == Residency::CudaDevice
            && matches!(layout, Layout::TightlyPackedBip | Layout::PitchedBip)
    };
    for (index, source) in sources.iter().enumerate() {
        if !supported(
            source.dtype(),
            source.bands(),
            source.residency(),
            source.layout(),
        ) {
            return Err(Error::Unsupported(format!(
                "sample-minimum source {index} must be CUDA UInt16 C3 pitched BIP"
            )));
        }
    }
    if !supported(
        destination.dtype(),
        destination.bands(),
        destination.residency(),
        destination.layout(),
    ) || destination.width() != spec.destination_width
        || destination.height() != spec.destination_height
    {
        return Err(Error::Unsupported(
            "sample-minimum destination must match the planned CUDA UInt16 C3 pitched-BIP shape"
                .into(),
        ));
    }
    let pixels = spec.destination_width * spec.destination_height;
    if status.is_null() || status_extent < pixels {
        return Err(Error::Buffer(format!(
            "sample-minimum status requires {pixels} bytes"
        )));
    }

    for source in sources {
        let start = source.as_ptr() as usize;
        start.checked_add(addressed_bytes(source)).ok_or_else(|| {
            Error::Buffer("sample-minimum source address range overflows usize".into())
        })?;
    }
    let destination_start = destination.as_ptr() as usize;
    destination_start
        .checked_add(addressed_bytes_mut(destination))
        .ok_or_else(|| {
            Error::Buffer("sample-minimum destination address range overflows usize".into())
        })?;
    let status_start = status as usize;
    status_start.checked_add(pixels).ok_or_else(|| {
        Error::Buffer("sample-minimum status address range overflows usize".into())
    })?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spec_rejects_nonfinite_and_empty_semantics() {
        let identity = [0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        assert!(SampleMinimumSpec::new(0, 1, [identity; 4], Interpolation::Nearest).is_err());
        let mut transforms = [identity; 4];
        transforms[2][3] = f64::NAN;
        assert!(SampleMinimumSpec::new(1, 1, transforms, Interpolation::Nearest).is_err());
    }

    #[test]
    fn receipt_names_zero_intermediate_and_no_fallback() {
        let receipt = SampleMinimumReceipt {
            backend: SampleMinimumBackend::CudaU16C3FourScene,
            scene_count: 4,
            kernel_launches: 4,
            source_addressed_bytes: 96,
            output_logical_bytes: 24,
            output_addressed_bytes: 24,
            status_bytes: 4,
            intermediate_bytes: 0,
            scratch_bytes: 0,
            known_peak_bytes: 124,
            foreign_device_bytes: 0,
            foreign_pinned_bytes: 0,
            host_to_device_transfer_bytes: 0,
            device_to_host_transfer_bytes: 0,
            device_to_device_transfer_bytes: 0,
            operation_allocation_count: 0,
            fallback: false,
            host_submission_time_ns: 1,
            device_complete: true,
        };
        let json = receipt.explain_json();
        assert!(json.contains("\"intermediate_bytes\":0"));
        assert!(json.contains("\"fallback\":false"));
        assert!(json.contains("\"foreign_device_bytes\":0"));
    }
}
