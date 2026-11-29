// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::{validate_qualified_nvtiff_source, NvTiffDecode, NvTiffPrepared, NvTiffSourceView};
use crate::cuda::current_context;
use crate::decode_sampling::{DecodeSamplingExecution, DecodeSamplingPrepared, DecodeStage};
use crate::io::Dataset;
use crate::memory_resource::MemoryResource;
use crate::{
    AffinePlan, ComputeReceipt, DecodeSamplingCompletion, DecodeSamplingIo, DecodeSamplingScratch,
    Error, Interpolation, ReadGeometry, ReadGeometryRequest, Result, SourceWindow,
};
use std::sync::Arc;

/// Native scalar TIFF sampling facts. Foreign codec allocation and transfer
/// totals remain unknown; scratch and output capacities describe caller views.
#[derive(Clone, Debug)]
pub struct NvTiffWindowReceipt {
    pub geometry: ReadGeometry,
    pub source_shape: [usize; 2],
    pub source: Option<SourceWindow>,
    pub scratch: DecodeSamplingScratch,
    pub context: usize,
    pub stream: usize,
    pub interpolation: Interpolation,
    pub completion: DecodeSamplingCompletion,
    pub compute: Option<ComputeReceipt>,
    pub destination_capacity_bytes: usize,
    pub status_capacity_bytes: usize,
    pub public_wait_count: u64,
}

/// Immutable full-image sampling plan with optional integer decoder binding.
/// Caller device allocations and the explicit stream outlive execution close.
pub struct NvTiffWindowPrepared {
    decoder: Option<NvTiffPrepared>,
    composition: DecodeSamplingPrepared,
    receipt: NvTiffWindowReceipt,
    creator_pid: u32,
    identity: crate::cuda::ContextIdentity,
    closed: bool,
    dataset: Arc<Dataset>,
}

pub struct NvTiffWindowExecution<'a> {
    composition: DecodeSamplingExecution<'a, NvTiffDecode>,
    receipt: NvTiffWindowReceipt,
    creator_pid: u32,
    _dataset: Arc<Dataset>,
}

impl DecodeStage for NvTiffDecode {
    type Receipt = ();
    fn receipt(&self) {}
    fn query(&mut self) -> Result<bool> {
        NvTiffDecode::query(self)
    }
    fn close(&mut self) -> Result<()> {
        NvTiffDecode::close(self)
    }
}

impl NvTiffWindowPrepared {
    /// Bind the already-open native source and validate its profile/geometry.
    /// Preparation and executions retain the same source, including when the
    /// requested window is wholly outside and no decoder is needed.
    /// No decoder slot is acquired until a contributing ROI is submitted.
    /// Optional device/pinned resources are validated even for outside windows
    /// and use the existing shared pool when decoding contributes.
    ///
    /// # Safety
    /// `stream` is valid in the current context, including default tokens.
    /// `ordinary_read` selects nearest ordinary-read semantics. The stream is retained
    /// through prepared close and completion of all returned executions.
    pub unsafe fn new(
        dataset: Arc<Dataset>,
        image_index: usize,
        request: ReadGeometryRequest,
        interpolation: Interpolation,
        stream: usize,
        ordinary_read: bool,
        resources: Option<(MemoryResource, MemoryResource)>,
    ) -> Result<Self> {
        if ordinary_read && interpolation != Interpolation::Nearest {
            return Err(Error::Unsupported(
                "ordinary TIFF sampling requires nearest interpolation".into(),
            ));
        }
        if interpolation != Interpolation::Nearest {
            super::validate_qualified_nvtiff_dataset(dataset.info())?;
            if image_index != 0 {
                return Err(Error::Unsupported(
                    "nvTIFF non-nearest sampling requires image 0/base IFD".into(),
                ));
            }
        }
        let source_view = NvTiffSourceView::image(Arc::clone(&dataset), image_index)?;
        validate_qualified_nvtiff_source(&source_view)?;
        let base = source_view.info()?;
        let dtype = base
            .legacy_dtype()
            .ok_or_else(|| Error::Unsupported("nvTIFF sample type is unqualified".into()))?;
        let sample_type = base
            .native_sample_type()
            .ok_or_else(|| Error::Unsupported("nvTIFF native sample type is unqualified".into()))?;
        let (width, height, bands) = (base.width(), base.height(), base.bands());
        if (request.image.width, request.image.height) != (width, height) {
            return Err(Error::InvalidArgument(
                "read geometry does not match TIFF image".into(),
            ));
        }
        let geometry =
            crate::io::normalize_sampling(request, interpolation, [1.0; 2], false, false)?;
        let map = geometry.destination_to_source.ok_or_else(|| {
            Error::InvalidArgument("empty read must bypass nonempty CUDA sampling".into())
        })?;
        let options = sample_type.read_warp_options(
            &geometry,
            interpolation,
            dataset.info().georeference().nodata(),
        )?;
        let [out_height, out_width] = geometry.output_shape;
        let plan = Arc::new(AffinePlan::new(
            width, height, out_width, out_height, bands, dtype, map, options,
        )?);
        let source = plan.source_window((0, 0), (out_width, out_height))?;
        let (scratch_width, scratch_height) = source.map_or((0, 0), |w| (w.width, w.height));
        let band_stride_bytes = if source.is_some() { dtype.size() } else { 0 };
        let pixel_stride_bytes = bands
            .checked_mul(band_stride_bytes)
            .ok_or_else(|| Error::ResourceLimit("TIFF sampling pixel size overflows".into()))?;
        let row_stride_bytes = scratch_width
            .checked_mul(pixel_stride_bytes)
            .ok_or_else(|| Error::ResourceLimit("TIFF sampling row size overflows".into()))?;
        let required_bytes = scratch_height
            .checked_mul(row_stride_bytes)
            .ok_or_else(|| Error::ResourceLimit("TIFF sampling scratch size overflows".into()))?;
        let scratch = DecodeSamplingScratch {
            width: scratch_width,
            height: scratch_height,
            bands,
            dtype,
            row_stride_bytes,
            pixel_stride_bytes,
            band_stride_bytes,
            required_bytes,
        };
        let context = current_context()?;
        crate::cuda::require_stream(context, stream)?;
        if let Some((device, pinned)) = &resources {
            super::validate_external_resources(device, pinned)?;
        }
        let composition = DecodeSamplingPrepared::new(
            Arc::clone(&plan),
            scratch,
            Some(crate::cuda::SourceRegion {
                window: source,
                bounds: [0.0, 0.0, width as f64, height as f64],
            }),
            context,
            None,
        )?;
        let decoder = if source.is_some() {
            Some(NvTiffPrepared::new_source(
                source_view,
                stream,
                None,
                resources,
            )?)
        } else {
            None
        };
        Ok(Self {
            dataset,
            decoder,
            composition,
            receipt: NvTiffWindowReceipt {
                geometry,
                source_shape: [height, width],
                source,
                scratch,
                context,
                stream,
                interpolation: plan.sampling(),
                completion: DecodeSamplingCompletion::Pending,
                compute: None,
                destination_capacity_bytes: 0,
                status_capacity_bytes: 0,
                public_wait_count: 0,
            },
            creator_pid: std::process::id(),
            identity: crate::cuda::ContextIdentity::capture()?,
            closed: false,
        })
    }

    /// Known requested payload for the existing raw sampler and optional decoder.
    /// Includes the retained AffinePlan once and each embedded execution body
    /// once. Outside windows reserve no C++ decode record; shared decoder-pool
    /// state is excluded for every window.
    /// This query performs no CUDA/context/SDK work and acquires no codec slot.
    pub fn record_cost(&self) -> Result<super::NvTiffRecordCost> {
        crate::process_affinity::require_creator_process(self.creator_pid, "nvTIFF sampling")?;
        if self.closed {
            return Err(Error::InvalidArgument(
                "TIFF sampling preparation is closed".into(),
            ));
        }
        let cpp_execution = self
            .decoder
            .as_ref()
            .map_or(0, |decoder| decoder.scalar_record_bytes);
        let cost = super::NvTiffRecordCost {
            prepared_identity: self as *const Self as usize,
            sampling_plan_identity: Arc::as_ptr(self.composition.sampling_plan()) as usize,
            prepared_bytes: std::mem::size_of::<Self>()
                + std::mem::size_of::<crate::cuda::OneInFlight>()
                    * (1 + usize::from(self.decoder.is_some())),
            sampling_plan_bytes: std::mem::size_of::<AffinePlan>(),
            execution_bytes: std::mem::size_of::<NvTiffWindowExecution<'static>>()
                .checked_add(cpp_execution)
                .ok_or_else(|| {
                    Error::ResourceLimit("nvTIFF sampling execution bytes overflow".into())
                })?,
        };
        cost.total_bytes()?;
        Ok(cost)
    }

    pub fn receipt(&self) -> &NvTiffWindowReceipt {
        &self.receipt
    }

    /// Enqueue integer decode into pitched BIP scratch, then shared sampling.
    ///
    /// # Safety
    /// All views are allocations in the preparation context, are disjoint
    /// where writable, and remain retained through successful execution close.
    pub unsafe fn enqueue<'a>(
        &mut self,
        io: DecodeSamplingIo,
    ) -> Result<NvTiffWindowExecution<'a>> {
        crate::process_affinity::require_creator_process(self.creator_pid, "nvTIFF sampling")?;
        if self.closed {
            return Err(Error::InvalidArgument(
                "TIFF sampling preparation is closed".into(),
            ));
        }
        self.identity.validate()?;
        let receipt = &self.receipt;
        self.composition.preflight(io, receipt.stream)?;
        let [_, w] = receipt.geometry.output_shape;
        if !crate::raster::is_pitched_bip(
            w,
            receipt.scratch.bands,
            io.destination_row_stride,
            io.destination_pixel_stride,
            io.destination_band_stride,
            receipt.scratch.dtype.size(),
        ) {
            return Err(Error::Unsupported(
                "nvTIFF sampled output requires pitched BIP storage".into(),
            ));
        }
        let lease = self.composition.acquire()?;
        let decoder = if let Some(window) = receipt.source {
            Some(
                self.decoder
                    .as_ref()
                    .expect("contributing ROI has decoder binding")
                    .enqueue(
                        Some([window.x, window.y, window.width, window.height]),
                        io.decode_scratch,
                        io.decode_scratch_extent,
                        window.width,
                        window.height,
                        receipt.scratch.bands,
                        io.decode_scratch_row_stride,
                        io.decode_scratch_pixel_stride,
                        io.decode_scratch_band_stride,
                        receipt.scratch.dtype as u32,
                        receipt.stream,
                    )?,
            )
        } else {
            None
        };
        let composition = self
            .composition
            .enqueue(decoder, io, receipt.stream, lease)?;
        let mut receipt = receipt.clone();
        receipt.destination_capacity_bytes = io.destination_extent;
        receipt.status_capacity_bytes = io.status_extent;
        Ok(NvTiffWindowExecution {
            _dataset: Arc::clone(&self.dataset),
            composition,
            receipt,
            creator_pid: self.creator_pid,
        })
    }

    pub fn close(&mut self) -> Result<()> {
        crate::process_affinity::require_creator_process(self.creator_pid, "nvTIFF sampling")?;
        if let Some(decoder) = self.decoder.as_mut() {
            decoder.close()?;
        }
        self.decoder.take();
        self.closed = true;
        Ok(())
    }
}

impl NvTiffWindowExecution<'_> {
    pub fn receipt(&self) -> NvTiffWindowReceipt {
        let mut receipt = self.receipt.clone();
        receipt.compute = Some(self.composition.compute.clone());
        receipt.completion = self.composition.completion;
        receipt.public_wait_count = self.composition.public_wait_count;
        receipt
    }
    pub fn query(&mut self) -> Result<bool> {
        crate::process_affinity::require_creator_process(self.creator_pid, "nvTIFF sampling")?;
        self.composition.query()
    }
    pub fn wait(&mut self) -> Result<()> {
        crate::process_affinity::require_creator_process(self.creator_pid, "nvTIFF sampling")?;
        self.composition.wait()
    }
    pub fn close(&mut self) -> Result<()> {
        crate::process_affinity::require_creator_process(self.creator_pid, "nvTIFF sampling")?;
        self.composition.close()
    }
}
