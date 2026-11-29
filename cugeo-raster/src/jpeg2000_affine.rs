// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Same-stream direct nvJPEG2000 decode followed by owned CUDA affine sampling.

use crate::band_selection::BandSelection;
use crate::cuda::{DecodeSamplingExecution, DecodeSamplingPrepared, DecodeStage};
use crate::jpeg2000::Jpeg2000Source;
use crate::jpeg2000_batch::BatchAvailability;
use crate::jpeg2000_pool::Pool;
use crate::jpeg2000_prepared::{
    Jpeg2000DestinationSpec, Jpeg2000ImageSpec, Jpeg2000PrepareOptions, Jpeg2000Selection,
};
use crate::layout_cuda::{CudaLayoutCopyExecution, CudaLayoutCopyPrepared};
use crate::nvjpeg2k::{
    Jpeg2000Execution, Jpeg2000ExecutionReceipt, Jpeg2000PrepareReceipt, Jpeg2000Prepared,
};
use crate::Jpeg2000Submission;
use crate::{AffinePlan, ComputeReceipt, Error, Result, Tile, WarpOptions, Window};
use crate::{DecodeSamplingCompletion, DecodeSamplingIo, DecodeSamplingScratch};
use std::sync::Arc;

#[derive(Clone, Debug)]
pub struct Jpeg2000AffinePlan {
    image: Jpeg2000ImageSpec,
    discard_levels: u32,
    selection: Option<Jpeg2000Selection>,
    affine: Arc<AffinePlan>,
    scratch: DecodeSamplingScratch,
    geometry: Option<crate::ReadGeometry>,
    region: Option<crate::cuda::SourceRegion>,
    selected_map: [f64; 6],
    destination_window: Option<crate::PixelWindow>,
}

#[derive(Clone, Debug)]
pub struct Jpeg2000AffinePrepareReceipt {
    pub decoder: Jpeg2000PrepareReceipt,
    pub scratch: DecodeSamplingScratch,
    pub sampled_scratch: Option<DecodeSamplingScratch>,
    pub destination_window: crate::PixelWindow,
    pub decode_required: bool,
    pub allocator_calls_may_block_host: bool,
    pub allocator_calls_may_synchronize_device: bool,
}

// Boxing the execution would add a heap allocation to every Rust submission.
#[allow(clippy::large_enum_variant)]
pub enum Jpeg2000AffineSubmission<'a> {
    Submitted(Jpeg2000AffineExecution<'a>),
    Busy(BatchAvailability),
}

#[derive(Clone, Debug)]
pub struct Jpeg2000AffineExecutionReceipt {
    pub decoder: Option<Jpeg2000ExecutionReceipt>,
    pub compute: ComputeReceipt,
    pub completion: DecodeSamplingCompletion,
    pub decode_scratch_capacity_bytes: usize,
    pub sampled_scratch_capacity_bytes: usize,
    pub band_map_upload_bytes: usize,
    pub gather_bytes: usize,
    pub destination_capacity_bytes: usize,
    pub status_capacity_bytes: usize,
    pub destination_validity_capacity_bytes: usize,
    pub fallback: bool,
    pub decoded_pixel_host_round_trip_bytes: u64,
    pub public_wait_count: u64,
    pub allocator_calls_may_block_host: bool,
    pub allocator_calls_may_synchronize_device: bool,
    pub geometry: Option<crate::ReadGeometry>,
    pub destination_window: crate::PixelWindow,
    pub discard_levels: u32,
    pub sampling_destination_to_source: [f64; 6],
    pub source_shape: [usize; 2],
    pub executed_interpolation: crate::Interpolation,
}

pub struct Jpeg2000AffinePrepared {
    plan: Arc<Jpeg2000AffinePlan>,
    decoder: Jpeg2000Prepared,
    composition: DecodeSamplingPrepared,
    receipt: Jpeg2000AffinePrepareReceipt,
    gather: Option<CudaLayoutCopyPrepared>,
}

pub struct Jpeg2000AffineExecution<'a> {
    gather: Option<CudaLayoutCopyExecution<'a>>,
    composition: DecodeSamplingExecution<'a, Jpeg2000Execution<'static>>,
    receipt: Jpeg2000AffineExecutionReceipt,
    _pool: Option<Pool>,
}

impl DecodeStage for Jpeg2000Execution<'_> {
    type Receipt = Jpeg2000ExecutionReceipt;
    fn receipt(&self) -> Self::Receipt {
        Jpeg2000Execution::receipt(self)
    }
    fn query(&mut self) -> Result<bool> {
        Jpeg2000Execution::query(self)
    }
    fn close(&mut self) -> Result<()> {
        Jpeg2000Execution::close(self)
    }
}

impl Jpeg2000AffinePlan {
    fn divisor(discard_levels: u32) -> Result<f64> {
        let divisor = 2f64.powi(i32::try_from(discard_levels).map_err(|_| {
            Error::Unsupported("JPEG2000 discard level cannot be represented".into())
        })?);
        if !divisor.is_finite() {
            return Err(Error::Unsupported(
                "JPEG2000 discard level cannot be represented in affine coordinates".into(),
            ));
        }
        Ok(divisor)
    }
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        image: Jpeg2000ImageSpec,
        destination_width: usize,
        destination_height: usize,
        destination_to_full_resolution: [f64; 6],
        options: WarpOptions,
        discard_levels: u32,
    ) -> Result<Self> {
        Self::build(
            image,
            destination_width,
            destination_height,
            destination_to_full_resolution,
            options,
            discard_levels,
            None,
            None,
        )
    }

    pub fn for_read(
        image: Jpeg2000ImageSpec,
        request: crate::ReadGeometryRequest,
        interpolation: crate::Interpolation,
        discard_levels: u32,
        nodata: Option<f64>,
        destination_window: Option<crate::PixelWindow>,
    ) -> Result<Self> {
        image.resolution_bounds(discard_levels)?;
        let divisor = Self::divisor(discard_levels)?;
        if (request.image.width, request.image.height) != (image.width(), image.height()) {
            return Err(Error::InvalidArgument(
                "read geometry does not match JPEG2000 image".into(),
            ));
        }
        let geometry =
            crate::io::normalize_sampling(request, interpolation, [1.0 / divisor; 2], false, true)?;
        let destination_window = destination_window
            .map(|window| geometry.destination_subwindow(window))
            .transpose()?;
        if destination_window.is_some_and(|window| {
            window
                .checked_end_x()
                .is_none_or(|end| end > crate::cuda::MAXIMUM_EXACT_HALF_INTEGER)
                || window
                    .checked_end_y()
                    .is_none_or(|end| end > crate::cuda::MAXIMUM_EXACT_HALF_INTEGER)
        }) {
            return Err(Error::InvalidArgument(
                "JPEG2000 destination window exceeds exact pixel-center range".into(),
            ));
        }
        let map = geometry.destination_to_source.ok_or_else(|| {
            Error::InvalidArgument("empty read must bypass nonempty CUDA sampling".into())
        })?;
        let options = crate::NativeSampleType::from(image.dtype()).read_warp_options(
            &geometry,
            interpolation,
            nodata,
        )?;
        Self::build(
            image,
            geometry.output_shape[1],
            geometry.output_shape[0],
            map,
            options,
            discard_levels,
            Some(geometry),
            destination_window,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn build(
        image: Jpeg2000ImageSpec,
        destination_width: usize,
        destination_height: usize,
        destination_to_full_resolution: [f64; 6],
        options: WarpOptions,
        discard_levels: u32,
        geometry: Option<crate::ReadGeometry>,
        destination_window: Option<crate::PixelWindow>,
    ) -> Result<Self> {
        let selected_bounds = image.resolution_bounds(discard_levels)?;
        let (selected_width, selected_height) = (selected_bounds.width(), selected_bounds.height());
        let divisor = Self::divisor(discard_levels)?;
        let reference = image.reference_grid();
        let mut selected_transform = destination_to_full_resolution.map(|value| value / divisor);
        selected_transform[0] +=
            reference.x_origin() as f64 / divisor - selected_bounds.x_origin() as f64;
        selected_transform[3] +=
            reference.y_origin() as f64 / divisor - selected_bounds.y_origin() as f64;
        let full = AffinePlan::new(
            selected_width,
            selected_height,
            destination_width,
            destination_height,
            image.components(),
            image.dtype(),
            selected_transform,
            options,
        )?;
        let source = if geometry
            .is_some_and(|geometry| geometry.coverage[2] == 0.0 || geometry.coverage[3] == 0.0)
        {
            None
        } else {
            let window = destination_window.unwrap_or(crate::PixelWindow {
                x: 0,
                y: 0,
                width: destination_width,
                height: destination_height,
            });
            full.source_window((window.x, window.y), (window.width, window.height))?
        };
        let selection = if source.is_none() {
            None
        } else if discard_levels == 0 {
            source
                .map(|source| {
                    Jpeg2000Selection::new(
                        image,
                        0,
                        Some(Window::new(
                            source.x,
                            source.y,
                            source.width,
                            source.height,
                        )?),
                    )
                })
                .transpose()?
        } else {
            Some(Jpeg2000Selection::new(image, discard_levels, None)?)
        };
        let region = geometry.map(|_| crate::cuda::SourceRegion {
            window: selection.map(|selection| {
                let w = selection.window();
                crate::SourceWindow {
                    x: w.x(),
                    y: w.y(),
                    width: w.width(),
                    height: w.height(),
                }
            }),
            bounds: [
                reference.x_origin() as f64 / divisor - selected_bounds.x_origin() as f64,
                reference.y_origin() as f64 / divisor - selected_bounds.y_origin() as f64,
                (reference.x_origin() as f64 + image.width() as f64) / divisor
                    - selected_bounds.x_origin() as f64,
                (reference.y_origin() as f64 + image.height() as f64) / divisor
                    - selected_bounds.y_origin() as f64,
            ],
        });
        let affine = if geometry.is_none() && discard_levels == 0 {
            let tile = Tile {
                destination_x: 0,
                destination_y: 0,
                destination_width,
                destination_height,
                source,
                estimated_bytes: 0,
            };
            Arc::new(full.local_plan(&tile)?.unwrap_or(full))
        } else {
            Arc::new(full)
        };
        let (width, height) = selection
            .map(|value| {
                let window = value.window();
                (window.width(), window.height())
            })
            .unwrap_or((0, 0));
        let band_stride_bytes = if selection.is_some() {
            image.dtype().size()
        } else {
            0
        };
        let pixel_stride_bytes = if selection.is_some() {
            image
                .components()
                .checked_mul(band_stride_bytes)
                .ok_or_else(|| {
                    Error::ResourceLimit("JPEG2000 affine pixel stride overflows".into())
                })?
        } else {
            0
        };
        let row_stride_bytes = width
            .checked_mul(pixel_stride_bytes)
            .ok_or_else(|| Error::ResourceLimit("JPEG2000 affine row stride overflows".into()))?;
        let required_bytes = row_stride_bytes
            .checked_mul(height)
            .ok_or_else(|| Error::ResourceLimit("JPEG2000 affine scratch size overflows".into()))?;
        Ok(Self {
            image,
            discard_levels,
            selection,
            affine,
            scratch: DecodeSamplingScratch {
                width,
                height,
                bands: image.components(),
                dtype: image.dtype(),
                row_stride_bytes,
                pixel_stride_bytes,
                band_stride_bytes,
                required_bytes,
            },
            geometry,
            region,
            selected_map: selected_transform,
            destination_window,
        })
    }

    pub const fn image(&self) -> Jpeg2000ImageSpec {
        self.image
    }

    pub const fn discard_levels(&self) -> u32 {
        self.discard_levels
    }

    pub const fn scratch(&self) -> DecodeSamplingScratch {
        self.scratch
    }

    pub const fn decode_required(&self) -> bool {
        self.selection.is_some()
    }

    pub fn destination_shape(&self) -> (usize, usize, usize) {
        let window = self.destination_window();
        (window.height, window.width, self.image.components())
    }

    /// Executed local output rectangle in the globally normalized destination.
    pub fn destination_window(&self) -> crate::PixelWindow {
        self.destination_window.unwrap_or_else(|| {
            let (height, width, _) = self.affine.destination_shape();
            crate::PixelWindow {
                x: 0,
                y: 0,
                width,
                height,
            }
        })
    }

    pub const fn geometry(&self) -> Option<crate::ReadGeometry> {
        self.geometry
    }

    pub(crate) const fn selection(&self) -> Option<Jpeg2000Selection> {
        self.selection
    }

    pub(crate) const fn source_region(&self) -> Option<crate::cuda::SourceRegion> {
        self.region
    }

    pub fn sampling_destination_to_source(&self) -> [f64; 6] {
        self.selected_map
    }

    pub fn executed_interpolation(&self) -> crate::Interpolation {
        self.affine.sampling()
    }

    pub fn source_shape(&self) -> [usize; 2] {
        let bounds = self
            .image
            .resolution_bounds(self.discard_levels)
            .expect("validated selected grid");
        [bounds.height(), bounds.width()]
    }
}

impl Jpeg2000Source {
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_affine_device(
        &self,
        decode_options: Jpeg2000PrepareOptions,
        destination_width: usize,
        destination_height: usize,
        destination_to_full_resolution: [f64; 6],
        warp_options: WarpOptions,
        discard_levels: u32,
        indexes: Option<&[u32]>,
    ) -> Result<Jpeg2000AffinePrepared> {
        require_unselected_decoder(&decode_options)?;
        let affine_plan = |image| {
            Jpeg2000AffinePlan::new(
                image,
                destination_width,
                destination_height,
                destination_to_full_resolution,
                warp_options,
                discard_levels,
            )
            .map(Arc::new)
        };
        let (decoder, plan) = if self.native_grid_only {
            let plan = affine_plan(self.info().image_spec()?)?;
            require_native_grid(
                self.info(),
                destination_to_full_resolution,
                [destination_height, destination_width],
                discard_levels,
                warp_options.source_nodata.is_some(),
            )?;
            (self.prepare_device(decode_options, None)?, plan)
        } else {
            let decoder = self.prepare_device(decode_options, None)?;
            let plan = affine_plan(decoder.image())?;
            (decoder, plan)
        };
        Self::finish_sampling_preparation(decoder, plan, indexes)
    }

    pub fn prepare_window_device(
        &self,
        decode_options: Jpeg2000PrepareOptions,
        request: crate::ReadGeometryRequest,
        interpolation: crate::Interpolation,
        discard_levels: u32,
        nodata: Option<f64>,
        destination_window: Option<crate::PixelWindow>,
        indexes: Option<&[u32]>,
    ) -> Result<Jpeg2000AffinePrepared> {
        require_unselected_decoder(&decode_options)?;
        let plan = Arc::new(Jpeg2000AffinePlan::for_read(
            self.info().image_spec()?,
            request,
            interpolation,
            discard_levels,
            nodata,
            destination_window,
        )?);
        if self.native_grid_only {
            let geometry = plan
                .geometry
                .expect("ordinary window plan retains geometry");
            let map = geometry
                .destination_to_source
                .expect("nonempty window plan retains map");
            require_native_grid(
                self.info(),
                map,
                geometry.output_shape,
                discard_levels,
                geometry.fill_value.is_some() || nodata.is_some(),
            )?;
        }
        let decoder = self.prepare_device(decode_options, None)?;
        Self::finish_sampling_preparation(decoder, plan, indexes)
    }

    fn finish_sampling_preparation(
        decoder: Jpeg2000Prepared,
        plan: Arc<Jpeg2000AffinePlan>,
        indexes: Option<&[u32]>,
    ) -> Result<Jpeg2000AffinePrepared> {
        let window = plan.destination_window();
        let dtype = plan.affine.dtype;
        let bands = BandSelection::new(
            plan.image.components(),
            indexes,
            window.width,
            window.height,
            dtype,
            usize::MAX,
        )?;
        let composition = DecodeSamplingPrepared::new(
            Arc::clone(&plan.affine),
            plan.scratch,
            plan.region,
            decoder.context(),
            plan.destination_window,
        )?;
        let (sampled_scratch, gather) = if !bands.is_identity() {
            let components = plan.image.components();
            let item = dtype.size();
            let pixel = components * item;
            let scratch = DecodeSamplingScratch {
                width: window.width,
                height: window.height,
                bands: components,
                dtype,
                row_stride_bytes: window.width * pixel,
                pixel_stride_bytes: pixel,
                band_stride_bytes: item,
                required_bytes: bands.source_payload_bytes(),
            };
            let gather = CudaLayoutCopyPrepared::with_selection(
                decoder.context(),
                window.width,
                window.height,
                dtype,
                bands,
            )?;
            (Some(scratch), Some(gather))
        } else {
            (None, None)
        };
        let receipt = Jpeg2000AffinePrepareReceipt {
            decoder: decoder.receipt(),
            scratch: plan.scratch(),
            sampled_scratch,
            destination_window: window,
            decode_required: plan.decode_required(),
            allocator_calls_may_block_host: true,
            allocator_calls_may_synchronize_device: true,
        };
        Ok(Jpeg2000AffinePrepared {
            plan,
            decoder,
            composition,
            receipt,
            gather,
        })
    }
}

fn require_native_grid(
    image: &crate::Jpeg2000Info,
    map: [f64; 6],
    shape: [usize; 2],
    discard: u32,
    changes_samples: bool,
) -> Result<()> {
    let [x, xx, xy, y, yx, yy] = map;
    if discard != 0
        || changes_samples
        || [xx, xy, yx, yy] != [1.0, 0.0, 0.0, 1.0]
        || x < 0.0
        || y < 0.0
        || x.fract() != 0.0
        || y.fract() != 0.0
        || x + shape[1] as f64 > image.width as f64
        || y + shape[0] as f64 > image.height as f64
    {
        return Err(Error::Unsupported(
            "SAFE auxiliary images require an unmodified native-grid window".into(),
        ));
    }
    Ok(())
}

fn require_unselected_decoder(options: &Jpeg2000PrepareOptions) -> Result<()> {
    crate::jpeg2000_prepared::require_unselected_sampling_decoder(options.band_indexes().is_some())
}

impl Jpeg2000AffinePrepared {
    pub(crate) fn record_cost(
        &self,
        source: &Jpeg2000Source,
    ) -> Result<crate::jpeg2000::mask_lanes::RecordCost> {
        let mut cost = self.decoder.record_cost(source)?;
        cost.plan_identity = Arc::as_ptr(&self.plan) as usize;
        cost.plan_bytes = std::mem::size_of::<Jpeg2000AffinePlan>();
        cost.sampling_plan_identity = Arc::as_ptr(&self.plan.affine) as usize;
        cost.sampling_plan_bytes = std::mem::size_of::<AffinePlan>();
        cost.prepared_bytes = cost
            .prepared_bytes
            .checked_sub(std::mem::size_of::<Jpeg2000Prepared>())
            .and_then(|bytes| bytes.checked_add(std::mem::size_of::<Self>()))
            .and_then(|bytes| bytes.checked_add(std::mem::size_of::<crate::cuda::OneInFlight>()))
            .ok_or_else(|| {
                Error::ResourceLimit("JPEG2000 affine prepared record bytes overflow size_t".into())
            })?;
        cost.execution_bytes = cost
            .execution_bytes
            .checked_sub(std::mem::size_of::<Jpeg2000Execution<'static>>())
            .and_then(|bytes| {
                bytes.checked_add(std::mem::size_of::<Jpeg2000AffineExecution<'static>>())
            })
            .ok_or_else(|| {
                Error::ResourceLimit(
                    "JPEG2000 affine execution record bytes overflow size_t".into(),
                )
            })?;
        if !self.plan.decode_required() {
            // No decoder execution record is constructed for an empty source ROI.
            cost.execution_bytes = std::mem::size_of::<Jpeg2000AffineExecution<'static>>();
        }
        Ok(cost)
    }

    pub(crate) fn decoder(&self) -> &Jpeg2000Prepared {
        &self.decoder
    }

    pub fn plan(&self) -> &Arc<Jpeg2000AffinePlan> {
        &self.plan
    }

    pub fn receipt(&self) -> &Jpeg2000AffinePrepareReceipt {
        &self.receipt
    }

    pub(crate) fn output_bands(&self) -> usize {
        self.gather
            .as_ref()
            .map_or(self.plan.image.components(), CudaLayoutCopyPrepared::bands)
    }

    pub const fn context(&self) -> usize {
        self.decoder.context()
    }

    pub const fn stream(&self) -> usize {
        self.decoder.stream()
    }

    pub fn close(&mut self) -> Result<()> {
        self.decoder.close()
    }

    /// Submit decode, sampling and any final band gather on the caller stream.
    ///
    /// # Safety
    /// All pointers must describe device allocations in the captured context
    /// and their owners must outlive successful execution close.
    pub unsafe fn enqueue<'a>(
        &mut self,
        mut io: DecodeSamplingIo,
        stream: usize,
    ) -> Result<Jpeg2000AffineSubmission<'a>> {
        use crate::memory::{Layout, Residency};
        use crate::{RasterView, RasterViewMut};

        self.decoder.require_acquisitions()?;
        let destination_capacity = io.destination_extent;
        let gather_io =
            if let (Some(gather), Some(scratch)) = (&self.gather, self.receipt.sampled_scratch) {
                let output = RasterViewMut::from_raw(
                    io.destination.cast(),
                    io.destination_extent,
                    scratch.width,
                    scratch.height,
                    gather.bands(),
                    io.destination_row_stride,
                    io.destination_pixel_stride,
                    io.destination_band_stride,
                    scratch.dtype,
                    Residency::CudaDevice,
                )?;
                if !matches!(
                    output.layout(),
                    Layout::TightlyPackedBip
                        | Layout::PitchedBip
                        | Layout::TightlyPackedBsq
                        | Layout::PitchedBsq
                        | Layout::SingleBandPacked
                ) {
                    return Err(Error::Unsupported(
                        "selected affine output requires BIP or BSQ".into(),
                    ));
                }
                crate::layout_cuda::validate_device_span(
                    output.as_ptr(),
                    output.extent_bytes(),
                    self.context(),
                    "selected affine destination",
                )?;
                let input = RasterView::from_raw(
                    io.sampled_scratch.cast(),
                    io.sampled_scratch_extent,
                    scratch.width,
                    scratch.height,
                    scratch.bands,
                    scratch.row_stride_bytes,
                    scratch.pixel_stride_bytes,
                    scratch.band_stride_bytes,
                    scratch.dtype,
                    Residency::CudaDevice,
                )?;
                io.destination = io.sampled_scratch;
                io.destination_extent = io.sampled_scratch_extent;
                io.destination_row_stride = scratch.row_stride_bytes;
                io.destination_pixel_stride = scratch.pixel_stride_bytes;
                io.destination_band_stride = scratch.band_stride_bytes;
                Some((gather, input, output))
            } else if io.sampled_scratch.is_null() && io.sampled_scratch_extent == 0 {
                None
            } else {
                return Err(Error::InvalidArgument(
                    "unselected affine output requires empty sampled scratch".into(),
                ));
            };
        self.composition.preflight(io, stream)?;
        let lease = self.composition.acquire()?;
        let decoder = if let Some(selection) = self.plan.selection {
            let scratch_spec = Jpeg2000DestinationSpec::new(
                self.plan.scratch.width,
                self.plan.scratch.height,
                self.plan.scratch.bands,
                self.plan.scratch.dtype,
                io.decode_scratch_row_stride,
                io.decode_scratch_pixel_stride,
                io.decode_scratch_band_stride,
                io.decode_scratch_extent,
            )?;
            let decoder = self.decoder.enqueue_raw(
                selection,
                scratch_spec,
                io.decode_scratch.cast::<u8>(),
                stream,
            )?;
            let decoder = match decoder {
                Jpeg2000Submission::Submitted(decoder) => decoder,
                Jpeg2000Submission::Busy(available) => {
                    return Ok(Jpeg2000AffineSubmission::Busy(available))
                }
            };
            Some(decoder)
        } else {
            None
        };
        let composition = self.composition.enqueue(decoder, io, stream, lease)?;
        let gather = gather_io
            .map(|(gather, input, output)| gather.enqueue(input, output, stream))
            .transpose()?;
        let decoder_receipt = composition.decoder_receipt();
        let compute = composition.compute.clone();
        let gather_receipt = gather.as_ref().map(CudaLayoutCopyExecution::receipt);
        Ok(Jpeg2000AffineSubmission::Submitted(
            Jpeg2000AffineExecution {
                composition,
                gather,
                receipt: Jpeg2000AffineExecutionReceipt {
                    decoder: decoder_receipt,
                    compute,
                    completion: DecodeSamplingCompletion::Pending,
                    decode_scratch_capacity_bytes: io.decode_scratch_extent,
                    sampled_scratch_capacity_bytes: io.sampled_scratch_extent,
                    band_map_upload_bytes: gather_receipt
                        .map_or(0, |receipt| receipt.host_to_device_transfer_bytes()),
                    gather_bytes: gather_receipt.map_or(0, |receipt| receipt.output_bytes()),
                    destination_capacity_bytes: destination_capacity,
                    status_capacity_bytes: io.status_extent,
                    destination_validity_capacity_bytes: io.destination_validity_extent,
                    fallback: false,
                    decoded_pixel_host_round_trip_bytes: 0,
                    public_wait_count: 0,
                    allocator_calls_may_block_host: true,
                    allocator_calls_may_synchronize_device: true,
                    geometry: self.plan.geometry,
                    destination_window: self.plan.destination_window(),
                    discard_levels: self.plan.discard_levels,
                    sampling_destination_to_source: self.plan.sampling_destination_to_source(),
                    source_shape: self.plan.source_shape(),
                    executed_interpolation: self.plan.executed_interpolation(),
                },
                _pool: Some(self.decoder.pool()?.clone()),
            },
        ))
    }
}

impl Jpeg2000AffineExecution<'_> {
    pub fn receipt(&self) -> Jpeg2000AffineExecutionReceipt {
        let mut receipt = self.receipt.clone();
        receipt.decoder = self.composition.decoder_receipt();
        receipt.compute = self.composition.compute.clone();
        if receipt.completion == DecodeSamplingCompletion::Failed {
            receipt.public_wait_count = self.composition.public_wait_count;
            return receipt;
        }
        receipt.completion = self.composition.completion;
        if receipt.completion == DecodeSamplingCompletion::Complete
            && self
                .gather
                .as_ref()
                .is_some_and(|gather| !gather.receipt().device_complete())
        {
            receipt.completion = DecodeSamplingCompletion::Pending;
        }
        receipt.public_wait_count = self.composition.public_wait_count;
        receipt
    }

    pub fn query(&mut self) -> Result<bool> {
        if let Some(pool) = &self._pool {
            pool.require_process()?;
        }
        if !self.composition.query()? {
            return Ok(false);
        }
        let result = self
            .gather
            .as_mut()
            .map_or(Ok(true), CudaLayoutCopyExecution::query);
        if result.is_err() {
            self.receipt.completion = DecodeSamplingCompletion::Failed;
        }
        result
    }

    pub fn wait(&mut self) -> Result<()> {
        if let Some(pool) = &self._pool {
            pool.require_process()?;
        }
        let Some(gather) = self.gather.as_mut() else {
            return self.composition.wait();
        };
        self.composition.public_wait_count = self.composition.public_wait_count.saturating_add(1);
        let result = gather.wait().and_then(|()| {
            if self.composition.query()? {
                Ok(())
            } else {
                Err(Error::Internal(
                    "band gather completed before same-stream sampling".into(),
                ))
            }
        });
        if result.is_err() {
            self.receipt.completion = DecodeSamplingCompletion::Failed;
        }
        result
    }

    pub fn close(&mut self) -> Result<()> {
        if let Some(pool) = &self._pool {
            pool.require_process()?;
        }
        if let Some(gather) = &mut self.gather {
            gather.release()?;
        }
        self.composition.close()?;
        self._pool.take();
        Ok(())
    }
}

impl Drop for Jpeg2000AffineExecution<'_> {
    fn drop(&mut self) {
        if self.close().is_err() {
            std::process::abort();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Interpolation, Jpeg2000ReferenceGrid};

    fn image(width: usize, height: usize) -> Jpeg2000ImageSpec {
        Jpeg2000ImageSpec::new(
            Jpeg2000ReferenceGrid::new(0, 0, width, height).unwrap(),
            1,
            16,
            6,
        )
        .unwrap()
    }

    fn request(
        image: Jpeg2000ImageSpec,
        window: [f64; 4],
        shape: [usize; 2],
        boundless: bool,
    ) -> crate::ReadGeometryRequest {
        crate::ReadGeometryRequest {
            window,
            image: crate::RasterExtent::new(image.width(), image.height()).unwrap(),
            output_shape: Some(shape),
            boundless,
            fill_value: None,
        }
    }

    #[test]
    fn rust_sampling_rejects_nested_decoder_indexes_before_cuda_preparation() {
        use crate::{Jpeg2000BackendPolicy, Jpeg2000ScratchLimit};
        let source = Jpeg2000Source::open("tests/data/jpeg2000/geojp2_u16_c3.jp2").unwrap();
        let image = source.info().image_spec().unwrap();
        let decode = Jpeg2000PrepareOptions::new(
            1,
            0,
            Jpeg2000BackendPolicy::DirectNvJpeg2000,
            1 << 20,
            Jpeg2000ScratchLimit::Unknown,
            Jpeg2000ScratchLimit::Unknown,
        )
        .unwrap();
        let warp = WarpOptions {
            nodata_policy: crate::warp::NodataPolicy::AnyBand,
            invalid_output_policy: crate::warp::InvalidOutputPolicy::Fill,
            interpolation: Interpolation::Nearest,
            source_nodata: None,
            output_fill: 0.0,
        };
        for indexes in [&[1, 2, 3][..], &[3, 1, 3], &[1]] {
            let selected = decode.clone().with_band_indexes(indexes).unwrap();
            let results = [
                source.prepare_affine_device(
                    selected.clone(),
                    40,
                    28,
                    [0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                    warp,
                    0,
                    None,
                ),
                source.prepare_window_device(
                    selected,
                    request(image, [0.0, 0.0, 40.0, 28.0], [28, 40], false),
                    Interpolation::Nearest,
                    0,
                    None,
                    None,
                    None,
                ),
            ];
            for result in results {
                assert!(matches!(result, Err(Error::InvalidArgument(message))
                    if message == "JPEG2000 sampling requires an unselected decoder"));
            }
        }
    }

    #[test]
    #[ignore = "requires CUDA/nvJPEG2000; tools/test-jpeg2000-direct.sh"]
    fn safe_tci_native_preparation_rejects_grid_changes() {
        use crate::codec_test_support::TestStream;
        use crate::warp::{InvalidOutputPolicy, NodataPolicy};
        use crate::{Jpeg2000BackendPolicy, Jpeg2000ScratchLimit};
        use crate::{Sentinel2AssetKind, Sentinel2Product};

        let stream = TestStream::non_blocking();
        let context = crate::cuda::current_context().unwrap();
        let options = Jpeg2000PrepareOptions::new(
            context,
            stream.raw(),
            Jpeg2000BackendPolicy::DirectNvJpeg2000,
            1 << 20,
            Jpeg2000ScratchLimit::Unknown,
            Jpeg2000ScratchLimit::Unknown,
        )
        .unwrap();
        let warp = WarpOptions {
            interpolation: Interpolation::Nearest,
            source_nodata: None,
            output_fill: 0.0,
            nodata_policy: NodataPolicy::AnyBand,
            invalid_output_policy: InvalidOutputPolicy::Fill,
        };
        let identity = [0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        for level in ["L1C", "L2A"] {
            let product = Sentinel2Product::open(format!(
                "tests/data/sentinel2_safe/SUBDATASETS/{level}.SAFE"
            ))
            .unwrap();
            let asset = product
                .open_asset(Sentinel2AssetKind::Tci, Some(10))
                .unwrap();
            let source = asset.source();
            let image = source.info().image_spec().unwrap();
            for (label, x, pixel_size) in [
                ("scale", 0.0, 2.0),
                ("fractional shift", 0.5, 1.0),
                ("negative origin", -1.0, 1.0),
                ("past edge", (image.width() - 1) as f64, 1.0),
            ] {
                let map = [x, pixel_size, 0.0, 0.0, 0.0, pixel_size];
                let result =
                    source.prepare_affine_device(options.clone(), 10, 10, map, warp, 0, None);
                assert!(
                    matches!(result, Err(Error::Unsupported(_))),
                    "{level} affine {label}"
                );
            }
            let masked = WarpOptions {
                source_nodata: Some(0.0),
                ..warp
            };
            let result =
                source.prepare_affine_device(options.clone(), 10, 10, identity, masked, 0, None);
            assert!(
                matches!(result, Err(Error::Unsupported(_))),
                "{level} affine source nodata"
            );
            for (label, window, shape, boundless, nodata) in [
                ("resized", [0.0, 0.0, 20.0, 10.0], [5, 10], false, None),
                ("boundless", [-2.0, 0.0, 20.0, 10.0], [10, 20], true, None),
                (
                    "fractional shift",
                    [0.5, 0.0, 20.0, 10.0],
                    [10, 20],
                    false,
                    None,
                ),
                (
                    "source nodata",
                    [0.0, 0.0, 20.0, 10.0],
                    [10, 20],
                    false,
                    Some(0.0),
                ),
            ] {
                let result = source.prepare_window_device(
                    options.clone(),
                    request(image, window, shape, boundless),
                    Interpolation::Nearest,
                    0,
                    nodata,
                    None,
                    None,
                );
                assert!(
                    matches!(result, Err(Error::Unsupported(_))),
                    "{level} window {label}"
                );
            }
        }

        let mut source = Jpeg2000Source::open("tests/data/jpeg2000/raw_u8_c4_tiled.j2k").unwrap();
        source.native_grid_only = true;
        let result = source.prepare_affine_device(options.clone(), 10, 10, identity, warp, 1, None);
        assert!(
            matches!(result, Err(Error::Unsupported(_))),
            "affine discard on a native-grid-only source"
        );
        let image = source.info().image_spec().unwrap();
        let result = source.prepare_window_device(
            options.clone(),
            request(image, [0.0, 0.0, 10.0, 10.0], [10, 10], false),
            Interpolation::Nearest,
            1,
            None,
            None,
            None,
        );
        assert!(
            matches!(result, Err(Error::Unsupported(_))),
            "window discard on a native-grid-only source"
        );
        let mut prepared = source.prepare_device(options, None).unwrap();
        let image = prepared.image();
        let reduced = Jpeg2000Selection::new(image, 1, None).unwrap();
        let window = reduced.window();
        let extent = window.width() * window.height() * image.components();
        let mut output = crate::layout_cuda::CudaBipAllocationPlan::new(
            context,
            window.width(),
            window.height(),
            image.components(),
            image.dtype(),
            1,
            extent,
        )
        .unwrap()
        .allocate()
        .unwrap();
        let mut destination = output.as_view_mut();
        let result = unsafe { prepared.enqueue(reduced, &mut destination, stream.raw()) };
        assert!(
            matches!(result, Err(Error::Unsupported(_))),
            "direct discard on a native-grid-only source"
        );
        prepared.close().unwrap();
    }

    #[test]
    #[ignore = "requires CUDA/nvJPEG2000; tools/test-jpeg2000-direct.sh"]
    fn selected_affine_checks_scratch_drains_failure_and_observes_gather() {
        use crate::codec_test_support::{cuda_ok, DeviceAllocation, TestStream};
        use crate::{Jpeg2000BackendPolicy, Jpeg2000ScratchLimit};
        use std::ffi::{c_int, c_void};

        extern "C" {
            fn cudaSetDevice(device: c_int) -> c_int;
            fn cudaMemset(pointer: *mut c_void, value: c_int, bytes: usize) -> c_int;
            fn cugeo_raster_layout_cuda_test_inject_allocation_status(status: c_int);
        }

        cuda_ok(unsafe { cudaSetDevice(0) }, "cudaSetDevice");
        let context = crate::cuda::current_context().unwrap();
        let stream = TestStream::non_blocking();
        let options = Jpeg2000PrepareOptions::new(
            context,
            stream.raw(),
            Jpeg2000BackendPolicy::DirectNvJpeg2000,
            1 << 20,
            Jpeg2000ScratchLimit::Unknown,
            Jpeg2000ScratchLimit::Unknown,
        )
        .unwrap();
        let source = Jpeg2000Source::open("tests/data/jpeg2000/raw_u8_c4_tiled.j2k").unwrap();
        let (width, height) = (23, 19);
        let indexes = [4, 1, 2, 4];
        let mut prepared = source
            .prepare_affine_device(
                options,
                width,
                height,
                [0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                WarpOptions {
                    interpolation: Interpolation::Nearest,
                    source_nodata: None,
                    output_fill: 0.0,
                    nodata_policy: crate::warp::NodataPolicy::AnyBand,
                    invalid_output_policy: crate::warp::InvalidOutputPolicy::Fill,
                },
                0,
                Some(&indexes),
            )
            .unwrap();
        let scratch = prepared.receipt().scratch;
        let sampled = prepared.receipt().sampled_scratch.unwrap();
        let decode = DeviceAllocation::new(scratch.required_bytes);
        let intermediate = DeviceAllocation::new(sampled.required_bytes);
        let row = (width + 3) * indexes.len();
        let output = DeviceAllocation::new(row * height);
        let status = DeviceAllocation::new(width * height);
        for allocation in [&output, &status] {
            cuda_ok(
                unsafe { cudaMemset(allocation.pointer, 0xa5, allocation.bytes) },
                "cudaMemset",
            );
        }
        cuda_ok(
            unsafe { crate::cuda::synchronize(std::ptr::null_mut()) },
            "synchronize sentinel initialization",
        );
        let io = DecodeSamplingIo {
            sampled_scratch: intermediate.pointer,
            sampled_scratch_extent: intermediate.bytes,
            decode_scratch: decode.pointer,
            decode_scratch_extent: decode.bytes,
            decode_scratch_row_stride: scratch.row_stride_bytes,
            decode_scratch_pixel_stride: scratch.pixel_stride_bytes,
            decode_scratch_band_stride: scratch.band_stride_bytes,
            destination: output.pointer,
            destination_extent: output.bytes,
            destination_row_stride: row,
            destination_pixel_stride: indexes.len(),
            destination_band_stride: 1,
            status: status.pointer.cast(),
            status_extent: status.bytes,
            destination_validity: std::ptr::null_mut(),
            destination_validity_extent: 0,
        };
        let short = DecodeSamplingIo {
            sampled_scratch_extent: intermediate.bytes - 1,
            ..io
        };
        let rejected = unsafe { prepared.enqueue(short, stream.raw()) };
        assert!(matches!(rejected, Err(Error::Buffer(_))));
        let mut actual = vec![0; output.bytes];
        let mut status_bytes = vec![0; status.bytes];
        output.copy_to(&mut actual);
        status.copy_to(&mut status_bytes);
        assert!(actual
            .iter()
            .chain(&status_bytes)
            .all(|&value| value == 0xa5));

        // This allocation belongs to the gather, after decode and sampling submit.
        unsafe { cugeo_raster_layout_cuda_test_inject_allocation_status(2) };
        let failed = unsafe { prepared.enqueue(io, stream.raw()) };
        assert!(matches!(failed, Err(Error::ResourceLimit(_))));
        output.copy_to(&mut actual);
        status.copy_to(&mut status_bytes);
        assert!(actual.iter().all(|&value| value == 0xa5));
        assert!(status_bytes.iter().all(|&value| value == 0));

        let original = std::fs::read("tests/data/jpeg2000/raw_u8_c4_tiled.oracle.bip").unwrap();
        let mut expected = vec![0xa5; output.bytes];
        for y in 0..height {
            for x in 0..width {
                for (band, &source_band) in indexes.iter().enumerate() {
                    expected[y * row + x * indexes.len() + band] =
                        original[(y * 130 + x) * 4 + source_band as usize - 1];
                }
            }
        }
        for query in [true, false] {
            let Jpeg2000AffineSubmission::Submitted(mut execution) =
                (unsafe { prepared.enqueue(io, stream.raw()) }).unwrap()
            else {
                panic!("affine preparation remained busy after failure");
            };
            if query {
                while !execution.composition.query().unwrap() {
                    std::thread::yield_now();
                }
                assert_eq!(
                    execution.receipt().completion,
                    DecodeSamplingCompletion::Pending
                );
                while !execution.query().unwrap() {
                    std::thread::yield_now();
                }
            } else {
                execution.wait().unwrap();
            }
            assert_eq!(
                execution.receipt().completion,
                DecodeSamplingCompletion::Complete
            );
            assert!(execution
                .gather
                .as_ref()
                .unwrap()
                .receipt()
                .device_complete());
            output.copy_to(&mut actual);
            assert_eq!(actual, expected);
            execution.close().unwrap();
        }
    }

    #[test]
    fn destination_subwindow_keeps_global_source_index_phase() {
        let image = image(32, 16);
        let request = request(image, [0.0, 0.0, 32.0, 16.0], [16, 31], false);
        let window = crate::PixelWindow::new(9, 0, 10, 16).unwrap();
        let plan = Jpeg2000AffinePlan::for_read(
            image,
            request,
            Interpolation::Nearest,
            0,
            None,
            Some(window),
        )
        .unwrap();
        assert_eq!(plan.destination_window(), window);
        assert_eq!(plan.destination_shape(), (16, 10, 1));
        assert_eq!(plan.geometry().unwrap().output_shape, [16, 31]);
        assert_eq!(plan.affine.destination_shape(), (16, 31, 1));
        let map = plan.sampling_destination_to_source();
        assert_eq!(map, [0.0, 32.0 / 31.0, 0.0, 0.0, 0.0, 1.0]);
        let global_column = window.x + 6;
        assert_eq!(
            (map[0] + map[1] * (global_column as f64 + 0.5)).floor(),
            16.0
        );
        let roi = plan.selection().unwrap().window();
        assert_eq!(
            (roi.x(), roi.y(), roi.width(), roi.height()),
            (9, 0, 11, 16)
        );
    }

    #[test]
    fn destination_subwindow_all_outside_skips_decode_inside_mixed_request() {
        let image = image(32, 16);
        let request = request(image, [-16.0, 0.0, 48.0, 16.0], [16, 48], true);
        for (x, width, decoded) in [(0, 16, false), (16, 16, true), (32, 16, true)] {
            let window = crate::PixelWindow::new(x, 0, width, 16).unwrap();
            let plan = Jpeg2000AffinePlan::for_read(
                image,
                request,
                Interpolation::Nearest,
                0,
                None,
                Some(window),
            )
            .unwrap();
            assert_eq!(plan.decode_required(), decoded);
            assert_eq!(plan.scratch().required_bytes == 0, !decoded);
            assert_eq!(plan.geometry().unwrap().requested, request.window);
            assert_eq!(
                plan.sampling_destination_to_source(),
                [-16.0, 1.0, 0.0, 0.0, 0.0, 1.0]
            );
        }
    }

    #[test]
    fn destination_subwindows_keep_reduced_reference_phase_and_original_admission() {
        let image =
            Jpeg2000ImageSpec::new(Jpeg2000ReferenceGrid::new(3, 5, 130, 98).unwrap(), 1, 8, 5)
                .unwrap();
        let request = request(image, [0.0, 0.0, 127.0, 93.0], [46, 63], false);
        let window = crate::PixelWindow::new(9, 7, 10, 11).unwrap();
        let whole =
            Jpeg2000AffinePlan::for_read(image, request, Interpolation::Nearest, 1, None, None)
                .unwrap();
        let lane = Jpeg2000AffinePlan::for_read(
            image,
            request,
            Interpolation::Nearest,
            1,
            None,
            Some(window),
        )
        .unwrap();
        assert_eq!(
            lane.sampling_destination_to_source(),
            whole.sampling_destination_to_source()
        );
        assert_eq!(lane.geometry(), whole.geometry());
        assert_eq!(lane.destination_shape(), (11, 10, 1));
        assert_eq!(lane.source_shape(), [46, 63]);
        assert_eq!(
            lane.source_region().unwrap().bounds,
            [-0.5, -0.5, 63.0, 46.0]
        );
        assert!(matches!(
            Jpeg2000AffinePlan::for_read(
                image,
                request,
                Interpolation::Nearest,
                1,
                None,
                Some(crate::PixelWindow::new(62, 45, 2, 2).unwrap())
            ),
            Err(Error::InvalidArgument(_))
        ));
        let fractional_boundless = crate::ReadGeometryRequest {
            window: [-0.25, 0.0, 127.0, 93.0],
            boundless: true,
            ..request
        };
        assert!(matches!(
            Jpeg2000AffinePlan::for_read(
                image,
                fractional_boundless,
                Interpolation::Nearest,
                1,
                None,
                Some(window)
            ),
            Err(Error::Unsupported(_))
        ));
    }

    #[test]
    fn read_maps_and_admission_use_the_actual_selected_grid() {
        let image = image(101, 99);
        let request = request(image, [1.25, 2.5, 4.5, 3.5], [3, 3], false);
        assert!(matches!(
            Jpeg2000AffinePlan::for_read(image, request, Interpolation::Bilinear, 0, None, None,),
            Err(Error::Unsupported(_))
        ));
        let plan =
            Jpeg2000AffinePlan::for_read(image, request, Interpolation::Bilinear, 1, None, None)
                .unwrap();
        assert_eq!(plan.source_shape(), [50, 51]);
        assert_eq!(
            plan.sampling_destination_to_source(),
            [0.625, 0.75, 0.0, 1.25, 0.0, 3.5 / 6.0]
        );
        assert_eq!(plan.geometry().unwrap().requested, request.window);
        assert_eq!(plan.region.unwrap().bounds, [0.0, 0.0, 50.5, 49.5]);
    }

    #[test]
    fn wholly_outside_reduced_read_has_no_decoder_roi() {
        let image = image(101, 99);
        let request = request(image, [101.0, 0.0, 1.0, 4.0], [2, 1], true);
        let plan =
            Jpeg2000AffinePlan::for_read(image, request, Interpolation::Nearest, 1, None, None)
                .unwrap();
        assert!(!plan.decode_required());
        assert_eq!(plan.scratch.required_bytes, 0);
        assert_eq!(plan.discard_levels(), 1);
        assert_eq!(
            plan.sampling_destination_to_source(),
            [50.5, 0.5, 0.0, 0.0, 0.0, 1.0]
        );
    }

    #[test]
    fn read_roi_retains_full_source_map_and_physical_sampling() {
        let image = image(7, 5);
        let request = request(image, [0.75, 4.25, 2.5, 0.5], [1, 5], false);
        let plan =
            Jpeg2000AffinePlan::for_read(image, request, Interpolation::Bilinear, 0, None, None)
                .unwrap();
        assert_eq!(plan.executed_interpolation(), Interpolation::Bilinear);
        assert_eq!(plan.scratch.height, 1);
        assert_eq!(plan.affine.source_height, 5);
        assert_eq!(
            plan.sampling_destination_to_source(),
            [0.75, 0.5, 0.0, 4.25, 0.0, 0.5]
        );
        assert_eq!(plan.region.unwrap().window.unwrap().y, 4);
    }

    #[test]
    fn physical_singleton_read_uses_nearest_on_both_axes() {
        let image = image(7, 1);
        let plan = Jpeg2000AffinePlan::for_read(
            image,
            request(image, [0.25, 0.0, 6.5, 1.0], [3, 21], false),
            Interpolation::Bilinear,
            0,
            None,
            None,
        )
        .unwrap();
        assert_eq!(plan.executed_interpolation(), Interpolation::Nearest);
    }

    #[test]
    fn bounded_explicit_fill_requires_mask_composition() {
        let image = image(7, 5);
        let mut request = request(image, [0.25, 0.25, 3.0, 2.0], [4, 6], false);
        request.fill_value = Some(17.0);
        for method in [Interpolation::Nearest, Interpolation::Bilinear] {
            assert!(matches!(
                Jpeg2000AffinePlan::for_read(image, request, method, 0, Some(0.0), None,),
                Err(Error::Unsupported(_))
            ));
        }
    }

    #[test]
    fn ordinary_nearest_preserves_nodata_and_bilinear_keeps_union_policy() {
        let image = image(7, 5);
        let request = request(image, [0.25, 0.25, 3.0, 2.0], [4, 6], false);
        for method in [Interpolation::Nearest, Interpolation::Bilinear] {
            let plan =
                Jpeg2000AffinePlan::for_read(image, request, method, 0, Some(0.0), None).unwrap();
            assert_eq!(
                plan.affine.options.source_nodata,
                if method == Interpolation::Nearest {
                    None
                } else {
                    Some(0.0)
                }
            );
            assert_eq!(
                plan.affine.options.nodata_policy,
                crate::warp::NodataPolicy::AnyBand
            );
        }
    }

    #[test]
    fn native_resolution_uses_conservative_roi_and_local_affine() {
        let plan = Jpeg2000AffinePlan::new(
            image(101, 99),
            20,
            10,
            [10.0, 2.0, 0.0, 12.0, 0.0, 3.0],
            WarpOptions {
                nodata_policy: crate::warp::NodataPolicy::AnyBand,
                invalid_output_policy: crate::warp::InvalidOutputPolicy::Fill,
                interpolation: Interpolation::Bilinear,
                source_nodata: None,
                output_fill: 0.0,
            },
            0,
        )
        .unwrap();
        let selection = plan.selection.unwrap();
        assert_eq!(selection.window().x(), 10);
        assert_eq!(selection.window().y(), 13);
        assert_eq!(plan.affine.source_width, plan.scratch.width);
        assert_eq!(plan.affine.source_height, plan.scratch.height);
        assert_eq!(plan.affine.destination_to_source[0], 0.0);
        assert_eq!(plan.affine.destination_to_source[3], -1.0);
        assert_eq!(
            plan.scratch.required_bytes,
            plan.scratch.row_stride_bytes * plan.scratch.height
        );
    }

    #[test]
    fn reduced_resolution_decodes_full_selected_grid_with_odd_dimensions() {
        let plan = Jpeg2000AffinePlan::new(
            image(101, 99),
            17,
            11,
            [3.0, 5.0, 0.0, 7.0, 0.0, 4.0],
            WarpOptions {
                nodata_policy: crate::warp::NodataPolicy::AnyBand,
                invalid_output_policy: crate::warp::InvalidOutputPolicy::Fill,
                interpolation: Interpolation::Nearest,
                source_nodata: None,
                output_fill: 0.0,
            },
            1,
        )
        .unwrap();
        let selection = plan.selection.unwrap();
        assert_eq!(
            (selection.resolution_width(), selection.resolution_height()),
            (51, 50)
        );
        assert_eq!(selection.window().x(), 0);
        assert_eq!(selection.window().y(), 0);
        assert_eq!(selection.window().width(), 51);
        assert_eq!(selection.window().height(), 50);
        assert_eq!(
            plan.affine.destination_to_source,
            [1.5, 2.5, 0.0, 3.5, 0.0, 2.0]
        );
    }

    #[test]
    fn reduced_resolution_normalizes_nonzero_reference_origin() {
        let image =
            Jpeg2000ImageSpec::new(Jpeg2000ReferenceGrid::new(3, 5, 130, 98).unwrap(), 1, 8, 5)
                .unwrap();
        let plan = Jpeg2000AffinePlan::new(
            image,
            63,
            46,
            [0.0, 2.0, 0.0, 0.0, 0.0, 2.0],
            WarpOptions {
                nodata_policy: crate::warp::NodataPolicy::AnyBand,
                invalid_output_policy: crate::warp::InvalidOutputPolicy::Fill,
                interpolation: Interpolation::Nearest,
                source_nodata: None,
                output_fill: 0.0,
            },
            1,
        )
        .unwrap();
        assert_eq!(
            plan.affine.destination_to_source,
            [-0.5, 1.0, 0.0, -0.5, 0.0, 1.0]
        );
        assert_eq!((plan.scratch.width, plan.scratch.height), (63, 46));
    }

    #[test]
    fn all_outside_plan_requires_no_decode_scratch() {
        let plan = Jpeg2000AffinePlan::new(
            image(32, 24),
            8,
            6,
            [1000.0, 1.0, 0.0, 1000.0, 0.0, 1.0],
            WarpOptions {
                nodata_policy: crate::warp::NodataPolicy::AnyBand,
                invalid_output_policy: crate::warp::InvalidOutputPolicy::Fill,
                interpolation: Interpolation::Bilinear,
                source_nodata: None,
                output_fill: 7.0,
            },
            0,
        )
        .unwrap();
        assert!(!plan.decode_required());
        assert_eq!(plan.scratch.required_bytes, 0);
    }
}
