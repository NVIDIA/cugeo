// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::cuda_bridge::{CMaskGrid, CMaskSampleSpec, CMaskSamplingGrid};
use super::*;
use std::sync::Arc;

// Arc keeps the immutable Dataset and its RasterSource at a stable address.
// The plan is private, never mutably exposes the root, and drops before _source.
// Executions retain this same Arc; projections copy only pointer-free facts.
pub(super) struct RetainedMaskPlan {
    pub(super) plan: crate::io::MaskReadPlan<'static>,
    _source: Arc<crate::io::Dataset>,
}
pub struct CMaskPlan {
    inner: Arc<RetainedMaskPlan>,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CMaskPlanInfo {
    pub abi_size: u32,
    pub flags: u32,
    pub selection_count: usize,
    pub retained_host_bytes: usize,
    pub presentation: u32,
    pub reserved0: u32,
    pub geometry: CReadGeometry,
}

impl RetainedMaskPlan {
    fn strategy(&self, band: usize) -> Result<u32> {
        #[cfg(all(feature = "cuda", feature = "nvtiff"))]
        {
            use crate::io::MaskSourceKind;
            let source = self.plan.sources()[band];
            let strategy = match source.kind {
                MaskSourceKind::Internal => {
                    self.plan.admit_internal_cuda(band)?;
                    2
                }
                MaskSourceKind::External => {
                    let storage = self.plan.storage(band)?;
                    let image = storage
                        .dataset_info()
                        .image(source.storage_image)
                        .ok_or_else(|| {
                            Error::InvalidArgument("mask storage image is unavailable".into())
                        })?;
                    if image.raw_compression() == 1 {
                        storage.mask_storage_blocks(
                            source.storage_image,
                            crate::io::Window::new(0, 0, image.width(), image.height())?,
                            source.kind,
                        )?;
                        3
                    } else {
                        crate::nvtiff::NvTiffSourceView::mask(Arc::clone(&self._source), source)?
                            .admit()?;
                        4
                    }
                }
                MaskSourceKind::AllValid | MaskSourceKind::Nodata | MaskSourceKind::Alpha => {
                    crate::nvtiff::NvTiffSourceView::image(
                        Arc::clone(&self._source),
                        source.storage_image,
                    )?
                    .admit()?;
                    u32::from(source.kind != MaskSourceKind::AllValid)
                }
            };
            Ok(strategy)
        }
        #[cfg(not(all(feature = "cuda", feature = "nvtiff")))]
        {
            let _ = band;
            Err(Error::Unsupported(
                "CUDA TIFF mask source admission requires cuda,nvtiff".into(),
            ))
        }
    }

    pub(super) fn host_bytes(&self) -> Result<usize> {
        self.plan
            .known_host_bytes()?
            .checked_add(
                std::mem::size_of::<Self>() - std::mem::size_of::<crate::io::MaskReadPlan>(),
            )
            .and_then(|n| n.checked_add(std::mem::size_of::<CMaskPlan>()))
            .ok_or_else(|| Error::ResourceLimit("retained mask plan bytes overflow".into()))
    }
    pub(super) fn band(&self, position: usize) -> Result<usize> {
        self.plan
            .selection()
            .get(position)
            .copied()
            .ok_or_else(|| Error::InvalidArgument("mask selection position out of range".into()))
    }
}

unsafe fn check_cancelled(cancellation: *const CReadBatchCancellation) -> Result<()> {
    if read_batch_cancellation_ref(cancellation)
        .is_some_and(crate::io::ReadCancellation::is_cancelled)
    {
        Err(Error::Io("mask read cancelled before submission".into()))
    } else {
        Ok(())
    }
}

pub(super) unsafe fn plan_ref<'a>(plan: *const CMaskPlan) -> Result<&'a Arc<RetainedMaskPlan>> {
    plan.as_ref()
        .map(|owner| &owner.inner)
        .ok_or_else(|| Error::InvalidArgument("null mask plan".into()))
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_dataset_prepare_mask_plan(
    dataset: *const NativeRasterSource,
    image_index: u64,
    geometry: *const CReadGeometryRequest,
    interpolation: u32,
    indexes: *const u32,
    index_count: u64,
    dataset_mask: u32,
    cancellation: *const CReadBatchCancellation,
    memory_budget_bytes: usize,
    output: *mut *mut CMaskPlan,
    error: *mut CError,
) -> u32 {
    if !output.is_null() {
        *output = ptr::null_mut();
    }
    call(error, || {
        check_cancelled(cancellation)?;
        if output.is_null() || dataset_mask > 1 {
            return Err(Error::InvalidArgument(
                "invalid mask plan output or dataset flag".into(),
            ));
        }
        let count = checked_ffi_count::<u32>(index_count, "mask selection")?;
        if indexes.is_null() && count != 0 {
            return Err(Error::InvalidArgument("null mask selection".into()));
        }
        let selection = if indexes.is_null() {
            None
        } else {
            Some(std::slice::from_raw_parts(indexes, count))
        };
        let fixed = std::mem::size_of::<RetainedMaskPlan>()
            .checked_add(std::mem::size_of::<CMaskPlan>())
            .ok_or_else(|| Error::ResourceLimit("mask plan body bytes overflow".into()))?;
        let available = memory_budget_bytes
            .checked_sub(fixed)
            .ok_or_else(|| Error::ResourceLimit("mask plan body exceeds budget".into()))?;
        let source = Arc::clone(raster_dataset_ref(dataset)?);
        let native = source.plan_masks(
            checked_image_index(image_index)?,
            super::super::geometry::read_geometry_request(geometry)?,
            crate::Interpolation::from_u32(interpolation)?,
            selection,
            dataset_mask != 0,
            available,
        )?;
        // The shared source allocation is immutable and cannot move while source
        // is retained. No reference into plan itself is extended or exported.
        let plan = std::mem::transmute::<
            crate::io::MaskReadPlan<'_>,
            crate::io::MaskReadPlan<'static>,
        >(native);
        let retained = RetainedMaskPlan {
            plan,
            _source: source,
        };
        if retained.host_bytes()? > memory_budget_bytes {
            return Err(Error::ResourceLimit(
                "mask plan backing exceeds budget".into(),
            ));
        }
        *output = Box::into_raw(try_box(CMaskPlan {
            inner: Arc::new(retained),
        })?);
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_mask_plan_info_get(
    plan: *const CMaskPlan,
    output: *mut CMaskPlanInfo,
    error: *mut CError,
) -> u32 {
    call(error, || {
        initialize_versioned_output(output, "mask_plan_info", |v: &CMaskPlanInfo| {
            v.reserved0 == 0
        })?;
        let plan = plan_ref(plan)?;
        (*output).selection_count = plan.plan.selection().len();
        (*output).retained_host_bytes = plan.host_bytes()?;
        (*output).presentation = if !plan.plan.is_dataset_mask() {
            0
        } else if plan.plan.combines_dataset_masks() {
            2
        } else {
            1
        };
        super::super::geometry::fill_read_geometry(
            &mut (*output).geometry,
            plan.plan.sampling().geometry,
        );
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_mask_plan_sample_spec(
    plan: *const CMaskPlan,
    position: usize,
    projection: u32,
    original_band: *mut u64,
    output: *mut CMaskSampleSpec,
    error: *mut CError,
) -> u32 {
    if !original_band.is_null() {
        *original_band = 0;
    }
    call(error, || {
        initialize_versioned_output(output, "mask_sample_spec", |_: &CMaskSampleSpec| true)?;
        if original_band.is_null() || projection > 2 {
            return Err(Error::InvalidArgument(
                "invalid mask band output or projection".into(),
            ));
        }
        let owner = plan_ref(plan)?;
        let plan = &owner.plan;
        let band = owner.band(position)?;
        let geometry = plan.sampling().geometry;
        let (source, grid) = if projection == 1 {
            (
                crate::io::BandMaskInfo {
                    kind: crate::io::MaskSourceKind::AllValid,
                    flags: 1,
                    storage_image: plan.image_index(),
                    storage_band: 0,
                    nodata: None,
                },
                crate::io::MaskGrid {
                    width: geometry.image.width,
                    height: geometry.image.height,
                    scale: [1.; 2],
                    source: plan.sampling().source,
                },
            )
        } else if projection == 2 {
            if owner.strategy(band)? != 3 {
                return Err(Error::InvalidArgument(
                    "sampled byte projection requires native byte storage".into(),
                ));
            }
            let [height, width] = geometry.output_shape;
            (
                crate::io::BandMaskInfo {
                    kind: crate::io::MaskSourceKind::External,
                    flags: plan.sources()[band].flags,
                    storage_image: 0,
                    storage_band: 0,
                    nodata: None,
                },
                crate::io::MaskGrid {
                    width,
                    height,
                    scale: [1.; 2],
                    source: if width == 0 || height == 0 {
                        None
                    } else {
                        Some(crate::io::Window::new(0, 0, width, height)?)
                    },
                },
            )
        } else {
            (plan.sources()[band], plan.grids()[band])
        };
        let roi = grid.source.map_or([0; 4], crate::io::Window::as_array);
        (*output).source = CMaskSource {
            abi_size: std::mem::size_of::<CMaskSource>() as u32,
            flags: 0,
            kind: source.kind as u32,
            mask_flags: source.flags,
            storage_image: source.storage_image as u64,
            storage_band: source.storage_band as u64,
            has_nodata: source.nodata.is_some().into(),
            reserved0: 0,
            nodata: source.nodata.unwrap_or(0.0),
        };
        (*output).grid = CMaskGrid {
            abi_size: std::mem::size_of::<CMaskGrid>() as u32,
            flags: 0,
            width: grid.width,
            height: grid.height,
            scale: grid.scale,
            has_source: grid.source.is_some().into(),
            reserved0: 0,
            source_window: CWindow {
                abi_size: std::mem::size_of::<CWindow>() as u32,
                reserved: 0,
                x: roi[0],
                y: roi[1],
                width: roi[2],
                height: roi[3],
            },
        };
        (*output).sampling = CMaskSamplingGrid {
            abi_size: std::mem::size_of::<CMaskSamplingGrid>() as u32,
            flags: 0,
            has_source: plan.sampling().source.is_some().into(),
            reserved0: 0,
            image_width: geometry.image.width,
            image_height: geometry.image.height,
            output_height: geometry.output_shape[0],
            output_width: geometry.output_shape[1],
            destination_origin: [0; 2],
            destination_to_source: geometry.destination_to_source.unwrap_or([0.0; 6]),
            physical_bounds: [
                0.0,
                0.0,
                geometry.image.width as f64,
                geometry.image.height as f64,
            ],
        };
        if projection == 2 {
            let sampling = &mut (*output).sampling;
            sampling.has_source = grid.source.is_some().into();
            sampling.image_width = grid.width;
            sampling.image_height = grid.height;
            sampling.destination_to_source = [0., 1., 0., 0., 0., 1.];
            sampling.physical_bounds = [0., 0., grid.width as f64, grid.height as f64];
        }
        *original_band = band as u64;
        Ok(())
    })
}

/// Metadata-only source admission; strategies are generated, decoded samples,
/// native bit unpack, native byte storage and nvTIFF external byte respectively.
#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_mask_plan_admit_source(
    plan: *const CMaskPlan,
    position: usize,
    cancellation: *const CReadBatchCancellation,
    strategy: *mut u32,
    error: *mut CError,
) -> u32 {
    if !strategy.is_null() {
        *strategy = 0;
    }
    call(error, || {
        check_cancelled(cancellation)?;
        if strategy.is_null() {
            return Err(Error::InvalidArgument("null mask strategy output".into()));
        }
        let owner = plan_ref(plan)?;
        let band = owner.band(position)?;
        *strategy = owner.strategy(band)?;
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_mask_plan_close(
    plan: *mut *mut CMaskPlan,
    error: *mut CError,
) -> u32 {
    call(error, || {
        let slot = plan
            .as_mut()
            .ok_or_else(|| Error::InvalidArgument("null mask plan slot".into()))?;
        if !slot.is_null() {
            drop(Box::from_raw(*slot));
            *slot = ptr::null_mut();
        }
        Ok(())
    })
}

#[cfg(test)]
include!("../../../../tests/abi/generated/src_ffi_io_masks_cuda_plan.rs");
