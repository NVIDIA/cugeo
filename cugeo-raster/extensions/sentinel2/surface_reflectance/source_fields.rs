// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Sample provisional common-grid coefficients onto registered source pixels.
use super::device::{device, validate, Field};
use super::geometry::SurfaceGeometryGrid;
use crate::cugeo_proj::coordinates::CoordinateStage;
use crate::geolocation::{CoordinateType, CoordinateView};
use crate::memory::{RasterView, RasterViewMut, Residency};
use crate::{cuda, DataType, Error, Result};

extern "C" {
    fn cugeo_surface_field_coordinates(
        coordinates: *const Field,
        x: *mut f64,
        y: *mut f64,
        shape_origin: *const usize,
        registration: *const f64,
        stream: usize,
    ) -> i32;
    fn cugeo_surface_field_sample(
        input: *const Field,
        output: *const Field,
        x: *const f64,
        y: *const f64,
        status: *const u8,
        transform: *const f64,
        stream: usize,
    ) -> i32;
}
/// Context-bound sampler from a north-up square-pixel UTM common grid to raw
/// source pixel centres. Owns only bounded cugeo-proj prepared/workspace resources;
/// no coefficient pixels are uploaded or retained. Calls borrow it exclusively.
pub struct SurfaceFieldSampler {
    grid: SurfaceGeometryGrid,
    context: usize,
    maximum_rows: usize,
    projection: CoordinateStage,
}
impl SurfaceFieldSampler {
    /// Prepare the WGS84-to-common-grid transform in the supplied current context.
    /// maximum_rows bounds each source window; all device allocation is here.
    pub fn new_cuda(
        grid: SurfaceGeometryGrid,
        context: usize,
        maximum_rows: usize,
    ) -> Result<Self> {
        grid.validate()?;
        cuda::require_context(context)?;
        if maximum_rows == 0 {
            return Err(Error::InvalidArgument(
                "source sampler needs nonzero capacity".into(),
            ));
        }
        Self::workspace_bytes(maximum_rows, 1)?;
        let projection = CoordinateStage::between(
            "EPSG:4326",
            &format!("EPSG:{}", grid.epsg),
            context,
            maximum_rows,
        )?
        .ok_or_else(|| Error::Internal("UTM projection stage missing".into()))?;
        Ok(Self {
            grid,
            context,
            maximum_rows,
            projection,
        })
    }
    /// Two FP64 coordinate planes plus one byte status plane, rounded to 8 bytes.
    /// Empty or overflowing source windows fail without CUDA work.
    pub fn workspace_bytes(width: usize, height: usize) -> Result<usize> {
        super::source::source_field_workspace_bytes(width, height)
    }
    /// Sample three Float32 common-grid fields (path, transmission, albedo) onto
    /// source pixels. Coordinate nodes are matching positive-stride Float64 CUDA
    /// WGS84 degrees; registration is first-node source pixel-corner X/Y, signed
    /// nonzero X/Y steps. origin addresses the source window. Strict bilinear
    /// contributors, pixel-centre common-grid registration, outside/invalid=NaN.
    /// All fields match the plan grid; outputs match the source window. Output,
    /// inputs and aligned packed UInt8 scratch are disjoint. Allocates/transfers
    /// no pixels; completes only on the caller's explicit CUDA stream.
    ///
    /// # Safety
    /// Buffers belong to the bound current context, ready/live through this call.
    pub unsafe fn sample_cuda(
        &mut self,
        coordinates: [CoordinateView<'_>; 2],
        registration: [f64; 4],
        origin: (usize, usize),
        fields: [RasterView<'_>; 3],
        outputs: [RasterViewMut<'_>; 3],
        mut scratch: RasterViewMut<'_>,
        stream: usize,
    ) -> Result<()> {
        cuda::require_stream(self.context, stream)?;
        let output = outputs.each_ref().map(|v| v.as_view());
        let (width, height) = (output[0].width(), output[0].height());
        let bytes = Self::workspace_bytes(width, height)?;
        let count = width * height;
        if count > self.maximum_rows {
            return Err(Error::ResourceLimit(
                "source window exceeds sampler capacity".into(),
            ));
        }
        if registration.iter().any(|v| !v.is_finite())
            || registration[2] == 0.0
            || registration[3] == 0.0
            || origin.0.checked_add(width).is_none()
            || origin.1.checked_add(height).is_none()
        {
            return Err(Error::InvalidArgument(
                "invalid source coefficient registration".into(),
            ));
        }
        for field in fields {
            device(field, DataType::F32)?;
            if (field.width(), field.height()) != (self.grid.width, self.grid.height) {
                return Err(Error::InvalidArgument(
                    "coefficient field differs from sampler common grid".into(),
                ));
            }
        }
        validate(&[], &output, (width, height), DataType::F32)?;

        let work = scratch.as_view();
        device(work, DataType::U8)?;
        if work.height() != 1
            || work.pixel_stride_bytes() != 1
            || work.width() < bytes
            || work.as_ptr() as usize % 8 != 0
        {
            return Err(Error::Buffer(
                "source sampler scratch capacity/alignment".into(),
            ));
        }

        for input in coordinates {
            if input.dtype() != CoordinateType::F64 {
                return Err(Error::Unsupported(
                    "capability-gap: source coordinates require Float64 fields".into(),
                ));
            }
            if input.residency() != Residency::CudaDevice || input.shape() != coordinates[0].shape()
            {
                return Err(Error::InvalidArgument(
                    "source coordinates need matching CUDA Float64 fields".into(),
                ));
            }
        }
        let base = scratch.as_mut_ptr();
        let x = base.cast::<f64>();
        let y = base.add(count * 8).cast::<f64>();
        let status = base.add(count * 16);
        let mut execution = None;
        let result = (|| -> Result<()> {
            cuda::check(
                cugeo_surface_field_coordinates(
                    coordinates.map(Field::from).as_ptr(),
                    x,
                    y,
                    [width, height, origin.0, origin.1].as_ptr(),
                    registration.as_ptr(),
                    stream,
                ),
                "source coefficient coordinates",
            )?;
            execution = Some(self.projection.enqueue(
                x,
                y,
                count * 8,
                status,
                count,
                stream,
                "source coefficient projection",
            )?);
            cuda::check(
                cugeo_surface_field_sample(
                    fields.map(Field::from).as_ptr(),
                    output.map(Field::from).as_ptr(),
                    x,
                    y,
                    status,
                    self.grid.transform.as_ptr(),
                    stream,
                ),
                "source coefficient interpolation",
            )
        })();
        let completed = cuda::check(
            cuda::synchronize(stream as *mut _),
            "complete source coefficient sampling",
        );
        if let Some(mut execution) = execution {
            execution.finish(true)?;
        }
        result?;
        completed
    }
}
