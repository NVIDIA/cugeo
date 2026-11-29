// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::atmospheric_lut::{validate_metadata, AtmosphericLut};
use crate::extensions::sentinel2::surface_reflectance::device::{
    native_float, upload_buffer, Field,
};
use crate::layout_cuda::CudaBipAllocation;
use crate::{
    cuda, DataType, Error, NativeDeviceRaster, NativeDeviceRasterMut, NativeSampleType, Result,
};

#[repr(C)]
struct Parameters {
    coordinates: [Field; 6],
    outputs: [Field; 3],
    axes: *const f64,
    values: *const f64,
    offsets: [usize; 6],
    lengths: [usize; 6],
    strides: [usize; 6],
    dimensions: u32,
    coordinate_f64: u32,
    output_f64: u32,
    reserved: u32,
}
const _: [(); 536] = [(); std::mem::size_of::<Parameters>()];
extern "C" {
    fn cugeo_surface_atmospheric_lut_sample(parameters: *const Parameters, stream: usize) -> i32;
}
/// Uploaded immutable normalized LUT, bound to the preparation context.
/// Sampling borrows caller coordinates/outputs and retains no pixel buffers.
pub struct AtmosphericLutPrepared {
    plan: AtmosphericLut,
    context: usize,
    axes: CudaBipAllocation,
    values: CudaBipAllocation,
    offsets: [usize; 6],
    lengths: [usize; 6],
    strides: [usize; 6],
}
fn field(view: &NativeDeviceRaster<'_>) -> Field {
    Field::from(view)
}
fn prepare_axes(
    plan: &AtmosphericLut,
    context: usize,
    stream: usize,
) -> Result<(CudaBipAllocation, [usize; 6], [usize; 6], [usize; 6])> {
    let mut nodes = Vec::new();
    let mut offsets = [0; 6];
    let mut lengths = [0; 6];
    let mut strides = [0; 6];
    let mut stride = 3;
    for i in (0..plan.axes.len()).rev() {
        lengths[i] = plan.axes[i].1.len();
        strides[i] = stride;
        stride *= lengths[i];
    }
    for (i, (_, axis)) in plan.axes.iter().enumerate() {
        offsets[i] = nodes.len();
        nodes.extend_from_slice(axis);
    }
    let axes = upload_buffer(
        nodes.as_ptr().cast(),
        nodes.len() * 8,
        DataType::U8,
        context,
        stream,
    )?;
    Ok((axes, offsets, lengths, strides))
}
impl AtmosphericLut {
    /// Upload bounded host axes/coefficients; waits only on the supplied
    /// CUDA stream in the explicit current context. No implicit provider.
    pub fn prepare_cuda(&self, context: usize, stream: usize) -> Result<AtmosphericLutPrepared> {
        cuda::require_stream(context, stream)?;
        let (axes, offsets, lengths, strides) = prepare_axes(self, context, stream)?;
        let values = upload_buffer(
            self.values.as_ptr().cast(),
            self.values.len() * 8,
            DataType::U8,
            context,
            stream,
        )?;
        Ok(AtmosphericLutPrepared {
            plan: self.clone(),
            context,
            axes,
            values,
            offsets,
            lengths,
            strides,
        })
    }
}
impl AtmosphericLut {
    /// Copy a caller-owned Float32/Float64 CUDA LUT into owned prepared
    /// resources. Values are [axis product,3]; axes/units/discrete choices
    /// follow from_host. Uploads only axis nodes, converts coefficients by
    /// device calculation, and waits only on supplied stream. No pixel D2H.
    ///
    /// # Safety
    /// Values belong to the current supplied context and stay ready/live
    /// through completion of this preparation call.
    pub unsafe fn prepare_device_cuda(
        band: u32,
        axes: Vec<(String, Vec<f64>)>,
        values: &NativeDeviceRaster<'_>,
        provenance: String,
        context: usize,
        stream: usize,
    ) -> Result<AtmosphericLutPrepared> {
        cuda::require_stream(context, stream)?;
        let count = validate_metadata(band, &axes, &provenance)?;
        native_float(values)?;
        if values.width() != 3 || values.height() != count {
            return Err(Error::InvalidArgument(
                "device LUT values must be [axis product,3]".into(),
            ));
        }
        let plan = AtmosphericLut {
            band,
            provenance,
            axes,
            values: Vec::new(),
            sample_type: values.sample_type(),
        };
        let (axes, offsets, lengths, strides) = prepare_axes(&plan, context, stream)?;
        let bytes = count * 3 * 8;
        let mut owned = crate::layout_cuda::CudaBipAllocationPlan::new(
            context,
            bytes,
            1,
            1,
            DataType::U8,
            1,
            bytes,
        )?
        .allocate()?;
        extern "C" {
            fn cugeo_surface_atmospheric_lut_copy(
                source: *const Field,
                target: *mut f64,
                precision: u32,
                stream: usize,
            ) -> i32;
        }
        cuda::check(
            cugeo_surface_atmospheric_lut_copy(
                &Field::from(values),
                owned.as_view_mut().as_mut_ptr().cast(),
                u32::from(values.sample_type() == NativeSampleType::F64),
                stream,
            ),
            "device atmospheric LUT preparation",
        )?;
        Ok(AtmosphericLutPrepared {
            plan,
            context,
            axes,
            values: owned,
            offsets,
            lengths,
            strides,
        })
    }
}
impl AtmosphericLutPrepared {
    /// Host-to-device bytes staged at preparation; device-value copies excluded.
    pub fn staging_bytes(&self) -> usize {
        self.plan.staging_bytes()
    }

    /// Multilinearly sample named-axis coordinates in the plan's axis order.
    /// Coordinates are positive-stride Float32/Float64 CUDA fields that
    /// broadcast to matching outputs. Output type matches the host LUT.
    /// Nonfinite/out-of-axis-range coordinates yield three NaNs; no clipping
    /// or extrapolation. Zero-weight corners do not contribute. All outputs
    /// are disjoint from every other buffer. Allocates/transfers no pixels;
    /// waits only on caller's CUDA stream. LUT survives host-plan drop.
    ///
    /// # Safety
    /// CUDA views belong to the bound current context, ready/live through call.
    pub unsafe fn sample_cuda(
        &self,
        coordinates: &[NativeDeviceRaster<'_>],
        outputs: [NativeDeviceRasterMut<'_>; 3],
        stream: usize,
    ) -> Result<()> {
        cuda::require_stream(self.context, stream)?;
        if coordinates.len() != self.plan.axes.len() {
            return Err(Error::InvalidArgument("LUT coordinate axis count".into()));
        }
        let out = outputs.each_ref().map(|v| v.as_view());
        let shape = (out[0].width(), out[0].height());
        let mut views = [field(out[0]); 6];
        let mut mask = 0;
        for (i, input) in coordinates.iter().enumerate() {
            native_float(input)?;
            if (input.width() != 1 && input.width() != shape.0)
                || (input.height() != 1 && input.height() != shape.1)
            {
                return Err(Error::InvalidArgument(
                    "LUT coordinate shape does not broadcast".into(),
                ));
            }
            views[i] = field(input);
            mask |= u32::from(input.sample_type() == NativeSampleType::F64) << i;
        }
        for output in &out {
            native_float(output)?;
            if (output.width(), output.height()) != shape
                || output.sample_type() != self.plan.sample_type
            {
                return Err(Error::InvalidArgument(
                    "LUT output shape/type differs from plan".into(),
                ));
            }
        }
        let p = Parameters {
            coordinates: views,
            outputs: out.map(field),
            axes: self.axes.as_view().as_ptr().cast(),
            values: self.values.as_view().as_ptr().cast(),
            offsets: self.offsets,
            lengths: self.lengths,
            strides: self.strides,
            dimensions: coordinates.len() as u32,
            coordinate_f64: mask,
            output_f64: u32::from(self.plan.sample_type == NativeSampleType::F64),
            reserved: 0,
        };
        cuda::check(
            cugeo_surface_atmospheric_lut_sample(&p, stream),
            "normalized atmospheric LUT sampling",
        )
    }
}
