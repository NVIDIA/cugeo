// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bounded DDV visibility retrieval with caller-owned CUDA workspace.

use crate::{Error, Result};

/// Counts and visibility diagnostics copied from a DDV invocation.
#[derive(Clone, Copy, Debug)]
pub struct VisibilityStatistics {
    pub valid_pixels: u64,
    pub ddv_pixels: u64,
    pub bounded_solutions: u64,
    /// Native decision used to generate the visibility field and support codes.
    pub used_ddv: bool,
    pub upper_threshold: f64,
    pub mean_retrieved_visibility_km: f64,
    pub mean_applied_visibility_km: f64,
    pub minimum_visibility_km: f64,
    pub maximum_visibility_km: f64,
}

struct Workspace {
    #[cfg(feature = "cuda")]
    offsets: [usize; 8],
    bytes: usize,
    #[cfg(feature = "cuda")]
    radius: usize,
    #[cfg(feature = "cuda")]
    sigma: f64,
}

fn layout(width: usize, height: usize, pixel_size_m: f64) -> Result<Workspace> {
    if width == 0 || height == 0 || !pixel_size_m.is_finite() || pixel_size_m <= 0. {
        return Err(Error::InvalidArgument(
            "DDV needs a nonempty grid and finite positive pixel size".into(),
        ));
    }
    let sigma = 1000. / pixel_size_m / 6.;
    let radius = (3. * sigma + 0.5).floor();
    if !radius.is_finite() || radius >= usize::MAX as f64 {
        return Err(Error::ResourceLimit(
            "DDV Gaussian radius exceeds addressable resources".into(),
        ));
    }
    let radius = radius as usize;
    let fail = || Error::ResourceLimit("DDV workspace size overflows addressable resources".into());
    let n = width.checked_mul(height).ok_or_else(fail)?;
    let blocks = (n / 256 + usize::from(n % 256 != 0)).min(65535);
    let vis = n.checked_mul(4).ok_or_else(fail)?;
    let flags = vis.checked_mul(2).ok_or_else(fail)?;
    let temp = flags
        .checked_add(n)
        .and_then(|v| v.checked_add(7))
        .map(|v| v & !7)
        .ok_or_else(fail)?;
    let partial = temp
        .checked_add(n.checked_mul(8).ok_or_else(fail)?)
        .ok_or_else(fail)?;
    let stats = partial.checked_add(blocks * 64).ok_or_else(fail)?;
    let weights = stats.checked_add(192).ok_or_else(fail)?;
    let weight_bytes = radius
        .checked_mul(2)
        .and_then(|v| v.checked_add(1))
        .and_then(|v| v.checked_mul(8))
        .ok_or_else(fail)?;
    let bytes = weights
        .checked_add(weight_bytes)
        .filter(|&v| v <= isize::MAX as usize)
        .ok_or_else(fail)?;
    Ok(Workspace {
        #[cfg(feature = "cuda")]
        offsets: [n, blocks, vis, flags, temp, partial, stats, weights],
        bytes,
        #[cfg(feature = "cuda")]
        radius,
        #[cfg(feature = "cuda")]
        sigma,
    })
}

/// Required byte workspace for DDV on this grid with a reflect-mode Gaussian.
/// Sigma is 1000/pixel_size_m/6 pixels; radius is round(3*sigma). No allocation.
pub fn visibility_workspace_bytes(width: usize, height: usize, pixel_size_m: f64) -> Result<usize> {
    Ok(layout(width, height, pixel_size_m)?.bytes)
}

#[cfg(feature = "cuda")]
use crate::cuda::check;
#[cfg(feature = "cuda")]
use crate::extensions::sentinel2::surface_reflectance::device::{
    device, ready, validate, validate_table, Field,
};
#[cfg(feature = "cuda")]
use crate::memory::{RasterView, RasterViewMut};
#[cfg(feature = "cuda")]
use crate::DataType;
#[cfg(feature = "cuda")]
use std::ffi::{c_int, c_void};

#[cfg(feature = "cuda")]
extern "C" {
    fn cugeo_reflectance_ddv(
        tables: *const Field,
        inputs: *const Field,
        outputs: *const Field,
        workspace: *mut c_void,
        offsets: *const usize,
        parameters: *const f64,
        weights: *const f64,
        radius: usize,
        counts: *mut u64,
        statistics: *mut f64,
        stream: usize,
    ) -> c_int;
}

/// Retrieve visibility using B04/B8A/B12 TOA, LUTs and explicit geometry.
///
/// `inputs` are red/NIR/SWIR TOA, solar zenith degrees, elevation km above
/// sea level, view zenith degrees and relative azimuth degrees. Images
/// match the output; geometry broadcasts. Tables are B04/B12 20/60 m LUTs.
/// `parameters` are red irradiance, SWIR irradiance, initial/fallback VIS
/// km [5,120], positive pixel size m. Input/output fields are Float32;
/// support is UInt8: 0 invalid,1 bounded DDV,2 scene mean,3 fallback.
/// At least 1% bounded support is required. Eleven bisections over [5,120]
/// precede separable Gaussian smoothing with reflect boundaries. Negative
/// or nonfinite inputs propagate through the retrieval's validity rules.
/// Workspace is packed UInt8 [1,visibility_workspace_bytes(...)] aligned
/// to eight bytes; all writable ranges are disjoint from every input.
/// Uploads Gaussian weights and copies 192 bytes of diagnostics to the
/// host. Waits only for the caller stream; owns no device allocations.
/// No CAMS fallback or automatic aerosol/profile/WV/ozone selection occurs.
///
/// # Safety
/// All views and the CUDA stream belong to the current context and
/// remain live and ready for access on that stream through this call. Field,
/// support and workspace have disjoint writable samples, are mutually disjoint
/// and overlap no input or lookup-table samples. Read-only inputs may share.
#[cfg(feature = "cuda")]
pub unsafe fn retrieve_visibility_cuda(
    tables: [RasterView<'_>; 2],
    inputs: [RasterView<'_>; 7],
    field: RasterViewMut<'_>,
    support: RasterViewMut<'_>,
    workspace: RasterViewMut<'_>,
    parameters: [f64; 4],
    stream: usize,
) -> Result<VisibilityStatistics> {
    let [red_e, swir_e, initial, pixel_size] = parameters;
    if !red_e.is_finite()
        || red_e <= 0.
        || !swir_e.is_finite()
        || swir_e <= 0.
        || !initial.is_finite()
        || !(5.0..=120.0).contains(&initial)
    {
        return Err(Error::InvalidArgument(
            "DDV requires positive finite irradiances and VIS within 5..120 km".into(),
        ));
    }
    let field = field.as_view();
    let support = support.as_view();
    let work = workspace.as_view();
    let grid = (field.width(), field.height());
    validate(&inputs, &[field], grid, DataType::F32)?;
    for v in &inputs[..3] {
        if (v.width(), v.height()) != grid {
            return Err(Error::InvalidArgument(
                "DDV images must share the output grid".into(),
            ));
        }
    }
    for &table in &tables {
        validate_table(table)?;
    }
    device(support, DataType::U8)?;
    device(work, DataType::U8)?;
    let plan = layout(grid.0, grid.1, pixel_size)?;
    if work.width() < plan.bytes {
        return Err(Error::Buffer(
            "DDV workspace capacity is insufficient".into(),
        ));
    }
    if (support.width(), support.height()) != grid
        || work.height() != 1
        || work.pixel_stride_bytes() != 1
        || work.as_ptr() as usize % 8 != 0
    {
        return Err(Error::InvalidArgument(
            "invalid DDV support grid or aligned packed workspace".into(),
        ));
    }

    ready(stream)?;
    let count = 2 * plan.radius + 1;
    let mut weights = Vec::new();
    weights
        .try_reserve_exact(count)
        .map_err(|e| Error::ResourceLimit(format!("Gaussian weight allocation: {e}")))?;
    for i in 0..count {
        let x = (i as f64 - plan.radius as f64) / plan.sigma;
        weights.push((-0.5 * x * x).exp());
    }
    let sum: f64 = weights.iter().sum();
    for w in &mut weights {
        *w /= sum;
    }
    let mut counts = [0; 4];
    let mut statistics = [0.; 5];
    check(
        unsafe {
            cugeo_reflectance_ddv(
                tables.map(Field::from).as_ptr(),
                inputs.map(Field::from).as_ptr(),
                [field, support].map(Field::from).as_ptr(),
                work.as_ptr() as *mut c_void,
                plan.offsets.as_ptr(),
                parameters.as_ptr(),
                weights.as_ptr(),
                plan.radius,
                counts.as_mut_ptr(),
                statistics.as_mut_ptr(),
                stream,
            )
        },
        "DDV retrieval",
    )?;
    Ok(VisibilityStatistics {
        valid_pixels: counts[0],
        ddv_pixels: counts[1],
        bounded_solutions: counts[2],
        used_ddv: counts[3] != 0,
        upper_threshold: statistics[0],
        mean_retrieved_visibility_km: statistics[1],
        mean_applied_visibility_km: statistics[2],
        minimum_visibility_km: statistics[3],
        maximum_visibility_km: statistics[4],
    })
}
