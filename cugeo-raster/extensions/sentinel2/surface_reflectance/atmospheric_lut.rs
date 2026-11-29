// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Explicit normalized atmospheric LUTs with named nonuniform axes.
use crate::{Error, NativeRaster, NativeSampleType, Result};

#[derive(Clone, Debug)]
pub struct AtmosphericLut {
    pub(super) band: u32,
    pub(super) provenance: String,
    pub(super) axes: Vec<(String, Vec<f64>)>,
    pub(super) values: Vec<f64>,
    pub(super) sample_type: NativeSampleType,
}
pub(super) fn validate_metadata(
    band: u32,
    axes: &[(String, Vec<f64>)],
    provenance: &str,
) -> Result<usize> {
    if band > 12 || band == 10 || provenance.trim().is_empty() || !(1..=6).contains(&axes.len()) {
        return Err(Error::InvalidArgument(
            "atmospheric LUT band, provenance or axis count".into(),
        ));
    }
    let mut names = std::collections::BTreeSet::new();
    let mut count = 1usize;
    for (name, nodes) in axes {
        if name.trim().is_empty()
            || !names.insert(name)
            || nodes.len() < 2
            || nodes.iter().any(|v| !v.is_finite())
            || nodes.windows(2).any(|v| v[0] >= v[1])
        {
            return Err(Error::InvalidArgument(
                "LUT axes need unique names and finite increasing nodes".into(),
            ));
        }
        count = count
            .checked_mul(nodes.len())
            .ok_or_else(|| Error::ResourceLimit("atmospheric LUT extent overflow".into()))?;
    }
    count
        .checked_mul(3)
        .filter(|&n| n <= isize::MAX as usize / 8)
        .ok_or_else(|| Error::ResourceLimit("atmospheric LUT storage overflow".into()))?;
    Ok(count)
}
impl AtmosphericLut {
    /// Copy a host table of normalized path/transmission/albedo coefficients.
    /// One to six uniquely named finite strictly increasing axes, at least two
    /// nodes each. Discrete atmosphere/band choices use distinct tables. Values
    /// are Float32/Float64 [product(axis lengths),3], last axis varying fastest;
    /// NaN/invalid coefficients are retained for downstream validity handling.
    pub fn from_host(
        band: u32,
        axes: Vec<(String, Vec<f64>)>,
        values: &NativeRaster<'_>,
        provenance: String,
    ) -> Result<Self> {
        let count = validate_metadata(band, &axes, &provenance)?;
        let sample_type = values.sample_type();
        if !matches!(sample_type, NativeSampleType::F32 | NativeSampleType::F64)
            || values.bands() != 1
        {
            return Err(Error::Unsupported(
                "capability-gap: LUT values require one Float32/Float64 band".into(),
            ));
        }
        if values.width() != 3 || values.height() != count {
            return Err(Error::InvalidArgument(
                "LUT values must be floating [axis product,3]".into(),
            ));
        }
        let length = count
            .checked_mul(3)
            .filter(|&n| n <= isize::MAX as usize / 8)
            .ok_or_else(|| Error::ResourceLimit("atmospheric LUT storage overflow".into()))?;
        let mut owned = Vec::new();
        owned
            .try_reserve_exact(length)
            .map_err(|_| Error::ResourceLimit("atmospheric LUT exhausted host memory".into()))?;
        for row in 0..count {
            for col in 0..3 {
                let p = unsafe {
                    values
                        .as_ptr()
                        .add(row * values.row_stride() + col * values.pixel_stride())
                };
                owned.push(unsafe {
                    if sample_type == NativeSampleType::F32 {
                        *p.cast::<f32>() as f64
                    } else {
                        *p.cast::<f64>()
                    }
                });
            }
        }
        Ok(Self {
            band,
            provenance,
            axes,
            values: owned,
            sample_type,
        })
    }
    pub fn band(&self) -> u32 {
        self.band
    }
    pub fn provenance(&self) -> &str {
        &self.provenance
    }
    pub fn axes(&self) -> &[(String, Vec<f64>)] {
        &self.axes
    }
    pub fn sample_type(&self) -> NativeSampleType {
        self.sample_type
    }
    /// Bytes explicitly staged as Float64 axes and coefficient values.
    pub fn staging_bytes(&self) -> usize {
        (self.values.len() + self.axes.iter().map(|a| a.1.len()).sum::<usize>()) * 8
    }
}
