// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! External Sen2Cor XDR Float32 tables, ESA IODD tables 2-14 and 2-15.

use crate::{Error, Result};

pub const LATTICE_FLOATS: usize = 8 * 8 * 8 * 2 * 7 * 6;
pub const VISIBILITY_KM: [f32; 8] = [5., 7., 10., 15., 23., 40., 80., 120.];

/// One spectral band's six radiative terms at Earth–Sun distance 1 AU.
///
/// Values are ordered [visibility, solar zenith, height, view zenith, relative
/// azimuth, term], with extents `[8, 8, 8, 2, 7, 6]`. Terms are path radiance,
/// diffuse flux, beam flux, direct transmittance, diffuse transmittance and
/// spherical albedo. Radiance and flux use W m^-2 (sr^-1) um^-1; the fluxes
/// include upward total transmission. Heights extend linearly to 3.5 km.
pub struct Sen2CorLut {
    values: Vec<f32>,
}

impl Sen2CorLut {
    /// Decode one band from an exact-size, big-endian table.
    ///
    /// `band` is the PSD spectral index 0..12 (B01..B12, B8A at 8).
    /// Resolution 10 contains B02/B03/B04/B08; 20 and 60 contain the other
    /// twelve bands. All stored values and coordinate columns are validated.
    /// A table's spacecraft and atmosphere are external selection inputs;
    /// bytes carry neither identity. No table files are bundled or downloaded.
    pub fn from_bytes(bytes: &[u8], band: u32, resolution: u32) -> Result<Self> {
        let band_name = crate::sentinel2::BAND_NAMES
            .get(band as usize)
            .ok_or_else(|| {
                Error::InvalidArgument("spectral band index must be within 0..12".into())
            })?;
        let bands: &[u32] = match resolution {
            10 => &[1, 2, 3, 7],
            20 | 60 => &[0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12],
            _ => {
                return Err(Error::InvalidArgument(
                    "LUT resolution must be 10, 20 or 60 m".into(),
                ))
            }
        };
        let selected = bands.iter().position(|&b| b == band).ok_or_else(|| {
            Error::InvalidArgument(format!(
                "band {band_name} is absent from the {resolution} m LUT"
            ))
        })?;
        if bytes.len() != bands.len() * 8 * 8 * 104 * 4 {
            return Err(Error::InvalidArgument(
                "LUT byte length does not match the IODD layout".into(),
            ));
        }
        let mut raw = Vec::new();
        raw.try_reserve_exact(bytes.len() / 4)
            .map_err(|e| Error::ResourceLimit(format!("LUT byte decoding allocation: {e}")))?;
        raw.extend(
            bytes
                .chunks_exact(4)
                .map(|b| f32::from_be_bytes([b[0], b[1], b[2], b[3]])),
        );
        for (row, values) in raw.chunks_exact(104).enumerate() {
            if values.iter().any(|v| !v.is_finite())
                || values[0] != (row % 8 * 10) as f32
                || values[1] != VISIBILITY_KM[(row / 8) % 8]
            {
                return Err(Error::InvalidArgument(
                    "invalid LUT values, endianness or coordinate columns".into(),
                ));
            }
        }
        let mut values = Vec::new();
        values
            .try_reserve_exact(LATTICE_FLOATS)
            .map_err(|e| Error::ResourceLimit(format!("LUT lattice allocation: {e}")))?;
        values.resize(LATTICE_FLOATS, 0.);
        for vis in 0..8 {
            for sun in 0..8 {
                let row = (selected * 64 + vis * 8 + sun) * 104 + 2;
                for height in 0..8 {
                    for view in 0..2 {
                        for azimuth in 0..7 {
                            for term in 0..6 {
                                let column = match (view, term) {
                                    (0, _) | (_, 5) => term,
                                    (_, 0) => 10 + azimuth,
                                    _ => term + 5,
                                };
                                let read = |h: usize| raw[row + h * 17 + column];
                                let value = if height < 6 {
                                    read(height)
                                } else {
                                    read(5) + (height - 5) as f32 * (read(5) - read(4))
                                };
                                let index = (((((vis * 8 + sun) * 8 + height) * 2 + view) * 7
                                    + azimuth)
                                    * 6)
                                    + term;
                                values[index] = value * if term < 3 { 10. } else { 1. };
                            }
                        }
                    }
                }
            }
        }
        if values.iter().any(|v| !v.is_finite()) {
            return Err(Error::InvalidArgument(
                "LUT expansion overflows Float32".into(),
            ));
        }
        Ok(Self { values })
    }

    pub fn values(&self) -> &[f32] {
        &self.values
    }
}
