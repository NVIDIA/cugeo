// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::{geocentric::wgs84_ellipsoid, RowStatus};

/// WGS84 longitude/latitude degrees and ellipsoidal height metres.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Wgs84EnuAnchor {
    pub longitude_degrees: f64,
    pub latitude_degrees: f64,
    pub ellipsoidal_height_metres: f64,
}

/// Detached FP64 local representation of EPSG:4978 positions, in metres.
/// Rows of `local_axis_ecef_rows` are East, North, Up expressed in ECEF.
/// For column vectors, local = B * (ecef - origin), ecef = origin + B^T * local.
/// A copied frame owns all its data; it selects no CRS operation or epoch.
/// Keep successfully prepared fields unchanged when mapping coordinates.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Wgs84EnuFrame {
    pub anchor: Wgs84EnuAnchor,
    pub ecef_origin_metres: [f64; 3],
    pub local_axis_ecef_rows: [f64; 9],
}

impl Wgs84EnuFrame {
    /// Prepare synchronously without CUDA, PROJ initialization, files or network.
    /// Requires finite longitude [-180,180], latitude [-90,90] and height.
    /// Invalid anchors return `InvalidInput`; unrepresentable origins return
    /// `NumericalFailure`. Cardinal angles use exact sine/cosine values; at
    /// either pole the longitude still defines East and North.
    pub fn prepare(anchor: Wgs84EnuAnchor) -> Result<Self, RowStatus> {
        let Wgs84EnuAnchor {
            longitude_degrees: longitude,
            latitude_degrees: latitude,
            ellipsoidal_height_metres: height,
        } = anchor;
        if !(-180.0..=180.0).contains(&longitude)
            || !(-90.0..=90.0).contains(&latitude)
            || !height.is_finite()
        {
            return Err(RowStatus::InvalidInput);
        }
        let (sin_longitude, cos_longitude) = canonical_sin_cos_degrees(longitude);
        let (sin_latitude, cos_latitude) = canonical_sin_cos_degrees(latitude);
        let (a, es) = wgs84_ellipsoid();
        let radius = a / (1.0 - es * sin_latitude * sin_latitude).sqrt();
        let ecef_origin_metres = finite([
            (radius + height) * cos_latitude * cos_longitude,
            (radius + height) * cos_latitude * sin_longitude,
            (radius * (1.0 - es) + height) * sin_latitude,
        ])?;
        Ok(Self {
            anchor,
            ecef_origin_metres,
            local_axis_ecef_rows: [
                -sin_longitude,
                cos_longitude,
                0.0,
                -sin_latitude * cos_longitude,
                -sin_latitude * sin_longitude,
                cos_latitude,
                cos_latitude * cos_longitude,
                cos_latitude * sin_longitude,
                sin_latitude,
            ],
        })
    }

    /// Map one finite ECEF position in metres to local East/North/Up metres.
    /// Nonfinite input returns `InvalidInput`; nonfinite subtraction or dot
    /// products return `NumericalFailure`. No allocation or CUDA activity.
    pub fn to_enu(&self, ecef: [f64; 3]) -> Result<[f64; 3], RowStatus> {
        input(ecef)?;
        let delta = finite(std::array::from_fn(|i| {
            ecef[i] - self.ecef_origin_metres[i]
        }))?;
        let b = self.local_axis_ecef_rows;
        finite(std::array::from_fn(|i| {
            b[3 * i] * delta[0] + b[3 * i + 1] * delta[1] + b[3 * i + 2] * delta[2]
        }))
    }

    /// Map one finite local East/North/Up position in metres to ECEF metres.
    /// Nonfinite input returns `InvalidInput`; nonfinite dot products or
    /// translation return `NumericalFailure`. No allocation or CUDA activity.
    pub fn to_ecef(&self, enu: [f64; 3]) -> Result<[f64; 3], RowStatus> {
        input(enu)?;
        let b = self.local_axis_ecef_rows;
        let delta = finite(std::array::from_fn(|i| {
            b[i] * enu[0] + b[3 + i] * enu[1] + b[6 + i] * enu[2]
        }))?;
        finite(std::array::from_fn(|i| {
            self.ecef_origin_metres[i] + delta[i]
        }))
    }
}

fn input(value: [f64; 3]) -> Result<(), RowStatus> {
    value
        .iter()
        .all(|v| v.is_finite())
        .then_some(())
        .ok_or(RowStatus::InvalidInput)
}

fn finite(value: [f64; 3]) -> Result<[f64; 3], RowStatus> {
    value
        .iter()
        .all(|v| v.is_finite())
        .then_some(value)
        .ok_or(RowStatus::NumericalFailure)
}

fn canonical_sin_cos_degrees(degrees: f64) -> (f64, f64) {
    match degrees {
        0.0 => (0.0, 1.0),
        90.0 => (1.0, 0.0),
        -90.0 => (-1.0, 0.0),
        180.0 | -180.0 => (0.0, -1.0),
        _ => (degrees * (std::f64::consts::PI / 180.0)).sin_cos(),
    }
}
