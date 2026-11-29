// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::proj_abi::{
    self as proj, GeocentricIo, GeocentricOptions, GeocentricPlan, ProjBuffer, StatusBuffer,
};
use crate::{Error, Result, SensorModelHandle};
use std::mem::size_of;
use std::ptr;

/// Specialist row outcome; covariance singularity alone is not degeneracy.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RpcUncertaintyStatus {
    Success = 0,
    Unknown = 1,
    InvalidCovariance = 2,
    Degenerate = 3,
    NumericalFailure = 4,
    CoordinateFailure = 5,
    OutsideFootprint = 6,
    InvalidPoint = 7,
}

/// Stable specialist cause, independent of diagnostic text.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RpcUncertaintyCause {
    None = 0,
    CovarianceArithmetic = 1,
    LinearizationArithmetic = 2,
    SummaryArithmetic = 3,
    Coordinate = 4,
    Point = 5,
    CovarianceInput = 6,
    Unobservable = 7,
    MissingUncertainty = 8,
}

/// Static WGS84 ENU basis, caller observation epoch (decimal year), and
/// central ECEF difference step in metres. Height noise is displacement along
/// this frame's Up, independent of correction and image mensuration errors.
/// No realization/epoch operation or ellipsoidal-height inference is selected.
#[derive(Clone, Copy)]
pub struct RpcUncertaintyOptions {
    pub(crate) anchor: [f64; 3],
    pub(crate) basis: [f64; 9],
    pub(crate) observation_epoch: f64,
    pub(crate) step_metres: f64,
}

impl RpcUncertaintyOptions {
    pub fn new(anchor: [f64; 3], observation_epoch: f64, step_metres: f64) -> Result<Self> {
        proj::check_abi()?;
        if !observation_epoch.is_finite() || !step_metres.is_finite() || step_metres <= 0. {
            return Err(Error::InvalidArgument(
                "RPC uncertainty requires finite epoch and positive finite difference step".into(),
            ));
        }
        let mut frame = proj::EnuFrame {
            abi_size: size_of::<proj::EnuFrame>() as u32,
            reserved: 0,
            anchor: [0.; 3],
            origin: [0.; 3],
            basis: [0.; 9],
        };
        let mut status = 255;
        let mut error = proj::error_record();
        proj::check(
            unsafe {
                proj::cugeo_proj_wgs84_enu_frame_prepare(
                    &anchor,
                    &mut frame,
                    &mut status,
                    &mut error,
                )
            },
            &error,
            "prepare RPC uncertainty ENU frame",
        )?;
        if status != 0 {
            return Err(Error::InvalidArgument(
                "RPC uncertainty ENU anchor is not representable".into(),
            ));
        }
        Ok(Self {
            anchor,
            basis: frame.basis,
            observation_epoch,
            step_metres,
        })
    }
    pub fn anchor(&self) -> [f64; 3] {
        self.anchor
    }
    pub fn observation_epoch(&self) -> f64 {
        self.observation_epoch
    }
    pub fn step_metres(&self) -> f64 {
        self.step_metres
    }
}

/// Sample/line pixels; sample/line by XYZ then ENU derivatives; sample/line
/// by `(a0,a1,a2,b0,b1,b2)` derivatives; ENU covariance; LE90 and circular CE90.
/// Each field is row-major; covariance is m², ground derivatives pixels/m.
/// Failed derivatives invalidate all values. Failed uncertainty leaves the
/// first 26 derivative/pixel values valid and the final 11 unspecified.
#[derive(Clone, Debug)]
pub struct RpcUncertaintyRow {
    pub values: [f64; 37],
    pub derivative_status: RpcUncertaintyStatus,
    pub uncertainty_status: RpcUncertaintyStatus,
    pub cause: RpcUncertaintyCause,
}

impl RpcUncertaintyRow {
    pub(crate) fn failure(status: RpcUncertaintyStatus, cause: RpcUncertaintyCause) -> Self {
        Self {
            values: [f64::NAN; 37],
            derivative_status: status,
            uncertainty_status: status,
            cause,
        }
    }
    pub(crate) fn statuses(&self) -> [u32; 3] {
        [
            self.derivative_status as u32,
            self.uncertainty_status as u32,
            self.cause as u32,
        ]
    }
}

pub(crate) fn inverse_plan() -> Result<GeocentricPlan> {
    let options = GeocentricOptions {
        abi_size: size_of::<GeocentricOptions>() as u32,
        profile: 1,
        direction: 1,
        dimensions: 3,
        always_xy: 1,
        allow_ballpark: 0,
        allow_network: 0,
        reserved: 0,
    };
    let mut plan = GeocentricPlan {
        integers: [0; 8],
        scalars: [0.; 8],
    };
    let mut error = proj::error_record();
    proj::check(
        unsafe { proj::cugeo_proj_geocentric_plan_create_v1(&options, &mut plan, &mut error) },
        &error,
        "prepare RPC uncertainty geocentric inverse",
    )?;
    Ok(plan)
}

pub(crate) fn coordinate_io(
    input: [*mut f64; 3],
    output: [*mut f64; 3],
    status: *mut u8,
    count: usize,
) -> GeocentricIo {
    let buffer = |data: *mut f64| ProjBuffer {
        abi_size: size_of::<ProjBuffer>() as u32,
        reserved: 0,
        data: data.cast(),
        extent_bytes: count * 8,
        offset_bytes: 0,
        stride_bytes: 8,
        count,
    };
    GeocentricIo {
        abi_size: size_of::<GeocentricIo>() as u32,
        reserved: 0,
        x: buffer(input[0]),
        y: buffer(input[1]),
        z: buffer(input[2]),
        out_x: buffer(output[0]),
        out_y: buffer(output[1]),
        out_z: buffer(output[2]),
        input_validity: ptr::null(),
        output_validity: ptr::null_mut(),
        status: StatusBuffer {
            abi_size: size_of::<StatusBuffer>() as u32,
            reserved: 0,
            data: status,
            extent_bytes: count,
            offset_bytes: 0,
            stride_bytes: 1,
            count,
        },
    }
}

extern "C" {
    fn cugeo_raster_uncertainty_stencil_impl(
        x: f64,
        y: f64,
        step: f64,
        longitude: *const f64,
    ) -> u32;
    fn cugeo_raster_uncertainty_host_impl(
        g: *const f64,
        a: *const f64,
        correction: *const f64,
        q: *const f64,
        known: u32,
        c: *mut f64,
        cause: *mut u32,
    ) -> u32;
}

impl SensorModelHandle {
    /// Synchronous FP64 central differences and independent zero-mean Gaussian
    /// propagation. Points are packed EPSG:4978 XYZ metres. Noise rows contain
    /// row-major correction6x6, mensuration2x2 (sample,line), Up variance.
    /// Known bits 1/2/4 declare those blocks; zero bits mean unknown, not zero.
    /// Within-block correlations are supported; all three blocks are independent.
    pub fn uncertainty_host(
        &self,
        options: &RpcUncertaintyOptions,
        points: &[[f64; 3]],
        noise: &[[f64; 41]],
        known: &[u8],
    ) -> Result<Vec<RpcUncertaintyRow>> {
        let mut output = Vec::new();
        output
            .try_reserve_exact(points.len())
            .map_err(|_| Error::ResourceLimit("RPC uncertainty output allocation failed".into()))?;
        output.resize_with(points.len(), || {
            RpcUncertaintyRow::failure(
                RpcUncertaintyStatus::NumericalFailure,
                RpcUncertaintyCause::Point,
            )
        });
        self.uncertainty_host_into(options, points, noise, known, &mut output)?;
        Ok(output)
    }

    pub fn uncertainty_host_into(
        &self,
        options: &RpcUncertaintyOptions,
        points: &[[f64; 3]],
        noise: &[[f64; 41]],
        known: &[u8],
        output: &mut [RpcUncertaintyRow],
    ) -> Result<()> {
        if points.len() != noise.len() || points.len() != known.len() || output.len() < points.len()
        {
            return Err(Error::Buffer(
                "RPC uncertainty point/noise/known/output lengths differ".into(),
            ));
        }
        let plan = inverse_plan()?;
        let (model, correction) = self.rpc_parts();
        for ((point, (q, known)), out) in points
            .iter()
            .zip(noise.iter().zip(known))
            .zip(output.iter_mut())
        {
            *out = RpcUncertaintyRow::failure(
                RpcUncertaintyStatus::CoordinateFailure,
                RpcUncertaintyCause::Coordinate,
            );
            if point.iter().any(|v| !v.is_finite()) {
                *out = RpcUncertaintyRow::failure(
                    RpcUncertaintyStatus::InvalidPoint,
                    RpcUncertaintyCause::Point,
                );
                continue;
            }
            if unsafe {
                cugeo_raster_uncertainty_stencil_impl(
                    point[0],
                    point[1],
                    options.step_metres,
                    ptr::null(),
                )
            } != 0
            {
                *out = RpcUncertaintyRow::failure(
                    RpcUncertaintyStatus::Degenerate,
                    RpcUncertaintyCause::Unobservable,
                );
                continue;
            }
            let mut xyz = [[0.; 7]; 3];
            let mut llh = [[0.; 7]; 3];
            let mut status = [255; 7];
            for axis in 0..3 {
                xyz[axis].fill(point[axis]);
                xyz[axis][1 + 2 * axis] += options.step_metres;
                xyz[axis][2 + 2 * axis] -= options.step_metres;
            }
            let io = coordinate_io(
                xyz.each_mut().map(|v| v.as_mut_ptr()),
                llh.each_mut().map(|v| v.as_mut_ptr()),
                status.as_mut_ptr(),
                7,
            );
            let mut error = proj::error_record();
            proj::check(
                unsafe { proj::cugeo_proj_geocentric_transform_host_v1(&plan, &io, &mut error) },
                &error,
                "evaluate RPC uncertainty geocentric stencil",
            )?;
            if status.iter().any(|v| *v != 0) {
                continue;
            }
            let chart = llh[0]
                .map(|longitude| crate::rpc::longitude_delta(longitude, model.geotiff_tag()[5]));
            if unsafe {
                cugeo_raster_uncertainty_stencil_impl(
                    point[0],
                    point[1],
                    options.step_metres,
                    chart.as_ptr(),
                )
            } != 0
            {
                *out = RpcUncertaintyRow::failure(
                    RpcUncertaintyStatus::Degenerate,
                    RpcUncertaintyCause::Unobservable,
                );
                continue;
            }
            if !model.footprint_contains(llh[0][0], llh[1][0]) {
                *out = RpcUncertaintyRow::failure(
                    RpcUncertaintyStatus::OutsideFootprint,
                    RpcUncertaintyCause::Point,
                );
                continue;
            }
            let mut pixels = [(0., 0.); 7];
            let mut centers = [(0., 0.); 7];
            let mut raw = (0., 0.);
            let mut valid = true;
            for i in 0..7 {
                if let Some(p) = model.evaluate_pixels(llh[0][i], llh[1][i], llh[2][i], correction)
                {
                    pixels[i] = p.corrected;
                    centers[i] = p.centers;
                    if i == 0 {
                        raw = p.centers;
                    }
                } else {
                    valid = false;
                    break;
                }
            }
            *out = RpcUncertaintyRow::failure(
                RpcUncertaintyStatus::NumericalFailure,
                RpcUncertaintyCause::LinearizationArithmetic,
            );
            if !valid {
                continue;
            }
            out.values[0] = pixels[0].0;
            out.values[1] = pixels[0].1;
            for axis in 0..3 {
                let width = xyz[axis][1 + 2 * axis] - xyz[axis][2 + 2 * axis];
                if width == 0. || !width.is_finite() {
                    valid = false;
                    break;
                }
                let ds = (centers[1 + 2 * axis].0 - centers[2 + 2 * axis].0) / width;
                let dl = (centers[1 + 2 * axis].1 - centers[2 + 2 * axis].1) / width;
                let p = correction.parameters();
                out.values[2 + axis] = p[4] * dl + p[5] * ds;
                out.values[5 + axis] = p[1] * dl + p[2] * ds;
            }
            for row in 0..2 {
                for axis in 0..3 {
                    out.values[8 + row * 3 + axis] = (0..3)
                        .map(|k| out.values[2 + row * 3 + k] * options.basis[axis * 3 + k])
                        .sum();
                }
            }
            out.values[14..26]
                .copy_from_slice(&[0., 0., 0., 1., raw.1, raw.0, 1., raw.1, raw.0, 0., 0., 0.]);
            if !valid || out.values[..26].iter().any(|v| !v.is_finite()) {
                continue;
            }
            out.derivative_status = RpcUncertaintyStatus::Success;
            let mut cause = 0;
            let s = unsafe {
                cugeo_raster_uncertainty_host_impl(
                    out.values[8..].as_ptr(),
                    out.values[14..].as_ptr(),
                    correction.parameters().as_ptr(),
                    q.as_ptr(),
                    u32::from(*known),
                    out.values[26..].as_mut_ptr(),
                    &mut cause,
                )
            };
            out.uncertainty_status = match s {
                0 => RpcUncertaintyStatus::Success,
                1 => RpcUncertaintyStatus::Unknown,
                2 => RpcUncertaintyStatus::InvalidCovariance,
                3 => RpcUncertaintyStatus::Degenerate,
                _ => RpcUncertaintyStatus::NumericalFailure,
            };
            out.cause = match cause {
                0 => RpcUncertaintyCause::None,
                1 => RpcUncertaintyCause::CovarianceArithmetic,
                2 => RpcUncertaintyCause::LinearizationArithmetic,
                3 => RpcUncertaintyCause::SummaryArithmetic,
                6 => RpcUncertaintyCause::CovarianceInput,
                7 => RpcUncertaintyCause::Unobservable,
                8 => RpcUncertaintyCause::MissingUncertainty,
                _ => {
                    return Err(Error::Internal(
                        "unrecognized native uncertainty cause".into(),
                    ))
                }
            };
        }
        Ok(())
    }
}
