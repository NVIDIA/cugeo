// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Experimental fp64 three-dimensional coordinate-operation kernels. These
// kernels mirror the registered geocentric, Helmert, and frame families while
// keeping their descriptors private to the CUDA Oxide experiment.

use crate::{__nv_fma, __nv_sincos};
use cuda_device::{DisjointSlice, cuda_module, device, kernel, thread};
use cugeo_proj::experimental::GeocentricNormalization;

pub(crate) const FORWARD: u32 = 0;
pub(crate) const INVERSE: u32 = 1;
pub(crate) const STATIC_EPOCH: u32 = 0;
pub(crate) const FIXED_EPOCH: u32 = 1;
pub(crate) const PER_ROW_EPOCH: u32 = 2;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct GeocentricParameters {
    utm_arithmetic: u32,
    semi_major_metres: f64,
    eccentricity_squared: f64,
    height_min_metres: f64,
    height_max_metres: f64,
    ecef_component_xy_max_metres: f64,
    ecef_component_z_max_metres: f64,
    ecef_radius_min_metres: f64,
    ecef_radius_max_metres: f64,
    polar_semi_minor_metres: f64,
    polar_height_offset_metres: f64,
    normalization: GeocentricNormalization,
}

impl GeocentricParameters {
    /// Prepare geocentric arithmetic and only its demanded UTM stage.
    /// Missing arithmetic capability is `Error::Unsupported`; raw linked PROJ
    /// calibration failures remain `Error::Proj`.
    pub(crate) fn registered(
        profile: u32,
        direction: u32,
        select_utm: impl FnOnce() -> cugeo_proj::Result<u32>,
    ) -> cugeo_proj::Result<Self> {
        let polar_height = if direction == INVERSE {
            Some(cugeo_proj::experimental::geocentric_polar_height()?)
        } else {
            None
        };
        Ok(Self {
            utm_arithmetic: if direction == FORWARD && profile == 4 {
                select_utm()?
            } else {
                0
            },
            semi_major_metres: 6_378_137.0,
            eccentricity_squared: 0.006_694_379_990_141_316_5,
            height_min_metres: -200_000.0,
            height_max_metres: 200_000.0,
            ecef_component_xy_max_metres: 6_578_137.0,
            ecef_component_z_max_metres: 6_556_752.314_245_179,
            ecef_radius_min_metres: 6_156_752.314_245_179,
            ecef_radius_max_metres: 6_578_137.0,
            polar_semi_minor_metres: polar_height.map_or(0.0, |p| p.semi_minor_metres),
            polar_height_offset_metres: polar_height.map_or(0.0, |p| p.height_offset_metres),
            normalization: if direction == INVERSE {
                cugeo_proj::experimental::geocentric_normalization()?
            } else {
                GeocentricNormalization::DirectDivision
            },
        })
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct HelmertParameters {
    profile: u32,
    direction: u32,
    convention: u32,
    epoch_mode: u32,
    source_a: f64,
    source_es: f64,
    target_a: f64,
    target_es: f64,
    tx: f64,
    ty: f64,
    tz: f64,
    rx_arcseconds: f64,
    ry_arcseconds: f64,
    rz_arcseconds: f64,
    scale_ppm: f64,
    dtx: f64,
    dty: f64,
    dtz: f64,
    drx: f64,
    dry: f64,
    drz: f64,
    dscale: f64,
    reference_epoch: f64,
    coordinate_epoch: f64,
    maximum_epoch_delta: f64,
    longitude_min: f64,
    longitude_max: f64,
    latitude_min: f64,
    latitude_max: f64,
    height_min: f64,
    height_max: f64,
    epoch_min: f64,
    epoch_max: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct FrameParameters {
    direction: u32,
    utm_arithmetic: u32,
    qatar_forward: crate::tmerc::TmercForwardParameters,
    qatar_inverse: crate::tmerc::TmercInverseParameters,
    helmert_forward: HelmertParameters,
    helmert_inverse: HelmertParameters,
}

impl FrameParameters {
    pub(crate) fn registered(direction: u32) -> Result<Self, String> {
        if !matches!(direction, FORWARD | INVERSE) {
            return Err("unsupported frame direction".into());
        }
        let (qatar_forward, qatar_inverse) = crate::tmerc::qatar_frame_parameters();
        Ok(Self {
            direction,
            utm_arithmetic: crate::selected_utm_runtime()
                .map_err(|error| error.to_string())?
                .arithmetic,
            qatar_forward,
            qatar_inverse,
            helmert_forward: HelmertParameters::registered(1, FORWARD, STATIC_EPOCH, 0.0)?,
            helmert_inverse: HelmertParameters::registered(1, INVERSE, STATIC_EPOCH, 0.0)?,
        })
    }
}

fn eccentricity_squared(inverse_flattening: f64) -> f64 {
    let flattening = 1.0 / inverse_flattening;
    flattening * (2.0 - flattening)
}

impl HelmertParameters {
    pub(crate) fn registered(
        profile: u32,
        direction: u32,
        epoch_mode: u32,
        coordinate_epoch: f64,
    ) -> Result<Self, String> {
        if !(1..=4).contains(&profile) || !matches!(direction, FORWARD | INVERSE) {
            return Err("unsupported Helmert profile or direction".into());
        }
        let dynamic = profile >= 3;
        if (!dynamic && epoch_mode != STATIC_EPOCH)
            || (dynamic && !matches!(epoch_mode, FIXED_EPOCH | PER_ROW_EPOCH))
        {
            return Err("unsupported Helmert epoch mode".into());
        }
        if dynamic && epoch_mode == FIXED_EPOCH && !(1900.0..=2200.0).contains(&coordinate_epoch) {
            return Err("fixed Helmert coordinate epoch is outside 1900..=2200".into());
        }
        let wgs84_es = eccentricity_squared(298.257_223_563);
        let grs80_es = eccentricity_squared(298.257_222_101);
        let mut p = Self {
            profile,
            direction,
            convention: 0,
            epoch_mode,
            source_a: 6_378_137.0,
            source_es: grs80_es,
            target_a: 6_378_137.0,
            target_es: grs80_es,
            tx: 0.0,
            ty: 0.0,
            tz: 0.0,
            rx_arcseconds: 0.0,
            ry_arcseconds: 0.0,
            rz_arcseconds: 0.0,
            scale_ppm: 0.0,
            dtx: 0.0,
            dty: 0.0,
            dtz: 0.0,
            drx: 0.0,
            dry: 0.0,
            drz: 0.0,
            dscale: 0.0,
            reference_epoch: if dynamic { 2010.0 } else { 0.0 },
            coordinate_epoch: if dynamic { coordinate_epoch } else { 0.0 },
            maximum_epoch_delta: 200.0,
            longitude_min: -180.0,
            longitude_max: 180.0,
            latitude_min: -90.0,
            latitude_max: 90.0,
            height_min: -200_000.0,
            height_max: 200_000.0,
            epoch_min: 1900.0,
            epoch_max: 2200.0,
        };
        match profile {
            1 => {
                p.source_a = 6_378_388.0;
                p.source_es = eccentricity_squared(297.0);
                p.target_es = wgs84_es;
                p.tx = -119.4248;
                p.ty = -303.65872;
                p.tz = -11.00061;
                p.rx_arcseconds = 1.164298;
                p.ry_arcseconds = 0.174458;
                p.rz_arcseconds = 1.096259;
                p.scale_ppm = 3.657065;
                p.longitude_min = 50.69;
                p.longitude_max = 51.68;
                p.latitude_min = 24.55;
                p.latitude_max = 26.20;
                if direction == INVERSE {
                    p.longitude_min = 50.689;
                    p.latitude_min = 24.5506;
                    p.latitude_max = 26.2008;
                    p.height_min = -200_031.0;
                    p.height_max = 199_974.0;
                }
            }
            2 => {
                p.convention = 1;
                p.tx = 0.06155;
                p.ty = -0.01087;
                p.tz = -0.04019;
                p.rx_arcseconds = -0.0394924;
                p.ry_arcseconds = -0.0327221;
                p.rz_arcseconds = -0.0328979;
                p.scale_ppm = -0.009994;
                p.reference_epoch = 0.0;
                p.coordinate_epoch = 0.0;
                p.longitude_min = 93.41;
                p.longitude_max = if direction == INVERSE {
                    173.341
                } else {
                    173.34
                };
                p.latitude_min = -60.55;
                p.latitude_max = if direction == INVERSE { -8.4699 } else { -8.47 };
                if direction == INVERSE {
                    p.height_min = -200_001.0;
                    p.height_max = 200_001.0;
                }
            }
            3 => {
                p.tx = -0.0016;
                p.ty = -0.0019;
                p.tz = -0.0024;
                p.scale_ppm = 0.00002;
                p.dtz = 0.0001;
                p.dscale = -0.00003;
                if direction == INVERSE {
                    p.height_min = -200_001.0;
                    p.height_max = 200_001.0;
                }
            }
            _ => {
                p.convention = 1;
                p.tx = 1.0053;
                p.ty = -1.90921;
                p.tz = -0.54157;
                p.rx_arcseconds = 0.02678138;
                p.ry_arcseconds = -0.00042027;
                p.rz_arcseconds = 0.01093206;
                p.scale_ppm = 0.00036891;
                p.dtx = 0.00079;
                p.dty = -0.0006;
                p.dtz = -0.00144;
                p.drx = 0.00006667;
                p.dry = -0.00075744;
                p.drz = -0.00005133;
                p.dscale = -0.00007201;
                if direction == FORWARD {
                    p.longitude_min = -192.35;
                    p.latitude_min = 14.92;
                    p.latitude_max = 74.71;
                } else {
                    p.latitude_min = 14.9199;
                    p.latitude_max = 74.7101;
                    p.height_min = -200_003.0;
                    p.height_max = 200_003.0;
                }
            }
        }
        Ok(p)
    }
}

#[cuda_module]
pub(crate) mod kernels {
    use super::*;

    const ROW_OK: u8 = 0;
    const ROW_INVALID_INPUT: u8 = 2;
    const ROW_OUT_OF_DOMAIN: u8 = 3;
    const ROW_NUMERICAL_FAILURE: u8 = 4;
    const PI: f64 = core::f64::consts::PI;
    const DEG_TO_RAD: f64 = PI / 180.0;
    const RAD_TO_DEG: f64 = 180.0 / PI;
    const ARCSECONDS_TO_RADIANS: f64 = PI / (180.0 * 3600.0);

    #[device]
    fn operations_fma(a: f64, b: f64, c: f64) -> f64 {
        unsafe { __nv_fma(a, b, c) }
    }

    #[device]
    fn operations_sincos(value: f64) -> (f64, f64) {
        let mut sine = 0.0;
        let mut cosine = 0.0;
        unsafe { __nv_sincos(value, &raw mut sine, &raw mut cosine) };
        (sine, cosine)
    }

    #[device]
    pub(crate) fn geographic_to_ecef(
        lon: f64,
        lat: f64,
        height: f64,
        a: f64,
        es: f64,
    ) -> (f64, f64, f64, bool) {
        let (sin_lat, cos_lat) = operations_sincos(lat * DEG_TO_RAD);
        let (sin_lon, cos_lon) = operations_sincos(lon * DEG_TO_RAD);
        let denominator = operations_fma(-es, sin_lat * sin_lat, 1.0);
        if denominator <= 0.0 || !denominator.is_finite() {
            return (0.0, 0.0, 0.0, false);
        }
        let n = a / denominator.sqrt();
        let x = (n + height) * cos_lat * cos_lon;
        let y = (n + height) * cos_lat * sin_lon;
        let z = (operations_fma(-es, n, n) + height) * sin_lat;
        (x, y, z, x.is_finite() && y.is_finite() && z.is_finite())
    }

    #[device]
    pub(crate) fn ecef_to_geographic(
        x: f64,
        y: f64,
        z: f64,
        a: f64,
        es: f64,
        normalization: GeocentricNormalization,
        polar_height: Option<(f64, f64)>,
    ) -> (f64, f64, f64, bool) {
        let inverse_a = 1.0 / a;
        let (xn, yn, zn) = if normalization as u32 == GeocentricNormalization::DirectDivision as u32
        {
            (x / a, y / a, z / a)
        } else {
            (x * inverse_a, y * inverse_a, z * inverse_a)
        };
        let p = (xn * xn + yn * yn).sqrt();
        if !p.is_finite() || !zn.is_finite() || (p == 0.0 && zn == 0.0) {
            return (0.0, 0.0, 0.0, false);
        }
        let b = (1.0 - es).sqrt();
        let beta_norm = libm::hypot(zn, p * b);
        let cos_beta = if beta_norm == 0.0 {
            1.0
        } else {
            p * b / beta_norm
        };
        let sin_beta = if beta_norm == 0.0 {
            0.0
        } else {
            zn / beta_norm
        };
        let second_es = es / (1.0 - es);
        let numerator = zn + second_es * b * sin_beta * sin_beta * sin_beta;
        let denominator = p - es * cos_beta * cos_beta * cos_beta;
        let latitude_norm = libm::hypot(numerator, denominator);
        let (mut cosine, mut sine) = if latitude_norm == 0.0 {
            (1.0, 0.0)
        } else {
            (denominator / latitude_norm, numerator / latitude_norm)
        };
        let latitude = if denominator <= 0.0 {
            cosine = 0.0;
            sine = libm::copysign(1.0, z);
            libm::copysign(0.5 * PI, z)
        } else {
            libm::atan(numerator / denominator)
        };
        let longitude = libm::atan2(yn, xn);
        let height = match polar_height {
            Some((semi_minor, offset)) if cosine.abs() < 1e-8 => {
                // Admitted polar radii satisfy Sterbenz's subtraction bound;
                // only the addition of the calibrated residual rounds.
                (z.abs() - semi_minor) + offset
            }
            _ if cosine < 1e-6 => {
                let cos_squared = cosine * cosine;
                let sin_squared = sine * sine;
                let b_squared = b * b;
                let radius = a
                    * ((cos_squared + b_squared * b_squared * sin_squared)
                        / (cos_squared + b_squared * sin_squared))
                        .sqrt();
                z.abs() - radius
            }
            _ => a * p / cosine - a / (1.0 - es * sine * sine).sqrt(),
        };
        let lon = longitude * RAD_TO_DEG;
        let lat = latitude * RAD_TO_DEG;
        (
            lon,
            lat,
            height,
            lon.is_finite() && lat.is_finite() && height.is_finite(),
        )
    }

    #[device]
    #[allow(clippy::manual_range_contains)]
    pub(crate) fn helmert_row(
        lon: f64,
        lat: f64,
        height: f64,
        epoch_input: f64,
        p: HelmertParameters,
    ) -> (f64, f64, f64, f64, u8) {
        let longitude_ok = if p.profile == 4 && p.direction == FORWARD {
            (lon >= -192.35 && lon <= -63.88) || (lon >= 167.65 && lon <= 180.0)
        } else if p.profile == 4 {
            (lon >= -180.0 && lon <= -63.879) || (lon >= 167.649 && lon <= 180.0)
        } else {
            lon >= p.longitude_min && lon <= p.longitude_max
        };
        if !longitude_ok
            || lat < p.latitude_min
            || lat > p.latitude_max
            || height < p.height_min
            || height > p.height_max
        {
            return (f64::NAN, f64::NAN, f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
        }
        let epoch = if p.epoch_mode == STATIC_EPOCH {
            p.reference_epoch
        } else if p.epoch_mode == FIXED_EPOCH {
            p.coordinate_epoch
        } else {
            epoch_input
        };
        if !epoch.is_finite()
            || (p.epoch_mode != STATIC_EPOCH && (epoch < p.epoch_min || epoch > p.epoch_max))
        {
            return (f64::NAN, f64::NAN, f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
        }
        let dt = epoch - p.reference_epoch;
        if dt.abs() > p.maximum_epoch_delta {
            return (f64::NAN, f64::NAN, f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
        }
        let (source_a, source_es, target_a, target_es) = if p.direction == FORWARD {
            (p.source_a, p.source_es, p.target_a, p.target_es)
        } else {
            (p.target_a, p.target_es, p.source_a, p.source_es)
        };
        let source = geographic_to_ecef(lon, lat, height, source_a, source_es);
        if !source.3 {
            return (
                f64::NAN,
                f64::NAN,
                f64::NAN,
                f64::NAN,
                ROW_NUMERICAL_FAILURE,
            );
        }
        let tx = operations_fma(p.dtx, dt, p.tx);
        let ty = operations_fma(p.dty, dt, p.ty);
        let tz = operations_fma(p.dtz, dt, p.tz);
        let sign = if p.convention == 0 { 1.0 } else { -1.0 };
        let rx = sign * operations_fma(p.drx, dt, p.rx_arcseconds) * ARCSECONDS_TO_RADIANS;
        let ry = sign * operations_fma(p.dry, dt, p.ry_arcseconds) * ARCSECONDS_TO_RADIANS;
        let rz = sign * operations_fma(p.drz, dt, p.rz_arcseconds) * ARCSECONDS_TO_RADIANS;
        let scale = operations_fma(operations_fma(p.dscale, dt, p.scale_ppm), 1e-6, 1.0);
        let transformed = if p.direction == FORWARD {
            (
                operations_fma(
                    scale,
                    operations_fma(ry, source.2, operations_fma(-rz, source.1, source.0)),
                    tx,
                ),
                operations_fma(
                    scale,
                    operations_fma(-rx, source.2, operations_fma(rz, source.0, source.1)),
                    ty,
                ),
                operations_fma(
                    scale,
                    operations_fma(rx, source.1, operations_fma(-ry, source.0, source.2)),
                    tz,
                ),
            )
        } else {
            let ux = (source.0 - tx) / scale;
            let uy = (source.1 - ty) / scale;
            let uz = (source.2 - tz) / scale;
            (
                operations_fma(-ry, uz, operations_fma(rz, uy, ux)),
                operations_fma(rx, uz, operations_fma(-rz, ux, uy)),
                operations_fma(-rx, uy, operations_fma(ry, ux, uz)),
            )
        };
        let target = ecef_to_geographic(
            transformed.0,
            transformed.1,
            transformed.2,
            target_a,
            target_es,
            GeocentricNormalization::ReciprocalMultiplication,
            None,
        );
        if !target.3 {
            return (
                f64::NAN,
                f64::NAN,
                f64::NAN,
                f64::NAN,
                ROW_NUMERICAL_FAILURE,
            );
        }
        (target.0, target.1, target.2, epoch, ROW_OK)
    }

    #[allow(clippy::too_many_arguments)]
    #[kernel]
    pub fn geocentric_transform(
        input_x: &[f64],
        input_y: &[f64],
        input_z: &[f64],
        mut output_x: DisjointSlice<f64>,
        mut output_y: DisjointSlice<f64>,
        mut output_z: DisjointSlice<f64>,
        mut status: DisjointSlice<u8>,
        profile: u32,
        direction: u32,
        parameters: GeocentricParameters,
    ) {
        let row = thread::index_1d().get();
        if row >= input_x.len() {
            return;
        }
        let mut x = input_x[row];
        let mut y = input_y[row];
        let z = if profile == 1 { input_z[row] } else { 0.0 };
        let mut pre_status = ROW_OK;
        if !x.is_finite() || !y.is_finite() || (profile == 1 && !z.is_finite()) {
            pre_status = ROW_INVALID_INPUT;
        } else if direction == FORWARD && profile == 3 {
            if x.abs() > 20_037_508.342_789_244 || y.abs() > 20_037_508.342_789_248 {
                pre_status = ROW_OUT_OF_DOMAIN;
            } else {
                let inverse_a = 1.0 / parameters.semi_major_metres;
                let lon = x * inverse_a * RAD_TO_DEG;
                let lat = (2.0 * (y * inverse_a).exp().atan() - 0.5 * PI) * RAD_TO_DEG;
                x = lon;
                y = lat;
            }
        } else if direction == FORWARD && profile == 4 {
            let projected =
                crate::kernels::unproject_one_clenshaw(x, y, 31, false, parameters.utm_arithmetic);
            x = projected.0;
            y = projected.1;
            pre_status = projected.2;
        }
        let result = if pre_status != ROW_OK {
            (f64::NAN, f64::NAN, f64::NAN, pre_status)
        } else if direction == FORWARD {
            if ((profile != 3 && profile != 4)
                && (x < -180.0 || x > 180.0 || y < -90.0 || y > 90.0))
                || z < parameters.height_min_metres
                || z > parameters.height_max_metres
            {
                (f64::NAN, f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN)
            } else {
                let converted = geographic_to_ecef(
                    x,
                    y,
                    z,
                    parameters.semi_major_metres,
                    parameters.eccentricity_squared,
                );
                if converted.3 {
                    (converted.0, converted.1, converted.2, ROW_OK)
                } else {
                    (f64::NAN, f64::NAN, f64::NAN, ROW_NUMERICAL_FAILURE)
                }
            }
        } else {
            let radius = libm::hypot(libm::hypot(x, y), z);
            if x.abs() > parameters.ecef_component_xy_max_metres
                || y.abs() > parameters.ecef_component_xy_max_metres
                || z.abs() > parameters.ecef_component_z_max_metres
                || radius < parameters.ecef_radius_min_metres
                || radius > parameters.ecef_radius_max_metres
            {
                (f64::NAN, f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN)
            } else {
                let converted = ecef_to_geographic(
                    x,
                    y,
                    z,
                    parameters.semi_major_metres,
                    parameters.eccentricity_squared,
                    parameters.normalization,
                    Some((
                        parameters.polar_semi_minor_metres,
                        parameters.polar_height_offset_metres,
                    )),
                );
                if !converted.3 {
                    (f64::NAN, f64::NAN, f64::NAN, ROW_NUMERICAL_FAILURE)
                } else if (x != 0.0 || y != 0.0)
                    && (converted.2 < parameters.height_min_metres
                        || converted.2 > parameters.height_max_metres)
                {
                    (f64::NAN, f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN)
                } else {
                    (converted.0, converted.1, converted.2, ROW_OK)
                }
            }
        };
        if let Some(value) = output_x.get_mut(thread::index_1d()) {
            *value = result.0;
        }
        if let Some(value) = output_y.get_mut(thread::index_1d()) {
            *value = result.1;
        }
        if let Some(value) = output_z.get_mut(thread::index_1d()) {
            *value = result.2;
        }
        if let Some(value) = status.get_mut(thread::index_1d()) {
            *value = result.3;
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[kernel]
    pub fn helmert_transform(
        input_x: &[f64],
        input_y: &[f64],
        input_z: &[f64],
        input_epoch: &[f64],
        mut output_x: DisjointSlice<f64>,
        mut output_y: DisjointSlice<f64>,
        mut output_z: DisjointSlice<f64>,
        mut output_epoch: DisjointSlice<f64>,
        mut status: DisjointSlice<u8>,
        parameters: HelmertParameters,
    ) {
        let row = thread::index_1d().get();
        if row >= input_x.len() {
            return;
        }
        let x = input_x[row];
        let y = input_y[row];
        let z = input_z[row];
        let epoch = input_epoch[row];
        let result = if !x.is_finite()
            || !y.is_finite()
            || !z.is_finite()
            || (parameters.epoch_mode == PER_ROW_EPOCH && !epoch.is_finite())
        {
            (f64::NAN, f64::NAN, f64::NAN, f64::NAN, ROW_INVALID_INPUT)
        } else {
            helmert_row(x, y, z, epoch, parameters)
        };
        if let Some(value) = output_x.get_mut(thread::index_1d()) {
            *value = result.0;
        }
        if let Some(value) = output_y.get_mut(thread::index_1d()) {
            *value = result.1;
        }
        if let Some(value) = output_z.get_mut(thread::index_1d()) {
            *value = result.2;
        }
        if let Some(value) = output_epoch.get_mut(thread::index_1d()) {
            *value = result.3;
        }
        if let Some(value) = status.get_mut(thread::index_1d()) {
            *value = result.4;
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[kernel]
    pub fn frame_transform(
        input_x: &[f64],
        input_y: &[f64],
        input_z: &[f64],
        mut output_x: DisjointSlice<f64>,
        mut output_y: DisjointSlice<f64>,
        mut output_z: DisjointSlice<f64>,
        mut status: DisjointSlice<u8>,
        parameters: FrameParameters,
    ) {
        let row = thread::index_1d().get();
        if row >= input_x.len() {
            return;
        }
        let x = input_x[row];
        let y = input_y[row];
        let z = input_z[row];
        let result = if !x.is_finite() || !y.is_finite() || !z.is_finite() {
            (f64::NAN, f64::NAN, f64::NAN, ROW_INVALID_INPUT)
        } else if parameters.direction == INVERSE
            && (!(468_521.629_633_016_54..=568_795.307_785_887_4).contains(&x)
                || !(2_715_194.691_324_701..=2_898_092.843_049_946_2).contains(&y)
                || !(-200_030.711_272_957_76..=199_973.794_545_956).contains(&z))
        {
            (f64::NAN, f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN)
        } else if parameters.direction == FORWARD {
            let projection =
                crate::tmerc::kernels::tmerc_inverse_row(x, y, parameters.qatar_inverse);
            if projection.2 != ROW_OK {
                (f64::NAN, f64::NAN, f64::NAN, projection.2)
            } else {
                let datum = helmert_row(
                    projection.0,
                    projection.1,
                    z,
                    0.0,
                    parameters.helmert_forward,
                );
                if datum.4 != ROW_OK {
                    (f64::NAN, f64::NAN, f64::NAN, datum.4)
                } else {
                    let target = crate::kernels::project_one_clenshaw(
                        datum.0,
                        datum.1,
                        39,
                        false,
                        parameters.utm_arithmetic,
                    );
                    if target.2 == ROW_OK {
                        (target.0, target.1, datum.2, ROW_OK)
                    } else {
                        (f64::NAN, f64::NAN, f64::NAN, target.2)
                    }
                }
            }
        } else {
            let projection =
                crate::kernels::unproject_one_clenshaw(x, y, 39, false, parameters.utm_arithmetic);
            if projection.2 != ROW_OK {
                (f64::NAN, f64::NAN, f64::NAN, projection.2)
            } else {
                let datum = helmert_row(
                    projection.0,
                    projection.1,
                    z,
                    0.0,
                    parameters.helmert_inverse,
                );
                if datum.4 != ROW_OK {
                    (f64::NAN, f64::NAN, f64::NAN, datum.4)
                } else {
                    let target = crate::tmerc::kernels::tmerc_forward_row(
                        datum.0,
                        datum.1,
                        parameters.qatar_forward,
                    );
                    if target.2 == ROW_OK {
                        (target.0, target.1, datum.2, ROW_OK)
                    } else {
                        (f64::NAN, f64::NAN, f64::NAN, target.2)
                    }
                }
            }
        };
        if let Some(value) = output_x.get_mut(thread::index_1d()) {
            *value = result.0;
        }
        if let Some(value) = output_y.get_mut(thread::index_1d()) {
            *value = result.1;
        }
        if let Some(value) = output_z.get_mut(thread::index_1d()) {
            *value = result.2;
        }
        if let Some(value) = status.get_mut(thread::index_1d()) {
            *value = result.3;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn non_utm_geocentric_preparation_survives_utm_selection_failure() {
        let arithmetic = cugeo_proj::UtmProfile::current();
        eprintln!("actual UTM capability: {arithmetic:?}");
        let registry: serde_json::Value =
            serde_json::from_str(include_str!("../../../registry/operations.json")).unwrap();
        let operation = registry["coordinate_operations"]
            .as_array()
            .unwrap()
            .iter()
            .find(|operation| operation["family"] == "geocentric-conversion")
            .unwrap();
        let mut compared = 0;
        for contract in operation["profiles"].as_array().unwrap().iter().rev() {
            for direction in contract["directions"].as_array().unwrap() {
                let fields = serde_json::json!({
                    "kind": "geocentric", "profile": contract["id"], "direction": direction,
                });
                let crate::adapter::AdapterOperation::Geocentric { profile, direction } =
                    crate::adapter::parse_operation(fields.as_object().unwrap()).unwrap()
                else {
                    panic!("geocentric contract must parse as geocentric");
                };
                let direction = match direction {
                    crate::adapter::Direction::Forward => FORWARD,
                    crate::adapter::Direction::Inverse => INVERSE,
                };
                let consumes_utm =
                    contract["id"] == "epsg-32631-height-zero-to-epsg-4978" && direction == FORWARD;
                for error in [
                    cugeo_proj::Error::Unsupported("test-only unclassified arithmetic".into()),
                    cugeo_proj::Error::Proj("test-only preparation failure".into()),
                ] {
                    let mut demanded = false;
                    let prepared = GeocentricParameters::registered(profile, direction, || {
                        demanded = true;
                        Err(error.clone())
                    });
                    if consumes_utm {
                        assert_eq!(
                            prepared.unwrap_err(),
                            error,
                            "selected typed error must propagate"
                        );
                        assert!(demanded, "UTM-consuming mode must demand selection");
                    } else {
                        assert!(
                            prepared.is_ok(),
                            "non-consuming mode must not demand selection: {prepared:?}"
                        );
                        assert!(!demanded, "non-consuming mode must not evaluate selection");
                    }
                }
                let prepared = GeocentricParameters::registered(profile, direction, || {
                    Ok(crate::selected_utm_runtime()?.arithmetic)
                });
                if consumes_utm {
                    match &arithmetic {
                        Ok(_) => {
                            let selected = crate::selected_utm_runtime().unwrap();
                            assert_eq!(prepared.unwrap().utm_arithmetic, selected.arithmetic);
                        }
                        Err(error) => assert_eq!(prepared.unwrap_err(), *error),
                    }
                } else {
                    assert!(
                        prepared.is_ok(),
                        "non-consuming geocentric profile={profile} direction={direction}: {prepared:?}"
                    );
                }
                compared += 1;
            }
        }
        assert_ne!(compared, 0);
    }

    #[test]
    fn registered_operation_parameters_are_typed() {
        let geocentric = GeocentricParameters::registered(1, FORWARD, || {
            Ok(crate::selected_utm_runtime()?.arithmetic)
        })
        .unwrap();
        assert_eq!(geocentric.semi_major_metres, 6_378_137.0);
        assert_eq!(core::mem::size_of::<GeocentricParameters>(), 96);
        assert_eq!(
            core::mem::offset_of!(GeocentricParameters, normalization),
            88
        );
        for profile in 1..=4 {
            for direction in [FORWARD, INVERSE] {
                let epoch_mode = if profile < 3 {
                    STATIC_EPOCH
                } else {
                    FIXED_EPOCH
                };
                let plan =
                    HelmertParameters::registered(profile, direction, epoch_mode, 2020.0).unwrap();
                assert_eq!(plan.profile, profile);
                assert_eq!(plan.direction, direction);
            }
        }
        assert_eq!(
            FrameParameters::registered(FORWARD).unwrap().direction,
            FORWARD
        );
        assert_eq!(
            FrameParameters::registered(INVERSE).unwrap().direction,
            INVERSE
        );
    }
}
