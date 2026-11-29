// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Experimental fp64 Oblique Stereographic and Winkel Tripel CUDA Oxide
// kernels. The canonical cugeo-proj plan owns all setup and domain selection.

use crate::cuda_argument_layouts::{self as layout, slot};
use crate::{__nv_fma, __nv_sincos};
use cuda_device::{DisjointSlice, cuda_module, device, kernel, thread};

const FORWARD: u32 = 1;
const INVERSE: u32 = 2;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct StereaParameters {
    a: f64,
    e: f64,
    scale_factor: f64,
    central_meridian: f64,
    false_easting: f64,
    false_northing: f64,
    gauss_multiplier: f64,
    inverse_gauss_multiplier: f64,
    normalized_gauss_radius: f64,
    twice_normalized_gauss_radius: f64,
    log_origin_constant: f64,
    sine_conformal_origin: f64,
    cosine_conformal_origin: f64,
    forward_lon_min: f64,
    forward_lon_max: f64,
    forward_lat_min: f64,
    forward_lat_max: f64,
    inverse_x_min: f64,
    inverse_x_max: f64,
    inverse_y_min: f64,
    inverse_y_max: f64,
    maximum_projected_radius: f64,
    projected_residual_budget: f64,
    geographic_correction_budget: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct WintriParameters {
    radius: f64,
    standard_parallel: f64,
    cosine_standard_parallel: f64,
    central_meridian: f64,
    false_easting: f64,
    false_northing: f64,
    forward_lon_min: f64,
    forward_lon_max: f64,
    forward_lat_min: f64,
    forward_lat_max: f64,
    inverse_x_min: f64,
    inverse_x_max: f64,
    inverse_y_min: f64,
    inverse_y_max: f64,
    projected_residual_budget: f64,
    geographic_correction_budget: f64,
    minimum_relative_determinant: f64,
    series_alpha_squared: f64,
    inverse_radius: f64,
    maximum_x: f64,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum RepairPlan {
    Sterea {
        direction: u32,
        parameters: StereaParameters,
    },
    Wintri {
        direction: u32,
        parameters: WintriParameters,
    },
}

fn ordered(lower: f64, upper: f64) -> bool {
    lower.is_finite() && upper.is_finite() && lower <= upper
}

impl RepairPlan {
    pub(crate) fn from_wire(wire: &cugeo_proj::experimental::CudaPlanWire) -> Result<Self, String> {
        if wire.argument_layout_version != layout::ARGUMENT_LAYOUT_VERSION
            || !matches!(wire.direction, FORWARD | INVERSE)
        {
            return Err("unsupported repair CUDA plan".into());
        }
        let v = &wire.parameters;
        if wire.method == layout::method::OBLIQUE_STEREOGRAPHIC {
            if v[slot::oblique_stereographic::ALGORITHM_VARIANT] != 0.0 {
                return Err("unsupported Oblique Stereographic algorithm".into());
            }
            let p = StereaParameters {
                a: v[slot::oblique_stereographic::SEMI_MAJOR_METRES],
                e: v[slot::oblique_stereographic::ECCENTRICITY],
                scale_factor: v[slot::oblique_stereographic::SCALE_FACTOR],
                central_meridian: v[slot::oblique_stereographic::CENTRAL_MERIDIAN_RADIANS],
                false_easting: v[slot::oblique_stereographic::FALSE_EASTING_METRES],
                false_northing: v[slot::oblique_stereographic::FALSE_NORTHING_METRES],
                gauss_multiplier: v[slot::oblique_stereographic::GAUSS_MULTIPLIER],
                inverse_gauss_multiplier: v[slot::oblique_stereographic::INVERSE_GAUSS_MULTIPLIER],
                normalized_gauss_radius: v[slot::oblique_stereographic::NORMALIZED_GAUSS_RADIUS],
                twice_normalized_gauss_radius: v
                    [slot::oblique_stereographic::TWICE_NORMALIZED_GAUSS_RADIUS],
                log_origin_constant: v[slot::oblique_stereographic::LOG_ORIGIN_CONSTANT],
                sine_conformal_origin: v[slot::oblique_stereographic::SINE_CONFORMAL_ORIGIN],
                cosine_conformal_origin: v[slot::oblique_stereographic::COSINE_CONFORMAL_ORIGIN],
                forward_lon_min: v[slot::oblique_stereographic::FORWARD_LONGITUDE_MIN_DEGREES],
                forward_lon_max: v[slot::oblique_stereographic::FORWARD_LONGITUDE_MAX_DEGREES],
                forward_lat_min: v[slot::oblique_stereographic::FORWARD_LATITUDE_MIN_DEGREES],
                forward_lat_max: v[slot::oblique_stereographic::FORWARD_LATITUDE_MAX_DEGREES],
                inverse_x_min: v[slot::oblique_stereographic::INVERSE_X_MIN_METRES],
                inverse_x_max: v[slot::oblique_stereographic::INVERSE_X_MAX_METRES],
                inverse_y_min: v[slot::oblique_stereographic::INVERSE_Y_MIN_METRES],
                inverse_y_max: v[slot::oblique_stereographic::INVERSE_Y_MAX_METRES],
                maximum_projected_radius: v
                    [slot::oblique_stereographic::MAXIMUM_PROJECTED_RADIUS_METRES],
                projected_residual_budget: v
                    [slot::oblique_stereographic::PROJECTED_RESIDUAL_BUDGET_METRES],
                geographic_correction_budget: v
                    [slot::oblique_stereographic::GEOGRAPHIC_CORRECTION_BUDGET_METRES],
            };
            if !p.valid() {
                return Err("invalid Oblique Stereographic Rust SIMT parameters".into());
            }
            return Ok(Self::Sterea {
                direction: wire.direction,
                parameters: p,
            });
        }
        if wire.method == layout::method::WINKEL_TRIPEL {
            if v[slot::winkel_tripel::ALGORITHM_VARIANT] != 0.0 {
                return Err("unsupported Winkel Tripel algorithm".into());
            }
            let radius = v[slot::winkel_tripel::RADIUS_METRES];
            let cosine = v[slot::winkel_tripel::COSINE_STANDARD_PARALLEL];
            let p = WintriParameters {
                radius,
                standard_parallel: v[slot::winkel_tripel::STANDARD_PARALLEL_RADIANS],
                cosine_standard_parallel: cosine,
                central_meridian: v[slot::winkel_tripel::CENTRAL_MERIDIAN_RADIANS],
                false_easting: v[slot::winkel_tripel::FALSE_EASTING_METRES],
                false_northing: v[slot::winkel_tripel::FALSE_NORTHING_METRES],
                forward_lon_min: v[slot::winkel_tripel::FORWARD_LONGITUDE_MIN_DEGREES],
                forward_lon_max: v[slot::winkel_tripel::FORWARD_LONGITUDE_MAX_DEGREES],
                forward_lat_min: v[slot::winkel_tripel::FORWARD_LATITUDE_MIN_DEGREES],
                forward_lat_max: v[slot::winkel_tripel::FORWARD_LATITUDE_MAX_DEGREES],
                inverse_x_min: v[slot::winkel_tripel::INVERSE_X_MIN_METRES],
                inverse_x_max: v[slot::winkel_tripel::INVERSE_X_MAX_METRES],
                inverse_y_min: v[slot::winkel_tripel::INVERSE_Y_MIN_METRES],
                inverse_y_max: v[slot::winkel_tripel::INVERSE_Y_MAX_METRES],
                projected_residual_budget: v[slot::winkel_tripel::PROJECTED_RESIDUAL_BUDGET_METRES],
                geographic_correction_budget: v
                    [slot::winkel_tripel::GEOGRAPHIC_CORRECTION_BUDGET_METRES],
                minimum_relative_determinant: v[slot::winkel_tripel::MINIMUM_RELATIVE_DETERMINANT],
                series_alpha_squared: v[slot::winkel_tripel::SERIES_ALPHA_SQUARED],
                inverse_radius: 1.0 / radius,
                maximum_x: 0.5 * core::f64::consts::PI * (1.0 + cosine),
            };
            if !p.valid() {
                return Err("invalid Winkel Tripel Rust SIMT parameters".into());
            }
            return Ok(Self::Wintri {
                direction: wire.direction,
                parameters: p,
            });
        }
        Err("unsupported repair CUDA plan".into())
    }
}

impl StereaParameters {
    fn valid(self) -> bool {
        self.a.is_finite()
            && self.a > 0.0
            && self.e.is_finite()
            && (0.0..1.0).contains(&self.e)
            && self.scale_factor.is_finite()
            && self.scale_factor > 0.0
            && self.gauss_multiplier.is_finite()
            && self.gauss_multiplier > 0.0
            && self.inverse_gauss_multiplier.is_finite()
            && self.inverse_gauss_multiplier > 0.0
            && self.normalized_gauss_radius.is_finite()
            && self.normalized_gauss_radius > 0.0
            && self.maximum_projected_radius.is_finite()
            && self.maximum_projected_radius > 0.0
            && self.projected_residual_budget.is_finite()
            && self.projected_residual_budget > 0.0
            && self.geographic_correction_budget.is_finite()
            && self.geographic_correction_budget > 0.0
            && ordered(self.forward_lon_min, self.forward_lon_max)
            && ordered(self.forward_lat_min, self.forward_lat_max)
            && ordered(self.inverse_x_min, self.inverse_x_max)
            && ordered(self.inverse_y_min, self.inverse_y_max)
    }
}

impl WintriParameters {
    fn valid(self) -> bool {
        self.radius.is_finite()
            && self.radius > 0.0
            && self.standard_parallel.is_finite()
            && self.standard_parallel.abs() < 0.5 * core::f64::consts::PI
            && self.cosine_standard_parallel.is_finite()
            && self.cosine_standard_parallel > 0.0
            && self.projected_residual_budget.is_finite()
            && self.projected_residual_budget > 0.0
            && self.geographic_correction_budget.is_finite()
            && self.geographic_correction_budget > 0.0
            && self.minimum_relative_determinant.is_finite()
            && self.minimum_relative_determinant > 0.0
            && self.series_alpha_squared.is_finite()
            && self.series_alpha_squared > 0.0
            && ordered(self.forward_lon_min, self.forward_lon_max)
            && ordered(self.forward_lat_min, self.forward_lat_max)
            && ordered(self.inverse_x_min, self.inverse_x_max)
            && ordered(self.inverse_y_min, self.inverse_y_max)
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
    const HALF_PI: f64 = 0.5 * PI;
    const TWO_PI: f64 = 2.0 * PI;
    const DEG_TO_RAD: f64 = PI / 180.0;
    const RAD_TO_DEG: f64 = 180.0 / PI;

    #[device]
    fn repair_fma(a: f64, b: f64, c: f64) -> f64 {
        unsafe { __nv_fma(a, b, c) }
    }

    #[device]
    fn repair_sincos(value: f64) -> (f64, f64) {
        let mut sine = 0.0;
        let mut cosine = 0.0;
        unsafe { __nv_sincos(value, &raw mut sine, &raw mut cosine) };
        (sine, cosine)
    }

    #[device]
    fn repair_atanh(value: f64) -> f64 {
        0.5 * ((1.0 + value) / (1.0 - value)).ln()
    }

    #[device]
    fn repair_asinh(value: f64) -> f64 {
        (value + (value * value + 1.0).sqrt()).ln()
    }

    #[device]
    fn repair_tanh(value: f64) -> f64 {
        let z = (-value.abs()).exp();
        libm::copysign((1.0 - z * z) / (1.0 + z * z), value)
    }

    #[device]
    fn repair_sech(value: f64) -> f64 {
        let z = (-value.abs()).exp();
        2.0 * z / (1.0 + z * z)
    }

    #[device]
    fn repair_delta(lon: f64, origin: f64) -> f64 {
        let mut delta = lon * DEG_TO_RAD - origin;
        if delta < -PI {
            delta += TWO_PI;
        } else if delta > PI {
            delta -= TWO_PI;
        }
        delta
    }

    #[device]
    fn repair_longitude(delta: f64, origin: f64, lower: f64, upper: f64) -> f64 {
        let unwrapped = delta + origin;
        let wrapped = unwrapped - TWO_PI * crate::round_ties_even(unwrapped / TWO_PI);
        let mut lon = wrapped * RAD_TO_DEG;
        if lon < lower || lon > upper {
            lon += 360.0 * crate::round_ties_even((lower + 0.5 * (upper - lower) - lon) / 360.0);
        }
        lon
    }

    #[device]
    fn repair_snap(value: f64, lower: f64, upper: f64) -> f64 {
        let tolerance = 64.0 * f64::EPSILON * 1.0f64.max(lower.abs().max(upper.abs()));
        if value < lower && lower - value <= tolerance {
            lower
        } else if value > upper && value - upper <= tolerance {
            upper
        } else {
            value
        }
    }

    #[device]
    fn sterea_domain(lon: f64, lat: f64, p: StereaParameters) -> bool {
        lon >= p.forward_lon_min
            && lon <= p.forward_lon_max
            && lat >= p.forward_lat_min
            && lat <= p.forward_lat_max
    }

    #[device]
    fn sterea_isometric(phi: f64, e: f64) -> f64 {
        let (sine, cosine) = repair_sincos(phi);
        repair_asinh(sine / cosine) - e * repair_atanh(e * sine)
    }

    #[device]
    fn sterea_forward_local(delta: f64, phi: f64, p: StereaParameters) -> (f64, f64, bool) {
        let lambda = p.gauss_multiplier * delta;
        if lambda.abs() > PI + 16.0 * f64::EPSILON * PI {
            return (0.0, 0.0, false);
        }
        let q = p.log_origin_constant + p.gauss_multiplier * sterea_isometric(phi, p.e);
        let sin_chi = repair_tanh(q);
        let cos_chi = repair_sech(q);
        let (sin_lambda, cos_lambda) = repair_sincos(lambda);
        let denominator = 1.0
            + p.sine_conformal_origin * sin_chi
            + p.cosine_conformal_origin * cos_chi * cos_lambda;
        if denominator <= 0.0 {
            return (0.0, 0.0, false);
        }
        let scale = p.a * p.scale_factor * p.twice_normalized_gauss_radius / denominator;
        let x = scale * cos_chi * sin_lambda;
        let y = scale
            * (p.cosine_conformal_origin * sin_chi
                - p.sine_conformal_origin * cos_chi * cos_lambda);
        (
            x,
            y,
            x.is_finite() && y.is_finite() && libm::hypot(x, y) <= p.maximum_projected_radius,
        )
    }

    #[device]
    fn sterea_forward(lon: f64, lat: f64, p: StereaParameters) -> (f64, f64, u8) {
        if !sterea_domain(lon, lat, p) {
            return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
        }
        let local =
            sterea_forward_local(repair_delta(lon, p.central_meridian), lat * DEG_TO_RAD, p);
        if !local.2 {
            return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
        }
        (
            p.false_easting + local.0,
            p.false_northing + local.1,
            ROW_OK,
        )
    }

    #[device]
    #[allow(clippy::manual_clamp)]
    fn sterea_inverse(x: f64, y: f64, p: StereaParameters) -> (f64, f64, u8) {
        if x < p.inverse_x_min || x > p.inverse_x_max || y < p.inverse_y_min || y > p.inverse_y_max
        {
            return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
        }
        let dx = x - p.false_easting;
        let dy = y - p.false_northing;
        if libm::hypot(dx, dy) > p.maximum_projected_radius {
            return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
        }
        let divisor = p.a * p.scale_factor;
        let u = dx / divisor;
        let v = dy / divisor;
        let (sin_chi, lambda) = if u == 0.0 && v == 0.0 {
            (p.sine_conformal_origin, 0.0)
        } else {
            let inverse_r = 2.0 / p.twice_normalized_gauss_radius;
            let su = u * inverse_r;
            let sv = v * inverse_r;
            let quarter = 0.25 * repair_fma(su, su, sv * sv);
            let argument = (((1.0 - quarter) * p.sine_conformal_origin
                + sv * p.cosine_conformal_origin)
                / (1.0 + quarter))
                .max(-1.0)
                .min(1.0);
            (
                argument,
                libm::atan2(
                    su,
                    (1.0 - quarter) * p.cosine_conformal_origin - sv * p.sine_conformal_origin,
                ),
            )
        };
        let delta = lambda * p.inverse_gauss_multiplier;
        let target = (repair_atanh(sin_chi) - p.log_origin_constant) * p.inverse_gauss_multiplier;
        let mut phi = repair_tanh(target).asin();
        let mut iteration = 0;
        while iteration < 10 {
            let (sine, cosine) = repair_sincos(phi);
            let e_sine = p.e * sine;
            let residual = repair_asinh(sine / cosine) - p.e * repair_atanh(e_sine) - target;
            let correction = residual * cosine * (1.0 - e_sine * e_sine) / (1.0 - p.e * p.e);
            phi = (phi - correction).max(-HALF_PI).min(HALF_PI);
            if correction.abs() * p.a <= p.geographic_correction_budget {
                break;
            }
            iteration += 1;
        }
        let check = sterea_forward_local(delta, phi, p);
        if !check.2 || libm::hypot(check.0 - dx, check.1 - dy) > p.projected_residual_budget {
            return (f64::NAN, f64::NAN, ROW_NUMERICAL_FAILURE);
        }
        let lon = repair_snap(
            repair_longitude(
                delta,
                p.central_meridian,
                p.forward_lon_min,
                p.forward_lon_max,
            ),
            p.forward_lon_min,
            p.forward_lon_max,
        );
        let lat = repair_snap(phi * RAD_TO_DEG, p.forward_lat_min, p.forward_lat_max);
        if sterea_domain(lon, lat, p) {
            (lon, lat, ROW_OK)
        } else {
            (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN)
        }
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct WintriEvaluation {
        x: f64,
        y: f64,
        j11: f64,
        j12: f64,
        j21: f64,
        j22: f64,
    }

    #[device]
    #[allow(clippy::manual_clamp)]
    fn wintri_evaluate(lambda: f64, phi: f64, p: WintriParameters) -> (WintriEvaluation, bool) {
        let (sin_phi, cos_phi) = repair_sincos(phi);
        let (sin_half, cos_half) = repair_sincos(0.5 * lambda);
        let d = cos_phi * cos_half;
        let alpha = d.max(-1.0).min(1.0).acos();
        let t = alpha * alpha;
        let (b, g) = if t <= p.series_alpha_squared {
            (
                repair_fma(
                    t,
                    repair_fma(t, repair_fma(t, 7.0 / 360.0, 1.0 / 6.0), 1.0),
                    1.0,
                ),
                repair_fma(t, repair_fma(t, 2.0 / 15.0, 1.0 / 3.0), 1.0 / 3.0),
            )
        } else {
            let sin_alpha = ((1.0 - d) * (1.0 + d)).max(0.0).sqrt();
            if sin_alpha <= 0.0 {
                return (
                    WintriEvaluation {
                        x: 0.0,
                        y: 0.0,
                        j11: 0.0,
                        j12: 0.0,
                        j21: 0.0,
                        j22: 0.0,
                    },
                    false,
                );
            }
            (
                alpha / sin_alpha,
                (sin_alpha - alpha * d) / (sin_alpha * sin_alpha * sin_alpha),
            )
        };
        let cos_sin = cos_phi * sin_half;
        let sin_sin = sin_phi * sin_half;
        (
            WintriEvaluation {
                x: 0.5 * lambda * p.cosine_standard_parallel + cos_sin * b,
                y: 0.5 * (phi + sin_phi * b),
                j11: 0.5 * (p.cosine_standard_parallel + d * b + cos_sin * cos_sin * g),
                j12: sin_sin * (d * g - b),
                j21: 0.25 * sin_sin * cos_phi * g,
                j22: 0.5 * (1.0 + cos_phi * b + sin_phi * sin_phi * cos_half * g),
            },
            true,
        )
    }

    #[device]
    fn wintri_domain(lon: f64, lat: f64, p: WintriParameters) -> bool {
        lon >= p.forward_lon_min
            && lon <= p.forward_lon_max
            && lat >= p.forward_lat_min
            && lat <= p.forward_lat_max
    }

    #[device]
    fn wintri_map(lambda: f64, phi: f64, p: WintriParameters) -> (f64, f64, bool) {
        if lambda == 0.0 {
            return (lambda, phi, true);
        }
        if phi == 0.0 {
            return (0.5 * lambda * (1.0 + p.cosine_standard_parallel), phi, true);
        }
        if phi.abs() == HALF_PI {
            return (0.5 * lambda * p.cosine_standard_parallel, phi, true);
        }
        let value = wintri_evaluate(lambda, phi, p);
        (value.0.x, value.0.y, value.1)
    }

    #[device]
    fn wintri_forward(lon: f64, lat: f64, p: WintriParameters) -> (f64, f64, u8) {
        if !wintri_domain(lon, lat, p) {
            return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
        }
        let mapped = wintri_map(repair_delta(lon, p.central_meridian), lat * DEG_TO_RAD, p);
        if !mapped.2 {
            return (f64::NAN, f64::NAN, ROW_NUMERICAL_FAILURE);
        }
        (
            repair_fma(p.radius, mapped.0, p.false_easting),
            repair_fma(p.radius, mapped.1, p.false_northing),
            ROW_OK,
        )
    }

    #[device]
    #[allow(clippy::manual_clamp)]
    fn wintri_inverse(x: f64, y: f64, p: WintriParameters) -> (f64, f64, u8) {
        if x < p.inverse_x_min || x > p.inverse_x_max || y < p.inverse_y_min || y > p.inverse_y_max
        {
            return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
        }
        let target_x = (x - p.false_easting) * p.inverse_radius;
        let target_y = (y - p.false_northing) * p.inverse_radius;
        if target_x.abs() > p.maximum_x || target_y.abs() > HALF_PI {
            return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
        }
        let mut phi = target_y.max(-HALF_PI).min(HALF_PI);
        let mut lambda = (2.0 * target_x / (p.cosine_standard_parallel + phi.cos()))
            .max(-PI)
            .min(PI);
        let tolerance = p.projected_residual_budget * p.inverse_radius;
        let mut converged = false;
        let mut iteration = 0;
        while iteration < 16 {
            let evaluation = wintri_evaluate(lambda, phi, p);
            if !evaluation.1 {
                break;
            }
            let rx = evaluation.0.x - target_x;
            let ry = evaluation.0.y - target_y;
            if libm::hypot(rx, ry) <= tolerance {
                converged = true;
                break;
            }
            let determinant =
                evaluation.0.j11 * evaluation.0.j22 - evaluation.0.j12 * evaluation.0.j21;
            let norm = evaluation.0.j11 * evaluation.0.j11
                + evaluation.0.j12 * evaluation.0.j12
                + evaluation.0.j21 * evaluation.0.j21
                + evaluation.0.j22 * evaluation.0.j22;
            if determinant.abs() <= p.minimum_relative_determinant * norm {
                break;
            }
            let d_lambda = (rx * evaluation.0.j22 - ry * evaluation.0.j12) / determinant;
            let d_phi = (ry * evaluation.0.j11 - rx * evaluation.0.j21) / determinant;
            lambda = (lambda - d_lambda.max(-0.5).min(0.5)).max(-PI).min(PI);
            phi = (phi - d_phi.max(-0.5).min(0.5)).max(-HALF_PI).min(HALF_PI);
            iteration += 1;
        }
        if !converged {
            let mapped = wintri_map(lambda, phi, p);
            converged =
                mapped.2 && libm::hypot(mapped.0 - target_x, mapped.1 - target_y) <= tolerance;
        }
        if !converged {
            return (f64::NAN, f64::NAN, ROW_NUMERICAL_FAILURE);
        }
        let lon = repair_snap(
            repair_longitude(
                lambda,
                p.central_meridian,
                p.forward_lon_min,
                p.forward_lon_max,
            ),
            p.forward_lon_min,
            p.forward_lon_max,
        );
        let lat = repair_snap(phi * RAD_TO_DEG, p.forward_lat_min, p.forward_lat_max);
        if wintri_domain(lon, lat, p) {
            (lon, lat, ROW_OK)
        } else {
            (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN)
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[kernel]
    pub fn oblique_stereographic_transform(
        input_x: &[f64],
        input_y: &[f64],
        mut output_x: DisjointSlice<f64>,
        mut output_y: DisjointSlice<f64>,
        mut status: DisjointSlice<u8>,
        direction: u32,
        parameters: StereaParameters,
    ) {
        let row = thread::index_1d().get();
        if row >= input_x.len() {
            return;
        }
        let first = input_x[row];
        let second = input_y[row];
        let result = if !first.is_finite() || !second.is_finite() {
            (f64::NAN, f64::NAN, ROW_INVALID_INPUT)
        } else if direction == FORWARD {
            sterea_forward(first, second, parameters)
        } else {
            sterea_inverse(first, second, parameters)
        };
        if let Some(value) = output_x.get_mut(thread::index_1d()) {
            *value = result.0;
        }
        if let Some(value) = output_y.get_mut(thread::index_1d()) {
            *value = result.1;
        }
        if let Some(value) = status.get_mut(thread::index_1d()) {
            *value = result.2;
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[kernel]
    pub fn winkel_tripel_transform(
        input_x: &[f64],
        input_y: &[f64],
        mut output_x: DisjointSlice<f64>,
        mut output_y: DisjointSlice<f64>,
        mut status: DisjointSlice<u8>,
        direction: u32,
        parameters: WintriParameters,
    ) {
        let row = thread::index_1d().get();
        if row >= input_x.len() {
            return;
        }
        let first = input_x[row];
        let second = input_y[row];
        let result = if !first.is_finite() || !second.is_finite() {
            (f64::NAN, f64::NAN, ROW_INVALID_INPUT)
        } else if direction == FORWARD {
            wintri_forward(first, second, parameters)
        } else {
            wintri_inverse(first, second, parameters)
        };
        if let Some(value) = output_x.get_mut(thread::index_1d()) {
            *value = result.0;
        }
        if let Some(value) = output_y.get_mut(thread::index_1d()) {
            *value = result.1;
        }
        if let Some(value) = status.get_mut(thread::index_1d()) {
            *value = result.2;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SPHERE: &str = "+proj=longlat +R=6371007.180918474 +type=crs";

    #[test]
    fn canonical_plans_unpack_into_typed_repair_parameters() {
        for (source, target, method) in [
            (
                "EPSG:4326",
                "+proj=sterea +lat_0=52.156160555555552 +lon_0=5.3876388888888895 +k=0.9999079 +x_0=155000 +y_0=463000 +datum=WGS84 +units=m +type=crs",
                layout::method::OBLIQUE_STEREOGRAPHIC,
            ),
            (
                "EPSG:4289",
                "EPSG:28992",
                layout::method::OBLIQUE_STEREOGRAPHIC,
            ),
            (
                SPHERE,
                "+proj=wintri +lat_1=50.4597762521898 +lon_0=0 +x_0=0 +y_0=0 +R=6371007.180918474 +units=m +type=crs",
                layout::method::WINKEL_TRIPEL,
            ),
            (
                SPHERE,
                "+proj=wintri +lat_1=0 +lon_0=0 +x_0=0 +y_0=0 +R=6371007.180918474 +units=m +type=crs",
                layout::method::WINKEL_TRIPEL,
            ),
        ] {
            for (from, to, direction) in [(source, target, FORWARD), (target, source, INVERSE)] {
                let plan = cugeo_proj::Plan::from_crs(from, to, None).unwrap();
                let stages = plan.experimental_cuda_stages().unwrap();
                assert_eq!(stages.len(), 1);
                let selected = RepairPlan::from_wire(&stages[0]).unwrap();
                match selected {
                    RepairPlan::Sterea {
                        direction: observed,
                        ..
                    } if method == layout::method::OBLIQUE_STEREOGRAPHIC => {
                        assert_eq!(observed, direction)
                    }
                    RepairPlan::Wintri {
                        direction: observed,
                        ..
                    } if method == layout::method::WINKEL_TRIPEL => assert_eq!(observed, direction),
                    _ => panic!("unexpected repair plan"),
                }
            }
        }
    }
}
