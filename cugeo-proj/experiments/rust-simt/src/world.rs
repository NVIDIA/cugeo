// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Experimental fp64 Equal Earth, Mollweide, Eckert IV, Eckert VI, and
// Natural Earth CUDA Oxide kernels. The prepared parameters and row contract
// come from the canonical cugeo-proj world operation.

use crate::cuda_argument_layouts::{self as layout, slot};
use crate::{__nv_fma, __nv_sincos};
use cuda_device::{DisjointSlice, cuda_module, device, kernel, thread};

const FORWARD: u32 = 1;
const INVERSE: u32 = 2;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct WorldParameters {
    semi_major_or_radius_metres: f64,
    eccentricity: f64,
    eccentricity_squared: f64,
    authalic_q_at_pole: f64,
    authalic_radius_ratio: f64,
    central_meridian_radians: f64,
    false_easting_metres: f64,
    false_northing_metres: f64,
    forward_longitude_min_degrees: f64,
    forward_longitude_max_degrees: f64,
    forward_latitude_min_degrees: f64,
    forward_latitude_max_degrees: f64,
    inverse_x_min_metres: f64,
    inverse_x_max_metres: f64,
    inverse_y_min_metres: f64,
    inverse_y_max_metres: f64,
    inverse_semi_major_or_radius: f64,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct WorldPlan {
    pub(crate) method: u32,
    pub(crate) direction: u32,
    pub(crate) parameters: WorldParameters,
}

impl WorldPlan {
    pub(crate) fn from_wire(wire: &cugeo_proj::experimental::CudaPlanWire) -> Result<Self, String> {
        if wire.argument_layout_version != layout::ARGUMENT_LAYOUT_VERSION
            || !matches!(wire.direction, FORWARD | INVERSE)
            || !matches!(
                wire.method,
                layout::method::EQUAL_EARTH
                    | layout::method::MOLLWEIDE
                    | layout::method::ECKERT_IV
                    | layout::method::ECKERT_VI
                    | layout::method::NATURAL_EARTH
            )
        {
            return Err("unsupported world CUDA plan".into());
        }
        const GENERIC: u32 = layout::variant::mollweide_profile::GENERIC;
        const REGISTERED_MOLLWEIDE: u32 =
            layout::variant::mollweide_profile::REGISTERED_AUTHALIC_SPHERE;
        if (wire.method == layout::method::MOLLWEIDE
            && !matches!(wire.variant, GENERIC | REGISTERED_MOLLWEIDE))
            || (wire.method != layout::method::MOLLWEIDE && wire.variant != GENERIC)
        {
            return Err("unsupported world CUDA variant".into());
        }
        let values = &wire.parameters;
        let parameters = WorldParameters {
            semi_major_or_radius_metres: values[slot::world::SEMI_MAJOR_OR_RADIUS_METRES],
            eccentricity: values[slot::world::ECCENTRICITY],
            eccentricity_squared: values[slot::world::ECCENTRICITY_SQUARED],
            authalic_q_at_pole: values[slot::world::AUTHALIC_Q_AT_POLE],
            authalic_radius_ratio: values[slot::world::AUTHALIC_RADIUS_RATIO],
            central_meridian_radians: values[slot::world::CENTRAL_MERIDIAN_RADIANS],
            false_easting_metres: values[slot::world::FALSE_EASTING_METRES],
            false_northing_metres: values[slot::world::FALSE_NORTHING_METRES],
            forward_longitude_min_degrees: values[slot::world::FORWARD_LONGITUDE_MIN_DEGREES],
            forward_longitude_max_degrees: values[slot::world::FORWARD_LONGITUDE_MAX_DEGREES],
            forward_latitude_min_degrees: values[slot::world::FORWARD_LATITUDE_MIN_DEGREES],
            forward_latitude_max_degrees: values[slot::world::FORWARD_LATITUDE_MAX_DEGREES],
            inverse_x_min_metres: values[slot::world::INVERSE_X_MIN_METRES],
            inverse_x_max_metres: values[slot::world::INVERSE_X_MAX_METRES],
            inverse_y_min_metres: values[slot::world::INVERSE_Y_MIN_METRES],
            inverse_y_max_metres: values[slot::world::INVERSE_Y_MAX_METRES],
            inverse_semi_major_or_radius: 1.0 / values[slot::world::SEMI_MAJOR_OR_RADIUS_METRES],
        };
        parameters.validate(wire.method)?;
        Ok(Self {
            method: wire.method,
            direction: wire.direction,
            parameters,
        })
    }
}

impl WorldParameters {
    fn validate(self, method: u32) -> Result<(), String> {
        let ordered =
            |lower: f64, upper: f64| lower.is_finite() && upper.is_finite() && lower <= upper;
        let common = self.semi_major_or_radius_metres.is_finite()
            && self.semi_major_or_radius_metres > 0.0
            && self.central_meridian_radians.is_finite()
            && self.false_easting_metres.is_finite()
            && self.false_northing_metres.is_finite()
            && ordered(
                self.forward_longitude_min_degrees,
                self.forward_longitude_max_degrees,
            )
            && ordered(
                self.forward_latitude_min_degrees,
                self.forward_latitude_max_degrees,
            )
            && ordered(self.inverse_x_min_metres, self.inverse_x_max_metres)
            && ordered(self.inverse_y_min_metres, self.inverse_y_max_metres);
        let geometry = if method == layout::method::EQUAL_EARTH {
            self.eccentricity.is_finite()
                && (0.0..1.0).contains(&self.eccentricity)
                && self.eccentricity_squared.is_finite()
                && (0.0..1.0).contains(&self.eccentricity_squared)
                && self.authalic_q_at_pole.is_finite()
                && self.authalic_q_at_pole > 0.0
                && self.authalic_radius_ratio.is_finite()
                && self.authalic_radius_ratio > 0.0
        } else {
            self.eccentricity == 0.0
                && self.eccentricity_squared == 0.0
                && self.authalic_q_at_pole == 2.0
                && self.authalic_radius_ratio == 1.0
        };
        if common && geometry {
            Ok(())
        } else {
            Err("invalid world Rust SIMT parameters".into())
        }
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
    const DEGREES_TO_RADIANS: f64 = PI / 180.0;
    const RADIANS_TO_DEGREES: f64 = 180.0 / PI;
    const SQRT2: f64 = core::f64::consts::SQRT_2;
    const SQRT3_OVER_2: f64 = 0.866_025_403_784_438_6;
    const TWO_OVER_SQRT3: f64 = 1.154_700_538_379_251_7;
    const EQUAL_EARTH_THETA_LIMIT: f64 = PI / 3.0;
    const EQUAL_EARTH_A1: f64 = 1.340264;
    const EQUAL_EARTH_A2: f64 = -0.081106;
    const EQUAL_EARTH_A3: f64 = 0.000893;
    const EQUAL_EARTH_A4: f64 = 0.003796;
    const MOLLWEIDE_X: f64 = 2.0 * SQRT2 / PI;
    const ECKERT4_X: f64 = 0.422_238_200_315_771_2;
    const ECKERT4_Y: f64 = 1.326_500_428_177_002_3;
    const ECKERT4_P: f64 = 2.0 + HALF_PI;
    const ECKERT6_X: f64 = 0.441_012_771_724_551_5;
    const ECKERT6_Y: f64 = 0.882_025_543_449_103;
    const ECKERT6_P: f64 = 1.0 + HALF_PI;

    #[device]
    fn world_fma(a: f64, b: f64, c: f64) -> f64 {
        unsafe { __nv_fma(a, b, c) }
    }

    #[device]
    fn world_sincos(value: f64) -> (f64, f64) {
        let mut sine = 0.0;
        let mut cosine = 0.0;
        unsafe { __nv_sincos(value, &raw mut sine, &raw mut cosine) };
        (sine, cosine)
    }

    #[device]
    fn world_geographic_domain(lon: f64, lat: f64, p: WorldParameters) -> bool {
        lon >= p.forward_longitude_min_degrees
            && lon <= p.forward_longitude_max_degrees
            && lat >= p.forward_latitude_min_degrees
            && lat <= p.forward_latitude_max_degrees
    }

    #[device]
    fn world_projected_domain(x: f64, y: f64, p: WorldParameters) -> bool {
        x >= p.inverse_x_min_metres
            && x <= p.inverse_x_max_metres
            && y >= p.inverse_y_min_metres
            && y <= p.inverse_y_max_metres
    }

    #[device]
    fn world_delta(lon: f64, origin: f64) -> f64 {
        crate::normalized_delta_longitude(lon, origin)
    }

    #[device]
    fn world_longitude(lambda: f64, p: WorldParameters) -> f64 {
        let unwrapped = lambda + p.central_meridian_radians;
        let wrapped = unwrapped - TWO_PI * crate::round_ties_even(unwrapped / TWO_PI);
        let mut lon = wrapped * RADIANS_TO_DEGREES;
        if (unwrapped.abs() - PI).abs() <= 4.0 * f64::EPSILON * PI {
            lon = libm::copysign(180.0, unwrapped);
        }
        if p.forward_longitude_min_degrees != -180.0 || p.forward_longitude_max_degrees != 180.0 {
            let midpoint = p.forward_longitude_min_degrees
                + 0.5 * (p.forward_longitude_max_degrees - p.forward_longitude_min_degrees);
            lon += 360.0 * crate::round_ties_even((midpoint - lon) / 360.0);
        }
        lon
    }

    #[device]
    fn world_snap(value: f64, lower: f64, upper: f64) -> f64 {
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
    fn world_equal_earth_polynomial(theta: f64) -> f64 {
        let t2 = theta * theta;
        let t6 = t2 * t2 * t2;
        theta
            * world_fma(
                t6,
                world_fma(EQUAL_EARTH_A4, t2, EQUAL_EARTH_A3),
                world_fma(EQUAL_EARTH_A2, t2, EQUAL_EARTH_A1),
            )
    }

    #[device]
    fn world_equal_earth_derivative(theta: f64) -> f64 {
        let t2 = theta * theta;
        let t6 = t2 * t2 * t2;
        world_fma(
            t6,
            world_fma(9.0 * EQUAL_EARTH_A4, t2, 7.0 * EQUAL_EARTH_A3),
            world_fma(3.0 * EQUAL_EARTH_A2, t2, EQUAL_EARTH_A1),
        )
    }

    #[device]
    fn world_authalic_q(sine: f64, eccentricity: f64, es: f64) -> f64 {
        if eccentricity == 0.0 {
            return 2.0 * sine;
        }
        let e_sine = eccentricity * sine;
        (1.0 - es)
            * (sine / (1.0 - e_sine * e_sine)
                - 0.5 * ((1.0 - e_sine) / (1.0 + e_sine)).ln() / eccentricity)
    }

    #[device]
    #[allow(clippy::manual_clamp)]
    fn world_inverse_authalic_q(target: f64, p: WorldParameters) -> (f64, bool) {
        if target.abs() > p.authalic_q_at_pole + 16.0 * f64::EPSILON {
            return (0.0, false);
        }
        if target.abs() >= p.authalic_q_at_pole {
            return (HALF_PI, true);
        }
        let mut sine = (target / p.authalic_q_at_pole).max(0.0).min(1.0);
        let mut iteration = 0;
        while iteration < 12 {
            let residual = world_authalic_q(sine, p.eccentricity, p.eccentricity_squared) - target;
            if residual.abs() <= 32.0 * f64::EPSILON * (1.0 + target.abs()) {
                return (sine.asin(), true);
            }
            let denominator = 1.0 - p.eccentricity_squared * sine * sine;
            sine = (sine
                - residual * denominator * denominator / (2.0 * (1.0 - p.eccentricity_squared)))
                .max(0.0)
                .min(1.0);
            iteration += 1;
        }
        (sine.asin(), true)
    }

    #[device]
    #[allow(clippy::manual_clamp)]
    fn world_solve_equal_earth_theta(target: f64) -> (f64, bool) {
        let endpoint = world_equal_earth_polynomial(EQUAL_EARTH_THETA_LIMIT);
        if target < 0.0 || target > endpoint + 16.0 * f64::EPSILON {
            return (0.0, false);
        }
        let mut theta = (target / EQUAL_EARTH_A1)
            .max(0.0)
            .min(EQUAL_EARTH_THETA_LIMIT);
        let mut iteration = 0;
        while iteration < 8 {
            let residual = world_equal_earth_polynomial(theta) - target;
            if residual.abs() <= 32.0 * f64::EPSILON * (1.0 + target) {
                return (theta, true);
            }
            theta = (theta - residual / world_equal_earth_derivative(theta))
                .max(0.0)
                .min(EQUAL_EARTH_THETA_LIMIT);
            iteration += 1;
        }
        (theta, true)
    }

    #[device]
    #[allow(clippy::manual_clamp)]
    fn world_solve_mollweide(phi: f64) -> (f64, bool) {
        if phi == 0.0 || phi == HALF_PI {
            return (phi, true);
        }
        let rhs = PI * phi.sin();
        let mut theta = phi;
        let mut iteration = 0;
        while iteration < 14 {
            let (sine_twice, cosine_twice) = world_sincos(2.0 * theta);
            let residual = 2.0 * theta + sine_twice - rhs;
            if residual.abs() <= 32.0 * f64::EPSILON * (1.0 + rhs.abs()) {
                return (theta, true);
            }
            let derivative = 2.0 + 2.0 * cosine_twice;
            if derivative <= 0.0 || !derivative.is_finite() {
                return (0.0, false);
            }
            theta = (theta - residual / derivative).max(0.0).min(HALF_PI);
            iteration += 1;
        }
        (theta, theta.is_finite())
    }

    #[device]
    fn world_solve_eckert4(phi: f64) -> (f64, bool) {
        if phi == 0.0 || phi == HALF_PI {
            return (phi, true);
        }
        let phi2 = phi * phi;
        let mut theta = phi * (0.895168 + phi2 * (0.0218849 + phi2 * 0.00826809));
        let rhs = ECKERT4_P * phi.sin();
        let mut iteration = 0;
        while iteration < 6 {
            let (sine, cosine) = world_sincos(theta);
            let residual = theta + sine * (cosine + 2.0) - rhs;
            let derivative = 1.0 + cosine * (cosine + 2.0) - sine * sine;
            if !derivative.is_finite() || derivative == 0.0 {
                return (0.0, false);
            }
            let correction = residual / derivative;
            theta -= correction;
            if correction.abs() < 1e-7 {
                return (theta, true);
            }
            iteration += 1;
        }
        (HALF_PI, true)
    }

    #[device]
    #[allow(clippy::manual_clamp)]
    fn world_solve_eckert6(phi: f64) -> (f64, bool) {
        if phi == 0.0 || phi == HALF_PI {
            return (phi, true);
        }
        let rhs = ECKERT6_P * phi.sin();
        let mut theta = phi;
        let mut iteration = 0;
        while iteration < 12 {
            let (sine, cosine) = world_sincos(theta);
            let residual = theta + sine - rhs;
            if residual.abs() <= 32.0 * f64::EPSILON * (1.0 + rhs.abs()) {
                return (theta, true);
            }
            theta = (theta - residual / (1.0 + cosine)).max(0.0).min(HALF_PI);
            iteration += 1;
        }
        (theta, theta.is_finite())
    }

    #[device]
    fn world_natural_x_scale(phi: f64) -> f64 {
        let p2 = phi * phi;
        let p4 = p2 * p2;
        world_fma(
            p2,
            world_fma(
                p2,
                world_fma(p4 * p2, world_fma(-0.001529, p2, 0.003971), -0.013791),
                -0.131979,
            ),
            0.8707,
        )
    }

    #[device]
    fn world_natural_y(phi: f64) -> f64 {
        let p2 = phi * phi;
        let p4 = p2 * p2;
        let scale = world_fma(
            p2,
            world_fma(
                p4,
                world_fma(p2, world_fma(-0.005916, p2, 0.028874), -0.044475),
                0.015085,
            ),
            1.007226,
        );
        phi * scale
    }

    #[device]
    fn world_natural_derivative(phi: f64) -> f64 {
        let p2 = phi * phi;
        let p4 = p2 * p2;
        world_fma(
            p2,
            world_fma(
                p4,
                world_fma(p2, world_fma(-0.065076, p2, 0.259866), -0.311325),
                0.045255,
            ),
            1.007226,
        )
    }

    #[device]
    #[allow(clippy::manual_clamp)]
    fn world_solve_natural(target: f64) -> (f64, bool) {
        let endpoint = world_natural_y(HALF_PI);
        if target < 0.0 || target > endpoint + 16.0 * f64::EPSILON {
            return (0.0, false);
        }
        let mut phi = target.min(HALF_PI);
        let mut iteration = 0;
        while iteration < 10 {
            let residual = world_natural_y(phi) - target;
            if residual.abs() <= 32.0 * f64::EPSILON * (1.0 + target) {
                return (phi, true);
            }
            let derivative = world_natural_derivative(phi);
            if derivative <= 0.0 || !derivative.is_finite() {
                return (0.0, false);
            }
            phi = (phi - residual / derivative).max(0.0).min(HALF_PI);
            iteration += 1;
        }
        (phi, phi.is_finite())
    }

    #[device]
    #[allow(clippy::manual_clamp)]
    fn world_normalize(value: f64, offset: f64, limit: f64, p: WorldParameters) -> (f64, bool) {
        let mut normalized = (value - offset) * p.inverse_semi_major_or_radius;
        let guard = 8.0 * f64::EPSILON * (1.0 + limit);
        if normalized.abs() > limit - guard {
            let lower = world_fma(-p.semi_major_or_radius_metres, limit, offset);
            let upper = world_fma(p.semi_major_or_radius_metres, limit, offset);
            if value < lower || value > upper {
                return (0.0, false);
            }
            normalized = normalized.max(-limit).min(limit);
        }
        (normalized, normalized.is_finite())
    }

    #[device]
    #[allow(clippy::manual_clamp)]
    fn world_forward(lon: f64, lat: f64, method: u32, p: WorldParameters) -> (f64, f64, u8) {
        if !world_geographic_domain(lon, lat, p) {
            return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
        }
        let lambda = world_delta(lon, p.central_meridian_radians);
        let phi = lat * DEGREES_TO_RADIANS;
        let magnitude = if lat.abs() == 90.0 {
            HALF_PI
        } else {
            phi.abs()
        };
        let (x_scale, y_magnitude, valid) = if method == layout::method::EQUAL_EARTH {
            let q = if magnitude == HALF_PI {
                p.authalic_q_at_pole
            } else {
                world_authalic_q(magnitude.sin(), p.eccentricity, p.eccentricity_squared)
            };
            let theta = (SQRT3_OVER_2 * q / p.authalic_q_at_pole)
                .max(0.0)
                .min(SQRT3_OVER_2)
                .asin()
                .min(EQUAL_EARTH_THETA_LIMIT);
            (
                p.authalic_radius_ratio * TWO_OVER_SQRT3 * theta.cos()
                    / world_equal_earth_derivative(theta),
                p.authalic_radius_ratio * world_equal_earth_polynomial(theta),
                true,
            )
        } else if method == layout::method::MOLLWEIDE {
            let solved = world_solve_mollweide(magnitude);
            (
                MOLLWEIDE_X * solved.0.cos(),
                SQRT2 * solved.0.sin(),
                solved.1,
            )
        } else if method == layout::method::ECKERT_IV {
            let solved = world_solve_eckert4(magnitude);
            (
                ECKERT4_X * (1.0 + solved.0.cos()),
                ECKERT4_Y * solved.0.sin(),
                solved.1,
            )
        } else if method == layout::method::ECKERT_VI {
            let solved = world_solve_eckert6(magnitude);
            (
                ECKERT6_X * (1.0 + solved.0.cos()),
                ECKERT6_Y * solved.0,
                solved.1,
            )
        } else {
            (
                world_natural_x_scale(magnitude),
                world_natural_y(magnitude),
                true,
            )
        };
        if !valid {
            return (f64::NAN, f64::NAN, ROW_NUMERICAL_FAILURE);
        }
        let x = world_fma(
            p.semi_major_or_radius_metres,
            lambda * x_scale,
            p.false_easting_metres,
        );
        let y = world_fma(
            p.semi_major_or_radius_metres,
            libm::copysign(y_magnitude, phi),
            p.false_northing_metres,
        );
        if x.is_finite() && y.is_finite() {
            (x, y, ROW_OK)
        } else {
            (f64::NAN, f64::NAN, ROW_NUMERICAL_FAILURE)
        }
    }

    #[device]
    fn world_finish(lambda: f64, phi: f64, p: WorldParameters) -> (f64, f64, u8) {
        let lon = world_snap(
            world_longitude(lambda, p),
            p.forward_longitude_min_degrees,
            p.forward_longitude_max_degrees,
        );
        let lat = world_snap(
            phi * RADIANS_TO_DEGREES,
            p.forward_latitude_min_degrees,
            p.forward_latitude_max_degrees,
        );
        if !lon.is_finite() || !lat.is_finite() {
            return (f64::NAN, f64::NAN, ROW_NUMERICAL_FAILURE);
        }
        if !world_geographic_domain(lon, lat, p) {
            return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
        }
        (lon, lat, ROW_OK)
    }

    #[device]
    #[allow(clippy::manual_clamp)]
    fn world_inverse(x: f64, y: f64, method: u32, p: WorldParameters) -> (f64, f64, u8) {
        if !world_projected_domain(x, y, p) {
            return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
        }
        let y_limit = if method == layout::method::EQUAL_EARTH {
            p.authalic_radius_ratio * world_equal_earth_polynomial(EQUAL_EARTH_THETA_LIMIT)
        } else if method == layout::method::MOLLWEIDE {
            SQRT2
        } else if method == layout::method::ECKERT_IV {
            ECKERT4_Y
        } else if method == layout::method::ECKERT_VI {
            ECKERT6_Y * HALF_PI
        } else {
            world_natural_y(HALF_PI)
        };
        let normalized_y = world_normalize(y, p.false_northing_metres, y_limit, p);
        if !normalized_y.1 {
            return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
        }
        let y_magnitude = normalized_y.0.abs();
        let (phi_magnitude, x_scale, valid) = if method == layout::method::EQUAL_EARTH {
            let theta = if y_magnitude == y_limit {
                (EQUAL_EARTH_THETA_LIMIT, true)
            } else {
                world_solve_equal_earth_theta(y_magnitude / p.authalic_radius_ratio)
            };
            let phi =
                world_inverse_authalic_q(p.authalic_q_at_pole * TWO_OVER_SQRT3 * theta.0.sin(), p);
            (
                phi.0,
                p.authalic_radius_ratio * TWO_OVER_SQRT3 * theta.0.cos()
                    / world_equal_earth_derivative(theta.0),
                theta.1 && phi.1,
            )
        } else if method == layout::method::MOLLWEIDE {
            let theta = (y_magnitude / SQRT2).max(0.0).min(1.0).asin();
            let (sine, cosine) = world_sincos(theta);
            (
                ((2.0 * theta + 2.0 * sine * cosine) / PI)
                    .max(0.0)
                    .min(1.0)
                    .asin(),
                MOLLWEIDE_X * cosine,
                true,
            )
        } else if method == layout::method::ECKERT_IV {
            let sine = (y_magnitude / ECKERT4_Y).max(0.0).min(1.0);
            let theta = sine.asin();
            let cosine = theta.cos();
            (
                ((theta + sine * (cosine + 2.0)) / ECKERT4_P)
                    .max(0.0)
                    .min(1.0)
                    .asin(),
                ECKERT4_X * (1.0 + cosine),
                true,
            )
        } else if method == layout::method::ECKERT_VI {
            let theta = (y_magnitude / ECKERT6_Y).min(HALF_PI);
            (
                ((theta + theta.sin()) / ECKERT6_P).max(0.0).min(1.0).asin(),
                ECKERT6_X * (1.0 + theta.cos()),
                true,
            )
        } else {
            let phi = world_solve_natural(y_magnitude);
            (phi.0, world_natural_x_scale(phi.0), phi.1)
        };
        if !valid || !x_scale.is_finite() {
            return (f64::NAN, f64::NAN, ROW_NUMERICAL_FAILURE);
        }
        if x_scale == 0.0 {
            if x != p.false_easting_metres {
                return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
            }
            return world_finish(0.0, libm::copysign(phi_magnitude, normalized_y.0), p);
        }
        let normalized_x = world_normalize(x, p.false_easting_metres, PI * x_scale, p);
        if !normalized_x.1 {
            return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
        }
        let lambda = (normalized_x.0 / x_scale).max(-PI).min(PI);
        world_finish(lambda, libm::copysign(phi_magnitude, normalized_y.0), p)
    }

    #[allow(clippy::too_many_arguments)]
    #[kernel]
    pub fn world_transform(
        input_x: &[f64],
        input_y: &[f64],
        mut output_x: DisjointSlice<f64>,
        mut output_y: DisjointSlice<f64>,
        mut status: DisjointSlice<u8>,
        method: u32,
        direction: u32,
        parameters: WorldParameters,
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
            world_forward(first, second, method, parameters)
        } else {
            world_inverse(first, second, method, parameters)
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
    fn canonical_plans_unpack_into_typed_world_parameters() {
        for (source, target, method) in [
            ("EPSG:4326", "EPSG:8857", layout::method::EQUAL_EARTH),
            ("EPSG:4326", "EPSG:8858", layout::method::EQUAL_EARTH),
            ("EPSG:4326", "EPSG:8859", layout::method::EQUAL_EARTH),
            (
                SPHERE,
                "+proj=moll +lon_0=0 +x_0=0 +y_0=0 +R=6371007.180918474 +units=m +type=crs",
                layout::method::MOLLWEIDE,
            ),
            (
                SPHERE,
                "+proj=eck4 +lon_0=0 +x_0=0 +y_0=0 +R=6371007.180918474 +units=m +type=crs",
                layout::method::ECKERT_IV,
            ),
            (
                SPHERE,
                "+proj=eck6 +lon_0=0 +x_0=0 +y_0=0 +R=6371007.180918474 +units=m +type=crs",
                layout::method::ECKERT_VI,
            ),
            (
                SPHERE,
                "+proj=natearth +lon_0=0 +x_0=0 +y_0=0 +R=6371007.180918474 +units=m +type=crs",
                layout::method::NATURAL_EARTH,
            ),
        ] {
            for (from, to, direction) in [(source, target, FORWARD), (target, source, INVERSE)] {
                let plan = cugeo_proj::Plan::from_crs(from, to, None).unwrap();
                let stages = plan.experimental_cuda_stages().unwrap();
                assert_eq!(stages.len(), 1);
                let selected = WorldPlan::from_wire(&stages[0]).unwrap();
                assert_eq!(selected.method, method);
                assert_eq!(selected.direction, direction);
            }
        }
    }
}
