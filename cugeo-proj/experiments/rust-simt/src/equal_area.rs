// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Albers Equal Area, Cylindrical Equal Area, and Lambert Azimuthal Equal Area
// follow the prepared cugeo-proj equal-area operation. See THIRD_PARTY_NOTICES.md.

use crate::cuda_argument_layouts::{self as layout, slot};
use crate::{__nv_fma, __nv_sincos};
use cuda_device::{DisjointSlice, cuda_module, device, kernel, thread};

const FORWARD: u32 = 1;
const INVERSE: u32 = 2;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct EqualAreaParameters {
    semi_major_metres: f64,
    eccentricity: f64,
    eccentricity_squared: f64,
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
    p14: f64,
    p15: f64,
    p16: f64,
    p17: f64,
    p18: f64,
    p19: f64,
    p20: f64,
    inverse_semi_major: f64,
    inverse_eccentricity: f64,
    inverse_two_one_minus_es: f64,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct EqualAreaPlan {
    pub(crate) method: u32,
    pub(crate) direction: u32,
    pub(crate) variant: u32,
    pub(crate) parameters: EqualAreaParameters,
}

impl EqualAreaPlan {
    pub(crate) fn from_wire(wire: &cugeo_proj::experimental::CudaPlanWire) -> Result<Self, String> {
        if wire.argument_layout_version != layout::ARGUMENT_LAYOUT_VERSION
            || !matches!(wire.direction, FORWARD | INVERSE)
            || !matches!(
                wire.method,
                layout::method::ALBERS_EQUAL_AREA
                    | layout::method::CYLINDRICAL_EQUAL_AREA
                    | layout::method::LAMBERT_AZIMUTHAL_EQUAL_AREA
            )
        {
            return Err("unsupported equal-area CUDA plan".into());
        }
        let valid_variant = match wire.method {
            layout::method::ALBERS_EQUAL_AREA => {
                wire.variant <= layout::variant::albers_equal_area_profile::CUSTOM_ELLIPSOIDAL_NORTH
            }
            layout::method::CYLINDRICAL_EQUAL_AREA => {
                wire.variant <= layout::variant::cylindrical_equal_area_profile::EPSG_6933
            }
            _ => {
                wire.variant <= layout::variant::lambert_azimuthal_equal_area::CUSTOM_WGS84_OBLIQUE
            }
        };
        if !valid_variant {
            return Err("unexpected equal-area CUDA variant".into());
        }
        let values = &wire.parameters;
        let common = |index| values[index];
        let (p14, p15, p16, p17, p18, p19, p20) = match wire.method {
            layout::method::ALBERS_EQUAL_AREA => (
                values[slot::equal_area_aea::CONE_CONSTANT],
                values[slot::equal_area_aea::AUTHALIC_CONE_CONSTANT],
                values[slot::equal_area_aea::NORMALIZED_ORIGIN_RADIUS],
                values[slot::equal_area_aea::AUTHALIC_Q_AT_POLE],
                values[slot::equal_area_aea::EXCLUDED_LONGITUDE_UPPER_DEGREES],
                values[slot::equal_area_aea::EXCLUDED_LONGITUDE_LOWER_DEGREES],
                0.0,
            ),
            layout::method::CYLINDRICAL_EQUAL_AREA => (
                values[slot::equal_area_cea::AUTHALIC_Q_AT_POLE],
                values[slot::equal_area_cea::STANDARD_PARALLEL_SCALE],
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
            ),
            _ => (
                values[slot::equal_area_laea::NORMALIZED_AUTHALIC_RADIUS],
                values[slot::equal_area_laea::AXIS_ADJUSTMENT],
                values[slot::equal_area_laea::AUTHALIC_Q_AT_POLE],
                values[slot::equal_area_laea::SINE_AUTHALIC_ORIGIN_LATITUDE],
                values[slot::equal_area_laea::COSINE_AUTHALIC_ORIGIN_LATITUDE],
                values[slot::equal_area_laea::GEODETIC_ORIGIN_LATITUDE_RADIANS],
                values[slot::equal_area_laea::AUTHALIC_ORIGIN_LATITUDE_RADIANS],
            ),
        };
        let semi_major_metres = common(slot::equal_area_aea::SEMI_MAJOR_METRES);
        let eccentricity = common(slot::equal_area_aea::ECCENTRICITY);
        let eccentricity_squared = common(slot::equal_area_aea::ECCENTRICITY_SQUARED);
        let parameters = EqualAreaParameters {
            semi_major_metres,
            eccentricity,
            eccentricity_squared,
            central_meridian_radians: common(slot::equal_area_aea::CENTRAL_MERIDIAN_RADIANS),
            false_easting_metres: common(slot::equal_area_aea::FALSE_EASTING_METRES),
            false_northing_metres: common(slot::equal_area_aea::FALSE_NORTHING_METRES),
            forward_longitude_min_degrees: common(
                slot::equal_area_aea::FORWARD_LONGITUDE_MIN_DEGREES,
            ),
            forward_longitude_max_degrees: common(
                slot::equal_area_aea::FORWARD_LONGITUDE_MAX_DEGREES,
            ),
            forward_latitude_min_degrees: common(
                slot::equal_area_aea::FORWARD_LATITUDE_MIN_DEGREES,
            ),
            forward_latitude_max_degrees: common(
                slot::equal_area_aea::FORWARD_LATITUDE_MAX_DEGREES,
            ),
            inverse_x_min_metres: common(slot::equal_area_aea::INVERSE_X_MIN_METRES),
            inverse_x_max_metres: common(slot::equal_area_aea::INVERSE_X_MAX_METRES),
            inverse_y_min_metres: common(slot::equal_area_aea::INVERSE_Y_MIN_METRES),
            inverse_y_max_metres: common(slot::equal_area_aea::INVERSE_Y_MAX_METRES),
            p14,
            p15,
            p16,
            p17,
            p18,
            p19,
            p20,
            inverse_semi_major: 1.0 / semi_major_metres,
            inverse_eccentricity: if eccentricity == 0.0 {
                0.0
            } else {
                1.0 / eccentricity
            },
            inverse_two_one_minus_es: 1.0 / (2.0 * (1.0 - eccentricity_squared)),
        };
        parameters.validate(wire.method)?;
        Ok(Self {
            method: wire.method,
            direction: wire.direction,
            variant: if wire.variant
                == layout::variant::lambert_azimuthal_equal_area::CUSTOM_WGS84_OBLIQUE
            {
                layout::variant::lambert_azimuthal_equal_area::OBLIQUE
            } else {
                wire.variant
            },
            parameters,
        })
    }
}

impl EqualAreaParameters {
    fn validate(self, method: u32) -> Result<(), String> {
        let ordered =
            |lower: f64, upper: f64| lower.is_finite() && upper.is_finite() && lower <= upper;
        let common = self.semi_major_metres.is_finite()
            && self.semi_major_metres > 0.0
            && self.eccentricity.is_finite()
            && (0.0..1.0).contains(&self.eccentricity)
            && self.eccentricity_squared.is_finite()
            && (0.0..1.0).contains(&self.eccentricity_squared)
            && self.central_meridian_radians.is_finite()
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
        let specific = if method == layout::method::ALBERS_EQUAL_AREA {
            self.p14.is_finite()
                && self.p14 != 0.0
                && self.p15.is_finite()
                && self.p17.is_finite()
                && self.p17 > 0.0
        } else if method == layout::method::CYLINDRICAL_EQUAL_AREA {
            self.p14.is_finite() && self.p14 > 0.0 && self.p15.is_finite() && self.p15 > 0.0
        } else {
            self.p14.is_finite()
                && self.p14 > 0.0
                && self.p15.is_finite()
                && self.p15 > 0.0
                && self.p16.is_finite()
                && self.p16 > 0.0
                && self.p17.is_finite()
                && self.p18.is_finite()
        };
        if common && specific {
            Ok(())
        } else {
            Err("invalid equal-area Rust SIMT parameters".into())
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

    #[device]
    fn equal_area_fma(a: f64, b: f64, c: f64) -> f64 {
        unsafe { __nv_fma(a, b, c) }
    }

    #[device]
    fn equal_area_sincos(value: f64) -> (f64, f64) {
        let mut sin = 0.0;
        let mut cos = 0.0;
        unsafe { __nv_sincos(value, &raw mut sin, &raw mut cos) };
        (sin, cos)
    }

    #[device]
    fn equal_area_geographic_domain(lon: f64, lat: f64, p: EqualAreaParameters) -> bool {
        lon >= p.forward_longitude_min_degrees
            && lon <= p.forward_longitude_max_degrees
            && lat >= p.forward_latitude_min_degrees
            && lat <= p.forward_latitude_max_degrees
    }

    #[device]
    fn equal_area_projected_domain(x: f64, y: f64, p: EqualAreaParameters) -> bool {
        x >= p.inverse_x_min_metres
            && x <= p.inverse_x_max_metres
            && y >= p.inverse_y_min_metres
            && y <= p.inverse_y_max_metres
    }

    #[device]
    fn equal_area_delta(lon: f64, origin: f64) -> f64 {
        let mut delta = lon * DEGREES_TO_RADIANS - origin;
        if delta < -PI {
            delta += TWO_PI;
        } else if delta > PI {
            delta -= TWO_PI;
        }
        delta
    }

    #[device]
    fn equal_area_longitude(lambda: f64, p: EqualAreaParameters) -> f64 {
        let unwrapped = lambda + p.central_meridian_radians;
        let wrapped = unwrapped - TWO_PI * crate::round_ties_even(unwrapped / TWO_PI);
        let mut lon = wrapped * RADIANS_TO_DEGREES;
        if (unwrapped.abs() - PI).abs() <= 4.0 * f64::EPSILON * PI {
            lon = libm::copysign(180.0, unwrapped);
        }
        if p.forward_longitude_min_degrees == -180.0 && p.forward_longitude_max_degrees == 180.0 {
            return lon;
        }
        let midpoint = p.forward_longitude_min_degrees
            + 0.5 * (p.forward_longitude_max_degrees - p.forward_longitude_min_degrees);
        lon + 360.0 * crate::round_ties_even((midpoint - lon) / 360.0)
    }

    #[device]
    fn equal_area_snap(value: f64, lower: f64, upper: f64) -> f64 {
        let tolerance = 16.0 * f64::EPSILON * 1.0f64.max(lower.abs().max(upper.abs()));
        if value < lower && lower - value <= tolerance {
            lower
        } else if value > upper && value - upper <= tolerance {
            upper
        } else {
            value
        }
    }

    #[device]
    fn equal_area_authalic_q(sine: f64, eccentricity: f64, es: f64) -> f64 {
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
    fn equal_area_inverse_authalic_q(q: f64, qp: f64, p: EqualAreaParameters) -> (f64, bool) {
        if !q.is_finite() || q.abs() > qp + 8.0 * f64::EPSILON * qp.max(1.0) {
            return (0.0, false);
        }
        if q.abs() >= qp {
            return (libm::copysign(HALF_PI, q), true);
        }
        if p.eccentricity == 0.0 {
            return ((0.5 * q).asin(), true);
        }
        let mut sine = (q / qp).max(-1.0).min(1.0);
        let tolerance = 32.0 * f64::EPSILON * qp.max(1.0);
        let mut iteration = 0;
        while iteration < 15 {
            let residual = equal_area_authalic_q(sine, p.eccentricity, p.eccentricity_squared) - q;
            if !residual.is_finite() {
                return (0.0, false);
            }
            if residual.abs() <= tolerance {
                return (sine.asin(), true);
            }
            let one_minus = 1.0 - p.eccentricity_squared * sine * sine;
            let step = residual * one_minus * one_minus * p.inverse_two_one_minus_es;
            if !step.is_finite() {
                return (0.0, false);
            }
            sine = (sine - step).max(-1.0).min(1.0);
            iteration += 1;
        }
        let residual = equal_area_authalic_q(sine, p.eccentricity, p.eccentricity_squared) - q;
        (
            sine.asin(),
            residual.is_finite() && residual.abs() <= tolerance,
        )
    }

    #[device]
    #[allow(clippy::manual_clamp)]
    fn equal_area_forward(
        lon: f64,
        lat: f64,
        method: u32,
        variant: u32,
        p: EqualAreaParameters,
    ) -> (f64, f64, u8) {
        if !equal_area_geographic_domain(lon, lat, p) {
            return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
        }
        if method == layout::method::ALBERS_EQUAL_AREA
            && (p.p18 != 0.0 || p.p19 != 0.0)
            && lon > p.p18
            && lon < p.p19
        {
            return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
        }
        let lambda = equal_area_delta(lon, p.central_meridian_radians);
        let phi = lat * DEGREES_TO_RADIANS;
        let sine_phi = if lat.abs() == 90.0 {
            libm::copysign(1.0, lat)
        } else {
            phi.sin()
        };
        let (nx, ny) = if method == layout::method::ALBERS_EQUAL_AREA {
            let q = equal_area_authalic_q(sine_phi, p.eccentricity, p.eccentricity_squared);
            let radicand = p.p15 - p.p14 * q;
            if radicand < -16.0 * f64::EPSILON * p.p15.abs().max((p.p14 * q).abs()).max(1.0) {
                return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
            }
            let rho = radicand.max(0.0).sqrt() / p.p14;
            let (sin_theta, cos_theta) = equal_area_sincos(p.p14 * lambda);
            (rho * sin_theta, equal_area_fma(-rho, cos_theta, p.p16))
        } else if method == layout::method::CYLINDRICAL_EQUAL_AREA {
            let q = equal_area_authalic_q(sine_phi, p.eccentricity, p.eccentricity_squared);
            (p.p15 * lambda, 0.5 * q / p.p15)
        } else if variant == layout::variant::lambert_azimuthal_equal_area::NORTH_POLAR
            || variant == layout::variant::lambert_azimuthal_equal_area::SOUTH_POLAR
        {
            let north = variant == layout::variant::lambert_azimuthal_equal_area::NORTH_POLAR;
            if (north && lat == -90.0) || (!north && lat == 90.0) {
                return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
            }
            let q = equal_area_authalic_q(sine_phi, p.eccentricity, p.eccentricity_squared);
            let radicand = if north { p.p16 - q } else { p.p16 + q };
            if radicand < 0.0 {
                return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
            }
            let rho = radicand.sqrt();
            let (sin_lambda, cos_lambda) = equal_area_sincos(lambda);
            (
                rho * sin_lambda,
                if north {
                    -rho * cos_lambda
                } else {
                    rho * cos_lambda
                },
            )
        } else {
            let q = equal_area_authalic_q(sine_phi, p.eccentricity, p.eccentricity_squared);
            let sin_beta = (q / p.p16).max(-1.0).min(1.0);
            let cos_beta = (1.0 - sin_beta * sin_beta).max(0.0).sqrt();
            if (phi + p.p19).abs() <= 4.0 * f64::EPSILON
                && (lambda.abs() - PI).abs() <= 4.0 * f64::EPSILON
            {
                return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
            }
            let (sin_lambda, cos_lambda) = equal_area_sincos(lambda);
            let denominator = 1.0 + p.p17 * sin_beta + p.p18 * cos_beta * cos_lambda;
            if denominator <= 0.0 || !denominator.is_finite() {
                return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
            }
            let scale = p.p14 * (2.0 / denominator).sqrt();
            (
                scale * p.p15 * cos_beta * sin_lambda,
                (scale / p.p15) * (p.p18 * sin_beta - p.p17 * cos_beta * cos_lambda),
            )
        };
        let x = equal_area_fma(p.semi_major_metres, nx, p.false_easting_metres);
        let y = equal_area_fma(p.semi_major_metres, ny, p.false_northing_metres);
        if x.is_finite() && y.is_finite() {
            (x, y, ROW_OK)
        } else {
            (f64::NAN, f64::NAN, ROW_NUMERICAL_FAILURE)
        }
    }

    #[device]
    fn equal_area_finish(lambda: f64, phi: f64, p: EqualAreaParameters) -> (f64, f64, u8) {
        let lon = equal_area_snap(
            equal_area_longitude(lambda, p),
            p.forward_longitude_min_degrees,
            p.forward_longitude_max_degrees,
        );
        let lat = equal_area_snap(
            phi * RADIANS_TO_DEGREES,
            p.forward_latitude_min_degrees,
            p.forward_latitude_max_degrees,
        );
        if !lon.is_finite() || !lat.is_finite() {
            return (f64::NAN, f64::NAN, ROW_NUMERICAL_FAILURE);
        }
        if !equal_area_geographic_domain(lon, lat, p) {
            return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
        }
        (lon, lat, ROW_OK)
    }

    #[device]
    #[allow(clippy::manual_clamp)]
    fn equal_area_inverse(
        x: f64,
        y: f64,
        method: u32,
        variant: u32,
        p: EqualAreaParameters,
    ) -> (f64, f64, u8) {
        if !equal_area_projected_domain(x, y, p) {
            return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
        }
        let nx = (x - p.false_easting_metres) * p.inverse_semi_major;
        let ny = (y - p.false_northing_metres) * p.inverse_semi_major;
        if !nx.is_finite() || !ny.is_finite() {
            return (f64::NAN, f64::NAN, ROW_NUMERICAL_FAILURE);
        }
        if method == layout::method::ALBERS_EQUAL_AREA {
            let mut adjusted_x = nx;
            let mut dy = p.p16 - ny;
            let mut rho = libm::hypot(adjusted_x, dy);
            if p.p14 < 0.0 {
                rho = -rho;
                adjusted_x = -adjusted_x;
                dy = -dy;
            }
            if rho == 0.0 {
                return equal_area_finish(0.0, libm::copysign(HALF_PI, p.p14), p);
            }
            let lambda = libm::atan2(adjusted_x, dy) / p.p14;
            let q = (p.p15 - (rho * p.p14) * (rho * p.p14)) / p.p14;
            let phi = equal_area_inverse_authalic_q(q, p.p17, p);
            if !phi.1 {
                return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
            }
            return equal_area_finish(lambda, phi.0, p);
        }
        if method == layout::method::CYLINDRICAL_EQUAL_AREA {
            let lambda = nx / p.p15;
            let phi = equal_area_inverse_authalic_q(2.0 * ny * p.p15, p.p14, p);
            if !phi.1 {
                return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
            }
            return equal_area_finish(lambda, phi.0, p);
        }
        if variant == layout::variant::lambert_azimuthal_equal_area::NORTH_POLAR
            || variant == layout::variant::lambert_azimuthal_equal_area::SOUTH_POLAR
        {
            let north = variant == layout::variant::lambert_azimuthal_equal_area::NORTH_POLAR;
            let radius = libm::hypot(nx, ny);
            let limit = (2.0 * p.p16).sqrt();
            if radius > limit + 8.0 * f64::EPSILON * limit.max(1.0) {
                return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
            }
            if radius == 0.0 {
                return equal_area_finish(0.0, p.p19, p);
            }
            let bounded_radius = radius.min(limit);
            let sin_beta = if north {
                1.0 - bounded_radius * bounded_radius / p.p16
            } else {
                bounded_radius * bounded_radius / p.p16 - 1.0
            };
            let lambda = if north {
                libm::atan2(nx, -ny)
            } else {
                libm::atan2(nx, ny)
            };
            let phi = equal_area_inverse_authalic_q(p.p16 * sin_beta, p.p16, p);
            if !phi.1 {
                return (f64::NAN, f64::NAN, ROW_NUMERICAL_FAILURE);
            }
            return equal_area_finish(lambda, phi.0, p);
        }

        let adjusted_x = nx / p.p15;
        let adjusted_y = ny * p.p15;
        if adjusted_x == 0.0 && adjusted_y == 0.0 {
            return equal_area_finish(0.0, p.p19, p);
        }
        let unit_x = adjusted_x / (2.0 * p.p14);
        let unit_y = adjusted_y / (2.0 * p.p14);
        let deficit = 1.0 - equal_area_fma(unit_x, unit_x, unit_y * unit_y);
        if deficit <= 0.0 {
            return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
        }
        let half_angle_cosine = deficit.sqrt();
        let cos_c = equal_area_fma(2.0, deficit, -1.0);
        let sin_c_over_radius = half_angle_cosine / p.p14;
        let y_sine = adjusted_y * sin_c_over_radius;
        let sin_beta = if variant == layout::variant::lambert_azimuthal_equal_area::OBLIQUE {
            equal_area_fma(y_sine, p.p18, cos_c * p.p17)
        } else {
            y_sine
        };
        let numerator = adjusted_x * sin_c_over_radius;
        let denominator = if variant == layout::variant::lambert_azimuthal_equal_area::OBLIQUE {
            equal_area_fma(-y_sine, p.p17, p.p18 * cos_c)
        } else {
            cos_c
        };
        let lambda = libm::atan2(numerator, denominator);
        let bounded_sin_beta = sin_beta.max(-1.0).min(1.0);
        let phi = equal_area_inverse_authalic_q(p.p16 * bounded_sin_beta, p.p16, p);
        if !phi.1 {
            return (f64::NAN, f64::NAN, ROW_NUMERICAL_FAILURE);
        }
        equal_area_finish(lambda, phi.0, p)
    }

    #[allow(clippy::too_many_arguments)]
    #[kernel]
    pub fn equal_area_transform(
        input_x: &[f64],
        input_y: &[f64],
        mut output_x: DisjointSlice<f64>,
        mut output_y: DisjointSlice<f64>,
        mut status: DisjointSlice<u8>,
        method: u32,
        direction: u32,
        variant: u32,
        parameters: EqualAreaParameters,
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
            equal_area_forward(first, second, method, variant, parameters)
        } else {
            equal_area_inverse(first, second, method, variant, parameters)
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
    fn canonical_plans_unpack_into_typed_equal_area_parameters() {
        for (source, target, method) in [
            ("EPSG:4326", "EPSG:9191", layout::method::ALBERS_EQUAL_AREA),
            (
                "EPSG:4326",
                "+proj=aea +lat_0=23 +lon_0=-96 +lat_1=29.5 +lat_2=45.5 +x_0=0 +y_0=0 +datum=WGS84 +units=m +type=crs",
                layout::method::ALBERS_EQUAL_AREA,
            ),
            (
                SPHERE,
                "+proj=aea +lat_0=23 +lon_0=-96 +lat_1=29.5 +lat_2=45.5 +x_0=0 +y_0=0 +R=6371007.180918474 +units=m +type=crs",
                layout::method::ALBERS_EQUAL_AREA,
            ),
            (
                SPHERE,
                "+proj=aea +lat_0=-23 +lon_0=96 +lat_1=-29.5 +lat_2=-45.5 +x_0=0 +y_0=0 +R=6371007.180918474 +units=m +type=crs",
                layout::method::ALBERS_EQUAL_AREA,
            ),
            (
                "EPSG:4326",
                "EPSG:6933",
                layout::method::CYLINDRICAL_EQUAL_AREA,
            ),
            (
                SPHERE,
                "+proj=cea +lat_ts=30 +lon_0=0 +x_0=0 +y_0=0 +R=6371007.180918474 +units=m +type=crs",
                layout::method::CYLINDRICAL_EQUAL_AREA,
            ),
            (
                "EPSG:4326",
                "+proj=laea +lat_0=0 +lon_0=0 +x_0=0 +y_0=0 +datum=WGS84 +units=m +type=crs",
                layout::method::LAMBERT_AZIMUTHAL_EQUAL_AREA,
            ),
            (
                "EPSG:4326",
                "+proj=laea +lat_0=35 +lon_0=10 +x_0=0 +y_0=0 +datum=WGS84 +units=m +type=crs",
                layout::method::LAMBERT_AZIMUTHAL_EQUAL_AREA,
            ),
            (
                "EPSG:4326",
                "EPSG:6931",
                layout::method::LAMBERT_AZIMUTHAL_EQUAL_AREA,
            ),
            (
                "EPSG:4326",
                "EPSG:6932",
                layout::method::LAMBERT_AZIMUTHAL_EQUAL_AREA,
            ),
        ] {
            for (from, to, direction) in [(source, target, FORWARD), (target, source, INVERSE)] {
                let plan = cugeo_proj::Plan::from_crs(from, to, None).unwrap();
                let stages = plan.experimental_cuda_stages().unwrap();
                assert_eq!(stages.len(), 1);
                let selected = EqualAreaPlan::from_wire(&stages[0]).unwrap();
                assert_eq!(selected.method, method);
                assert_eq!(selected.direction, direction);
            }
        }
    }
}
