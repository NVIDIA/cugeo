// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Lambert Conformal Conic and Polar Stereographic follow cugeo-proj's prepared
// conformal operation. See THIRD_PARTY_NOTICES.md.

use crate::cuda_argument_layouts::{self as layout, slot};
use crate::{__nv_fma, __nv_sincos};
use cuda_device::{DisjointSlice, cuda_module, device, kernel, thread};

const FORWARD: u32 = 1;
const INVERSE: u32 = 2;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct DomainParameters {
    forward_lon_min: f64,
    forward_lon_max: f64,
    forward_lat_min: f64,
    forward_lat_max: f64,
    inverse_x_min: f64,
    inverse_x_max: f64,
    inverse_y_min: f64,
    inverse_y_max: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct ConformalParameters {
    semi_major_metres: f64,
    eccentricity: f64,
    central_meridian_radians: f64,
    false_easting_metres: f64,
    false_northing_metres: f64,
    x_unit_to_metre: f64,
    y_unit_to_metre: f64,
    primary: f64,
    secondary: f64,
    tertiary: f64,
    scale_factor: f64,
    domain: DomainParameters,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct ConformalPlan {
    pub(crate) method: u32,
    pub(crate) direction: u32,
    pub(crate) parameters: ConformalParameters,
}

impl ConformalPlan {
    pub(crate) fn from_wire(wire: &cugeo_proj::experimental::CudaPlanWire) -> Result<Self, String> {
        if wire.argument_layout_version != layout::ARGUMENT_LAYOUT_VERSION {
            return Err(format!(
                "CUDA argument layout {} is not supported by Rust SIMT layout {}",
                wire.argument_layout_version,
                layout::ARGUMENT_LAYOUT_VERSION
            ));
        }
        if !matches!(
            wire.method,
            layout::method::LAMBERT_CONFORMAL_CONIC | layout::method::POLAR_STEREOGRAPHIC
        ) {
            return Err(format!(
                "CUDA method {} is not in the conformal family",
                wire.method
            ));
        }
        if !matches!(wire.direction, FORWARD | INVERSE) {
            return Err(format!(
                "CUDA direction {} is not forward or inverse",
                wire.direction
            ));
        }
        if wire.variant != 0 {
            return Err(format!(
                "conformal CUDA variant {} is not supported",
                wire.variant
            ));
        }

        let values = &wire.parameters;
        let domain = DomainParameters {
            forward_lon_min: values[slot::conformal_lcc::FORWARD_LONGITUDE_MIN_DEGREES],
            forward_lon_max: values[slot::conformal_lcc::FORWARD_LONGITUDE_MAX_DEGREES],
            forward_lat_min: values[slot::conformal_lcc::FORWARD_LATITUDE_MIN_DEGREES],
            forward_lat_max: values[slot::conformal_lcc::FORWARD_LATITUDE_MAX_DEGREES],
            inverse_x_min: values[slot::conformal_lcc::INVERSE_X_MIN],
            inverse_x_max: values[slot::conformal_lcc::INVERSE_X_MAX],
            inverse_y_min: values[slot::conformal_lcc::INVERSE_Y_MIN],
            inverse_y_max: values[slot::conformal_lcc::INVERSE_Y_MAX],
        };
        let common = (
            values[slot::conformal_lcc::SEMI_MAJOR_METRES],
            values[slot::conformal_lcc::ECCENTRICITY],
            values[slot::conformal_lcc::CENTRAL_MERIDIAN_RADIANS],
            values[slot::conformal_lcc::FALSE_EASTING_METRES],
            values[slot::conformal_lcc::FALSE_NORTHING_METRES],
            values[slot::conformal_lcc::X_UNIT_TO_METRE],
            values[slot::conformal_lcc::Y_UNIT_TO_METRE],
        );
        if wire.method == layout::method::LAMBERT_CONFORMAL_CONIC
            && (0..kernels::GAUSSIAN_TO_GEODETIC.len()).any(|index| {
                values[slot::conformal_lcc::GAUSSIAN_TO_GEODETIC_0 + index].to_bits()
                    != kernels::GAUSSIAN_TO_GEODETIC[index].to_bits()
            })
        {
            return Err(
                "the Rust SIMT conformal kernels map conformal to geodetic latitude on WGS84 only"
                    .into(),
            );
        }
        let (primary, secondary, tertiary, scale_factor) =
            if wire.method == layout::method::LAMBERT_CONFORMAL_CONIC {
                (
                    values[slot::conformal_lcc::CONE_CONSTANT],
                    values[slot::conformal_lcc::CONE_SCALE_CONSTANT],
                    values[slot::conformal_lcc::NORMALIZED_ORIGIN_RADIUS],
                    values[slot::conformal_lcc::SCALE_FACTOR],
                )
            } else {
                (
                    values[slot::conformal_polar::NORMALIZED_POLAR_SCALE],
                    values[slot::conformal_polar::HEMISPHERE_SIGN],
                    values[slot::conformal_polar::SETUP_PROFILE],
                    1.0,
                )
            };
        let parameters = ConformalParameters {
            semi_major_metres: common.0,
            eccentricity: common.1,
            central_meridian_radians: common.2,
            false_easting_metres: common.3,
            false_northing_metres: common.4,
            x_unit_to_metre: common.5,
            y_unit_to_metre: common.6,
            primary,
            secondary,
            tertiary,
            scale_factor,
            domain,
        };
        parameters.validate(wire.method)?;
        Ok(Self {
            method: wire.method,
            direction: wire.direction,
            parameters,
        })
    }
}

impl ConformalParameters {
    fn validate(self, method: u32) -> Result<(), String> {
        let ordered =
            |lower: f64, upper: f64| lower.is_finite() && upper.is_finite() && lower <= upper;
        let common = self.semi_major_metres.is_finite()
            && self.semi_major_metres > 0.0
            && self.eccentricity.is_finite()
            && (0.0..1.0).contains(&self.eccentricity)
            && self.central_meridian_radians.is_finite()
            && self.false_easting_metres.is_finite()
            && self.false_northing_metres.is_finite()
            && self.x_unit_to_metre.is_finite()
            && self.x_unit_to_metre != 0.0
            && self.y_unit_to_metre.is_finite()
            && self.y_unit_to_metre != 0.0
            && ordered(self.domain.forward_lon_min, self.domain.forward_lon_max)
            && ordered(self.domain.forward_lat_min, self.domain.forward_lat_max)
            && ordered(self.domain.inverse_x_min, self.domain.inverse_x_max)
            && ordered(self.domain.inverse_y_min, self.domain.inverse_y_max);
        let specific = if method == layout::method::LAMBERT_CONFORMAL_CONIC {
            self.primary.is_finite()
                && self.primary != 0.0
                && self.secondary.is_finite()
                && self.secondary != 0.0
                && self.tertiary.is_finite()
                && self.scale_factor.is_finite()
                && self.scale_factor > 0.0
        } else {
            self.primary.is_finite()
                && self.primary > 0.0
                && matches!(self.secondary, -1.0 | 1.0)
                && matches!(self.tertiary, 1.0 | 2.0 | 3.0)
        };
        if common && specific {
            Ok(())
        } else {
            Err("invalid conformal Rust SIMT parameters".into())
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
    const POLE_DEGREES_INTERIOR: f64 = 89.999_999_999_999_99;
    pub(crate) const GAUSSIAN_TO_GEODETIC: [f64; 6] = [
        f64::from_bits(0x3f6b_7f32_d931_4907),
        f64::from_bits(0x3edb_907e_bfe1_e078),
        f64::from_bits(0x3e52_f29b_4bf3_d65e),
        f64::from_bits(0x3dcd_9e96_dff3_9f0d),
        f64::from_bits(0x3d48_d381_b836_e954),
        f64::from_bits(0x3cc5_d1be_03c1_ebff),
    ];

    #[device]
    fn conformal_fma(left: f64, right: f64, addend: f64) -> f64 {
        unsafe { __nv_fma(left, right, addend) }
    }

    #[device]
    fn conformal_sincos(value: f64) -> (f64, f64) {
        let mut sin = 0.0;
        let mut cos = 0.0;
        unsafe { __nv_sincos(value, &raw mut sin, &raw mut cos) };
        (sin, cos)
    }

    #[device]
    fn conformal_geographic_domain(lon: f64, lat: f64, domain: DomainParameters) -> bool {
        lon.is_finite()
            && lat.is_finite()
            && lon >= domain.forward_lon_min
            && lon <= domain.forward_lon_max
            && lat >= domain.forward_lat_min
            && lat <= domain.forward_lat_max
    }

    #[device]
    fn conformal_projected_domain(x: f64, y: f64, domain: DomainParameters) -> bool {
        x.is_finite()
            && y.is_finite()
            && x >= domain.inverse_x_min
            && x <= domain.inverse_x_max
            && y >= domain.inverse_y_min
            && y <= domain.inverse_y_max
    }

    #[device]
    fn conformal_delta_longitude(lon: f64, origin: f64) -> f64 {
        let mut delta = lon * DEGREES_TO_RADIANS - origin;
        while delta > PI {
            delta -= TWO_PI;
        }
        while delta < -PI {
            delta += TWO_PI;
        }
        delta
    }

    #[device]
    fn conformal_represented_longitude(lambda: f64, origin: f64, domain: DomainParameters) -> f64 {
        let unwrapped = lambda + origin;
        let wrapped = unwrapped - TWO_PI * crate::round_ties_even(unwrapped / TWO_PI);
        let mut lon = wrapped * RADIANS_TO_DEGREES;
        if (unwrapped.abs() - PI).abs() <= 4.0 * f64::EPSILON {
            lon = libm::copysign(180.0, unwrapped);
        }
        let midpoint =
            domain.forward_lon_min + 0.5 * (domain.forward_lon_max - domain.forward_lon_min);
        lon + 360.0 * crate::round_ties_even((midpoint - lon) / 360.0)
    }

    #[device]
    fn conformal_snap(value: f64, lower: f64, upper: f64) -> f64 {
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
    fn conformal_inverse_spherical_log_t(log_t: f64) -> f64 {
        if log_t >= 0.0 {
            2.0 * (-log_t).exp().atan() - HALF_PI
        } else {
            HALF_PI - 2.0 * log_t.exp().atan()
        }
    }

    #[device]
    fn conformal_log_t(phi: f64, eccentricity: f64) -> (f64, bool) {
        let (sin_phi, _) = conformal_sincos(phi);
        let e_sin = eccentricity * sin_phi;
        let numerator = 1.0 - e_sin;
        let denominator = 1.0 + e_sin;
        let half_angle = 0.5 * (HALF_PI - phi);
        if numerator <= 0.0 || denominator <= 0.0 || half_angle <= 0.0 || half_angle >= HALF_PI {
            return (0.0, false);
        }
        let value = half_angle.tan().ln() - 0.5 * eccentricity * (numerator / denominator).ln();
        (value, value.is_finite())
    }

    #[device]
    fn conformal_t(phi: f64, eccentricity: f64) -> (f64, bool) {
        let e_sin = eccentricity * phi.sin();
        let numerator = 1.0 - e_sin;
        let denominator = 1.0 + e_sin;
        let half_angle = 0.5 * (HALF_PI - phi);
        if numerator <= 0.0 || denominator <= 0.0 || half_angle <= 0.0 || half_angle >= HALF_PI {
            return (0.0, false);
        }
        let tangent = half_angle.tan();
        let value = if eccentricity == 0.0 {
            tangent
        } else {
            tangent * (eccentricity * e_sin.atanh()).exp()
        };
        (value, value.is_finite() && value > 0.0)
    }

    #[device]
    fn conformal_geodetic_from_conformal(chi: f64) -> f64 {
        let (sin_two, cos_two) = conformal_sincos(2.0 * chi);
        let recurrence = 2.0 * cos_two;
        let mut previous_2 = 0.0;
        let mut previous_1 = GAUSSIAN_TO_GEODETIC[5];
        let mut index = 5;
        while index > 0 {
            index -= 1;
            let current = conformal_fma(
                recurrence,
                previous_1,
                GAUSSIAN_TO_GEODETIC[index] - previous_2,
            );
            previous_2 = previous_1;
            previous_1 = current;
        }
        conformal_fma(previous_1, sin_two, chi)
    }

    #[device]
    fn conformal_to_external(nx: f64, ny: f64, p: ConformalParameters) -> (f64, f64, bool) {
        let x = conformal_fma(p.semi_major_metres, nx, p.false_easting_metres) / p.x_unit_to_metre;
        let y = conformal_fma(p.semi_major_metres, ny, p.false_northing_metres) / p.y_unit_to_metre;
        (x, y, x.is_finite() && y.is_finite())
    }

    #[device]
    fn conformal_from_external(x: f64, y: f64, p: ConformalParameters) -> (f64, f64, bool) {
        let nx = (x * p.x_unit_to_metre - p.false_easting_metres) / p.semi_major_metres;
        let ny = (y * p.y_unit_to_metre - p.false_northing_metres) / p.semi_major_metres;
        (nx, ny, nx.is_finite() && ny.is_finite())
    }

    #[device]
    fn conformal_origin_radius(radius: f64, setup_scale: f64, p: ConformalParameters) -> bool {
        if radius == 0.0 {
            return true;
        }
        let magnitude = 1.0
            + setup_scale.abs()
            + (p.false_easting_metres / p.semi_major_metres).abs()
            + (p.false_northing_metres / p.semi_major_metres).abs();
        let representation_band = 32.0 * f64::EPSILON * magnitude;
        let contract_band = 0.25e-6 / p.semi_major_metres;
        radius <= representation_band.min(contract_band)
    }

    #[device]
    fn conformal_lcc_forward(lon: f64, lat: f64, p: ConformalParameters) -> (f64, f64, u8) {
        if !conformal_geographic_domain(lon, lat, p.domain) {
            return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
        }
        let cone_sign = libm::copysign(1.0, p.primary);
        let signed_lat = cone_sign * lat;
        if signed_lat <= -POLE_DEGREES_INTERIOR {
            return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
        }
        let rho = if signed_lat >= POLE_DEGREES_INTERIOR {
            libm::copysign(0.0, p.primary)
        } else {
            let log_t = conformal_log_t(lat * DEGREES_TO_RADIANS, p.eccentricity);
            if !log_t.1 {
                return (f64::NAN, f64::NAN, ROW_NUMERICAL_FAILURE);
            }
            p.secondary * p.scale_factor * (p.primary * log_t.0).exp()
        };
        let theta = p.primary * conformal_delta_longitude(lon, p.central_meridian_radians);
        let (sin_theta, cos_theta) = conformal_sincos(theta);
        let result = conformal_to_external(
            rho * sin_theta,
            conformal_fma(-rho, cos_theta, p.tertiary),
            p,
        );
        if rho.is_finite() && result.2 {
            (result.0, result.1, ROW_OK)
        } else {
            (f64::NAN, f64::NAN, ROW_NUMERICAL_FAILURE)
        }
    }

    #[device]
    fn conformal_lcc_inverse(x: f64, y: f64, p: ConformalParameters) -> (f64, f64, u8) {
        if !conformal_projected_domain(x, y, p.domain) {
            return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
        }
        let normalized = conformal_from_external(x, y, p);
        if !normalized.2 {
            return (f64::NAN, f64::NAN, ROW_NUMERICAL_FAILURE);
        }
        let mut nx = normalized.0;
        let mut dy = p.tertiary - normalized.1;
        let radius = libm::hypot(nx, dy);
        if !radius.is_finite() {
            return (f64::NAN, f64::NAN, ROW_NUMERICAL_FAILURE);
        }
        let (lambda, phi) = if conformal_origin_radius(radius, p.tertiary, p) {
            (0.0, libm::copysign(HALF_PI, p.primary))
        } else {
            let rho = if p.primary < 0.0 {
                nx = -nx;
                dy = -dy;
                -radius
            } else {
                radius
            };
            let ratio = rho / (p.secondary * p.scale_factor);
            if ratio <= 0.0 || !ratio.is_finite() {
                return (f64::NAN, f64::NAN, ROW_NUMERICAL_FAILURE);
            }
            let lambda = libm::atan2(nx, dy) / p.primary;
            let log_t = ratio.ln() / p.primary;
            let phi = conformal_geodetic_from_conformal(conformal_inverse_spherical_log_t(log_t));
            if !lambda.is_finite() || !phi.is_finite() {
                return (f64::NAN, f64::NAN, ROW_NUMERICAL_FAILURE);
            }
            (lambda, phi)
        };
        conformal_finish_inverse(lambda, phi, p)
    }

    #[device]
    fn conformal_stere_forward(lon: f64, lat: f64, p: ConformalParameters) -> (f64, f64, u8) {
        if !conformal_geographic_domain(lon, lat, p.domain) {
            return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
        }
        let signed_lat = p.secondary * lat;
        if signed_lat <= -POLE_DEGREES_INTERIOR {
            return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
        }
        let rho = if signed_lat >= POLE_DEGREES_INTERIOR {
            0.0
        } else {
            let t = conformal_t(p.secondary * lat * DEGREES_TO_RADIANS, p.eccentricity);
            if !t.1 {
                return (f64::NAN, f64::NAN, ROW_NUMERICAL_FAILURE);
            }
            p.primary * t.0
        };
        let lambda = conformal_delta_longitude(lon, p.central_meridian_radians);
        let (sin_lambda, cos_lambda) = conformal_sincos(lambda);
        let result = conformal_to_external(rho * sin_lambda, -p.secondary * rho * cos_lambda, p);
        if rho.is_finite() && result.2 {
            (result.0, result.1, ROW_OK)
        } else {
            (f64::NAN, f64::NAN, ROW_NUMERICAL_FAILURE)
        }
    }

    #[device]
    fn conformal_stere_inverse(x: f64, y: f64, p: ConformalParameters) -> (f64, f64, u8) {
        if !conformal_projected_domain(x, y, p.domain) {
            return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
        }
        let normalized = conformal_from_external(x, y, p);
        if !normalized.2 {
            return (f64::NAN, f64::NAN, ROW_NUMERICAL_FAILURE);
        }
        let y_adjusted = -p.secondary * normalized.1;
        let rho = libm::hypot(normalized.0, y_adjusted);
        if !rho.is_finite() {
            return (f64::NAN, f64::NAN, ROW_NUMERICAL_FAILURE);
        }
        let (lambda, phi) = if conformal_origin_radius(rho, 0.0, p) {
            (0.0, p.secondary * HALF_PI)
        } else {
            let t = rho / p.primary;
            if t <= 0.0 || !t.is_finite() {
                return (f64::NAN, f64::NAN, ROW_NUMERICAL_FAILURE);
            }
            (
                libm::atan2(normalized.0, y_adjusted),
                p.secondary * conformal_geodetic_from_conformal(HALF_PI - 2.0 * t.atan()),
            )
        };
        conformal_finish_inverse(lambda, phi, p)
    }

    #[device]
    fn conformal_finish_inverse(lambda: f64, phi: f64, p: ConformalParameters) -> (f64, f64, u8) {
        let lon = conformal_snap(
            conformal_represented_longitude(lambda, p.central_meridian_radians, p.domain),
            p.domain.forward_lon_min,
            p.domain.forward_lon_max,
        );
        let lat = conformal_snap(
            phi * RADIANS_TO_DEGREES,
            p.domain.forward_lat_min,
            p.domain.forward_lat_max,
        );
        if !lon.is_finite() || !lat.is_finite() {
            return (f64::NAN, f64::NAN, ROW_NUMERICAL_FAILURE);
        }
        if !conformal_geographic_domain(lon, lat, p.domain) {
            return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
        }
        (lon, lat, ROW_OK)
    }

    #[allow(clippy::too_many_arguments)]
    #[kernel]
    pub fn conformal_transform(
        input_x: &[f64],
        input_y: &[f64],
        mut output_x: DisjointSlice<f64>,
        mut output_y: DisjointSlice<f64>,
        mut status: DisjointSlice<u8>,
        method: u32,
        direction: u32,
        parameters: ConformalParameters,
    ) {
        let row = thread::index_1d().get();
        if row >= input_x.len() {
            return;
        }
        let first = input_x[row];
        let second = input_y[row];
        let result = if !first.is_finite() || !second.is_finite() {
            (f64::NAN, f64::NAN, ROW_INVALID_INPUT)
        } else if method == layout::method::LAMBERT_CONFORMAL_CONIC {
            if direction == FORWARD {
                conformal_lcc_forward(first, second, parameters)
            } else {
                conformal_lcc_inverse(first, second, parameters)
            }
        } else if direction == FORWARD {
            conformal_stere_forward(first, second, parameters)
        } else {
            conformal_stere_inverse(first, second, parameters)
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

    const LCC_1SP_NORTH: &str = "+proj=lcc +lat_0=33 +lon_0=-96 +lat_1=33 +k_0=0.9999 +x_0=200000 +y_0=100000 +datum=WGS84 +units=m +type=crs";
    const LCC_1SP_SOUTH: &str = "+proj=lcc +lat_0=-33 +lon_0=135 +lat_1=-33 +k_0=0.9999 +x_0=200000 +y_0=100000 +datum=WGS84 +units=m +type=crs";
    const LCC_1SP_FOOT: &str = "+proj=lcc +lat_0=35 +lon_0=-90 +lat_1=35 +k_0=0.9999 +x_0=304800 +y_0=609600 +datum=WGS84 +units=ft +type=crs";

    #[test]
    fn canonical_plans_unpack_into_typed_conformal_parameters() {
        for (source, target, method) in [
            (
                "EPSG:4326",
                LCC_1SP_NORTH,
                layout::method::LAMBERT_CONFORMAL_CONIC,
            ),
            (
                "EPSG:4326",
                LCC_1SP_SOUTH,
                layout::method::LAMBERT_CONFORMAL_CONIC,
            ),
            (
                "EPSG:4326",
                LCC_1SP_FOOT,
                layout::method::LAMBERT_CONFORMAL_CONIC,
            ),
            (
                "EPSG:4326",
                "EPSG:7755",
                layout::method::LAMBERT_CONFORMAL_CONIC,
            ),
            (
                "EPSG:4326",
                "EPSG:3033",
                layout::method::LAMBERT_CONFORMAL_CONIC,
            ),
            (
                "EPSG:4326",
                "EPSG:5041",
                layout::method::POLAR_STEREOGRAPHIC,
            ),
            (
                "EPSG:4326",
                "EPSG:5042",
                layout::method::POLAR_STEREOGRAPHIC,
            ),
            (
                "EPSG:4326",
                "EPSG:3413",
                layout::method::POLAR_STEREOGRAPHIC,
            ),
            (
                "EPSG:4326",
                "EPSG:3031",
                layout::method::POLAR_STEREOGRAPHIC,
            ),
        ] {
            for (from, to, direction) in [(source, target, FORWARD), (target, source, INVERSE)] {
                let plan = cugeo_proj::Plan::from_crs(from, to, None).unwrap();
                let stages = plan.experimental_cuda_stages().unwrap();
                assert_eq!(stages.len(), 1);
                let selected = ConformalPlan::from_wire(&stages[0]).unwrap();
                assert_eq!(selected.method, method);
                assert_eq!(selected.direction, direction);
            }
        }
    }

    #[test]
    fn lambert_conformal_conic_plans_on_other_ellipsoids_are_refused() {
        for (from, to) in [("EPSG:4269", "EPSG:32118"), ("EPSG:32118", "EPSG:4269")] {
            let plan = cugeo_proj::Plan::from_crs(from, to, None).unwrap();
            let error =
                ConformalPlan::from_wire(&plan.experimental_cuda_stages().unwrap()[0]).unwrap_err();
            assert!(error.contains("WGS84 only"), "{error}");
        }
    }
}
