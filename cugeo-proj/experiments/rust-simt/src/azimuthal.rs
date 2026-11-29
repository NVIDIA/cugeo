// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Spherical Orthographic, Gnomonic, and Azimuthal Equidistant follow the
// prepared cugeo-proj azimuthal operation. See THIRD_PARTY_NOTICES.md.

use crate::cuda_argument_layouts::{self as layout, slot};
use crate::{__nv_fma, __nv_sincos};
use cuda_device::{DisjointSlice, cuda_module, device, kernel, thread};

const FORWARD: u32 = 1;
const INVERSE: u32 = 2;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct AzimuthalParameters {
    radius_metres: f64,
    sine_origin_latitude: f64,
    cosine_origin_latitude: f64,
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
    inverse_radius: f64,
    forward_minimum_cosine_c: f64,
    inverse_minimum_cosine_latitude_squared: f64,
    inverse_maximum_normalized_radius: f64,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct AzimuthalPlan {
    pub(crate) method: u32,
    pub(crate) direction: u32,
    pub(crate) parameters: AzimuthalParameters,
}

impl AzimuthalPlan {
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
            layout::method::ORTHOGRAPHIC
                | layout::method::GNOMONIC
                | layout::method::AZIMUTHAL_EQUIDISTANT
        ) {
            return Err(format!(
                "CUDA method {} is not in the azimuthal family",
                wire.method
            ));
        }
        const GENERIC: u32 = layout::variant::azimuthal_equidistant_profile::GENERIC;
        const SOUTH_POLAR: u32 =
            layout::variant::azimuthal_equidistant_profile::SOUTH_POLAR_AUTHALIC_SPHERE;
        let valid_variant = if wire.method == layout::method::AZIMUTHAL_EQUIDISTANT {
            (GENERIC..=SOUTH_POLAR).contains(&wire.variant)
        } else {
            wire.variant == GENERIC
        };
        if !valid_variant || !matches!(wire.direction, FORWARD | INVERSE) {
            return Err("unsupported azimuthal CUDA variant or direction".into());
        }
        let values = &wire.parameters;
        if values[slot::azimuthal::ECCENTRICITY_SQUARED] != 0.0 {
            return Err("Rust SIMT azimuthal kernels require a sphere".into());
        }
        let parameters = AzimuthalParameters {
            radius_metres: values[slot::azimuthal::RADIUS_METRES],
            sine_origin_latitude: values[slot::azimuthal::SINE_ORIGIN_LATITUDE],
            cosine_origin_latitude: values[slot::azimuthal::COSINE_ORIGIN_LATITUDE],
            central_meridian_radians: values[slot::azimuthal::CENTRAL_MERIDIAN_RADIANS],
            false_easting_metres: values[slot::azimuthal::FALSE_EASTING_METRES],
            false_northing_metres: values[slot::azimuthal::FALSE_NORTHING_METRES],
            forward_longitude_min_degrees: values[slot::azimuthal::FORWARD_LONGITUDE_MIN_DEGREES],
            forward_longitude_max_degrees: values[slot::azimuthal::FORWARD_LONGITUDE_MAX_DEGREES],
            forward_latitude_min_degrees: values[slot::azimuthal::FORWARD_LATITUDE_MIN_DEGREES],
            forward_latitude_max_degrees: values[slot::azimuthal::FORWARD_LATITUDE_MAX_DEGREES],
            inverse_x_min_metres: values[slot::azimuthal::INVERSE_X_MIN_METRES],
            inverse_x_max_metres: values[slot::azimuthal::INVERSE_X_MAX_METRES],
            inverse_y_min_metres: values[slot::azimuthal::INVERSE_Y_MIN_METRES],
            inverse_y_max_metres: values[slot::azimuthal::INVERSE_Y_MAX_METRES],
            inverse_radius: values[slot::azimuthal::INVERSE_RADIUS],
            forward_minimum_cosine_c: values[slot::azimuthal::FORWARD_MINIMUM_COSINE_C],
            inverse_minimum_cosine_latitude_squared: values
                [slot::azimuthal::INVERSE_MINIMUM_COSINE_LATITUDE_SQUARED],
            inverse_maximum_normalized_radius: values
                [slot::azimuthal::INVERSE_MAXIMUM_NORMALIZED_RADIUS],
        };
        parameters.validate()?;
        Ok(Self {
            method: wire.method,
            direction: wire.direction,
            parameters,
        })
    }
}

impl AzimuthalParameters {
    fn validate(self) -> Result<(), String> {
        let ordered =
            |lower: f64, upper: f64| lower.is_finite() && upper.is_finite() && lower <= upper;
        let valid = self.radius_metres.is_finite()
            && self.radius_metres > 0.0
            && self.sine_origin_latitude.is_finite()
            && (-1.0..=1.0).contains(&self.sine_origin_latitude)
            && self.cosine_origin_latitude.is_finite()
            && (0.0..=1.0).contains(&self.cosine_origin_latitude)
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
            && ordered(self.inverse_y_min_metres, self.inverse_y_max_metres)
            && self.inverse_radius.is_finite()
            && self.inverse_radius > 0.0
            && self.forward_minimum_cosine_c.is_finite()
            && self.inverse_minimum_cosine_latitude_squared.is_finite()
            && self.inverse_minimum_cosine_latitude_squared > 0.0
            && self.inverse_maximum_normalized_radius.is_finite()
            && self.inverse_maximum_normalized_radius > 0.0;
        if valid {
            Ok(())
        } else {
            Err("invalid azimuthal Rust SIMT parameters".into())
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
    const TWO_PI: f64 = 2.0 * PI;
    const DEGREES_TO_RADIANS: f64 = PI / 180.0;
    const RADIANS_TO_DEGREES: f64 = 180.0 / PI;
    const CENTER_TOLERANCE_SQUARED: f64 = 1.0e-28;
    const AEQD_MAXIMUM_ABS_SIN_PHI: f64 = 0.999_995_065_201_858_2;

    #[device]
    fn azimuthal_fma(left: f64, right: f64, addend: f64) -> f64 {
        unsafe { __nv_fma(left, right, addend) }
    }

    #[device]
    fn azimuthal_sincos(value: f64) -> (f64, f64) {
        let mut sin = 0.0;
        let mut cos = 0.0;
        unsafe { __nv_sincos(value, &raw mut sin, &raw mut cos) };
        (sin, cos)
    }

    #[device]
    fn azimuthal_geographic_domain(lon: f64, lat: f64, p: AzimuthalParameters) -> bool {
        lon >= p.forward_longitude_min_degrees
            && lon <= p.forward_longitude_max_degrees
            && lat >= p.forward_latitude_min_degrees
            && lat <= p.forward_latitude_max_degrees
    }

    #[device]
    fn azimuthal_delta_longitude(lon: f64, origin: f64) -> f64 {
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
    fn azimuthal_represented_longitude(lambda: f64, p: AzimuthalParameters) -> f64 {
        let unwrapped = lambda + p.central_meridian_radians;
        let wrapped = unwrapped - TWO_PI * crate::round_ties_even(unwrapped / TWO_PI);
        let mut lon = wrapped * RADIANS_TO_DEGREES;
        if (unwrapped.abs() - PI).abs() <= 4.0 * f64::EPSILON {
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
    fn azimuthal_snap(value: f64, lower: f64, upper: f64) -> f64 {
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
    #[allow(clippy::manual_clamp)]
    fn azimuthal_checked_unit(value: f64) -> (f64, bool) {
        if !value.is_finite()
            || value < -1.0 - 64.0 * f64::EPSILON
            || value > 1.0 + 64.0 * f64::EPSILON
        {
            (value, false)
        } else {
            (value.max(-1.0).min(1.0), true)
        }
    }

    #[device]
    fn azimuthal_forward(
        lon: f64,
        lat: f64,
        method: u32,
        p: AzimuthalParameters,
    ) -> (f64, f64, u8) {
        if !azimuthal_geographic_domain(lon, lat, p) {
            return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
        }
        let lambda = azimuthal_delta_longitude(lon, p.central_meridian_radians);
        let phi = lat * DEGREES_TO_RADIANS;
        let (sin_phi, cos_phi) = azimuthal_sincos(phi);
        let (sin_lambda, cos_lambda) = azimuthal_sincos(lambda);
        let cos_phi_cos_lambda = cos_phi * cos_lambda;
        let raw_cos_c = azimuthal_fma(
            p.sine_origin_latitude,
            sin_phi,
            p.cosine_origin_latitude * cos_phi_cos_lambda,
        );
        let x_basis = cos_phi * sin_lambda;
        let y_basis = azimuthal_fma(
            p.cosine_origin_latitude,
            sin_phi,
            -p.sine_origin_latitude * cos_phi_cos_lambda,
        );
        let (x, y) = if method == layout::method::ORTHOGRAPHIC {
            if raw_cos_c < p.forward_minimum_cosine_c {
                return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
            }
            (
                azimuthal_fma(p.radius_metres, x_basis, p.false_easting_metres),
                azimuthal_fma(p.radius_metres, y_basis, p.false_northing_metres),
            )
        } else if method == layout::method::GNOMONIC {
            if raw_cos_c < p.forward_minimum_cosine_c {
                return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
            }
            let scale = p.radius_metres / raw_cos_c;
            (
                azimuthal_fma(scale, x_basis, p.false_easting_metres),
                azimuthal_fma(scale, y_basis, p.false_northing_metres),
            )
        } else {
            let cos_c = azimuthal_checked_unit(raw_cos_c);
            if !cos_c.1 {
                return (f64::NAN, f64::NAN, ROW_NUMERICAL_FAILURE);
            }
            if cos_c.0 < p.forward_minimum_cosine_c {
                return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
            }
            let endpoint_distance = (cos_c.0.abs() - 1.0).abs();
            let k = if endpoint_distance < 1.0e-14 {
                1.0
            } else {
                let c = cos_c.0.acos();
                let sin_c = c.sin();
                if !c.is_finite() || !sin_c.is_finite() || sin_c == 0.0 {
                    return (f64::NAN, f64::NAN, ROW_NUMERICAL_FAILURE);
                }
                c / sin_c
            };
            let scale = p.radius_metres * k;
            (
                azimuthal_fma(scale, x_basis, p.false_easting_metres),
                azimuthal_fma(scale, y_basis, p.false_northing_metres),
            )
        };
        if x.is_finite() && y.is_finite() {
            (x, y, ROW_OK)
        } else {
            (f64::NAN, f64::NAN, ROW_NUMERICAL_FAILURE)
        }
    }

    #[device]
    fn azimuthal_finish_inverse(lambda: f64, phi: f64, p: AzimuthalParameters) -> (f64, f64, u8) {
        let lon = azimuthal_snap(
            azimuthal_represented_longitude(lambda, p),
            p.forward_longitude_min_degrees,
            p.forward_longitude_max_degrees,
        );
        let lat = azimuthal_snap(
            phi * RADIANS_TO_DEGREES,
            p.forward_latitude_min_degrees,
            p.forward_latitude_max_degrees,
        );
        if !lon.is_finite() || !lat.is_finite() {
            return (f64::NAN, f64::NAN, ROW_NUMERICAL_FAILURE);
        }
        if !azimuthal_geographic_domain(lon, lat, p) {
            return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
        }
        (lon, lat, ROW_OK)
    }

    #[device]
    fn azimuthal_inverse(x: f64, y: f64, method: u32, p: AzimuthalParameters) -> (f64, f64, u8) {
        if x < p.inverse_x_min_metres
            || x > p.inverse_x_max_metres
            || y < p.inverse_y_min_metres
            || y > p.inverse_y_max_metres
        {
            return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
        }
        let dx = x - p.false_easting_metres;
        let dy = y - p.false_northing_metres;
        let physical_rho = libm::hypot(dx, dy);
        if !physical_rho.is_finite()
            || physical_rho > p.radius_metres * p.inverse_maximum_normalized_radius
        {
            return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
        }
        let cx = dx * p.inverse_radius;
        let cy = dy * p.inverse_radius;
        let rho_squared = azimuthal_fma(cx, cx, cy * cy);
        if rho_squared <= CENTER_TOLERANCE_SQUARED {
            return azimuthal_finish_inverse(
                0.0,
                libm::atan2(p.sine_origin_latitude, p.cosine_origin_latitude),
                p,
            );
        }

        let (phi_argument, lambda, horizontal_squared, horizontal_scale_squared) = if method
            == layout::method::ORTHOGRAPHIC
        {
            let cos_c_squared = azimuthal_fma(-cx, cx, azimuthal_fma(-cy, cy, 1.0));
            let cos_c = cos_c_squared.max(0.0).sqrt();
            let phi_argument =
                azimuthal_fma(cos_c, p.sine_origin_latitude, cy * p.cosine_origin_latitude);
            let denominator = azimuthal_fma(
                cos_c,
                p.cosine_origin_latitude,
                -cy * p.sine_origin_latitude,
            );
            (
                phi_argument,
                libm::atan2(cx, denominator),
                azimuthal_fma(cx, cx, denominator * denominator),
                1.0,
            )
        } else if method == layout::method::GNOMONIC {
            let norm_squared = azimuthal_fma(cx, cx, azimuthal_fma(cy, cy, 1.0));
            let norm = norm_squared.sqrt();
            let phi_argument =
                azimuthal_fma(cy, p.cosine_origin_latitude, p.sine_origin_latitude) / norm;
            let denominator = azimuthal_fma(-cy, p.sine_origin_latitude, p.cosine_origin_latitude);
            (
                phi_argument,
                libm::atan2(cx, denominator),
                azimuthal_fma(cx, cx, denominator * denominator),
                norm_squared,
            )
        } else {
            let rho = rho_squared.sqrt();
            let (sin_c, cos_c) = azimuthal_sincos(rho);
            let radial_y = cy * sin_c;
            let phi_argument = azimuthal_fma(
                cos_c,
                p.sine_origin_latitude,
                radial_y * p.cosine_origin_latitude / rho,
            );
            let numerator = cx * sin_c;
            let denominator = azimuthal_fma(
                rho * cos_c,
                p.cosine_origin_latitude,
                -radial_y * p.sine_origin_latitude,
            );
            (
                phi_argument,
                libm::atan2(numerator, denominator),
                azimuthal_fma(numerator, numerator, denominator * denominator),
                rho_squared,
            )
        };

        if method == layout::method::AZIMUTHAL_EQUIDISTANT {
            if phi_argument.abs() > AEQD_MAXIMUM_ABS_SIN_PHI {
                return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
            }
        } else if horizontal_squared
            < p.inverse_minimum_cosine_latitude_squared * horizontal_scale_squared
        {
            return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
        }
        let checked = azimuthal_checked_unit(phi_argument);
        if !checked.1 || !lambda.is_finite() {
            return (f64::NAN, f64::NAN, ROW_NUMERICAL_FAILURE);
        }
        azimuthal_finish_inverse(lambda, checked.0.asin(), p)
    }

    #[allow(clippy::too_many_arguments)]
    #[kernel]
    pub fn azimuthal_transform(
        input_x: &[f64],
        input_y: &[f64],
        mut output_x: DisjointSlice<f64>,
        mut output_y: DisjointSlice<f64>,
        mut status: DisjointSlice<u8>,
        method: u32,
        direction: u32,
        parameters: AzimuthalParameters,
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
            azimuthal_forward(first, second, method, parameters)
        } else {
            azimuthal_inverse(first, second, method, parameters)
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

    const SOURCE: &str = "+proj=longlat +R=6371007.180918474 +type=crs";

    #[test]
    fn canonical_plans_unpack_into_typed_azimuthal_parameters() {
        for (projection, method) in [
            ("ortho", layout::method::ORTHOGRAPHIC),
            ("gnom", layout::method::GNOMONIC),
            ("aeqd", layout::method::AZIMUTHAL_EQUIDISTANT),
        ] {
            for (latitude, longitude) in [(0, 0), (25, -90), (90, 0), (-90, 0)] {
                let target = format!(
                    "+proj={projection} +lat_0={latitude} +lon_0={longitude} +x_0=0 +y_0=0 +R=6371007.180918474 +units=m +type=crs"
                );
                for (from, to, direction) in [
                    (SOURCE, target.as_str(), FORWARD),
                    (target.as_str(), SOURCE, INVERSE),
                ] {
                    let plan = cugeo_proj::Plan::from_crs(from, to, None).unwrap();
                    let stages = plan.experimental_cuda_stages().unwrap();
                    assert_eq!(stages.len(), 1);
                    let selected = AzimuthalPlan::from_wire(&stages[0]).unwrap();
                    assert_eq!(selected.method, method);
                    assert_eq!(selected.direction, direction);
                }
            }
        }
    }
}
