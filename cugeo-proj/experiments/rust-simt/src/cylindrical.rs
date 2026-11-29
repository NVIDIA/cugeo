// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The projection formulas follow cugeo-proj's selected PROJ operations and the
// existing CUDA C cylindrical artifact. See THIRD_PARTY_NOTICES.md.

use crate::cuda_argument_layouts::{self as layout, slot};
use crate::{__nv_fma, __nv_sincos};
use cuda_device::{DisjointSlice, cuda_module, device, kernel, thread};

const FORWARD: u32 = 1;
const INVERSE: u32 = 2;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct CylindricalParameters {
    semi_major_metres: f64,
    eccentricity: f64,
    scale_factor: f64,
    central_meridian_radians: f64,
    false_easting_metres: f64,
    false_northing_metres: f64,
    cosine_standard_parallel: f64,
    forward_longitude_min_degrees: f64,
    forward_longitude_max_degrees: f64,
    forward_latitude_min_degrees: f64,
    forward_latitude_max_degrees: f64,
    inverse_easting_min_metres: f64,
    inverse_easting_max_metres: f64,
    inverse_northing_min_metres: f64,
    inverse_northing_max_metres: f64,
    inverse_semi_major: f64,
    inverse_scale_factor: f64,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct CylindricalPlan {
    pub(crate) method: u32,
    pub(crate) direction: u32,
    pub(crate) parameters: CylindricalParameters,
}

impl CylindricalPlan {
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
            layout::method::WEB_MERCATOR
                | layout::method::MERCATOR
                | layout::method::EQUIDISTANT_CYLINDRICAL
        ) {
            return Err(format!(
                "CUDA method {} is not in the cylindrical family",
                wire.method
            ));
        }
        if !matches!(wire.direction, FORWARD | INVERSE) {
            return Err(format!(
                "CUDA direction {} is not forward or inverse",
                wire.direction
            ));
        }
        const GENERIC: u32 = layout::variant::cylindrical_profile::GENERIC;
        const MERCATOR_B: u32 = layout::variant::cylindrical_profile::MERCATOR_VARIANT_B;
        if (wire.method == layout::method::MERCATOR
            && !matches!(wire.variant, GENERIC | MERCATOR_B))
            || (wire.method != layout::method::MERCATOR && wire.variant != GENERIC)
        {
            return Err(format!(
                "cylindrical CUDA variant {} is not supported",
                wire.variant
            ));
        }

        let values = &wire.parameters;
        let parameters = CylindricalParameters {
            semi_major_metres: values[slot::cylindrical::SEMI_MAJOR_METRES],
            eccentricity: values[slot::cylindrical::ECCENTRICITY],
            scale_factor: values[slot::cylindrical::SCALE_FACTOR],
            central_meridian_radians: values[slot::cylindrical::CENTRAL_MERIDIAN_RADIANS],
            false_easting_metres: values[slot::cylindrical::FALSE_EASTING_METRES],
            false_northing_metres: values[slot::cylindrical::FALSE_NORTHING_METRES],
            cosine_standard_parallel: values[slot::cylindrical::COSINE_STANDARD_PARALLEL],
            forward_longitude_min_degrees: values[slot::cylindrical::FORWARD_LONGITUDE_MIN_DEGREES],
            forward_longitude_max_degrees: values[slot::cylindrical::FORWARD_LONGITUDE_MAX_DEGREES],
            forward_latitude_min_degrees: values[slot::cylindrical::FORWARD_LATITUDE_MIN_DEGREES],
            forward_latitude_max_degrees: values[slot::cylindrical::FORWARD_LATITUDE_MAX_DEGREES],
            inverse_easting_min_metres: values[slot::cylindrical::INVERSE_EASTING_MIN_METRES],
            inverse_easting_max_metres: values[slot::cylindrical::INVERSE_EASTING_MAX_METRES],
            inverse_northing_min_metres: values[slot::cylindrical::INVERSE_NORTHING_MIN_METRES],
            inverse_northing_max_metres: values[slot::cylindrical::INVERSE_NORTHING_MAX_METRES],
            inverse_semi_major: values[slot::cylindrical::INVERSE_SEMI_MAJOR],
            inverse_scale_factor: values[slot::cylindrical::INVERSE_SCALE_FACTOR],
        };
        parameters.validate(wire.method)?;
        Ok(Self {
            method: wire.method,
            direction: wire.direction,
            parameters,
        })
    }
}

impl CylindricalParameters {
    fn validate(self, method: u32) -> Result<(), String> {
        let ordered =
            |lower: f64, upper: f64| lower.is_finite() && upper.is_finite() && lower <= upper;
        let common = self.semi_major_metres.is_finite()
            && self.semi_major_metres > 0.0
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
            && ordered(
                self.inverse_easting_min_metres,
                self.inverse_easting_max_metres,
            )
            && ordered(
                self.inverse_northing_min_metres,
                self.inverse_northing_max_metres,
            )
            && self.inverse_semi_major.is_finite()
            && self.inverse_semi_major > 0.0
            && self.inverse_scale_factor.is_finite()
            && self.inverse_scale_factor > 0.0;
        let method_specific = match method {
            layout::method::WEB_MERCATOR => true,
            layout::method::MERCATOR => {
                self.eccentricity.is_finite()
                    && (0.0..1.0).contains(&self.eccentricity)
                    && self.scale_factor.is_finite()
                    && self.scale_factor > 0.0
            }
            layout::method::EQUIDISTANT_CYLINDRICAL => {
                self.eccentricity.is_finite()
                    && (0.0..1.0).contains(&self.eccentricity)
                    && self.scale_factor.is_finite()
                    && self.scale_factor > 0.0
                    && self.cosine_standard_parallel.is_finite()
                    && self.cosine_standard_parallel > 0.0
            }
            _ => false,
        };
        if common && method_specific {
            Ok(())
        } else {
            Err("invalid cylindrical Rust SIMT parameters".into())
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
    const PI_OUTER: f64 = 3.141_592_653_589_793_6;
    const HALF_PI: f64 = 0.5 * PI;
    const TWO_PI: f64 = 2.0 * PI;
    const DEGREES_TO_RADIANS: f64 = PI / 180.0;
    const RADIANS_TO_DEGREES: f64 = 180.0 / PI;
    const MERIDIONAL: [f64; 8] = [
        f64::from_bits(0x3fef_f245_cc92_0f5c),
        f64::from_bits(0xbf64_9983_69e5_ea7e),
        f64::from_bits(0x3ec6_2372_c42e_2cf8),
        f64::from_bits(0xbe2d_9bad_35e2_cd6b),
        f64::from_bits(0x3d95_7a79_02f8_5128),
        f64::from_bits(0xbd00_4014_da27_9037),
        f64::from_bits(0x3c69_3885_1f74_7f8e),
        f64::from_bits(0xbbd3_7cfd_f126_30f3),
    ];
    const GAUSSIAN_TO_GEODETIC: [f64; 6] = [
        f64::from_bits(0x3f6b_7f32_d931_4907),
        f64::from_bits(0x3edb_907e_bfe1_e078),
        f64::from_bits(0x3e52_f29b_4bf3_d65e),
        f64::from_bits(0x3dcd_9e96_dff3_9f0d),
        f64::from_bits(0x3d48_d381_b836_e954),
        f64::from_bits(0x3cc5_d1be_03c1_ebff),
    ];

    #[device]
    fn cylindrical_fma(left: f64, right: f64, addend: f64) -> f64 {
        unsafe { __nv_fma(left, right, addend) }
    }

    #[device]
    fn cylindrical_sincos(value: f64) -> (f64, f64) {
        let mut sin = 0.0;
        let mut cos = 0.0;
        unsafe { __nv_sincos(value, &raw mut sin, &raw mut cos) };
        (sin, cos)
    }

    #[device]
    fn cylindrical_geographic_domain(
        longitude: f64,
        latitude: f64,
        p: CylindricalParameters,
    ) -> bool {
        longitude.is_finite()
            && latitude.is_finite()
            && longitude >= p.forward_longitude_min_degrees
            && longitude <= p.forward_longitude_max_degrees
            && latitude >= p.forward_latitude_min_degrees
            && latitude <= p.forward_latitude_max_degrees
    }

    #[device]
    fn cylindrical_projected_domain(x: f64, y: f64, p: CylindricalParameters) -> bool {
        x.is_finite()
            && y.is_finite()
            && x >= p.inverse_easting_min_metres
            && x <= p.inverse_easting_max_metres
            && y >= p.inverse_northing_min_metres
            && y <= p.inverse_northing_max_metres
    }

    #[device]
    fn cylindrical_normalized_delta_longitude(longitude: f64, central_meridian: f64) -> f64 {
        crate::normalized_delta_longitude(longitude, central_meridian)
    }

    #[device]
    fn cylindrical_represented_longitude(lambda: f64, p: CylindricalParameters) -> f64 {
        let unwrapped = lambda + p.central_meridian_radians;
        if p.central_meridian_radians == 0.0
            && p.forward_longitude_min_degrees == -540.0
            && p.forward_longitude_max_degrees == 540.0
            && (-PI_OUTER..=PI_OUTER).contains(&unwrapped)
        {
            return unwrapped * RADIANS_TO_DEGREES;
        }
        if p.forward_longitude_min_degrees == -180.0 && p.forward_longitude_max_degrees == 180.0 {
            let mut longitude = unwrapped * RADIANS_TO_DEGREES;
            if longitude > 180.0 {
                longitude -= 360.0;
            } else if longitude < -180.0 {
                longitude += 360.0;
            }
            return longitude;
        }

        let mut wrapped = unwrapped;
        wrapped -= TWO_PI * crate::round_ties_even(wrapped / TWO_PI);
        let mut longitude = wrapped * RADIANS_TO_DEGREES;
        if (unwrapped.abs() - PI).abs() <= 4.0 * f64::EPSILON {
            longitude = libm::copysign(180.0, unwrapped);
        }
        let midpoint = p.forward_longitude_min_degrees
            + 0.5 * (p.forward_longitude_max_degrees - p.forward_longitude_min_degrees);
        longitude += 360.0 * crate::round_ties_even((midpoint - longitude) / 360.0);
        longitude
    }

    #[device]
    fn cylindrical_snap_boundary(value: f64, lower: f64, upper: f64, ulps: f64) -> f64 {
        if value >= lower && value <= upper {
            return value;
        }
        let scale = 1.0f64.max(lower.abs().max(upper.abs()));
        let tolerance = ulps * f64::EPSILON * scale;
        if value < lower && lower - value <= tolerance {
            lower
        } else if value > upper && value - upper <= tolerance {
            upper
        } else {
            value
        }
    }

    #[device]
    fn cylindrical_inverse_isometric_latitude(psi: f64) -> f64 {
        2.0 * psi.exp().atan() - HALF_PI
    }

    #[device]
    fn cylindrical_mercator_isometric_latitude(phi: f64, eccentricity: f64) -> f64 {
        let spherical = phi.tan().asinh();
        if eccentricity == 0.0 {
            spherical
        } else {
            spherical - eccentricity * (eccentricity * phi.sin()).atanh()
        }
    }

    #[device]
    fn cylindrical_web_isometric_latitude(phi: f64) -> f64 {
        if phi == 0.0 {
            return phi;
        }
        let magnitude = (0.25 * PI + 0.5 * phi.abs()).tan().ln();
        libm::copysign(magnitude, phi)
    }

    #[device]
    fn cylindrical_wgs84_geodetic_from_conformal(chi: f64) -> f64 {
        let (sin_two_chi, cos_two_chi) = cylindrical_sincos(2.0 * chi);
        let recurrence = 2.0 * cos_two_chi;
        let mut previous_2 = 0.0;
        let mut previous_1 = GAUSSIAN_TO_GEODETIC[5];
        let mut index = 5;
        while index > 0 {
            index -= 1;
            let current = cylindrical_fma(
                recurrence,
                previous_1,
                GAUSSIAN_TO_GEODETIC[index] - previous_2,
            );
            previous_2 = previous_1;
            previous_1 = current;
        }
        cylindrical_fma(previous_1, sin_two_chi, chi)
    }

    #[device]
    fn cylindrical_meridional_arc(phi: f64) -> (f64, f64) {
        let (sin_two, cos_two) = cylindrical_sincos(2.0 * phi);
        let mut arc = MERIDIONAL[0] * phi;
        let mut derivative = MERIDIONAL[0];
        let mut previous_sin = 0.0;
        let mut current_sin = sin_two;
        let mut previous_cos = 1.0;
        let mut current_cos = cos_two;
        let recurrence = 2.0 * cos_two;
        let mut harmonic = 1;
        while harmonic <= 7 {
            let coefficient = MERIDIONAL[harmonic];
            arc = cylindrical_fma(coefficient, current_sin, arc);
            derivative =
                cylindrical_fma((2 * harmonic) as f64 * coefficient, current_cos, derivative);
            let next_sin = cylindrical_fma(recurrence, current_sin, -previous_sin);
            let next_cos = cylindrical_fma(recurrence, current_cos, -previous_cos);
            previous_sin = current_sin;
            current_sin = next_sin;
            previous_cos = current_cos;
            current_cos = next_cos;
            harmonic += 1;
        }
        (arc, derivative)
    }

    #[device]
    fn cylindrical_inverse_meridional_arc(target: f64) -> (f64, bool) {
        let mut lower = -HALF_PI;
        let mut upper = HALF_PI;
        let mut phi = (target / MERIDIONAL[0]).max(lower).min(upper);
        let tolerance = 2.0 * f64::EPSILON * (1.0 + target.abs());
        let mut iteration = 0;
        while iteration < 8 {
            let (arc, derivative) = cylindrical_meridional_arc(phi);
            let residual = arc - target;
            if !residual.is_finite() || !derivative.is_finite() || derivative <= 0.0 {
                return (phi, false);
            }
            if residual.abs() <= tolerance {
                return (phi, true);
            }
            if residual < 0.0 {
                lower = phi;
            } else {
                upper = phi;
            }
            let candidate = phi - residual / derivative;
            phi = if candidate.is_finite() && candidate > lower && candidate < upper {
                candidate
            } else {
                lower + 0.5 * (upper - lower)
            };
            iteration += 1;
        }
        let residual = cylindrical_meridional_arc(phi).0 - target;
        (
            phi,
            phi.is_finite() && residual.is_finite() && residual.abs() <= tolerance,
        )
    }

    #[device]
    fn cylindrical_forward_row(
        longitude: f64,
        latitude: f64,
        method: u32,
        p: CylindricalParameters,
    ) -> (f64, f64, u8) {
        if !cylindrical_geographic_domain(longitude, latitude, p) {
            return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
        }
        let lambda = cylindrical_normalized_delta_longitude(longitude, p.central_meridian_radians);
        let phi = latitude * DEGREES_TO_RADIANS;
        let (mut x, mut y) = if method == layout::method::WEB_MERCATOR {
            (
                cylindrical_fma(p.semi_major_metres, lambda, p.false_easting_metres),
                cylindrical_fma(
                    p.semi_major_metres,
                    cylindrical_web_isometric_latitude(phi),
                    p.false_northing_metres,
                ),
            )
        } else if method == layout::method::MERCATOR {
            let scale = p.semi_major_metres * p.scale_factor;
            (
                cylindrical_fma(scale, lambda, p.false_easting_metres),
                cylindrical_fma(
                    scale,
                    cylindrical_mercator_isometric_latitude(phi, p.eccentricity),
                    p.false_northing_metres,
                ),
            )
        } else {
            let scale = p.semi_major_metres * p.scale_factor;
            (
                cylindrical_fma(scale, lambda, p.false_easting_metres),
                cylindrical_fma(
                    p.semi_major_metres,
                    cylindrical_meridional_arc(phi).0,
                    p.false_northing_metres,
                ),
            )
        };
        if method == layout::method::EQUIDISTANT_CYLINDRICAL {
            x = cylindrical_snap_boundary(
                x,
                p.inverse_easting_min_metres,
                p.inverse_easting_max_metres,
                8.0,
            );
            y = cylindrical_snap_boundary(
                y,
                p.inverse_northing_min_metres,
                p.inverse_northing_max_metres,
                8.0,
            );
        }
        if x.is_finite() && y.is_finite() {
            (x, y, ROW_OK)
        } else {
            (f64::NAN, f64::NAN, ROW_NUMERICAL_FAILURE)
        }
    }

    #[device]
    fn cylindrical_inverse_row(
        x: f64,
        y: f64,
        method: u32,
        p: CylindricalParameters,
    ) -> (f64, f64, u8) {
        if !cylindrical_projected_domain(x, y, p) {
            return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
        }
        let normalized_x = (x - p.false_easting_metres) * p.inverse_semi_major;
        let normalized_y = (y - p.false_northing_metres) * p.inverse_semi_major;
        let (lambda, phi, solved) = if method == layout::method::WEB_MERCATOR {
            (
                normalized_x,
                cylindrical_inverse_isometric_latitude(normalized_y),
                true,
            )
        } else if method == layout::method::MERCATOR {
            let chi = cylindrical_inverse_isometric_latitude(normalized_y * p.inverse_scale_factor);
            (
                normalized_x * p.inverse_scale_factor,
                if p.eccentricity == 0.0 {
                    chi
                } else {
                    cylindrical_wgs84_geodetic_from_conformal(chi)
                },
                true,
            )
        } else {
            let solved = cylindrical_inverse_meridional_arc(normalized_y);
            (normalized_x * p.inverse_scale_factor, solved.0, solved.1)
        };
        if !solved {
            return (f64::NAN, f64::NAN, ROW_NUMERICAL_FAILURE);
        }
        let longitude = cylindrical_snap_boundary(
            cylindrical_represented_longitude(lambda, p),
            p.forward_longitude_min_degrees,
            p.forward_longitude_max_degrees,
            64.0,
        );
        let latitude = cylindrical_snap_boundary(
            phi * RADIANS_TO_DEGREES,
            p.forward_latitude_min_degrees,
            p.forward_latitude_max_degrees,
            64.0,
        );
        if !longitude.is_finite() || !latitude.is_finite() {
            return (f64::NAN, f64::NAN, ROW_NUMERICAL_FAILURE);
        }
        if !cylindrical_geographic_domain(longitude, latitude, p) {
            return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
        }
        (longitude, latitude, ROW_OK)
    }

    #[allow(clippy::too_many_arguments)]
    #[kernel]
    pub fn cylindrical_transform(
        input_x: &[f64],
        input_y: &[f64],
        mut output_x: DisjointSlice<f64>,
        mut output_y: DisjointSlice<f64>,
        mut status: DisjointSlice<u8>,
        method: u32,
        direction: u32,
        parameters: CylindricalParameters,
    ) {
        let index = thread::index_1d();
        let row = index.get();
        if row >= input_x.len() {
            return;
        }
        let first = input_x[row];
        let second = input_y[row];
        let result = if !first.is_finite() || !second.is_finite() {
            (f64::NAN, f64::NAN, ROW_INVALID_INPUT)
        } else if direction == FORWARD {
            cylindrical_forward_row(first, second, method, parameters)
        } else {
            cylindrical_inverse_row(first, second, method, parameters)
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

    const CUSTOM_EQC: &str = "+proj=eqc +lat_ts=30 +lat_0=0 +lon_0=15 +x_0=200000 +y_0=-100000 +datum=WGS84 +units=m +type=crs";

    #[test]
    fn canonical_plans_unpack_into_typed_cylindrical_parameters() {
        for (source, target, method) in [
            ("EPSG:4326", "EPSG:3857", layout::method::WEB_MERCATOR),
            ("EPSG:4326", "EPSG:3395", layout::method::MERCATOR),
            ("EPSG:4326", "EPSG:3994", layout::method::MERCATOR),
            (
                "EPSG:4326",
                "EPSG:4087",
                layout::method::EQUIDISTANT_CYLINDRICAL,
            ),
            (
                "EPSG:4326",
                CUSTOM_EQC,
                layout::method::EQUIDISTANT_CYLINDRICAL,
            ),
        ] {
            for (from, to, direction) in [(source, target, FORWARD), (target, source, INVERSE)] {
                let plan = cugeo_proj::Plan::from_crs(from, to, None).unwrap();
                let stages = plan.experimental_cuda_stages().unwrap();
                assert_eq!(stages.len(), 1);
                let cylindrical = CylindricalPlan::from_wire(&stages[0]).unwrap();
                assert_eq!(cylindrical.method, method);
                assert_eq!(cylindrical.direction, direction);
                assert!(cylindrical.parameters.semi_major_metres > 6_000_000.0);
            }
        }
    }
}
