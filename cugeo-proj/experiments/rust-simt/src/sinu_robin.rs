// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Sinusoidal and Robinson follow cugeo-proj's prepared CUDA artifact. Robinson's
// tables preserve PROJ's binary32 coefficient representation.

use crate::cuda_argument_layouts::{self as layout, slot};
use crate::{__nv_fma, __nv_rsqrt, __nv_sincos};
use cuda_device::{DisjointSlice, cuda_module, device, kernel, thread};

const FORWARD: u32 = 1;
const INVERSE: u32 = 2;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct SinuRobinParameters {
    semi_major_metres: f64,
    inverse_semi_major: f64,
    eccentricity_squared: f64,
    meridional_coefficients: [f64; 8],
    meridional_pole: f64,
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
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct SinuRobinPlan {
    pub(crate) method: u32,
    pub(crate) direction: u32,
    pub(crate) parameters: SinuRobinParameters,
}

impl SinuRobinPlan {
    pub(crate) fn from_wire(wire: &cugeo_proj::experimental::CudaPlanWire) -> Result<Self, String> {
        if wire.argument_layout_version != layout::ARGUMENT_LAYOUT_VERSION
            || wire.variant != 0
            || !matches!(wire.direction, FORWARD | INVERSE)
            || !matches!(
                wire.method,
                layout::method::SINUSOIDAL | layout::method::ROBINSON
            )
        {
            return Err("unsupported Sinusoidal or Robinson CUDA plan".into());
        }
        let values = &wire.parameters;
        let parameters = if wire.method == layout::method::SINUSOIDAL {
            SinuRobinParameters {
                semi_major_metres: values[slot::sinusoidal::SEMI_MAJOR_METRES],
                inverse_semi_major: 1.0 / values[slot::sinusoidal::SEMI_MAJOR_METRES],
                eccentricity_squared: values[slot::sinusoidal::ECCENTRICITY_SQUARED],
                meridional_coefficients: [
                    values[slot::sinusoidal::MERIDIONAL_COEFFICIENT_0],
                    values[slot::sinusoidal::MERIDIONAL_COEFFICIENT_1],
                    values[slot::sinusoidal::MERIDIONAL_COEFFICIENT_2],
                    values[slot::sinusoidal::MERIDIONAL_COEFFICIENT_3],
                    values[slot::sinusoidal::MERIDIONAL_COEFFICIENT_4],
                    values[slot::sinusoidal::MERIDIONAL_COEFFICIENT_5],
                    values[slot::sinusoidal::MERIDIONAL_COEFFICIENT_6],
                    values[slot::sinusoidal::MERIDIONAL_COEFFICIENT_7],
                ],
                meridional_pole: values[slot::sinusoidal::NORMALIZED_MERIDIONAL_POLE],
                central_meridian_radians: values[slot::sinusoidal::CENTRAL_MERIDIAN_RADIANS],
                false_easting_metres: values[slot::sinusoidal::FALSE_EASTING_METRES],
                false_northing_metres: values[slot::sinusoidal::FALSE_NORTHING_METRES],
                forward_longitude_min_degrees: values
                    [slot::sinusoidal::FORWARD_LONGITUDE_MIN_DEGREES],
                forward_longitude_max_degrees: values
                    [slot::sinusoidal::FORWARD_LONGITUDE_MAX_DEGREES],
                forward_latitude_min_degrees: values
                    [slot::sinusoidal::FORWARD_LATITUDE_MIN_DEGREES],
                forward_latitude_max_degrees: values
                    [slot::sinusoidal::FORWARD_LATITUDE_MAX_DEGREES],
                inverse_x_min_metres: values[slot::sinusoidal::INVERSE_X_MIN_METRES],
                inverse_x_max_metres: values[slot::sinusoidal::INVERSE_X_MAX_METRES],
                inverse_y_min_metres: values[slot::sinusoidal::INVERSE_Y_MIN_METRES],
                inverse_y_max_metres: values[slot::sinusoidal::INVERSE_Y_MAX_METRES],
            }
        } else {
            let radius = values[slot::robinson::RADIUS_METRES];
            SinuRobinParameters {
                semi_major_metres: radius,
                inverse_semi_major: 1.0 / radius,
                eccentricity_squared: 0.0,
                meridional_coefficients: [0.0; 8],
                meridional_pole: 0.0,
                central_meridian_radians: values[slot::robinson::CENTRAL_MERIDIAN_RADIANS],
                false_easting_metres: values[slot::robinson::FALSE_EASTING_METRES],
                false_northing_metres: values[slot::robinson::FALSE_NORTHING_METRES],
                forward_longitude_min_degrees: values
                    [slot::robinson::FORWARD_LONGITUDE_MIN_DEGREES],
                forward_longitude_max_degrees: values
                    [slot::robinson::FORWARD_LONGITUDE_MAX_DEGREES],
                forward_latitude_min_degrees: values[slot::robinson::FORWARD_LATITUDE_MIN_DEGREES],
                forward_latitude_max_degrees: values[slot::robinson::FORWARD_LATITUDE_MAX_DEGREES],
                inverse_x_min_metres: values[slot::robinson::INVERSE_X_MIN_METRES],
                inverse_x_max_metres: values[slot::robinson::INVERSE_X_MAX_METRES],
                inverse_y_min_metres: values[slot::robinson::INVERSE_Y_MIN_METRES],
                inverse_y_max_metres: values[slot::robinson::INVERSE_Y_MAX_METRES],
            }
        };
        parameters.validate(wire.method)?;
        Ok(Self {
            method: wire.method,
            direction: wire.direction,
            parameters,
        })
    }
}

impl SinuRobinParameters {
    fn validate(self, method: u32) -> Result<(), String> {
        let ordered =
            |lower: f64, upper: f64| lower.is_finite() && upper.is_finite() && lower <= upper;
        let common = self.semi_major_metres.is_finite()
            && self.semi_major_metres > 0.0
            && self.inverse_semi_major.is_finite()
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
        let specific = method == layout::method::ROBINSON
            || (self.eccentricity_squared.is_finite()
                && (0.0..=0.012).contains(&self.eccentricity_squared)
                && self.meridional_pole.is_finite()
                && self.meridional_pole > 0.0
                && self
                    .meridional_coefficients
                    .iter()
                    .all(|value| value.is_finite()));
        if common && specific {
            Ok(())
        } else {
            Err("invalid Sinusoidal or Robinson Rust SIMT parameters".into())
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
    const ROBINSON_FX: f64 = 0.8487;
    const ROBINSON_FY: f64 = 1.3523;
    const ROBINSON_INTERVAL_SCALE: f64 = 180.0 / (5.0 * PI);

    const ROBINSON_X: [[u32; 4]; 19] = [
        [0x3f800000, 0x23ccbfe8, 0xb8960deb, 0x3650ba8c],
        [0x3f7fa440, 0xb9fcd58f, 0xb7d0d9e6, 0xb5b2a160],
        [0x3f7ed289, 0xba59d97b, 0xb83c2898, 0xb5846eca],
        [0x3f7d70a4, 0xbab16c9f, 0xb87a3c83, 0x3676ce68],
        [0x3f7b7176, 0xbadb7836, 0xb696d7cb, 0xb6c011bb],
        [0x3f791687, 0xbb0cd0de, 0xb8bd7e19, 0x32a0f0e6],
        [0x3f75c28f, 0xbb47f0c5, 0xb8bce73d, 0x35dd590d],
        [0x3f7154ca, 0xbb7addd7, 0xb8890665, 0xb62f843b],
        [0x3f6bedfa, 0xbb994561, 0xb8db4c97, 0x36a17a75],
        [0x3f656d5d, 0xbbafb5a5, 0xb807d317, 0xb6b65874],
        [0x3f5e2eb2, 0xbbc7ad13, 0xb8eedc86, 0x365f2051],
        [0x3f55c28f, 0xbbe4d3bf, 0xb8864552, 0x357af9e5],
        [0x3f4c710d, 0xbbf78258, 0xb851b80f, 0x357b12fa],
        [0x3f427bb3, 0xbc02cc23, 0xb816df91, 0xb618c1d9],
        [0x3f37f62b, 0xbc0b7cec, 0xb8930aa6, 0xb710cadb],
        [0x3f2c56d6, 0xbc21949b, 0xb9514365, 0x37a10a1a],
        [0x3f1f0d84, 0xbc2ab042, 0x38b95f41, 0x36d16593],
        [0x3f127bb3, 0xbc14899a, 0x393ed741, 0x36d16593],
        [0x3f083e42, 0xbbde19bc, 0x39907f7b, 0x36d16593],
    ];
    const ROBINSON_Y: [[u32; 4]; 19] = [
        [0xa2bfffff, 0x3c4b295f, 0x21b33356, 0xaeb9e142],
        [0x3d7df3b6, 0x3c4b295f, 0xb0ae4352, 0x2fe85993],
        [0x3dfdf3b6, 0x3c4b295f, 0x31ae433c, 0xb0dcbb82],
        [0x3e3e76c9, 0x3c4b28f3, 0xb2a35f01, 0x31ce35ee],
        [0x3e7df3b6, 0x3c4b2a35, 0x33987acf, 0xb2c06a1f],
        [0x3e9eb852, 0x3c4b2604, 0xb48e44e9, 0x33b386d1],
        [0x3ebe76c9, 0x3c4b3588, 0x3584bd32, 0xb4a78021],
        [0x3ede353f, 0x3c4afc7e, 0xb677b1b2, 0xb4e9df4b],
        [0x3efdd97f, 0x3c49d8fd, 0xb72b8ce6, 0xb4b98052],
        [0x3f0e9e1b, 0x3c47bf47, 0xb78140a5, 0xb51c4e87],
        [0x3f1e1b09, 0x3c4481a5, 0xb7ca8569, 0xb50d0432],
        [0x3f2d4952, 0x3c3fe7e2, 0xb8064faf, 0xb50a9f15],
        [0x3f3c0ebf, 0x3c3a068c, 0xb826ccff, 0xb5237dbc],
        [0x3f4a511a, 0x3c32c2cb, 0xb84d1e7c, 0xb58c940c],
        [0x3f57ef9e, 0x3c29761b, 0xb88781ea, 0xb0c0edb6],
        [0x3f64c2f8, 0x3c1edf94, 0xb8878d30, 0xb70f6516],
        [0x3f707c85, 0x3c09c7e0, 0xb94a355d, 0xb68d48c7],
        [0x3f79e1b1, 0x3bca0609, 0xb98637bd, 0xb68d48c7],
        [0x3f800000, 0x3b579426, 0xb9a754cc, 0xb68d48c7],
    ];

    #[device]
    fn sr_fma(a: f64, b: f64, c: f64) -> f64 {
        unsafe { __nv_fma(a, b, c) }
    }
    #[device]
    fn sr_sincos(value: f64) -> (f64, f64) {
        let mut sin = 0.0;
        let mut cos = 0.0;
        unsafe { __nv_sincos(value, &raw mut sin, &raw mut cos) };
        (sin, cos)
    }
    #[device]
    fn sr_domain(lon: f64, lat: f64, p: SinuRobinParameters) -> bool {
        lon >= p.forward_longitude_min_degrees
            && lon <= p.forward_longitude_max_degrees
            && lat >= p.forward_latitude_min_degrees
            && lat <= p.forward_latitude_max_degrees
    }
    #[device]
    fn sr_projected(x: f64, y: f64, p: SinuRobinParameters) -> bool {
        x >= p.inverse_x_min_metres
            && x <= p.inverse_x_max_metres
            && y >= p.inverse_y_min_metres
            && y <= p.inverse_y_max_metres
    }
    #[device]
    fn sr_delta(lon: f64, origin: f64) -> f64 {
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
    fn sr_longitude(lambda: f64, p: SinuRobinParameters) -> f64 {
        let unwrapped = lambda + p.central_meridian_radians;
        let mut wrapped = unwrapped;
        if !(-PI..=PI).contains(&wrapped) {
            wrapped -= TWO_PI * crate::round_ties_even(wrapped / TWO_PI);
        }
        let mut lon = wrapped * RADIANS_TO_DEGREES;
        if (unwrapped.abs() - PI).abs() <= 4.0 * f64::EPSILON {
            lon = libm::copysign(180.0, unwrapped);
        }
        let midpoint = p.forward_longitude_min_degrees
            + 0.5 * (p.forward_longitude_max_degrees - p.forward_longitude_min_degrees);
        if lon < p.forward_longitude_min_degrees || lon > p.forward_longitude_max_degrees {
            lon += 360.0 * crate::round_ties_even((midpoint - lon) / 360.0);
        }
        lon
    }
    #[device]
    fn sr_snap(value: f64, lower: f64, upper: f64) -> f64 {
        if value >= lower && value <= upper {
            return value;
        }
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
    fn sr_meridional(phi: f64, p: SinuRobinParameters) -> (f64, f64) {
        let (sin_two, cos_two) = sr_sincos(2.0 * phi);
        let mut arc = p.meridional_coefficients[0] * phi;
        let mut derivative = p.meridional_coefficients[0];
        let mut previous_sin = 0.0;
        let mut current_sin = sin_two;
        let mut previous_cos = 1.0;
        let mut current_cos = cos_two;
        let recurrence = 2.0 * cos_two;
        let mut harmonic = 1;
        while harmonic <= 7 {
            let coefficient = p.meridional_coefficients[harmonic];
            arc = sr_fma(coefficient, current_sin, arc);
            derivative = sr_fma((2 * harmonic) as f64 * coefficient, current_cos, derivative);
            let next_sin = sr_fma(recurrence, current_sin, -previous_sin);
            let next_cos = sr_fma(recurrence, current_cos, -previous_cos);
            previous_sin = current_sin;
            current_sin = next_sin;
            previous_cos = current_cos;
            current_cos = next_cos;
            harmonic += 1;
        }
        (arc, derivative)
    }
    #[device]
    fn sr_inverse_meridional(target: f64, p: SinuRobinParameters) -> (f64, bool) {
        let mut lower = -HALF_PI;
        let mut upper = HALF_PI;
        let mut phi = (target / p.meridional_coefficients[0])
            .max(lower)
            .min(upper);
        let tolerance = 2.0 * f64::EPSILON * (1.0 + target.abs());
        let mut iteration = 0;
        while iteration < 8 {
            let evaluated = sr_meridional(phi, p);
            let residual = evaluated.0 - target;
            if !residual.is_finite() || !evaluated.1.is_finite() || evaluated.1 <= 0.0 {
                return (phi, false);
            }
            if residual.abs() <= tolerance {
                break;
            }
            if residual < 0.0 {
                lower = phi;
            } else {
                upper = phi;
            }
            let candidate = phi - residual / evaluated.1;
            phi = if candidate.is_finite() && candidate > lower && candidate < upper {
                candidate
            } else {
                lower + 0.5 * (upper - lower)
            };
            iteration += 1;
        }
        let residual = sr_meridional(phi, p).0 - target;
        (
            phi,
            phi.is_finite() && residual.is_finite() && residual.abs() <= tolerance,
        )
    }
    #[device]
    fn sr_sinu_forward(lon: f64, lat: f64, p: SinuRobinParameters) -> (f64, f64, u8) {
        if !sr_domain(lon, lat, p) {
            return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
        }
        let lambda = sr_delta(lon, p.central_meridian_radians);
        let phi = lat * DEGREES_TO_RADIANS;
        let (sin_phi, cos_phi) = sr_sincos(phi);
        let (x_scale, normalized_y) = if p.eccentricity_squared == 0.0 {
            (cos_phi, phi)
        } else {
            let one_minus = sr_fma(-p.eccentricity_squared, sin_phi * sin_phi, 1.0);
            if one_minus <= 0.0 || !one_minus.is_finite() {
                return (f64::NAN, f64::NAN, ROW_NUMERICAL_FAILURE);
            }
            (
                cos_phi * unsafe { __nv_rsqrt(one_minus) },
                sr_meridional(phi, p).0,
            )
        };
        let x = sr_fma(
            p.semi_major_metres,
            lambda * x_scale,
            p.false_easting_metres,
        );
        let y = sr_fma(p.semi_major_metres, normalized_y, p.false_northing_metres);
        if x.is_finite() && y.is_finite() {
            (x, y, ROW_OK)
        } else {
            (f64::NAN, f64::NAN, ROW_NUMERICAL_FAILURE)
        }
    }
    #[device]
    fn sr_sinu_inverse(x: f64, y: f64, p: SinuRobinParameters) -> (f64, f64, u8) {
        if !sr_projected(x, y, p) {
            return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
        }
        let normalized_x = (x - p.false_easting_metres) * p.inverse_semi_major;
        let mut normalized_y = (y - p.false_northing_metres) * p.inverse_semi_major;
        let pole = if p.eccentricity_squared == 0.0 {
            HALF_PI
        } else {
            p.meridional_pole
        };
        let tolerance = 64.0 * f64::EPSILON * (1.0 + pole);
        if normalized_y.abs() > pole + tolerance {
            return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
        }
        if normalized_y.abs() > pole {
            normalized_y = libm::copysign(pole, normalized_y);
        }
        let solved = if p.eccentricity_squared == 0.0 {
            (normalized_y, true)
        } else {
            sr_inverse_meridional(normalized_y, p)
        };
        if !solved.1 {
            return (f64::NAN, f64::NAN, ROW_NUMERICAL_FAILURE);
        }
        let phi = solved.0;
        let denominator = if p.eccentricity_squared == 0.0 {
            phi.cos()
        } else {
            let (sin_phi, cos_phi) = sr_sincos(phi);
            let one_minus = sr_fma(-p.eccentricity_squared, sin_phi * sin_phi, 1.0);
            cos_phi * unsafe { __nv_rsqrt(one_minus) }
        };
        let lambda = if normalized_y.abs() == pole {
            if normalized_x.abs() > 128.0 * f64::EPSILON {
                return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
            }
            0.0
        } else {
            let mut value = normalized_x / denominator;
            let tolerance = 64.0 * f64::EPSILON * PI;
            if !value.is_finite() {
                return (f64::NAN, f64::NAN, ROW_NUMERICAL_FAILURE);
            }
            if value.abs() > PI + tolerance {
                return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
            }
            if value.abs() > PI {
                value = libm::copysign(PI, value);
            }
            value
        };
        sr_finish(lambda, phi * RADIANS_TO_DEGREES, p)
    }
    #[device]
    fn sr_polynomial(table: &[[u32; 4]; 19], row: usize) -> [f64; 4] {
        [
            f32::from_bits(table[row][0]) as f64,
            f32::from_bits(table[row][1]) as f64,
            f32::from_bits(table[row][2]) as f64,
            f32::from_bits(table[row][3]) as f64,
        ]
    }
    #[device]
    fn sr_poly_value(c: [f64; 4], z: f64) -> f64 {
        sr_fma(z, sr_fma(z, sr_fma(z, c[3], c[2]), c[1]), c[0])
    }
    #[device]
    fn sr_poly_derivative(c: [f64; 4], z: f64) -> f64 {
        sr_fma(z, sr_fma(3.0 * c[3], z, 2.0 * c[2]), c[1])
    }
    #[device]
    fn sr_robin_forward(lon: f64, lat: f64, p: SinuRobinParameters) -> (f64, f64, u8) {
        if !sr_domain(lon, lat, p) {
            return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
        }
        let lambda = sr_delta(lon, p.central_meridian_radians);
        let phi = lat * DEGREES_TO_RADIANS;
        let abs_phi = phi.abs();
        let mut interval = libm::floor(abs_phi * ROBINSON_INTERVAL_SCALE + 1.0e-15) as usize;
        if interval > 18 {
            interval = 18;
        }
        let z = abs_phi * RADIANS_TO_DEGREES - 5.0 * interval as f64;
        let x_scale = sr_poly_value(sr_polynomial(&ROBINSON_X, interval), z);
        let mut y_scale = sr_poly_value(sr_polynomial(&ROBINSON_Y, interval), z);
        if phi < 0.0 {
            y_scale = -y_scale;
        }
        let x = sr_fma(
            p.semi_major_metres * ROBINSON_FX,
            x_scale * lambda,
            p.false_easting_metres,
        );
        let y = sr_fma(
            p.semi_major_metres * ROBINSON_FY,
            y_scale,
            p.false_northing_metres,
        );
        if x.is_finite() && y.is_finite() {
            (x, y, ROW_OK)
        } else {
            (f64::NAN, f64::NAN, ROW_NUMERICAL_FAILURE)
        }
    }
    #[device]
    fn sr_inverse_robin_y(target: f64, p: SinuRobinParameters) -> (usize, f64, bool) {
        let mut interval = (target * 18.0) as usize;
        if interval > 17 {
            interval = 17;
        }
        while interval > 0 && target < sr_polynomial(&ROBINSON_Y, interval)[0] {
            interval -= 1;
        }
        while interval < 18 && target >= sr_polynomial(&ROBINSON_Y, interval + 1)[0] {
            interval += 1;
        }
        if interval == 18 {
            return (18, 0.0, true);
        }
        let curve = sr_polynomial(&ROBINSON_Y, interval);
        let next = sr_polynomial(&ROBINSON_Y, interval + 1)[0];
        let span = next - curve[0];
        if span <= 0.0 {
            return (interval, 0.0, false);
        }
        let mut lower = 0.0;
        let mut upper = if sr_poly_value(curve, 5.0) < target {
            5.01
        } else {
            5.0
        };
        let mut z = 5.0 * (target - curve[0]) / span;
        let tolerance = (32.0 * f64::EPSILON * (1.0 + target))
            .max(2.5e-7 / (p.semi_major_metres * ROBINSON_FY));
        let mut iteration = 0;
        while iteration < 8 {
            let residual = sr_poly_value(curve, z) - target;
            let derivative = sr_poly_derivative(curve, z);
            if !residual.is_finite() || !derivative.is_finite() {
                return (interval, z, false);
            }
            if residual.abs() <= tolerance {
                return (interval, z, true);
            }
            if residual < 0.0 {
                lower = z;
            } else {
                upper = z;
            }
            let candidate = z - residual / derivative;
            z = if derivative > 0.0
                && candidate.is_finite()
                && candidate > lower
                && candidate < upper
            {
                candidate
            } else {
                lower + 0.5 * (upper - lower)
            };
            iteration += 1;
        }
        let residual = sr_poly_value(curve, z) - target;
        (
            interval,
            z,
            residual.is_finite() && residual.abs() <= tolerance,
        )
    }
    #[device]
    fn sr_robin_inverse(x: f64, y: f64, p: SinuRobinParameters) -> (f64, f64, u8) {
        if !sr_projected(x, y, p) {
            return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
        }
        let normalized_x = (x - p.false_easting_metres) * p.inverse_semi_major;
        let mut normalized_y = (y - p.false_northing_metres) * p.inverse_semi_major / ROBINSON_FY;
        if normalized_y.abs() > 1.0 + 64.0 * f64::EPSILON {
            return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
        }
        if normalized_y.abs() > 1.0 {
            normalized_y = libm::copysign(1.0, normalized_y);
        }
        let target = normalized_y.abs();
        let (phi_degrees, x_scale) = if target == 1.0 {
            (90.0, sr_polynomial(&ROBINSON_X, 18)[0])
        } else {
            let solved = sr_inverse_robin_y(target, p);
            if !solved.2 {
                return (f64::NAN, f64::NAN, ROW_NUMERICAL_FAILURE);
            }
            (
                5.0 * solved.0 as f64 + solved.1,
                sr_poly_value(sr_polynomial(&ROBINSON_X, solved.0), solved.1),
            )
        };
        if x_scale <= 0.0 || !x_scale.is_finite() {
            return (f64::NAN, f64::NAN, ROW_NUMERICAL_FAILURE);
        }
        let mut lambda = (normalized_x / ROBINSON_FX) / x_scale;
        if !lambda.is_finite() {
            return (f64::NAN, f64::NAN, ROW_NUMERICAL_FAILURE);
        }
        if lambda.abs() > PI + 64.0 * f64::EPSILON * PI {
            return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
        }
        if lambda.abs() > PI {
            lambda = libm::copysign(PI, lambda);
        }
        sr_finish(
            lambda,
            if normalized_y < 0.0 {
                -phi_degrees
            } else {
                phi_degrees
            },
            p,
        )
    }
    #[device]
    fn sr_finish(lambda: f64, latitude_degrees: f64, p: SinuRobinParameters) -> (f64, f64, u8) {
        let lon = sr_snap(
            sr_longitude(lambda, p),
            p.forward_longitude_min_degrees,
            p.forward_longitude_max_degrees,
        );
        let lat = sr_snap(
            latitude_degrees,
            p.forward_latitude_min_degrees,
            p.forward_latitude_max_degrees,
        );
        if !lon.is_finite() || !lat.is_finite() {
            return (f64::NAN, f64::NAN, ROW_NUMERICAL_FAILURE);
        }
        if !sr_domain(lon, lat, p) {
            return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
        }
        (lon, lat, ROW_OK)
    }
    #[allow(clippy::too_many_arguments)]
    #[kernel]
    pub fn sinu_robin_transform(
        input_x: &[f64],
        input_y: &[f64],
        mut output_x: DisjointSlice<f64>,
        mut output_y: DisjointSlice<f64>,
        mut status: DisjointSlice<u8>,
        method: u32,
        direction: u32,
        parameters: SinuRobinParameters,
    ) {
        let row = thread::index_1d().get();
        if row >= input_x.len() {
            return;
        }
        let first = input_x[row];
        let second = input_y[row];
        let result = if !first.is_finite() || !second.is_finite() {
            (f64::NAN, f64::NAN, ROW_INVALID_INPUT)
        } else if method == layout::method::SINUSOIDAL {
            if direction == FORWARD {
                sr_sinu_forward(first, second, parameters)
            } else {
                sr_sinu_inverse(first, second, parameters)
            }
        } else if direction == FORWARD {
            sr_robin_forward(first, second, parameters)
        } else {
            sr_robin_inverse(first, second, parameters)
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
    fn canonical_plans_unpack_into_typed_parameters() {
        for (source, target, method) in [
            (
                "EPSG:4326",
                "+proj=sinu +lon_0=0 +x_0=0 +y_0=0 +datum=WGS84 +units=m +type=crs",
                layout::method::SINUSOIDAL,
            ),
            (
                SPHERE,
                "+proj=sinu +lon_0=0 +x_0=0 +y_0=0 +R=6371007.180918474 +units=m +type=crs",
                layout::method::SINUSOIDAL,
            ),
            (
                SPHERE,
                "+proj=robin +lon_0=0 +x_0=0 +y_0=0 +R=6371007.180918474 +units=m +type=crs",
                layout::method::ROBINSON,
            ),
        ] {
            for (from, to, direction) in [(source, target, FORWARD), (target, source, INVERSE)] {
                let plan = cugeo_proj::Plan::from_crs(from, to, None).unwrap();
                let stages = plan.experimental_cuda_stages().unwrap();
                assert_eq!(stages.len(), 1);
                let selected = SinuRobinPlan::from_wire(&stages[0]).unwrap();
                assert_eq!(selected.method, method);
                assert_eq!(selected.direction, direction);
            }
        }
    }
}
