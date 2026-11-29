// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Experimental fp64 Oblique Mercator, Krovak, and Geostationary Satellite
// View CUDA Oxide kernels. The canonical cugeo-proj plan owns preparation.

use crate::cuda_argument_layouts::{self as layout, slot};
use crate::{__nv_fma, __nv_sincos};
use cuda_device::{DisjointSlice, cuda_module, device, kernel, thread};

const FORWARD: u32 = 1;
const INVERSE: u32 = 2;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct OmercParameters {
    a: f64,
    e: f64,
    b: f64,
    normalized_a: f64,
    h: f64,
    sine_gamma_zero: f64,
    cosine_gamma_zero: f64,
    sine_gamma_c: f64,
    cosine_gamma_c: f64,
    u_offset: f64,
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
    log_h: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct KrovakParameters {
    a: f64,
    e: f64,
    b: f64,
    scale_factor: f64,
    cone_constant: f64,
    normalized_origin_radius: f64,
    tangent_half_p: f64,
    sine_alpha_c: f64,
    cosine_alpha_c: f64,
    central_meridian: f64,
    x_offset: f64,
    y_offset: f64,
    forward_lon_min: f64,
    forward_lon_max: f64,
    forward_lat_min: f64,
    forward_lat_max: f64,
    inverse_x_min: f64,
    inverse_x_max: f64,
    inverse_y_min: f64,
    inverse_y_max: f64,
    log_tangent_half_p: f64,
    log_origin_radius: f64,
    log_scale_factor: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct GeosParameters {
    a: f64,
    satellite_height: f64,
    satellite_distance: f64,
    equatorial_radius_squared: f64,
    polar_radius_squared: f64,
    central_meridian: f64,
    false_easting: f64,
    false_northing: f64,
    minimum_discriminant: f64,
    forward_lon_min: f64,
    forward_lon_max: f64,
    forward_lat_min: f64,
    forward_lat_max: f64,
    inverse_x_min: f64,
    inverse_x_max: f64,
    inverse_y_min: f64,
    inverse_y_max: f64,
    ellipsoid_ratio: f64,
    normalized_c: f64,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum SpecializedPlan {
    Omerc {
        direction: u32,
        variant: u32,
        parameters: OmercParameters,
    },
    Krovak {
        direction: u32,
        orientation: u32,
        parameters: KrovakParameters,
    },
    Geos {
        direction: u32,
        sweep: u32,
        parameters: GeosParameters,
    },
}

fn ordered(lower: f64, upper: f64) -> bool {
    lower.is_finite() && upper.is_finite() && lower <= upper
}

impl SpecializedPlan {
    pub(crate) fn from_wire(wire: &cugeo_proj::experimental::CudaPlanWire) -> Result<Self, String> {
        if wire.argument_layout_version != layout::ARGUMENT_LAYOUT_VERSION
            || !matches!(wire.direction, FORWARD | INVERSE)
        {
            return Err("unsupported specialized CUDA plan".into());
        }
        let v = &wire.parameters;
        if wire.method == layout::method::OBLIQUE_MERCATOR {
            let variant = v[slot::oblique_mercator::METHOD_VARIANT] as u32;
            if variant > layout::variant::oblique_mercator::VARIANT_B
                || v[slot::oblique_mercator::METHOD_VARIANT] != variant as f64
            {
                return Err("unsupported Oblique Mercator variant".into());
            }
            let p = OmercParameters {
                a: v[slot::oblique_mercator::SEMI_MAJOR_METRES],
                e: v[slot::oblique_mercator::ECCENTRICITY],
                b: v[slot::oblique_mercator::B],
                normalized_a: v[slot::oblique_mercator::NORMALIZED_A],
                h: v[slot::oblique_mercator::H],
                sine_gamma_zero: v[slot::oblique_mercator::SINE_GAMMA_ZERO],
                cosine_gamma_zero: v[slot::oblique_mercator::COSINE_GAMMA_ZERO],
                sine_gamma_c: v[slot::oblique_mercator::SINE_GAMMA_C],
                cosine_gamma_c: v[slot::oblique_mercator::COSINE_GAMMA_C],
                u_offset: v[slot::oblique_mercator::U_OFFSET],
                central_meridian: v[slot::oblique_mercator::ADJUSTED_CENTRAL_MERIDIAN_RADIANS],
                false_easting: v[slot::oblique_mercator::FALSE_EASTING_METRES],
                false_northing: v[slot::oblique_mercator::FALSE_NORTHING_METRES],
                forward_lon_min: v[slot::oblique_mercator::FORWARD_LONGITUDE_MIN_DEGREES],
                forward_lon_max: v[slot::oblique_mercator::FORWARD_LONGITUDE_MAX_DEGREES],
                forward_lat_min: v[slot::oblique_mercator::FORWARD_LATITUDE_MIN_DEGREES],
                forward_lat_max: v[slot::oblique_mercator::FORWARD_LATITUDE_MAX_DEGREES],
                inverse_x_min: v[slot::oblique_mercator::INVERSE_X_MIN_METRES],
                inverse_x_max: v[slot::oblique_mercator::INVERSE_X_MAX_METRES],
                inverse_y_min: v[slot::oblique_mercator::INVERSE_Y_MIN_METRES],
                inverse_y_max: v[slot::oblique_mercator::INVERSE_Y_MAX_METRES],
                log_h: v[slot::oblique_mercator::H].ln(),
            };
            if !p.valid() {
                return Err("invalid Oblique Mercator Rust SIMT parameters".into());
            }
            return Ok(Self::Omerc {
                direction: wire.direction,
                variant,
                parameters: p,
            });
        }
        if wire.method == layout::method::KROVAK {
            let orientation = v[slot::krovak::ORIENTATION] as u32;
            if orientation > layout::variant::krovak_orientation::NORTH_ORIENTED
                || v[slot::krovak::ORIENTATION] != orientation as f64
            {
                return Err("unsupported Krovak orientation".into());
            }
            let p = KrovakParameters {
                a: v[slot::krovak::SEMI_MAJOR_METRES],
                e: v[slot::krovak::ECCENTRICITY],
                b: v[slot::krovak::B],
                scale_factor: v[slot::krovak::SCALE_FACTOR],
                cone_constant: v[slot::krovak::CONE_CONSTANT],
                normalized_origin_radius: v[slot::krovak::NORMALIZED_ORIGIN_RADIUS],
                tangent_half_p: v[slot::krovak::TANGENT_HALF_P],
                sine_alpha_c: v[slot::krovak::SINE_ALPHA_C],
                cosine_alpha_c: v[slot::krovak::COSINE_ALPHA_C],
                central_meridian: v[slot::krovak::CENTRAL_MERIDIAN_RADIANS],
                x_offset: v[slot::krovak::X_OFFSET_METRES],
                y_offset: v[slot::krovak::Y_OFFSET_METRES],
                forward_lon_min: v[slot::krovak::FORWARD_LONGITUDE_MIN_DEGREES],
                forward_lon_max: v[slot::krovak::FORWARD_LONGITUDE_MAX_DEGREES],
                forward_lat_min: v[slot::krovak::FORWARD_LATITUDE_MIN_DEGREES],
                forward_lat_max: v[slot::krovak::FORWARD_LATITUDE_MAX_DEGREES],
                inverse_x_min: v[slot::krovak::INVERSE_X_MIN_METRES],
                inverse_x_max: v[slot::krovak::INVERSE_X_MAX_METRES],
                inverse_y_min: v[slot::krovak::INVERSE_Y_MIN_METRES],
                inverse_y_max: v[slot::krovak::INVERSE_Y_MAX_METRES],
                log_tangent_half_p: v[slot::krovak::TANGENT_HALF_P].ln(),
                log_origin_radius: v[slot::krovak::NORMALIZED_ORIGIN_RADIUS].ln(),
                log_scale_factor: v[slot::krovak::SCALE_FACTOR].ln(),
            };
            if !p.valid(v[slot::krovak::OFFSET_CONVENTION]) {
                return Err("invalid Krovak Rust SIMT parameters".into());
            }
            return Ok(Self::Krovak {
                direction: wire.direction,
                orientation,
                parameters: p,
            });
        }
        if wire.method == layout::method::GEOSTATIONARY {
            let sweep = v[slot::geostationary::SWEEP_AXIS] as u32;
            if sweep > layout::variant::geostationary_sweep::Y
                || v[slot::geostationary::SWEEP_AXIS] != sweep as f64
            {
                return Err("unsupported Geostationary sweep axis".into());
            }
            let a = v[slot::geostationary::SEMI_MAJOR_METRES];
            let distance = v[slot::geostationary::SATELLITE_DISTANCE_METRES];
            let equatorial_squared = v[slot::geostationary::EQUATORIAL_RADIUS_SQUARED];
            let polar_squared = v[slot::geostationary::POLAR_RADIUS_SQUARED];
            let p = GeosParameters {
                a,
                satellite_height: v[slot::geostationary::SATELLITE_HEIGHT_METRES],
                satellite_distance: distance,
                equatorial_radius_squared: equatorial_squared,
                polar_radius_squared: polar_squared,
                central_meridian: v[slot::geostationary::CENTRAL_MERIDIAN_RADIANS],
                false_easting: v[slot::geostationary::FALSE_EASTING_METRES],
                false_northing: v[slot::geostationary::FALSE_NORTHING_METRES],
                minimum_discriminant: v[slot::geostationary::MINIMUM_UNIT_VECTOR_DISCRIMINANT],
                forward_lon_min: v[slot::geostationary::FORWARD_LONGITUDE_MIN_DEGREES],
                forward_lon_max: v[slot::geostationary::FORWARD_LONGITUDE_MAX_DEGREES],
                forward_lat_min: v[slot::geostationary::FORWARD_LATITUDE_MIN_DEGREES],
                forward_lat_max: v[slot::geostationary::FORWARD_LATITUDE_MAX_DEGREES],
                inverse_x_min: v[slot::geostationary::INVERSE_X_MIN_METRES],
                inverse_x_max: v[slot::geostationary::INVERSE_X_MAX_METRES],
                inverse_y_min: v[slot::geostationary::INVERSE_Y_MIN_METRES],
                inverse_y_max: v[slot::geostationary::INVERSE_Y_MAX_METRES],
                ellipsoid_ratio: equatorial_squared / polar_squared,
                normalized_c: 1.0 - (a / distance) * (a / distance),
            };
            if !p.valid() {
                return Err("invalid Geostationary Rust SIMT parameters".into());
            }
            return Ok(Self::Geos {
                direction: wire.direction,
                sweep,
                parameters: p,
            });
        }
        Err("unsupported specialized CUDA plan".into())
    }
}

impl OmercParameters {
    fn valid(self) -> bool {
        self.a.is_finite()
            && self.a > 0.0
            && self.e.is_finite()
            && (0.0..1.0).contains(&self.e)
            && self.b.is_finite()
            && self.b > 0.0
            && self.normalized_a.is_finite()
            && self.normalized_a > 0.0
            && self.h.is_finite()
            && self.h > 0.0
            && ordered(self.forward_lon_min, self.forward_lon_max)
            && ordered(self.forward_lat_min, self.forward_lat_max)
            && ordered(self.inverse_x_min, self.inverse_x_max)
            && ordered(self.inverse_y_min, self.inverse_y_max)
    }
}

impl KrovakParameters {
    fn valid(self, offset_convention: f64) -> bool {
        self.a.is_finite()
            && self.a > 0.0
            && self.e.is_finite()
            && (0.0..1.0).contains(&self.e)
            && self.b.is_finite()
            && self.b > 0.0
            && self.scale_factor.is_finite()
            && self.scale_factor > 0.0
            && self.cone_constant.is_finite()
            && self.cone_constant > 0.0
            && self.normalized_origin_radius.is_finite()
            && self.normalized_origin_radius > 0.0
            && self.tangent_half_p.is_finite()
            && self.tangent_half_p > 0.0
            && offset_convention == -1.0
            && ordered(self.forward_lon_min, self.forward_lon_max)
            && ordered(self.forward_lat_min, self.forward_lat_max)
            && ordered(self.inverse_x_min, self.inverse_x_max)
            && ordered(self.inverse_y_min, self.inverse_y_max)
    }
}

impl GeosParameters {
    fn valid(self) -> bool {
        self.a.is_finite()
            && self.a > 0.0
            && self.satellite_height.is_finite()
            && self.satellite_height > 0.0
            && self.satellite_distance.is_finite()
            && self.satellite_distance > self.satellite_height
            && self.equatorial_radius_squared.is_finite()
            && self.equatorial_radius_squared > 0.0
            && self.polar_radius_squared.is_finite()
            && self.polar_radius_squared > 0.0
            && self.minimum_discriminant.is_finite()
            && self.minimum_discriminant > 0.0
            && self.minimum_discriminant < 1.0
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
    fn specialized_fma(a: f64, b: f64, c: f64) -> f64 {
        unsafe { __nv_fma(a, b, c) }
    }

    #[device]
    fn specialized_sincos(value: f64) -> (f64, f64) {
        let mut sine = 0.0;
        let mut cosine = 0.0;
        unsafe { __nv_sincos(value, &raw mut sine, &raw mut cosine) };
        (sine, cosine)
    }

    #[device]
    fn specialized_delta(lon: f64, origin: f64) -> f64 {
        let mut delta = lon * DEG_TO_RAD - origin;
        if delta < -PI {
            delta += TWO_PI;
        } else if delta > PI {
            delta -= TWO_PI;
        }
        delta
    }

    #[device]
    fn specialized_longitude(lambda: f64, origin: f64, lower: f64, upper: f64) -> f64 {
        let unwrapped = lambda + origin;
        let wrapped = unwrapped - TWO_PI * crate::round_ties_even(unwrapped / TWO_PI);
        let mut lon = wrapped * RAD_TO_DEG;
        if (unwrapped.abs() - PI).abs() <= 4.0 * f64::EPSILON {
            lon = libm::copysign(180.0, unwrapped);
        }
        if lon < lower || lon > upper {
            lon += 360.0 * crate::round_ties_even((lower + 0.5 * (upper - lower) - lon) / 360.0);
        }
        lon
    }

    #[device]
    fn specialized_snap(value: f64, lower: f64, upper: f64) -> f64 {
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
    fn specialized_inverse_log_tangent(log_t: f64) -> f64 {
        if log_t >= 0.0 {
            -HALF_PI + 2.0 * (-log_t).exp().atan()
        } else {
            HALF_PI - 2.0 * log_t.exp().atan()
        }
    }

    #[device]
    fn specialized_hyperbolic_ratios(value: f64) -> (f64, f64) {
        let z = (-value.abs()).exp();
        let denominator = specialized_fma(z, z, 1.0);
        (
            libm::copysign((1.0 - z * z) / denominator, value),
            2.0 * z / denominator,
        )
    }

    #[device]
    #[allow(clippy::manual_clamp)]
    fn specialized_checked_asin(argument: f64) -> (f64, bool) {
        if !argument.is_finite() || argument.abs() > 1.0 + 16.0 * f64::EPSILON {
            (0.0, false)
        } else {
            (argument.max(-1.0).min(1.0).asin(), true)
        }
    }

    #[device]
    fn omerc_domain(lon: f64, lat: f64, p: OmercParameters) -> bool {
        lon >= p.forward_lon_min
            && lon <= p.forward_lon_max
            && lat >= p.forward_lat_min
            && lat <= p.forward_lat_max
    }

    #[device]
    fn omerc_projected(x: f64, y: f64, p: OmercParameters) -> bool {
        x >= p.inverse_x_min && x <= p.inverse_x_max && y >= p.inverse_y_min && y <= p.inverse_y_max
    }

    #[device]
    fn omerc_forward(lon: f64, lat: f64, p: OmercParameters) -> (f64, f64, u8) {
        if !omerc_domain(lon, lat, p) {
            return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
        }
        let phi = lat * DEG_TO_RAD;
        if !(phi > -HALF_PI && phi < HALF_PI) {
            return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
        }
        let lambda = specialized_delta(lon, p.central_meridian);
        let e_sine = p.e * phi.sin();
        let tangent = (0.25 * PI - 0.5 * phi).tan();
        if tangent <= 0.0 || e_sine.abs() >= 1.0 {
            return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
        }
        let log_t = tangent.ln() + 0.5 * p.e * ((1.0 + e_sine).ln() - (1.0 - e_sine).ln());
        let log_q = p.log_h - p.b * log_t;
        let ratios = specialized_hyperbolic_ratios(log_q);
        let (sin_b_lambda, cos_b_lambda) = specialized_sincos(p.b * lambda);
        let u_argument = specialized_fma(
            -sin_b_lambda * p.cosine_gamma_zero,
            ratios.1,
            ratios.0 * p.sine_gamma_zero,
        );
        if !(u_argument > -1.0 && u_argument < 1.0) {
            return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
        }
        let v = -(p.normalized_a / p.b) * (0.5 * ((1.0 + u_argument) / (1.0 - u_argument)).ln());
        let numerator = specialized_fma(
            ratios.0,
            p.cosine_gamma_zero,
            sin_b_lambda * ratios.1 * p.sine_gamma_zero,
        );
        let u =
            (p.normalized_a / p.b) * libm::atan2(numerator, cos_b_lambda * ratios.1) - p.u_offset;
        let x = specialized_fma(
            p.a,
            specialized_fma(v, p.cosine_gamma_c, u * p.sine_gamma_c),
            p.false_easting,
        );
        let y = specialized_fma(
            p.a,
            specialized_fma(u, p.cosine_gamma_c, -v * p.sine_gamma_c),
            p.false_northing,
        );
        if x.is_finite() && y.is_finite() {
            (x, y, ROW_OK)
        } else {
            (f64::NAN, f64::NAN, ROW_NUMERICAL_FAILURE)
        }
    }

    #[device]
    fn omerc_inverse(x: f64, y: f64, p: OmercParameters) -> (f64, f64, u8) {
        if !omerc_projected(x, y, p) {
            return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
        }
        let cx = (x - p.false_easting) / p.a;
        let cy = (y - p.false_northing) / p.a;
        let v = specialized_fma(cx, p.cosine_gamma_c, -cy * p.sine_gamma_c);
        let u = specialized_fma(cx, p.sine_gamma_c, cy * p.cosine_gamma_c) + p.u_offset;
        let ratios = specialized_hyperbolic_ratios(-p.b * v / p.normalized_a);
        let (sin_b_u, cos_b_u) = specialized_sincos(p.b * u / p.normalized_a);
        let u_argument = specialized_fma(
            sin_b_u * p.cosine_gamma_zero,
            ratios.1,
            ratios.0 * p.sine_gamma_zero,
        );
        if !(u_argument > -1.0 && u_argument < 1.0) {
            return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
        }
        let log_t = (p.log_h - 0.5 * ((1.0 + u_argument) / (1.0 - u_argument)).ln()) / p.b;
        let mut phi = specialized_inverse_log_tangent(log_t);
        let mut iteration = 0;
        while iteration < 15 {
            let e_sine = p.e * phi.sin();
            if e_sine.abs() >= 1.0 {
                return (f64::NAN, f64::NAN, ROW_NUMERICAL_FAILURE);
            }
            let correction = 0.5 * p.e * ((1.0 - e_sine).ln() - (1.0 + e_sine).ln());
            let next = specialized_inverse_log_tangent(log_t + correction);
            let delta = next - phi;
            phi = next;
            if delta.abs() <= 8e-12 * (1.0 + phi.abs()) {
                break;
            }
            iteration += 1;
        }
        let numerator = specialized_fma(
            ratios.0,
            p.cosine_gamma_zero,
            -sin_b_u * ratios.1 * p.sine_gamma_zero,
        );
        let lambda = -libm::atan2(numerator, cos_b_u * ratios.1) / p.b;
        let lon = specialized_snap(
            specialized_longitude(
                lambda,
                p.central_meridian,
                p.forward_lon_min,
                p.forward_lon_max,
            ),
            p.forward_lon_min,
            p.forward_lon_max,
        );
        let lat = specialized_snap(phi * RAD_TO_DEG, p.forward_lat_min, p.forward_lat_max);
        if !lon.is_finite() || !lat.is_finite() {
            return (f64::NAN, f64::NAN, ROW_NUMERICAL_FAILURE);
        }
        if !omerc_domain(lon, lat, p) {
            return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
        }
        (lon, lat, ROW_OK)
    }

    #[device]
    fn krovak_domain(lon: f64, lat: f64, p: KrovakParameters) -> bool {
        lon >= p.forward_lon_min
            && lon <= p.forward_lon_max
            && lat >= p.forward_lat_min
            && lat <= p.forward_lat_max
    }

    #[device]
    fn krovak_projected(x: f64, y: f64, p: KrovakParameters) -> bool {
        x >= p.inverse_x_min && x <= p.inverse_x_max && y >= p.inverse_y_min && y <= p.inverse_y_max
    }

    #[device]
    fn krovak_conformal_to_geodetic(angle: f64) -> f64 {
        let coefficients = [
            0.003_346_491_640_265_251_5,
            6.532_540_124_305_028e-6,
            1.748_822_026_169_619_4e-8,
            5.323_455_395_222_361e-11,
            1.737_731_798_014_112e-13,
            5.947_923_097_986_818e-16,
        ];
        let (sin_two, cos_two) = specialized_sincos(2.0 * angle);
        let two_cos = 2.0 * cos_two;
        let mut h2 = 0.0;
        let mut h1 = coefficients[5];
        let mut index = 4;
        while index > 0 {
            let h = specialized_fma(two_cos, h1, coefficients[index] - h2);
            h2 = h1;
            h1 = h;
            index -= 1;
        }
        let h = specialized_fma(two_cos, h1, coefficients[0] - h2);
        specialized_fma(h, sin_two, angle)
    }

    #[device]
    fn krovak_forward(lon: f64, lat: f64, orientation: u32, p: KrovakParameters) -> (f64, f64, u8) {
        if !krovak_domain(lon, lat, p) {
            return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
        }
        let phi = lat * DEG_TO_RAD;
        let lambda = specialized_delta(lon, p.central_meridian);
        let e_sine = p.e * phi.sin();
        let tangent = (0.25 * PI + 0.5 * phi).tan();
        if tangent <= 0.0 || e_sine.abs() >= 1.0 {
            return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
        }
        let log_q = p.log_scale_factor + p.b * tangent.ln()
            - 0.5 * p.b * p.e * ((1.0 + e_sine).ln() - (1.0 - e_sine).ln());
        let u = -specialized_inverse_log_tangent(log_q);
        let v = -p.b * lambda;
        let (sin_u, cos_u) = specialized_sincos(u);
        let (sin_v, cos_v) = specialized_sincos(v);
        let t = specialized_checked_asin(specialized_fma(
            p.cosine_alpha_c,
            sin_u,
            p.sine_alpha_c * cos_u * cos_v,
        ));
        if !t.1 || t.0.cos() <= 0.0 {
            return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
        }
        let d = specialized_checked_asin(cos_u * sin_v / t.0.cos());
        if !d.1 {
            return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
        }
        let cone_tangent = (0.25 * PI + 0.5 * t.0).tan();
        let radius = p.normalized_origin_radius
            * (p.cone_constant * (p.log_tangent_half_p - cone_tangent.ln())).exp();
        let (sin_theta, cos_theta) = specialized_sincos(p.cone_constant * d.0);
        let easting = specialized_fma(-p.a * radius, sin_theta, p.x_offset);
        let northing = specialized_fma(-p.a * radius, cos_theta, p.y_offset);
        if !easting.is_finite() || !northing.is_finite() {
            return (f64::NAN, f64::NAN, ROW_NUMERICAL_FAILURE);
        }
        if orientation == layout::variant::krovak_orientation::REGULAR {
            (-northing, -easting, ROW_OK)
        } else {
            (easting, northing, ROW_OK)
        }
    }

    #[device]
    fn krovak_inverse(x: f64, y: f64, orientation: u32, p: KrovakParameters) -> (f64, f64, u8) {
        if !krovak_projected(x, y, p) {
            return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
        }
        let (easting, northing) = if orientation == layout::variant::krovak_orientation::REGULAR {
            (-y, -x)
        } else {
            (x, y)
        };
        let cx = (easting - p.x_offset) / p.a;
        let cy = (northing - p.y_offset) / p.a;
        let radius_squared = specialized_fma(cx, cx, cy * cy);
        if radius_squared <= 0.0 || !radius_squared.is_finite() {
            return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
        }
        let radius = radius_squared.sqrt();
        let d = libm::atan2(-cx, -cy) / p.cone_constant;
        let log_cone_power =
            p.log_tangent_half_p + (p.log_origin_radius - radius.ln()) / p.cone_constant;
        let t = -specialized_inverse_log_tangent(log_cone_power);
        let (sin_t, cos_t) = specialized_sincos(t);
        let (sin_d, cos_d) = specialized_sincos(d);
        let u = specialized_checked_asin(specialized_fma(
            p.cosine_alpha_c,
            sin_t,
            -p.sine_alpha_c * cos_t * cos_d,
        ));
        if !u.1 {
            return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
        }
        let (sin_u, cos_u) = specialized_sincos(u.0);
        if cos_u <= 0.0 || !(sin_u > -1.0 && sin_u < 1.0) {
            return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
        }
        let v = specialized_checked_asin(cos_t * sin_d / cos_u);
        if !v.1 {
            return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
        }
        let psi = (0.5 * ((1.0 + sin_u) / (1.0 - sin_u)).ln() - p.log_scale_factor) / p.b;
        let phi = krovak_conformal_to_geodetic(specialized_inverse_log_tangent(-psi));
        let lambda = -v.0 / p.b;
        let lon = specialized_snap(
            specialized_longitude(
                lambda,
                p.central_meridian,
                p.forward_lon_min,
                p.forward_lon_max,
            ),
            p.forward_lon_min,
            p.forward_lon_max,
        );
        let lat = specialized_snap(phi * RAD_TO_DEG, p.forward_lat_min, p.forward_lat_max);
        if !lon.is_finite() || !lat.is_finite() {
            return (f64::NAN, f64::NAN, ROW_NUMERICAL_FAILURE);
        }
        if !krovak_domain(lon, lat, p) {
            return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
        }
        (lon, lat, ROW_OK)
    }

    #[device]
    fn geos_domain(lon: f64, lat: f64, p: GeosParameters) -> bool {
        lon >= p.forward_lon_min
            && lon <= p.forward_lon_max
            && lat >= p.forward_lat_min
            && lat <= p.forward_lat_max
    }

    #[device]
    fn geos_projected(x: f64, y: f64, p: GeosParameters) -> bool {
        x >= p.inverse_x_min && x <= p.inverse_x_max && y >= p.inverse_y_min && y <= p.inverse_y_max
    }

    #[device]
    fn geos_forward(lon: f64, lat: f64, sweep: u32, p: GeosParameters) -> (f64, f64, u8) {
        if !geos_domain(lon, lat, p) {
            return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
        }
        let phi = lat * DEG_TO_RAD;
        let lambda = specialized_delta(lon, p.central_meridian);
        let phi_gc = ((p.polar_radius_squared / p.equatorial_radius_squared) * phi.tan()).atan();
        let (sin_phi, cos_phi) = specialized_sincos(phi_gc);
        let eccentric_term = ((p.equatorial_radius_squared - p.polar_radius_squared)
            / p.equatorial_radius_squared)
            * cos_phi
            * cos_phi;
        let earth_radius = (p.polar_radius_squared / (1.0 - eccentric_term)).sqrt();
        let (sin_lambda, cos_lambda) = specialized_sincos(lambda);
        let vx = earth_radius * cos_phi * cos_lambda;
        let vy = earth_radius * cos_phi * sin_lambda;
        let vz = earth_radius * sin_phi;
        let sx = p.satellite_distance - vx;
        let visibility = specialized_fma(p.satellite_distance, vx, -p.equatorial_radius_squared);
        if visibility < 0.0 {
            return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
        }
        let (x_angle, y_angle) = if sweep == layout::variant::geostationary_sweep::X {
            (libm::atan2(vy, libm::hypot(sx, vz)), libm::atan2(vz, sx))
        } else {
            (libm::atan2(vy, sx), libm::atan2(vz, libm::hypot(sx, vy)))
        };
        let x = specialized_fma(p.satellite_height, x_angle, p.false_easting);
        let y = specialized_fma(p.satellite_height, y_angle, p.false_northing);
        if x.is_finite() && y.is_finite() {
            (x, y, ROW_OK)
        } else {
            (f64::NAN, f64::NAN, ROW_NUMERICAL_FAILURE)
        }
    }

    #[device]
    fn geos_inverse(x: f64, y: f64, sweep: u32, p: GeosParameters) -> (f64, f64, u8) {
        if !geos_projected(x, y, p) {
            return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
        }
        let x_angle = (x - p.false_easting) / p.satellite_height;
        let y_angle = (y - p.false_northing) / p.satellite_height;
        if !(x_angle.abs() < HALF_PI && y_angle.abs() < HALF_PI) {
            return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
        }
        let (sin_x, cos_x) = specialized_sincos(x_angle);
        let (sin_y, cos_y) = specialized_sincos(y_angle);
        let vx = cos_y * cos_x;
        let vy = if sweep == layout::variant::geostationary_sweep::X {
            sin_x
        } else {
            cos_y * sin_x
        };
        let vz = if sweep == layout::variant::geostationary_sweep::X {
            cos_x * sin_y
        } else {
            sin_y
        };
        let ac = specialized_fma(vz * vz, p.ellipsoid_ratio, specialized_fma(vx, vx, vy * vy));
        if ac <= 0.0 || !ac.is_finite() {
            return (f64::NAN, f64::NAN, ROW_NUMERICAL_FAILURE);
        }
        let discriminant = specialized_fma(-ac, p.normalized_c, vx * vx);
        if discriminant < p.minimum_discriminant {
            return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
        }
        let ray_scale = p.satellite_distance * (vx - discriminant.sqrt()) / ac;
        let px = p.satellite_distance - ray_scale * vx;
        let py = ray_scale * vy;
        let pz = ray_scale * vz;
        let horizontal = libm::hypot(px, py);
        if horizontal <= 0.0 || !horizontal.is_finite() {
            return (f64::NAN, f64::NAN, ROW_NUMERICAL_FAILURE);
        }
        let lambda = libm::atan2(py, px);
        let phi =
            ((pz * p.equatorial_radius_squared) / (horizontal * p.polar_radius_squared)).atan();
        let lon = specialized_snap(
            specialized_longitude(
                lambda,
                p.central_meridian,
                p.forward_lon_min,
                p.forward_lon_max,
            ),
            p.forward_lon_min,
            p.forward_lon_max,
        );
        let lat = specialized_snap(phi * RAD_TO_DEG, p.forward_lat_min, p.forward_lat_max);
        if !lon.is_finite() || !lat.is_finite() {
            return (f64::NAN, f64::NAN, ROW_NUMERICAL_FAILURE);
        }
        if !geos_domain(lon, lat, p) {
            return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
        }
        (lon, lat, ROW_OK)
    }

    #[allow(clippy::too_many_arguments)]
    #[kernel]
    pub fn oblique_mercator_transform(
        input_x: &[f64],
        input_y: &[f64],
        mut output_x: DisjointSlice<f64>,
        mut output_y: DisjointSlice<f64>,
        mut status: DisjointSlice<u8>,
        direction: u32,
        variant: u32,
        parameters: OmercParameters,
    ) {
        let row = thread::index_1d().get();
        if row >= input_x.len() {
            return;
        }
        let first = input_x[row];
        let second = input_y[row];
        let result = if variant > layout::variant::oblique_mercator::VARIANT_B {
            (f64::NAN, f64::NAN, ROW_NUMERICAL_FAILURE)
        } else if !first.is_finite() || !second.is_finite() {
            (f64::NAN, f64::NAN, ROW_INVALID_INPUT)
        } else if direction == FORWARD {
            omerc_forward(first, second, parameters)
        } else {
            omerc_inverse(first, second, parameters)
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
    pub fn krovak_transform(
        input_x: &[f64],
        input_y: &[f64],
        mut output_x: DisjointSlice<f64>,
        mut output_y: DisjointSlice<f64>,
        mut status: DisjointSlice<u8>,
        direction: u32,
        orientation: u32,
        parameters: KrovakParameters,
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
            krovak_forward(first, second, orientation, parameters)
        } else {
            krovak_inverse(first, second, orientation, parameters)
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
    pub fn geostationary_transform(
        input_x: &[f64],
        input_y: &[f64],
        mut output_x: DisjointSlice<f64>,
        mut output_y: DisjointSlice<f64>,
        mut status: DisjointSlice<u8>,
        direction: u32,
        sweep: u32,
        parameters: GeosParameters,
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
            geos_forward(first, second, sweep, parameters)
        } else {
            geos_inverse(first, second, sweep, parameters)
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

    #[test]
    fn canonical_plans_unpack_into_typed_specialized_parameters() {
        for (source, target, method, variant) in [
            (
                "EPSG:4326",
                "+proj=omerc +lat_0=45.309166666666663 +lonc=-86 +alpha=337.25556 +gamma=337.25556 +k=0.9996 +x_0=2546731.496 +y_0=-4354009.816 +no_uoff +datum=WGS84 +units=m +type=crs",
                layout::method::OBLIQUE_MERCATOR,
                layout::variant::oblique_mercator::VARIANT_A,
            ),
            (
                "EPSG:4326",
                "+proj=omerc +lat_0=46.952405555555558 +lonc=7.439583333333333 +alpha=90 +gamma=90 +k=1 +x_0=2600000 +y_0=1200000 +datum=WGS84 +units=m +type=crs",
                layout::method::OBLIQUE_MERCATOR,
                layout::variant::oblique_mercator::VARIANT_B,
            ),
            (
                "EPSG:4156",
                "EPSG:5513",
                layout::method::KROVAK,
                layout::variant::krovak_orientation::REGULAR,
            ),
            (
                "EPSG:4156",
                "EPSG:5514",
                layout::method::KROVAK,
                layout::variant::krovak_orientation::NORTH_ORIENTED,
            ),
            (
                "EPSG:4326",
                "+proj=geos +lon_0=0 +h=35785831 +sweep=x +x_0=0 +y_0=0 +datum=WGS84 +units=m +type=crs",
                layout::method::GEOSTATIONARY,
                layout::variant::geostationary_sweep::X,
            ),
            (
                "EPSG:4326",
                "+proj=geos +lon_0=0 +h=35785831 +sweep=y +x_0=0 +y_0=0 +datum=WGS84 +units=m +type=crs",
                layout::method::GEOSTATIONARY,
                layout::variant::geostationary_sweep::Y,
            ),
        ] {
            for (from, to, direction) in [(source, target, FORWARD), (target, source, INVERSE)] {
                let plan = cugeo_proj::Plan::from_crs(from, to, None).unwrap();
                let stages = plan.experimental_cuda_stages().unwrap();
                assert_eq!(stages.len(), 1);
                let selected = SpecializedPlan::from_wire(&stages[0]).unwrap();
                match selected {
                    SpecializedPlan::Omerc {
                        direction: observed,
                        variant: observed_variant,
                        ..
                    } if method == layout::method::OBLIQUE_MERCATOR => {
                        assert_eq!(observed, direction);
                        assert_eq!(observed_variant, variant);
                    }
                    SpecializedPlan::Krovak {
                        direction: observed,
                        orientation: observed_variant,
                        ..
                    } if method == layout::method::KROVAK => {
                        assert_eq!(observed, direction);
                        assert_eq!(observed_variant, variant);
                    }
                    SpecializedPlan::Geos {
                        direction: observed,
                        sweep: observed_variant,
                        ..
                    } if method == layout::method::GEOSTATIONARY => {
                        assert_eq!(observed, direction);
                        assert_eq!(observed_variant, variant);
                    }
                    _ => panic!("unexpected specialized plan"),
                }
            }
        }
    }
}
