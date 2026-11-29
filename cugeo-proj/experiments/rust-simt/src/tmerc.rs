// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// General Transverse Mercator follows cugeo-proj's prepared Poder/Engsager
// operation. See THIRD_PARTY_NOTICES.md.

use crate::cuda_argument_layouts::{self as layout, slot};
use crate::{__nv_fma, __nv_rsqrt, __nv_sincos};
use cuda_device::{DisjointSlice, cuda_module, device, kernel, thread};

const FORWARD: u32 = 1;
const INVERSE: u32 = 2;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct TmercForwardParameters {
    a_qn: f64,
    false_easting_metres: f64,
    false_northing_metres: f64,
    metre_to_x_unit: f64,
    metre_to_y_unit: f64,
    origin_meridian: f64,
    geodetic_to_gaussian: [f64; 6],
    spherical_to_ellipsoidal: [f64; 6],
    central_meridian_degrees: f64,
    forward_longitude_min_degrees: f64,
    forward_longitude_max_degrees: f64,
    forward_latitude_min_degrees: f64,
    forward_latitude_max_degrees: f64,
    forward_delta_longitude_min_degrees: f64,
    forward_delta_longitude_max_degrees: f64,
    normalized_easting_limit: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct TmercInverseParameters {
    normalized_per_metre: f64,
    false_easting_metres: f64,
    false_northing_metres: f64,
    x_unit_to_metre: f64,
    y_unit_to_metre: f64,
    origin_meridian: f64,
    gaussian_to_geodetic: [f64; 6],
    ellipsoidal_to_spherical: [f64; 6],
    central_meridian_degrees: f64,
    forward_longitude_min_degrees: f64,
    forward_longitude_max_degrees: f64,
    forward_latitude_min_degrees: f64,
    forward_latitude_max_degrees: f64,
    forward_delta_longitude_min_degrees: f64,
    forward_delta_longitude_max_degrees: f64,
    normalized_easting_limit: f64,
    inverse_x_min: f64,
    inverse_x_max: f64,
    inverse_y_min: f64,
    inverse_y_max: f64,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum TmercPlan {
    Forward(TmercForwardParameters),
    Inverse(TmercInverseParameters),
}

impl TmercPlan {
    pub(crate) fn from_wire(wire: &cugeo_proj::experimental::CudaPlanWire) -> Result<Self, String> {
        if wire.argument_layout_version != layout::ARGUMENT_LAYOUT_VERSION {
            return Err(format!(
                "CUDA argument layout {} is not supported by Rust SIMT layout {}",
                wire.argument_layout_version,
                layout::ARGUMENT_LAYOUT_VERSION
            ));
        }
        if wire.method != layout::method::UTM || wire.variant != layout::variant::utm::GENERAL_TMERC
        {
            return Err(format!(
                "CUDA method {} variant {} is not general Transverse Mercator",
                wire.method, wire.variant
            ));
        }
        if !matches!(wire.direction, FORWARD | INVERSE) {
            return Err(format!(
                "CUDA direction {} is not forward or inverse",
                wire.direction
            ));
        }

        let values = &wire.parameters;
        let ordered =
            |lower: f64, upper: f64| lower.is_finite() && upper.is_finite() && lower <= upper;
        let semi_major = values[slot::tmerc_general::SEMI_MAJOR_METRES];
        let qn = values[slot::tmerc_general::NORMALIZED_MERIDIAN_QUADRANT];
        let x_unit_to_metre = values[slot::tmerc_general::X_UNIT_TO_METRE];
        let y_unit_to_metre = values[slot::tmerc_general::Y_UNIT_TO_METRE];
        let common_valid = semi_major.is_finite()
            && semi_major > 0.0
            && qn.is_finite()
            && qn > 0.0
            && x_unit_to_metre.is_finite()
            && x_unit_to_metre != 0.0
            && y_unit_to_metre.is_finite()
            && y_unit_to_metre != 0.0
            && ordered(
                values[slot::tmerc_general::FORWARD_LONGITUDE_MIN_DEGREES],
                values[slot::tmerc_general::FORWARD_LONGITUDE_MAX_DEGREES],
            )
            && ordered(
                values[slot::tmerc_general::FORWARD_LATITUDE_MIN_DEGREES],
                values[slot::tmerc_general::FORWARD_LATITUDE_MAX_DEGREES],
            )
            && ordered(
                values[slot::tmerc_general::FORWARD_DELTA_LONGITUDE_MIN_DEGREES],
                values[slot::tmerc_general::FORWARD_DELTA_LONGITUDE_MAX_DEGREES],
            );
        if !common_valid {
            return Err("invalid general Transverse Mercator Rust SIMT parameters".into());
        }

        let central_meridian_degrees = values[slot::tmerc_general::CENTRAL_MERIDIAN_DEGREES];
        let forward_longitude_min_degrees =
            values[slot::tmerc_general::FORWARD_LONGITUDE_MIN_DEGREES];
        let forward_longitude_max_degrees =
            values[slot::tmerc_general::FORWARD_LONGITUDE_MAX_DEGREES];
        let forward_latitude_min_degrees =
            values[slot::tmerc_general::FORWARD_LATITUDE_MIN_DEGREES];
        let forward_latitude_max_degrees =
            values[slot::tmerc_general::FORWARD_LATITUDE_MAX_DEGREES];
        let forward_delta_longitude_min_degrees =
            values[slot::tmerc_general::FORWARD_DELTA_LONGITUDE_MIN_DEGREES];
        let forward_delta_longitude_max_degrees =
            values[slot::tmerc_general::FORWARD_DELTA_LONGITUDE_MAX_DEGREES];
        let normalized_easting_limit = values[slot::tmerc_general::NORMALIZED_EASTING_LIMIT];
        let false_easting_metres = values[slot::tmerc_general::FALSE_EASTING_METRES];
        let false_northing_metres = values[slot::tmerc_general::FALSE_NORTHING_METRES];
        let origin_meridian = values[slot::tmerc_general::ORIGIN_MERIDIAN];

        if wire.direction == FORWARD {
            Ok(Self::Forward(TmercForwardParameters {
                a_qn: semi_major * qn,
                false_easting_metres,
                false_northing_metres,
                metre_to_x_unit: 1.0 / x_unit_to_metre,
                metre_to_y_unit: 1.0 / y_unit_to_metre,
                origin_meridian,
                geodetic_to_gaussian: coefficients(
                    values,
                    slot::tmerc_general::GEODETIC_TO_GAUSSIAN_0,
                ),
                spherical_to_ellipsoidal: coefficients(
                    values,
                    slot::tmerc_general::SPHERICAL_TO_ELLIPSOIDAL_0,
                ),
                central_meridian_degrees,
                forward_longitude_min_degrees,
                forward_longitude_max_degrees,
                forward_latitude_min_degrees,
                forward_latitude_max_degrees,
                forward_delta_longitude_min_degrees,
                forward_delta_longitude_max_degrees,
                normalized_easting_limit,
            }))
        } else {
            let inverse_x_min = values[slot::tmerc_general::INVERSE_X_MIN];
            let inverse_x_max = values[slot::tmerc_general::INVERSE_X_MAX];
            let inverse_y_min = values[slot::tmerc_general::INVERSE_Y_MIN];
            let inverse_y_max = values[slot::tmerc_general::INVERSE_Y_MAX];
            if !ordered(inverse_x_min, inverse_x_max) || !ordered(inverse_y_min, inverse_y_max) {
                return Err("invalid general Transverse Mercator inverse domain".into());
            }
            Ok(Self::Inverse(TmercInverseParameters {
                normalized_per_metre: 1.0 / (semi_major * qn),
                false_easting_metres,
                false_northing_metres,
                x_unit_to_metre,
                y_unit_to_metre,
                origin_meridian,
                gaussian_to_geodetic: coefficients(
                    values,
                    slot::tmerc_general::GAUSSIAN_TO_GEODETIC_0,
                ),
                ellipsoidal_to_spherical: coefficients(
                    values,
                    slot::tmerc_general::ELLIPSOIDAL_TO_SPHERICAL_0,
                ),
                central_meridian_degrees,
                forward_longitude_min_degrees,
                forward_longitude_max_degrees,
                forward_latitude_min_degrees,
                forward_latitude_max_degrees,
                forward_delta_longitude_min_degrees,
                forward_delta_longitude_max_degrees,
                normalized_easting_limit,
                inverse_x_min,
                inverse_x_max,
                inverse_y_min,
                inverse_y_max,
            }))
        }
    }
}

pub(crate) fn qatar_frame_parameters() -> (TmercForwardParameters, TmercInverseParameters) {
    const SEMI_MAJOR_METRES: f64 = 6_378_388.0;
    const NORMALIZED_MERIDIAN_QUADRANT: f64 = 0.998_307_224_883_870_9;
    const CENTRAL_MERIDIAN_DEGREES: f64 = 51.216_666_666_666_7;
    const ORIGIN_MERIDIAN: f64 = 0.424_829_496_704_021;
    const GAUSSIAN_TO_GEODETIC: [f64; 6] = [
        0.003_370_775_881_590_251_2,
        6.627_690_920_152_908e-6,
        1.787_169_683_123_253_5e-8,
        5.479_662_399_625_431_6e-11,
        1.801_702_278_741_215e-13,
        6.211_790_719_499_761e-16,
    ];
    const GEODETIC_TO_GAUSSIAN: [f64; 6] = [
        -0.003_370_779_072_477_562_5,
        4.734_447_728_941_409e-6,
        -8.299_123_982_275_526e-9,
        1.584_576_336_139_812_3e-11,
        -3.169_611_562_697_531e-14,
        6.553_428_501_458_226e-17,
    ];
    const ELLIPSOIDAL_TO_SPHERICAL: [f64; 6] = [
        -0.000_841_276_338_816_448_5,
        -5.956_193_574_768_612_4e-8,
        -1.694_845_739_729_918_4e-10,
        -2.201_736_273_957_213_5e-13,
        -3.868_944_713_542_108_4e-16,
        -7.435_132_398_192_251e-19,
    ];
    const SPHERICAL_TO_ELLIPSOIDAL: [f64; 6] = [
        0.000_841_275_991_003_564_4,
        7.673_066_923_431_762e-7,
        1.212_919_958_032_386_1e-9,
        2.470_573_041_173_904_7e-12,
        5.833_718_033_368_124e-15,
        1.529_458_106_547_335_4e-17,
    ];
    let a_qn = SEMI_MAJOR_METRES * NORMALIZED_MERIDIAN_QUADRANT;
    (
        TmercForwardParameters {
            a_qn,
            false_easting_metres: 200_000.0,
            false_northing_metres: 300_000.0,
            metre_to_x_unit: 1.0,
            metre_to_y_unit: 1.0,
            origin_meridian: ORIGIN_MERIDIAN,
            geodetic_to_gaussian: GEODETIC_TO_GAUSSIAN,
            spherical_to_ellipsoidal: SPHERICAL_TO_ELLIPSOIDAL,
            central_meridian_degrees: CENTRAL_MERIDIAN_DEGREES,
            forward_longitude_min_degrees: 50.69,
            forward_longitude_max_degrees: 51.680_000_002,
            forward_latitude_min_degrees: 24.55,
            forward_latitude_max_degrees: 26.200_000_003,
            forward_delta_longitude_min_degrees: 50.69 - CENTRAL_MERIDIAN_DEGREES,
            forward_delta_longitude_max_degrees: 51.680_000_002 - CENTRAL_MERIDIAN_DEGREES,
            normalized_easting_limit: 2.623_395_162_778,
        },
        TmercInverseParameters {
            normalized_per_metre: 1.0 / a_qn,
            false_easting_metres: 200_000.0,
            false_northing_metres: 300_000.0,
            x_unit_to_metre: 1.0,
            y_unit_to_metre: 1.0,
            origin_meridian: ORIGIN_MERIDIAN,
            gaussian_to_geodetic: GAUSSIAN_TO_GEODETIC,
            ellipsoidal_to_spherical: ELLIPSOIDAL_TO_SPHERICAL,
            central_meridian_degrees: CENTRAL_MERIDIAN_DEGREES,
            forward_longitude_min_degrees: 50.69,
            forward_longitude_max_degrees: 51.68,
            forward_latitude_min_degrees: 24.55,
            forward_latitude_max_degrees: 26.20,
            forward_delta_longitude_min_degrees: 50.69 - CENTRAL_MERIDIAN_DEGREES,
            forward_delta_longitude_max_degrees: 51.68 - CENTRAL_MERIDIAN_DEGREES,
            normalized_easting_limit: 2.623_395_162_778,
            inverse_x_min: 146_638.753_287_305_07,
            inverse_x_max: 246_944.289_396_622_25,
            inverse_y_min: 311_076.640_251_478_5,
            inverse_y_max: 493_969.653_114_730_8,
        },
    )
}

fn coefficients(values: &[f64], first: usize) -> [f64; 6] {
    [
        values[first],
        values[first + 1],
        values[first + 2],
        values[first + 3],
        values[first + 4],
        values[first + 5],
    ]
}

#[cuda_module]
pub(crate) mod kernels {
    use super::*;

    const ROW_OK: u8 = 0;
    const ROW_INVALID_INPUT: u8 = 2;
    const ROW_OUT_OF_DOMAIN: u8 = 3;
    const ROW_NUMERICAL_FAILURE: u8 = 4;
    const DEGREES_TO_RADIANS: f64 = core::f64::consts::PI / 180.0;
    const RADIANS_TO_DEGREES: f64 = 180.0 / core::f64::consts::PI;

    #[device]
    fn tmerc_fma(left: f64, right: f64, addend: f64) -> f64 {
        unsafe { __nv_fma(left, right, addend) }
    }

    #[device]
    fn tmerc_sincos(value: f64) -> (f64, f64) {
        let mut sin = 0.0;
        let mut cos = 0.0;
        unsafe { __nv_sincos(value, &raw mut sin, &raw mut cos) };
        (sin, cos)
    }

    #[device]
    fn tmerc_gatg(
        coefficients: &[f64; 6],
        angle: f64,
        cos_two_angle: f64,
        sin_two_angle: f64,
    ) -> f64 {
        let recurrence = 2.0 * cos_two_angle;
        let mut previous_2 = 0.0;
        let mut previous_1 = coefficients[5];
        let mut index = 5;
        while index > 0 {
            index -= 1;
            let current = -previous_2 + recurrence * previous_1 + coefficients[index];
            previous_2 = previous_1;
            previous_1 = current;
        }
        angle + previous_1 * sin_two_angle
    }

    #[device]
    fn tmerc_clenshaw_complex(
        coefficients: &[f64; 6],
        sin_real: f64,
        cos_real: f64,
        sinh_imaginary: f64,
        cosh_imaginary: f64,
    ) -> (f64, f64) {
        let recurrence_real = 2.0 * cos_real * cosh_imaginary;
        let recurrence_imaginary = -2.0 * sin_real * sinh_imaginary;
        let mut real = coefficients[5];
        let mut imaginary = 0.0;
        let mut previous_real = 0.0;
        let mut previous_imaginary = 0.0;
        let mut index = 5;
        while index > 0 {
            index -= 1;
            let previous_2_real = previous_real;
            let previous_2_imaginary = previous_imaginary;
            previous_real = real;
            previous_imaginary = imaginary;
            real = -previous_2_real + recurrence_real * previous_real
                - recurrence_imaginary * previous_imaginary
                + coefficients[index];
            imaginary = -previous_2_imaginary
                + recurrence_imaginary * previous_real
                + recurrence_real * previous_imaginary;
        }
        let multiplier_real = sin_real * cosh_imaginary;
        let multiplier_imaginary = cos_real * sinh_imaginary;
        (
            multiplier_real * real - multiplier_imaginary * imaginary,
            multiplier_real * imaginary + multiplier_imaginary * real,
        )
    }

    #[device]
    fn tmerc_delta_longitude_degrees(longitude: f64, origin: f64) -> f64 {
        let mut delta = longitude - origin;
        while delta > 180.0 {
            delta -= 360.0;
        }
        while delta < -180.0 {
            delta += 360.0;
        }
        delta
    }

    #[device]
    fn tmerc_snap_boundary(value: f64, lower: f64, upper: f64) -> f64 {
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
    fn tmerc_narrow_sinh(value: f64) -> f64 {
        if value.abs() > 0.0625 {
            return value.sinh();
        }
        let squared = value * value;
        value
            * tmerc_fma(
                squared,
                tmerc_fma(
                    squared,
                    tmerc_fma(squared, 1.0 / 5040.0, 1.0 / 120.0),
                    1.0 / 6.0,
                ),
                1.0,
            )
    }

    #[device]
    pub(crate) fn tmerc_forward_row(
        longitude: f64,
        latitude: f64,
        p: TmercForwardParameters,
    ) -> (f64, f64, u8) {
        if longitude < p.forward_longitude_min_degrees
            || longitude > p.forward_longitude_max_degrees
            || latitude < p.forward_latitude_min_degrees
            || latitude > p.forward_latitude_max_degrees
        {
            return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
        }
        let delta_degrees = tmerc_delta_longitude_degrees(longitude, p.central_meridian_degrees);
        if delta_degrees < p.forward_delta_longitude_min_degrees
            || delta_degrees > p.forward_delta_longitude_max_degrees
        {
            return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
        }
        let latitude_radians = latitude * DEGREES_TO_RADIANS;
        let (sin_two_latitude, cos_two_latitude) = tmerc_sincos(2.0 * latitude_radians);
        let mut gaussian_latitude = tmerc_gatg(
            &p.geodetic_to_gaussian,
            latitude_radians,
            cos_two_latitude,
            sin_two_latitude,
        );
        let (sin_gaussian_latitude, cos_gaussian_latitude) = tmerc_sincos(gaussian_latitude);
        let (sin_longitude_delta, cos_longitude_delta) =
            tmerc_sincos(delta_degrees * DEGREES_TO_RADIANS);
        let product = cos_gaussian_latitude * cos_longitude_delta;
        gaussian_latitude = libm::atan2(sin_gaussian_latitude, product);
        let inverse_denominator = unsafe {
            __nv_rsqrt(sin_gaussian_latitude * sin_gaussian_latitude + product * product)
        };
        let tangent_easting = sin_longitude_delta * cos_gaussian_latitude * inverse_denominator;
        let mut normalized_easting = tangent_easting.asinh();
        if !normalized_easting.is_finite() {
            return (f64::NAN, f64::NAN, ROW_NUMERICAL_FAILURE);
        }
        if normalized_easting.abs() > p.normalized_easting_limit {
            return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
        }

        let twice_inverse = 2.0 * inverse_denominator;
        let twice_inverse_squared = twice_inverse * inverse_denominator;
        let real_product = product * twice_inverse_squared;
        let corrections = tmerc_clenshaw_complex(
            &p.spherical_to_ellipsoidal,
            sin_gaussian_latitude * real_product,
            product * real_product - 1.0,
            tangent_easting * twice_inverse,
            twice_inverse_squared - 1.0,
        );
        gaussian_latitude += corrections.0;
        normalized_easting += corrections.1;
        let x = tmerc_fma(p.a_qn, normalized_easting, p.false_easting_metres) * p.metre_to_x_unit;
        let y = tmerc_fma(
            p.a_qn,
            gaussian_latitude - p.origin_meridian,
            p.false_northing_metres,
        ) * p.metre_to_y_unit;
        if x.is_finite() && y.is_finite() {
            (x, y, ROW_OK)
        } else {
            (f64::NAN, f64::NAN, ROW_NUMERICAL_FAILURE)
        }
    }

    #[device]
    pub(crate) fn tmerc_inverse_row(x: f64, y: f64, p: TmercInverseParameters) -> (f64, f64, u8) {
        if x < p.inverse_x_min || x > p.inverse_x_max || y < p.inverse_y_min || y > p.inverse_y_max
        {
            return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
        }
        let mut gaussian_latitude = (y * p.y_unit_to_metre - p.false_northing_metres)
            * p.normalized_per_metre
            + p.origin_meridian;
        let mut normalized_easting =
            (x * p.x_unit_to_metre - p.false_easting_metres) * p.normalized_per_metre;
        if !gaussian_latitude.is_finite() || !normalized_easting.is_finite() {
            return (f64::NAN, f64::NAN, ROW_NUMERICAL_FAILURE);
        }
        if normalized_easting.abs() > p.normalized_easting_limit {
            return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
        }

        let (sin_argument_real, cos_argument_real) = tmerc_sincos(2.0 * gaussian_latitude);
        let exponential = (2.0 * normalized_easting).exp();
        let half_inverse = 0.5 / exponential;
        let corrections = tmerc_clenshaw_complex(
            &p.ellipsoidal_to_spherical,
            sin_argument_real,
            cos_argument_real,
            0.5 * exponential - half_inverse,
            0.5 * exponential + half_inverse,
        );
        gaussian_latitude += corrections.0;
        normalized_easting += corrections.1;

        let (sin_gaussian_latitude, cos_gaussian_latitude) = tmerc_sincos(gaussian_latitude);
        let sinh_easting = tmerc_narrow_sinh(normalized_easting);
        let longitude_delta = libm::atan2(sinh_easting, cos_gaussian_latitude);
        let modulus = tmerc_fma(
            sinh_easting,
            sinh_easting,
            cos_gaussian_latitude * cos_gaussian_latitude,
        )
        .sqrt();
        gaussian_latitude = libm::atan2(sin_gaussian_latitude, modulus);
        let temporary = 2.0 * modulus / (sinh_easting * sinh_easting + 1.0);
        let latitude_radians = tmerc_gatg(
            &p.gaussian_to_geodetic,
            gaussian_latitude,
            temporary * modulus - 1.0,
            sin_gaussian_latitude * temporary,
        );
        let delta_degrees = tmerc_snap_boundary(
            longitude_delta * RADIANS_TO_DEGREES,
            p.forward_delta_longitude_min_degrees,
            p.forward_delta_longitude_max_degrees,
        );
        let latitude = tmerc_snap_boundary(
            latitude_radians * RADIANS_TO_DEGREES,
            p.forward_latitude_min_degrees,
            p.forward_latitude_max_degrees,
        );
        if delta_degrees < p.forward_delta_longitude_min_degrees
            || delta_degrees > p.forward_delta_longitude_max_degrees
            || latitude < p.forward_latitude_min_degrees
            || latitude > p.forward_latitude_max_degrees
        {
            return (f64::NAN, f64::NAN, ROW_OUT_OF_DOMAIN);
        }
        let longitude = tmerc_snap_boundary(
            delta_degrees + p.central_meridian_degrees,
            p.forward_longitude_min_degrees,
            p.forward_longitude_max_degrees,
        );
        (longitude, latitude, ROW_OK)
    }

    #[kernel]
    pub fn tmerc_forward(
        input_x: &[f64],
        input_y: &[f64],
        mut output_x: DisjointSlice<f64>,
        mut output_y: DisjointSlice<f64>,
        mut status: DisjointSlice<u8>,
        parameters: TmercForwardParameters,
    ) {
        let row = thread::index_1d().get();
        if row >= input_x.len() {
            return;
        }
        let first = input_x[row];
        let second = input_y[row];
        let result = if !first.is_finite() || !second.is_finite() {
            (f64::NAN, f64::NAN, ROW_INVALID_INPUT)
        } else {
            tmerc_forward_row(first, second, parameters)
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

    #[kernel]
    pub fn tmerc_inverse(
        input_x: &[f64],
        input_y: &[f64],
        mut output_x: DisjointSlice<f64>,
        mut output_y: DisjointSlice<f64>,
        mut status: DisjointSlice<u8>,
        parameters: TmercInverseParameters,
    ) {
        let row = thread::index_1d().get();
        if row >= input_x.len() {
            return;
        }
        let first = input_x[row];
        let second = input_y[row];
        let result = if !first.is_finite() || !second.is_finite() {
            (f64::NAN, f64::NAN, ROW_INVALID_INPUT)
        } else {
            tmerc_inverse_row(first, second, parameters)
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

    const CUSTOM_TMERC: &str = "+proj=tmerc +lat_0=10.25 +lon_0=93.25 +k=0.9999428 +x_0=304800 +y_0=304800 +datum=WGS84 +units=ft +type=crs";

    #[test]
    fn canonical_plans_unpack_into_direction_specific_parameters() {
        for (source, target) in [
            ("EPSG:4326", "EPSG:7777"),
            ("EPSG:4326", "EPSG:8035"),
            ("EPSG:4326", CUSTOM_TMERC),
        ] {
            for (from, to, forward) in [(source, target, true), (target, source, false)] {
                let plan = cugeo_proj::Plan::from_crs(from, to, None).unwrap();
                let stages = plan.experimental_cuda_stages().unwrap();
                assert_eq!(stages.len(), 1);
                let selected = TmercPlan::from_wire(&stages[0]).unwrap();
                assert_eq!(matches!(selected, TmercPlan::Forward(_)), forward);
            }
        }
    }
}
