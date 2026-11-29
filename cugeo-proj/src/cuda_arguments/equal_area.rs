// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::cuda_arguments::DomainBounds;
use crate::generated::cuda_argument_layouts::{slot, variant};
use crate::operation::{CudaPlanWire, Method};
use crate::plan::Direction;
use crate::{Error, Result};

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LaeaMode {
    Oblique = variant::lambert_azimuthal_equal_area::OBLIQUE,
    Equatorial = variant::lambert_azimuthal_equal_area::EQUATORIAL,
    NorthPolar = variant::lambert_azimuthal_equal_area::NORTH_POLAR,
    SouthPolar = variant::lambert_azimuthal_equal_area::SOUTH_POLAR,
    CustomWgs84Oblique = variant::lambert_azimuthal_equal_area::CUSTOM_WGS84_OBLIQUE,
}

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AlbersProfile {
    Generic = variant::albers_equal_area_profile::GENERIC,
    Niwa = variant::albers_equal_area_profile::NIWA,
    CustomEllipsoidalNorth = variant::albers_equal_area_profile::CUSTOM_ELLIPSOIDAL_NORTH,
}

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CylindricalEqualAreaProfile {
    Generic = variant::cylindrical_equal_area_profile::GENERIC,
    Epsg6933 = variant::cylindrical_equal_area_profile::EPSG_6933,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct EqualAreaCommon {
    pub semi_major_metres: f64,
    pub eccentricity: f64,
    pub eccentricity_squared: f64,
    pub central_meridian_radians: f64,
    pub false_easting_metres: f64,
    pub false_northing_metres: f64,
    pub domain: DomainBounds,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum EqualAreaSetup {
    Albers {
        profile: AlbersProfile,
        cone_constant: f64,
        authalic_cone_constant: f64,
        normalized_origin_radius: f64,
        authalic_q_at_pole: f64,
        excluded_longitude_gap_degrees: Option<(f64, f64)>,
    },
    Cylindrical {
        profile: CylindricalEqualAreaProfile,
        authalic_q_at_pole: f64,
        standard_parallel_scale: f64,
    },
    LambertAzimuthal {
        mode: LaeaMode,
        normalized_authalic_radius: f64,
        axis_adjustment: f64,
        authalic_q_at_pole: f64,
        sine_authalic_origin_latitude: f64,
        cosine_authalic_origin_latitude: f64,
        geodetic_origin_latitude_radians: f64,
        authalic_origin_latitude_radians: f64,
    },
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct EqualAreaParameters {
    pub common: EqualAreaCommon,
    pub setup: EqualAreaSetup,
}

impl EqualAreaParameters {
    pub(crate) fn pack(self, direction: Direction) -> Result<CudaPlanWire> {
        let c = self.common;
        if direction == Direction::Composition
            || ![
                c.semi_major_metres,
                c.eccentricity,
                c.eccentricity_squared,
                c.central_meridian_radians,
                c.false_easting_metres,
                c.false_northing_metres,
            ]
            .iter()
            .all(|value| value.is_finite())
            || c.semi_major_metres <= 0.0
            || !c.domain.is_valid()
        {
            return Err(Error::InvalidArgument(
                "invalid equal-area CUDA parameters".into(),
            ));
        }
        match self.setup {
            EqualAreaSetup::Albers {
                profile,
                cone_constant,
                authalic_cone_constant,
                normalized_origin_radius,
                authalic_q_at_pole,
                excluded_longitude_gap_degrees,
            } => {
                let values = [
                    cone_constant,
                    authalic_cone_constant,
                    normalized_origin_radius,
                    authalic_q_at_pole,
                ];
                if values.iter().any(|value| !value.is_finite())
                    || excluded_longitude_gap_degrees
                        .is_some_and(|bounds| !bounds.0.is_finite() || !bounds.1.is_finite())
                {
                    return Err(Error::InvalidArgument("invalid Albers CUDA setup".into()));
                }
                let mut wire = CudaPlanWire::new(Method::AlbersEqualArea, direction as u32);
                wire.variant = profile as u32;
                pack_common_aea(&mut wire, c);
                let p = &mut wire.parameters;
                p[slot::equal_area_aea::CONE_CONSTANT] = cone_constant;
                p[slot::equal_area_aea::AUTHALIC_CONE_CONSTANT] = authalic_cone_constant;
                p[slot::equal_area_aea::NORMALIZED_ORIGIN_RADIUS] = normalized_origin_radius;
                p[slot::equal_area_aea::AUTHALIC_Q_AT_POLE] = authalic_q_at_pole;
                if let Some((upper, lower)) = excluded_longitude_gap_degrees {
                    p[slot::equal_area_aea::EXCLUDED_LONGITUDE_UPPER_DEGREES] = upper;
                    p[slot::equal_area_aea::EXCLUDED_LONGITUDE_LOWER_DEGREES] = lower;
                }
                Ok(wire)
            }
            EqualAreaSetup::Cylindrical {
                profile,
                authalic_q_at_pole,
                standard_parallel_scale,
            } => {
                if !authalic_q_at_pole.is_finite()
                    || !standard_parallel_scale.is_finite()
                    || standard_parallel_scale <= 0.0
                {
                    return Err(Error::InvalidArgument(
                        "invalid cylindrical equal-area CUDA setup".into(),
                    ));
                }
                let mut wire = CudaPlanWire::new(Method::CylindricalEqualArea, direction as u32);
                wire.variant = profile as u32;
                pack_common_cea(&mut wire, c);
                wire.parameters[slot::equal_area_cea::AUTHALIC_Q_AT_POLE] = authalic_q_at_pole;
                wire.parameters[slot::equal_area_cea::STANDARD_PARALLEL_SCALE] =
                    standard_parallel_scale;
                Ok(wire)
            }
            EqualAreaSetup::LambertAzimuthal {
                mode,
                normalized_authalic_radius,
                axis_adjustment,
                authalic_q_at_pole,
                sine_authalic_origin_latitude,
                cosine_authalic_origin_latitude,
                geodetic_origin_latitude_radians,
                authalic_origin_latitude_radians,
            } => {
                if [
                    normalized_authalic_radius,
                    axis_adjustment,
                    authalic_q_at_pole,
                    sine_authalic_origin_latitude,
                    cosine_authalic_origin_latitude,
                    geodetic_origin_latitude_radians,
                    authalic_origin_latitude_radians,
                ]
                .iter()
                .any(|value| !value.is_finite())
                {
                    return Err(Error::InvalidArgument(
                        "invalid Lambert azimuthal equal-area CUDA setup".into(),
                    ));
                }
                let mut wire =
                    CudaPlanWire::new(Method::LambertAzimuthalEqualArea, direction as u32);
                wire.variant = mode as u32;
                pack_common_laea(&mut wire, c);
                let p = &mut wire.parameters;
                p[slot::equal_area_laea::NORMALIZED_AUTHALIC_RADIUS] = normalized_authalic_radius;
                p[slot::equal_area_laea::AXIS_ADJUSTMENT] = axis_adjustment;
                p[slot::equal_area_laea::AUTHALIC_Q_AT_POLE] = authalic_q_at_pole;
                p[slot::equal_area_laea::SINE_AUTHALIC_ORIGIN_LATITUDE] =
                    sine_authalic_origin_latitude;
                p[slot::equal_area_laea::COSINE_AUTHALIC_ORIGIN_LATITUDE] =
                    cosine_authalic_origin_latitude;
                p[slot::equal_area_laea::GEODETIC_ORIGIN_LATITUDE_RADIANS] =
                    geodetic_origin_latitude_radians;
                p[slot::equal_area_laea::AUTHALIC_ORIGIN_LATITUDE_RADIANS] =
                    authalic_origin_latitude_radians;
                Ok(wire)
            }
        }
    }
}

macro_rules! pack_common {
    ($wire:expr, $c:expr, $layout:ident) => {{
        let p = &mut $wire.parameters;
        p[slot::$layout::SEMI_MAJOR_METRES] = $c.semi_major_metres;
        p[slot::$layout::ECCENTRICITY] = $c.eccentricity;
        p[slot::$layout::ECCENTRICITY_SQUARED] = $c.eccentricity_squared;
        p[slot::$layout::CENTRAL_MERIDIAN_RADIANS] = $c.central_meridian_radians;
        p[slot::$layout::FALSE_EASTING_METRES] = $c.false_easting_metres;
        p[slot::$layout::FALSE_NORTHING_METRES] = $c.false_northing_metres;
        p[slot::$layout::FORWARD_LONGITUDE_MIN_DEGREES] = $c.domain.longitude_degrees.0;
        p[slot::$layout::FORWARD_LONGITUDE_MAX_DEGREES] = $c.domain.longitude_degrees.1;
        p[slot::$layout::FORWARD_LATITUDE_MIN_DEGREES] = $c.domain.latitude_degrees.0;
        p[slot::$layout::FORWARD_LATITUDE_MAX_DEGREES] = $c.domain.latitude_degrees.1;
        p[slot::$layout::INVERSE_X_MIN_METRES] = $c.domain.projected_x.0;
        p[slot::$layout::INVERSE_X_MAX_METRES] = $c.domain.projected_x.1;
        p[slot::$layout::INVERSE_Y_MIN_METRES] = $c.domain.projected_y.0;
        p[slot::$layout::INVERSE_Y_MAX_METRES] = $c.domain.projected_y.1;
    }};
}

fn pack_common_aea(wire: &mut CudaPlanWire, common: EqualAreaCommon) {
    pack_common!(wire, common, equal_area_aea);
}

fn pack_common_cea(wire: &mut CudaPlanWire, common: EqualAreaCommon) {
    pack_common!(wire, common, equal_area_cea);
}

fn pack_common_laea(wire: &mut CudaPlanWire, common: EqualAreaCommon) {
    pack_common!(wire, common, equal_area_laea);
}
