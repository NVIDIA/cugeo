// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::cuda_arguments::DomainBounds;
use crate::generated::cuda_argument_layouts::{slot, variant};
use crate::operation::{CudaPlanWire, Method};
use crate::plan::Direction;
use crate::{Error, Result};

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LambertConformalConicSetup {
    OneStandardParallel = variant::lambert_conformal_conic_setup::ONE_STANDARD_PARALLEL,
    TwoStandardParallel = variant::lambert_conformal_conic_setup::TWO_STANDARD_PARALLEL,
}

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PolarStereographicSetup {
    VariantA = variant::polar_stereographic_setup::VARIANT_A,
    VariantB = variant::polar_stereographic_setup::VARIANT_B,
    VariantC = variant::polar_stereographic_setup::VARIANT_C,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct ConformalCommon {
    pub semi_major_metres: f64,
    pub eccentricity: f64,
    pub eccentricity_squared: f64,
    pub central_meridian_radians: f64,
    pub false_easting_metres: f64,
    pub false_northing_metres: f64,
    pub x_unit_to_metre: f64,
    pub y_unit_to_metre: f64,
    pub domain: DomainBounds,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum ConformalSetup {
    LambertConformalConic {
        cone_constant: f64,
        cone_scale_constant: f64,
        normalized_origin_radius: f64,
        scale_factor: f64,
        gaussian_to_geodetic: [f64; 6],
        setup: LambertConformalConicSetup,
    },
    PolarStereographic {
        normalized_polar_scale: f64,
        hemisphere_sign: f64,
        setup: PolarStereographicSetup,
    },
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct ConformalParameters {
    pub common: ConformalCommon,
    pub setup: ConformalSetup,
}

impl ConformalParameters {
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
                c.x_unit_to_metre,
                c.y_unit_to_metre,
            ]
            .iter()
            .all(|value| value.is_finite())
            || c.semi_major_metres <= 0.0
            || c.x_unit_to_metre == 0.0
            || c.y_unit_to_metre == 0.0
            || !c.domain.is_valid()
        {
            return Err(Error::InvalidArgument(
                "invalid conformal CUDA parameters".into(),
            ));
        }
        match self.setup {
            ConformalSetup::LambertConformalConic {
                cone_constant,
                cone_scale_constant,
                normalized_origin_radius,
                scale_factor,
                gaussian_to_geodetic,
                setup,
            } => {
                if ![
                    cone_constant,
                    cone_scale_constant,
                    normalized_origin_radius,
                    scale_factor,
                ]
                .iter()
                .chain(&gaussian_to_geodetic)
                .all(|value| value.is_finite())
                {
                    return Err(Error::InvalidArgument(
                        "invalid Lambert conformal conic CUDA setup".into(),
                    ));
                }
                let mut wire = CudaPlanWire::new(Method::LambertConformalConic, direction as u32);
                pack_lcc_common(&mut wire, c);
                let p = &mut wire.parameters;
                p[slot::conformal_lcc::CONE_CONSTANT] = cone_constant;
                p[slot::conformal_lcc::CONE_SCALE_CONSTANT] = cone_scale_constant;
                p[slot::conformal_lcc::NORMALIZED_ORIGIN_RADIUS] = normalized_origin_radius;
                p[slot::conformal_lcc::SCALE_FACTOR] = scale_factor;
                p[slot::conformal_lcc::SETUP_PROFILE] = setup as u32 as f64;
                for (index, coefficient) in gaussian_to_geodetic.into_iter().enumerate() {
                    p[slot::conformal_lcc::GAUSSIAN_TO_GEODETIC_0 + index] = coefficient;
                }
                Ok(wire)
            }
            ConformalSetup::PolarStereographic {
                normalized_polar_scale,
                hemisphere_sign,
                setup,
            } => {
                if !normalized_polar_scale.is_finite()
                    || normalized_polar_scale <= 0.0
                    || !hemisphere_sign.is_finite()
                {
                    return Err(Error::InvalidArgument(
                        "invalid polar stereographic CUDA setup".into(),
                    ));
                }
                let mut wire = CudaPlanWire::new(Method::PolarStereographic, direction as u32);
                pack_polar_common(&mut wire, c);
                let p = &mut wire.parameters;
                p[slot::conformal_polar::NORMALIZED_POLAR_SCALE] = normalized_polar_scale;
                p[slot::conformal_polar::HEMISPHERE_SIGN] = hemisphere_sign;
                p[slot::conformal_polar::SETUP_PROFILE] = setup as u32 as f64;
                Ok(wire)
            }
        }
    }
}

fn pack_lcc_common(wire: &mut CudaPlanWire, c: ConformalCommon) {
    let p = &mut wire.parameters;
    p[slot::conformal_lcc::SEMI_MAJOR_METRES] = c.semi_major_metres;
    p[slot::conformal_lcc::ECCENTRICITY] = c.eccentricity;
    p[slot::conformal_lcc::ECCENTRICITY_SQUARED] = c.eccentricity_squared;
    p[slot::conformal_lcc::CENTRAL_MERIDIAN_RADIANS] = c.central_meridian_radians;
    p[slot::conformal_lcc::FALSE_EASTING_METRES] = c.false_easting_metres;
    p[slot::conformal_lcc::FALSE_NORTHING_METRES] = c.false_northing_metres;
    p[slot::conformal_lcc::X_UNIT_TO_METRE] = c.x_unit_to_metre;
    p[slot::conformal_lcc::Y_UNIT_TO_METRE] = c.y_unit_to_metre;
    pack_domain_lcc(p, c.domain);
}

fn pack_domain_lcc(p: &mut [f64; 48], d: DomainBounds) {
    p[slot::conformal_lcc::FORWARD_LONGITUDE_MIN_DEGREES] = d.longitude_degrees.0;
    p[slot::conformal_lcc::FORWARD_LONGITUDE_MAX_DEGREES] = d.longitude_degrees.1;
    p[slot::conformal_lcc::FORWARD_LATITUDE_MIN_DEGREES] = d.latitude_degrees.0;
    p[slot::conformal_lcc::FORWARD_LATITUDE_MAX_DEGREES] = d.latitude_degrees.1;
    p[slot::conformal_lcc::INVERSE_X_MIN] = d.projected_x.0;
    p[slot::conformal_lcc::INVERSE_X_MAX] = d.projected_x.1;
    p[slot::conformal_lcc::INVERSE_Y_MIN] = d.projected_y.0;
    p[slot::conformal_lcc::INVERSE_Y_MAX] = d.projected_y.1;
}

fn pack_polar_common(wire: &mut CudaPlanWire, c: ConformalCommon) {
    let p = &mut wire.parameters;
    p[slot::conformal_polar::SEMI_MAJOR_METRES] = c.semi_major_metres;
    p[slot::conformal_polar::ECCENTRICITY] = c.eccentricity;
    p[slot::conformal_polar::ECCENTRICITY_SQUARED] = c.eccentricity_squared;
    p[slot::conformal_polar::CENTRAL_MERIDIAN_RADIANS] = c.central_meridian_radians;
    p[slot::conformal_polar::FALSE_EASTING_METRES] = c.false_easting_metres;
    p[slot::conformal_polar::FALSE_NORTHING_METRES] = c.false_northing_metres;
    p[slot::conformal_polar::X_UNIT_TO_METRE] = c.x_unit_to_metre;
    p[slot::conformal_polar::Y_UNIT_TO_METRE] = c.y_unit_to_metre;
    p[slot::conformal_polar::FORWARD_LONGITUDE_MIN_DEGREES] = c.domain.longitude_degrees.0;
    p[slot::conformal_polar::FORWARD_LONGITUDE_MAX_DEGREES] = c.domain.longitude_degrees.1;
    p[slot::conformal_polar::FORWARD_LATITUDE_MIN_DEGREES] = c.domain.latitude_degrees.0;
    p[slot::conformal_polar::FORWARD_LATITUDE_MAX_DEGREES] = c.domain.latitude_degrees.1;
    p[slot::conformal_polar::INVERSE_X_MIN] = c.domain.projected_x.0;
    p[slot::conformal_polar::INVERSE_X_MAX] = c.domain.projected_x.1;
    p[slot::conformal_polar::INVERSE_Y_MIN] = c.domain.projected_y.0;
    p[slot::conformal_polar::INVERSE_Y_MAX] = c.domain.projected_y.1;
}
