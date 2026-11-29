// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::cuda_arguments::DomainBounds;
use crate::generated::cuda_argument_layouts::{slot, variant};
use crate::operation::{CudaPlanWire, Method};
use crate::plan::Direction;
use crate::{Error, Result};

fn valid_method_direction(method: Method, methods: &[Method], direction: Direction) -> bool {
    direction != Direction::Composition && methods.contains(&method)
}

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AzimuthalProfile {
    Generic = variant::azimuthal_equidistant_profile::GENERIC,
    AeqdEquatorial = variant::azimuthal_equidistant_profile::EQUATORIAL_AUTHALIC_SPHERE,
    AeqdOblique = variant::azimuthal_equidistant_profile::OBLIQUE_AUTHALIC_SPHERE,
    AeqdNorthPolar = variant::azimuthal_equidistant_profile::NORTH_POLAR_AUTHALIC_SPHERE,
    AeqdSouthPolar = variant::azimuthal_equidistant_profile::SOUTH_POLAR_AUTHALIC_SPHERE,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct AzimuthalParameters {
    pub method: Method,
    pub profile: AzimuthalProfile,
    pub radius_metres: f64,
    pub sine_origin_latitude: f64,
    pub cosine_origin_latitude: f64,
    pub central_meridian_radians: f64,
    pub false_easting_metres: f64,
    pub false_northing_metres: f64,
    pub domain: DomainBounds,
    pub eccentricity_squared: f64,
    pub inverse_radius: f64,
    pub forward_minimum_cosine_c: f64,
    pub inverse_minimum_cosine_latitude_squared: f64,
    pub inverse_maximum_normalized_radius: f64,
}

impl AzimuthalParameters {
    pub(crate) fn pack(self, direction: Direction) -> Result<CudaPlanWire> {
        if !valid_method_direction(
            self.method,
            &[
                Method::Orthographic,
                Method::Gnomonic,
                Method::AzimuthalEquidistant,
            ],
            direction,
        ) || ![
            self.radius_metres,
            self.sine_origin_latitude,
            self.cosine_origin_latitude,
            self.central_meridian_radians,
            self.false_easting_metres,
            self.false_northing_metres,
            self.eccentricity_squared,
            self.inverse_radius,
            self.forward_minimum_cosine_c,
            self.inverse_minimum_cosine_latitude_squared,
            self.inverse_maximum_normalized_radius,
        ]
        .iter()
        .all(|value| value.is_finite())
            || self.radius_metres <= 0.0
            || !self.domain.is_valid()
        {
            return Err(Error::InvalidArgument(
                "invalid azimuthal CUDA parameters".into(),
            ));
        }
        let mut wire = CudaPlanWire::new(self.method, direction as u32);
        wire.variant = self.profile as u32;
        let p = &mut wire.parameters;
        p[slot::azimuthal::RADIUS_METRES] = self.radius_metres;
        p[slot::azimuthal::SINE_ORIGIN_LATITUDE] = self.sine_origin_latitude;
        p[slot::azimuthal::COSINE_ORIGIN_LATITUDE] = self.cosine_origin_latitude;
        p[slot::azimuthal::CENTRAL_MERIDIAN_RADIANS] = self.central_meridian_radians;
        p[slot::azimuthal::FALSE_EASTING_METRES] = self.false_easting_metres;
        p[slot::azimuthal::FALSE_NORTHING_METRES] = self.false_northing_metres;
        p[slot::azimuthal::FORWARD_LONGITUDE_MIN_DEGREES] = self.domain.longitude_degrees.0;
        p[slot::azimuthal::FORWARD_LONGITUDE_MAX_DEGREES] = self.domain.longitude_degrees.1;
        p[slot::azimuthal::FORWARD_LATITUDE_MIN_DEGREES] = self.domain.latitude_degrees.0;
        p[slot::azimuthal::FORWARD_LATITUDE_MAX_DEGREES] = self.domain.latitude_degrees.1;
        p[slot::azimuthal::INVERSE_X_MIN_METRES] = self.domain.projected_x.0;
        p[slot::azimuthal::INVERSE_X_MAX_METRES] = self.domain.projected_x.1;
        p[slot::azimuthal::INVERSE_Y_MIN_METRES] = self.domain.projected_y.0;
        p[slot::azimuthal::INVERSE_Y_MAX_METRES] = self.domain.projected_y.1;
        p[slot::azimuthal::ECCENTRICITY_SQUARED] = self.eccentricity_squared;
        p[slot::azimuthal::INVERSE_RADIUS] = self.inverse_radius;
        p[slot::azimuthal::FORWARD_MINIMUM_COSINE_C] = self.forward_minimum_cosine_c;
        p[slot::azimuthal::INVERSE_MINIMUM_COSINE_LATITUDE_SQUARED] =
            self.inverse_minimum_cosine_latitude_squared;
        p[slot::azimuthal::INVERSE_MAXIMUM_NORMALIZED_RADIUS] =
            self.inverse_maximum_normalized_radius;
        Ok(wire)
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct RobinsonParameters {
    pub radius_metres: f64,
    pub central_meridian_radians: f64,
    pub false_easting_metres: f64,
    pub false_northing_metres: f64,
    pub domain: DomainBounds,
}

impl RobinsonParameters {
    pub(crate) fn pack(self, direction: Direction) -> Result<CudaPlanWire> {
        if direction == Direction::Composition
            || ![
                self.radius_metres,
                self.central_meridian_radians,
                self.false_easting_metres,
                self.false_northing_metres,
            ]
            .iter()
            .all(|value| value.is_finite())
            || self.radius_metres <= 0.0
            || !self.domain.is_valid()
        {
            return Err(Error::InvalidArgument(
                "invalid Robinson CUDA parameters".into(),
            ));
        }
        let mut wire = CudaPlanWire::new(Method::Robinson, direction as u32);
        let p = &mut wire.parameters;
        p[slot::robinson::RADIUS_METRES] = self.radius_metres;
        p[slot::robinson::CENTRAL_MERIDIAN_RADIANS] = self.central_meridian_radians;
        p[slot::robinson::FALSE_EASTING_METRES] = self.false_easting_metres;
        p[slot::robinson::FALSE_NORTHING_METRES] = self.false_northing_metres;
        p[slot::robinson::FORWARD_LONGITUDE_MIN_DEGREES] = self.domain.longitude_degrees.0;
        p[slot::robinson::FORWARD_LONGITUDE_MAX_DEGREES] = self.domain.longitude_degrees.1;
        p[slot::robinson::FORWARD_LATITUDE_MIN_DEGREES] = self.domain.latitude_degrees.0;
        p[slot::robinson::FORWARD_LATITUDE_MAX_DEGREES] = self.domain.latitude_degrees.1;
        p[slot::robinson::INVERSE_X_MIN_METRES] = self.domain.projected_x.0;
        p[slot::robinson::INVERSE_X_MAX_METRES] = self.domain.projected_x.1;
        p[slot::robinson::INVERSE_Y_MIN_METRES] = self.domain.projected_y.0;
        p[slot::robinson::INVERSE_Y_MAX_METRES] = self.domain.projected_y.1;
        Ok(wire)
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct SinusoidalParameters {
    pub semi_major_metres: f64,
    pub eccentricity_squared: f64,
    pub meridional_coefficients: [f64; 8],
    pub normalized_meridional_pole: f64,
    pub central_meridian_radians: f64,
    pub false_easting_metres: f64,
    pub false_northing_metres: f64,
    pub domain: DomainBounds,
}

impl SinusoidalParameters {
    pub(crate) fn pack(self, direction: Direction) -> Result<CudaPlanWire> {
        if direction == Direction::Composition
            || ![
                self.semi_major_metres,
                self.eccentricity_squared,
                self.normalized_meridional_pole,
                self.central_meridian_radians,
                self.false_easting_metres,
                self.false_northing_metres,
            ]
            .iter()
            .chain(self.meridional_coefficients.iter())
            .all(|value| value.is_finite())
            || self.semi_major_metres <= 0.0
            || !self.domain.is_valid()
        {
            return Err(Error::InvalidArgument(
                "invalid sinusoidal CUDA parameters".into(),
            ));
        }
        let mut wire = CudaPlanWire::new(Method::Sinusoidal, direction as u32);
        let p = &mut wire.parameters;
        p[slot::sinusoidal::SEMI_MAJOR_METRES] = self.semi_major_metres;
        p[slot::sinusoidal::ECCENTRICITY_SQUARED] = self.eccentricity_squared;
        p[slot::sinusoidal::MERIDIONAL_COEFFICIENT_0..=slot::sinusoidal::MERIDIONAL_COEFFICIENT_7]
            .copy_from_slice(&self.meridional_coefficients);
        p[slot::sinusoidal::NORMALIZED_MERIDIONAL_POLE] = self.normalized_meridional_pole;
        p[slot::sinusoidal::CENTRAL_MERIDIAN_RADIANS] = self.central_meridian_radians;
        p[slot::sinusoidal::FALSE_EASTING_METRES] = self.false_easting_metres;
        p[slot::sinusoidal::FALSE_NORTHING_METRES] = self.false_northing_metres;
        p[slot::sinusoidal::FORWARD_LONGITUDE_MIN_DEGREES] = self.domain.longitude_degrees.0;
        p[slot::sinusoidal::FORWARD_LONGITUDE_MAX_DEGREES] = self.domain.longitude_degrees.1;
        p[slot::sinusoidal::FORWARD_LATITUDE_MIN_DEGREES] = self.domain.latitude_degrees.0;
        p[slot::sinusoidal::FORWARD_LATITUDE_MAX_DEGREES] = self.domain.latitude_degrees.1;
        p[slot::sinusoidal::INVERSE_X_MIN_METRES] = self.domain.projected_x.0;
        p[slot::sinusoidal::INVERSE_X_MAX_METRES] = self.domain.projected_x.1;
        p[slot::sinusoidal::INVERSE_Y_MIN_METRES] = self.domain.projected_y.0;
        p[slot::sinusoidal::INVERSE_Y_MAX_METRES] = self.domain.projected_y.1;
        Ok(wire)
    }
}

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WorldProfile {
    Generic = variant::mollweide_profile::GENERIC,
    RegisteredMollweide = variant::mollweide_profile::REGISTERED_AUTHALIC_SPHERE,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct WorldParameters {
    pub method: Method,
    pub profile: WorldProfile,
    pub semi_major_or_radius_metres: f64,
    pub eccentricity: f64,
    pub eccentricity_squared: f64,
    pub authalic_q_at_pole: f64,
    pub authalic_radius_ratio: f64,
    pub central_meridian_radians: f64,
    pub false_easting_metres: f64,
    pub false_northing_metres: f64,
    pub domain: DomainBounds,
}

impl WorldParameters {
    pub(crate) fn pack(self, direction: Direction) -> Result<CudaPlanWire> {
        if !valid_method_direction(
            self.method,
            &[
                Method::EqualEarth,
                Method::Mollweide,
                Method::EckertIv,
                Method::EckertVi,
                Method::NaturalEarth,
            ],
            direction,
        ) || ![
            self.semi_major_or_radius_metres,
            self.eccentricity,
            self.eccentricity_squared,
            self.authalic_q_at_pole,
            self.authalic_radius_ratio,
            self.central_meridian_radians,
            self.false_easting_metres,
            self.false_northing_metres,
        ]
        .iter()
        .all(|value| value.is_finite())
            || self.semi_major_or_radius_metres <= 0.0
            || !self.domain.is_valid()
        {
            return Err(Error::InvalidArgument(
                "invalid world CUDA parameters".into(),
            ));
        }
        let mut wire = CudaPlanWire::new(self.method, direction as u32);
        wire.variant = self.profile as u32;
        let p = &mut wire.parameters;
        p[slot::world::SEMI_MAJOR_OR_RADIUS_METRES] = self.semi_major_or_radius_metres;
        p[slot::world::ECCENTRICITY] = self.eccentricity;
        p[slot::world::ECCENTRICITY_SQUARED] = self.eccentricity_squared;
        p[slot::world::AUTHALIC_Q_AT_POLE] = self.authalic_q_at_pole;
        p[slot::world::AUTHALIC_RADIUS_RATIO] = self.authalic_radius_ratio;
        p[slot::world::CENTRAL_MERIDIAN_RADIANS] = self.central_meridian_radians;
        p[slot::world::FALSE_EASTING_METRES] = self.false_easting_metres;
        p[slot::world::FALSE_NORTHING_METRES] = self.false_northing_metres;
        p[slot::world::FORWARD_LONGITUDE_MIN_DEGREES] = self.domain.longitude_degrees.0;
        p[slot::world::FORWARD_LONGITUDE_MAX_DEGREES] = self.domain.longitude_degrees.1;
        p[slot::world::FORWARD_LATITUDE_MIN_DEGREES] = self.domain.latitude_degrees.0;
        p[slot::world::FORWARD_LATITUDE_MAX_DEGREES] = self.domain.latitude_degrees.1;
        p[slot::world::INVERSE_X_MIN_METRES] = self.domain.projected_x.0;
        p[slot::world::INVERSE_X_MAX_METRES] = self.domain.projected_x.1;
        p[slot::world::INVERSE_Y_MIN_METRES] = self.domain.projected_y.0;
        p[slot::world::INVERSE_Y_MAX_METRES] = self.domain.projected_y.1;
        Ok(wire)
    }
}
