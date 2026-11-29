// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::cuda_arguments::DomainBounds;
use crate::generated::cuda_argument_layouts::{slot, variant};
use crate::operation::{CudaPlanWire, Method};
use crate::plan::Direction;
use crate::{Error, Result};

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ObliqueMercatorVariant {
    A = variant::oblique_mercator::VARIANT_A,
    B = variant::oblique_mercator::VARIANT_B,
}

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum KrovakOrientation {
    Regular = variant::krovak_orientation::REGULAR,
    NorthOriented = variant::krovak_orientation::NORTH_ORIENTED,
}

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GeostationarySweep {
    X = variant::geostationary_sweep::X,
    Y = variant::geostationary_sweep::Y,
}

fn ensure(direction: Direction, values: &[f64], domain: DomainBounds, name: &str) -> Result<()> {
    if direction == Direction::Composition
        || values.iter().any(|value| !value.is_finite())
        || !domain.is_valid()
    {
        return Err(Error::InvalidArgument(format!(
            "invalid {name} CUDA parameters"
        )));
    }
    Ok(())
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct ObliqueMercatorParameters {
    pub semi_major_metres: f64,
    pub eccentricity: f64,
    pub b: f64,
    pub normalized_a: f64,
    pub h: f64,
    pub sine_gamma_zero: f64,
    pub cosine_gamma_zero: f64,
    pub sine_gamma_c: f64,
    pub cosine_gamma_c: f64,
    pub u_offset: f64,
    pub adjusted_central_meridian_radians: f64,
    pub false_easting_metres: f64,
    pub false_northing_metres: f64,
    pub variant: ObliqueMercatorVariant,
    pub azimuth_initial_line_radians: f64,
    pub rectified_grid_angle_radians: f64,
    pub domain: DomainBounds,
}

impl ObliqueMercatorParameters {
    pub(crate) fn pack(self, direction: Direction) -> Result<CudaPlanWire> {
        ensure(
            direction,
            &[
                self.semi_major_metres,
                self.eccentricity,
                self.b,
                self.normalized_a,
                self.h,
                self.sine_gamma_zero,
                self.cosine_gamma_zero,
                self.sine_gamma_c,
                self.cosine_gamma_c,
                self.u_offset,
                self.adjusted_central_meridian_radians,
                self.false_easting_metres,
                self.false_northing_metres,
                self.azimuth_initial_line_radians,
                self.rectified_grid_angle_radians,
            ],
            self.domain,
            "oblique Mercator",
        )?;
        let mut wire = CudaPlanWire::new(Method::ObliqueMercator, direction as u32);
        wire.variant = self.variant as u32;
        let p = &mut wire.parameters;
        p[slot::oblique_mercator::SEMI_MAJOR_METRES] = self.semi_major_metres;
        p[slot::oblique_mercator::ECCENTRICITY] = self.eccentricity;
        p[slot::oblique_mercator::B] = self.b;
        p[slot::oblique_mercator::NORMALIZED_A] = self.normalized_a;
        p[slot::oblique_mercator::H] = self.h;
        p[slot::oblique_mercator::SINE_GAMMA_ZERO] = self.sine_gamma_zero;
        p[slot::oblique_mercator::COSINE_GAMMA_ZERO] = self.cosine_gamma_zero;
        p[slot::oblique_mercator::SINE_GAMMA_C] = self.sine_gamma_c;
        p[slot::oblique_mercator::COSINE_GAMMA_C] = self.cosine_gamma_c;
        p[slot::oblique_mercator::U_OFFSET] = self.u_offset;
        p[slot::oblique_mercator::ADJUSTED_CENTRAL_MERIDIAN_RADIANS] =
            self.adjusted_central_meridian_radians;
        p[slot::oblique_mercator::FALSE_EASTING_METRES] = self.false_easting_metres;
        p[slot::oblique_mercator::FALSE_NORTHING_METRES] = self.false_northing_metres;
        p[slot::oblique_mercator::METHOD_VARIANT] = self.variant as u32 as f64;
        p[slot::oblique_mercator::AZIMUTH_INITIAL_LINE_RADIANS] = self.azimuth_initial_line_radians;
        p[slot::oblique_mercator::RECTIFIED_GRID_ANGLE_RADIANS] = self.rectified_grid_angle_radians;
        pack_oblique_domain(p, self.domain);
        Ok(wire)
    }
}

fn pack_oblique_domain(p: &mut [f64; 48], d: DomainBounds) {
    p[slot::oblique_mercator::FORWARD_LONGITUDE_MIN_DEGREES] = d.longitude_degrees.0;
    p[slot::oblique_mercator::FORWARD_LONGITUDE_MAX_DEGREES] = d.longitude_degrees.1;
    p[slot::oblique_mercator::FORWARD_LATITUDE_MIN_DEGREES] = d.latitude_degrees.0;
    p[slot::oblique_mercator::FORWARD_LATITUDE_MAX_DEGREES] = d.latitude_degrees.1;
    p[slot::oblique_mercator::INVERSE_X_MIN_METRES] = d.projected_x.0;
    p[slot::oblique_mercator::INVERSE_X_MAX_METRES] = d.projected_x.1;
    p[slot::oblique_mercator::INVERSE_Y_MIN_METRES] = d.projected_y.0;
    p[slot::oblique_mercator::INVERSE_Y_MAX_METRES] = d.projected_y.1;
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct KrovakParameters {
    pub semi_major_metres: f64,
    pub eccentricity: f64,
    pub b: f64,
    pub scale_factor: f64,
    pub cone_constant: f64,
    pub normalized_origin_radius: f64,
    pub tangent_half_p: f64,
    pub sine_alpha_c: f64,
    pub cosine_alpha_c: f64,
    pub central_meridian_radians: f64,
    pub x_offset_metres: f64,
    pub y_offset_metres: f64,
    pub orientation: KrovakOrientation,
    pub easting_axis_sign: f64,
    pub northing_axis_sign: f64,
    pub offset_convention: f64,
    pub domain: DomainBounds,
}

impl KrovakParameters {
    pub(crate) fn pack(self, direction: Direction) -> Result<CudaPlanWire> {
        ensure(
            direction,
            &[
                self.semi_major_metres,
                self.eccentricity,
                self.b,
                self.scale_factor,
                self.cone_constant,
                self.normalized_origin_radius,
                self.tangent_half_p,
                self.sine_alpha_c,
                self.cosine_alpha_c,
                self.central_meridian_radians,
                self.x_offset_metres,
                self.y_offset_metres,
                self.easting_axis_sign,
                self.northing_axis_sign,
                self.offset_convention,
            ],
            self.domain,
            "Krovak",
        )?;
        let mut wire = CudaPlanWire::new(Method::Krovak, direction as u32);
        wire.variant = self.orientation as u32;
        let p = &mut wire.parameters;
        p[slot::krovak::SEMI_MAJOR_METRES] = self.semi_major_metres;
        p[slot::krovak::ECCENTRICITY] = self.eccentricity;
        p[slot::krovak::B] = self.b;
        p[slot::krovak::SCALE_FACTOR] = self.scale_factor;
        p[slot::krovak::CONE_CONSTANT] = self.cone_constant;
        p[slot::krovak::NORMALIZED_ORIGIN_RADIUS] = self.normalized_origin_radius;
        p[slot::krovak::TANGENT_HALF_P] = self.tangent_half_p;
        p[slot::krovak::SINE_ALPHA_C] = self.sine_alpha_c;
        p[slot::krovak::COSINE_ALPHA_C] = self.cosine_alpha_c;
        p[slot::krovak::CENTRAL_MERIDIAN_RADIANS] = self.central_meridian_radians;
        p[slot::krovak::X_OFFSET_METRES] = self.x_offset_metres;
        p[slot::krovak::Y_OFFSET_METRES] = self.y_offset_metres;
        p[slot::krovak::ORIENTATION] = self.orientation as u32 as f64;
        p[slot::krovak::EASTING_AXIS_SIGN] = self.easting_axis_sign;
        p[slot::krovak::NORTHING_AXIS_SIGN] = self.northing_axis_sign;
        p[slot::krovak::OFFSET_CONVENTION] = self.offset_convention;
        p[slot::krovak::FORWARD_LONGITUDE_MIN_DEGREES] = self.domain.longitude_degrees.0;
        p[slot::krovak::FORWARD_LONGITUDE_MAX_DEGREES] = self.domain.longitude_degrees.1;
        p[slot::krovak::FORWARD_LATITUDE_MIN_DEGREES] = self.domain.latitude_degrees.0;
        p[slot::krovak::FORWARD_LATITUDE_MAX_DEGREES] = self.domain.latitude_degrees.1;
        p[slot::krovak::INVERSE_X_MIN_METRES] = self.domain.projected_x.0;
        p[slot::krovak::INVERSE_X_MAX_METRES] = self.domain.projected_x.1;
        p[slot::krovak::INVERSE_Y_MIN_METRES] = self.domain.projected_y.0;
        p[slot::krovak::INVERSE_Y_MAX_METRES] = self.domain.projected_y.1;
        Ok(wire)
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct GeostationaryParameters {
    pub semi_major_metres: f64,
    pub satellite_height_metres: f64,
    pub satellite_distance_metres: f64,
    pub equatorial_radius_squared: f64,
    pub polar_radius_squared: f64,
    pub central_meridian_radians: f64,
    pub false_easting_metres: f64,
    pub false_northing_metres: f64,
    pub sweep: GeostationarySweep,
    pub minimum_unit_vector_discriminant: f64,
    pub domain: DomainBounds,
}

impl GeostationaryParameters {
    pub(crate) fn pack(self, direction: Direction) -> Result<CudaPlanWire> {
        ensure(
            direction,
            &[
                self.semi_major_metres,
                self.satellite_height_metres,
                self.satellite_distance_metres,
                self.equatorial_radius_squared,
                self.polar_radius_squared,
                self.central_meridian_radians,
                self.false_easting_metres,
                self.false_northing_metres,
                self.minimum_unit_vector_discriminant,
            ],
            self.domain,
            "geostationary",
        )?;
        let mut wire = CudaPlanWire::new(Method::Geostationary, direction as u32);
        wire.variant = self.sweep as u32;
        let p = &mut wire.parameters;
        p[slot::geostationary::SEMI_MAJOR_METRES] = self.semi_major_metres;
        p[slot::geostationary::SATELLITE_HEIGHT_METRES] = self.satellite_height_metres;
        p[slot::geostationary::SATELLITE_DISTANCE_METRES] = self.satellite_distance_metres;
        p[slot::geostationary::EQUATORIAL_RADIUS_SQUARED] = self.equatorial_radius_squared;
        p[slot::geostationary::POLAR_RADIUS_SQUARED] = self.polar_radius_squared;
        p[slot::geostationary::CENTRAL_MERIDIAN_RADIANS] = self.central_meridian_radians;
        p[slot::geostationary::FALSE_EASTING_METRES] = self.false_easting_metres;
        p[slot::geostationary::FALSE_NORTHING_METRES] = self.false_northing_metres;
        p[slot::geostationary::SWEEP_AXIS] = self.sweep as u32 as f64;
        p[slot::geostationary::MINIMUM_UNIT_VECTOR_DISCRIMINANT] =
            self.minimum_unit_vector_discriminant;
        p[slot::geostationary::FORWARD_LONGITUDE_MIN_DEGREES] = self.domain.longitude_degrees.0;
        p[slot::geostationary::FORWARD_LONGITUDE_MAX_DEGREES] = self.domain.longitude_degrees.1;
        p[slot::geostationary::FORWARD_LATITUDE_MIN_DEGREES] = self.domain.latitude_degrees.0;
        p[slot::geostationary::FORWARD_LATITUDE_MAX_DEGREES] = self.domain.latitude_degrees.1;
        p[slot::geostationary::INVERSE_X_MIN_METRES] = self.domain.projected_x.0;
        p[slot::geostationary::INVERSE_X_MAX_METRES] = self.domain.projected_x.1;
        p[slot::geostationary::INVERSE_Y_MIN_METRES] = self.domain.projected_y.0;
        p[slot::geostationary::INVERSE_Y_MAX_METRES] = self.domain.projected_y.1;
        Ok(wire)
    }
}
