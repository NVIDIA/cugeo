// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::cuda_arguments::ordered_finite;
use crate::generated::cuda_argument_layouts::{slot, variant};
use crate::operation::{CudaPlanWire, Method};
use crate::plan::Direction;
use crate::{Error, Result};

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CylindricalProfile {
    Generic = variant::cylindrical_profile::GENERIC,
    MercatorVariantB = variant::cylindrical_profile::MERCATOR_VARIANT_B,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct CylindricalParameters {
    pub method: Method,
    pub profile: CylindricalProfile,
    pub semi_major_metres: f64,
    pub eccentricity: f64,
    pub scale_factor: f64,
    pub central_meridian_radians: f64,
    pub false_easting_metres: f64,
    pub false_northing_metres: f64,
    pub cosine_standard_parallel: f64,
    pub forward_longitude_degrees: (f64, f64),
    pub forward_latitude_degrees: (f64, f64),
    pub inverse_easting_metres: (f64, f64),
    pub inverse_northing_metres: (f64, f64),
    pub inverse_semi_major: f64,
    pub inverse_scale_factor: f64,
}

impl CylindricalParameters {
    pub fn pack(self, direction: Direction) -> Result<CudaPlanWire> {
        if direction == Direction::Composition
            || !matches!(
                self.method,
                Method::WebMercator | Method::Mercator | Method::EquidistantCylindrical
            )
            || !self.semi_major_metres.is_finite()
            || self.semi_major_metres <= 0.0
            || !self.eccentricity.is_finite()
            || !(0.0..1.0).contains(&self.eccentricity)
            || !self.scale_factor.is_finite()
            || self.scale_factor <= 0.0
            || !self.central_meridian_radians.is_finite()
            || !self.false_easting_metres.is_finite()
            || !self.false_northing_metres.is_finite()
            || !self.cosine_standard_parallel.is_finite()
            || !ordered_finite(self.forward_longitude_degrees)
            || !ordered_finite(self.forward_latitude_degrees)
            || !ordered_finite(self.inverse_easting_metres)
            || !ordered_finite(self.inverse_northing_metres)
            || !self.inverse_semi_major.is_finite()
            || self.inverse_semi_major <= 0.0
            || !self.inverse_scale_factor.is_finite()
            || self.inverse_scale_factor <= 0.0
        {
            return Err(Error::InvalidArgument(
                "invalid cylindrical CUDA parameters".into(),
            ));
        }
        let mut wire = CudaPlanWire::new(self.method, direction as u32);
        wire.variant = self.profile as u32;
        let p = &mut wire.parameters;
        p[slot::cylindrical::SEMI_MAJOR_METRES] = self.semi_major_metres;
        p[slot::cylindrical::ECCENTRICITY] = self.eccentricity;
        p[slot::cylindrical::SCALE_FACTOR] = self.scale_factor;
        p[slot::cylindrical::CENTRAL_MERIDIAN_RADIANS] = self.central_meridian_radians;
        p[slot::cylindrical::FALSE_EASTING_METRES] = self.false_easting_metres;
        p[slot::cylindrical::FALSE_NORTHING_METRES] = self.false_northing_metres;
        p[slot::cylindrical::COSINE_STANDARD_PARALLEL] = self.cosine_standard_parallel;
        p[slot::cylindrical::FORWARD_LONGITUDE_MIN_DEGREES] = self.forward_longitude_degrees.0;
        p[slot::cylindrical::FORWARD_LONGITUDE_MAX_DEGREES] = self.forward_longitude_degrees.1;
        p[slot::cylindrical::FORWARD_LATITUDE_MIN_DEGREES] = self.forward_latitude_degrees.0;
        p[slot::cylindrical::FORWARD_LATITUDE_MAX_DEGREES] = self.forward_latitude_degrees.1;
        p[slot::cylindrical::INVERSE_EASTING_MIN_METRES] = self.inverse_easting_metres.0;
        p[slot::cylindrical::INVERSE_EASTING_MAX_METRES] = self.inverse_easting_metres.1;
        p[slot::cylindrical::INVERSE_NORTHING_MIN_METRES] = self.inverse_northing_metres.0;
        p[slot::cylindrical::INVERSE_NORTHING_MAX_METRES] = self.inverse_northing_metres.1;
        p[slot::cylindrical::INVERSE_SEMI_MAJOR] = self.inverse_semi_major;
        p[slot::cylindrical::INVERSE_SCALE_FACTOR] = self.inverse_scale_factor;
        Ok(wire)
    }
}
