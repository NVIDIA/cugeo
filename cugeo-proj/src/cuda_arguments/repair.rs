// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::cuda_arguments::DomainBounds;
use crate::generated::cuda_argument_layouts::{slot, variant};
use crate::operation::{CudaPlanWire, Method};
use crate::plan::Direction;
use crate::{Error, Result};

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ObliqueStereographicVariant {
    Wgs84 = variant::oblique_stereographic::WGS84,
    Amersfoort = variant::oblique_stereographic::AMERSFOORT,
}

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WinkelTripelVariant {
    SphericalAnalyticJacobian = variant::winkel_tripel::SPHERICAL_ANALYTIC_JACOBIAN,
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
pub(crate) struct ObliqueStereographicParameters {
    pub semi_major_metres: f64,
    pub eccentricity: f64,
    pub scale_factor: f64,
    pub central_meridian_radians: f64,
    pub false_easting_metres: f64,
    pub false_northing_metres: f64,
    pub gauss_multiplier: f64,
    pub inverse_gauss_multiplier: f64,
    pub normalized_gauss_radius: f64,
    pub twice_normalized_gauss_radius: f64,
    pub log_origin_constant: f64,
    pub sine_conformal_origin: f64,
    pub cosine_conformal_origin: f64,
    pub domain: DomainBounds,
    pub maximum_projected_radius_metres: f64,
    pub projected_residual_budget_metres: f64,
    pub geographic_correction_budget_metres: f64,
    pub variant: ObliqueStereographicVariant,
}

impl ObliqueStereographicParameters {
    pub(crate) fn pack(self, direction: Direction) -> Result<CudaPlanWire> {
        ensure(
            direction,
            &[
                self.semi_major_metres,
                self.eccentricity,
                self.scale_factor,
                self.central_meridian_radians,
                self.false_easting_metres,
                self.false_northing_metres,
                self.gauss_multiplier,
                self.inverse_gauss_multiplier,
                self.normalized_gauss_radius,
                self.twice_normalized_gauss_radius,
                self.log_origin_constant,
                self.sine_conformal_origin,
                self.cosine_conformal_origin,
                self.maximum_projected_radius_metres,
                self.projected_residual_budget_metres,
                self.geographic_correction_budget_metres,
            ],
            self.domain,
            "oblique stereographic",
        )?;
        let mut wire = CudaPlanWire::new(Method::ObliqueStereographic, direction as u32);
        wire.variant = self.variant as u32;
        let p = &mut wire.parameters;
        p[slot::oblique_stereographic::SEMI_MAJOR_METRES] = self.semi_major_metres;
        p[slot::oblique_stereographic::ECCENTRICITY] = self.eccentricity;
        p[slot::oblique_stereographic::SCALE_FACTOR] = self.scale_factor;
        p[slot::oblique_stereographic::CENTRAL_MERIDIAN_RADIANS] = self.central_meridian_radians;
        p[slot::oblique_stereographic::FALSE_EASTING_METRES] = self.false_easting_metres;
        p[slot::oblique_stereographic::FALSE_NORTHING_METRES] = self.false_northing_metres;
        p[slot::oblique_stereographic::GAUSS_MULTIPLIER] = self.gauss_multiplier;
        p[slot::oblique_stereographic::INVERSE_GAUSS_MULTIPLIER] = self.inverse_gauss_multiplier;
        p[slot::oblique_stereographic::NORMALIZED_GAUSS_RADIUS] = self.normalized_gauss_radius;
        p[slot::oblique_stereographic::TWICE_NORMALIZED_GAUSS_RADIUS] =
            self.twice_normalized_gauss_radius;
        p[slot::oblique_stereographic::LOG_ORIGIN_CONSTANT] = self.log_origin_constant;
        p[slot::oblique_stereographic::SINE_CONFORMAL_ORIGIN] = self.sine_conformal_origin;
        p[slot::oblique_stereographic::COSINE_CONFORMAL_ORIGIN] = self.cosine_conformal_origin;
        p[slot::oblique_stereographic::FORWARD_LONGITUDE_MIN_DEGREES] =
            self.domain.longitude_degrees.0;
        p[slot::oblique_stereographic::FORWARD_LONGITUDE_MAX_DEGREES] =
            self.domain.longitude_degrees.1;
        p[slot::oblique_stereographic::FORWARD_LATITUDE_MIN_DEGREES] =
            self.domain.latitude_degrees.0;
        p[slot::oblique_stereographic::FORWARD_LATITUDE_MAX_DEGREES] =
            self.domain.latitude_degrees.1;
        p[slot::oblique_stereographic::INVERSE_X_MIN_METRES] = self.domain.projected_x.0;
        p[slot::oblique_stereographic::INVERSE_X_MAX_METRES] = self.domain.projected_x.1;
        p[slot::oblique_stereographic::INVERSE_Y_MIN_METRES] = self.domain.projected_y.0;
        p[slot::oblique_stereographic::INVERSE_Y_MAX_METRES] = self.domain.projected_y.1;
        p[slot::oblique_stereographic::MAXIMUM_PROJECTED_RADIUS_METRES] =
            self.maximum_projected_radius_metres;
        p[slot::oblique_stereographic::PROJECTED_RESIDUAL_BUDGET_METRES] =
            self.projected_residual_budget_metres;
        p[slot::oblique_stereographic::GEOGRAPHIC_CORRECTION_BUDGET_METRES] =
            self.geographic_correction_budget_metres;
        // Both registered profiles use the same EPSG:9809 algorithm. The wire
        // variant identifies the immutable profile without changing this
        // established algorithm slot.
        p[slot::oblique_stereographic::ALGORITHM_VARIANT] = 0.0;
        Ok(wire)
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct WinkelTripelParameters {
    pub radius_metres: f64,
    pub standard_parallel_radians: f64,
    pub cosine_standard_parallel: f64,
    pub central_meridian_radians: f64,
    pub false_easting_metres: f64,
    pub false_northing_metres: f64,
    pub domain: DomainBounds,
    pub projected_residual_budget_metres: f64,
    pub geographic_correction_budget_metres: f64,
    pub minimum_relative_determinant: f64,
    pub series_alpha_squared: f64,
    pub variant: WinkelTripelVariant,
}

impl WinkelTripelParameters {
    pub(crate) fn pack(self, direction: Direction) -> Result<CudaPlanWire> {
        ensure(
            direction,
            &[
                self.radius_metres,
                self.standard_parallel_radians,
                self.cosine_standard_parallel,
                self.central_meridian_radians,
                self.false_easting_metres,
                self.false_northing_metres,
                self.projected_residual_budget_metres,
                self.geographic_correction_budget_metres,
                self.minimum_relative_determinant,
                self.series_alpha_squared,
            ],
            self.domain,
            "Winkel Tripel",
        )?;
        let mut wire = CudaPlanWire::new(Method::WinkelTripel, direction as u32);
        let p = &mut wire.parameters;
        p[slot::winkel_tripel::RADIUS_METRES] = self.radius_metres;
        p[slot::winkel_tripel::STANDARD_PARALLEL_RADIANS] = self.standard_parallel_radians;
        p[slot::winkel_tripel::COSINE_STANDARD_PARALLEL] = self.cosine_standard_parallel;
        p[slot::winkel_tripel::CENTRAL_MERIDIAN_RADIANS] = self.central_meridian_radians;
        p[slot::winkel_tripel::FALSE_EASTING_METRES] = self.false_easting_metres;
        p[slot::winkel_tripel::FALSE_NORTHING_METRES] = self.false_northing_metres;
        p[slot::winkel_tripel::FORWARD_LONGITUDE_MIN_DEGREES] = self.domain.longitude_degrees.0;
        p[slot::winkel_tripel::FORWARD_LONGITUDE_MAX_DEGREES] = self.domain.longitude_degrees.1;
        p[slot::winkel_tripel::FORWARD_LATITUDE_MIN_DEGREES] = self.domain.latitude_degrees.0;
        p[slot::winkel_tripel::FORWARD_LATITUDE_MAX_DEGREES] = self.domain.latitude_degrees.1;
        p[slot::winkel_tripel::INVERSE_X_MIN_METRES] = self.domain.projected_x.0;
        p[slot::winkel_tripel::INVERSE_X_MAX_METRES] = self.domain.projected_x.1;
        p[slot::winkel_tripel::INVERSE_Y_MIN_METRES] = self.domain.projected_y.0;
        p[slot::winkel_tripel::INVERSE_Y_MAX_METRES] = self.domain.projected_y.1;
        p[slot::winkel_tripel::PROJECTED_RESIDUAL_BUDGET_METRES] =
            self.projected_residual_budget_metres;
        p[slot::winkel_tripel::GEOGRAPHIC_CORRECTION_BUDGET_METRES] =
            self.geographic_correction_budget_metres;
        p[slot::winkel_tripel::MINIMUM_RELATIVE_DETERMINANT] = self.minimum_relative_determinant;
        p[slot::winkel_tripel::SERIES_ALPHA_SQUARED] = self.series_alpha_squared;
        p[slot::winkel_tripel::ALGORITHM_VARIANT] = self.variant as u32 as f64;
        Ok(wire)
    }
}
