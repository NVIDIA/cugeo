// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The row domains of the spherical azimuthal kernels.

use super::{
    geographic_bound_failure, normalized_delta_longitude, physical_radial_domain, slot_bounds,
    Bounds, Rectangle,
};
use crate::generated::cuda_argument_layouts::{slot, variant};
use crate::lowering::ProjectionProfile;
use crate::operation::Method;
use crate::resolution::RowFailure;

const AEQD_MINIMUM_POLAR_RADIUS: f64 = 0.0031415926535897933;
const AEQD_MAXIMUM_ABSOLUTE_SINE_LATITUDE: f64 = 0.9999950652018582;
const CENTER_TOLERANCE_SQUARED: f64 = 1.0e-28;
// PROJ's tolerances: EPS10 of ortho, gnom and aeqd, and aeqd's antipode TOL.
const PROJ_EPS10: f64 = 1.0e-10;
const PROJ_AEQD_ANTIPODE_TOLERANCE: f64 = 1.0e-14;

/// The cause of a forward row whose central-angle cosine lies below the
/// qualified cap: PROJ's own rejection where its test holds (ortho's
/// cos(c) < -EPS10, gnom's cos(c) <= EPS10, the aeqd antipode), the
/// implementation limit otherwise. The CUDA kernel applies the same rule.
fn forward_cap_failure(method: Method, polar: bool, cos_c: f64) -> RowFailure {
    let rejected = match method {
        Method::Orthographic => true,
        Method::Gnomonic => cos_c <= PROJ_EPS10,
        _ if polar => cos_c <= -1.0,
        _ => cos_c + 1.0 < PROJ_AEQD_ANTIPODE_TOLERANCE,
    };
    if rejected {
        RowFailure::OutsideOperationDomain
    } else {
        RowFailure::OutsideImplementationLimits
    }
}

/// The cause of an inverse row beyond the qualified radius `rho` (in sphere
/// radii): PROJ's own rejection beyond ortho's unit disk or aeqd's pi, each
/// with EPS10; the implementation limit otherwise, and always for gnom, whose
/// inverse PROJ evaluates at any radius.
fn inverse_radius_failure(method: Method, rho: f64) -> RowFailure {
    let rejected = match method {
        Method::Orthographic => rho - 1.0 > PROJ_EPS10,
        Method::Gnomonic => false,
        _ => rho - std::f64::consts::PI > PROJ_EPS10,
    };
    if rejected {
        RowFailure::OutsideOperationDomain
    } else {
        RowFailure::OutsideImplementationLimits
    }
}

/// The qualified forward cap of the spherical azimuthal kernels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct AzimuthalForward {
    method: Method,
    rectangle: Rectangle,
    sine_origin_latitude: f64,
    cosine_origin_latitude: f64,
    central_meridian_radians: f64,
    minimum_cosine_c: f64,
}

impl AzimuthalForward {
    pub(super) fn new(profile: &ProjectionProfile) -> Self {
        use slot::azimuthal as az;
        let p = &profile
            .cuda
            .as_ref()
            .expect("non-fixed projection parameters")
            .parameters;
        Self {
            method: profile.method,
            rectangle: Rectangle {
                first: slot_bounds(
                    profile,
                    az::FORWARD_LONGITUDE_MIN_DEGREES,
                    az::FORWARD_LONGITUDE_MAX_DEGREES,
                ),
                second: slot_bounds(
                    profile,
                    az::FORWARD_LATITUDE_MIN_DEGREES,
                    az::FORWARD_LATITUDE_MAX_DEGREES,
                ),
            },
            sine_origin_latitude: p[az::SINE_ORIGIN_LATITUDE],
            cosine_origin_latitude: p[az::COSINE_ORIGIN_LATITUDE],
            central_meridian_radians: p[az::CENTRAL_MERIDIAN_RADIANS],
            minimum_cosine_c: p[az::FORWARD_MINIMUM_COSINE_C],
        }
    }

    pub(super) fn rejection(&self, longitude: f64, latitude: f64) -> Option<RowFailure> {
        if !self.rectangle.contains(longitude, latitude) {
            return Some(geographic_bound_failure(longitude, latitude));
        }
        let lam = normalized_delta_longitude(longitude, self.central_meridian_radians);
        let (sin_phi, cos_phi) = latitude.to_radians().sin_cos();
        let cos_c = self
            .sine_origin_latitude
            .mul_add(sin_phi, self.cosine_origin_latitude * (cos_phi * lam.cos()));
        let polar = self.cosine_origin_latitude == 0.0 && self.sine_origin_latitude.abs() == 1.0;
        (cos_c < self.minimum_cosine_c)
            .then(|| forward_cap_failure(self.method, polar, cos_c.clamp(-1.0, 1.0)))
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum AzimuthalPole {
    Orthographic,
    Gnomonic,
    EquidistantPolarOrigin,
    EquidistantSineLatitude,
    EquidistantScaled,
}

/// The qualified inverse disk and pole exclusion of the spherical azimuthal
/// kernels, in the arithmetic form each kernel variant evaluates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct AzimuthalInverse {
    method: Method,
    rectangle: Rectangle,
    false_easting_metres: f64,
    false_northing_metres: f64,
    inverse_radius: f64,
    pub(super) radial_limit_metres: f64,
    sine_origin_latitude: f64,
    cosine_origin_latitude: f64,
    minimum_cosine_latitude_squared: f64,
    pole: AzimuthalPole,
}

impl AzimuthalInverse {
    pub(super) fn new(profile: &ProjectionProfile) -> Self {
        use slot::azimuthal as az;
        use variant::azimuthal_equidistant_profile as aeqd;
        let p = &profile
            .cuda
            .as_ref()
            .expect("non-fixed projection parameters")
            .parameters;
        let rectangle = Rectangle {
            first: slot_bounds(profile, az::INVERSE_X_MIN_METRES, az::INVERSE_X_MAX_METRES),
            second: slot_bounds(profile, az::INVERSE_Y_MIN_METRES, az::INVERSE_Y_MAX_METRES),
        };
        let false_easting_metres = p[az::FALSE_EASTING_METRES];
        let false_northing_metres = p[az::FALSE_NORTHING_METRES];
        let radial_limit_metres = p[az::RADIUS_METRES] * p[az::INVERSE_MAXIMUM_NORMALIZED_RADIUS];
        let sine_origin_latitude = p[az::SINE_ORIGIN_LATITUDE];
        let cosine_origin_latitude = p[az::COSINE_ORIGIN_LATITUDE];
        let canonical = radial_limit_metres.is_finite()
            && rectangle.first.lower <= false_easting_metres - radial_limit_metres
            && rectangle.first.upper >= false_easting_metres + radial_limit_metres
            && rectangle.second.lower <= false_northing_metres - radial_limit_metres
            && rectangle.second.upper >= false_northing_metres + radial_limit_metres
            && slot_bounds(
                profile,
                az::FORWARD_LONGITUDE_MIN_DEGREES,
                az::FORWARD_LONGITUDE_MAX_DEGREES,
            ) == Bounds::new(-180.0, 180.0)
            && slot_bounds(
                profile,
                az::FORWARD_LATITUDE_MIN_DEGREES,
                az::FORWARD_LATITUDE_MAX_DEGREES,
            ) == Bounds::new(-90.0, 90.0);
        let exact_profile = matches!(
            profile
                .cuda
                .as_ref()
                .expect("non-fixed projection parameters")
                .variant,
            aeqd::EQUATORIAL_AUTHALIC_SPHERE | aeqd::OBLIQUE_AUTHALIC_SPHERE
        );
        let polar_origin = cosine_origin_latitude == 0.0 && sine_origin_latitude.abs() == 1.0;
        let pole = match profile.method {
            Method::Orthographic => AzimuthalPole::Orthographic,
            Method::Gnomonic => AzimuthalPole::Gnomonic,
            _ if exact_profile => AzimuthalPole::EquidistantSineLatitude,
            _ if polar_origin => AzimuthalPole::EquidistantPolarOrigin,
            _ if canonical => AzimuthalPole::EquidistantSineLatitude,
            _ => AzimuthalPole::EquidistantScaled,
        };
        Self {
            method: profile.method,
            rectangle,
            false_easting_metres,
            false_northing_metres,
            inverse_radius: p[az::INVERSE_RADIUS],
            radial_limit_metres,
            sine_origin_latitude,
            cosine_origin_latitude,
            minimum_cosine_latitude_squared: p[az::INVERSE_MINIMUM_COSINE_LATITUDE_SQUARED],
            pole,
        }
    }

    /// The pole exclusions are cugeo-proj's: PROJ inverts those rows.
    pub(super) fn rejection(&self, x: f64, y: f64) -> Option<RowFailure> {
        let limits = RowFailure::OutsideImplementationLimits;
        let dx = x - self.false_easting_metres;
        let dy = y - self.false_northing_metres;
        let cx = dx * self.inverse_radius;
        let cy = dy * self.inverse_radius;
        let center_radius_squared = cx.mul_add(cx, cy * cy);
        let beyond_radius = !physical_radial_domain(dx, dy, self.radial_limit_metres);
        if !self.rectangle.contains(x, y) || !cx.is_finite() || !cy.is_finite() || beyond_radius {
            // A row outside the rectangle prefilter is classified by the
            // radius too, so PROJ's rejection is not masked.
            return Some(if center_radius_squared.is_finite() && beyond_radius {
                inverse_radius_failure(self.method, center_radius_squared.sqrt())
            } else {
                limits
            });
        }
        self.rejects_pole(cx, cy, center_radius_squared)
            .then_some(limits)
    }

    fn rejects_pole(&self, cx: f64, cy: f64, center_radius_squared: f64) -> bool {
        let at_center = center_radius_squared <= CENTER_TOLERANCE_SQUARED;
        let (sin_phi0, cos_phi0) = (self.sine_origin_latitude, self.cosine_origin_latitude);
        let minimum = self.minimum_cosine_latitude_squared;
        match self.pole {
            AzimuthalPole::Orthographic => {
                if at_center {
                    return false;
                }
                let cos_c = (-cx).mul_add(cx, (-cy).mul_add(cy, 1.0)).max(0.0).sqrt();
                let denominator = cos_c.mul_add(cos_phi0, -cy * sin_phi0);
                cx.mul_add(cx, denominator * denominator) < minimum
            }
            AzimuthalPole::Gnomonic => {
                if at_center {
                    return false;
                }
                let norm_squared = cx.mul_add(cx, cy.mul_add(cy, 1.0));
                let denominator = (-cy).mul_add(sin_phi0, cos_phi0);
                cx.mul_add(cx, denominator * denominator) < minimum * norm_squared
            }
            AzimuthalPole::EquidistantPolarOrigin => {
                !at_center && center_radius_squared.sqrt() < AEQD_MINIMUM_POLAR_RADIUS
            }
            AzimuthalPole::EquidistantSineLatitude | AzimuthalPole::EquidistantScaled => {
                let rho = center_radius_squared.sqrt();
                let (sin_c, cos_c) = rho.sin_cos();
                let safe_rho = rho.max(1.0e-30);
                let radial_y = cy * sin_c;
                if self.pole == AzimuthalPole::EquidistantSineLatitude {
                    let phi_argument = if at_center {
                        sin_phi0
                    } else {
                        cos_c.mul_add(sin_phi0, radial_y * cos_phi0 / safe_rho)
                    };
                    return phi_argument.abs() > AEQD_MAXIMUM_ABSOLUTE_SINE_LATITUDE;
                }
                if at_center {
                    return false;
                }
                let numerator = cx * sin_c;
                let denominator = (safe_rho * cos_c).mul_add(cos_phi0, -radial_y * sin_phi0);
                numerator.mul_add(numerator, denominator * denominator)
                    < minimum * (safe_rho * safe_rho)
            }
        }
    }
}
