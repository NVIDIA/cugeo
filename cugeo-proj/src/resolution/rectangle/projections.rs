// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::interval::{atan_upper, cosine_lower, exp_upper, Interval as I};
use super::unprovable;
use crate::cuda_arguments::{wgs84_utm_coefficient_bounds, UTM_MAXIMUM_CONFORMAL_EASTING};
use crate::generated::cuda_argument_layouts::slot::cylindrical as cylinder;
use crate::lowering::HostDomain;
use crate::math::{central_meridian_degrees, A, FE, FN_SOUTH};
use crate::resolution::route::DEGREES_TO_RADIANS;
use crate::{Direction, Method, ProjectionStep, Result};

pub(super) fn bounds([x, y]: [I; 2]) -> [f64; 4] {
    [x.lo, y.lo, x.hi, y.hi]
}

pub(super) fn radians_chart([longitude, latitude]: [I; 2]) -> bool {
    longitude.finite()
        && latitude.finite()
        && longitude.lo >= -I::pi().lo
        && longitude.hi <= I::pi().lo
        && latitude.magnitude() < I::half_pi().lo
}

fn sum_magnitudes(coefficients: [[f64; 2]; 6]) -> f64 {
    coefficients
        .into_iter()
        .fold(I::point(0.0), |sum, c| {
            sum + I::point(c[0].abs().max(c[1].abs()))
        })
        .hi
}

/// For the complex sine series, |Re| <= sum |c_j| exp(2jM) and
/// |Im| <= sum |c_j| (2jM) exp(2jM), where |eta| <= M. These follow from
/// cosh(t) <= exp(t) and sinh(t) <= t exp(t), for t >= 0.
fn complex_correction(coefficients: [[f64; 2]; 6], eta: f64) -> (f64, f64) {
    let (mut real, mut imaginary) = (I::point(0.0), I::point(0.0));
    for (j, coefficient) in (1..=6).zip(coefficients) {
        let t = I::point(2.0 * f64::from(j)) * I::point(eta);
        let magnitude = coefficient[0].abs().max(coefficient[1].abs());
        let term = I::point(magnitude) * I::point(exp_upper(t.hi));
        real = real + term;
        imaginary = imaginary + term * t;
    }
    (real.hi, imaginary.hi)
}

fn sinh_upper(magnitude: f64) -> f64 {
    let exponential = I::point(exp_upper(magnitude));
    ((exponential - I::point(1.0) / exponential) / I::point(2.0)).hi
}

fn utm(step: &ProjectionStep, input: [I; 2]) -> Result<[I; 2]> {
    let profile = &step.lowered;
    if profile.cuda.is_some() || !(1..=60).contains(&profile.zone) {
        return Err(unprovable(
            "Transverse Mercator parameters have no enclosure",
        ));
    }
    let c = wgs84_utm_coefficient_bounds();
    let a = I::point(A);
    if std::iter::once(&c.qn)
        .chain(c.gaussian_to_geodetic.iter())
        .chain(c.geodetic_to_gaussian.iter())
        .chain(c.ellipsoidal_to_spherical.iter())
        .chain(c.spherical_to_ellipsoidal.iter())
        .any(|pair| !pair[0].is_finite() || !pair[1].is_finite() || pair[0] > pair[1])
        || c.qn[0] <= 0.0
    {
        return Err(unprovable("UTM coefficient enclosure"));
    }
    let qn = I {
        lo: c.qn[0],
        hi: c.qn[1],
    };
    let northing = I::point(if profile.south { FN_SOUTH } else { 0.0 });
    let origin = (I::point(central_meridian_degrees(profile.zone)) * I::pi() / I::point(180.0))
        .hull(I::point(crate::math::meridian(profile.zone)));
    let [x, y] = input;
    if step.direction == Direction::Inverse {
        let reciprocal_a = I::point(1.0) / a;
        let xi = (y - northing) * reciprocal_a / qn;
        let eta = (x - I::point(FE)) * reciprocal_a / qn;
        if !xi.finite() || !eta.finite() || eta.magnitude() > UTM_MAXIMUM_CONFORMAL_EASTING {
            return Err(unprovable("inverse UTM conformal easting domain"));
        }
        let (real, imaginary) = complex_correction(c.ellipsoidal_to_spherical, eta.magnitude());
        let xi = xi + I::symmetric(real);
        let eta = eta + I::symmetric(imaginary);
        let denominator = cosine_lower(xi.magnitude());
        if !xi.finite() || !eta.finite() || denominator <= 0.0 {
            return Err(unprovable("inverse UTM atan2 pole or branch denominator"));
        }
        let ratio = I::point(sinh_upper(eta.magnitude())) / I::point(denominator);
        let longitude = origin + I::symmetric(atan_upper(ratio.hi));
        // In the front chart, |atan2(sin(xi), hypot(sinh(eta),cos(xi)))|
        // <= |xi|. The real latitude sine series adds at most sum |c_j|.
        let latitude = I::symmetric(
            (I::point(xi.magnitude()) + I::point(sum_magnitudes(c.gaussian_to_geodetic))).hi,
        );
        if !ratio.finite() || !radians_chart([longitude, latitude]) {
            return Err(unprovable("inverse UTM recovered longitude/latitude chart"));
        }
        Ok([longitude, latitude])
    } else {
        if !radians_chart(input) {
            return Err(unprovable("forward UTM geographic chart"));
        }
        let gaussian = y + I::symmetric(sum_magnitudes(c.geodetic_to_gaussian));
        let delta = x - origin;
        let cos_gaussian = cosine_lower(gaussian.magnitude());
        let cos_delta = cosine_lower(delta.magnitude());
        if cos_gaussian <= 0.0 || cos_delta <= 0.0 {
            return Err(unprovable("forward UTM front-chart atan2 denominator"));
        }
        // H^2 = 1-cos(gaussian)^2*sin(delta)^2 >= cos(delta)^2.
        // Thus |asinh(sin(delta)*cos(gaussian)/H)| <= |delta|/cos(delta).
        let eta = (I::point(delta.magnitude()) / I::point(cos_delta)).hi;
        let (real, imaginary) = complex_correction(c.spherical_to_ellipsoidal, eta);
        let easting = I::point(eta) + I::point(imaginary);
        if !easting.finite() || easting.hi > UTM_MAXIMUM_CONFORMAL_EASTING {
            return Err(unprovable("forward UTM conformal easting domain"));
        }
        let xi = I::point(atan_upper(
            (I::point(gaussian.magnitude()) / (I::point(cos_gaussian) * I::point(cos_delta))).hi,
        )) + I::point(real);
        Ok([
            I::point(FE) + a * qn * I::symmetric(easting.hi),
            northing + a * qn * I::symmetric(xi.hi),
        ])
    }
}

fn web_mercator(step: &ProjectionStep, input: [I; 2]) -> Result<[I; 2]> {
    let wire = step
        .lowered
        .cuda
        .as_ref()
        .ok_or_else(|| unprovable("Web Mercator parameters"))?;
    let p = &wire.parameters;
    let scale = I::point(p[cylinder::SEMI_MAJOR_METRES]) * I::point(p[cylinder::SCALE_FACTOR]);
    if !scale.finite() || scale.lo <= 0.0 || p[cylinder::ECCENTRICITY] != 0.0 {
        return Err(unprovable("Web Mercator spherical scale"));
    }
    let origin = I::point(p[cylinder::CENTRAL_MERIDIAN_RADIANS]);
    let east = I::point(p[cylinder::FALSE_EASTING_METRES]);
    let north = I::point(p[cylinder::FALSE_NORTHING_METRES]);
    let [x, y] = input;
    if step.direction == Direction::Inverse {
        let reciprocal_scale = (I::point(1.0) / scale).hull(
            I::point(p[cylinder::INVERSE_SEMI_MAJOR]) * I::point(p[cylinder::INVERSE_SCALE_FACTOR]),
        );
        let longitude = (x - east) * reciprocal_scale + origin;
        let normalized_y = (y - north) * reciprocal_scale;
        let latitude = I::symmetric(atan_upper(sinh_upper(normalized_y.magnitude())));
        if !normalized_y.finite() || !radians_chart([longitude, latitude]) {
            return Err(unprovable("inverse Web Mercator chart"));
        }
        Ok([longitude, latitude])
    } else {
        let delta = x - origin;
        let cosine = cosine_lower(y.magnitude());
        if !radians_chart(input) || delta.magnitude() > I::pi().lo || cosine <= 0.0 {
            return Err(unprovable("forward Web Mercator chart"));
        }
        let ordinate = I::point(y.magnitude()) / I::point(cosine);
        Ok([
            east + scale * delta,
            north + scale * I::symmetric(ordinate.hi),
        ])
    }
}

pub(super) fn enclose(step: &ProjectionStep, input: [I; 2]) -> Result<[I; 2]> {
    let domain = HostDomain::new(&step.lowered)?;
    let angular_factor = (I::pi() / I::point(180.0)).hull(I::point(DEGREES_TO_RADIANS));
    let degrees = |xy: [I; 2]| xy.map(|value| value / angular_factor);
    let gated_input = if step.direction == Direction::Forward {
        degrees(input)
    } else {
        input
    };
    if domain.input_rectangle_contains(bounds(gated_input)) != Some(true) {
        return Err(unprovable(
            "projection input exceeds retained implementation restrictions",
        ));
    }
    let output = match step.lowered.method {
        Method::Utm => utm(step, input)?,
        Method::WebMercator => web_mercator(step, input)?,
        _ => {
            return Err(unprovable(
                "selected projection has no mathematical enclosure",
            ))
        }
    };
    if output.iter().any(|value| !value.finite()) {
        return Err(unprovable("projection enclosure is not finite"));
    }
    if step.direction == Direction::Inverse
        && domain.geographic_rectangle_contains(bounds(degrees(output))) != Some(true)
    {
        return Err(unprovable(
            "projection output exceeds retained implementation restrictions",
        ));
    }
    Ok(output)
}
