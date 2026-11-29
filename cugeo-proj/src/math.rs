// SPDX-FileCopyrightText: Copyright (c) 2000, Frank Warmerdam
// SPDX-FileCopyrightText: Copyright (c) 2018, Thomas Knudsen / SDFE
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 AND MIT

// The Poder/Engsager series and its Clenshaw summation are adapted from PROJ's
// tmerc.cpp; see THIRD_PARTY_NOTICES.md.
//! Fixed WGS84 UTM fp64 helpers. Inputs and outputs use visualization axis order:
//! longitude/latitude degrees or easting/northing metres. Failure returns `None`.
use crate::cuda_arguments::{wgs84_utm_coefficients, UtmProfile, UTM_MAXIMUM_CONFORMAL_EASTING};
use crate::resolution::adjust_longitude;
use std::f64::consts::PI;

pub(crate) const A: f64 = 6_378_137.0;
pub(crate) const FE: f64 = 500_000.0;
pub(crate) const FN_SOUTH: f64 = 10_000_000.0;

pub fn central_meridian_degrees(zone: u8) -> f64 {
    -183.0 + f64::from(zone) * 6.0
}

pub fn normalize_longitude_delta(lon: f64, lon0: f64) -> f64 {
    (lon - lon0 + 180.0).rem_euclid(360.0) - 180.0
}

pub(crate) fn meridian(zone: u8) -> f64 {
    (f64::from(zone) - 0.5) * PI / 30.0 - PI
}

fn gatg(p: [f64; 6], b: f64, cosine: f64, sine: f64, fused: bool) -> f64 {
    let mut h2 = 0.0;
    let mut h1 = p[5];
    for coefficient in p[..5].iter().rev() {
        let h = if fused {
            (2.0 * cosine).mul_add(h1, -h2)
        } else {
            -h2 + 2.0 * cosine * h1
        } + coefficient;
        h2 = h1;
        h1 = h;
    }
    if fused {
        h1.mul_add(sine, b)
    } else {
        b + h1 * sine
    }
}

fn clenshaw(p: [f64; 6], sr: f64, cr: f64, si: f64, ci: f64, profile: UtmProfile) -> (f64, f64) {
    let fused = profile.is_fused();
    let r = 2.0 * cr * ci;
    let im = -2.0 * sr * si;
    let (mut hr, mut hi, mut hr1, mut hi1) = (p[5], 0.0, 0.0, 0.0);
    for (index, coefficient) in p[..5].iter().rev().enumerate() {
        let (hr2, hi2) = (hr1, hi1);
        (hr1, hi1) = (hr, hi);
        if fused {
            hr = (-im).mul_add(hi1, r.mul_add(hr1, -hr2)) + coefficient;
            hi = if index == 1 && !profile.is_loop_fused() {
                im.mul_add(hr1, r * hi1)
            } else {
                r.mul_add(hi1, im.mul_add(hr1, -hi2))
            };
        } else {
            hr = -hr2 + r * hr1 - im * hi1 + coefficient;
            hi = -hi2 + im * hr1 + r * hi1;
        }
    }
    let (r, im) = (sr * ci, cr * si);
    if fused {
        ((-im).mul_add(hi, r * hr), r.mul_add(hi, im * hr))
    } else {
        (r * hr - im * hi, r * hi + im * hr)
    }
}

/// PROJ's exact_e_fwd normalized easting after its Clenshaw correction, for
/// an ellipsoid's geodetic-to-Gaussian `cbg` and spherical-to-ellipsoidal
/// `gtu` series, a latitude and a longitude delta from the origin in radians.
/// The arithmetic is the general Transverse Mercator kernel's.
pub(crate) fn engsager_easting(cbg: [f64; 6], gtu: [f64; 6], phi: f64, lambda: f64) -> f64 {
    let (sine, cosine) = (2.0 * phi).sin_cos();
    let (sn, cn_cos) = gatg(cbg, phi, cosine, sine, false).sin_cos();
    let (sl, cl) = lambda.sin_cos();
    let product = cn_cos * cl;
    let inv = 1.0 / (sn * sn + product * product).sqrt();
    let tan_ce = sl * cn_cos * inv;
    let two = 2.0 * inv;
    let two_sq = two * inv;
    let tmp = product * two_sq;
    let (_, dce) = clenshaw(
        gtu,
        sn * tmp,
        product * tmp - 1.0,
        tan_ce * two,
        two_sq - 1.0,
        UtmProfile::DoubleAngle,
    );
    tan_ce.asinh() + dce
}

fn forward_hypot(x: f64, y: f64, fused: bool) -> f64 {
    let (a, b) = (x.abs().max(y.abs()), x.abs().min(y.abs()));
    if b <= a * 2.0_f64.powi(-54) {
        return a + b;
    }
    if fused {
        let delta = a - b;
        return if 2.0 * b >= a {
            (2.0 * b).mul_add(a, delta * delta).sqrt()
        } else {
            a.mul_add(a, b * b).sqrt()
        };
    }
    let h = (a * a + b * b).sqrt();
    let residual = if h <= 2.0 * b {
        let delta = h - b;
        a * (2.0 * delta - a) + (delta - 2.0 * (a - b)) * delta
    } else {
        let delta = h - a;
        2.0 * delta * (a - 2.0 * b) + ((4.0 * delta - b) * b + delta * delta)
    };
    h - residual / (2.0 * h)
}

/// Evaluate a PROJ-derived WGS84 UTM candidate with an explicit profile.
/// Longitude/latitude are degrees; output easting/northing are metres.
/// Zone must be 1..=60. Nonfinite inputs and computational rejection return `None`.
pub fn utm_forward(
    profile: UtmProfile,
    lon: f64,
    lat: f64,
    zone: u8,
    south: bool,
) -> Option<(f64, f64)> {
    if !(1..=60).contains(&zone) || !lon.is_finite() || !lat.is_finite() {
        return None;
    }
    let mut coordinate = [lon * (PI / 180.0), lat * (PI / 180.0), 0.0];
    profile.preparation().radians(&mut coordinate).ok()?;
    let phi = coordinate[1];
    let lambda = adjust_longitude(coordinate[0] - meridian(zone));
    let (x, y) = utm_forward_normalized(profile, phi, lambda)?;
    Some((FE + A * x, A * y + if south { FN_SOUTH } else { 0.0 }))
}

/// Raw unscaled projection of radians relative to the central meridian.
/// Derivative stencil corners retain their longitude without further wrapping.
pub(crate) fn utm_forward_normalized(
    profile: UtmProfile,
    phi: f64,
    lambda: f64,
) -> Option<(f64, f64)> {
    let c = wgs84_utm_coefficients();
    let (sine, cosine) = if profile.is_double_angle() {
        (2.0 * phi).sin_cos()
    } else {
        let (s, c) = phi.sin_cos();
        (2.0 * s * c, (c - s) * (c + s))
    };
    let cn = gatg(
        c.geodetic_to_gaussian,
        phi,
        cosine,
        sine,
        profile.is_fused(),
    );
    let (sn, cn_cos) = cn.sin_cos();
    let (sl, cl) = lambda.sin_cos();
    let product = cn_cos * cl;
    let cn = sn.atan2(product);
    let inv = 1.0 / forward_hypot(sn, product, profile.is_fused());
    let tan_ce = (sl * cn_cos) * inv;
    let mut ce = tan_ce.asinh();
    let two = 2.0 * inv;
    let two_sq = two * inv;
    let tmp = product * two_sq;
    let (dcn, dce) = clenshaw(
        c.spherical_to_ellipsoidal,
        sn * tmp,
        if profile.is_fused() {
            product.mul_add(tmp, -1.0)
        } else {
            product * tmp - 1.0
        },
        tan_ce * two,
        two_sq - 1.0,
        profile,
    );
    ce += dce;
    if !(-UTM_MAXIMUM_CONFORMAL_EASTING..=UTM_MAXIMUM_CONFORMAL_EASTING).contains(&ce) {
        return None;
    }
    let x = c.qn * ce;
    let y = c.qn * (cn + dcn);
    (x.is_finite() && y.is_finite()).then_some((x, y))
}

/// Evaluate a PROJ-derived inverse WGS84 UTM candidate with an explicit profile.
/// Easting/northing are metres; output longitude/latitude are degrees.
/// Zone must be 1..=60. Nonfinite inputs and computational rejection return `None`.
pub fn utm_inverse(
    profile: UtmProfile,
    x: f64,
    y: f64,
    zone: u8,
    south: bool,
) -> Option<(f64, f64)> {
    if !(1..=60).contains(&zone) || !x.is_finite() || !y.is_finite() {
        return None;
    }
    let c = wgs84_utm_coefficients();
    let mut cn = ((y - if south { FN_SOUTH } else { 0.0 }) * (1.0 / A)) / c.qn;
    let mut ce = ((x - FE) * (1.0 / A)) / c.qn;
    if !cn.is_finite()
        || !(-UTM_MAXIMUM_CONFORMAL_EASTING..=UTM_MAXIMUM_CONFORMAL_EASTING).contains(&ce)
    {
        return None;
    }
    let (sr, cr) = (2.0 * cn).sin_cos();
    let exp = (2.0 * ce).exp();
    let half_inv = 0.5 / exp;
    let (dcn, dce) = clenshaw(
        c.ellipsoidal_to_spherical,
        sr,
        cr,
        0.5 * exp - half_inv,
        0.5 * exp + half_inv,
        profile,
    );
    cn += dcn;
    ce += dce;
    let (sn, co) = cn.sin_cos();
    let sh = ce.sinh();
    ce = sh.atan2(co);
    let modulus = sh.hypot(co);
    cn = sn.atan2(modulus);
    let (sine, cosine) = if profile.is_double_angle() {
        let tmp = 2.0 * modulus / (sh * sh + 1.0);
        (sn * tmp, tmp * modulus - 1.0)
    } else {
        let rr = sn.hypot(modulus);
        let (s, c) = (sn / rr, modulus / rr);
        (2.0 * s * c, (c - s) * (c + s))
    };
    let lat = gatg(c.gaussian_to_geodetic, cn, cosine, sine, profile.is_fused()) * (180.0 / PI);
    let lon = adjust_longitude(ce + meridian(zone)) * (180.0 / PI);
    (lon.is_finite() && lat.is_finite()).then_some((lon, lat))
}
