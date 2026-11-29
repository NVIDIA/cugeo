// SPDX-FileCopyrightText: Copyright (c) 2000, Frank Warmerdam
// SPDX-FileCopyrightText: Copyright (c) 2018, Thomas Knudsen / SDFE
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 AND MIT
// The convergence derivative and factor-domain guards are adapted from PROJ's
// factors.cpp and deriv.cpp; see THIRD_PARTY_NOTICES.md.
//! WGS84 UTM meridian convergence, in degrees clockwise from true north to grid north.
use crate::math::{meridian, utm_forward_normalized};
use crate::resolution::adjust_longitude;
use crate::{Result, UtmProfile};

/// Return runtime-PROJ-compatible WGS84 UTM convergence in [-180,180] degrees.
/// Inputs use longitude/latitude degrees, zone 1..60 and explicit hemisphere.
/// Nonfinite/outside [-180,180] x [-80,84] inputs and failed PROJ-factor
/// derivatives return `Ok(None)`. Unavailable runtime arithmetic returns a typed
/// call-level error. Absolute tolerance
/// is 1e-7 degree.
pub fn utm_convergence(
    longitude: f64,
    latitude: f64,
    zone: u8,
    _south: bool,
) -> Result<Option<f64>> {
    if !(1..=60).contains(&zone)
        || !(-180.0..=180.0).contains(&longitude)
        || !(-80.0..=84.0).contains(&latitude)
    {
        return Ok(None);
    }
    let profile = UtmProfile::current()?;
    Ok(convergence_with_profile(longitude, latitude, zone, profile))
}

fn convergence_with_profile(
    longitude: f64,
    latitude: f64,
    zone: u8,
    profile: UtmProfile,
) -> Option<f64> {
    let h = 1e-5;
    let lambda = adjust_longitude(longitude * std::f64::consts::PI / 180.0 - meridian(zone));
    let phi = latitude * std::f64::consts::PI / 180.0;
    let east = lambda + h;
    let north = phi + h;
    let south = north - 2.0 * h;
    let west = east - 2.0 * h;
    let ne = utm_forward_normalized(profile, north, east)?;
    let se = utm_forward_normalized(profile, south, east)?;
    let sw = utm_forward_normalized(profile, south, west)?;
    let nw = utm_forward_normalized(profile, south + 2.0 * h, west)?;
    let xp = ((ne.0 - se.0) - sw.0 + nw.0) / (4.0 * h);
    let yp = ((ne.1 - se.1) - sw.1 + nw.1) / (4.0 * h);
    let xl = ((ne.0 + se.0) - sw.0 - nw.0) / (4.0 * h);
    let yl = ((ne.1 + se.1) - sw.1 - nw.1) / (4.0 * h);
    let flattening = 1.0 / 298.257223563;
    let es = flattening * (2.0 - flattening);
    let t = 1.0 - es * phi.sin().powi(2);
    let meridional = xp.hypot(yp) * t * t.sqrt() / (1.0 - es);
    let parallel = xl.hypot(yl) / phi.cos() * t.sqrt();
    let area = (yp * xl - xp * yl) * (t * t / (1.0 - es)) / phi.cos();
    let theta = area / (meridional * parallel);
    let sum = meridional * meridional + parallel * parallel;
    let a = (sum + 2.0 * area).sqrt();
    let b = (sum - 2.0 * area).max(0.0).sqrt();
    let minor = 0.5 * (a - b);
    let major = 0.5 * (a + b);
    let omega = (major - minor) / (major + minor);
    // PROJ factors also rejects inverse-sine domain failures in the scale tensor.
    // https://github.com/OSGeo/PROJ/blob/9.4.0/src/factors.cpp
    if theta.abs() > 1.00000000000001 || omega.abs() > 1.00000000000001 {
        return None;
    }
    let gamma = -xp.atan2(yp).to_degrees();
    gamma.is_finite().then_some(gamma)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registry_bounds_are_enforced_by_the_native_evaluator() {
        let contract = &crate::registry().utm_convergence;
        for zone in contract.zones[0]..=contract.zones[1] {
            let zone = zone as u8;
            let origin = crate::math::central_meridian_degrees(zone);
            for south in [false, true] {
                for latitude in contract.latitude {
                    let value = utm_convergence(origin, latitude, zone, south)
                        .unwrap()
                        .unwrap();
                    assert!(value.is_finite());
                    assert!(value.abs() <= contract.maximum_absolute_error_degrees);
                    let outside = f64::from_bits(latitude.to_bits() + 1);
                    assert!(utm_convergence(origin, outside, zone, south)
                        .unwrap()
                        .is_none());
                }
                for longitude in contract.longitude {
                    assert!(utm_convergence(longitude, 40.0, zone, south)
                        .unwrap()
                        .is_some());
                    let outside = f64::from_bits(longitude.to_bits() + 1);
                    assert!(utm_convergence(outside, 40.0, zone, south)
                        .unwrap()
                        .is_none());
                }
            }
        }
        for zone in [contract.zones[0] - 1, contract.zones[1] + 1] {
            assert!(utm_convergence(3.0, 40.0, zone as u8, false)
                .unwrap()
                .is_none());
        }
    }
}
