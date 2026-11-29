// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[cfg(any(test, feature = "cuda"))]
use crate::cuda_arguments::{CylindricalParameters, CylindricalProfile, FixedUtmParameters};
#[cfg(any(test, feature = "cuda"))]
use crate::operation::{CudaPlanWire, Method};
#[cfg(any(test, feature = "cuda"))]
use crate::plan::Direction;
#[cfg(any(test, feature = "cuda"))]
use crate::registry::ParameterRule;
use crate::registry::{
    CoordinateOperation, GeocentricForwardInputBounds, GeocentricProfile, Profile,
};
use crate::{Error, Result};

const WEB_MERCATOR_GEOCENTRIC_PROFILE: &str = "epsg-3857-height-zero-to-epsg-4978";
const UTM31N_GEOCENTRIC_PROFILE: &str = "epsg-32631-height-zero-to-epsg-4978";
const GEOGRAPHIC_3D_GEOCENTRIC_PROFILE: &str = "epsg-4979-to-epsg-4978";
const GEOGRAPHIC_HEIGHT_ZERO_GEOCENTRIC_PROFILE: &str = "epsg-4326-height-zero-to-epsg-4978";

#[derive(Clone, Copy)]
pub(crate) struct GeocentricProjectionRuntime {
    pub(crate) source_crs: &'static str,
    pub(crate) recovered_geographic_crs: &'static str,
    pub(crate) domain: &'static crate::registry::GeocentricProjectedBounds,
}

impl GeocentricProjectionRuntime {
    pub(crate) fn has_recovered_geographic_guard(self) -> bool {
        self.domain.recovered_longitude_degrees.is_some()
            || self.domain.recovered_latitude_degrees.is_some()
    }
}

#[derive(Clone, Copy)]
pub(crate) struct GeocentricRuntimeProfile {
    pub(crate) source_crs: &'static str,
    pub(crate) target_crs: &'static str,
    pub(crate) projection: Option<GeocentricProjectionRuntime>,
}

pub(crate) fn geocentric_runtime_profile(
    profile: u32,
    inverse: bool,
) -> Result<GeocentricRuntimeProfile> {
    let geocentric = geocentric_profile(profile)?;
    let (source_crs, target_crs) = crs_pair(geocentric, inverse)?;
    let projection = match profile {
        1 | 2 => None,
        3 => {
            let projection = projection_profile("epsg-3857-web-mercator")?;
            Some(projection_runtime(geocentric, projection)?)
        }
        4 => {
            let projection = projection_profile("wgs84-utm")?;
            Some(projection_runtime(geocentric, projection)?)
        }
        _ => unreachable!("geocentric_profile rejected an unknown profile"),
    };
    Ok(GeocentricRuntimeProfile {
        source_crs,
        target_crs,
        projection,
    })
}

/// Lower the projection stage used by a composed geocentric profile.
///
/// The geocentric catalog owns the composed input domain and source CRS. The
/// projection catalog owns the projection parameters. Additional composed limits
/// are independent of the projection algorithm's mathematical checks.
#[cfg(any(test, feature = "cuda"))]
pub(crate) fn geocentric_projection_stage(profile: u32) -> Result<Option<CudaPlanWire>> {
    let geocentric = geocentric_profile(profile)?;
    match profile {
        1 | 2 => Ok(None),
        3 => {
            lower_web_mercator(geocentric, projection_profile("epsg-3857-web-mercator")?).map(Some)
        }
        4 => lower_utm(geocentric, projection_profile("wgs84-utm")?).map(Some),
        _ => unreachable!("geocentric_profile rejected an unknown profile"),
    }
}

fn geocentric_profile(profile: u32) -> Result<&'static GeocentricProfile> {
    let id = match profile {
        1 => GEOGRAPHIC_3D_GEOCENTRIC_PROFILE,
        2 => GEOGRAPHIC_HEIGHT_ZERO_GEOCENTRIC_PROFILE,
        3 => WEB_MERCATOR_GEOCENTRIC_PROFILE,
        4 => UTM31N_GEOCENTRIC_PROFILE,
        _ => {
            return Err(Error::Unsupported(format!(
                "geocentric profile {profile} is not registered"
            )))
        }
    };
    crate::registry::registry()
        .coordinate_operations
        .iter()
        .find_map(|operation| match operation {
            CoordinateOperation::GeocentricConversion(operation) => {
                operation.profiles.iter().find(|profile| profile.id == id)
            }
            _ => None,
        })
        .ok_or_else(|| {
            Error::Unsupported(format!("registered geocentric profile {id:?} is absent"))
        })
}

fn projection_runtime(
    geocentric: &'static GeocentricProfile,
    projection: &'static Profile,
) -> Result<GeocentricProjectionRuntime> {
    let source_crs = crs_identity(&geocentric.source)?;
    let recovered_geographic_crs = projection.source.as_deref().ok_or_else(|| {
        Error::Unsupported(format!("profile {:?} has no source CRS", projection.id))
    })?;
    Ok(GeocentricProjectionRuntime {
        source_crs,
        recovered_geographic_crs,
        domain: projected_domain(geocentric)?,
    })
}

fn crs_pair(profile: &GeocentricProfile, inverse: bool) -> Result<(&str, &str)> {
    let source = crs_identity(&profile.source)?;
    let target = crs_identity(&profile.target)?;
    Ok(if inverse {
        (target, source)
    } else {
        (source, target)
    })
}

fn crs_identity(value: &str) -> Result<&str> {
    let identity = value.split_whitespace().next().unwrap_or_default();
    if identity
        .strip_prefix("EPSG:")
        .is_some_and(|code| code.parse::<u32>().is_ok())
    {
        Ok(identity)
    } else {
        Err(Error::Unsupported(format!(
            "geocentric CRS {value:?} has no EPSG identity"
        )))
    }
}

pub(crate) fn projected_input_in_domain(
    domain: &crate::registry::GeocentricProjectedBounds,
    x: f64,
    y: f64,
) -> bool {
    domain.x_metres.is_none_or(|bounds| contains(bounds, x))
        && domain.y_metres.is_none_or(|bounds| contains(bounds, y))
}

pub(crate) fn recovered_geographic_in_domain(
    domain: &crate::registry::GeocentricProjectedBounds,
    longitude: f64,
    latitude: f64,
) -> bool {
    let longitude_ok = domain
        .recovered_longitude_degrees
        .as_ref()
        .is_none_or(|intervals| intervals.iter().any(|bounds| contains(*bounds, longitude)));
    let latitude_ok = domain
        .recovered_latitude_degrees
        .is_none_or(|bounds| contains(bounds, latitude));
    longitude_ok && latitude_ok
}

fn contains(bounds: [f64; 2], value: f64) -> bool {
    (bounds[0]..=bounds[1]).contains(&value)
}

fn projection_profile(id: &str) -> Result<&'static Profile> {
    crate::registry::profile(id)
        .filter(|profile| profile.is_native_executable())
        .ok_or_else(|| {
            Error::Unsupported(format!(
                "registered projection profile {id:?} is not executable"
            ))
        })
}

#[cfg(any(test, feature = "cuda"))]
fn lower_web_mercator(
    geocentric: &GeocentricProfile,
    projection: &Profile,
) -> Result<CudaPlanWire> {
    let projected = projected_domain(geocentric)?;
    let limits = projection
        .implementation_limits
        .as_ref()
        .ok_or_else(|| Error::Unsupported("Web Mercator implementation limits absent".into()))?
        .geographic
        .as_ref()
        .ok_or_else(|| {
            Error::Unsupported(
                "Web Mercator registry profile has no geographic implementation limits".into(),
            )
        })?;
    let latitude = limits.latitude_degrees.ok_or_else(|| {
        Error::Unsupported("Web Mercator registry profile has no latitude domain".into())
    })?;
    let easting = projection
        .implementation_limits
        .as_ref()
        .ok_or_else(|| Error::Unsupported("Web Mercator implementation limits absent".into()))?
        .inverse
        .as_ref()
        .and_then(|inverse| inverse.easting_metres)
        .ok_or_else(|| {
            Error::Unsupported("Web Mercator registry profile has no inverse easting domain".into())
        })?;
    let northing = projection
        .implementation_limits
        .as_ref()
        .ok_or_else(|| Error::Unsupported("Web Mercator implementation limits absent".into()))?
        .inverse
        .as_ref()
        .and_then(|inverse| inverse.northing_metres)
        .ok_or_else(|| {
            Error::Unsupported(
                "Web Mercator registry profile has no inverse northing domain".into(),
            )
        })?;
    if projected.x_metres != Some(easting) || projected.y_metres != Some(northing) {
        return Err(Error::Unsupported(
            "geocentric and Web Mercator registry domains disagree".into(),
        ));
    }

    let semi_major_metres = fixed_number(projection, "semi_major_axis")?;
    let central_meridian_degrees = fixed_number(projection, "central_meridian")?;
    let false_easting_metres = fixed_number(projection, "false_easting")?;
    let false_northing_metres = fixed_number(projection, "false_northing")?;
    CylindricalParameters {
        method: Method::WebMercator,
        profile: CylindricalProfile::Generic,
        semi_major_metres,
        eccentricity: 0.0,
        scale_factor: 1.0,
        central_meridian_radians: central_meridian_degrees.to_radians(),
        false_easting_metres,
        false_northing_metres,
        cosine_standard_parallel: 1.0,
        forward_longitude_degrees: pair(limits.longitude_representation_degrees),
        forward_latitude_degrees: pair(latitude),
        inverse_easting_metres: pair(easting),
        inverse_northing_metres: pair(northing),
        inverse_semi_major: 1.0 / semi_major_metres,
        inverse_scale_factor: 1.0,
    }
    .pack(Direction::Inverse)
}

#[cfg(any(test, feature = "cuda"))]
fn lower_utm(geocentric: &GeocentricProfile, _projection: &Profile) -> Result<CudaPlanWire> {
    let source_epsg = source_epsg(&geocentric.source)?;
    let (zone, south) = match source_epsg {
        32601..=32660 => ((source_epsg - 32600) as u8, false),
        32701..=32760 => ((source_epsg - 32700) as u8, true),
        _ => {
            return Err(Error::Unsupported(format!(
                "geocentric composed UTM source EPSG:{source_epsg} is not WGS 84 UTM"
            )))
        }
    };
    FixedUtmParameters {
        arithmetic: crate::cuda_arguments::UtmProfile::current()?,
        zone,
        south,
    }
    .pack(Direction::Inverse)
}

fn projected_domain(
    profile: &GeocentricProfile,
) -> Result<&crate::registry::GeocentricProjectedBounds> {
    match &profile.implementation_limits.bounds.forward_input {
        GeocentricForwardInputBounds::Projected(domain) => Ok(domain),
        GeocentricForwardInputBounds::Geographic(_) => Err(Error::Unsupported(format!(
            "geocentric profile {:?} has no projected composition domain",
            profile.id
        ))),
    }
}

#[cfg(any(test, feature = "cuda"))]
fn fixed_number(profile: &Profile, id: &str) -> Result<f64> {
    let rule = profile
        .parameters
        .iter()
        .find(|rule| rule.id == id)
        .ok_or_else(|| {
            Error::Unsupported(format!("profile {:?} has no {id} parameter", profile.id))
        })?;
    if rule.presence != "fixed" {
        return Err(Error::Unsupported(format!(
            "profile {:?} parameter {id} is not fixed",
            profile.id
        )));
    }
    parameter_number(rule).ok_or_else(|| {
        Error::Unsupported(format!(
            "profile {:?} parameter {id} is not a finite number",
            profile.id
        ))
    })
}

#[cfg(any(test, feature = "cuda"))]
fn parameter_number(rule: &ParameterRule) -> Option<f64> {
    rule.value
        .as_ref()?
        .as_f64()
        .filter(|value| value.is_finite())
}

#[cfg(any(test, feature = "cuda"))]
fn source_epsg(source: &str) -> Result<u32> {
    source
        .split_whitespace()
        .next()
        .and_then(|value| value.strip_prefix("EPSG:"))
        .and_then(|value| value.parse().ok())
        .ok_or_else(|| {
            Error::Unsupported(format!("geocentric source {source:?} has no EPSG identity"))
        })
}

#[cfg(any(test, feature = "cuda"))]
fn pair(bounds: [f64; 2]) -> (f64, f64) {
    (bounds[0], bounds[1])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generated::cuda_argument_layouts::slot;
    #[cfg(feature = "cuda")]
    use crate::Plan;

    #[test]
    fn canonical_composed_stages_match_projection_lowering_exactly() {
        let web = geocentric_projection_stage(3).unwrap().unwrap();
        let utm = geocentric_projection_stage(4).unwrap().unwrap();
        assert_eq!(web.method, Method::WebMercator as u32);
        assert_eq!(web.direction, Direction::Inverse as u32);
        assert_eq!(utm.method, Method::Utm as u32);
        assert_eq!(utm.direction, Direction::Inverse as u32);

        #[cfg(feature = "cuda")]
        {
            let web_plan = Plan::from_epsg(3857, 4326, None).unwrap();
            assert_eq!(
                wire_bytes(&web),
                wire_bytes(&web_plan.cuda_stages().unwrap()[0])
            );

            let utm_plan = Plan::from_epsg(32631, 4326, None).unwrap();
            assert_eq!(
                wire_bytes(&utm),
                wire_bytes(&utm_plan.cuda_stages().unwrap()[0])
            );
        }
    }

    #[test]
    fn web_mercator_stage_consumes_registry_parameters_and_domains() {
        let mut geocentric = geocentric_profile(3).unwrap().clone();
        let mut projection = projection_profile("epsg-3857-web-mercator")
            .unwrap()
            .clone();
        projection
            .parameters
            .iter_mut()
            .find(|rule| rule.id == "semi_major_axis")
            .unwrap()
            .value = Some(serde_json::json!(6_400_000.0));
        projection
            .implementation_limits
            .as_mut()
            .unwrap()
            .inverse
            .as_mut()
            .unwrap()
            .easting_metres = Some([-20.0, 30.0]);
        match &mut geocentric.implementation_limits.bounds.forward_input {
            GeocentricForwardInputBounds::Projected(domain) => {
                domain.x_metres = Some([-20.0, 30.0]);
            }
            GeocentricForwardInputBounds::Geographic(_) => panic!("projected profile"),
        }

        let wire = lower_web_mercator(&geocentric, &projection).unwrap();
        let domain = projected_domain(&geocentric).unwrap();
        assert_eq!(
            wire.parameters[slot::cylindrical::SEMI_MAJOR_METRES],
            6_400_000.0
        );
        assert_eq!(
            wire.parameters[slot::cylindrical::INVERSE_EASTING_MIN_METRES],
            -20.0
        );
        assert_eq!(
            wire.parameters[slot::cylindrical::INVERSE_EASTING_MAX_METRES],
            30.0
        );
        assert!(projected_input_in_domain(domain, -20.0, 0.0));
        assert!(projected_input_in_domain(domain, 30.0, 0.0));
        assert!(!projected_input_in_domain(domain, next_down(-20.0), 0.0));
        assert!(!projected_input_in_domain(domain, next_up(30.0), 0.0));
    }

    #[test]
    fn utm_stage_uses_source_zone_independently_of_composed_limits() {
        let mut geocentric = geocentric_profile(4).unwrap().clone();
        let projection = projection_profile("wgs84-utm").unwrap().clone();
        geocentric.source = "EPSG:32632 plus explicit ellipsoidal height 0 metres".into();
        match &mut geocentric.implementation_limits.bounds.forward_input {
            GeocentricForwardInputBounds::Projected(domain) => {
                domain.x_metres = Some([120_000.0, 880_000.0]);
                domain.recovered_longitude_degrees = Some(vec![[6.0, 12.0]]);
                domain.recovered_latitude_degrees = Some([0.0, 84.0]);
            }
            GeocentricForwardInputBounds::Geographic(_) => panic!("projected profile"),
        }

        let wire = lower_utm(&geocentric, &projection).unwrap();
        let domain = projected_domain(&geocentric).unwrap();
        assert_eq!(wire.parameters[slot::utm_fixed::ZONE], 32.0);
        assert!(projected_input_in_domain(domain, 120_000.0, 0.0));
        assert!(!projected_input_in_domain(
            domain,
            next_down(120_000.0),
            0.0
        ));
        assert!(recovered_geographic_in_domain(domain, 6.0, 0.0));
        assert!(recovered_geographic_in_domain(domain, 12.0, 84.0));
        assert!(!recovered_geographic_in_domain(domain, next_down(6.0), 0.0));
        assert!(!recovered_geographic_in_domain(domain, 12.0, next_up(84.0)));
    }

    #[test]
    fn host_crs_pair_consumes_registry_identities() {
        let mut profile = geocentric_profile(3).unwrap().clone();
        profile.source = "EPSG:3395 plus explicit ellipsoidal height 0 metres".into();
        profile.target = "EPSG:4978".into();
        assert_eq!(
            crs_pair(&profile, false).unwrap(),
            ("EPSG:3395", "EPSG:4978")
        );
        assert_eq!(
            crs_pair(&profile, true).unwrap(),
            ("EPSG:4978", "EPSG:3395")
        );
    }

    fn next_up(value: f64) -> f64 {
        if value >= 0.0 {
            f64::from_bits(value.to_bits() + 1)
        } else {
            f64::from_bits(value.to_bits() - 1)
        }
    }

    fn next_down(value: f64) -> f64 {
        if value > 0.0 {
            f64::from_bits(value.to_bits() - 1)
        } else {
            f64::from_bits(value.to_bits() + 1)
        }
    }

    #[cfg(feature = "cuda")]
    fn wire_bytes(wire: &CudaPlanWire) -> Vec<u8> {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&wire.argument_layout_version.to_ne_bytes());
        bytes.extend_from_slice(&wire.method.to_ne_bytes());
        bytes.extend_from_slice(&wire.direction.to_ne_bytes());
        bytes.extend_from_slice(&wire.variant.to_ne_bytes());
        for parameter in wire.parameters {
            bytes.extend_from_slice(&parameter.to_ne_bytes());
        }
        bytes
    }
}
