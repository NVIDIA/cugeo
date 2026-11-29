// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::plan::SelectedOperationStage;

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

fn robinson(direction: Direction) -> ProjectionProfile {
    let budget = &crate::proj::crs::preparation::Preparation::new(None, 0).unwrap();

    let inverse = direction == Direction::Inverse;
    let definition = if inverse {
        "proj=robin inv lon_0=0 x_0=0 y_0=0 R=6371007.180918474"
    } else {
        "proj=robin lon_0=0 x_0=0 y_0=0 R=6371007.180918474"
    };
    let stage = SelectedOperationStage {
        index: 0,
        inverse,
        projection: "robin".into(),
        definition: definition.into(),
    };
    super::super::sinu_robin::lower_stage(&stage, direction, budget)
        .unwrap()
        .unwrap()
}

const SPHERE: &str = "R=6371007.180918474";

fn lowered(projection: &str, parameters: &str, direction: Direction) -> HostDomain {
    let budget = &crate::proj::crs::preparation::Preparation::new(None, 0).unwrap();

    let inverse = direction == Direction::Inverse;
    let stage = SelectedOperationStage {
        index: 0,
        inverse,
        projection: projection.into(),
        definition: format!(
            "proj={projection}{} {parameters}",
            if inverse { " inv" } else { "" }
        ),
    };
    let profile = match projection {
        "geos" => super::super::specialized::lower_stage(&stage, direction, budget),
        _ => super::super::azimuthal::lower_stage(&stage, direction, budget),
    }
    .unwrap()
    .unwrap();
    HostDomain::new(&profile).unwrap()
}

fn azimuthal(projection: &str, latitude: f64, direction: Direction) -> HostDomain {
    lowered(
        projection,
        &format!("lat_0={latitude} lon_0=0 x_0=0 y_0=0 {SPHERE}"),
        direction,
    )
}

fn radial_limit(domain: &HostDomain) -> f64 {
    let InputDomain::AzimuthalInverse(inverse) = domain.input else {
        panic!("azimuthal inverse domain expected");
    };
    inverse.radial_limit_metres
}

#[test]
fn conformal_inverse_outputs_snap_onto_their_rectangle_as_the_device_does() {
    let budget = &crate::proj::crs::preparation::Preparation::new(None, 0).unwrap();

    let stage = SelectedOperationStage {
        index: 0,
        inverse: true,
        projection: "lcc".into(),
        definition: "proj=lcc inv lat_0=40.1666666666667 lon_0=-74 lat_1=41.0333333333333 \
                     lat_2=40.6666666666667 x_0=300000 y_0=0 ellps=GRS80"
            .into(),
    };
    let profile =
        super::super::conformal::lower_supported_stage(&stage, Direction::Inverse, budget)
            .unwrap()
            .unwrap();
    let domain = HostDomain::new(&profile).unwrap();
    let tolerance = 64.0 * f64::EPSILON * 74.26;
    let snapped = domain.snap_geographic((-74.26 - 0.5 * tolerance, 41.3 + 0.5 * tolerance));
    assert_eq!(snapped, (-74.26, 41.3));
    assert!(domain.geographic_contains(snapped.0, snapped.1));
    let beyond = domain.snap_geographic((-74.26 - 2.0 * tolerance, 41.3));
    assert!(!domain.geographic_contains(beyond.0, beyond.1));
}

#[test]
fn azimuthal_inverse_disks_are_closed_at_the_radial_limit() {
    for projection in ["ortho", "gnom", "aeqd"] {
        let domain = azimuthal(projection, 0.0, Direction::Inverse);
        let limit = radial_limit(&domain);
        assert!(domain.input_contains(limit, 0.0), "{projection}");
        assert!(domain.input_contains(-limit, 0.0), "{projection}");
        assert!(!domain.input_contains(next_up(limit), 0.0), "{projection}");
        assert!(
            !domain.input_contains(next_down(-limit), 0.0),
            "{projection}"
        );
        let diagonal = limit * std::f64::consts::FRAC_1_SQRT_2;
        assert!(
            !domain.input_contains(diagonal * 1.000_001, diagonal),
            "{projection}"
        );
        assert!(
            domain.input_contains(diagonal * 0.999_999, diagonal),
            "{projection}"
        );
    }
}

#[test]
fn azimuthal_forward_excludes_the_qualified_horizon_band() {
    let orthographic = azimuthal("ortho", 0.0, Direction::Forward);
    assert!(orthographic.input_contains(90.0, 0.0));
    assert!(!orthographic.input_contains(90.001, 0.0));
    let gnomonic = azimuthal("gnom", 0.0, Direction::Forward);
    let horizon = 90.0 - 0.1_f64.to_degrees();
    assert!(gnomonic.input_contains(horizon - 1.0e-6, 0.0));
    assert!(!gnomonic.input_contains(horizon + 1.0e-6, 0.0));
    let equidistant = azimuthal("aeqd", 90.0, Direction::Forward);
    let antipode = -90.0 + 0.08_f64.to_degrees();
    assert!(equidistant.input_contains(10.0, antipode + 1.0e-6));
    assert!(!equidistant.input_contains(10.0, antipode - 1.0e-6));
}

#[test]
fn azimuthal_inverse_excludes_the_pole_ring_but_keeps_a_polar_center() {
    let radius = 6_371_007.180_918_474;
    let orthographic = azimuthal("ortho", 90.0, Direction::Inverse);
    let ring = radius * 0.1_f64.to_radians().sin();
    assert!(orthographic.input_contains(0.0, 0.0));
    assert!(!orthographic.input_contains(ring * 0.999, 0.0));
    assert!(orthographic.input_contains(ring * 1.001, 0.0));
    let equidistant = azimuthal("aeqd", -90.0, Direction::Inverse);
    let ring = radius * 0.18_f64.to_radians();
    assert!(equidistant.input_contains(0.0, 0.0));
    assert!(!equidistant.input_contains(0.0, ring * 0.999));
    assert!(equidistant.input_contains(0.0, ring * 1.001));
    let equatorial = azimuthal("aeqd", 0.0, Direction::Inverse);
    let pole = radius * std::f64::consts::FRAC_PI_2;
    assert!(!equatorial.input_contains(0.0, pole));
    assert!(equatorial.input_contains(0.0, pole - ring * 1.001));
}

#[test]
fn geostationary_inverse_excludes_the_near_limb_band() {
    for sweep in ["x", "y"] {
        let domain = lowered(
            "geos",
            &format!("lon_0=0 h=35785831 sweep={sweep} x_0=0 y_0=0 ellps=WGS84"),
            Direction::Inverse,
        );
        let limb = 35_785_831.0 * (6_378_137.0_f64 / 42_164_168.0).asin();
        assert!(domain.input_contains(0.0, 0.0), "{sweep}");
        assert!(domain.input_contains(0.9 * limb, 0.0), "{sweep}");
        assert!(!domain.input_contains(limb, 0.0), "{sweep}");
        assert!(!domain.input_contains(0.0, limb), "{sweep}");
    }
}

#[test]
fn rejects_a_profile_without_a_latitude_domain() {
    let mut profile = robinson(Direction::Forward);
    profile
        .domain
        .as_object_mut()
        .unwrap()
        .remove("latitude_degrees");
    assert!(matches!(
        HostDomain::new(&profile),
        Err(Error::Unsupported(message)) if message.contains("latitude_degrees")
    ));
}

#[test]
fn rejects_malformed_and_reversed_bounds() {
    for value in [
        serde_json::json!([-90.0]),
        serde_json::json!([90.0, -90.0]),
        serde_json::json!(["south", "north"]),
    ] {
        let mut profile = robinson(Direction::Forward);
        profile.domain["latitude_degrees"] = value;
        assert!(HostDomain::new(&profile).is_err());
    }
}

#[test]
fn rejects_an_inverse_profile_with_half_a_projected_rectangle() {
    let mut profile = robinson(Direction::Inverse);
    let domain = profile.domain.as_object_mut().unwrap();
    let had_metres = domain.remove("inverse_northing_metres").is_some();
    let had_native = domain.remove("inverse_y_native_units").is_some();
    assert!(had_metres || had_native);
    assert!(HostDomain::new(&profile).is_err());
}

#[test]
fn inverse_rectangles_are_inclusive_at_adjacent_values() {
    let profile = robinson(Direction::Inverse);
    let domain = HostDomain::new(&profile).unwrap();
    let InputDomain::Rectangles { primary, .. } = domain.input else {
        panic!("robinson inverse uses projected rectangles");
    };
    let (x, y) = (primary.first, primary.second);
    assert!(domain.input_contains(x.lower, y.upper));
    assert!(domain.input_contains(x.upper, y.lower));
    assert!(!domain.input_contains(next_down(x.lower), 0.0));
    assert!(!domain.input_contains(0.0, next_up(y.upper)));
}
