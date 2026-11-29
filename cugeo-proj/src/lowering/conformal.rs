// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Lowering of the conformal projections: Lambert Conformal Conic (LCC) and
//! Polar Stereographic.

use super::equal_area::{
    checked_latitude, checked_longitude, domain_bounds, m, matches_numbers, profile,
    require_optional_metre_metadata, same, unsupported_profile, Bounds, Geometry,
    ProjectionParameters, INVERSE_LIMIT, WGS84_A,
};
use super::tmerc::gaussian_to_geodetic_coefficients;
use crate::cuda_arguments::{
    ConformalCommon, ConformalParameters, ConformalSetup, DomainBounds, LambertConformalConicSetup,
    PolarStereographicSetup,
};
use crate::lowering::{CrsIdentity, ProjectionProfile};
use crate::operation::Method;
use crate::plan::{Direction, SelectedOperationStage};
use crate::proj::crs::preparation::Preparation;
use crate::{Error, Result};

const GRS80_F: f64 = 1.0 / 298.257_222_101;
const INTERNATIONAL_FOOT_TO_METRE: f64 = 0.3048;
const NEW_YORK_LONG_ISLAND_PROFILE_ID: &str = "epsg-32118-lcc-2sp-new-york-long-island";
const CUSTOM_LCC_FOOT_CRS: &str = "+proj=lcc +lat_0=35 +lon_0=-90 +lat_1=35 +k_0=0.9999 +x_0=304800 +y_0=609600 +datum=WGS84 +units=ft +type=crs";

/// Lower one normalized PROJ `lcc` or `stere` stage to its registered
/// profile. Other projection names return `None`.
pub(crate) fn lower_supported_stage(
    stage: &SelectedOperationStage,
    direction: Direction,
    budget: &Preparation,
) -> Result<Option<ProjectionProfile>> {
    if !matches!(stage.projection.as_str(), "lcc" | "stere") {
        return Ok(None);
    }
    let parameters = ProjectionParameters::for_direction(stage, direction, budget)?;
    let profile = match stage.projection.as_str() {
        "lcc" => lower_lcc(&parameters, direction, budget)?,
        "stere" => lower_stereographic(&parameters, direction, budget)?,
        _ => unreachable!(),
    };
    Ok(Some(profile))
}

/// Lower a conformal stage and bind it to the exact public CRS and
/// normalization context which make its profile executable.
///
/// PROJ expresses projected international-foot I/O as a linear unitconvert
/// adjacent to a metre-valued projection stage. The conformal kernel already
/// consumes native external units through its signed unit factors, so the
/// exact conversion is absorbed into the immutable parameter block after its
/// position and requested CRS have been checked.
pub(crate) fn lower_stage(
    stage: &SelectedOperationStage,
    direction: Direction,
    source: &CrsIdentity,
    target: &CrsIdentity,
    selected: &[SelectedOperationStage],
    budget: &Preparation,
) -> Result<Option<ProjectionProfile>> {
    let Some(profile) = lower_supported_stage(stage, direction, budget)? else {
        return Ok(None);
    };
    let projected = if direction == Direction::Forward {
        target
    } else {
        source
    };

    if profile.profile_id == "custom-lcc-1sp-north-international-foot" {
        if !projected.matches_xy(CUSTOM_LCC_FOOT_CRS)? {
            return Err(budget.error(
                Error::Unsupported,
                format_args!(
                    "selected international-foot LCC stage is not bound to the registered CRS {:?}",
                    projected.canonical
                ),
            ));
        }
        require_adjacent_linear_unitconvert(stage, direction, selected, "ft", budget)?;
    } else if stage.projection == "lcc"
        && adjacent_linear_unitconvert(stage, direction, selected).is_some()
    {
        return Err(budget.error(
            Error::Unsupported,
            format_args!(
                "selected linear unit conversion does not belong to registered LCC profile {}",
                profile.profile_id
            ),
        ));
    }
    Ok(Some(profile))
}

fn lower_lcc(
    parameters: &ProjectionParameters,
    direction: Direction,
    budget: &Preparation,
) -> Result<ProjectionProfile> {
    parameters.require_keys(
        &["proj", "lat_0", "lon_0", "lat_1", "x_0", "y_0", "ellps"],
        &["lat_2", "k", "k_0", "type", "units"],
    )?;
    require_optional_metre_metadata(parameters)?;
    let grs80 = parameters.value("ellps") == Some("GRS80");
    let geometry = if grs80 {
        let es = GRS80_F * (2.0 - GRS80_F);
        Geometry {
            a: WGS84_A,
            f: GRS80_F,
            e: es.sqrt(),
            es,
            spherical: false,
        }
    } else {
        parameters.geometry(false)?
    };
    let phi0_deg = parameters.number("lat_0")?;
    let lon0_deg = parameters.number("lon_0")?;
    let phi1_deg = parameters.number("lat_1")?;
    let phi2 = parameters
        .value("lat_2")
        .map(|_| parameters.number("lat_2"))
        .transpose()?;
    let k = scale_parameter(parameters)?;
    let x0 = parameters.number("x_0")?;
    let y0 = parameters.number("y_0")?;

    let (profile_id, setup_profile, bounds) = match phi2 {
        Some(phi2_deg)
            if grs80
                && matches_numbers(
                    &[phi0_deg, lon0_deg, phi1_deg, phi2_deg, k, x0, y0],
                    &[
                        40.1666666666667,
                        -74.0,
                        41.0333333333333,
                        40.6666666666667,
                        1.0,
                        300_000.0,
                        0.0,
                    ],
                ) =>
        {
            (
                NEW_YORK_LONG_ISLAND_PROFILE_ID,
                2.0,
                Bounds::new(-74.26, -71.8, 40.47, 41.3),
            )
        }
        _ if grs80 => return Err(unsupported_profile("lcc", budget)),
        None if matches_numbers(
            &[phi0_deg, lon0_deg, phi1_deg, k, x0, y0],
            &[33.0, -96.0, 33.0, 0.9999, 200_000.0, 100_000.0],
        ) =>
        {
            (
                "custom-lcc-1sp-north",
                1.0,
                Bounds::new(-126.0, -66.0, 5.0, 75.0),
            )
        }
        None if matches_numbers(
            &[phi0_deg, lon0_deg, phi1_deg, k, x0, y0],
            &[35.0, -90.0, 35.0, 0.9999, 304_800.0, 609_600.0],
        ) =>
        {
            (
                "custom-lcc-1sp-north-international-foot",
                1.0,
                Bounds::new(-120.0, -60.0, 5.0, 75.0),
            )
        }
        None if matches_numbers(
            &[phi0_deg, lon0_deg, phi1_deg, k, x0, y0],
            &[-33.0, 135.0, -33.0, 0.9999, 200_000.0, 100_000.0],
        ) =>
        {
            (
                "custom-lcc-1sp-south",
                1.0,
                Bounds::new(105.0, 165.0, -75.0, -5.0),
            )
        }
        Some(phi2_deg)
            if matches_numbers(
                &[phi0_deg, lon0_deg, phi1_deg, phi2_deg, k, x0, y0],
                &[
                    24.0,
                    80.0,
                    12.472955,
                    35.1728044444444,
                    1.0,
                    4_000_000.0,
                    4_000_000.0,
                ],
            ) =>
        {
            (
                "epsg-7755-lcc-2sp-north",
                2.0,
                Bounds::new(65.60, 97.42, 3.87, 35.51),
            )
        }
        Some(phi2_deg)
            if matches_numbers(
                &[phi0_deg, lon0_deg, phi1_deg, phi2_deg, k, x0, y0],
                &[-50.0, 70.0, -68.5, -74.5, 1.0, 6_000_000.0, 6_000_000.0],
            ) =>
        {
            (
                "epsg-3033-lcc-2sp-south",
                2.0,
                Bounds::new(45.0, 160.0, -80.0, -60.0),
            )
        }
        _ => return Err(unsupported_profile("lcc", budget)),
    };
    if setup_profile == 1.0 && parameters.contains("lat_2") {
        return Err(unsupported_profile("lcc", budget));
    }
    if setup_profile == 2.0 && (parameters.contains("k") || parameters.contains("k_0")) {
        return Err(Error::Unsupported(
            "EPSG 9802 LCC 2SP must not carry a scale-at-origin parameter".into(),
        ));
    }

    let phi0 = checked_latitude(phi0_deg, true, "lat_0", budget)?;
    let phi1 = checked_latitude(phi1_deg, false, "lat_1", budget)?;
    let phi2 = checked_latitude(phi2.unwrap_or(phi1_deg), false, "lat_2", budget)?;
    let (n, f, rho0) = lcc_constants(geometry, phi0, phi1, phi2, k)?;

    let unit_to_metre = if profile_id == "custom-lcc-1sp-north-international-foot" {
        INTERNATIONAL_FOOT_TO_METRE
    } else {
        1.0
    };
    let cuda = ConformalParameters {
        common: conformal_common(
            geometry,
            lon0_deg,
            x0,
            y0,
            unit_to_metre,
            domain_bounds(
                bounds,
                (
                    -INVERSE_LIMIT / unit_to_metre,
                    INVERSE_LIMIT / unit_to_metre,
                ),
                (
                    -INVERSE_LIMIT / unit_to_metre,
                    INVERSE_LIMIT / unit_to_metre,
                ),
            ),
        )?,
        setup: ConformalSetup::LambertConformalConic {
            cone_constant: n,
            cone_scale_constant: f,
            normalized_origin_radius: rho0,
            scale_factor: k,
            gaussian_to_geodetic: gaussian_to_geodetic_coefficients(geometry.f),
            setup: if setup_profile == 1.0 {
                LambertConformalConicSetup::OneStandardParallel
            } else {
                LambertConformalConicSetup::TwoStandardParallel
            },
        },
    }
    .pack(direction)?;
    let mut lowered = profile(
        profile_id,
        Method::LambertConformalConic,
        direction,
        bounds,
        cuda,
        budget,
    )?;
    if grs80 {
        lowered.base_geographic_crs = budget.string("EPSG:4269")?;
    }
    Ok(lowered)
}

fn lower_stereographic(
    parameters: &ProjectionParameters,
    direction: Direction,
    budget: &Preparation,
) -> Result<ProjectionProfile> {
    parameters.require_keys(
        &["proj", "lat_0", "lon_0", "x_0", "y_0", "ellps"],
        &["lat_ts", "k", "k_0", "type", "units"],
    )?;
    require_optional_metre_metadata(parameters)?;
    let geometry = parameters.geometry(false)?;
    let lat0_deg = parameters.number("lat_0")?;
    let lon0_deg = parameters.number("lon_0")?;
    let x0 = parameters.number("x_0")?;
    let y0 = parameters.number("y_0")?;
    let lat_ts = parameters
        .value("lat_ts")
        .map(|_| parameters.number("lat_ts"))
        .transpose()?;
    let k = scale_parameter(parameters)?;

    let resembles_variant_c = matches!(lat_ts, Some(value) if same(value.abs(), 67.0))
        && same(x0, 300_000.0)
        && same(y0, 200_000.0)
        && ((same(lat0_deg, 90.0) && same(lon0_deg, -40.0))
            || (same(lat0_deg, -90.0) && same(lon0_deg, 140.0)));
    if resembles_variant_c {
        return Err(Error::Unsupported(
            "PROJ cannot execute EPSG:9830 Polar Stereographic variant C; treating this tuple as proj=stere would silently substitute variant B false-origin semantics"
                .into(),
        ));
    }

    let (profile_id, setup_profile, sign, bounds) = match lat_ts {
        None if matches_numbers(
            &[lat0_deg, lon0_deg, k, x0, y0],
            &[90.0, 0.0, 0.994, 2_000_000.0, 2_000_000.0],
        ) =>
        {
            (
                "epsg-5041-ups-north",
                1.0,
                1.0,
                Bounds::new(-180.0, 180.0, 60.0, 90.0),
            )
        }
        None if matches_numbers(
            &[lat0_deg, lon0_deg, k, x0, y0],
            &[-90.0, 0.0, 0.994, 2_000_000.0, 2_000_000.0],
        ) =>
        {
            (
                "epsg-5042-ups-south",
                1.0,
                -1.0,
                Bounds::new(-180.0, 180.0, -90.0, -60.0),
            )
        }
        Some(70.0)
            if matches_numbers(
                &[lat0_deg, lon0_deg, k, x0, y0],
                &[90.0, -45.0, 1.0, 0.0, 0.0],
            ) =>
        {
            (
                "epsg-3413-polar-stereographic-b-north",
                2.0,
                1.0,
                Bounds::new(-180.0, 180.0, 60.0, 90.0),
            )
        }
        Some(-71.0)
            if matches_numbers(
                &[lat0_deg, lon0_deg, k, x0, y0],
                &[-90.0, 0.0, 1.0, 0.0, 0.0],
            ) =>
        {
            (
                "epsg-3031-polar-stereographic-b-south",
                2.0,
                -1.0,
                Bounds::new(-180.0, 180.0, -90.0, -60.0),
            )
        }
        _ => return Err(unsupported_profile("stere", budget)),
    };
    if setup_profile == 1.0 && lat_ts.is_some() {
        return Err(unsupported_profile("stere", budget));
    }
    if setup_profile != 1.0 && (parameters.contains("k") || parameters.contains("k_0")) {
        return Err(Error::Unsupported(
            "Polar Stereographic variants B/C must not carry a scale-at-origin parameter".into(),
        ));
    }
    let akm1 = if setup_profile == 1.0 {
        2.0 * k
            / (((1.0 + geometry.e).powf(1.0 + geometry.e)
                * (1.0 - geometry.e).powf(1.0 - geometry.e))
            .sqrt())
    } else {
        let latitude = checked_latitude(
            lat_ts.expect("B/C has lat_ts").abs(),
            false,
            "lat_ts",
            budget,
        )?;
        m(latitude, geometry.es) / conformal_t(latitude, geometry.e)
    };
    if !akm1.is_finite() || akm1 <= 0.0 {
        return Err(Error::InvalidArgument(
            "Polar Stereographic derived akm1 must be finite and positive".into(),
        ));
    }
    let cuda = ConformalParameters {
        common: conformal_common(
            geometry,
            lon0_deg,
            x0,
            y0,
            1.0,
            domain_bounds(
                bounds,
                (-INVERSE_LIMIT, INVERSE_LIMIT),
                (-INVERSE_LIMIT, INVERSE_LIMIT),
            ),
        )?,
        setup: ConformalSetup::PolarStereographic {
            normalized_polar_scale: akm1,
            hemisphere_sign: sign,
            setup: match setup_profile {
                1.0 => PolarStereographicSetup::VariantA,
                2.0 => PolarStereographicSetup::VariantB,
                3.0 => PolarStereographicSetup::VariantC,
                _ => unreachable!("catalogued polar stereographic setup"),
            },
        },
    }
    .pack(direction)?;
    profile(
        profile_id,
        Method::PolarStereographic,
        direction,
        bounds,
        cuda,
        budget,
    )
}

fn conformal_common(
    geometry: Geometry,
    lon0_deg: f64,
    x0: f64,
    y0: f64,
    unit_to_metre: f64,
    domain: DomainBounds,
) -> Result<ConformalCommon> {
    Ok(ConformalCommon {
        semi_major_metres: geometry.a,
        eccentricity: geometry.e,
        eccentricity_squared: geometry.es,
        central_meridian_radians: checked_longitude(lon0_deg)?.to_radians(),
        false_easting_metres: x0,
        false_northing_metres: y0,
        x_unit_to_metre: unit_to_metre,
        y_unit_to_metre: unit_to_metre,
        domain,
    })
}

fn lcc_constants(
    geometry: Geometry,
    phi0: f64,
    phi1: f64,
    phi2: f64,
    k0: f64,
) -> Result<(f64, f64, f64)> {
    if !k0.is_finite() || k0 <= 0.0 {
        return Err(Error::InvalidArgument(
            "LCC k0 must be finite and positive".into(),
        ));
    }
    let m1 = m(phi1, geometry.es);
    let t1 = conformal_t(phi1, geometry.e);
    let n = if phi1 == phi2 {
        phi1.sin()
    } else {
        let m2 = m(phi2, geometry.es);
        let t2 = conformal_t(phi2, geometry.e);
        (m1 / m2).ln() / (t1 / t2).ln()
    };
    if !n.is_finite() || n == 0.0 {
        return Err(Error::Unsupported(
            "LCC standard parallels produce a zero/invalid cone".into(),
        ));
    }
    let f = m1 / (n * t1.powf(n));
    let rho0 = f * conformal_t(phi0, geometry.e).powf(n) * k0;
    if !f.is_finite()
        || f == 0.0
        || !rho0.is_finite()
        || f.is_sign_negative() != n.is_sign_negative()
    {
        return Err(Error::InvalidArgument(
            "invalid derived LCC setup constants".into(),
        ));
    }
    Ok((n, f, rho0))
}

fn conformal_t(phi: f64, e: f64) -> f64 {
    let sine = phi.sin();
    (std::f64::consts::FRAC_PI_4 - 0.5 * phi).tan() * (e * (e * sine).atanh()).exp()
}

fn scale_parameter(parameters: &ProjectionParameters) -> Result<f64> {
    match (parameters.contains("k"), parameters.contains("k_0")) {
        (true, true) => Err(Error::InvalidArgument(
            "projection stage must not specify both k and k_0".into(),
        )),
        (true, false) => parameters.number("k"),
        (false, true) => parameters.number("k_0"),
        (false, false) => Ok(1.0),
    }
}

fn adjacent_linear_unitconvert<'a>(
    projection: &SelectedOperationStage,
    direction: Direction,
    selected: &'a [SelectedOperationStage],
) -> Option<&'a SelectedOperationStage> {
    let position = selected
        .iter()
        .position(|candidate| candidate.index == projection.index)?;
    let candidate = match direction {
        Direction::Forward => selected.get(position + 1),
        Direction::Inverse => position
            .checked_sub(1)
            .and_then(|index| selected.get(index)),
        Direction::Composition => None,
    }?;
    if candidate.projection != "unitconvert" || is_angular_unitconvert(&candidate.definition) {
        return None;
    }
    Some(candidate)
}

fn require_adjacent_linear_unitconvert(
    projection: &SelectedOperationStage,
    direction: Direction,
    selected: &[SelectedOperationStage],
    external_unit: &str,
    budget: &Preparation,
) -> Result<()> {
    let conversion = adjacent_linear_unitconvert(projection, direction, selected).ok_or_else(|| {
        Error::Unsupported(
            "registered international-foot LCC profile is missing its adjacent linear unit conversion"
                .into(),
        )
    })?;
    let parameters = ProjectionParameters::parse(conversion, budget)?;
    parameters.require_keys(&["proj", "xy_in", "xy_out"], &[])?;
    let (expected_in, expected_out) = match direction {
        Direction::Forward => ("m", external_unit),
        Direction::Inverse => (external_unit, "m"),
        Direction::Composition => unreachable!(),
    };
    if parameters.text("xy_in")? != expected_in || parameters.text("xy_out")? != expected_out {
        return Err(budget.error(Error::Unsupported, format_args!(
            "registered international-foot LCC profile requires proj=unitconvert xy_in={expected_in} xy_out={expected_out}"
        )));
    }
    Ok(())
}

fn is_angular_unitconvert(definition: &str) -> bool {
    (definition.contains("xy_in=deg") && definition.contains("xy_out=rad"))
        || (definition.contains("xy_in=rad") && definition.contains("xy_out=deg"))
}

#[cfg(test)]
mod tests;
