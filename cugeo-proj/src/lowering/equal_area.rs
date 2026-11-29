// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Lowering of the equal-area projections: Albers Equal Area (AEA),
//! Cylindrical Equal Area (CEA) and Lambert Azimuthal Equal Area (LAEA).
//!
//! The conformal projections share this module's stage parameters,
//! geometry, domain bounds and profile shape.

use super::stage_parameters::{Fault, InverseToken, StageParameters, Syntax};
use crate::cuda_arguments::{
    AlbersProfile, CylindricalEqualAreaProfile, DomainBounds, EqualAreaCommon, EqualAreaParameters,
    EqualAreaSetup, LaeaMode,
};
use crate::generated::cuda_argument_layouts::slot;
use crate::lowering::{CrsIdentity, ProjectionProfile};
use crate::operation::{CudaPlanWire, Method};
use crate::plan::{Direction, SelectedOperationStage};
use crate::proj::crs::preparation::Preparation;
use crate::{Error, Result};

pub(super) const WGS84_A: f64 = 6_378_137.0;
const WGS84_F: f64 = 1.0 / 298.257_223_563;
const AUTHALIC_RADIUS: f64 = 6_371_007.180_918_474;
pub(super) const INVERSE_LIMIT: f64 = 100_000_000.0;
const CUSTOM_OBLIQUE_LAEA_CRS: &str =
    "+proj=laea +lat_0=35 +lon_0=10 +x_0=0 +y_0=0 +datum=WGS84 +units=m +type=crs";

#[derive(Clone, Copy)]
pub(super) struct Geometry {
    pub a: f64,
    pub f: f64,
    pub e: f64,
    pub es: f64,
    pub spherical: bool,
}

#[derive(Clone, Copy)]
pub(super) struct Bounds {
    lon_min: f64,
    lon_max: f64,
    lat_min: f64,
    lat_max: f64,
}

impl Bounds {
    pub(super) const fn new(lon_min: f64, lon_max: f64, lat_min: f64, lat_max: f64) -> Self {
        Self {
            lon_min,
            lon_max,
            lat_min,
            lat_max,
        }
    }
}

/// The parameters of one normalized equal-area or conformal stage.
pub(super) struct ProjectionParameters<'a> {
    parameters: StageParameters<'a>,
}

impl<'a> ProjectionParameters<'a> {
    /// Parse a projection stage lowered in `direction`.
    pub(super) fn for_direction(
        stage: &'a SelectedOperationStage,
        direction: Direction,
        budget: &'a Preparation,
    ) -> Result<Self> {
        if direction == Direction::Composition {
            return Err(Error::InvalidArgument(
                "a lowered CUDA projection stage must have a concrete direction".into(),
            ));
        }
        let expected_inverse = direction == Direction::Inverse;
        if stage.inverse != expected_inverse {
            return Err(budget.error(
                Error::InvalidArgument,
                format_args!(
                    "equal-area/conformal stage {} direction disagrees with its inverse flag",
                    stage.index
                ),
            ));
        }
        Self::parse(stage, budget)
    }

    pub(super) fn parse(
        stage: &'a SelectedOperationStage,
        budget: &'a Preparation,
    ) -> Result<Self> {
        const SYNTAX: Syntax = Syntax {
            strip_every_plus: false,
            ignored: &["step", "no_defs"],
            inverse: InverseToken::Flag,
            flags: true,
            reject_empty_values: false,
        };
        let parameters = StageParameters::parse(
            &stage.definition,
            SYNTAX,
            |fault| match fault {
                Fault::Bare { raw, .. } => budget.error(
                    Error::InvalidArgument,
                    format_args!(
                        "malformed normalized PROJ token {raw:?} in stage {}",
                        stage.index
                    ),
                ),
                Fault::Duplicate { key } => budget.error(
                    Error::InvalidArgument,
                    format_args!(
                        "duplicate normalized PROJ parameter {key:?} in stage {}",
                        stage.index
                    ),
                ),
                Fault::RepeatedInverse | Fault::EmptyValue { .. } => {
                    unreachable!("this syntax accepts a repeated inv and empty values")
                }
            },
            budget,
        )?;
        for key in parameters.keys() {
            if parameters.entry(key) == Some(None) && key != "R_A" {
                return Err(budget.error(
                    Error::InvalidArgument,
                    format_args!(
                        "malformed normalized PROJ flag {key:?} in stage {}",
                        stage.index
                    ),
                ));
            }
        }
        if parameters.inverse() != stage.inverse {
            return Err(budget.error(
                Error::InvalidArgument,
                format_args!(
                    "stage {} inverse flag disagrees with its normalized PROJ definition",
                    stage.index
                ),
            ));
        }
        let projection = parameters.value("proj").unwrap_or("");
        if projection != stage.projection {
            return Err(budget.error(
                Error::InvalidArgument,
                format_args!(
                    "stage {} projection {:?} disagrees with proj={projection}",
                    stage.index, stage.projection
                ),
            ));
        }
        if parameters.keys().any(|key| {
            matches!(
                key,
                "datum"
                    | "towgs84"
                    | "nadgrids"
                    | "geoidgrids"
                    | "grids"
                    | "catalog"
                    | "epoch"
                    | "t_epoch"
            )
        }) {
            return Err(budget.error(
                Error::Unsupported,
                format_args!(
                "equal-area/conformal projection stage {} contains datum, grid, or epoch semantics",
                stage.index
            ),
            ));
        }
        Ok(Self { parameters })
    }

    pub(super) fn preparation(&self) -> &'a Preparation {
        self.parameters.preparation()
    }

    pub(super) fn value(&self, key: &str) -> Option<&'a str> {
        self.parameters.value(key)
    }

    pub(super) fn contains(&self, key: &str) -> bool {
        self.parameters.contains(key)
    }

    pub(super) fn require_keys(&self, required: &[&str], optional: &[&str]) -> Result<()> {
        let budget = self.parameters.preparation();

        for key in required {
            if !self.parameters.contains(key) {
                return Err(budget.error(
                    Error::Unsupported,
                    format_args!(
                        "equal-area/conformal proj={} stage is missing required parameter {key}",
                        self.text("proj")?
                    ),
                ));
            }
        }
        for key in self.parameters.keys() {
            if !required.contains(&key) && !optional.contains(&key) {
                return Err(budget.error(
                    Error::Unsupported,
                    format_args!(
                        "equal-area/conformal proj={} stage contains unsupported parameter {key}",
                        self.text("proj")?
                    ),
                ));
            }
        }
        Ok(())
    }

    pub(super) fn text(&self, key: &str) -> Result<&'a str> {
        let budget = self.parameters.preparation();

        self.parameters.value(key).ok_or_else(|| {
            budget.error(
                Error::Unsupported,
                format_args!("normalized PROJ stage is missing {key}"),
            )
        })
    }

    pub(super) fn number(&self, key: &str) -> Result<f64> {
        let budget = self.parameters.preparation();

        let text = self.text(key)?;
        let value = text.parse::<f64>().map_err(|_| {
            budget.error(
                Error::InvalidArgument,
                format_args!("PROJ parameter {key}={text:?} is not numeric"),
            )
        })?;
        if !value.is_finite() {
            return Err(budget.error(
                Error::InvalidArgument,
                format_args!("PROJ parameter {key} must be finite"),
            ));
        }
        Ok(value)
    }

    pub(super) fn geometry(&self, allow_sphere: bool) -> Result<Geometry> {
        let budget = self.parameters.preparation();

        match (self.parameters.value("ellps"), self.parameters.value("R")) {
            (Some("WGS84"), None) => {
                let es = WGS84_F * (2.0 - WGS84_F);
                Ok(Geometry {
                    a: WGS84_A,
                    f: WGS84_F,
                    e: es.sqrt(),
                    es,
                    spherical: false,
                })
            }
            (None, Some(radius)) if allow_sphere => {
                let radius = radius.parse::<f64>().map_err(|_| {
                    Error::InvalidArgument("PROJ sphere radius is not numeric".into())
                })?;
                if !same(radius, AUTHALIC_RADIUS) {
                    return Err(budget.error(Error::Unsupported, format_args!(
                        "unsupported equal-area/conformal sphere radius {radius}; expected {AUTHALIC_RADIUS}"
                    )));
                }
                // PROJ's normalized stage text may round the authored radius
                // to 15 significant digits. Validate that serialization, then
                // lower the exact registry constant so the immutable CUDA
                // parameter block retains the canonical profile value.
                Ok(Geometry {
                    a: AUTHALIC_RADIUS,
                    f: 0.0,
                    e: 0.0,
                    es: 0.0,
                    spherical: true,
                })
            }
            (Some(_), Some(_)) => Err(Error::InvalidArgument(
                "projection stage must not specify both ellps and R".into(),
            )),
            (Some(ellipsoid), None) => Err(budget.error(Error::Unsupported, format_args!(
                "unsupported equal-area/conformal ellipsoid {ellipsoid:?}; only WGS84 is implemented"
            ))),
            (None, Some(_)) => Err(Error::Unsupported(
                "this equal-area/conformal method does not implement spherical geometry".into(),
            )),
            (None, None) => Err(Error::Unsupported(
                "equal-area/conformal projection stage must explicitly select ellps=WGS84 or the approved R"
                    .into(),
            )),
        }
    }
}

/// Lower one normalized PROJ `aea`, `cea` or `laea` stage to its registered
/// profile. Other projection names return `None`.
pub(crate) fn lower_supported_stage(
    stage: &SelectedOperationStage,
    direction: Direction,
    budget: &Preparation,
) -> Result<Option<ProjectionProfile>> {
    if !matches!(stage.projection.as_str(), "aea" | "cea" | "laea") {
        return Ok(None);
    }
    let parameters = ProjectionParameters::for_direction(stage, direction, budget)?;
    let profile = match stage.projection.as_str() {
        "aea" => lower_aea(&parameters, direction, budget)?,
        "cea" => lower_cea(&parameters, direction, budget)?,
        "laea" => lower_laea(&parameters, direction, budget)?,
        _ => unreachable!(),
    };
    Ok(Some(profile))
}

/// Lower an equal-area stage and bind a profile defined for one exact public
/// CRS to that CRS.
pub(crate) fn lower_stage(
    stage: &SelectedOperationStage,
    direction: Direction,
    source: &CrsIdentity,
    target: &CrsIdentity,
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
    if profile.profile_id == "custom-wgs84-oblique-laea"
        && !projected.matches_xy(CUSTOM_OBLIQUE_LAEA_CRS)?
    {
        return Err(budget.error(
            Error::Unsupported,
            format_args!(
                "selected oblique LAEA stage is not bound to the registered CRS {:?}",
                projected.canonical
            ),
        ));
    }
    Ok(Some(profile))
}

fn lower_aea(
    parameters: &ProjectionParameters,
    direction: Direction,
    budget: &Preparation,
) -> Result<ProjectionProfile> {
    parameters.require_keys(
        &["proj", "lat_0", "lon_0", "lat_1", "lat_2", "x_0", "y_0"],
        &["ellps", "R", "type", "units"],
    )?;
    require_optional_metre_metadata(parameters)?;
    let geometry = parameters.geometry(true)?;
    let phi0_deg = parameters.number("lat_0")?;
    let lon0_deg = parameters.number("lon_0")?;
    let phi1_deg = parameters.number("lat_1")?;
    let phi2_deg = parameters.number("lat_2")?;
    let x0 = parameters.number("x_0")?;
    let y0 = parameters.number("y_0")?;

    let (profile_id, bounds) = if !geometry.spherical
        && matches_numbers(
            &[phi0_deg, lon0_deg, phi1_deg, phi2_deg, x0, y0],
            &[-40.0, 175.0, -30.0, -50.0, 0.0, 0.0],
        ) {
        // The method is well-defined across the represented longitude range.
        // Unused AEA slots below carry the open gap between the two qualified
        // antimeridian intervals.
        (
            "epsg-9191-niwa-albers",
            Bounds::new(-180.0, 180.0, -60.0, -25.0),
        )
    } else if matches_numbers(
        &[phi0_deg, lon0_deg, phi1_deg, phi2_deg, x0, y0],
        &[23.0, -96.0, 29.5, 45.5, 0.0, 0.0],
    ) {
        (
            if geometry.spherical {
                "custom-aea-spherical-north"
            } else {
                "custom-aea-ellipsoidal-north"
            },
            Bounds::new(-130.0, -60.0, 10.0, 60.0),
        )
    } else if geometry.spherical
        && matches_numbers(
            &[phi0_deg, lon0_deg, phi1_deg, phi2_deg, x0, y0],
            &[-23.0, 96.0, -29.5, -45.5, 0.0, 0.0],
        )
    {
        (
            "custom-aea-spherical-south",
            Bounds::new(60.0, 130.0, -60.0, -10.0),
        )
    } else {
        return Err(unsupported_profile("aea", budget));
    };

    let phi0 = checked_latitude(phi0_deg, true, "lat_0", budget)?;
    let phi1 = checked_latitude(phi1_deg, false, "lat_1", budget)?;
    let phi2 = checked_latitude(phi2_deg, false, "lat_2", budget)?;
    let (n, c, rho0, qp) = aea_constants(geometry, phi0, phi1, phi2)?;
    let cuda = EqualAreaParameters {
        common: equal_area_common(
            geometry,
            lon0_deg,
            x0,
            y0,
            bounds,
            (-INVERSE_LIMIT, INVERSE_LIMIT),
            (-INVERSE_LIMIT, INVERSE_LIMIT),
        )?,
        setup: EqualAreaSetup::Albers {
            profile: match profile_id {
                "epsg-9191-niwa-albers" => AlbersProfile::Niwa,
                "custom-aea-ellipsoidal-north" => AlbersProfile::CustomEllipsoidalNorth,
                _ => AlbersProfile::Generic,
            },
            cone_constant: n,
            authalic_cone_constant: c,
            normalized_origin_radius: rho0,
            authalic_q_at_pole: qp,
            excluded_longitude_gap_degrees: (profile_id == "epsg-9191-niwa-albers")
                .then_some((-169.99, 155.0)),
        },
    }
    .pack(direction)?;
    profile(
        profile_id,
        Method::AlbersEqualArea,
        direction,
        bounds,
        cuda,
        budget,
    )
}

fn lower_cea(
    parameters: &ProjectionParameters,
    direction: Direction,
    budget: &Preparation,
) -> Result<ProjectionProfile> {
    parameters.require_keys(
        &["proj", "lat_ts", "lon_0", "x_0", "y_0"],
        &["ellps", "R", "type", "units"],
    )?;
    require_optional_metre_metadata(parameters)?;
    let geometry = parameters.geometry(true)?;
    let lat_ts_deg = parameters.number("lat_ts")?;
    let lon0_deg = parameters.number("lon_0")?;
    let x0 = parameters.number("x_0")?;
    let y0 = parameters.number("y_0")?;
    if !matches_numbers(&[lat_ts_deg, lon0_deg, x0, y0], &[30.0, 0.0, 0.0, 0.0]) {
        return Err(unsupported_profile("cea", budget));
    }
    let lat_ts = checked_latitude(lat_ts_deg, false, "lat_ts", budget)?;
    let k0 = m(lat_ts, geometry.es);
    if !k0.is_finite() || k0 <= 0.0 {
        return Err(Error::InvalidArgument(
            "CEA derived k0 must be finite and positive".into(),
        ));
    }
    let qp = authalic_q(1.0, geometry.e, geometry.es);
    let lat_limit = if geometry.spherical { 90.0 } else { 86.0 };
    let bounds = Bounds::new(-180.0, 180.0, -lat_limit, lat_limit);
    let pole_y = geometry.a * qp / (2.0 * k0);
    let cuda = EqualAreaParameters {
        common: equal_area_common(
            geometry,
            lon0_deg,
            x0,
            y0,
            bounds,
            (
                x0 - std::f64::consts::PI * geometry.a * k0,
                x0 + std::f64::consts::PI * geometry.a * k0,
            ),
            (y0 - pole_y, y0 + pole_y),
        )?,
        setup: EqualAreaSetup::Cylindrical {
            profile: if geometry.spherical {
                CylindricalEqualAreaProfile::Generic
            } else {
                CylindricalEqualAreaProfile::Epsg6933
            },
            authalic_q_at_pole: qp,
            standard_parallel_scale: k0,
        },
    }
    .pack(direction)?;
    profile(
        if geometry.spherical {
            "custom-spherical-cea-lat-ts-30"
        } else {
            "epsg-6933-ellipsoidal-cea"
        },
        Method::CylindricalEqualArea,
        direction,
        bounds,
        cuda,
        budget,
    )
}

fn lower_laea(
    parameters: &ProjectionParameters,
    direction: Direction,
    budget: &Preparation,
) -> Result<ProjectionProfile> {
    parameters.require_keys(
        &["proj", "lat_0", "lon_0", "x_0", "y_0", "ellps"],
        &["type", "units"],
    )?;
    require_optional_metre_metadata(parameters)?;
    let geometry = parameters.geometry(false)?;
    let phi0_deg = parameters.number("lat_0")?;
    let lon0_deg = parameters.number("lon_0")?;
    let x0 = parameters.number("x_0")?;
    let y0 = parameters.number("y_0")?;
    let (profile_id, mode, bounds) =
        if matches_numbers(&[phi0_deg, lon0_deg, x0, y0], &[0.0, 0.0, 0.0, 0.0]) {
            (
                "custom-laea-equatorial",
                1_u32,
                Bounds::new(-180.0, 180.0, -90.0, 90.0),
            )
        } else if matches_numbers(&[phi0_deg, lon0_deg, x0, y0], &[5.0, 20.0, 0.0, 0.0]) {
            (
                "epsg-10592-glance-africa-laea",
                0,
                Bounds::new(-31.68, 79.30, -43.89, 38.80),
            )
        } else if matches_numbers(&[phi0_deg, lon0_deg, x0, y0], &[35.0, 10.0, 0.0, 0.0]) {
            (
                "custom-wgs84-oblique-laea",
                0,
                Bounds::new(-180.0, 180.0, -90.0, 90.0),
            )
        } else if matches_numbers(&[phi0_deg, lon0_deg, x0, y0], &[90.0, 0.0, 0.0, 0.0]) {
            (
                "epsg-6931-north-polar-laea",
                2,
                Bounds::new(-180.0, 180.0, 0.0, 90.0),
            )
        } else if matches_numbers(&[phi0_deg, lon0_deg, x0, y0], &[-90.0, 0.0, 0.0, 0.0]) {
            (
                "epsg-6932-south-polar-laea",
                3,
                Bounds::new(-180.0, 180.0, -90.0, 0.0),
            )
        } else {
            return Err(unsupported_profile("laea", budget));
        };
    let phi0 = checked_latitude(phi0_deg, true, "lat_0", budget)?;
    let qp = authalic_q(1.0, geometry.e, geometry.es);
    let beta0 = (authalic_q(phi0.sin(), geometry.e, geometry.es) / qp).asin();
    let rq = (0.5 * qp).sqrt();
    let d = if mode >= 2 {
        1.0
    } else {
        m(phi0, geometry.es) / (rq * beta0.cos())
    };
    if ![qp, beta0, rq, d].iter().all(|value| value.is_finite())
        || qp <= 0.0
        || rq <= 0.0
        || d <= 0.0
    {
        return Err(Error::InvalidArgument(
            "invalid derived LAEA setup constants".into(),
        ));
    }
    let cuda = EqualAreaParameters {
        common: equal_area_common(
            geometry,
            lon0_deg,
            x0,
            y0,
            bounds,
            (-INVERSE_LIMIT, INVERSE_LIMIT),
            (-INVERSE_LIMIT, INVERSE_LIMIT),
        )?,
        setup: EqualAreaSetup::LambertAzimuthal {
            mode: match mode {
                0 if profile_id == "custom-wgs84-oblique-laea" => LaeaMode::CustomWgs84Oblique,
                0 => LaeaMode::Oblique,
                1 => LaeaMode::Equatorial,
                2 => LaeaMode::NorthPolar,
                3 => LaeaMode::SouthPolar,
                _ => unreachable!("catalogued LAEA mode"),
            },
            normalized_authalic_radius: rq,
            axis_adjustment: d,
            authalic_q_at_pole: qp,
            sine_authalic_origin_latitude: beta0.sin(),
            cosine_authalic_origin_latitude: beta0.cos(),
            geodetic_origin_latitude_radians: phi0,
            authalic_origin_latitude_radians: beta0,
        },
    }
    .pack(direction)?;
    profile(
        profile_id,
        Method::LambertAzimuthalEqualArea,
        direction,
        bounds,
        cuda,
        budget,
    )
}

fn equal_area_common(
    geometry: Geometry,
    lon0_deg: f64,
    x0: f64,
    y0: f64,
    bounds: Bounds,
    projected_x: (f64, f64),
    projected_y: (f64, f64),
) -> Result<EqualAreaCommon> {
    Ok(EqualAreaCommon {
        semi_major_metres: geometry.a,
        eccentricity: geometry.e,
        eccentricity_squared: geometry.es,
        central_meridian_radians: checked_longitude(lon0_deg)?.to_radians(),
        false_easting_metres: x0,
        false_northing_metres: y0,
        domain: domain_bounds(bounds, projected_x, projected_y),
    })
}

pub(super) fn domain_bounds(
    bounds: Bounds,
    projected_x: (f64, f64),
    projected_y: (f64, f64),
) -> DomainBounds {
    DomainBounds {
        longitude_degrees: (bounds.lon_min, bounds.lon_max),
        latitude_degrees: (bounds.lat_min, bounds.lat_max),
        projected_x,
        projected_y,
    }
}

pub(super) fn profile(
    profile_id: &str,
    method: Method,
    direction: Direction,
    bounds: Bounds,
    cuda: CudaPlanWire,
    budget: &Preparation,
) -> Result<ProjectionProfile> {
    let conformal = matches!(
        method,
        Method::LambertConformalConic | Method::PolarStereographic
    );
    let inverse = if conformal {
        [
            cuda.parameters[slot::conformal_lcc::INVERSE_X_MIN],
            cuda.parameters[slot::conformal_lcc::INVERSE_X_MAX],
            cuda.parameters[slot::conformal_lcc::INVERSE_Y_MIN],
            cuda.parameters[slot::conformal_lcc::INVERSE_Y_MAX],
        ]
    } else {
        [
            cuda.parameters[slot::equal_area_aea::INVERSE_X_MIN_METRES],
            cuda.parameters[slot::equal_area_aea::INVERSE_X_MAX_METRES],
            cuda.parameters[slot::equal_area_aea::INVERSE_Y_MIN_METRES],
            cuda.parameters[slot::equal_area_aea::INVERSE_Y_MAX_METRES],
        ]
    };
    let mut domain = budget.object([
        ("profile", budget.value(&(profile_id))?),
        (
            "longitude_representation_degrees",
            budget.array([
                budget.value(&(bounds.lon_min))?,
                budget.value(&(bounds.lon_max))?,
            ])?,
        ),
        (
            "latitude_degrees",
            budget.array([
                budget.value(&(bounds.lat_min))?,
                budget.value(&(bounds.lat_max))?,
            ])?,
        ),
    ])?;
    let domain_object = domain.as_object_mut().expect("profile domain is an object");
    let (x_unit, y_unit) = if conformal {
        (
            cuda.parameters[slot::conformal_lcc::X_UNIT_TO_METRE],
            cuda.parameters[slot::conformal_lcc::Y_UNIT_TO_METRE],
        )
    } else {
        (1.0, 1.0)
    };
    let native_projected_units = x_unit != 1.0 || y_unit != 1.0;
    if !native_projected_units {
        budget.insert(
            domain_object,
            "inverse_easting_metres",
            budget.array([budget.value(&(inverse[0]))?, budget.value(&(inverse[1]))?])?,
        )?;
        budget.insert(
            domain_object,
            "inverse_northing_metres",
            budget.array([budget.value(&(inverse[2]))?, budget.value(&(inverse[3]))?])?,
        )?;
    } else {
        budget.insert(
            domain_object,
            "inverse_x_native_units",
            budget.array([budget.value(&(inverse[0]))?, budget.value(&(inverse[1]))?])?,
        )?;
        budget.insert(
            domain_object,
            "inverse_y_native_units",
            budget.array([budget.value(&(inverse[2]))?, budget.value(&(inverse[3]))?])?,
        )?;
        budget.insert(domain_object, "x_unit_to_metre", budget.value(&(x_unit))?)?;
        budget.insert(domain_object, "y_unit_to_metre", budget.value(&(y_unit))?)?;
    }
    Ok(ProjectionProfile {
        profile_id: budget.string(profile_id)?,
        base_geographic_crs: if cuda.parameters[slot::equal_area_aea::ECCENTRICITY_SQUARED] == 0.0 {
            budget.format(format_args!(
                "+proj=longlat +R={} +type=crs",
                cuda.parameters[slot::equal_area_aea::SEMI_MAJOR_METRES]
            ))?
        } else {
            budget.string("EPSG:4326")?
        },
        method,
        direction,
        zone: 0,
        south: false,
        projected_unit_to_metre: [x_unit, y_unit],
        domain,
        cuda: Some(cuda),
        transverse_mercator: None,
    })
}

fn aea_constants(
    geometry: Geometry,
    phi0: f64,
    phi1: f64,
    phi2: f64,
) -> Result<(f64, f64, f64, f64)> {
    let m1 = m(phi1, geometry.es);
    let q1 = authalic_q(phi1.sin(), geometry.e, geometry.es);
    let q2 = authalic_q(phi2.sin(), geometry.e, geometry.es);
    let n = if phi1 == phi2 {
        phi1.sin()
    } else {
        (m1 * m1 - m(phi2, geometry.es).powi(2)) / (q2 - q1)
    };
    if !n.is_finite() || n == 0.0 {
        return Err(Error::Unsupported(
            "AEA standard parallels produce a zero/invalid cone".into(),
        ));
    }
    let c = m1 * m1 + n * q1;
    let q0 = authalic_q(phi0.sin(), geometry.e, geometry.es);
    let radicand = c - n * q0;
    let qp = authalic_q(1.0, geometry.e, geometry.es);
    if !c.is_finite() || radicand < 0.0 || !qp.is_finite() || qp <= 0.0 {
        return Err(Error::InvalidArgument(
            "invalid derived AEA setup constants".into(),
        ));
    }
    let rho0 = radicand.sqrt() / n;
    if !rho0.is_finite() || c - n * qp < -32.0 * f64::EPSILON || c + n * qp < -32.0 * f64::EPSILON {
        return Err(Error::InvalidArgument(
            "AEA profile has an invalid polar radicand".into(),
        ));
    }
    Ok((n, c, rho0, qp))
}

pub(super) fn m(phi: f64, es: f64) -> f64 {
    phi.cos() / (1.0 - es * phi.sin().powi(2)).sqrt()
}

fn authalic_q(sine: f64, e: f64, es: f64) -> f64 {
    if e == 0.0 {
        2.0 * sine
    } else {
        let e_sine = e * sine;
        (1.0 - es)
            * (sine / (1.0 - e_sine * e_sine) - 0.5 * ((1.0 - e_sine) / (1.0 + e_sine)).ln() / e)
    }
}

pub(super) fn checked_latitude(
    value: f64,
    allow_pole: bool,
    name: &str,
    budget: &Preparation,
) -> Result<f64> {
    let limit_ok = if allow_pole {
        value.abs() <= 90.0
    } else {
        value.abs() < 90.0
    };
    if !limit_ok {
        return Err(budget.error(
            Error::InvalidArgument,
            format_args!("{name} is outside its supported latitude interval"),
        ));
    }
    Ok(value.to_radians())
}

pub(super) fn checked_longitude(value: f64) -> Result<f64> {
    if !value.is_finite() || !(-180.0..=180.0).contains(&value) {
        return Err(Error::InvalidArgument(
            "central longitude must be in [-180,180] degrees".into(),
        ));
    }
    Ok(value)
}

pub(super) fn require_optional_metre_metadata(parameters: &ProjectionParameters) -> Result<()> {
    let budget = parameters.preparation();

    if let Some(units) = parameters.value("units") {
        if units != "m" {
            return Err(budget.error(Error::Unsupported, format_args!(
                "equal-area/conformal projection stage units={units:?}; axis/unit normalization must supply metres"
            )));
        }
    }
    if let Some(kind) = parameters.value("type") {
        if kind != "crs" {
            return Err(budget.error(
                Error::Unsupported,
                format_args!("unsupported PROJ type={kind:?}"),
            ));
        }
    }
    Ok(())
}

pub(super) fn matches_numbers(actual: &[f64], expected: &[f64]) -> bool {
    actual.len() == expected.len() && actual.iter().zip(expected).all(|(&a, &b)| same(a, b))
}

pub(super) fn same(actual: f64, expected: f64) -> bool {
    (actual - expected).abs() <= 8.0 * f64::EPSILON * expected.abs().max(1.0)
}

pub(super) fn unsupported_profile(projection: &str, budget: &Preparation) -> Error {
    budget.error(Error::Unsupported, format_args!(
        "proj={projection} parameters do not exactly match a registered equal-area/conformal profile"
    ))
}

#[cfg(test)]
mod tests;
