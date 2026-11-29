// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[cfg(any(test, feature = "cuda", feature = "experimental-plan-export"))]
use crate::cuda_arguments::FixedUtmParameters;
use crate::cuda_arguments::{CylindricalParameters, CylindricalProfile};
use crate::lowering::TransverseMercatorSelection;
use crate::operation::{CudaPlanWire, Method};
use crate::plan::{Direction, SelectedOperationStage};
use crate::proj::crs::preparation::{self, Preparation};
use crate::proj::TransverseMercatorAlgorithm;
use crate::{Error, Result};

const WGS84_A: f64 = 6_378_137.0;
const WGS84_F: f64 = 1.0 / 298.257_223_563;
const WEB_MERCATOR_LIMIT: f64 = 85.051_128_779_806_6;

pub(crate) struct CrsIdentity<'a> {
    pub canonical: String,
    pub epsg: Option<u32>,
    horizontal: std::cell::OnceCell<Result<crate::Crs>>,
    preparation: &'a Preparation,
}

impl<'a> CrsIdentity<'a> {
    pub(crate) fn preparation(&self) -> &'a Preparation {
        self.preparation
    }
    pub(crate) fn horizontal(&self) -> Result<&crate::Crs> {
        self.horizontal
            .get_or_init(|| self.parse_horizontal())
            .as_ref()
            .map_err(|error| self.preparation.cloned(error).unwrap_or_else(|error| error))
    }

    fn parse_horizontal(&self) -> Result<crate::Crs> {
        self.preparation.retain(3 * std::mem::size_of::<usize>())?;
        Self::admit_horizontal(
            crate::Crs::prepared_definition(&self.canonical, self.preparation)?,
            self.preparation,
        )
    }

    fn admit_horizontal(crs: crate::Crs, budget: &Preparation) -> Result<crate::Crs> {
        let (info, bytes, _) = crs.prepared_info(budget)?;
        let horizontal = matches!(info.kind, 12 | 15) && info.axis_info.len() == 2;
        drop(info);
        budget.release(bytes);
        if !horizontal {
            return Err(budget.error(
                Error::Unsupported,
                format_args!("projection plans require complete two-dimensional horizontal CRSs"),
            ));
        }
        Ok(crs)
    }

    pub(crate) fn admit_pair(source: &Self, target: &Self) -> Result<()> {
        let source = source.horizontal()?;
        target
            .horizontal
            .get_or_init(|| {
                Self::admit_horizontal(
                    source.prepared_related_definition(&target.canonical, target.preparation)?,
                    target.preparation,
                )
            })
            .as_ref()
            .map_err(|error| {
                target
                    .preparation
                    .cloned(error)
                    .unwrap_or_else(|error| error)
            })?;
        Ok(())
    }

    /// Match a complete catalog definition for traditional X/Y execution;
    /// declared geographic axis order remains part of public CRS equality.
    pub(super) fn matches_xy(&self, definition: &str) -> Result<bool> {
        let crs = self.horizontal()?;
        crs.equivalent(
            &crs.prepared_related_definition(definition, self.preparation)?,
            true,
        )
    }

    fn fixed_catalog_epsg(&self) -> Result<Option<u32>> {
        let crs = self.horizontal()?;
        if let Some(epsg) = self.epsg {
            return Ok(fixed_catalog_codes().find(|code| *code == epsg));
        }
        crs.equivalent_catalog_epsg_prepared(fixed_catalog_codes(), self.preparation)
    }

    pub fn from_epsg(epsg: u32, preparation: &'a Preparation) -> Result<Self> {
        Ok(Self {
            canonical: preparation.format(format_args!("EPSG:{epsg}"))?,
            epsg: Some(epsg),
            horizontal: std::cell::OnceCell::new(),
            preparation,
        })
    }

    /// Read `EPSG:<digits>` as that EPSG code. Every other definition keeps its
    /// text for PROJ to judge.
    pub fn parse(value: &str, preparation: &'a Preparation) -> Result<Self> {
        let value = value.trim();
        if let Some((authority, code)) = value.split_once(':') {
            if authority.eq_ignore_ascii_case("EPSG")
                && !code.is_empty()
                && code.bytes().all(|byte| byte.is_ascii_digit())
            {
                if let Ok(epsg) = code.parse::<u32>() {
                    return Self::from_epsg(epsg, preparation);
                }
            }
        }
        Ok(Self {
            canonical: preparation.string(value)?,
            epsg: None,
            horizontal: std::cell::OnceCell::new(),
            preparation,
        })
    }
}

#[derive(Clone)]
pub(crate) struct ProjectionProfile {
    pub profile_id: String,
    pub base_geographic_crs: String,
    pub method: Method,
    pub direction: Direction,
    pub zone: u8,
    pub south: bool,
    pub projected_unit_to_metre: [f64; 2],
    pub domain: serde_json::Value,
    /// `None` for fixed WGS84 UTM, which retains zone/hemisphere until CUDA
    /// preparation resolves the loaded runtime arithmetic. A fixed-zone GRS80
    /// UTM wire leaves its arithmetic unset until then; other profiles have
    /// packed arguments.
    pub cuda: Option<CudaPlanWire>,
    /// The algorithm PROJ runs for a `tmerc` or `utm` stage; `None` for
    /// other projections.
    pub transverse_mercator: Option<TransverseMercatorSelection>,
}

preparation::heap_fields!(ProjectionProfile => profile_id, base_geographic_crs, domain);

impl ProjectionProfile {
    #[cfg(any(test, feature = "cuda", feature = "experimental-plan-export"))]
    pub(crate) fn resolve_cuda(&self) -> Result<CudaPlanWire> {
        match self.cuda {
            Some(wire) => crate::cuda_arguments::resolve_runtime_arithmetic(wire),
            None => FixedUtmParameters {
                arithmetic: crate::cuda_arguments::UtmProfile::current()?,
                zone: self.zone,
                south: self.south,
            }
            .pack(self.direction),
        }
    }

    pub fn artifact_id(&self) -> &'static str {
        if self.method == Method::Utm && self.cuda.as_ref().is_some_and(|wire| wire.variant == 1) {
            "cuda-c-tmerc-general-fp64-v1"
        } else {
            self.method.cuda_artifact()
        }
    }
}

/// Lower the selected operation's projection stages to registered profiles.
/// `transverse_mercator_default` is the algorithm of the PROJ context that
/// selected the operation for a `tmerc` or `utm` stage that names none.
pub(crate) fn lower_operation(
    source: &CrsIdentity,
    target: &CrsIdentity,
    selected: &[SelectedOperationStage],
    transverse_mercator_default: TransverseMercatorAlgorithm,
) -> Result<Vec<ProjectionProfile>> {
    let budget = source.preparation();

    validate_normalization_stages(selected, budget)?;
    if let (Some(source), Some(target)) =
        (source.fixed_catalog_epsg()?, target.fixed_catalog_epsg()?)
    {
        if source != target {
            let mut profiles = budget.vector(if source == 4326 || target == 4326 {
                1
            } else {
                2
            })?;
            if source == 4326 || target == 4326 {
                profiles.push(lower_epsg_profile(source, target, budget)?);
            } else {
                profiles.push(lower_epsg_profile(source, 4326, budget)?);
                profiles.push(lower_epsg_profile(4326, target, budget)?);
            }
            validate_selected_projection_stages(
                &mut profiles,
                selected,
                transverse_mercator_default,
                budget,
            )?;
            validate_executable_profiles(&profiles, budget)?;
            return Ok(profiles);
        }
    }

    let projection_stages = budget.collect(
        selected
            .iter()
            .filter(|stage| !is_normalization_stage(&stage.projection)),
    )?;
    if !(1..=2).contains(&projection_stages.len()) {
        return Err(budget.error(
            Error::Unsupported,
            format_args!(
                "selected PROJ operation has {} native projection stages; one or two are required",
                projection_stages.len()
            ),
        ));
    }
    let mut profiles = budget.vector(projection_stages.len())?;
    for stage in projection_stages {
        profiles.push(lower_projection_stage(
            stage,
            Some(StageContext {
                source,
                target,
                selected,
            }),
            transverse_mercator_default,
            budget,
        )?);
    }
    bind_exact_base_crs(source, target, &mut profiles)?;
    super::repair::validate_operation_crs(source, target, &profiles)?;
    validate_executable_profiles(&profiles, budget)?;
    Ok(profiles)
}

/// The requested CRS pair and the full selected operation around a stage.
/// Profiles bound to one exact CRS, and profiles that absorb an adjacent unit
/// conversion, lower only with it.
#[derive(Clone, Copy)]
struct StageContext<'a> {
    source: &'a CrsIdentity<'a>,
    target: &'a CrsIdentity<'a>,
    selected: &'a [SelectedOperationStage],
}

fn stage_direction(stage: &SelectedOperationStage) -> Direction {
    if stage.inverse {
        Direction::Inverse
    } else {
        Direction::Forward
    }
}

/// Lower one projection stage to its registered profile, or explain why it
/// has none.
fn lower_projection_stage(
    stage: &SelectedOperationStage,
    context: Option<StageContext<'_>>,
    transverse_mercator_default: TransverseMercatorAlgorithm,
    budget: &Preparation,
) -> Result<ProjectionProfile> {
    let direction = stage_direction(stage);
    let lowered = match (stage.projection.as_str(), context) {
        ("utm", _) => lower_utm_stage(stage, direction, budget).map(Some),
        ("webmerc", None) => lower_webmerc_stage(stage, direction, budget).map(Some),
        ("tmerc", Some(context)) => super::tmerc::lower_stage(
            stage,
            direction,
            context.source,
            context.target,
            context.selected,
            budget,
        ),
        ("merc" | "eqc", _) => super::cylindrical::lower_stage(stage, direction, budget),
        ("lcc" | "stere", Some(context)) => super::conformal::lower_stage(
            stage,
            direction,
            context.source,
            context.target,
            context.selected,
            budget,
        ),
        ("aea" | "cea" | "laea", Some(context)) => {
            super::equal_area::lower_stage(stage, direction, context.source, context.target, budget)
        }
        ("lcc" | "stere", None) => {
            super::conformal::lower_supported_stage(stage, direction, budget)
        }
        ("aea" | "cea" | "laea", None) => {
            super::equal_area::lower_supported_stage(stage, direction, budget)
        }
        ("ortho" | "gnom" | "aeqd", _) => super::azimuthal::lower_stage(stage, direction, budget),
        ("sinu" | "robin", _) => super::sinu_robin::lower_stage(stage, direction, budget),
        ("eqearth" | "moll" | "eck4" | "eck6" | "natearth", _) => {
            super::world::lower_stage(stage, direction, budget)
        }
        ("omerc" | "somerc" | "krovak" | "geos", _) => {
            super::specialized::lower_stage(stage, direction, budget)
        }
        ("sterea" | "wintri", _) => super::repair::lower_stage(stage, direction, budget),
        _ => Ok(None),
    }?;
    let mut profile = lowered.ok_or_else(|| {
        budget.error(
            Error::Unsupported,
            format_args!(
                "selected PROJ projection stage {:?} has no native lowering",
                stage.definition
            ),
        )
    })?;
    let profile_id = exact_profile_id(stage, &profile, budget)?;
    budget.replace(&mut profile.profile_id, profile_id)?;
    if matches!(stage.projection.as_str(), "utm" | "tmerc") {
        profile.transverse_mercator = Some(native_transverse_mercator(
            stage,
            transverse_mercator_default,
            budget,
        )?);
    }
    Ok(profile)
}

fn native_transverse_mercator(
    stage: &SelectedOperationStage,
    transverse_mercator_default: TransverseMercatorAlgorithm,
    budget: &Preparation,
) -> Result<TransverseMercatorSelection> {
    TransverseMercatorSelection::of_stage(stage, transverse_mercator_default, budget)?
        .require_native(
            format_args!("selected PROJ stage {:?}", stage.definition),
            budget,
        )
}

/// Lower one projection stage of a typed route to its registered profile.
///
/// The stage reads and writes metres on its projected side, as the PROJ
/// stage does; adjacent unit conversions stay separate route steps. A
/// profile that is defined only together with a requested CRS or an absorbed
/// unit conversion has no route form. `transverse_mercator_default` is the
/// algorithm of the PROJ context that selected the route.
pub(crate) fn lower_route_projection(
    stage: &SelectedOperationStage,
    transverse_mercator_default: TransverseMercatorAlgorithm,
    budget: &Preparation,
) -> Result<ProjectionProfile> {
    let profile = lower_projection_stage(stage, None, transverse_mercator_default, budget)?;
    if profile.projected_unit_to_metre != [1.0, 1.0] {
        return Err(budget.error(
            Error::Unsupported,
            format_args!(
                "native profile {:?} absorbs a projected unit conversion and has no route form",
                profile.profile_id
            ),
        ));
    }
    validate_executable_profiles(std::slice::from_ref(&profile), budget)?;
    Ok(profile)
}

fn lower_utm_stage(
    stage: &SelectedOperationStage,
    direction: Direction,
    budget: &Preparation,
) -> Result<ProjectionProfile> {
    let utm = super::tmerc::parse_utm_stage(stage, direction, budget)?;
    match utm.ellipsoid.as_str() {
        "WGS84" => lower_wgs84_utm(utm.zone, utm.south, direction, budget),
        "GRS80" => super::tmerc::lower_grs80_utm(utm.zone, utm.south, direction, budget),
        other => Err(budget.error(Error::Unsupported, format_args!(
            "selected PROJ stage {:?} uses ellipsoid {other}; UTM profiles exist for WGS84 and GRS80",
            stage.definition
        ))),
    }
}

/// Lower a PROJ `webmerc` stage. Only the EPSG:3857 parameters are accepted.
fn lower_webmerc_stage(
    stage: &SelectedOperationStage,
    direction: Direction,
    budget: &Preparation,
) -> Result<ProjectionProfile> {
    if stage.inverse != (direction == Direction::Inverse) {
        return Err(budget.error(
            Error::Unsupported,
            format_args!(
                "selected PROJ stage {:?} does not match requested {direction:?} direction",
                stage.definition
            ),
        ));
    }
    let tokens = super::tmerc::StageTokens::parse(stage, budget)?;
    tokens.require_only(&["proj", "inv", "lat_0", "lon_0", "x_0", "y_0", "ellps"])?;
    tokens.require_text("proj", "webmerc")?;
    tokens.require_flag("inv", stage.inverse)?;
    tokens.require_text("ellps", "WGS84")?;
    for key in ["lat_0", "lon_0", "x_0", "y_0"] {
        tokens.require_number(key, 0.0)?;
    }
    match direction {
        Direction::Forward => lower_epsg_profile(4326, 3857, budget),
        Direction::Inverse => lower_epsg_profile(3857, 4326, budget),
        Direction::Composition => unreachable!("a stage has a single direction"),
    }
}

fn validate_executable_profiles(
    profiles: &[ProjectionProfile],
    budget: &Preparation,
) -> Result<()> {
    for profile in profiles {
        let Some(registered) = crate::registry::profile(&profile.profile_id) else {
            return Err(budget.error(
                Error::Unsupported,
                format_args!(
                    "native profile {:?} is not registered for execution",
                    profile.profile_id
                ),
            ));
        };
        validate_registered_profile(registered, budget)?;
        if registered.implementation_limits.is_none() != profile.domain.is_null() {
            return Err(budget.error(
                Error::Unsupported,
                format_args!(
                    "profile {} catalog limits disagree with its lowered execution domain",
                    profile.profile_id
                ),
            ));
        }
    }
    Ok(())
}

fn validate_registered_profile(
    profile: &crate::registry::Profile,
    budget: &Preparation,
) -> Result<()> {
    if profile.is_native_executable() {
        Ok(())
    } else {
        Err(budget.error(
            Error::Unsupported,
            format_args!(
                "native profile {:?} is not executable: registry scope={:?}, status={:?}",
                profile.id, profile.scope, profile.status
            ),
        ))
    }
}

fn bind_exact_base_crs(
    source: &CrsIdentity,
    target: &CrsIdentity,
    profiles: &mut [ProjectionProfile],
) -> Result<()> {
    let budget = source.preparation();
    if profiles.len() == 1 {
        let geographic = match profiles[0].direction {
            Direction::Forward if source.epsg.is_none() => Some(&source.canonical),
            Direction::Inverse if target.epsg.is_none() => Some(&target.canonical),
            _ => None,
        };
        if let Some(geographic) = geographic {
            let definition = budget.string(geographic)?;
            budget.replace(&mut profiles[0].base_geographic_crs, definition)?;
        }
    } else if profiles.len() == 2
        && source.epsg.is_none()
        && target.epsg.is_none()
        && profiles
            .iter()
            .all(|profile| profile.base_geographic_crs == "EPSG:4326")
    {
        for profile in profiles {
            let definition = budget.string("+proj=longlat +ellps=WGS84 +type=crs")?;
            budget.replace(&mut profile.base_geographic_crs, definition)?;
        }
    }
    Ok(())
}

fn validate_normalization_stages(
    selected: &[SelectedOperationStage],
    budget: &Preparation,
) -> Result<()> {
    // General Transverse Mercator validates and absorbs its exact adjacent
    // metre/foot conversion in the context-aware family lowerer.
    let has_linear_normalization_consumer = selected
        .iter()
        .any(|stage| matches!(stage.projection.as_str(), "tmerc" | "lcc"));
    let non_noop = budget.collect(selected.iter().filter(|stage| stage.projection != "noop"))?;
    for (position, stage) in non_noop.iter().copied().enumerate() {
        match stage.projection.as_str() {
            "unitconvert" => {
                let angular = (stage.definition.contains("xy_in=deg")
                    && stage.definition.contains("xy_out=rad"))
                    || (stage.definition.contains("xy_in=rad")
                        && stage.definition.contains("xy_out=deg"));
                if !angular {
                    let projection_consumes =
                        |candidate: &&SelectedOperationStage, inverse: bool| {
                            candidate.inverse == inverse
                                && matches!(candidate.projection.as_str(), "tmerc" | "lcc")
                        };
                    let on_projected_side = position
                        .checked_sub(1)
                        .and_then(|index| non_noop.get(index))
                        .is_some_and(|candidate| projection_consumes(candidate, false))
                        || non_noop
                            .get(position + 1)
                            .is_some_and(|candidate| projection_consumes(candidate, true));
                    if !has_linear_normalization_consumer || !on_projected_side {
                        return Err(budget.error(Error::Unsupported, format_args!(
                            "selected linear or nonstandard unit conversion is not executable: {:?}",
                            stage.definition
                        )));
                    }
                }
            }
            "axisswap" => {
                return Err(budget.error(
                    Error::Unsupported,
                    format_args!(
                    "selected axis swap is not executable by the current native stage graph: {:?}",
                    stage.definition
                ),
                ))
            }
            _ => {}
        }
    }
    Ok(())
}

fn exact_profile_id(
    stage: &SelectedOperationStage,
    profile: &ProjectionProfile,
    budget: &Preparation,
) -> Result<String> {
    if !profile.profile_id.is_empty() {
        return budget.string(&profile.profile_id);
    }
    if let Some(value) = profile
        .domain
        .get("profile")
        .and_then(serde_json::Value::as_str)
    {
        return budget.string(value);
    }
    use sha2::{Digest, Sha256};
    let definition = stage
        .definition
        .strip_prefix("inv ")
        .unwrap_or(&stage.definition);
    let digest = budget.format(format_args!("{:x}", Sha256::digest(definition.as_bytes())))?;
    budget.format(format_args!(
        "{}-selected-{}",
        profile.method.projection_stage(),
        &digest[..16]
    ))
}

fn is_normalization_stage(projection: &str) -> bool {
    matches!(projection, "unitconvert" | "axisswap" | "noop")
}

fn fixed_catalog_codes() -> impl Iterator<Item = u32> + Clone {
    [4326, 3857, 3395, 4087]
        .into_iter()
        .chain(32601..=32660)
        .chain(32701..=32760)
}

pub(crate) fn family(crs: &crate::Crs, budget: &Preparation) -> Result<crate::CrsFamily> {
    use crate::CrsFamily;
    let Some(code) = crs.family_catalog_epsg(fixed_catalog_codes(), budget)? else {
        return Ok(CrsFamily::Unlisted);
    };
    if code == 4326 {
        return Ok(CrsFamily::Wgs84Geographic);
    }
    Ok(match lower_epsg_profile(4326, code, budget)?.method {
        Method::Utm => CrsFamily::Wgs84Utm,
        Method::WebMercator => CrsFamily::WebMercator,
        Method::Mercator => CrsFamily::WorldMercator,
        Method::EquidistantCylindrical => CrsFamily::EquidistantCylindrical,
        _ => {
            return Err(Error::Unsupported(
                "missing capability: fixed catalog projection has no family".into(),
            ))
        }
    })
}

fn validate_selected_projection_stages(
    profiles: &mut [ProjectionProfile],
    selected: &[SelectedOperationStage],
    transverse_mercator_default: TransverseMercatorAlgorithm,
    budget: &Preparation,
) -> Result<()> {
    let selected = budget.collect(
        selected
            .iter()
            .filter(|stage| !is_normalization_stage(&stage.projection)),
    )?;
    if selected.len() != profiles.len() {
        return Err(budget.error(
            Error::Unsupported,
            format_args!(
            "selected PROJ operation has {} projection stages, but the native profile requires {}",
            selected.len(),
            profiles.len()
        ),
        ));
    }
    for (profile, selected) in profiles.iter_mut().zip(selected) {
        let expected = match profile.method {
            Method::Utm => "utm",
            Method::WebMercator => "webmerc",
            Method::Mercator => "merc",
            Method::EquidistantCylindrical => "eqc",
            _ => {
                return Err(budget.error(
                    Error::Unsupported,
                    format_args!(
                        "no selected-operation validator exists for {}",
                        profile.method.profile_id()
                    ),
                ))
            }
        };
        let expected_inverse = profile.direction == Direction::Inverse;
        if selected.projection != expected || selected.inverse != expected_inverse {
            return Err(budget.error(
                Error::Unsupported,
                format_args!(
                    "selected PROJ stage {:?} does not match native {} direction",
                    selected.definition,
                    profile.method.profile_id()
                ),
            ));
        }
        if profile.method == Method::Utm {
            profile.transverse_mercator = Some(native_transverse_mercator(
                selected,
                transverse_mercator_default,
                budget,
            )?);
        }
    }
    Ok(())
}

fn lower_epsg_profile(source: u32, target: u32, budget: &Preparation) -> Result<ProjectionProfile> {
    let direction = if source == 4326 {
        Direction::Forward
    } else if target == 4326 {
        Direction::Inverse
    } else {
        return Err(unsupported_pair(source, target, budget));
    };
    let projected = if direction == Direction::Forward {
        target
    } else {
        source
    };
    if let Ok((zone, south)) = parse_utm(projected, budget) {
        return lower_wgs84_utm(zone, south, direction, budget);
    }
    let (method, lat_limit) = match projected {
        3857 => (Method::WebMercator, WEB_MERCATOR_LIMIT),
        3395 => (Method::Mercator, 89.0),
        4087 => (Method::EquidistantCylindrical, 90.0),
        _ => return Err(unsupported_pair(source, target, budget)),
    };
    let eccentricity = if matches!(method, Method::Mercator | Method::EquidistantCylindrical) {
        (WGS84_F * (2.0 - WGS84_F)).sqrt()
    } else {
        0.0
    };
    let inverse_easting_metres = (
        -std::f64::consts::PI * WGS84_A,
        std::f64::consts::PI * WGS84_A,
    );
    let y_limit = projected_y(method, lat_limit);
    let inverse_northing_metres = (-y_limit, y_limit);
    let cuda = CylindricalParameters {
        method,
        profile: CylindricalProfile::Generic,
        semi_major_metres: WGS84_A,
        eccentricity,
        scale_factor: 1.0,
        central_meridian_radians: 0.0,
        false_easting_metres: 0.0,
        false_northing_metres: 0.0,
        cosine_standard_parallel: 1.0,
        forward_longitude_degrees: (-540.0, 540.0),
        forward_latitude_degrees: (-lat_limit, lat_limit),
        inverse_easting_metres,
        inverse_northing_metres,
        inverse_semi_major: 1.0 / WGS84_A,
        inverse_scale_factor: 1.0,
    }
    .pack(direction)?;
    let domain = budget.object([
        (
            "longitude_representation_degrees",
            budget.array([budget.value(&(-540.0))?, budget.value(&(540.0))?])?,
        ),
        (
            "latitude_degrees",
            budget.array([budget.value(&(-lat_limit))?, budget.value(&(lat_limit))?])?,
        ),
        (
            "inverse_easting_metres",
            budget.array([
                budget.value(&(inverse_easting_metres.0))?,
                budget.value(&(inverse_easting_metres.1))?,
            ])?,
        ),
        (
            "inverse_northing_metres",
            budget.array([
                budget.value(&(inverse_northing_metres.0))?,
                budget.value(&(inverse_northing_metres.1))?,
            ])?,
        ),
    ])?;
    Ok(ProjectionProfile {
        profile_id: budget.string(method.profile_id())?,
        base_geographic_crs: budget.string("EPSG:4326")?,
        method,
        direction,
        zone: 0,
        south: false,
        projected_unit_to_metre: [1.0, 1.0],
        domain,
        cuda: Some(cuda),
        transverse_mercator: None,
    })
}

fn lower_wgs84_utm(
    zone: u8,
    south: bool,
    direction: Direction,
    budget: &Preparation,
) -> Result<ProjectionProfile> {
    if !(1..=60).contains(&zone) {
        return Err(Error::InvalidArgument("UTM zone must be in 1..=60".into()));
    }
    Ok(ProjectionProfile {
        profile_id: budget.string(Method::Utm.profile_id())?,
        base_geographic_crs: budget.string("EPSG:4326")?,
        method: Method::Utm,
        direction,
        zone,
        south,
        projected_unit_to_metre: [1.0, 1.0],
        domain: serde_json::Value::Null,
        cuda: None,
        transverse_mercator: None,
    })
}

fn projected_y(method: Method, latitude: f64) -> f64 {
    let phi = latitude.to_radians();
    match method {
        Method::WebMercator => WGS84_A * phi.tan().asinh(),
        Method::Mercator => {
            let e = (WGS84_F * (2.0 - WGS84_F)).sqrt();
            WGS84_A * (phi.tan().asinh() - e * (e * phi.sin()).atanh())
        }
        Method::EquidistantCylindrical => WGS84_A * wgs84_meridional_arc(phi),
        _ => unreachable!("projected_y is only used by cylindrical profiles"),
    }
}

pub(crate) const WGS84_NORMALIZED_MERIDIONAL_POLE: f64 = 1.568_164_140_925_904;

pub(crate) fn wgs84_meridional_arc(phi: f64) -> f64 {
    const COEFFICIENTS: [f64; 8] = [
        0.998_324_298_431_252_8,
        -0.002_514_607_112_229_782,
        2.639_111_273_910_356_7e-6,
        -3.446_837_856_010_596_5e-9,
        4.883_624_794_843_323e-12,
        -7.216_590_959_837_785e-15,
        1.093_777_034_821_381_9e-17,
        -1.650_718_970_493_949_7e-20,
    ];
    let mut arc = COEFFICIENTS[0] * phi;
    for (harmonic, coefficient) in COEFFICIENTS.iter().enumerate().skip(1) {
        arc += coefficient * (2.0 * harmonic as f64 * phi).sin();
    }
    arc
}

fn unsupported_pair(source: u32, target: u32, budget: &Preparation) -> Error {
    budget.error(Error::Unsupported, format_args!("unsupported CRS pair EPSG:{source} -> EPSG:{target}; implemented profiles are WGS84 UTM, EPSG:3857, EPSG:3395, and EPSG:4087 with direct and projected-to-projected WGS84 composition"))
}

fn parse_utm(epsg: u32, budget: &Preparation) -> Result<(u8, bool)> {
    if (32601..=32660).contains(&epsg) {
        Ok(((epsg - 32600) as u8, false))
    } else if (32701..=32760).contains(&epsg) {
        Ok(((epsg - 32700) as u8, true))
    } else {
        Err(budget.error(
            Error::Unsupported,
            format_args!("EPSG:{epsg} is not a WGS84 UTM CRS"),
        ))
    }
}

#[cfg(test)]
mod execution_gate_tests {
    use super::*;

    #[test]
    fn registry_gate_accepts_supported_implementation_and_rejects_planned_profile() {
        let budget = &crate::proj::crs::preparation::Preparation::new(None, 0).unwrap();

        let accepted = crate::registry::registry()
            .operations
            .iter()
            .flat_map(|operation| &operation.profiles)
            .find(|profile| {
                profile.is_native_executable() && profile.implementation_limits.is_some()
            })
            .expect("registry has an implemented supported profile");
        let mut planned = accepted.clone();
        planned.scope = "port-target-only".into();
        planned.status = "planned".into();

        let profile = |id: &str| ProjectionProfile {
            profile_id: id.to_string(),
            base_geographic_crs: "EPSG:4326".into(),
            method: Method::WebMercator,
            direction: Direction::Forward,
            zone: 0,
            south: false,
            projected_unit_to_metre: [1.0, 1.0],
            domain: serde_json::json!({}),
            cuda: Some(CudaPlanWire::new(
                Method::WebMercator,
                Direction::Forward as u32,
            )),
            transverse_mercator: None,
        };
        validate_executable_profiles(&[profile(&accepted.id)], budget).unwrap();
        let error = validate_registered_profile(&planned, budget).unwrap_err();
        assert!(error.to_string().contains("is not executable"));
        assert!(error.to_string().contains("status=\"planned\""));
    }

    #[test]
    fn lowered_domain_presence_matches_catalog_limits() {
        let budget = &crate::proj::crs::preparation::Preparation::new(None, 0).unwrap();

        for epsg in [32617, 3857] {
            let mut profile = lower_epsg_profile(4326, epsg, budget).unwrap();
            validate_executable_profiles(std::slice::from_ref(&profile), budget).unwrap();
            profile.domain = if profile.domain.is_null() {
                serde_json::json!({})
            } else {
                serde_json::Value::Null
            };
            assert!(validate_executable_profiles(&[profile], budget).is_err());
        }
    }
}
