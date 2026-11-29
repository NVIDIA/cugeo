// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::error::{Error, Result};
use crate::lowering::{TransverseMercatorSelection, UTM_SCALE, WGS84_F};
use crate::resolution::RowFailure;
use serde::Serialize;
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::ptr;
use std::sync::OnceLock;

pub(crate) mod crs;
pub use crs::{AuthorityMatch, AxisInfo, Crs, CrsFamily, CrsInfo, CrsRuntime, WktVersion};

#[repr(C)]
#[derive(Clone, Copy)]
pub union PjCoord {
    pub v: [f64; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PjInfo {
    major: c_int,
    minor: c_int,
    patch: c_int,
    release: *const c_char,
    version: *const c_char,
    searchpath: *const c_char,
    paths: *const *const c_char,
    path_count: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PjProjInfo {
    id: *const c_char,
    description: *const c_char,
    definition: *const c_char,
    has_inverse: c_int,
    accuracy: f64,
}

#[link(name = "proj")]
unsafe extern "C" {
    fn proj_context_create() -> *mut c_void;
    fn proj_context_clone(ctx: *mut c_void) -> *mut c_void;
    fn proj_context_destroy(ctx: *mut c_void) -> *mut c_void;
    fn proj_context_set_enable_network(ctx: *mut c_void, enabled: c_int) -> c_int;
    fn proj_context_get_database_metadata(ctx: *mut c_void, key: *const c_char) -> *const c_char;
    fn proj_context_get_database_path(ctx: *mut c_void) -> *const c_char;
    fn proj_context_errno(ctx: *mut c_void) -> c_int;
    fn proj_context_errno_string(ctx: *mut c_void, err: c_int) -> *const c_char;
    fn proj_create_crs_to_crs(
        ctx: *mut c_void,
        source: *const c_char,
        target: *const c_char,
        area: *mut c_void,
    ) -> *mut c_void;
    fn proj_create(ctx: *mut c_void, definition: *const c_char) -> *mut c_void;
    fn proj_is_crs(obj: *const c_void) -> c_int;
    fn proj_crs_promote_to_3D(
        ctx: *mut c_void,
        crs_3d_name: *const c_char,
        crs_2d: *const c_void,
    ) -> *mut c_void;
    fn proj_create_crs_to_crs_from_pj(
        ctx: *mut c_void,
        source: *mut c_void,
        target: *mut c_void,
        area: *mut c_void,
        options: *const *const c_char,
    ) -> *mut c_void;
    fn proj_normalize_for_visualization(ctx: *mut c_void, obj: *const c_void) -> *mut c_void;
    fn proj_destroy(obj: *mut c_void) -> *mut c_void;
    fn proj_clone(ctx: *mut c_void, obj: *const c_void) -> *mut c_void;
    fn proj_trans(obj: *mut c_void, direction: c_int, coord: PjCoord) -> PjCoord;
    fn proj_errno(obj: *const c_void) -> c_int;
    fn proj_errno_reset(obj: *const c_void) -> c_int;
    fn proj_info() -> PjInfo;
    fn proj_pj_info(obj: *mut c_void) -> PjProjInfo;
    fn proj_get_type(obj: *const c_void) -> c_int;
    fn proj_get_id_auth_name(obj: *const c_void, index: c_int) -> *const c_char;
    fn proj_get_id_code(obj: *const c_void, index: c_int) -> *const c_char;
    fn proj_coordoperation_get_method_info(
        ctx: *mut c_void,
        operation: *const c_void,
        method_name: *mut *const c_char,
        method_auth_name: *mut *const c_char,
        method_code: *mut *const c_char,
    ) -> c_int;
    fn proj_coordoperation_is_instantiable(ctx: *mut c_void, operation: *const c_void) -> c_int;
    fn proj_coordoperation_has_ballpark_transformation(
        ctx: *mut c_void,
        operation: *const c_void,
    ) -> c_int;
    fn proj_concatoperation_get_step_count(ctx: *mut c_void, operation: *const c_void) -> c_int;
    fn proj_concatoperation_get_step(
        ctx: *mut c_void,
        operation: *const c_void,
        index: c_int,
    ) -> *mut c_void;
}

const PJ_TYPE_UNKNOWN: c_int = 0;
const PJ_TYPE_CONVERSION: c_int = 21;
const PJ_TYPE_TRANSFORMATION: c_int = 22;
const PJ_TYPE_CONCATENATED_OPERATION: c_int = 23;
const PJ_TYPE_COORDINATE_METADATA: c_int = 29;

struct PjObject(*mut c_void);

impl PjObject {
    fn new(
        value: *mut c_void,
        ctx: *mut c_void,
        what: &str,
        budget: Option<&crs::preparation::Preparation>,
    ) -> Result<Self> {
        if value.is_null() {
            Err(match budget {
                Some(budget) => {
                    budget.error(Error::Proj, format_args!("{what}: {}", context_error(ctx)))
                }
                None => Error::Proj(format!("{what}: {}", context_error(ctx))),
            })
        } else {
            Ok(Self(value))
        }
    }
}

impl Drop for PjObject {
    fn drop(&mut self) {
        unsafe {
            if !self.0.is_null() {
                proj_destroy(self.0);
            }
        }
    }
}

struct InspectionContext(*mut c_void);

impl InspectionContext {
    fn new() -> Result<Self> {
        let ctx = unsafe { proj_context_create() };
        if ctx.is_null() {
            return Err(Error::Proj("could not create inspection context".into()));
        }
        unsafe {
            proj_context_set_enable_network(ctx, 0);
        }
        Ok(Self(ctx))
    }
}

impl Drop for InspectionContext {
    fn drop(&mut self) {
        unsafe {
            if !self.0.is_null() {
                proj_context_destroy(self.0);
            }
        }
    }
}

#[derive(Clone, Copy)]
struct Identity {
    authority: &'static str,
    code: &'static str,
    method_authority: &'static str,
    method_code: &'static str,
    object_type: c_int,
}

fn promoted_crs(ctx: *mut c_void, epsg: u32) -> Result<PjObject> {
    let definition = CString::new(format!("EPSG:{epsg}")).expect("numeric EPSG has no NUL");
    let crs = PjObject::new(
        unsafe { proj_create(ctx, definition.as_ptr()) },
        ctx,
        "could not create CRS",
        None,
    )?;
    PjObject::new(
        unsafe { proj_crs_promote_to_3D(ctx, ptr::null(), crs.0) },
        ctx,
        "could not promote CRS to 3D",
        None,
    )
}

fn selected_operation(ctx: *mut c_void, source_epsg: u32, target_epsg: u32) -> Result<PjObject> {
    let source = promoted_crs(ctx, source_epsg)?;
    let target = promoted_crs(ctx, target_epsg)?;
    let allow_ballpark = CString::new("ALLOW_BALLPARK=NO").expect("static CString");
    let options = [allow_ballpark.as_ptr(), ptr::null()];
    let operation = PjObject::new(
        unsafe {
            proj_create_crs_to_crs_from_pj(
                ctx,
                source.0,
                target.0,
                ptr::null_mut(),
                options.as_ptr(),
            )
        },
        ctx,
        "PROJ could not select an exact 3D operation",
        None,
    )?;
    if unsafe { proj_coordoperation_has_ballpark_transformation(ctx, operation.0) } != 0 {
        return Err(Error::Unsupported(
            "PROJ selected a ballpark transformation for an exact native profile".into(),
        ));
    }
    if unsafe { proj_coordoperation_is_instantiable(ctx, operation.0) } != 1 {
        return Err(Error::Unsupported(
            "PROJ selected an operation that is not locally instantiable".into(),
        ));
    }
    Ok(operation)
}

fn method_identity(ctx: *mut c_void, operation: *const c_void) -> Result<(String, String)> {
    let mut name = ptr::null();
    let mut authority = ptr::null();
    let mut code = ptr::null();
    let ok = unsafe {
        proj_coordoperation_get_method_info(ctx, operation, &mut name, &mut authority, &mut code)
    };
    if ok != 1 {
        return Err(Error::Proj(format!(
            "could not inspect selected operation method: {}",
            context_error(ctx)
        )));
    }
    Ok((text(authority), text(code)))
}

fn validate_identity(ctx: *mut c_void, operation: *const c_void, expected: Identity) -> Result<()> {
    let actual_type = unsafe { proj_get_type(operation) };
    let actual_authority = text(unsafe { proj_get_id_auth_name(operation, 0) });
    let actual_code = text(unsafe { proj_get_id_code(operation, 0) });
    let (actual_method_authority, actual_method_code) = method_identity(ctx, operation)?;
    if actual_type != expected.object_type
        || actual_authority != expected.authority
        || actual_code != expected.code
        || actual_method_authority != expected.method_authority
        || actual_method_code != expected.method_code
    {
        return Err(Error::Unsupported(format!(
            "PROJ selected type={actual_type}, operation={actual_authority}:{actual_code}, method={actual_method_authority}:{actual_method_code}; expected type={}, operation={}:{}, method={}:{}",
            expected.object_type,
            expected.authority,
            expected.code,
            expected.method_authority,
            expected.method_code
        )));
    }
    Ok(())
}

fn inspected_identity(ctx: *mut c_void, operation: *const c_void) -> Result<serde_json::Value> {
    let (method_authority, method_code) = method_identity(ctx, operation)?;
    let operation_authority = text(unsafe { proj_get_id_auth_name(operation, 0) });
    let operation_code = text(unsafe { proj_get_id_code(operation, 0) });
    Ok(serde_json::json!({
        "object_type": unsafe { proj_get_type(operation) },
        "operation_authority": operation_authority,
        "operation_code": operation_code,
        "operation": if operation_authority.is_empty() || operation_code.is_empty() {
            serde_json::Value::Null
        } else {
            serde_json::Value::String(format!("{operation_authority}:{operation_code}"))
        },
        "method_authority": method_authority,
        "method_code": method_code,
    }))
}

fn selection_explain(
    ctx: *mut c_void,
    operation: *const c_void,
    source_epsg: u32,
    target_epsg: u32,
) -> Result<serde_json::Value> {
    let info = unsafe { proj_pj_info(operation as *mut c_void) };
    let stages = if unsafe { proj_get_type(operation) } == PJ_TYPE_CONCATENATED_OPERATION {
        concatenated_steps(ctx, operation)?
            .iter()
            .map(|step| inspected_identity(ctx, step.0))
            .collect::<Result<Vec<_>>>()?
    } else {
        vec![inspected_identity(ctx, operation)?]
    };
    let epsg_version_key = CString::new("EPSG.VERSION").expect("static CString");
    Ok(serde_json::json!({
        "schema": "cugeo.proj.proj-selection.v1",
        "source_crs": format!("EPSG:{source_epsg} promoted to 3D"),
        "target_crs": format!("EPSG:{target_epsg} promoted to 3D"),
        "always_xy": true,
        "allow_ballpark": false,
        "allow_network": false,
        "proj_version": ProjTransform::proj_version(),
        "proj_database_version": text(unsafe {
            proj_context_get_database_metadata(ctx, epsg_version_key.as_ptr())
        }),
        "selected_operation": text(info.description),
        "operation_definition": text(info.definition),
        "operation_accuracy_metres": info.accuracy,
        "raw_stages": stages,
    }))
}

fn concatenated_steps(ctx: *mut c_void, operation: *const c_void) -> Result<Vec<PjObject>> {
    if unsafe { proj_get_type(operation) } != PJ_TYPE_CONCATENATED_OPERATION {
        return Err(Error::Unsupported(
            "PROJ did not select the required concatenated operation".into(),
        ));
    }
    let count = unsafe { proj_concatoperation_get_step_count(ctx, operation) };
    if count < 0 {
        return Err(Error::Proj(format!(
            "could not inspect concatenated operation: {}",
            context_error(ctx)
        )));
    }
    (0..count)
        .map(|index| {
            PjObject::new(
                unsafe { proj_concatoperation_get_step(ctx, operation, index) },
                ctx,
                "could not inspect concatenated operation step",
                None,
            )
        })
        .collect()
}

fn validate_geographic_wrapped_helmert(
    ctx: *mut c_void,
    operation: *const c_void,
    operation_code: &'static str,
    method_code: &'static str,
) -> Result<()> {
    let steps = concatenated_steps(ctx, operation)?;
    if steps.len() != 3 {
        return Err(Error::Unsupported(format!(
            "PROJ selected {} stages for the dynamic geographic Helmert operation; expected 3",
            steps.len()
        )));
    }
    validate_identity(
        ctx,
        steps[0].0,
        Identity {
            authority: "",
            code: "",
            method_authority: "EPSG",
            method_code: "9602",
            object_type: PJ_TYPE_CONVERSION,
        },
    )?;
    validate_identity(
        ctx,
        steps[1].0,
        Identity {
            authority: "EPSG",
            code: operation_code,
            method_authority: "EPSG",
            method_code,
            object_type: PJ_TYPE_TRANSFORMATION,
        },
    )?;
    validate_identity(
        ctx,
        steps[2].0,
        Identity {
            authority: "",
            code: "",
            method_authority: "EPSG",
            method_code: "9602",
            object_type: PJ_TYPE_CONVERSION,
        },
    )
}

pub(crate) fn validate_exact_helmert_selection(source_epsg: u32, target_epsg: u32) -> Result<()> {
    let (operation_code, method_code, wrapped) = match (source_epsg, target_epsg) {
        (4614, 4979) => ("1840", "9606", false),
        (4283, 7843) => ("8048", "9607", false),
        (7911, 7912) => ("7790", "1053", true),
        (7912, 6319) => ("8970", "1056", true),
        _ => {
            return Err(Error::Unsupported(
                "CRS pair is not a registered Helmert profile".into(),
            ))
        }
    };
    let ctx = InspectionContext::new()?;
    let operation = selected_operation(ctx.0, source_epsg, target_epsg)?;
    if wrapped {
        validate_geographic_wrapped_helmert(ctx.0, operation.0, operation_code, method_code)
    } else {
        validate_identity(
            ctx.0,
            operation.0,
            Identity {
                authority: "DERIVED_FROM(EPSG)",
                code: operation_code,
                method_authority: "EPSG",
                method_code,
                object_type: PJ_TYPE_TRANSFORMATION,
            },
        )
    }
}

pub(crate) fn explain_exact_helmert_selection(
    source_epsg: u32,
    target_epsg: u32,
) -> Result<serde_json::Value> {
    validate_exact_helmert_selection(source_epsg, target_epsg)?;
    let ctx = InspectionContext::new()?;
    let operation = selected_operation(ctx.0, source_epsg, target_epsg)?;
    selection_explain(ctx.0, operation.0, source_epsg, target_epsg)
}

pub(crate) fn validate_exact_qatar_frame_selection(inverse: bool) -> Result<()> {
    let (source_epsg, target_epsg, expected) = if inverse {
        (
            32639,
            2932,
            [
                Identity {
                    authority: "INVERSE(EPSG)",
                    code: "16039",
                    method_authority: "INVERSE(EPSG)",
                    method_code: "9807",
                    object_type: PJ_TYPE_CONVERSION,
                },
                Identity {
                    authority: "INVERSE(DERIVED_FROM(EPSG))",
                    code: "1840",
                    method_authority: "INVERSE(EPSG)",
                    method_code: "9606",
                    object_type: PJ_TYPE_TRANSFORMATION,
                },
                Identity {
                    authority: "EPSG",
                    code: "19919",
                    method_authority: "EPSG",
                    method_code: "9807",
                    object_type: PJ_TYPE_CONVERSION,
                },
            ],
        )
    } else {
        (
            2932,
            32639,
            [
                Identity {
                    authority: "INVERSE(EPSG)",
                    code: "19919",
                    method_authority: "INVERSE(EPSG)",
                    method_code: "9807",
                    object_type: PJ_TYPE_CONVERSION,
                },
                Identity {
                    authority: "DERIVED_FROM(EPSG)",
                    code: "1840",
                    method_authority: "EPSG",
                    method_code: "9606",
                    object_type: PJ_TYPE_TRANSFORMATION,
                },
                Identity {
                    authority: "EPSG",
                    code: "16039",
                    method_authority: "EPSG",
                    method_code: "9807",
                    object_type: PJ_TYPE_CONVERSION,
                },
            ],
        )
    };
    let ctx = InspectionContext::new()?;
    let operation = selected_operation(ctx.0, source_epsg, target_epsg)?;
    let steps = concatenated_steps(ctx.0, operation.0)?;
    if steps.len() != expected.len() {
        return Err(Error::Unsupported(format!(
            "PROJ selected {} frame stages; expected {}",
            steps.len(),
            expected.len()
        )));
    }
    for (step, identity) in steps.iter().zip(expected) {
        validate_identity(ctx.0, step.0, identity)?;
    }
    qatar_frame_transverse_mercator(ctx.0)?;
    Ok(())
}

/// The selections of the UTM zone 39N and Qatar National Grid conversions of
/// the Qatar frame, which PROJ runs with the context's default algorithm.
fn qatar_frame_transverse_mercator(ctx: *mut c_void) -> Result<Vec<TransverseMercatorSelection>> {
    let default = default_transverse_mercator_algorithm(ctx)?;
    [
        ("EPSG:16039 (UTM zone 39N)", 0.0_f64, UTM_SCALE, WGS84_F),
        (
            "EPSG:19919 (Qatar National Grid)",
            24.45,
            0.99999,
            1.0 / 297.0,
        ),
    ]
    .into_iter()
    .map(|(conversion, latitude_origin_degrees, scale, flattening)| {
        TransverseMercatorSelection::new(
            None,
            default,
            latitude_origin_degrees.to_radians(),
            scale,
            flattening,
        )
        .require_native(
            format_args!("the selected PROJ conversion {conversion}"),
            &crs::preparation::Preparation::new(None, 0)?,
        )
    })
    .collect()
}

/// The selection of the UTM zone 31N conversion of geocentric profile 4,
/// which PROJ runs with the context's default algorithm.
fn geocentric_utm_transverse_mercator(ctx: *mut c_void) -> Result<TransverseMercatorSelection> {
    TransverseMercatorSelection::new(
        None,
        default_transverse_mercator_algorithm(ctx)?,
        0.0,
        UTM_SCALE,
        WGS84_F,
    )
    .require_native(
        "the selected PROJ conversion EPSG:16031 (UTM zone 31N)",
        &crs::preparation::Preparation::new(None, 0)?,
    )
}

pub(crate) fn explain_exact_qatar_frame_selection(inverse: bool) -> Result<serde_json::Value> {
    validate_exact_qatar_frame_selection(inverse)?;
    let (source_epsg, target_epsg) = if inverse {
        (32639, 2932)
    } else {
        (2932, 32639)
    };
    let ctx = InspectionContext::new()?;
    let operation = selected_operation(ctx.0, source_epsg, target_epsg)?;
    let mut explain = selection_explain(ctx.0, operation.0, source_epsg, target_epsg)?;
    explain["transverse_mercator"] = serde_json::to_value(qatar_frame_transverse_mercator(ctx.0)?)
        .expect("serialize Transverse Mercator selections");
    Ok(explain)
}

pub(crate) fn validate_exact_geocentric_selection(profile: u32, inverse: bool) -> Result<()> {
    let (source_epsg, target_epsg) = match (profile, inverse) {
        (1, false) => (4979, 4978),
        (1, true) => (4978, 4979),
        (2, false) => (4326, 4978),
        (3, false) => (3857, 4978),
        (4, false) => (32631, 4978),
        _ => {
            return Err(Error::Unsupported(
                "unsupported geocentric selection profile/direction".into(),
            ));
        }
    };
    let ctx = InspectionContext::new()?;
    let operation = selected_operation(ctx.0, source_epsg, target_epsg)?;
    if matches!(profile, 3 | 4) {
        let steps = concatenated_steps(ctx.0, operation.0)?;
        let expected = if profile == 3 {
            [
                Identity {
                    authority: "INVERSE(EPSG)",
                    code: "3856",
                    method_authority: "INVERSE(EPSG)",
                    method_code: "1024",
                    object_type: PJ_TYPE_CONVERSION,
                },
                Identity {
                    authority: "",
                    code: "",
                    method_authority: "EPSG",
                    method_code: "9602",
                    object_type: PJ_TYPE_CONVERSION,
                },
            ]
        } else {
            [
                Identity {
                    authority: "INVERSE(EPSG)",
                    code: "16031",
                    method_authority: "INVERSE(EPSG)",
                    method_code: "9807",
                    object_type: PJ_TYPE_CONVERSION,
                },
                Identity {
                    authority: "",
                    code: "",
                    method_authority: "EPSG",
                    method_code: "9602",
                    object_type: PJ_TYPE_CONVERSION,
                },
            ]
        };
        if steps.len() != expected.len() {
            return Err(Error::Unsupported(format!(
                "PROJ selected {} projected-to-geocentric stages; expected {}",
                steps.len(),
                expected.len()
            )));
        }
        for (step, identity) in steps.iter().zip(expected) {
            validate_identity(ctx.0, step.0, identity)?;
        }
        if profile == 4 {
            geocentric_utm_transverse_mercator(ctx.0)?;
        }
        return Ok(());
    }
    validate_identity(
        ctx.0,
        operation.0,
        Identity {
            authority: "",
            code: "",
            method_authority: "EPSG",
            method_code: "9602",
            object_type: PJ_TYPE_CONVERSION,
        },
    )
}

pub(crate) fn explain_exact_geocentric_selection(
    profile: u32,
    inverse: bool,
) -> Result<serde_json::Value> {
    validate_exact_geocentric_selection(profile, inverse)?;
    let (source_epsg, target_epsg) = match (profile, inverse) {
        (1, false) => (4979, 4978),
        (1, true) => (4978, 4979),
        (2, false) => (4326, 4978),
        (3, false) => (3857, 4978),
        (4, false) => (32631, 4978),
        _ => unreachable!("selection was validated"),
    };
    let ctx = InspectionContext::new()?;
    let operation = selected_operation(ctx.0, source_epsg, target_epsg)?;
    let mut explain = selection_explain(ctx.0, operation.0, source_epsg, target_epsg)?;
    if profile == 4 {
        explain["transverse_mercator"] =
            serde_json::to_value([geocentric_utm_transverse_mercator(ctx.0)?])
                .expect("serialize Transverse Mercator selections");
    }
    Ok(explain)
}

/// A Transverse Mercator algorithm of PROJ's `tmerc` and `utm` operations:
/// a value of their `algo` parameter and of `tmerc_default_algo` in
/// `proj.ini`. `Auto` runs Evenden/Snyder near the central meridian and
/// Poder/Engsager elsewhere.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TransverseMercatorAlgorithm {
    EvendenSnyder,
    PoderEngsager,
    Auto,
}

impl TransverseMercatorAlgorithm {
    /// The PROJ spelling of the algorithm.
    pub fn name(self) -> &'static str {
        match self {
            Self::EvendenSnyder => "evenden_snyder",
            Self::PoderEngsager => "poder_engsager",
            Self::Auto => "auto",
        }
    }

    pub(crate) fn from_name(name: &str) -> Option<Self> {
        [Self::EvendenSnyder, Self::PoderEngsager, Self::Auto]
            .into_iter()
            .find(|algorithm| algorithm.name() == name)
    }
}

/// The algorithm PROJ gives a `tmerc` or `utm` operation that names none in
/// `ctx`: the context's `tmerc_default_algo`.
///
/// PROJ has no accessor for this setting, so the context runs one WGS 84 UTM
/// zone 31 operation without an algorithm and with each explicit algorithm
/// at two equatorial longitudes, 2.5 and 3.5 degrees from the central
/// meridian, and the default is the explicit algorithm whose results it
/// reproduces bit for bit. `auto` reproduces Evenden/Snyder at the first and
/// Poder/Engsager at the second. Returns `Error::Proj` when PROJ cannot run
/// the probe or its results match no algorithm.
pub(crate) fn default_transverse_mercator_algorithm(
    ctx: *mut c_void,
) -> Result<TransverseMercatorAlgorithm> {
    const LONGITUDES_DEGREES: [f64; 2] = [5.5, 6.5];
    let eastings = |algorithm: Option<TransverseMercatorAlgorithm>| -> Result<[u64; 2]> {
        let definition = match algorithm {
            None => c"+proj=utm +zone=31 +ellps=WGS84",
            Some(TransverseMercatorAlgorithm::PoderEngsager) => {
                c"+proj=utm +zone=31 +ellps=WGS84 +algo=poder_engsager"
            }
            Some(TransverseMercatorAlgorithm::EvendenSnyder) => {
                c"+proj=utm +zone=31 +ellps=WGS84 +algo=evenden_snyder"
            }
            Some(TransverseMercatorAlgorithm::Auto) => {
                c"+proj=utm +zone=31 +ellps=WGS84 +algo=auto"
            }
        };
        let operation = PjObject::new(
            unsafe { proj_create(ctx, definition.as_ptr()) },
            ctx,
            "could not create the Transverse Mercator algorithm probe",
            None,
        )?;
        let mut eastings = [0; 2];
        for (easting, longitude) in eastings.iter_mut().zip(LONGITUDES_DEGREES) {
            let (x, code) = unsafe {
                proj_errno_reset(operation.0);
                let out = proj_trans(
                    operation.0,
                    1,
                    PjCoord {
                        v: [longitude.to_radians(), 0.0, 0.0, f64::INFINITY],
                    },
                );
                (out.v[0], proj_errno(operation.0))
            };
            if code != 0 || !x.is_finite() {
                return Err(Error::Proj(format!(
                    "the Transverse Mercator algorithm probe failed at longitude {longitude}: error {code}"
                )));
            }
            *easting = x.to_bits();
        }
        Ok(eastings)
    };
    let default = eastings(None)?;
    let poder_engsager = eastings(Some(TransverseMercatorAlgorithm::PoderEngsager))?;
    let evenden_snyder = eastings(Some(TransverseMercatorAlgorithm::EvendenSnyder))?;
    if (0..2).any(|index| poder_engsager[index] == evenden_snyder[index]) {
        return Err(Error::Proj(
            "the runtime PROJ gives the Transverse Mercator algorithm probe the same result for both algorithms".into(),
        ));
    }
    let near = default[0] == poder_engsager[0];
    let far = default[1] == poder_engsager[1];
    let near_evenden_snyder = default[0] == evenden_snyder[0];
    let far_evenden_snyder = default[1] == evenden_snyder[1];
    match (near, far, near_evenden_snyder, far_evenden_snyder) {
        (true, true, _, _) => Ok(TransverseMercatorAlgorithm::PoderEngsager),
        (_, _, true, true) => Ok(TransverseMercatorAlgorithm::EvendenSnyder),
        (_, true, true, _) => Ok(TransverseMercatorAlgorithm::Auto),
        _ => Err(Error::Proj(
            "the default Transverse Mercator algorithm of the PROJ context matches no PROJ algorithm".into(),
        )),
    }
}

/// Identify the loaded Poder/Engsager norm and contraction behavior using
/// angular probes. The profile applies to the entire operation;
/// the probes supply no coordinate-admission bounds.
/// No matching or multiple matching profiles is a missing capability.
pub(crate) fn select_utm_arithmetic(
    profiles: [crate::cuda_arguments::UtmProfile; 3],
) -> Result<crate::cuda_arguments::UtmProfile> {
    select_utm_arithmetic_at(
        profiles,
        &[
            (-88.875, 2.5),
            (-88.75, 2.375),
            (-85.125, 2.5),
            (-88.316_248_389_873_25, -1.764_363_888_529_705_7),
        ],
    )
}

fn select_utm_arithmetic_at(
    profiles: [crate::cuda_arguments::UtmProfile; 3],
    probes: &[(f64, f64)],
) -> Result<crate::cuda_arguments::UtmProfile> {
    let context = InspectionContext::new()?;
    let definition = CString::new("+proj=pipeline +step +proj=unitconvert +xy_in=deg +xy_out=rad +step +proj=utm +zone=1 +ellps=WGS84 +algo=poder_engsager").unwrap();
    let operation = PjObject::new(
        unsafe { proj_create(context.0, definition.as_ptr()) },
        context.0,
        "could not create the UTM arithmetic probe",
        None,
    )?;
    let mut matches = [true; 3];
    let mut compared = 0;
    for &(longitude, latitude) in probes {
        let (expected, code) = unsafe {
            proj_errno_reset(operation.0);
            let out = proj_trans(
                operation.0,
                1,
                PjCoord {
                    v: [longitude, latitude, 0.0, 0.0],
                },
            );
            (out.v, proj_errno(operation.0))
        };
        let accepted = code == 0 && expected[..2].iter().all(|v| v.is_finite());
        if accepted {
            compared += 1;
        }
        for (index, profile) in profiles.into_iter().enumerate() {
            let actual = crate::math::utm_forward(profile, longitude, latitude, 1, false);
            matches[index] &= match actual {
                Some((x, y)) => accepted && (x - expected[0]).hypot(y - expected[1]) <= 1e-6,
                None => !accepted,
            };
        }
    }
    if compared == 0 {
        return Err(Error::Proj(
            "the UTM arithmetic probe compared no successful rows".into(),
        ));
    }
    match matches {
        [true, false, false] => Ok(profiles[0]),
        [false, true, false] => Ok(profiles[1]),
        [false, false, true] => Ok(profiles[2]),
        _ => Err(Error::Unsupported(format!("missing capability: the loaded PROJ UTM arithmetic matches no unique supported norm/contraction profile ({matches:?}, {compared} successful probes)"))),
    }
}

struct RuntimeRelease {
    label: String,
    release: (i32, i32, i32),
}

/// The loaded PROJ library's release, read from `proj_info()` once per process.
fn runtime_release() -> &'static RuntimeRelease {
    static RELEASE: OnceLock<RuntimeRelease> = OnceLock::new();
    // proj_info() rewrites one process-wide version buffer on every call, so a
    // concurrent caller can read the label empty or partly written.
    RELEASE.get_or_init(|| {
        let info = unsafe { proj_info() };
        RuntimeRelease {
            label: text(info.version),
            release: (info.major, info.minor, info.patch),
        }
    })
}

fn text(ptr: *const c_char) -> String {
    if ptr.is_null() {
        return String::new();
    }
    unsafe { CStr::from_ptr(ptr) }
        .to_string_lossy()
        .into_owned()
}

pub(crate) const PROJ_ERR_COORD_TRANSFM_INVALID_COORD: i32 = 2049;
pub(crate) const PROJ_ERR_COORD_TRANSFM_OUTSIDE_PROJECTION_DOMAIN: i32 = 2050;

pub struct ProjTransform {
    context: std::rc::Rc<InspectionContext>,
    op: *mut c_void,
}

impl ProjTransform {
    pub(crate) fn from_crs(
        source: &Crs,
        target: &Crs,
        budget: &crs::preparation::Preparation,
    ) -> Result<Self> {
        let ctx = source.context.0;
        let raw = PjObject::new(
            unsafe {
                proj_create_crs_to_crs_from_pj(
                    ctx,
                    source.object.0,
                    target.object.0,
                    ptr::null_mut(),
                    ptr::null(),
                )
            },
            ctx,
            "PROJ could not select a coordinate operation",
            Some(budget),
        )?;
        let op = unsafe { proj_normalize_for_visualization(ctx, raw.0) };
        if op.is_null() {
            return Err(budget.error(Error::Proj, format_args!("{}", context_error(ctx))));
        }
        Ok(Self {
            context: source.context.clone(),
            op,
        })
    }

    pub fn create(source: &str, target: &str) -> Result<Self> {
        let source = CString::new(source)
            .map_err(|_| Error::InvalidArgument("source CRS contains NUL".into()))?;
        let target = CString::new(target)
            .map_err(|_| Error::InvalidArgument("target CRS contains NUL".into()))?;
        unsafe {
            let ctx = proj_context_create();
            if ctx.is_null() {
                return Err(Error::Proj("could not create context".into()));
            }
            proj_context_set_enable_network(ctx, 0);
            let raw =
                proj_create_crs_to_crs(ctx, source.as_ptr(), target.as_ptr(), ptr::null_mut());
            if raw.is_null() {
                let msg = context_error(ctx).to_string();
                let error = [("source", &source), ("target", &target)]
                    .into_iter()
                    .find_map(|(role, definition)| {
                        classify_crs_definition(ctx, role, definition).err()
                    })
                    .unwrap_or(Error::Proj(msg));
                proj_context_destroy(ctx);
                return Err(error);
            }
            let op = proj_normalize_for_visualization(ctx, raw);
            proj_destroy(raw);
            if op.is_null() {
                let msg = context_error(ctx).to_string();
                proj_context_destroy(ctx);
                return Err(Error::Proj(msg));
            }
            Ok(Self {
                context: std::rc::Rc::new(InspectionContext(ctx)),
                op,
            })
        }
    }

    /// An independent executor for the same selected operation, with a copy
    /// of its PROJ context, for use on another thread.
    pub(crate) fn clone_for_worker(&self, budget: &crs::preparation::Preparation) -> Result<Self> {
        budget.retain(3 * std::mem::size_of::<usize>())?;
        unsafe {
            let ctx = proj_context_clone(self.context.0);
            if ctx.is_null() {
                return Err(budget.error(Error::Proj, format_args!("could not create context")));
            }
            let op = proj_clone(ctx, self.op);
            if op.is_null() {
                let error = budget.error(Error::Proj, format_args!("{}", context_error(ctx)));
                proj_context_destroy(ctx);
                return Err(error);
            }
            Ok(Self {
                context: std::rc::Rc::new(InspectionContext(ctx)),
                op,
            })
        }
    }

    pub(crate) fn clone_in_context_of(
        &self,
        other: &Self,
        budget: &crs::preparation::Preparation,
    ) -> Result<Self> {
        let op = unsafe { proj_clone(other.context.0, self.op) };
        if op.is_null() {
            return Err(budget.error(
                Error::Proj,
                format_args!("{}", context_error(other.context.0)),
            ));
        }
        Ok(Self {
            context: other.context.clone(),
            op,
        })
    }

    /// Transform one row. PROJ's invalid-coordinate and outside-domain errors
    /// are outside the operation domain; every other error and a non-finite
    /// result are numerical failures.
    pub(crate) fn transform_row(
        &mut self,
        x: f64,
        y: f64,
    ) -> std::result::Result<(f64, f64), RowFailure> {
        self.transform_values::<2>([x, y, 0.0])
            .map(|v| (v[0], v[1]))
    }

    pub(crate) fn transform3d(
        &mut self,
        x: f64,
        y: f64,
        z: f64,
    ) -> std::result::Result<(f64, f64, f64), RowFailure> {
        self.transform_values::<3>([x, y, z])
            .map(|v| (v[0], v[1], v[2]))
    }

    fn transform_values<const ORDINATES: usize>(
        &mut self,
        input: [f64; 3],
    ) -> std::result::Result<[f64; 4], RowFailure> {
        let (values, code) = unsafe {
            proj_errno_reset(self.op);
            let out = proj_trans(
                self.op,
                1,
                PjCoord {
                    v: [input[0], input[1], input[2], f64::INFINITY],
                },
            );
            (out.v, proj_errno(self.op))
        };
        match code {
            0 if values[..ORDINATES].iter().all(|v| v.is_finite()) => Ok(values),
            PROJ_ERR_COORD_TRANSFM_INVALID_COORD
            | PROJ_ERR_COORD_TRANSFM_OUTSIDE_PROJECTION_DOMAIN => {
                Err(RowFailure::OutsideOperationDomain)
            }
            proj_error => Err(RowFailure::Numerical { proj_error }),
        }
    }

    /// Whether PROJ applies one operation to every row. For a CRS pair with
    /// several instantiable operations, `proj_create_crs_to_crs` returns an
    /// object of no operation type that picks one of them for each point.
    pub(crate) fn applies_one_operation(&self) -> bool {
        let object_type = unsafe { proj_get_type(self.op) };
        object_type != PJ_TYPE_UNKNOWN
    }

    pub(crate) fn operation_info(
        &self,
        budget: &crs::preparation::Preparation,
    ) -> Result<(String, String, f64)> {
        unsafe {
            let info = proj_pj_info(self.op);
            Ok((
                budget.c_text(info.description)?,
                budget.c_text(info.definition)?,
                info.accuracy,
            ))
        }
    }

    /// Version label of the loaded PROJ library, such as `9.4.0`.
    pub fn proj_version() -> &'static str {
        &runtime_release().label
    }

    /// Numeric release of the loaded PROJ library, without parsing its label.
    pub(crate) fn runtime_version() -> (i32, i32, i32) {
        runtime_release().release
    }

    /// The Transverse Mercator algorithm that this transform's PROJ context
    /// gives a `tmerc` or `utm` stage without an `algo` parameter.
    pub(crate) fn default_transverse_mercator_algorithm(
        &self,
    ) -> Result<TransverseMercatorAlgorithm> {
        default_transverse_mercator_algorithm(self.context.0)
    }

    pub(crate) fn database_version(
        &self,
        budget: &crs::preparation::Preparation,
    ) -> Result<String> {
        unsafe {
            budget.c_text(proj_context_get_database_metadata(
                self.context.0,
                c"EPSG.VERSION".as_ptr(),
            ))
        }
    }
}

/// How PROJ reads a CRS definition that it accepts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CrsDefinition {
    /// `proj_create` creates a CRS.
    Crs,
    /// `proj_create` creates coordinate metadata: a CRS with a coordinate epoch.
    CoordinateMetadata,
    /// `proj_create` creates no CRS, but `proj_create_crs_to_crs` reads the
    /// definition as one, as it does a PROJ string without `+type=crs`.
    CrsToCrsOnly,
}

/// How the runtime PROJ reads `definition`, decided by PROJ's own calls. PROJ
/// accepts a definition when `proj_create` creates a CRS or coordinate
/// metadata from it, or when `proj_create_crs_to_crs` pairs it with itself.
/// A definition PROJ refuses is `Error::InvalidCrs` when the PROJ database is
/// available and `Error::Proj` when it is not, because PROJ then cannot judge
/// an authority definition.
pub(crate) fn classify_crs_definition(
    ctx: *mut c_void,
    role: &str,
    definition: &CStr,
) -> Result<CrsDefinition> {
    classify_crs_definition_message(ctx, role, definition, false)
}

fn classify_crs_definition_message(
    ctx: *mut c_void,
    role: &str,
    definition: &CStr,
    bounded: bool,
) -> Result<CrsDefinition> {
    let diagnostic = |arguments: std::fmt::Arguments<'_>| {
        if bounded {
            crate::error::diagnostic(arguments)
        } else {
            std::fmt::format(arguments)
        }
    };
    let object = unsafe { proj_create(ctx, definition.as_ptr()) };
    if !object.is_null() {
        let kind = unsafe {
            if proj_is_crs(object) != 0 {
                Some(CrsDefinition::Crs)
            } else if proj_get_type(object) == PJ_TYPE_COORDINATE_METADATA {
                Some(CrsDefinition::CoordinateMetadata)
            } else {
                None
            }
        };
        unsafe { proj_destroy(object) };
        if let Some(kind) = kind {
            return Ok(kind);
        }
    }
    let created_error = context_error(ctx).to_string();
    let identity = unsafe {
        proj_create_crs_to_crs(
            ctx,
            definition.as_ptr(),
            definition.as_ptr(),
            ptr::null_mut(),
        )
    };
    if !identity.is_null() {
        unsafe { proj_destroy(identity) };
        return Ok(CrsDefinition::CrsToCrsOnly);
    }
    let definition = definition.to_string_lossy();
    require_database(ctx).map_err(|error| {
        Error::Proj(diagnostic(format_args!(
            "PROJ cannot judge the {role} CRS {definition}: {error}"
        )))
    })?;
    Err(Error::InvalidCrs(if object.is_null() {
        diagnostic(format_args!(
            "PROJ cannot create the {role} CRS {definition}: {created_error}"
        ))
    } else {
        diagnostic(format_args!(
            "the {role} definition {definition} is not a CRS"
        ))
    }))
}

fn require_database(ctx: *mut c_void) -> Result<()> {
    if unsafe { proj_context_get_database_path(ctx) }.is_null() {
        Err(Error::Proj("the PROJ database is unavailable".into()))
    } else {
        Ok(())
    }
}

struct ContextErrorText {
    code: i32,
    message: *const c_char,
}

impl std::fmt::Display for ContextErrorText {
    fn fmt(&self, output: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let bytes = if self.message.is_null() {
            &[][..]
        } else {
            unsafe { CStr::from_ptr(self.message) }.to_bytes()
        };
        if bytes.is_empty() {
            return write!(output, "error {}", self.code);
        }
        for chunk in bytes.utf8_chunks() {
            output.write_str(chunk.valid())?;
            if !chunk.invalid().is_empty() {
                output.write_str("\u{fffd}")?;
            }
        }
        Ok(())
    }
}

// Format the borrowed PROJ text before another call on, or destruction of,
// the context. Formatting streams replacement characters without an owned copy.
fn context_error(ctx: *mut c_void) -> ContextErrorText {
    unsafe {
        let code = proj_context_errno(ctx);
        ContextErrorText {
            code,
            message: proj_context_errno_string(ctx, code),
        }
    }
}

impl Drop for ProjTransform {
    fn drop(&mut self) {
        unsafe {
            if !self.op.is_null() {
                proj_destroy(self.op);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        default_transverse_mercator_algorithm, geocentric_utm_transverse_mercator,
        qatar_frame_transverse_mercator, text, validate_exact_geocentric_selection,
        validate_exact_helmert_selection, validate_exact_qatar_frame_selection, Error,
        InspectionContext, ProjTransform, TransverseMercatorAlgorithm,
    };
    #[test]
    fn utm_classifier_refuses_real_runtime_nonunique_candidates() {
        let matched =
            crate::UtmProfile::current().expect("real runtime must classify for this control");
        assert!(matches!(
            super::select_utm_arithmetic([matched; 3]),
            Err(Error::Unsupported(_))
        ));
        let nonmatching = [
            crate::UtmProfile::DoubleAngle,
            crate::UtmProfile::AuxiliaryLatitude,
        ]
        .into_iter()
        .find(|profile| *profile != matched)
        .unwrap();
        assert!(matches!(
            super::select_utm_arithmetic([nonmatching; 3]),
            Err(Error::Unsupported(_))
        ));
    }

    #[test]
    fn utm_classifier_requires_a_successful_real_comparison() {
        let matched =
            crate::UtmProfile::current().expect("real runtime must classify for this control");
        for probes in [&[(0.0, 91.0), (0.0, -91.0)][..], &[][..]] {
            assert!(matches!(
                super::select_utm_arithmetic_at([matched; 3], probes),
                Err(Error::Proj(_))
            ));
        }
    }

    use std::collections::BTreeSet;
    use std::ffi::{c_char, c_int, c_void, CString};
    use std::path::{Path, PathBuf};

    #[link(name = "proj")]
    unsafe extern "C" {
        fn proj_context_get_database_path(ctx: *mut c_void) -> *const c_char;
        fn proj_context_set_search_paths(
            ctx: *mut c_void,
            count: c_int,
            paths: *const *const c_char,
        );
    }

    /// A context that reads `proj.ini` and `proj.db` from `directory` only.
    fn configured_context(directory: &Path) -> InspectionContext {
        let ctx = unsafe { super::proj_context_create() };
        assert!(!ctx.is_null());
        let path = CString::new(directory.to_str().unwrap()).unwrap();
        unsafe { proj_context_set_search_paths(ctx, 1, [path.as_ptr()].as_ptr()) };
        InspectionContext(ctx)
    }

    /// Private data directories, each with the runtime's database and a
    /// `proj.ini` that holds only `tmerc_default_algo`.
    fn configurations(root: &Path) -> Vec<(TransverseMercatorAlgorithm, PathBuf)> {
        let database = PathBuf::from(text(unsafe {
            proj_context_get_database_path(InspectionContext::new().unwrap().0)
        }));
        [
            TransverseMercatorAlgorithm::PoderEngsager,
            TransverseMercatorAlgorithm::EvendenSnyder,
            TransverseMercatorAlgorithm::Auto,
        ]
        .into_iter()
        .map(|algorithm| {
            let directory = root.join(algorithm.name());
            std::fs::create_dir_all(&directory).unwrap();
            std::os::unix::fs::symlink(&database, directory.join("proj.db")).unwrap();
            std::fs::write(
                directory.join("proj.ini"),
                format!("[general]\ntmerc_default_algo = {}\n", algorithm.name()),
            )
            .unwrap();
            (algorithm, directory)
        })
        .collect()
    }

    #[test]
    fn each_context_reports_its_own_configured_transverse_mercator_default() {
        let root =
            std::env::temp_dir().join(format!("cugeo-proj-tmerc-default-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let configurations = configurations(&root);
        let contexts: Vec<_> = configurations
            .iter()
            .map(|(_, directory)| configured_context(directory))
            .collect();
        for order in [[0, 1, 2], [2, 0, 1], [1, 2, 0]] {
            for index in order {
                let (algorithm, _) = configurations[index];
                let ctx = contexts[index].0;
                assert_eq!(
                    default_transverse_mercator_algorithm(ctx).unwrap(),
                    algorithm
                );
                let geocentric = geocentric_utm_transverse_mercator(ctx);
                let frame = qatar_frame_transverse_mercator(ctx);
                if algorithm == TransverseMercatorAlgorithm::PoderEngsager {
                    assert_eq!(geocentric.unwrap().effective, algorithm);
                    assert!(frame
                        .unwrap()
                        .iter()
                        .all(|selection| selection.effective == algorithm));
                } else {
                    for result in [geocentric.map(|_| ()), frame.map(|_| ())] {
                        assert!(
                            matches!(&result, Err(Error::Unsupported(message)) if message.contains(algorithm.name())),
                            "{result:?}"
                        );
                    }
                }
            }
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn runtime_version_reads_identically_from_concurrent_threads() {
        let (major, minor, patch) = ProjTransform::runtime_version();
        let release = format!("{major}.{minor}.{patch}");
        let seen = std::thread::scope(|scope| {
            let readers = (0..16)
                .map(|_| {
                    scope.spawn(|| {
                        (0..20_000)
                            .map(|_| ProjTransform::proj_version().to_owned())
                            .collect::<BTreeSet<_>>()
                    })
                })
                .collect::<Vec<_>>();
            readers
                .into_iter()
                .flat_map(|reader| reader.join().unwrap())
                .collect::<BTreeSet<_>>()
        });
        assert_eq!(seen.len(), 1, "PROJ runtime version labels read: {seen:?}");
        assert!(
            seen.first().unwrap().starts_with(&release),
            "PROJ runtime version label {seen:?} does not name release {release}"
        );
    }

    #[test]
    fn proj_selects_registered_promoted_3d_helmert_operations() {
        for pair in [(4614, 4979), (4283, 7843), (7911, 7912), (7912, 6319)] {
            validate_exact_helmert_selection(pair.0, pair.1).unwrap();
        }
    }

    #[test]
    fn proj_selects_registered_promoted_3d_frame_in_both_directions() {
        validate_exact_qatar_frame_selection(false).unwrap();
        validate_exact_qatar_frame_selection(true).unwrap();
    }

    #[test]
    fn proj_selects_registered_wgs84_geocentric_conversion_in_both_directions() {
        validate_exact_geocentric_selection(1, false).unwrap();
        validate_exact_geocentric_selection(1, true).unwrap();
        validate_exact_geocentric_selection(2, false).unwrap();
        validate_exact_geocentric_selection(3, false).unwrap();
        validate_exact_geocentric_selection(4, false).unwrap();
    }

    #[test]
    fn selection_rejects_unregistered_helmert_pair_before_proj() {
        let error = validate_exact_helmert_selection(4326, 4979).unwrap_err();
        assert!(error
            .to_string()
            .contains("not a registered Helmert profile"));
    }
}
