// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use serde_json::{Map, Value};

pub(crate) mod preparation;

unsafe extern "C" {
    fn proj_get_codes_from_database(
        ctx: *mut c_void,
        authority: *const c_char,
        kind: c_int,
        allow_deprecated: c_int,
    ) -> *mut *mut c_char;
    fn proj_string_list_destroy(list: *mut *mut c_char);
    fn proj_create_argv(ctx: *mut c_void, argc: c_int, argv: *mut *mut c_char) -> *mut c_void;
    fn proj_context_use_proj4_init_rules(ctx: *mut c_void, enable: c_int);
    fn proj_create_from_database(
        ctx: *mut c_void,
        auth: *const c_char,
        code: *const c_char,
        category: c_int,
        alternative: c_int,
        options: *const *const c_char,
    ) -> *mut c_void;
    fn proj_create_from_wkt(
        ctx: *mut c_void,
        text: *const c_char,
        options: *const *const c_char,
        warnings: *mut *mut *mut c_char,
        errors: *mut *mut *mut c_char,
    ) -> *mut c_void;
    fn proj_get_name(obj: *const c_void) -> *const c_char;
    fn proj_get_prime_meridian(ctx: *mut c_void, obj: *const c_void) -> *mut c_void;
    fn proj_prime_meridian_get_parameters(
        ctx: *mut c_void,
        prime_meridian: *const c_void,
        longitude: *mut f64,
        unit_conversion_factor: *mut f64,
        unit_name: *mut *const c_char,
    ) -> c_int;
    fn proj_is_equivalent_to_with_ctx(
        ctx: *mut c_void,
        obj: *const c_void,
        other: *const c_void,
        criterion: c_int,
    ) -> c_int;
    fn proj_crs_get_coordinate_system(ctx: *mut c_void, obj: *const c_void) -> *mut c_void;
    fn proj_crs_alter_cs_linear_unit(
        ctx: *mut c_void,
        crs: *const c_void,
        name: *const c_char,
        factor: f64,
        authority: *const c_char,
        code: *const c_char,
    ) -> *mut c_void;
    fn proj_cs_get_axis_count(ctx: *mut c_void, cs: *const c_void) -> c_int;
    fn proj_cs_get_axis_info(
        ctx: *mut c_void,
        cs: *const c_void,
        index: c_int,
        name: *mut *const c_char,
        abbrev: *mut *const c_char,
        direction: *mut *const c_char,
        factor: *mut f64,
        unit: *mut *const c_char,
        auth: *mut *const c_char,
        code: *mut *const c_char,
    ) -> c_int;
    fn proj_crs_get_sub_crs(ctx: *mut c_void, obj: *const c_void, index: c_int) -> *mut c_void;
    fn proj_get_source_crs(ctx: *mut c_void, obj: *const c_void) -> *mut c_void;
    fn proj_get_target_crs(ctx: *mut c_void, obj: *const c_void) -> *mut c_void;
    fn proj_as_wkt(
        ctx: *mut c_void,
        obj: *const c_void,
        dialect: c_int,
        options: *const *const c_char,
    ) -> *const c_char;
    fn proj_as_projjson(
        ctx: *mut c_void,
        obj: *const c_void,
        options: *const *const c_char,
    ) -> *const c_char;
    fn proj_as_proj_string(
        ctx: *mut c_void,
        obj: *const c_void,
        dialect: c_int,
        options: *const *const c_char,
    ) -> *const c_char;
    fn proj_identify(
        ctx: *mut c_void,
        obj: *const c_void,
        auth: *const c_char,
        options: *const *const c_char,
        confidence: *mut *mut c_int,
    ) -> *mut c_void;
    fn proj_list_get_count(list: *const c_void) -> c_int;
    fn proj_list_get(ctx: *mut c_void, list: *const c_void, index: c_int) -> *mut c_void;
    fn proj_list_destroy(list: *mut c_void);
    fn proj_int_list_destroy(list: *mut c_int);
}

const GEOGRAPHIC_2D: i32 = 12;
const GEOGRAPHIC_3D: i32 = 13;
const PROJECTED: i32 = 15;
const COMPOUND: i32 = 16;
const BOUND: i32 = 19;
const EQUIVALENT: i32 = 1;

/// Semantic CRS family, retaining datum, ellipsoid, prime meridian and projection
/// parameters. Projected linear units and visualization axes do not distinguish
/// families; geographic units remain degrees. Unlisted is not an execution refusal.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CrsFamily {
    Unlisted = 0,
    Wgs84Geographic = 1,
    Wgs84Utm = 2,
    WebMercator = 3,
    WorldMercator = 4,
    EquidistantCylindrical = 5,
}

/// WKT dialects with axis-aware semantic round-trip validation.
#[derive(Clone, Copy)]
pub enum WktVersion {
    Wkt1Gdal,
    Wkt2_2015,
    Wkt2_2019,
}

/// Copied axis metadata in declared order. Angular factors convert to radians;
/// linear factors convert to metres. Missing metadata remains absent.
#[derive(Debug, Clone, Serialize)]
pub struct AxisInfo {
    pub name: Option<String>,
    pub abbrev: Option<String>,
    pub direction: Option<String>,
    pub unit_name: Option<String>,
    pub unit_conversion_factor: Option<f64>,
    pub unit_auth_code: Option<String>,
    pub unit_code: Option<String>,
}

/// Copied CRS metadata. Horizontal predicates inspect bound sources and the
/// first compound component; kind and axes retain the enclosing definition.
#[derive(Debug, Clone, Serialize)]
pub struct CrsInfo {
    pub kind: i32,
    pub name: Option<String>,
    pub type_name: String,
    pub axis_info: Vec<AxisInfo>,
    pub is_geographic: bool,
    pub is_projected: bool,
    pub horizontal_unit: Option<(String, f64)>,
    /// Geographic horizontal prime meridian, east of Greenwich in radians.
    pub prime_meridian_longitude_radians: Option<f64>,
    pub component_count: usize,
}

/// A database identification candidate; confidence does not imply equivalence.
#[derive(Debug, Clone, Serialize)]
pub struct AuthorityMatch {
    pub authority: String,
    pub code: String,
    pub confidence: i32,
}

preparation::heap_fields!(AuthorityMatch => authority, code);

/// Runtime and database identity of this interpretation context.
#[derive(Debug, Clone, Serialize)]
pub struct CrsRuntime {
    pub proj_version: String,
    pub database_path: String,
    pub database_metadata: Map<String, Value>,
}

/// Owned complete CRS and network-disabled PROJ context. Calls using one CRS,
/// including comparisons, require caller serialization. No CUDA is initialized.
pub struct Crs {
    pub(super) object: PjObject,
    pub(super) context: std::rc::Rc<InspectionContext>,
}

fn cstring(value: &str) -> Result<CString> {
    CString::new(value).map_err(|_| Error::InvalidCrs("CRS text contains NUL".into()))
}

struct JsonLength(usize);

impl std::io::Write for JsonLength {
    fn write(&mut self, value: &[u8]) -> std::io::Result<usize> {
        self.0 = self
            .0
            .checked_add(value.len())
            .ok_or(std::io::ErrorKind::OutOfMemory)?;
        Ok(value.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

pub(crate) fn json_length(value: &impl serde::Serialize, pretty: bool) -> Result<usize> {
    let mut length = JsonLength(0);
    if pretty {
        serde_json::to_writer_pretty(&mut length, value)
    } else {
        serde_json::to_writer(&mut length, value)
    }
    .map_err(|error| Error::Io(error.to_string()))?;
    Ok(length.0)
}

fn optional_text(value: *const c_char) -> Option<String> {
    let value = text(value);
    (!value.is_empty()).then_some(value)
}

fn type_name(kind: i32) -> &'static str {
    match kind {
        9 => "Geodetic CRS",
        10 => "Geocentric CRS",
        12 => "Geographic 2D CRS",
        13 => "Geographic 3D CRS",
        14 => "Vertical CRS",
        15 => "Projected CRS",
        16 => "Compound CRS",
        17 => "Temporal CRS",
        18 => "Engineering CRS",
        19 => "Bound CRS",
        20 => "Other CRS",
        28 => "Derived Projected CRS",
        _ => "Unknown CRS",
    }
}

fn export_error(error: Error) -> Error {
    if let Err(unavailable) = Crs::context() {
        return unavailable;
    }
    match error {
        Error::InvalidCrs(message) => Error::Unsupported(format!(
            "missing capability: exported CRS cannot be reparsed: {message}"
        )),
        error => error,
    }
}

impl Crs {
    /// Inspect complete semantic membership without selecting an operation,
    /// replacing this definition, or admitting coordinate execution.
    pub fn family(&self) -> Result<CrsFamily> {
        crate::lowering::family(self, &preparation::Preparation::new(None, 0)?)
    }

    pub(crate) fn family_catalog_epsg(
        &self,
        candidates: impl Iterator<Item = u32> + Clone,
        budget: &preparation::Preparation,
    ) -> Result<Option<u32>> {
        if unsafe { proj_get_type(self.object.0) } != PROJECTED {
            return self.equivalent_catalog_epsg_prepared(candidates, budget);
        }
        let mut axes = 0usize;
        self.visit_axes(self.object.0, &mut |_, _| {
            axes += 1;
            Ok(())
        })?;
        if axes != 2 {
            return Ok(None);
        }
        let metres = PjObject::new(
            unsafe {
                proj_crs_alter_cs_linear_unit(
                    self.context.0,
                    self.object.0,
                    c"metre".as_ptr(),
                    1.0,
                    ptr::null(),
                    ptr::null(),
                )
            },
            self.context.0,
            "projected family units",
            Some(budget),
        )?;
        let normalized = Self::checked(self.context.clone(), unsafe {
            proj_normalize_for_visualization(self.context.0, metres.0)
        })?;
        normalized.equivalent_catalog_epsg_prepared(candidates, budget)
    }

    fn context() -> Result<std::rc::Rc<InspectionContext>> {
        let context = InspectionContext::new()?;
        require_database(context.0)?;
        Ok(std::rc::Rc::new(context))
    }

    fn checked(context: std::rc::Rc<InspectionContext>, value: *mut c_void) -> Result<Self> {
        if value.is_null() {
            require_database(context.0)?;
            return Err(Error::InvalidCrs(format!(
                "PROJ cannot create CRS: {}",
                context_error(context.0)
            )));
        }
        let object = PjObject(value);
        if unsafe { proj_get_type(value) } == PJ_TYPE_COORDINATE_METADATA {
            return Err(Error::Unsupported(
                "missing capability: coordinate metadata with an epoch is not a CRS value".into(),
            ));
        }
        if unsafe { proj_is_crs(value) } == 0 {
            return Err(Error::InvalidCrs("definition is not a CRS".into()));
        }
        Ok(Self { object, context })
    }

    /// Interpret authority, WKT, PROJ parameters or JSON mapping text. Free-text
    /// name searches, paths and URL retrieval are not admitted.
    pub fn from_definition(definition: &str) -> Result<Self> {
        Self::definition_in(Self::context()?, definition)
    }

    pub(crate) fn related_definition(&self, definition: &str) -> Result<Self> {
        Self::definition_in(self.context.clone(), definition)
    }

    pub(crate) fn prepared_related_definition(
        &self,
        definition: &str,
        budget: &preparation::Preparation,
    ) -> Result<Self> {
        Self::definition_prepared(self.context.clone(), definition, budget)
    }

    fn definition_in(context: std::rc::Rc<InspectionContext>, definition: &str) -> Result<Self> {
        Self::definition_prepared(
            context,
            definition,
            &preparation::Preparation::new(None, 0)?,
        )
    }

    pub(crate) fn prepared_definition(
        definition: &str,
        budget: &preparation::Preparation,
    ) -> Result<Self> {
        Self::definition_prepared(Self::context()?, definition, budget)
    }

    fn definition_prepared(
        context: std::rc::Rc<InspectionContext>,
        definition: &str,
        budget: &preparation::Preparation,
    ) -> Result<Self> {
        let value = definition.trim();
        if value.starts_with('{') {
            let (mapping, bytes) =
                preparation::parse_json::<Map<String, Value>>(value, "CRS request", budget)
                    .map_err(|error| match error {
                        Error::InvalidArgument(message) => Error::InvalidCrs(message),
                        error => error,
                    })?;
            let result = Self::mapping_prepared(context, &mapping, budget);
            budget.release(bytes);
            return result;
        }
        if value.starts_with('+') || value.starts_with("proj=") || value.starts_with("init=") {
            budget.check(
                value
                    .len()
                    .checked_add(11)
                    .ok_or_else(preparation::exhausted)?,
            )?;
            return Self::proj4_in(context, value);
        }
        budget.check(
            value
                .len()
                .checked_add(1)
                .ok_or_else(preparation::exhausted)?,
        )?;
        if value.contains('[') || value.contains('(') {
            return match Self::wkt_in(context.clone(), value) {
                Err(Error::InvalidCrs(_)) => Self::unsupported_in(context, value, budget.limited()),
                result => result,
            };
        }
        let identifier = value.split_once(':').is_some_and(|(auth, code)| {
            !auth.is_empty()
                && !code.is_empty()
                && auth.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
                && code
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"_.+@:-".contains(&b))
        });
        if !identifier {
            return Self::unsupported_in(context, value, budget.limited());
        }
        let definition = cstring(value)?;
        let object = unsafe { proj_create(context.0, definition.as_ptr()) };
        Self::checked(context, object)
    }

    fn unsupported_in(
        context: std::rc::Rc<InspectionContext>,
        value: &str,
        bounded: bool,
    ) -> Result<Self> {
        classify_crs_definition_message(context.0, "input", &cstring(value)?, bounded)?;
        Err(Error::Unsupported(
            "missing capability: CRS text outside authority, WKT, PROJ parameters or JSON mapping forms".into(),
        ))
    }

    /// Look up an authority CRS in the runtime database, without operation or
    /// grid admission. Unknown identifiers return InvalidCrs.
    pub fn from_authority(authority: &str, code: &str) -> Result<Self> {
        let context = Self::context()?;
        let authority = cstring(authority)?;
        let code = cstring(code)?;
        let object = unsafe {
            proj_create_from_database(
                context.0,
                authority.as_ptr(),
                code.as_ptr(),
                3,
                0,
                ptr::null(),
            )
        };
        Self::checked(context, object)
    }

    pub(crate) fn prepared_authority(
        authority: &str,
        code: &str,
        budget: &preparation::Preparation,
    ) -> Result<Self> {
        budget.check(
            authority
                .len()
                .checked_add(code.len())
                .and_then(|n| n.checked_add(2))
                .ok_or_else(preparation::exhausted)?,
        )?;
        Self::from_authority(authority, code)
    }

    /// Parse WKT1 or WKT2 as a complete CRS, retaining axes and components.
    pub fn from_wkt(value: &str) -> Result<Self> {
        Self::wkt_in(Self::context()?, value)
    }

    pub(crate) fn prepared_wkt(value: &str, budget: &preparation::Preparation) -> Result<Self> {
        budget.check(
            value
                .len()
                .checked_add(1)
                .ok_or_else(preparation::exhausted)?,
        )?;
        Self::from_wkt(value)
    }

    fn wkt_in(context: std::rc::Rc<InspectionContext>, value: &str) -> Result<Self> {
        let value = cstring(value)?;
        Self::wkt_cstr_in(context, &value)
    }

    fn wkt_cstr_in(context: std::rc::Rc<InspectionContext>, value: &CStr) -> Result<Self> {
        let object = unsafe {
            proj_create_from_wkt(
                context.0,
                value.as_ptr(),
                ptr::null(),
                ptr::null_mut(),
                ptr::null_mut(),
            )
        };
        Self::checked(context, object)
    }

    /// Parse legacy PROJ CRS parameters, supplying CRS interpretation when the
    /// type parameter is absent. Coordinate-operation definitions are invalid.
    pub fn from_proj4(value: &str) -> Result<Self> {
        Self::proj4_in(Self::context()?, value)
    }

    pub(crate) fn prepared_proj4(value: &str, budget: &preparation::Preparation) -> Result<Self> {
        budget.check(
            value
                .len()
                .checked_add(11)
                .ok_or_else(preparation::exhausted)?,
        )?;
        Self::from_proj4(value)
    }

    fn proj4_in(context: std::rc::Rc<InspectionContext>, value: &str) -> Result<Self> {
        unsafe { proj_context_use_proj4_init_rules(context.0, 1) };
        let has_type = value
            .split_whitespace()
            .any(|v| v.trim_start_matches('+').starts_with("type="));
        let suffix = if has_type { "" } else { " +type=crs" };
        let mut definition = Vec::with_capacity(value.len() + suffix.len() + 1);
        definition.extend_from_slice(value.as_bytes());
        definition.extend_from_slice(suffix.as_bytes());
        let definition = CString::new(definition)
            .map_err(|_| Error::InvalidCrs("CRS text contains NUL".into()))?;
        let object = unsafe { proj_create(context.0, definition.as_ptr()) };
        Self::checked(context, object)
    }

    /// Marshal a nonempty mapping. A proj/init key selects scalar PROJ
    /// parameters; every other mapping is PROJJSON. No fallback follows errors.
    pub fn from_mapping(mapping: &Map<String, Value>) -> Result<Self> {
        Self::mapping_in(Self::context()?, mapping)
    }

    fn mapping_in(
        context: std::rc::Rc<InspectionContext>,
        mapping: &Map<String, Value>,
    ) -> Result<Self> {
        Self::mapping_prepared(context, mapping, &preparation::Preparation::new(None, 0)?)
    }

    pub(crate) fn prepared_mapping(
        mapping: &Map<String, Value>,
        budget: &preparation::Preparation,
    ) -> Result<Self> {
        Self::mapping_prepared(Self::context()?, mapping, budget)
    }

    fn mapping_prepared(
        context: std::rc::Rc<InspectionContext>,
        mapping: &Map<String, Value>,
        budget: &preparation::Preparation,
    ) -> Result<Self> {
        if mapping.is_empty() {
            return Err(Error::InvalidCrs("empty CRS mapping".into()));
        }
        if mapping.contains_key("proj") || mapping.contains_key("init") {
            let mut bytes = (mapping.len() + 1)
                .checked_mul(std::mem::size_of::<CString>() + std::mem::size_of::<*mut c_char>())
                .ok_or_else(preparation::exhausted)?;
            for (key, value) in mapping {
                let value_bytes = match value {
                    Value::Bool(_) => 0,
                    Value::String(value) => value.len(),
                    Value::Number(_) => 24,
                    _ => 0,
                };
                bytes = bytes
                    .checked_add(key.len())
                    .and_then(|n| n.checked_add(value_bytes + 3))
                    .ok_or_else(preparation::exhausted)?;
            }
            budget.check(bytes.checked_add(11).ok_or_else(preparation::exhausted)?)?;
            let mut parameters = Vec::with_capacity(mapping.len() + 1);
            for (key, value) in mapping {
                let value: Option<&str> = match value {
                    Value::Bool(true) => {
                        let mut parameter = Vec::with_capacity(key.len() + 2);
                        parameter.push(b'+');
                        parameter.extend_from_slice(key.as_bytes());
                        parameters.push(
                            CString::new(parameter)
                                .map_err(|_| Error::InvalidCrs("CRS text contains NUL".into()))?,
                        );
                        continue;
                    }
                    Value::Bool(false) => continue,
                    Value::String(value) => Some(value),
                    Value::Number(_) => None,
                    _ => {
                        return Err(Error::InvalidCrs(
                            "PROJ parameters require scalar string/number/boolean values".into(),
                        ))
                    }
                };
                let value_bytes = if let Some(value) = value {
                    value.len()
                } else {
                    json_length(&mapping[key], false)?
                };
                let mut parameter = Vec::with_capacity(key.len() + value_bytes + 3);
                parameter.push(b'+');
                parameter.extend_from_slice(key.as_bytes());
                parameter.push(b'=');
                if let Some(value) = value {
                    parameter.extend_from_slice(value.as_bytes());
                } else {
                    serde_json::to_writer(&mut parameter, &mapping[key])
                        .map_err(|error| Error::InvalidCrs(error.to_string()))?;
                }
                parameters.push(
                    CString::new(parameter)
                        .map_err(|_| Error::InvalidCrs("CRS text contains NUL".into()))?,
                );
            }
            if mapping.get("type").is_none_or(|v| *v == Value::Bool(false)) {
                parameters.push(CString::new("+type=crs").unwrap());
            }
            unsafe { proj_context_use_proj4_init_rules(context.0, 1) };
            let mut argv = parameters
                .iter()
                .map(|p| p.as_ptr().cast_mut())
                .collect::<Vec<_>>();
            let object =
                unsafe { proj_create_argv(context.0, argv.len() as c_int, argv.as_mut_ptr()) };
            Self::checked(context, object)
        } else {
            let required = json_length(mapping, false)?
                .checked_add(1)
                .ok_or_else(preparation::exhausted)?;
            budget.check(required)?;
            let mut definition = Vec::with_capacity(required);
            serde_json::to_writer(&mut definition, mapping)
                .map_err(|error| Error::InvalidCrs(error.to_string()))?;
            let definition = CString::new(definition)
                .map_err(|_| Error::InvalidCrs("CRS text contains NUL".into()))?;
            let object = unsafe { proj_create(context.0, definition.as_ptr()) };
            Self::checked(context, object)
        }
    }

    /// Axis-aware native equivalence of the complete CRS definitions.
    pub fn equals(&self, other: &Self) -> Result<bool> {
        self.equivalent(other, false)
    }

    /// Complete semantic equivalence, optionally ignoring only geographic axis order.
    pub fn equivalent(&self, other: &Self, ignore_geographic_axis_order: bool) -> Result<bool> {
        require_database(self.context.0)?;
        Ok(unsafe {
            proj_is_equivalent_to_with_ctx(
                self.context.0,
                self.object.0,
                other.object.0,
                if ignore_geographic_axis_order {
                    2
                } else {
                    EQUIVALENT
                },
            )
        } != 0)
    }

    /// An EPSG code only when its complete definition is equivalent.
    /// Geographic axis order may be ignored explicitly; datum and dimensions remain significant.
    pub fn equivalent_epsg(&self, ignore_geographic_axis_order: bool) -> Result<Option<u32>> {
        self.equivalent_epsg_prepared(
            ignore_geographic_axis_order,
            &preparation::Preparation::new(None, 0)?,
        )
    }

    pub(crate) fn equivalent_epsg_prepared(
        &self,
        ignore_geographic_axis_order: bool,
        budget: &preparation::Preparation,
    ) -> Result<Option<u32>> {
        budget.scoped(|| {
            for candidate in self.identify_prepared(Some("EPSG"), 0, budget)? {
                if self.equivalent_authority_code_prepared(
                    "EPSG",
                    &candidate.code,
                    ignore_geographic_axis_order,
                    budget,
                )? {
                    return candidate.code.parse().map(Some).map_err(|_| {
                        budget.error(Error::Proj, format_args!("EPSG code is not numeric"))
                    });
                }
            }
            if ignore_geographic_axis_order && unsafe { proj_get_type(self.object.0) } == 12 {
                // Identification can return no axis-variant candidate. Search complete
                // geographic definitions without changing the CRS being compared.
                struct Codes(*mut *mut c_char);
                impl Drop for Codes {
                    fn drop(&mut self) {
                        unsafe { proj_string_list_destroy(self.0) };
                    }
                }
                let codes = Codes(unsafe {
                    proj_get_codes_from_database(self.context.0, c"EPSG".as_ptr(), 12, 0)
                });
                if codes.0.is_null() {
                    return Err(budget.error(
                        Error::Proj,
                        format_args!("query geographic CRS codes failed"),
                    ));
                }
                let mut index = 0;
                loop {
                    let code = unsafe { *codes.0.add(index) };
                    if code.is_null() {
                        break;
                    }
                    let candidate = PjObject::new(
                        unsafe {
                            proj_create_from_database(
                                self.context.0,
                                c"EPSG".as_ptr(),
                                code,
                                3,
                                0,
                                ptr::null(),
                            )
                        },
                        self.context.0,
                        "geographic CRS candidate",
                        Some(budget),
                    )?;
                    if unsafe {
                        proj_is_equivalent_to_with_ctx(
                            self.context.0,
                            self.object.0,
                            candidate.0,
                            2,
                        )
                    } != 0
                    {
                        return unsafe { budget.c_text(code)? }
                            .parse()
                            .map(Some)
                            .map_err(|_| {
                                budget.error(Error::Proj, format_args!("EPSG code is not numeric"))
                            });
                    }
                    index += 1;
                }
            }
            Ok(None)
        })
    }
    fn equivalent_authority_code_prepared(
        &self,
        authority: &str,
        code: &str,
        ignore_geographic_axis_order: bool,
        budget: &preparation::Preparation,
    ) -> Result<bool> {
        let _text = budget.reserve(
            authority
                .len()
                .checked_add(code.len())
                .and_then(|n| n.checked_add(2))
                .ok_or_else(preparation::exhausted)?,
        )?;
        let authority = cstring(authority)?;
        let code = cstring(code)?;
        let reference = PjObject::new(
            unsafe {
                proj_create_from_database(
                    self.context.0,
                    authority.as_ptr(),
                    code.as_ptr(),
                    3,
                    0,
                    ptr::null(),
                )
            },
            self.context.0,
            "authority candidate",
            Some(budget),
        )?;
        Ok(unsafe {
            proj_is_equivalent_to_with_ctx(
                self.context.0,
                self.object.0,
                reference.0,
                if ignore_geographic_axis_order {
                    2
                } else {
                    EQUIVALENT
                },
            )
        } != 0)
    }

    /// Complete equivalence among identified members of a restricted catalog.
    /// WGS84 geographic axis variants also compare directly with EPSG:4326;
    /// no database-wide geographic search is performed.
    pub(crate) fn equivalent_catalog_epsg_prepared(
        &self,
        candidates: impl Iterator<Item = u32> + Clone,
        budget: &preparation::Preparation,
    ) -> Result<Option<u32>> {
        budget.scoped(|| {
            if unsafe { proj_get_type(self.object.0) } == GEOGRAPHIC_2D
                && candidates.clone().any(|code| code == 4326)
                && self.equivalent_authority_code_prepared("EPSG", "4326", true, budget)?
            {
                return Ok(Some(4326));
            }
            for candidate in self.identify_prepared(Some("EPSG"), 0, budget)? {
                let code = candidate
                    .code
                    .parse::<u32>()
                    .map_err(|_| Error::Proj("EPSG code is not numeric".into()))?;
                if candidates.clone().any(|allowed| allowed == code)
                    && self.equivalent_authority_code_prepared(
                        "EPSG",
                        &candidate.code,
                        true,
                        budget,
                    )?
                {
                    return Ok(Some(code));
                }
            }
            Ok(None)
        })
    }

    /// Export a dialect only if reparsing preserves axis-aware equivalence.
    pub fn to_wkt(&self, version: WktVersion) -> Result<String> {
        self.with_wkt(version, |value| Ok(value.to_owned()))
    }

    pub(crate) fn with_wkt<T>(
        &self,
        version: WktVersion,
        consume: impl FnOnce(&str) -> Result<T>,
    ) -> Result<T> {
        let dialect = match version {
            WktVersion::Wkt1Gdal => 4,
            WktVersion::Wkt2_2015 => 0,
            WktVersion::Wkt2_2019 => 2,
        };
        let export = || {
            let pointer =
                unsafe { proj_as_wkt(self.context.0, self.object.0, dialect, ptr::null()) };
            if pointer.is_null() || unsafe { *pointer } == 0 {
                return Err(Error::Unsupported(
                    "missing capability: CRS is not representable in the requested WKT dialect"
                        .into(),
                ));
            }
            Ok(unsafe { CStr::from_ptr(pointer) })
        };
        let parsed = Self::wkt_cstr_in(self.context.clone(), export()?).map_err(export_error)?;
        if !self.equals(&parsed)? {
            return Err(export_error(Error::Unsupported(
                "missing capability: WKT export loses CRS meaning".into(),
            )));
        }
        drop(parsed);
        // Reacquire after validation so no intervening PROJ call can invalidate
        // the borrowed export while the consumer reads it.
        let value = export()?;
        consume(
            value
                .to_str()
                .map_err(|_| Error::Proj("WKT export is not UTF-8".into()))?,
        )
    }

    /// Export full PROJJSON, with semantic round-trip validation.
    pub fn to_projjson(&self) -> Result<String> {
        let value =
            optional_text(unsafe { proj_as_projjson(self.context.0, self.object.0, ptr::null()) })
                .ok_or_else(|| Error::Unsupported("missing capability: PROJJSON export".into()))?;
        if !self.equals(&self.related_definition(&value).map_err(export_error)?)? {
            return Err(export_error(Error::Unsupported(
                "missing capability: PROJJSON export loses CRS meaning".into(),
            )));
        }
        Ok(value)
    }

    /// Legacy PROJ parameter export. Names, axes, ensembles and other modern
    /// metadata may be lost; this text is not an identity or internal transport.
    pub fn to_proj4(&self) -> Result<String> {
        optional_text(unsafe { proj_as_proj_string(self.context.0, self.object.0, 0, ptr::null()) })
            .ok_or_else(|| Error::Unsupported("missing capability: legacy PROJ export".into()))
    }

    /// Runtime-ordered authority candidates at or above a 0..=100 threshold.
    /// An empty result is not an error and establishes no semantic equality.
    pub fn identify(&self, authority: Option<&str>, threshold: i32) -> Result<Vec<AuthorityMatch>> {
        self.identify_prepared(
            authority,
            threshold,
            &preparation::Preparation::new(None, 0)?,
        )
    }

    fn identify_prepared(
        &self,
        authority: Option<&str>,
        threshold: i32,
        budget: &preparation::Preparation,
    ) -> Result<Vec<AuthorityMatch>> {
        budget.scoped(|| {
            if !(0..=100).contains(&threshold) {
                return Err(Error::InvalidArgument(
                    "confidence threshold must be in 0..=100".into(),
                ));
            }
            require_database(self.context.0)?;
            let _authority = budget.reserve(authority.map_or(0, |value| value.len() + 1))?;
            let authority = authority.map(cstring).transpose()?;
            let mut confidence = ptr::null_mut();
            let list = unsafe {
                proj_identify(
                    self.context.0,
                    self.object.0,
                    authority.as_ref().map_or(ptr::null(), |a| a.as_ptr()),
                    ptr::null(),
                    &mut confidence,
                )
            };
            struct Matches(*mut c_void, *mut c_int);
            impl Drop for Matches {
                fn drop(&mut self) {
                    unsafe {
                        proj_list_destroy(self.0);
                        proj_int_list_destroy(self.1);
                    }
                }
            }
            let _matches = Matches(list, confidence);
            if list.is_null() {
                return Err(Error::Proj(format!(
                    "PROJ identification: {}",
                    context_error(self.context.0)
                )));
            }
            let count = unsafe { proj_list_get_count(list) };
            if count < 0 || (count > 0 && confidence.is_null()) {
                return Err(Error::Proj(
                    "PROJ identification returned no confidence values".into(),
                ));
            }
            let mut result = Vec::new();
            for index in 0..count {
                let score = unsafe { *confidence.add(index as usize) };
                if score < threshold {
                    continue;
                }
                let candidate = PjObject::new(
                    unsafe { proj_list_get(self.context.0, list, index) },
                    self.context.0,
                    "identification candidate",
                    Some(budget),
                )?;
                let authority = unsafe { proj_get_id_auth_name(candidate.0, 0) };
                let code = unsafe { proj_get_id_code(candidate.0, 0) };
                if !authority.is_null() && !code.is_null() {
                    budget.push(
                        &mut result,
                        AuthorityMatch {
                            authority: unsafe { budget.c_text(authority)? },
                            code: unsafe { budget.c_text(code)? },
                            confidence: score,
                        },
                    )?;
                }
            }
            Ok(result)
        })
    }

    /// Use an authority identifier only when it is semantically equivalent;
    /// otherwise return full WKT2_2019, never a lossy best match.
    pub fn to_definition(&self) -> Result<String> {
        if let Some(candidate) = self.identify(None, 70)?.first() {
            if self.equivalent_authority_code_prepared(
                &candidate.authority,
                &candidate.code,
                false,
                &preparation::Preparation::new(None, 0)?,
            )? {
                return Ok(format!("{}:{}", candidate.authority, candidate.code));
            }
        }
        self.to_wkt(WktVersion::Wkt2_2019)
    }

    fn axes(&self, object: *mut c_void) -> Result<Vec<AxisInfo>> {
        let mut count = 0;
        self.visit_axes(object, &mut |_, _| {
            count += 1;
            Ok(())
        })?;
        let mut axes = Vec::with_capacity(count);
        self.visit_axes(object, &mut |[name, abbrev, direction, unit, auth, code],
                                      factor| {
            axes.push(AxisInfo {
                name: optional_text(name),
                abbrev: optional_text(abbrev),
                direction: optional_text(direction),
                unit_name: optional_text(unit),
                unit_conversion_factor: factor.is_finite().then_some(factor),
                unit_auth_code: optional_text(auth),
                unit_code: optional_text(code),
            });
            Ok(())
        })?;
        Ok(axes)
    }

    fn visit_axes(
        &self,
        object: *mut c_void,
        visitor: &mut impl FnMut([*const c_char; 6], f64) -> Result<()>,
    ) -> Result<()> {
        if unsafe { proj_get_type(object) } == COMPOUND {
            let mut index = 0;
            loop {
                let child = unsafe { proj_crs_get_sub_crs(self.context.0, object, index) };
                if child.is_null() {
                    break;
                }
                let child = PjObject(child);
                self.visit_axes(child.0, visitor)?;
                index += 1;
            }
            if index == 0 {
                return Err(Error::Proj("compound CRS has no components".into()));
            }
            return Ok(());
        }
        if unsafe { proj_get_type(object) } == BOUND {
            let source = PjObject::new(
                unsafe { proj_get_source_crs(self.context.0, object) },
                self.context.0,
                "bound source",
                None,
            )?;
            return self.visit_axes(source.0, visitor);
        }
        let cs = PjObject::new(
            unsafe { proj_crs_get_coordinate_system(self.context.0, object) },
            self.context.0,
            "coordinate system",
            None,
        )?;
        let count = unsafe { proj_cs_get_axis_count(self.context.0, cs.0) };
        if count < 0 {
            return Err(Error::Proj("cannot inspect CRS axes".into()));
        }
        for index in 0..count {
            let (mut name, mut abbrev, mut direction, mut unit, mut auth, mut code) = (
                ptr::null(),
                ptr::null(),
                ptr::null(),
                ptr::null(),
                ptr::null(),
                ptr::null(),
            );
            let mut factor = f64::NAN;
            if unsafe {
                proj_cs_get_axis_info(
                    self.context.0,
                    cs.0,
                    index,
                    &mut name,
                    &mut abbrev,
                    &mut direction,
                    &mut factor,
                    &mut unit,
                    &mut auth,
                    &mut code,
                )
            } != 1
            {
                return Err(Error::Proj("cannot inspect CRS axis".into()));
            }
            visitor([name, abbrev, direction, unit, auth, code], factor)?;
        }
        Ok(())
    }

    fn children(&self, object: *mut c_void) -> Result<Vec<PjObject>> {
        if unsafe { proj_get_type(object) } != COMPOUND {
            return Ok(Vec::new());
        }
        let mut children = Vec::new();
        loop {
            let child =
                unsafe { proj_crs_get_sub_crs(self.context.0, object, children.len() as c_int) };
            if child.is_null() {
                break;
            }
            children.push(PjObject(child));
        }
        if children.is_empty() {
            return Err(Error::Proj("compound CRS has no components".into()));
        }
        Ok(children)
    }

    fn horizontal(&self, object: *mut c_void) -> Result<PjObject> {
        let kind = unsafe { proj_get_type(object) };
        if kind == BOUND {
            let source = PjObject::new(
                unsafe { proj_get_source_crs(self.context.0, object) },
                self.context.0,
                "bound source",
                None,
            )?;
            self.horizontal(source.0)
        } else if kind == COMPOUND {
            let child = unsafe { proj_crs_get_sub_crs(self.context.0, object, 0) };
            if child.is_null() {
                return Err(Error::Proj("compound CRS has no components".into()));
            }
            let child = PjObject(child);
            self.horizontal(child.0)
        } else {
            PjObject::new(
                unsafe { proj_clone(self.context.0, object) },
                self.context.0,
                "horizontal CRS",
                None,
            )
        }
    }

    /// Copied type, predicate, axis and horizontal-unit metadata.
    pub fn info(&self) -> Result<CrsInfo> {
        let kind = unsafe { proj_get_type(self.object.0) };
        let horizontal = self.horizontal(self.object.0)?;
        let horizontal_kind = unsafe { proj_get_type(horizontal.0) };
        let is_geographic = [GEOGRAPHIC_2D, GEOGRAPHIC_3D].contains(&horizontal_kind);
        let is_projected = horizontal_kind == PROJECTED;
        let mut horizontal_unit = None;
        if is_geographic || is_projected {
            let mut first = true;
            self.visit_axes(horizontal.0, &mut |values, factor| {
                if first {
                    horizontal_unit =
                        optional_text(values[3]).zip(factor.is_finite().then_some(factor));
                    first = false;
                }
                Ok(())
            })?;
        }
        let prime_meridian_longitude_radians = if is_geographic {
            let meridian = PjObject::new(
                unsafe { proj_get_prime_meridian(self.context.0, horizontal.0) },
                self.context.0,
                "prime meridian",
                None,
            )?;
            let (mut longitude, mut factor) = (0.0, 0.0);
            let ok = unsafe {
                proj_prime_meridian_get_parameters(
                    self.context.0,
                    meridian.0,
                    &mut longitude,
                    &mut factor,
                    std::ptr::null_mut(),
                )
            };
            (ok != 0 && longitude.is_finite() && factor.is_finite()).then_some(longitude * factor)
        } else {
            None
        };
        let mut component_count = 0;
        if kind == COMPOUND {
            loop {
                let child = unsafe {
                    proj_crs_get_sub_crs(self.context.0, self.object.0, component_count as c_int)
                };
                if child.is_null() {
                    break;
                }
                drop(PjObject(child));
                component_count += 1;
            }
            if component_count == 0 {
                return Err(Error::Proj("compound CRS has no components".into()));
            }
        }
        Ok(CrsInfo {
            kind,
            name: optional_text(unsafe { proj_get_name(self.object.0) }),
            type_name: type_name(kind).into(),
            axis_info: self.axes(self.object.0)?,
            is_geographic,
            is_projected,
            horizontal_unit,
            prime_meridian_longitude_radians,
            component_count,
        })
    }

    pub(crate) fn prepared_info(
        &self,
        budget: &preparation::Preparation,
    ) -> Result<(CrsInfo, usize, usize)> {
        let mut count = 0usize;
        let mut text_bytes = type_name(unsafe { proj_get_type(self.object.0) }).len();
        let mut charge_text = |value: *const c_char| -> Result<()> {
            if !value.is_null() {
                // Lossy UTF-8 conversion can replace each invalid byte with
                // the three-byte replacement character.
                let bytes = unsafe { CStr::from_ptr(value) }.to_bytes().len();
                text_bytes = text_bytes
                    .checked_add(bytes.checked_mul(3).ok_or_else(preparation::exhausted)?)
                    .ok_or_else(preparation::exhausted)?;
            }
            Ok(())
        };
        charge_text(unsafe { proj_get_name(self.object.0) })?;
        self.visit_axes(self.object.0, &mut |values, _| {
            count = count.checked_add(1).ok_or_else(preparation::exhausted)?;
            for value in values {
                charge_text(value)?;
            }
            Ok(())
        })?;
        let horizontal = self.horizontal(self.object.0)?;
        if [GEOGRAPHIC_2D, GEOGRAPHIC_3D, PROJECTED]
            .contains(&unsafe { proj_get_type(horizontal.0) })
        {
            let mut first = true;
            self.visit_axes(horizontal.0, &mut |values, factor| {
                if first && factor.is_finite() {
                    charge_text(values[3])?;
                }
                first = false;
                Ok(())
            })?;
        }
        let bytes = count
            .checked_mul(std::mem::size_of::<AxisInfo>())
            .and_then(|n| n.checked_add(text_bytes))
            .and_then(|n| n.checked_add(std::mem::size_of::<CrsInfo>()))
            .ok_or_else(preparation::exhausted)?;
        budget.check(bytes)?;
        let info = self.info()?;
        budget.retain(bytes)?;
        Ok((info, bytes, count))
    }

    fn copy_object(&self, object: PjObject) -> Result<Self> {
        let context = Self::context()?;
        let copy = unsafe { proj_clone(context.0, object.0) };
        if copy.is_null() {
            return Err(Error::Proj("cannot copy CRS".into()));
        }
        Self::checked(context, copy)
    }

    /// Independent owned compound components, in declared order.
    pub fn components(&self) -> Result<Vec<Self>> {
        self.children(self.object.0)?
            .into_iter()
            .map(|child| self.copy_object(child))
            .collect()
    }

    /// Independent owned source/target of a bound CRS, absent for other kinds.
    pub fn bound_crs(&self, target: bool) -> Result<Option<Self>> {
        if unsafe { proj_get_type(self.object.0) } != BOUND {
            return Ok(None);
        }
        let object = PjObject::new(
            unsafe {
                if target {
                    proj_get_target_crs(self.context.0, self.object.0)
                } else {
                    proj_get_source_crs(self.context.0, self.object.0)
                }
            },
            self.context.0,
            "bound CRS component",
            None,
        )?;
        self.copy_object(object).map(Some)
    }

    /// Runtime PROJ and database metadata copied from this CRS's context.
    pub fn runtime(&self) -> Result<CrsRuntime> {
        require_database(self.context.0)?;
        let mut database_metadata = Map::new();
        for key in [
            "DATABASE.LAYOUT.VERSION.MAJOR",
            "DATABASE.LAYOUT.VERSION.MINOR",
            "EPSG.VERSION",
            "EPSG.DATE",
            "PROJ.VERSION",
            "PROJ_DATA.VERSION",
        ] {
            let name = cstring(key)?;
            database_metadata.insert(
                key.into(),
                optional_text(unsafe {
                    proj_context_get_database_metadata(self.context.0, name.as_ptr())
                })
                .map_or(Value::Null, Value::String),
            );
        }
        Ok(CrsRuntime {
            proj_version: ProjTransform::proj_version().into(),
            database_path: text(unsafe { proj_context_get_database_path(self.context.0) }),
            database_metadata,
        })
    }
}
