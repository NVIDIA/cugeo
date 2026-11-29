// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::pick::CrsBox;
use super::resources::ResourceDirectory;
use super::stages::parse_stages;
use super::{
    AreaOfInterest, AreaOfUse, Candidate, GridRequirement, InstantiatedCrs, Ordinate, StepIdentity,
};
use crate::proj::crs::preparation::Preparation;
use crate::proj::{classify_crs_definition, CrsDefinition, PjCoord};
use crate::{Error, Result};
use std::ffi::{c_char, c_double, c_int, c_void, CString};
use std::path::PathBuf;
use std::ptr;

#[link(name = "proj")]
unsafe extern "C" {
    fn proj_context_create() -> *mut c_void;
    fn proj_context_clone(ctx: *mut c_void) -> *mut c_void;
    fn proj_context_destroy(ctx: *mut c_void) -> *mut c_void;
    fn proj_context_set_enable_network(ctx: *mut c_void, enabled: c_int) -> c_int;
    fn proj_context_set_search_paths(ctx: *mut c_void, count: c_int, paths: *const *const c_char);
    fn proj_context_get_database_path(ctx: *mut c_void) -> *const c_char;
    fn proj_context_set_database_path(
        ctx: *mut c_void,
        path: *const c_char,
        auxiliary: *const *const c_char,
        options: *const *const c_char,
    ) -> c_int;
    fn proj_context_get_database_metadata(ctx: *mut c_void, key: *const c_char) -> *const c_char;
    fn proj_context_errno(ctx: *mut c_void) -> c_int;
    fn proj_context_errno_string(ctx: *mut c_void, err: c_int) -> *const c_char;
    fn proj_destroy(obj: *mut c_void) -> *mut c_void;
    fn proj_clone(ctx: *mut c_void, obj: *const c_void) -> *mut c_void;
    fn proj_log_level(ctx: *mut c_void, level: c_int) -> c_int;
    fn proj_create(ctx: *mut c_void, definition: *const c_char) -> *mut c_void;
    fn proj_create_crs_to_crs(
        ctx: *mut c_void,
        source: *const c_char,
        target: *const c_char,
        area: *mut c_void,
    ) -> *mut c_void;
    fn proj_get_source_crs(ctx: *mut c_void, obj: *const c_void) -> *mut c_void;
    fn proj_coordinate_metadata_get_epoch(ctx: *mut c_void, obj: *const c_void) -> c_double;
    fn proj_is_crs(obj: *const c_void) -> c_int;
    fn proj_is_equivalent_to_with_ctx(
        ctx: *mut c_void,
        obj: *const c_void,
        other: *const c_void,
        criterion: c_int,
    ) -> c_int;
    fn proj_get_name(obj: *const c_void) -> *const c_char;
    fn proj_get_celestial_body_name(ctx: *mut c_void, obj: *const c_void) -> *const c_char;
    fn proj_as_proj_string(
        ctx: *mut c_void,
        obj: *const c_void,
        string_type: c_int,
        options: *const *const c_char,
    ) -> *const c_char;
    fn proj_as_projjson(
        ctx: *mut c_void,
        obj: *const c_void,
        options: *const *const c_char,
    ) -> *const c_char;
    fn proj_get_type(obj: *const c_void) -> c_int;
    fn proj_normalize_for_visualization(ctx: *mut c_void, obj: *const c_void) -> *mut c_void;
    fn proj_crs_get_sub_crs(ctx: *mut c_void, crs: *const c_void, index: c_int) -> *mut c_void;
    fn proj_crs_get_coordinate_system(ctx: *mut c_void, crs: *const c_void) -> *mut c_void;
    fn proj_cs_get_axis_count(ctx: *mut c_void, cs: *const c_void) -> c_int;
    fn proj_cs_get_axis_info(
        ctx: *mut c_void,
        cs: *const c_void,
        index: c_int,
        name: *mut *const c_char,
        abbreviation: *mut *const c_char,
        direction: *mut *const c_char,
        unit_conversion_factor: *mut c_double,
        unit_name: *mut *const c_char,
        unit_authority: *mut *const c_char,
        unit_code: *mut *const c_char,
    ) -> c_int;
    fn proj_trans(obj: *mut c_void, direction: c_int, coord: PjCoord) -> PjCoord;
    fn proj_errno(obj: *const c_void) -> c_int;
    fn proj_errno_reset(obj: *const c_void) -> c_int;
    fn proj_is_deprecated(obj: *const c_void) -> c_int;
    fn proj_create_from_database(
        ctx: *mut c_void,
        authority: *const c_char,
        code: *const c_char,
        category: c_int,
        use_alternative_grid_names: c_int,
        options: *const *const c_char,
    ) -> *mut c_void;
    fn proj_get_id_auth_name(obj: *const c_void, index: c_int) -> *const c_char;
    fn proj_get_id_code(obj: *const c_void, index: c_int) -> *const c_char;
    fn proj_create_operation_factory_context(
        ctx: *mut c_void,
        authority: *const c_char,
    ) -> *mut c_void;
    fn proj_operation_factory_context_destroy(factory: *mut c_void);
    fn proj_operation_factory_context_set_spatial_criterion(
        ctx: *mut c_void,
        factory: *mut c_void,
        criterion: c_int,
    );
    fn proj_operation_factory_context_set_grid_availability_use(
        ctx: *mut c_void,
        factory: *mut c_void,
        use_: c_int,
    );
    fn proj_operation_factory_context_set_allow_ballpark_transformations(
        ctx: *mut c_void,
        factory: *mut c_void,
        allow: c_int,
    );
    fn proj_operation_factory_context_set_area_of_interest(
        ctx: *mut c_void,
        factory: *mut c_void,
        west: c_double,
        south: c_double,
        east: c_double,
        north: c_double,
    );
    fn proj_create_operations(
        ctx: *mut c_void,
        source: *const c_void,
        target: *const c_void,
        factory: *const c_void,
    ) -> *mut c_void;
    fn proj_list_get_count(list: *const c_void) -> c_int;
    fn proj_list_get(ctx: *mut c_void, list: *const c_void, index: c_int) -> *mut c_void;
    fn proj_list_destroy(list: *mut c_void);
    fn proj_coordoperation_is_instantiable(ctx: *mut c_void, operation: *const c_void) -> c_int;
    fn proj_coordoperation_has_ballpark_transformation(
        ctx: *mut c_void,
        operation: *const c_void,
    ) -> c_int;
    fn proj_coordoperation_get_accuracy(ctx: *mut c_void, operation: *const c_void) -> c_double;
    fn proj_get_area_of_use(
        ctx: *mut c_void,
        obj: *const c_void,
        west: *mut c_double,
        south: *mut c_double,
        east: *mut c_double,
        north: *mut c_double,
        name: *mut *const c_char,
    ) -> c_int;
    fn proj_coordoperation_get_grid_used_count(ctx: *mut c_void, operation: *const c_void)
        -> c_int;
    fn proj_coordoperation_get_grid_used(
        ctx: *mut c_void,
        operation: *const c_void,
        index: c_int,
        short_name: *mut *const c_char,
        full_name: *mut *const c_char,
        package_name: *mut *const c_char,
        url: *mut *const c_char,
        direct_download: *mut c_int,
        open_license: *mut c_int,
        available: *mut c_int,
    ) -> c_int;
    fn proj_coordoperation_get_method_info(
        ctx: *mut c_void,
        operation: *const c_void,
        method_name: *mut *const c_char,
        method_auth_name: *mut *const c_char,
        method_code: *mut *const c_char,
    ) -> c_int;
    fn proj_crs_get_geodetic_crs(ctx: *mut c_void, crs: *const c_void) -> *mut c_void;
    fn proj_crs_get_datum_forced(ctx: *mut c_void, crs: *const c_void) -> *mut c_void;
    fn proj_crs_demote_to_2D(
        ctx: *mut c_void,
        crs_2d_name: *const c_char,
        crs_3d: *const c_void,
    ) -> *mut c_void;
    fn proj_create_ellipsoidal_2D_cs(
        ctx: *mut c_void,
        kind: c_int,
        unit_name: *const c_char,
        unit_conversion_factor: c_double,
    ) -> *mut c_void;
    fn proj_get_ellipsoid(ctx: *mut c_void, obj: *const c_void) -> *mut c_void;
    fn proj_ellipsoid_get_parameters(
        ctx: *mut c_void,
        ellipsoid: *const c_void,
        semi_major_metre: *mut c_double,
        semi_minor_metre: *mut c_double,
        semi_minor_computed: *mut c_int,
        inverse_flattening: *mut c_double,
    ) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn proj_create_geographic_crs(
        ctx: *mut c_void,
        crs_name: *const c_char,
        datum_name: *const c_char,
        ellipsoid_name: *const c_char,
        semi_major_metre: c_double,
        inverse_flattening: c_double,
        prime_meridian_name: *const c_char,
        prime_meridian_offset: c_double,
        prime_meridian_units: *const c_char,
        prime_meridian_unit_conversion: c_double,
        ellipsoidal_cs: *mut c_void,
    ) -> *mut c_void;
    #[allow(clippy::too_many_arguments)]
    fn proj_trans_generic(
        operation: *mut c_void,
        direction: c_int,
        x: *mut c_double,
        x_stride: usize,
        x_count: usize,
        y: *mut c_double,
        y_stride: usize,
        y_count: usize,
        z: *mut c_double,
        z_stride: usize,
        z_count: usize,
        t: *mut c_double,
        t_stride: usize,
        t_count: usize,
    ) -> usize;
    fn proj_concatoperation_get_step_count(ctx: *mut c_void, operation: *const c_void) -> c_int;
    fn proj_concatoperation_get_step(
        ctx: *mut c_void,
        operation: *const c_void,
        index: c_int,
    ) -> *mut c_void;
}

const PJ_LOG_NONE: c_int = 0;
const PJ_FWD: c_int = 1;
const PJ_PROJ_5: c_int = 0;
const PJ_TYPE_CONCATENATED_OPERATION: c_int = 23;
const PJ_CATEGORY_COORDINATE_OPERATION: c_int = 4;
const PJ_COMP_EQUIVALENT: c_int = 1;
const PROJ_SPATIAL_CRITERION_PARTIAL_INTERSECTION: c_int = 1;
const PROJ_GRID_AVAILABILITY_IGNORED: c_int = 2;
const PROJ_GRID_AVAILABILITY_DISCARD_OPERATION_IF_MISSING_GRID: c_int = 1;
const PJ_TYPE_GEOCENTRIC_CRS: c_int = 10;
const PJ_TYPE_GEOGRAPHIC_2D_CRS: c_int = 12;
const PJ_TYPE_GEOGRAPHIC_3D_CRS: c_int = 13;
const PJ_TYPE_PROJECTED_CRS: c_int = 15;
const PJ_ELLPS2D_LONGITUDE_LATITUDE: c_int = 0;

/// How PROJ places a geographic box in a CRS: through the operation from a
/// longitude/latitude CRS on the CRS's ellipsoid, or, for a geocentric CRS,
/// as the box itself.
pub(super) enum Placement {
    Geocentric,
    Through(PjObject),
}

pub(super) struct PjObject(*mut c_void);

#[cfg(test)]
thread_local! {
    static PLACEMENT_FAULT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Makes `ResolutionContext::placement` on this thread fail as a PROJ fault,
/// which no valid CRS provokes, until dropped.
#[cfg(test)]
pub(super) struct PlacementFault(());

#[cfg(test)]
impl PlacementFault {
    pub(super) fn inject() -> Self {
        PLACEMENT_FAULT.set(true);
        Self(())
    }
}

#[cfg(test)]
impl Drop for PlacementFault {
    fn drop(&mut self) {
        PLACEMENT_FAULT.set(false);
    }
}

impl PjObject {
    fn new(
        value: *mut c_void,
        ctx: *mut c_void,
        what: impl std::fmt::Display,
        budget: &Preparation,
    ) -> Result<Self> {
        if value.is_null() {
            Err(failure(ctx, what, budget))
        } else {
            Ok(Self(value))
        }
    }

    fn is_crs(&self) -> bool {
        unsafe { proj_is_crs(self.0) != 0 }
    }
}

impl Drop for PjObject {
    fn drop(&mut self) {
        unsafe {
            proj_destroy(self.0);
        }
    }
}

/// The CRS PROJ reads from a requested definition, and the definition's
/// coordinate epoch in decimal years when it is coordinate metadata with one.
pub(super) struct RequestedCrs {
    pub(super) crs: PjObject,
    pub(super) epoch: Option<f64>,
}

/// A PROJ context whose grid search is confined to one resource directory.
pub(super) struct ResolutionContext {
    ctx: *mut c_void,
}

impl ResolutionContext {
    pub(super) fn coordinate_kind(&self, crs: &PjObject) -> super::rectangle::CoordinateKind {
        match unsafe { proj_get_type(crs.0) } {
            PJ_TYPE_GEOGRAPHIC_2D_CRS => super::rectangle::CoordinateKind::Geographic,
            PJ_TYPE_PROJECTED_CRS => super::rectangle::CoordinateKind::Projected,
            _ => super::rectangle::CoordinateKind::Other,
        }
    }
    pub(super) fn new(resources: Option<&ResourceDirectory>, budget: &Preparation) -> Result<Self> {
        let database = default_database_path(budget)?;
        let ctx = unsafe { proj_context_create() };
        if ctx.is_null() {
            return Err(budget.error(
                Error::Proj,
                format_args!("could not create resolution context"),
            ));
        }
        let context = Self { ctx };
        unsafe {
            proj_log_level(ctx, PJ_LOG_NONE);
            proj_context_set_enable_network(ctx, 0);
        }
        // PROJ restores its default search paths for an empty list. A path
        // below the database file cannot be a directory, so it finds no grid.
        let search = match resources {
            Some(directory) => budget.path(directory.path())?,
            None => {
                let bytes = database
                    .len()
                    .checked_add(1 + "no-resource-directory".len())
                    .ok_or_else(crate::proj::crs::preparation::exhausted)?;
                budget.retain(bytes)?;
                let mut path = PathBuf::with_capacity(bytes);
                path.push(&database);
                path.push("no-resource-directory");
                path
            }
        };
        let search = path_cstring(&search, budget)?;
        let paths = [search.as_ptr()];
        unsafe { proj_context_set_search_paths(ctx, 1, paths.as_ptr()) };
        let database = budget.c_string(database.as_bytes(), "PROJ database path")?;
        if unsafe {
            proj_context_set_database_path(ctx, database.as_ptr(), ptr::null(), ptr::null())
        } != 1
        {
            return Err(failure(ctx, "could not open the PROJ database", budget));
        }
        Ok(context)
    }

    /// The Transverse Mercator algorithm this context gives a `tmerc` or
    /// `utm` stage without an `algo` parameter.
    pub(super) fn default_transverse_mercator_algorithm(
        &self,
    ) -> Result<crate::proj::TransverseMercatorAlgorithm> {
        crate::proj::default_transverse_mercator_algorithm(self.ctx)
    }

    pub(super) fn metadata(&self, key: &str, budget: &Preparation) -> Result<String> {
        let key = budget.c_string(key, "metadata key")?;
        text(
            unsafe { proj_context_get_database_metadata(self.ctx, key.as_ptr()) },
            budget,
        )
    }

    /// Report whether a database operation is deprecated. A wrapped
    /// authority such as `DERIVED_FROM(EPSG)` or `INVERSE(EPSG)` refers to the
    /// database operation that it names.
    pub(super) fn operation_deprecated(
        &self,
        identifier: &str,
        budget: &Preparation,
    ) -> Result<bool> {
        let (mut authority, code) = identifier.rsplit_once(':').ok_or_else(|| {
            budget.error(
                Error::InvalidArgument,
                format_args!("{identifier} is not an authority code"),
            )
        })?;
        while let Some(inner) = authority
            .split_once('(')
            .and_then(|(_, rest)| rest.strip_suffix(')'))
        {
            authority = inner;
        }
        let owned_code = |value: &str| budget.c_string(value, "authority code");
        let (authority, code) = (owned_code(authority)?, owned_code(code)?);
        let operation = PjObject::new(
            unsafe {
                proj_create_from_database(
                    self.ctx,
                    authority.as_ptr(),
                    code.as_ptr(),
                    PJ_CATEGORY_COORDINATE_OPERATION,
                    0,
                    ptr::null(),
                )
            },
            self.ctx,
            format_args!("operation {identifier} is not in the PROJ database"),
            budget,
        )?;
        Ok(unsafe { proj_is_deprecated(operation.0) } != 0)
    }

    /// Create the CRS that `proj_create_crs_to_crs` reads from a definition:
    /// the CRS `proj_create` creates, the CRS of coordinate metadata with its
    /// coordinate epoch, or, for a definition only `proj_create_crs_to_crs`
    /// reads as a CRS, such as a PROJ string without `+type=crs`, the CRS of
    /// the identity operation PROJ creates for it. A definition PROJ refuses
    /// fails as `crate::proj::classify_crs_definition` decides.
    pub(super) fn create_crs(
        &self,
        definition: &str,
        budget: &Preparation,
    ) -> Result<RequestedCrs> {
        let value = budget.c_string(definition, "CRS definition")?;
        let read = |object: *mut c_void, what: &str| {
            PjObject::new(
                object,
                self.ctx,
                format_args!("{what} {definition}"),
                budget,
            )
        };
        let created = unsafe { proj_create(self.ctx, value.as_ptr()) };
        if !created.is_null() {
            let crs = PjObject(created);
            if crs.is_crs() {
                return Ok(RequestedCrs { crs, epoch: None });
            }
        }
        let (crs, epoch) = match classify_crs_definition(self.ctx, "requested", &value)? {
            CrsDefinition::Crs => (
                read(
                    unsafe { proj_create(self.ctx, value.as_ptr()) },
                    "could not create the CRS",
                )?,
                None,
            ),
            CrsDefinition::CoordinateMetadata => {
                let metadata = read(
                    unsafe { proj_create(self.ctx, value.as_ptr()) },
                    "could not create the coordinate metadata",
                )?;
                let epoch = unsafe { proj_coordinate_metadata_get_epoch(self.ctx, metadata.0) };
                (
                    read(
                        unsafe { proj_get_source_crs(self.ctx, metadata.0) },
                        "could not read the CRS of the coordinate metadata",
                    )?,
                    epoch.is_finite().then_some(epoch),
                )
            }
            CrsDefinition::CrsToCrsOnly => {
                let identity = read(
                    unsafe {
                        proj_create_crs_to_crs(
                            self.ctx,
                            value.as_ptr(),
                            value.as_ptr(),
                            ptr::null_mut(),
                        )
                    },
                    "could not pair with itself the CRS definition",
                )?;
                (
                    read(
                        unsafe { proj_get_source_crs(self.ctx, identity.0) },
                        "could not read the CRS of the identity operation for",
                    )?,
                    None,
                )
            }
        };
        if !crs.is_crs() {
            return Err(budget.error(
                Error::Proj,
                format_args!("PROJ read {definition} as an object that is not a CRS"),
            ));
        }
        Ok(RequestedCrs { crs, epoch })
    }

    /// The identity of a requested CRS: PROJ's PROJJSON export of the CRS and
    /// the definition's coordinate epoch.
    pub(super) fn instantiated(
        &self,
        requested: &RequestedCrs,
        budget: &Preparation,
    ) -> Result<InstantiatedCrs> {
        let exported = unsafe { proj_as_projjson(self.ctx, requested.crs.0, ptr::null()) };
        if exported.is_null() {
            return Err(failure(
                self.ctx,
                "could not export a CRS as PROJJSON",
                budget,
            ));
        }
        let exported = text(exported, budget)?;
        let (projjson, _) =
            crate::proj::crs::preparation::parse_json(&exported, "CRS request", budget).map_err(
                |error| match error {
                    Error::InvalidArgument(message) => budget.error(
                        Error::Proj,
                        format_args!("PROJ exported a CRS as malformed PROJJSON: {message}"),
                    ),
                    error => error,
                },
            )?;

        Ok(InstantiatedCrs {
            projjson,
            coordinate_epoch: requested.epoch,
        })
    }

    /// The CRS PROJ reads from a PROJJSON export, or `None` when PROJ reads
    /// no CRS from it.
    pub(super) fn crs_from_projjson(
        &self,
        projjson: &serde_json::Value,
        budget: &Preparation,
    ) -> Result<Option<PjObject>> {
        let serialized = budget.json_bytes(projjson)?;
        let value = budget.c_string(&serialized, "PROJJSON")?;
        let created = unsafe { proj_create(self.ctx, value.as_ptr()) };
        if created.is_null() {
            return Ok(None);
        }
        let crs = PjObject(created);
        Ok(crs.is_crs().then_some(crs))
    }

    /// Whether PROJ holds two CRSs equivalent under `PJ_COMP_EQUIVALENT`:
    /// definitions and axis order must agree; names of the CRS, identifiers,
    /// remarks and usages may differ.
    pub(super) fn equivalent_crs(&self, crs: &PjObject, other: &PjObject) -> bool {
        unsafe { proj_is_equivalent_to_with_ctx(self.ctx, crs.0, other.0, PJ_COMP_EQUIVALENT) == 1 }
    }

    /// Describe each ordinate of a CRS. A compound CRS lists the ordinates of
    /// its components in order.
    pub(super) fn ordinates(&self, crs: &PjObject, budget: &Preparation) -> Result<Vec<Ordinate>> {
        let mut components = Vec::new();
        for index in 0.. {
            let component = unsafe { proj_crs_get_sub_crs(self.ctx, crs.0, index) };
            if component.is_null() {
                break;
            }
            budget.push(&mut components, PjObject(component))?;
        }
        if components.is_empty() {
            return self.component_ordinates(crs, budget);
        }
        let mut ordinates = Vec::new();
        for component in &components {
            for ordinate in self.component_ordinates(component, budget)? {
                budget.push(&mut ordinates, ordinate)?;
            }
        }
        Ok(ordinates)
    }

    fn component_ordinates(&self, crs: &PjObject, budget: &Preparation) -> Result<Vec<Ordinate>> {
        let cs = PjObject::new(
            unsafe { proj_crs_get_coordinate_system(self.ctx, crs.0) },
            self.ctx,
            "could not read a CRS coordinate system",
            budget,
        )?;
        let count = unsafe { proj_cs_get_axis_count(self.ctx, cs.0) };
        budget.try_collect((0..count).map(|index| {
            let mut name = ptr::null();
            let mut abbreviation = ptr::null();
            let mut direction = ptr::null();
            let mut factor = 0.0;
            let mut unit_name = ptr::null();
            let mut unit_authority = ptr::null();
            let mut unit_code = ptr::null();
            if unsafe {
                proj_cs_get_axis_info(
                    self.ctx,
                    cs.0,
                    index,
                    &mut name,
                    &mut abbreviation,
                    &mut direction,
                    &mut factor,
                    &mut unit_name,
                    &mut unit_authority,
                    &mut unit_code,
                )
            } != 1
            {
                return Err(failure(self.ctx, "could not read a CRS axis", budget));
            }
            Ok(Ordinate {
                name: text(name, budget)?,
                abbreviation: text(abbreviation, budget)?,
                direction: text(direction, budget)?,
                unit: text(unit_name, budget)?,
                unit_to_si: factor,
            })
        }))
    }

    /// Create an executable operation from a PROJ pipeline definition.
    pub(super) fn create_operation(
        &self,
        definition: &str,
        budget: &Preparation,
    ) -> Result<PjObject> {
        let value = budget.c_string(definition, "operation definition")?;
        PjObject::new(
            unsafe { proj_create(self.ctx, value.as_ptr()) },
            self.ctx,
            "could not create the resolved operation",
            budget,
        )
    }

    /// A copy of this context, with the same database, search paths, and
    /// settings, for use on another thread.
    pub(super) fn clone_for_worker(&self, budget: &Preparation) -> Result<Self> {
        let ctx = unsafe { proj_context_clone(self.ctx) };
        if ctx.is_null() {
            return Err(budget.error(
                Error::Proj,
                format_args!("could not copy the resolution context"),
            ));
        }
        Ok(Self { ctx })
    }

    /// `operation`, recreated in this context.
    pub(super) fn clone_operation(
        &self,
        operation: &PjObject,
        budget: &Preparation,
    ) -> Result<PjObject> {
        PjObject::new(
            unsafe { proj_clone(self.ctx, operation.0) },
            self.ctx,
            "could not copy the resolved operation",
            budget,
        )
    }

    /// Transform one coordinate in `direction`. The error is PROJ's error code.
    pub(super) fn transform(
        &self,
        operation: &PjObject,
        direction: crate::Direction,
        coordinate: [f64; 4],
    ) -> std::result::Result<[f64; 4], c_int> {
        unsafe {
            proj_errno_reset(operation.0);
            let direction = match direction {
                crate::Direction::Forward => PJ_FWD,
                crate::Direction::Inverse => -PJ_FWD,
                crate::Direction::Composition => unreachable!(),
            };
            let output = proj_trans(operation.0, direction, PjCoord { v: coordinate }).v;
            match proj_errno(operation.0) {
                0 => Ok(output),
                code => Err(code),
            }
        }
    }

    /// Enumerate candidates in PROJ's ranking with pyproj `TransformerGroup` settings.
    pub(super) fn candidates(
        &self,
        source: &PjObject,
        target: &PjObject,
        area: Option<AreaOfInterest>,
        budget: &Preparation,
    ) -> Result<Vec<Candidate>> {
        let factory = unsafe { proj_create_operation_factory_context(self.ctx, ptr::null()) };
        if factory.is_null() {
            return Err(failure(
                self.ctx,
                "could not create operation factory",
                budget,
            ));
        }
        unsafe {
            proj_operation_factory_context_set_spatial_criterion(
                self.ctx,
                factory,
                PROJ_SPATIAL_CRITERION_PARTIAL_INTERSECTION,
            );
            proj_operation_factory_context_set_grid_availability_use(
                self.ctx,
                factory,
                PROJ_GRID_AVAILABILITY_IGNORED,
            );
            proj_operation_factory_context_set_allow_ballpark_transformations(self.ctx, factory, 1);
            if let Some(area) = area {
                proj_operation_factory_context_set_area_of_interest(
                    self.ctx, factory, area.west, area.south, area.east, area.north,
                );
            }
        }
        let list = unsafe { proj_create_operations(self.ctx, source.0, target.0, factory) };
        unsafe { proj_operation_factory_context_destroy(factory) };
        if list.is_null() {
            let error = context_error(self.ctx, budget)?;
            let source_body = text(
                unsafe { proj_get_celestial_body_name(self.ctx, source.0) },
                budget,
            )?;
            let target_body = text(
                unsafe { proj_get_celestial_body_name(self.ctx, target.0) },
                budget,
            )?;
            if incompatible_celestial_bodies(
                std::env::var_os("PROJ_IGNORE_CELESTIAL_BODY").as_deref(),
                &source_body,
                &target_body,
            ) {
                return Err(budget.error(Error::Unsupported, format_args!(
                    "missing capability: operation between celestial bodies {source_body:?} and {target_body:?} under PROJ's celestial-body policy"
                )));
            }
            return Err(budget.error(
                Error::Proj,
                format_args!("PROJ could not enumerate operations: {error}"),
            ));
        }
        let count = unsafe { proj_list_get_count(list) };
        let result = budget.try_collect((0..count).map(|index| {
            let operation = PjObject::new(
                unsafe { proj_list_get(self.ctx, list, index) },
                self.ctx,
                "could not read operation candidate",
                budget,
            )?;
            self.candidate(index as usize, &operation, budget)
        }));
        unsafe { proj_list_destroy(list) };
        result
    }

    /// The placement `proj_create_crs_to_crs` uses for a CRS
    /// (`create_operation_to_geog_crs` in PROJ 9.4.0): a longitude/latitude
    /// CRS on the datum's ellipsoid with a Greenwich prime meridian, and its
    /// first operation to the CRS demoted to two dimensions that needs no
    /// grid, or its first operation. `None` is a CRS without a geodetic CRS,
    /// such as a vertical CRS.
    pub(super) fn placement(
        &self,
        crs: &PjObject,
        budget: &Preparation,
    ) -> Result<Option<Placement>> {
        #[cfg(test)]
        if PLACEMENT_FAULT.get() {
            return Err(budget.error(Error::Proj, format_args!("injected placement fault")));
        }
        let failed = |what: &str| failure(self.ctx, what, budget);
        let geodetic = unsafe { proj_crs_get_geodetic_crs(self.ctx, crs.0) };
        if geodetic.is_null() {
            return Ok(None);
        }
        let geodetic = PjObject(geodetic);
        let kind = unsafe { proj_get_type(crs.0) };
        if kind == PJ_TYPE_GEOCENTRIC_CRS {
            return Ok(Some(Placement::Geocentric));
        }
        let geodetic_kind = unsafe { proj_get_type(geodetic.0) };
        if ![
            PJ_TYPE_GEOCENTRIC_CRS,
            PJ_TYPE_GEOGRAPHIC_2D_CRS,
            PJ_TYPE_GEOGRAPHIC_3D_CRS,
        ]
        .contains(&geodetic_kind)
        {
            return Err(failed("the geodetic CRS of the CRS is not geographic"));
        }
        let datum = PjObject::new(
            unsafe { proj_crs_get_datum_forced(self.ctx, geodetic.0) },
            self.ctx,
            "PROJ finds no datum for the CRS",
            budget,
        )?;
        let ellipsoid = PjObject::new(
            unsafe { proj_get_ellipsoid(self.ctx, datum.0) },
            self.ctx,
            "PROJ finds no ellipsoid for the CRS",
            budget,
        )?;
        let (mut semi_major, mut inverse_flattening) = (0.0, 0.0);
        unsafe {
            proj_ellipsoid_get_parameters(
                self.ctx,
                ellipsoid.0,
                &mut semi_major,
                ptr::null_mut(),
                ptr::null_mut(),
                &mut inverse_flattening,
            )
        };
        let cs = unsafe {
            proj_create_ellipsoidal_2D_cs(self.ctx, PJ_ELLPS2D_LONGITUDE_LATITUDE, ptr::null(), 0.0)
        };
        let cs = PjObject::new(
            cs,
            self.ctx,
            "PROJ could not create a coordinate system",
            budget,
        )?;
        let geographic = PjObject::new(
            unsafe {
                proj_create_geographic_crs(
                    self.ctx,
                    c"unnamed crs".as_ptr(),
                    c"unnamed datum".as_ptr(),
                    proj_get_name(ellipsoid.0),
                    semi_major,
                    inverse_flattening,
                    c"Reference prime meridian".as_ptr(),
                    0.0,
                    ptr::null(),
                    0.0,
                    cs.0,
                )
            },
            self.ctx,
            "PROJ could not create a geographic CRS",
            budget,
        )?;
        let demoted = PjObject::new(
            unsafe { proj_crs_demote_to_2D(self.ctx, ptr::null(), crs.0) },
            self.ctx,
            "PROJ could not demote the CRS to two dimensions",
            budget,
        )?;
        let factory = unsafe { proj_create_operation_factory_context(self.ctx, ptr::null()) };
        if factory.is_null() {
            return Err(failed("could not create operation factory"));
        }
        unsafe {
            proj_operation_factory_context_set_spatial_criterion(
                self.ctx,
                factory,
                PROJ_SPATIAL_CRITERION_PARTIAL_INTERSECTION,
            );
            proj_operation_factory_context_set_grid_availability_use(
                self.ctx,
                factory,
                PROJ_GRID_AVAILABILITY_DISCARD_OPERATION_IF_MISSING_GRID,
            );
        }
        let list = unsafe { proj_create_operations(self.ctx, geographic.0, demoted.0, factory) };
        unsafe { proj_operation_factory_context_destroy(factory) };
        if list.is_null() {
            return Err(failed("PROJ finds no operation into the CRS"));
        }
        let count = unsafe { proj_list_get_count(list) };
        let mut chosen = None;
        for index in 0..count {
            let operation = unsafe { proj_list_get(self.ctx, list, index) };
            if operation.is_null() {
                continue;
            }
            let operation = PjObject(operation);
            let gridless =
                unsafe { proj_coordoperation_get_grid_used_count(self.ctx, operation.0) } == 0;
            if gridless {
                chosen = Some(operation);
                break;
            }
            if chosen.is_none() {
                chosen = Some(operation);
            }
        }
        unsafe { proj_list_destroy(list) };
        chosen
            .map(|operation| Some(Placement::Through(operation)))
            .ok_or_else(|| failed("PROJ finds no operation into the CRS"))
    }

    /// A geographic box `[west, south, east, north]` in degrees placed in a
    /// CRS as PROJ's `reproject_bbox` places it: the whole world is
    /// unbounded; otherwise the bounding box of the transformed points, 21
    /// along each edge, that do not fail. A box whose every point fails has
    /// `min_x > max_x`.
    pub(super) fn place(
        &self,
        placement: &Placement,
        [west, south, east, north]: [f64; 4],
    ) -> CrsBox {
        let operation = match placement {
            Placement::Geocentric => {
                return CrsBox {
                    min_x: west,
                    min_y: south,
                    max_x: east,
                    max_y: north,
                }
            }
            Placement::Through(operation) => operation,
        };
        if west == -180.0 && east == 180.0 && south == -90.0 && north == 90.0 {
            return CrsBox::UNBOUNDED;
        }
        const STEPS: usize = 20;
        const SIDE: usize = STEPS + 1;
        let mut x = [0.0; SIDE * 4];
        let mut y = [0.0; SIDE * 4];
        let step_lon = (east - west) / STEPS as f64;
        let step_lat = (north - south) / STEPS as f64;
        for j in 0..=STEPS {
            x[j] = west + j as f64 * step_lon;
            y[j] = south;
            x[SIDE + j] = x[j];
            y[SIDE + j] = north;
            x[SIDE * 2 + j] = west;
            y[SIDE * 2 + j] = south + j as f64 * step_lat;
            x[SIDE * 3 + j] = east;
            y[SIDE * 3 + j] = y[SIDE * 2 + j];
        }
        let stride = std::mem::size_of::<f64>();
        unsafe {
            proj_trans_generic(
                operation.0,
                PJ_FWD,
                x.as_mut_ptr(),
                stride,
                x.len(),
                y.as_mut_ptr(),
                stride,
                y.len(),
                ptr::null_mut(),
                0,
                0,
                ptr::null_mut(),
                0,
                0,
            )
        };
        let mut bounds = CrsBox {
            min_x: f64::MAX,
            min_y: f64::MAX,
            max_x: -f64::MAX,
            max_y: -f64::MAX,
        };
        for (x, y) in x.iter().zip(&y) {
            if *x != f64::INFINITY && *y != f64::INFINITY {
                bounds.min_x = bounds.min_x.min(*x);
                bounds.min_y = bounds.min_y.min(*y);
                bounds.max_x = bounds.max_x.max(*x);
                bounds.max_y = bounds.max_y.max(*y);
            }
        }
        bounds
    }

    /// The axis of a CRS that PROJ treats as longitude in degrees when it
    /// normalizes a point's longitude: the first axis when it points east,
    /// otherwise the second when it points east, of a geographic CRS whose
    /// unit is the degree.
    pub(super) fn longitude_axis(
        &self,
        crs: &PjObject,
        budget: &Preparation,
    ) -> Result<Option<usize>> {
        let kind = unsafe { proj_get_type(crs.0) };
        if kind != PJ_TYPE_GEOGRAPHIC_2D_CRS && kind != PJ_TYPE_GEOGRAPHIC_3D_CRS {
            return Ok(None);
        }
        let ordinates = self.component_ordinates(crs, budget)?;
        let degree = |ordinate: &Ordinate| {
            (ordinate.unit_to_si - std::f64::consts::PI / 180.0).abs() < 1e-14
        };
        let east = |ordinate: &Ordinate| ordinate.direction.eq_ignore_ascii_case("east");
        Ok(match ordinates.as_slice() {
            [first, ..] if east(first) => degree(first).then_some(0),
            [_, second, ..] if east(second) => degree(second).then_some(1),
            _ => None,
        })
    }

    /// The CRS with the axis order PROJ uses for visualization, and whether
    /// that order swaps the first two axes of `crs`.
    pub(super) fn for_visualization(
        &self,
        crs: &PjObject,
        budget: &Preparation,
    ) -> Result<(PjObject, bool)> {
        let normalized = PjObject::new(
            unsafe { proj_normalize_for_visualization(self.ctx, crs.0) },
            self.ctx,
            "PROJ could not normalize the CRS for visualization",
            budget,
        )?;
        let axes = |crs: &PjObject| -> Result<Vec<(String, String)>> {
            budget.collect(
                self.ordinates(crs, budget)?
                    .into_iter()
                    .map(|ordinate| (ordinate.name, ordinate.direction)),
            )
        };
        let swaps = axes(crs)?.first() != axes(&normalized)?.first();
        Ok((normalized, swaps))
    }

    fn candidate(
        &self,
        rank: usize,
        operation: &PjObject,
        budget: &Preparation,
    ) -> Result<Candidate> {
        let accuracy = unsafe { proj_coordoperation_get_accuracy(self.ctx, operation.0) };
        let definition = text(
            unsafe { proj_as_proj_string(self.ctx, operation.0, PJ_PROJ_5, ptr::null()) },
            budget,
        )?;
        let normalized = unsafe { proj_normalize_for_visualization(self.ctx, operation.0) };
        let always_xy_definition = if normalized.is_null() {
            String::new()
        } else {
            let normalized = PjObject(normalized);
            text(
                unsafe { proj_as_proj_string(self.ctx, normalized.0, PJ_PROJ_5, ptr::null()) },
                budget,
            )?
        };
        Ok(Candidate {
            rank,
            name: text(unsafe { proj_get_name(operation.0) }, budget)?,
            identifier: authority_code(
                text(unsafe { proj_get_id_auth_name(operation.0, 0) }, budget)?,
                text(unsafe { proj_get_id_code(operation.0, 0) }, budget)?,
                budget,
            )?,
            stages: parse_stages(&definition, budget)?,
            definition,
            always_xy_definition,
            accuracy_metres: (accuracy >= 0.0).then_some(accuracy),
            area_of_use: self.area_of_use(operation, budget)?,
            ballpark: unsafe {
                proj_coordoperation_has_ballpark_transformation(self.ctx, operation.0)
            } != 0,
            instantiable: unsafe { proj_coordoperation_is_instantiable(self.ctx, operation.0) }
                == 1,
            grids: self.grids(operation, budget)?,
            steps: self.steps(operation, budget)?,
            pieces: Vec::new(),
        })
    }

    fn area_of_use(&self, operation: &PjObject, budget: &Preparation) -> Result<Option<AreaOfUse>> {
        let (mut west, mut south, mut east, mut north) = (0.0, 0.0, 0.0, 0.0);
        let mut name = ptr::null();
        let found = unsafe {
            proj_get_area_of_use(
                self.ctx,
                operation.0,
                &mut west,
                &mut south,
                &mut east,
                &mut north,
                &mut name,
            )
        };
        (found != 0)
            .then(|| {
                Ok(AreaOfUse {
                    name: text(name, budget)?,
                    west,
                    south,
                    east,
                    north,
                })
            })
            .transpose()
    }

    fn grids(&self, operation: &PjObject, budget: &Preparation) -> Result<Vec<GridRequirement>> {
        let count = unsafe { proj_coordoperation_get_grid_used_count(self.ctx, operation.0) };
        budget.try_collect((0..count).map(|index| {
            let mut short_name = ptr::null();
            let mut full_name = ptr::null();
            let mut package_name = ptr::null();
            let mut url = ptr::null();
            let mut direct_download = 0;
            let mut open_license = 0;
            let mut available = 0;
            let ok = unsafe {
                proj_coordoperation_get_grid_used(
                    self.ctx,
                    operation.0,
                    index,
                    &mut short_name,
                    &mut full_name,
                    &mut package_name,
                    &mut url,
                    &mut direct_download,
                    &mut open_license,
                    &mut available,
                )
            };
            if ok != 1 {
                return Err(failure(
                    self.ctx,
                    "could not inspect grid requirement",
                    budget,
                ));
            }
            let path = text(full_name, budget)?;
            Ok(GridRequirement {
                name: text(short_name, budget)?,
                available: available != 0,
                path: (!path.is_empty()).then(|| PathBuf::from(path)),
            })
        }))
    }

    fn steps(&self, operation: &PjObject, budget: &Preparation) -> Result<Vec<StepIdentity>> {
        if unsafe { proj_get_type(operation.0) } != PJ_TYPE_CONCATENATED_OPERATION {
            return budget.collect([self.step(operation, budget)?]);
        }
        let count = unsafe { proj_concatoperation_get_step_count(self.ctx, operation.0) };
        if count < 0 {
            return Err(failure(
                self.ctx,
                "could not inspect concatenated operation",
                budget,
            ));
        }
        budget.try_collect((0..count).map(|index| {
            let step = PjObject::new(
                unsafe { proj_concatoperation_get_step(self.ctx, operation.0, index) },
                self.ctx,
                "could not inspect concatenated operation step",
                budget,
            )?;
            self.step(&step, budget)
        }))
    }

    fn step(&self, operation: &PjObject, budget: &Preparation) -> Result<StepIdentity> {
        let mut method_name = ptr::null();
        let mut method_authority = ptr::null();
        let mut method_code = ptr::null();
        let has_method = unsafe {
            proj_coordoperation_get_method_info(
                self.ctx,
                operation.0,
                &mut method_name,
                &mut method_authority,
                &mut method_code,
            )
        } == 1;
        Ok(StepIdentity {
            name: text(unsafe { proj_get_name(operation.0) }, budget)?,
            operation: authority_code(
                text(unsafe { proj_get_id_auth_name(operation.0, 0) }, budget)?,
                text(unsafe { proj_get_id_code(operation.0, 0) }, budget)?,
                budget,
            )?,
            method: if has_method {
                authority_code(
                    text(method_authority, budget)?,
                    text(method_code, budget)?,
                    budget,
                )?
            } else {
                None
            },
            method_name: if has_method {
                text(method_name, budget)?
            } else {
                String::new()
            },
        })
    }
}

impl Drop for ResolutionContext {
    fn drop(&mut self) {
        unsafe {
            proj_context_destroy(self.ctx);
        }
    }
}

fn authority_code(authority: String, code: String, budget: &Preparation) -> Result<Option<String>> {
    if authority.is_empty() || code.is_empty() {
        Ok(None)
    } else {
        budget.format(format_args!("{authority}:{code}")).map(Some)
    }
}

fn default_database_path(budget: &Preparation) -> Result<String> {
    let ctx = unsafe { proj_context_create() };
    if ctx.is_null() {
        return Err(budget.error(Error::Proj, format_args!("could not create PROJ context")));
    }
    let path = text(unsafe { proj_context_get_database_path(ctx) }, budget);
    unsafe { proj_context_destroy(ctx) };
    let path = path?;
    if path.is_empty() {
        return Err(budget.error(Error::Proj, format_args!("PROJ database is not available")));
    }
    Ok(path)
}

fn path_cstring(path: &std::path::Path, budget: &Preparation) -> Result<CString> {
    budget.c_string(
        path.as_os_str().as_encoded_bytes(),
        "resource directory path",
    )
}

fn text(value: *const c_char, budget: &Preparation) -> Result<String> {
    unsafe { budget.c_text(value) }
}

fn context_error(ctx: *mut c_void, budget: &Preparation) -> Result<String> {
    let code = unsafe { proj_context_errno(ctx) };
    let message = text(unsafe { proj_context_errno_string(ctx, code) }, budget)?;
    if message.is_empty() {
        budget.format(format_args!("error {code}"))
    } else {
        Ok(message)
    }
}

fn failure(ctx: *mut c_void, what: impl std::fmt::Display, budget: &Preparation) -> Error {
    match context_error(ctx, budget) {
        Ok(message) => budget.error(Error::Proj, format_args!("{what}: {message}")),
        Err(error) => error,
    }
}

fn incompatible_celestial_bodies(
    policy: Option<&std::ffi::OsStr>,
    source_body: &str,
    target_body: &str,
) -> bool {
    let enforced = policy.is_none_or(|value| {
        ["NO", "FALSE", "OFF"].iter().any(|disabled| {
            value
                .as_encoded_bytes()
                .eq_ignore_ascii_case(disabled.as_bytes())
        })
    });
    let named = |body: &str| !body.is_empty() && body != "Non-Earth body";
    enforced && named(source_body) && named(target_body) && source_body != target_body
}

#[cfg(test)]
mod tests {
    use super::incompatible_celestial_bodies;
    use std::ffi::OsStr;

    #[test]
    fn celestial_body_refusal_requires_enforced_policy_and_distinct_named_bodies() {
        let policies = [
            (None, true),
            (Some("NO"), true),
            (Some("no"), true),
            (Some("nO"), true),
            (Some("FALSE"), true),
            (Some("false"), true),
            (Some("FaLsE"), true),
            (Some("OFF"), true),
            (Some("off"), true),
            (Some("OfF"), true),
            (Some(""), false),
            (Some("YES"), false),
            (Some("0"), false),
            (Some("ON"), false),
            (Some("unknown"), false),
        ];
        let bodies = [
            ("Earth", "Sun", true),
            ("Sun", "Earth", true),
            ("Earth", "Earth", false),
            ("Sun", "Sun", false),
            ("", "Earth", false),
            ("Earth", "", false),
            ("", "", false),
            ("Non-Earth body", "Earth", false),
            ("Earth", "Non-Earth body", false),
            ("Non-Earth body", "Non-Earth body", false),
        ];
        for (policy, enforced) in policies {
            for (source, target, distinct_named) in bodies {
                assert_eq!(
                    incompatible_celestial_bodies(policy.map(OsStr::new), source, target),
                    enforced && distinct_named,
                    "policy={policy:?}, source={source:?}, target={target:?}"
                );
            }
        }
    }
}
