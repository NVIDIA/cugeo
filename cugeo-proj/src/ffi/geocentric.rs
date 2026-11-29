// SPDX-FileCopyrightText: Copyright (c) 2016, Thomas Knudsen / SDFE
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 AND MIT
// The polar height branch, the equatorial normalization and the captured
// height offset follow the geodetic routine of PROJ's cart.cpp; see
// THIRD_PARTY_NOTICES.md.

#[cfg(feature = "cuda")]
use super::common::selection_error_code;
#[cfg(feature = "cuda")]
use super::common::Code;
use super::common::{abi, call, cuda_passthrough, write_string, CError};
use super::descriptors::{
    bitmap_span, byte_span, spans_overlap, validate_bitmap_address, CBitmap, CBuffer, CStatus,
};
use crate::buffer::{may_overlap, same_layout, validate, validate_bitmap, Buffer, BufferMut};
#[cfg(feature = "cuda")]
use crate::cuda as gpu;
use crate::geocentric::wgs84_ellipsoid;
use crate::lowering::{
    geocentric_runtime_profile, projected_input_in_domain, recovered_geographic_in_domain,
};
use crate::plan::RowStatus;
use crate::proj::{
    explain_exact_geocentric_selection, validate_exact_geocentric_selection, ProjTransform,
};
use crate::{Error, Result};
use sha2::{Digest, Sha256};
use std::cell::RefCell;
#[cfg(feature = "cuda")]
use std::ffi::CStr;
use std::ffi::{c_char, c_void};

#[cfg(feature = "cuda")]
unsafe extern "C" {
    fn cugeo_proj_geocentric_prepare_cuda_impl(
        plan: *const c_void,
        projection_plan: *const crate::operation::CudaPlanWire,
        polar_semi_minor_metres: f64,
        polar_height_offset_metres: f64,
        normalization: GeocentricNormalization,
        context: usize,
        resource: *mut c_void,
        out: *mut *mut c_void,
        error: *mut CError,
    ) -> u32;
    fn cugeo_proj_geocentric_prepared_release_v1_impl(prepared: *mut c_void);
    fn cugeo_proj_geocentric_prepared_copy_v1_impl(
        prepared: *const c_void,
        plan: *mut GeocentricPlanV1,
        context: *mut usize,
        error: *mut CError,
    ) -> u32;
    fn cugeo_proj_geocentric_workspace_create_for_count_v1_impl(
        prepared: *const c_void,
        maximum_rows: usize,
        out: *mut *mut c_void,
        error: *mut CError,
    ) -> u32;
    fn cugeo_proj_geocentric_workspace_release_v1_impl(workspace: *mut c_void);
    fn cugeo_proj_geocentric_enqueue_v1_impl(
        prepared: *const c_void,
        workspace: *mut c_void,
        io: *const c_void,
        stream: usize,
        execution: *mut *mut c_void,
        error: *mut CError,
    ) -> u32;
    fn cugeo_proj_geocentric_execution_query_v1_impl(
        execution: *mut c_void,
        complete: *mut i32,
        error: *mut CError,
    ) -> u32;
    fn cugeo_proj_geocentric_execution_wait_v1_impl(
        execution: *mut c_void,
        error: *mut CError,
    ) -> u32;
    fn cugeo_proj_geocentric_execution_release_v1_impl(execution: *mut c_void);
}

/// Prepare immutable CUDA state in `context`, allocating from `resource`.
/// With CUDA enabled and valid output and error descriptors, `*out` is null
/// on failure. Missing arithmetic capability is `UNSUPPORTED`; linked PROJ
/// faults remain `PROJ_ERROR`. Preparation may allocate; enqueue uses the
/// caller stream.
#[no_mangle]
pub unsafe extern "C" fn cugeo_proj_geocentric_prepare_cuda(
    plan: *const c_void,
    context: usize,
    resource: *mut c_void,
    out: *mut *mut c_void,
    error: *mut CError,
) -> u32 {
    #[cfg(feature = "cuda")]
    {
        if !error.is_null() && (*error).abi_size as usize != std::mem::size_of::<CError>() {
            return Code::Invalid as u32;
        }
        if out.is_null() {
            return selection_error_code(
                error,
                &Error::InvalidArgument("geocentric prepared output is null".into()),
            );
        }
        *out = std::ptr::null_mut();
        let projection = match (plan as *const GeocentricPlanV1).as_ref() {
            Some(plan) if plan.is_exact() => {
                match crate::lowering::geocentric_projection_stage(plan.profile) {
                    Ok(projection) => projection,
                    Err(value) => return selection_error_code(error, &value),
                }
            }
            _ => None,
        };
        let projection = projection
            .as_ref()
            .map_or(std::ptr::null(), std::ptr::from_ref);
        let inverse = (plan as *const GeocentricPlanV1)
            .as_ref()
            .is_some_and(|plan| plan.is_exact() && plan.direction == 1);
        let (polar, normalization) = if inverse && context != 0 {
            match geocentric_polar_height().and_then(|polar| {
                geocentric_normalization().map(|normalization| (polar, normalization))
            }) {
                Ok(arithmetic) => arithmetic,
                Err(value) => return selection_error_code(error, &value),
            }
        } else {
            (
                GeocentricPolarHeight {
                    semi_minor_metres: 0.0,
                    height_offset_metres: 0.0,
                },
                GeocentricNormalization::DirectDivision,
            )
        };
        cugeo_proj_geocentric_prepare_cuda_impl(
            plan,
            projection,
            polar.semi_minor_metres,
            polar.height_offset_metres,
            normalization,
            context,
            resource,
            out,
            error,
        )
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (plan, context, resource, out);
        super::common::cuda_only(error)
    }
}
cuda_passthrough!(cugeo_proj_geocentric_workspace_create_for_count_v1, cugeo_proj_geocentric_workspace_create_for_count_v1_impl, error,
    (prepared: *const c_void, maximum_rows: usize, out: *mut *mut c_void, error: *mut CError));
cuda_passthrough!(cugeo_proj_geocentric_enqueue_v1, cugeo_proj_geocentric_enqueue_v1_impl, error,
    (prepared: *const c_void, workspace: *mut c_void, io: *const c_void, stream: usize, execution: *mut *mut c_void, error: *mut CError));
cuda_passthrough!(cugeo_proj_geocentric_execution_query_v1, cugeo_proj_geocentric_execution_query_v1_impl, error,
    (execution: *mut c_void, complete: *mut i32, error: *mut CError));
cuda_passthrough!(cugeo_proj_geocentric_execution_wait_v1, cugeo_proj_geocentric_execution_wait_v1_impl, error,
    (execution: *mut c_void, error: *mut CError));

#[no_mangle]
pub unsafe extern "C" fn cugeo_proj_geocentric_prepared_release_v1(prepared: *mut c_void) {
    #[cfg(feature = "cuda")]
    cugeo_proj_geocentric_prepared_release_v1_impl(prepared);
    #[cfg(not(feature = "cuda"))]
    let _ = prepared;
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_proj_geocentric_workspace_release_v1(workspace: *mut c_void) {
    #[cfg(feature = "cuda")]
    cugeo_proj_geocentric_workspace_release_v1_impl(workspace);
    #[cfg(not(feature = "cuda"))]
    let _ = workspace;
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_proj_geocentric_execution_release_v1(execution: *mut c_void) {
    #[cfg(feature = "cuda")]
    cugeo_proj_geocentric_execution_release_v1_impl(execution);
    #[cfg(not(feature = "cuda"))]
    let _ = execution;
}

#[repr(C)]
pub struct GeocentricPlanOptionsV1 {
    pub(super) abi_size: u32,
    pub(super) profile: u32,
    pub(super) direction: u32,
    pub(super) dimensions: u32,
    pub(super) always_xy: u32,
    pub(super) allow_ballpark: u32,
    pub(super) allow_network: u32,
    pub(super) reserved: u32,
}

impl GeocentricPlanOptionsV1 {
    fn is_exact_request(&self) -> bool {
        self.abi_size as usize == std::mem::size_of::<Self>()
            && matches!(
                (self.profile, self.direction, self.dimensions),
                (1, 0 | 1, 3) | (2..=4, 0, 2)
            )
            && self.always_xy == 1
            && self.allow_ballpark == 0
            && self.allow_network == 0
            && self.reserved == 0
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GeocentricPlanV1 {
    argument_layout_version: u32,
    profile: u32,
    direction: u32,
    dimensions: u32,
    source_epsg: u32,
    target_epsg: u32,
    method_code: u32,
    always_xy: u32,
    semi_major_metres: f64,
    eccentricity_squared: f64,
    height_min_metres: f64,
    height_max_metres: f64,
    ecef_component_xy_max_metres: f64,
    ecef_component_z_max_metres: f64,
    ecef_radius_min_metres: f64,
    ecef_radius_max_metres: f64,
}

impl GeocentricPlanV1 {
    pub(super) fn exact(profile: u32, direction: u32) -> Self {
        Self {
            argument_layout_version: 1,
            profile,
            direction,
            dimensions: if profile == 1 { 3 } else { 2 },
            source_epsg: match (profile, direction) {
                (2, _) => 4326,
                (3, _) => 3857,
                (4, _) => 32631,
                (_, 0) => 4979,
                _ => 4978,
            },
            target_epsg: if direction == 0 { 4978 } else { 4979 },
            method_code: 9602,
            always_xy: 1,
            semi_major_metres: wgs84_ellipsoid().0,
            eccentricity_squared: wgs84_ellipsoid().1,
            height_min_metres: -200000.0,
            height_max_metres: 200000.0,
            ecef_component_xy_max_metres: 6578137.0,
            ecef_component_z_max_metres: 6556752.314245179,
            ecef_radius_min_metres: 6156752.314245179,
            ecef_radius_max_metres: 6578137.0,
        }
    }

    fn is_exact(&self) -> bool {
        matches!((self.profile, self.direction), (1, 0 | 1) | (2..=4, 0))
            && *self == Self::exact(self.profile, self.direction)
    }

    /// Height domain of an inverse ECEF row `(x, y, ·)` that passed the
    /// registered component and radius bounds, given PROJ's `height_metres`.
    ///
    /// The registered fp64 height and radius bounds are inclusive and define
    /// the domain. Off the polar axis, `height_metres` must lie in
    /// `[height_min_metres, height_max_metres]`. On the polar axis
    /// (`x == 0 && y == 0`, either sign of zero) the radius is `|z|` exactly,
    /// so the radius and `z` component bounds already decide the domain and the
    /// height is not re-checked: PROJ's height there depends on floating-point
    /// contraction in the PROJ build.
    fn inverse_height_in_domain(&self, x: f64, y: f64, height_metres: f64) -> bool {
        (height_metres >= self.height_min_metres && height_metres <= self.height_max_metres)
            || on_polar_axis(x, y)
    }
}

#[cold]
fn on_polar_axis(x: f64, y: f64) -> bool {
    x == 0.0 && y == 0.0
}

struct GeocentricHostExecutors {
    transform: ProjTransform,
    recovered_geographic: Option<ProjTransform>,
    #[cfg(any(feature = "cuda", feature = "experimental-plan-export"))]
    polar_height: Option<GeocentricPolarHeight>,
    #[cfg(any(feature = "cuda", feature = "experimental-plan-export"))]
    normalization: Option<GeocentricNormalization>,
}

/// Cartesian normalization candidate calibrated against the linked inverse's
/// canonical equatorial coordinates and exact recovered-height admission.
#[cfg(any(feature = "cuda", feature = "experimental-plan-export"))]
#[repr(u32)]
#[derive(Clone, Copy, Debug)]
pub enum GeocentricNormalization {
    DirectDivision = 0,
    ReciprocalMultiplication = 1,
}

#[cfg(any(feature = "cuda", feature = "experimental-plan-export"))]
impl GeocentricNormalization {
    fn equatorial_height(self, x: f64, a: f64) -> f64 {
        let normalized = match self {
            Self::DirectDivision => x / a,
            Self::ReciprocalMultiplication => x * (1.0 / a),
        };
        a * (normalized * normalized).sqrt() - a
    }
}

/// For admitted polar ECEF rows, height in metres is
/// `(|z| - semi_minor_metres) + height_offset_metres`.
/// The offset is the linked inverse operation's raw height at the semi-minor
/// radius; native domain mapping is not applied to that calibration.
#[cfg(any(feature = "cuda", feature = "experimental-plan-export"))]
#[derive(Clone, Copy, Debug)]
pub struct GeocentricPolarHeight {
    pub semi_minor_metres: f64,
    pub height_offset_metres: f64,
}

#[cfg(all(test, feature = "experimental-plan-export"))]
mod polar_height_tests {
    use super::*;

    #[test]
    fn prepared_normalization_preserves_independent_height_admission() {
        let plan = GeocentricPlanV1::exact(1, 1);
        let mut oracle = ProjTransform::create("EPSG:4978", "EPSG:4979").unwrap();
        for _ in 0..2 {
            let normalization = geocentric_normalization().unwrap();
            for height in [plan.height_min_metres, 0.0, plan.height_max_metres] {
                let centre = plan.semi_major_metres + height;
                for bits in [centre.to_bits() - 1, centre.to_bits(), centre.to_bits() + 1] {
                    let x = -f64::from_bits(bits);
                    let expected = oracle.transform3d(x, 0.0, 0.0).unwrap().2;
                    let actual = normalization.equatorial_height(x, plan.semi_major_metres);
                    assert!((actual - expected).abs() <= 1e-6);
                    assert_eq!(
                        plan.inverse_height_in_domain(x, 0.0, actual),
                        plan.inverse_height_in_domain(x, 0.0, expected),
                        "x={x:.17e}",
                    );
                }
            }
        }
        assert_eq!(std::mem::size_of::<GeocentricNormalization>(), 4);
    }

    #[test]
    fn prepared_polar_height_matches_linked_inverse_at_domain_neighbors() {
        let plan = GeocentricPlanV1::exact(1, 1);
        let mut oracle = ProjTransform::create("EPSG:4978", "EPSG:4979").unwrap();
        let inputs = [
            plan.ecef_radius_min_metres,
            plan.semi_major_metres,
            plan.ecef_component_z_max_metres,
        ];
        for _ in 0..2 {
            let fact = geocentric_polar_height().unwrap();
            for centre in inputs {
                for bits in [centre.to_bits() - 1, centre.to_bits(), centre.to_bits() + 1] {
                    for sign in [-1.0, 1.0] {
                        let z = sign * f64::from_bits(bits);
                        let expected = oracle.transform3d(0.0, -0.0, z).unwrap();
                        let actual = (z.abs() - fact.semi_minor_metres) + fact.height_offset_metres;
                        assert_eq!(actual, expected.2, "z={z:.17e}");
                    }
                }
            }
        }
    }
}

/// Prepare the linked WGS 84 inverse's polar arithmetic once per host executor.
/// Raw linked PROJ calibration failures return `Error::Proj`.
#[cfg(any(feature = "cuda", feature = "experimental-plan-export"))]
pub fn geocentric_polar_height() -> Result<GeocentricPolarHeight> {
    let plan = GeocentricPlanV1::exact(1, 1);
    GEOCENTRIC_HOST_EXECUTORS.with(|cache| {
        let mut cache = cache.borrow_mut();
        let executor = geocentric_host_executor(&mut cache, &plan)?;
        if let Some(height) = executor.polar_height {
            return Ok(height);
        }
        validate_exact_geocentric_selection(1, true)?;
        let semi_minor_metres = plan.semi_major_metres * (1.0 - plan.eccentricity_squared).sqrt();
        let height_offset_metres = executor
            .transform
            .transform3d(0.0, 0.0, semi_minor_metres)
            .map_err(|failure| Error::Proj(format!("polar height calibration: {failure:?}")))?
            .2;
        let height = GeocentricPolarHeight {
            semi_minor_metres,
            height_offset_metres,
        };
        executor.polar_height = Some(height);
        Ok(height)
    })
}

/// Calibrate ordinary normalization once per selected inverse host executor.
/// No unique supported candidate returns `Error::Unsupported` (missing
/// capability); raw linked PROJ calibration failures return `Error::Proj`.
#[cfg(any(feature = "cuda", feature = "experimental-plan-export"))]
pub fn geocentric_normalization() -> Result<GeocentricNormalization> {
    let plan = GeocentricPlanV1::exact(1, 1);
    GEOCENTRIC_HOST_EXECUTORS.with(|cache| {
        let mut cache = cache.borrow_mut();
        let executor = geocentric_host_executor(&mut cache, &plan)?;
        if let Some(normalization) = executor.normalization {
            return Ok(normalization);
        }
        validate_exact_geocentric_selection(1, true)?;
        let candidates = [
            GeocentricNormalization::DirectDivision,
            GeocentricNormalization::ReciprocalMultiplication,
        ];
        let mut matches = [true; 2];
        for height in [plan.height_min_metres, 0.0, plan.height_max_metres] {
            let x = plan.semi_major_metres + height;
            let raw = executor
                .transform
                .transform3d(x, 0.0, 0.0)
                .map_err(|failure| {
                    Error::Proj(format!("normalization calibration: {failure:?}"))
                })?;
            for (index, candidate) in candidates.into_iter().enumerate() {
                let actual = candidate.equatorial_height(x, plan.semi_major_metres);
                matches[index] &= raw.0 == 0.0
                    && raw.1 == 0.0
                    && (actual - raw.2).abs() <= 1e-6
                    && plan.inverse_height_in_domain(x, 0.0, actual)
                        == plan.inverse_height_in_domain(x, 0.0, raw.2);
            }
        }
        let normalization = match matches {
            [true, false] => candidates[0],
            [false, true] => candidates[1],
            _ => {
                return Err(Error::Unsupported(format!(
                    "missing capability: linked inverse normalization has no unique calibrated candidate: {matches:?}"
                )))
            }
        };
        executor.normalization = Some(normalization);
        Ok(normalization)
    })
}

thread_local! {
    // PROJ execution objects remain owned by one host thread. Repeated calls
    // reuse planning state without introducing a shared serialization point.
    static GEOCENTRIC_HOST_EXECUTORS: RefCell<[Option<GeocentricHostExecutors>; 5]> =
        RefCell::new(std::array::from_fn(|_| None));
}

fn geocentric_host_executor_index(plan: &GeocentricPlanV1) -> usize {
    match (plan.profile, plan.direction) {
        (1, 0) => 0,
        (1, 1) => 1,
        (2, _) => 2,
        (3, _) => 3,
        (4, _) => 4,
        _ => unreachable!("validated geocentric plan has a registered profile"),
    }
}

fn geocentric_host_executor<'a>(
    cache: &'a mut [Option<GeocentricHostExecutors>; 5],
    plan: &GeocentricPlanV1,
) -> Result<&'a mut GeocentricHostExecutors> {
    let index = geocentric_host_executor_index(plan);
    if cache[index].is_none() {
        let runtime = geocentric_runtime_profile(plan.profile, plan.direction == 1)?;
        cache[index] = Some(GeocentricHostExecutors {
            transform: ProjTransform::create(runtime.source_crs, runtime.target_crs)?,
            recovered_geographic: runtime
                .projection
                .filter(|projection| projection.has_recovered_geographic_guard())
                .map(|projection| {
                    ProjTransform::create(
                        projection.source_crs,
                        projection.recovered_geographic_crs,
                    )
                })
                .transpose()?,
            #[cfg(any(feature = "cuda", feature = "experimental-plan-export"))]
            polar_height: None,
            #[cfg(any(feature = "cuda", feature = "experimental-plan-export"))]
            normalization: None,
        });
    }
    Ok(cache[index]
        .as_mut()
        .expect("geocentric host executor was initialized"))
}

#[repr(C)]
pub struct CGeocentricIoV1 {
    pub(super) abi_size: u32,
    pub(super) reserved: u32,
    pub(super) x: CBuffer,
    pub(super) y: CBuffer,
    pub(super) z: CBuffer,
    pub(super) out_x: CBuffer,
    pub(super) out_y: CBuffer,
    pub(super) out_z: CBuffer,
    pub(super) input_validity: *const CBitmap,
    pub(super) output_validity: *mut CBitmap,
    pub(super) status: CStatus,
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_proj_geocentric_plan_create_v1(
    options: *const GeocentricPlanOptionsV1,
    out: *mut GeocentricPlanV1,
    error: *mut CError,
) -> u32 {
    call(error, || {
        let options = options
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("geocentric options are null".into()))?;
        if out.is_null() {
            return Err(Error::InvalidArgument(
                "geocentric output plan is null".into(),
            ));
        }
        if !options.is_exact_request() {
            return Err(Error::Unsupported(
                "geocentric plan requires the exact WGS 84 3D, EPSG:4326 height-zero, EPSG:3857 height-zero, or EPSG:32631 height-zero profile, always_xy=1, ballpark=0, network=0"
                    .into(),
            ));
        }
        validate_exact_geocentric_selection(options.profile, options.direction == 1)?;
        out.write(GeocentricPlanV1::exact(options.profile, options.direction));
        Ok(())
    })
}

fn geocentric_plan_record(plan: &GeocentricPlanV1) -> Result<serde_json::Value> {
    if !plan.is_exact() {
        return Err(Error::Unsupported(
            "geocentric descriptor does not match the registered immutable profile".into(),
        ));
    }
    let inverse = plan.direction == 1;
    let selection = explain_exact_geocentric_selection(plan.profile, inverse)?;
    let height_zero = plan.profile != 1;
    let projected = matches!(plan.profile, 3 | 4);
    let (selected_operation, method) = match plan.profile {
        3 => (
            "Inverse of Popular Visualisation Pseudo-Mercator + Conversion from WGS 84 (geog2D) to WGS 84 (geocentric)",
            "INVERSE(EPSG):1024 + EPSG:9602",
        ),
        4 => (
            "Inverse of UTM zone 31N + Conversion from WGS 84 (geog2D) to WGS 84 (geocentric)",
            "INVERSE(EPSG):9807 + EPSG:9602",
        ),
        2 => (
            "Conversion from WGS 84 (geog2D) to WGS 84 (geocentric)",
            "EPSG:9602",
        ),
        _ => (
            "Conversion from WGS 84 (geog3D) to WGS 84 (geocentric)",
            "EPSG:9602",
        ),
    };
    let mut record = serde_json::json!({
        "schema": "cugeo.proj.geocentric-plan.v1",
        "source_crs": format!("EPSG:{}", plan.source_epsg),
        "target_crs": format!("EPSG:{}", plan.target_epsg),
        "dimensions": plan.dimensions,
        "always_xy": true,
        "selected_operation": selected_operation,
        "method": method,
        "direction": if inverse { "inverse" } else { "forward" },
        "axis_semantics": if inverse {
            serde_json::json!(["geocentric X metres", "geocentric Y metres", "geocentric Z metres"])
        } else if projected {
            serde_json::json!(["easting metres", "northing metres"])
        } else if height_zero {
            serde_json::json!(["longitude degrees", "latitude degrees"])
        } else {
            serde_json::json!(["longitude degrees", "latitude degrees", "ellipsoidal height metres"])
        },
        "ellipsoid": {
            "name": "WGS 84",
            "semi_major_metres": plan.semi_major_metres,
            "eccentricity_squared": plan.eccentricity_squared,
        },
        "proj_selection": selection,
        "cuda_artifact": "cuda-c-geocentric-fp64-v1",
        "height_policy": if height_zero { "explicit-ellipsoidal-height-zero" } else { "input-ellipsoidal-height" },
        "fallback": "forbidden",
    });
    let canonical = serde_json::to_vec(&record).expect("serialize geocentric plan record");
    let fingerprint = format!("sha256:{:x}", Sha256::digest(canonical));
    record
        .as_object_mut()
        .expect("geocentric record object")
        .insert(
            "semantic_fingerprint".into(),
            serde_json::Value::String(fingerprint),
        );
    Ok(record)
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_proj_geocentric_plan_explain_v1(
    plan: *const GeocentricPlanV1,
    buffer: *mut c_char,
    capacity: usize,
    required: *mut usize,
    error: *mut CError,
) -> u32 {
    call(error, || {
        let plan = plan
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("geocentric plan is null".into()))?;
        let record = geocentric_plan_record(plan)?;
        write_string(
            &serde_json::to_string_pretty(&record).expect("serialize geocentric explain"),
            buffer,
            capacity,
            required,
        )
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_proj_geocentric_selection_explain_v1(
    options: *const GeocentricPlanOptionsV1,
    buffer: *mut c_char,
    capacity: usize,
    required: *mut usize,
    error: *mut CError,
) -> u32 {
    call(error, || {
        let options = options
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("geocentric options are null".into()))?;
        if !options.is_exact_request() {
            return Err(Error::InvalidArgument(
                "geocentric selection explain requires exact plan options".into(),
            ));
        }
        let value = explain_exact_geocentric_selection(options.profile, options.direction == 1)?;
        write_string(
            &serde_json::to_string_pretty(&value).expect("serialize geocentric selection"),
            buffer,
            capacity,
            required,
        )
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_proj_geocentric_prepared_explain_v1(
    prepared: *const c_void,
    buffer: *mut c_char,
    capacity: usize,
    required: *mut usize,
    error: *mut CError,
) -> u32 {
    call(error, || {
        #[cfg(not(feature = "cuda"))]
        let _ = (prepared, buffer, capacity, required);
        #[cfg(not(feature = "cuda"))]
        return Err(Error::CudaUnavailable(
            "library was built without the cuda feature".into(),
        ));
        #[cfg(feature = "cuda")]
        {
            if prepared.is_null() {
                return Err(Error::InvalidArgument(
                    "geocentric prepared transform is null".into(),
                ));
            }
            let mut plan = GeocentricPlanV1::exact(1, 0);
            let mut context = 0usize;
            let mut copy_error = CError {
                abi_size: std::mem::size_of::<CError>() as u32,
                code: 0,
                message: [0; 512],
            };
            let copy_code = cugeo_proj_geocentric_prepared_copy_v1_impl(
                prepared,
                &mut plan,
                &mut context,
                &mut copy_error,
            );
            if copy_code != Code::Success as u32 {
                let message = CStr::from_ptr(copy_error.message.as_ptr())
                    .to_string_lossy()
                    .into_owned();
                return Err(Error::InvalidArgument(format!(
                    "could not inspect geocentric prepared transform: {message}"
                )));
            }
            gpu::validate_context(context)?;
            let plan_record = geocentric_plan_record(&plan)?;
            let semantic_fingerprint = plan_record
                .get("semantic_fingerprint")
                .and_then(serde_json::Value::as_str)
                .ok_or_else(|| {
                    Error::Unsupported("geocentric plan fingerprint is absent".into())
                })?;
            let direction = if plan.direction == 0 {
                "forward"
            } else {
                "inverse"
            };
            let identity = serde_json::json!({
                "schema": "cugeo.proj.geocentric-prepared.v1",
                "semantic_fingerprint": semantic_fingerprint,
                "backend": "cuda-c",
                "artifact_id": "cuda-c-geocentric-fp64-v1",
                "source_digest": env!("CUGEO_PROJ_CUDA_SOURCE_SHA256"),
                "cuda_architectures": env!("CUGEO_PROJ_CUDA_ARCHS"),
                "compiler_options": ["-O3", "--prec-div=true", "--prec-sqrt=true"],
                "argument_layout_version": 1,
                "direction": direction,
            });
            let artifact_fingerprint = format!(
                "{:x}",
                Sha256::digest(serde_json::to_vec(&identity).expect("serialize identity"))
            );
            let stage_sequence = if matches!(plan.profile, 3 | 4) {
                serde_json::json!([
                    {
                        "index": 0,
                        "method": if plan.profile == 3 { "INVERSE(EPSG):1024" } else { "INVERSE(EPSG):9807" },
                        "direction": "inverse",
                        "argument_layout_version": crate::ARGUMENT_LAYOUT_VERSION,
                    },
                    {
                        "index": 1,
                        "method": "EPSG:9602",
                        "direction": "forward",
                        "argument_layout_version": 1,
                    }
                ])
            } else {
                serde_json::json!([{
                    "index": 0,
                    "method": "EPSG:9602",
                    "direction": direction,
                    "argument_layout_version": 1,
                }])
            };
            let cuda_artifacts = if plan.profile == 3 {
                serde_json::json!(["cuda-c-cylindrical-fp64-v1", "cuda-c-geocentric-fp64-v1"])
            } else if plan.profile == 4 {
                serde_json::json!(["cuda-c-poder-engsager6-v2", "cuda-c-geocentric-fp64-v1"])
            } else {
                serde_json::json!(["cuda-c-geocentric-fp64-v1"])
            };
            let value = serde_json::json!({
                "schema": "cugeo.proj.prepared-explain.v1",
                "semantic_fingerprint": semantic_fingerprint,
                "backend": "cuda-c",
                "artifact_id": "cuda-c-geocentric-fp64-v1",
                "artifact_fingerprint": artifact_fingerprint,
                "source_digest": env!("CUGEO_PROJ_CUDA_SOURCE_SHA256"),
                "cuda_architectures": env!("CUGEO_PROJ_CUDA_ARCHS"),
                "compiler_options": ["-O3", "--prec-div=true", "--prec-sqrt=true"],
                "argument_layout_version": 1,
                "stage_sequence": stage_sequence,
                "cuda_artifacts": cuda_artifacts,
                "context_bound": true,
                "kernel_preload": {
                    "completed_during_preparation": true,
                    "includes_projection_stages": matches!(plan.profile, 3 | 4)
                },
                "scratch_bytes": 0,
                "workspace_scratch": if matches!(plan.profile, 3 | 4) {
                    serde_json::json!({"kind": "two-fp64-ordinates-plus-status", "bytes_per_row": 17})
                } else {
                    serde_json::json!({"kind": "none", "bytes_per_row": 0})
                },
            });
            write_string(
                &serde_json::to_string_pretty(&value)
                    .expect("serialize geocentric prepared explain"),
                buffer,
                capacity,
                required,
            )
        }
    })
}
pub(crate) struct ValidatedGeocentricIo<'a> {
    raw: *const CGeocentricIoV1,
    count: usize,
    _lifetime: std::marker::PhantomData<&'a CGeocentricIoV1>,
}

unsafe fn validate_geocentric_io<'a>(
    plan: &GeocentricPlanV1,
    io: *const CGeocentricIoV1,
) -> Result<ValidatedGeocentricIo<'a>> {
    let io = io
        .as_ref()
        .ok_or_else(|| Error::InvalidArgument("geocentric transform IO is null".into()))?;
    abi(
        io.abi_size,
        std::mem::size_of::<CGeocentricIoV1>(),
        "geocentric io",
    )?;
    if io.reserved != 0 {
        return Err(Error::InvalidArgument(
            "geocentric io.reserved must be zero".into(),
        ));
    }
    let promotion = plan.profile != 1;
    let buffers = [
        ("x", &io.x),
        ("y", &io.y),
        ("out_x", &io.out_x),
        ("out_y", &io.out_y),
        ("out_z", &io.out_z),
    ];
    let count = io.x.count;
    for (name, buffer) in buffers {
        abi(buffer.abi_size, std::mem::size_of::<CBuffer>(), name)?;
        if buffer.reserved != 0 || buffer.count != count {
            return Err(Error::InvalidArgument(format!(
                "geocentric {name} metadata or count mismatch"
            )));
        }
        validate(
            buffer.data as usize,
            buffer.extent_bytes,
            buffer.offset_bytes,
            buffer.stride_bytes,
            count,
            8,
            8,
        )?;
    }
    abi(io.z.abi_size, std::mem::size_of::<CBuffer>(), "z")?;
    if promotion {
        if io.z.reserved != 0
            || !io.z.data.is_null()
            || io.z.extent_bytes != 0
            || io.z.offset_bytes != 0
            || io.z.stride_bytes != 0
            || io.z.count != 0
        {
            return Err(Error::Buffer(
                "height-zero promotion requires the canonical unused z descriptor".into(),
            ));
        }
    } else {
        if io.z.reserved != 0 || io.z.count != count {
            return Err(Error::InvalidArgument(
                "geocentric z metadata or count mismatch".into(),
            ));
        }
        validate(
            io.z.data as usize,
            io.z.extent_bytes,
            io.z.offset_bytes,
            io.z.stride_bytes,
            count,
            8,
            8,
        )?;
    }
    abi(
        io.status.abi_size,
        std::mem::size_of::<CStatus>(),
        "geocentric status",
    )?;
    if io.status.reserved != 0 || io.status.count != count {
        return Err(Error::InvalidArgument(
            "geocentric status metadata or count mismatch".into(),
        ));
    }
    validate(
        io.status.data as usize,
        io.status.extent_bytes,
        io.status.offset_bytes,
        io.status.stride_bytes,
        count,
        1,
        1,
    )?;
    for (label, bitmap) in [
        ("input validity", io.input_validity.as_ref()),
        ("output validity", io.output_validity.as_ref()),
    ] {
        if let Some(bitmap) = bitmap {
            abi(bitmap.abi_size, std::mem::size_of::<CBitmap>(), label)?;
            if bitmap.reserved != 0 || bitmap.count != count {
                return Err(Error::InvalidArgument(format!(
                    "geocentric {label} metadata or count mismatch"
                )));
            }
            if count > 0 && bitmap.data.is_null() {
                return Err(Error::Buffer(format!("null geocentric {label} data")));
            }
            validate_bitmap(bitmap.extent_bytes, bitmap.bit_offset, count)?;
            validate_bitmap_address(bitmap.data as usize, bitmap.bit_offset, count)?;
        }
    }

    let inputs = if promotion {
        vec![&io.x, &io.y]
    } else {
        vec![&io.x, &io.y, &io.z]
    };
    let outputs = [&io.out_x, &io.out_y, &io.out_z];
    let exact = [
        same_layout(
            io.x.data as usize,
            io.x.offset_bytes,
            io.x.stride_bytes,
            io.out_x.data as usize,
            io.out_x.offset_bytes,
            io.out_x.stride_bytes,
        ),
        same_layout(
            io.y.data as usize,
            io.y.offset_bytes,
            io.y.stride_bytes,
            io.out_y.data as usize,
            io.out_y.offset_bytes,
            io.out_y.stride_bytes,
        ),
        same_layout(
            io.z.data as usize,
            io.z.offset_bytes,
            io.z.stride_bytes,
            io.out_z.data as usize,
            io.out_z.offset_bytes,
            io.out_z.stride_bytes,
        ),
    ];
    if promotion && count != 0 && exact.iter().any(|value| *value) {
        return Err(Error::Buffer(
            "height-zero promotion requires disjoint input and output storage".into(),
        ));
    }
    if !promotion && exact.iter().any(|value| *value) != exact.iter().all(|value| *value) {
        return Err(Error::Buffer(
            "geocentric in-place execution requires all three ordinates exactly in place".into(),
        ));
    }
    for (input_index, input) in inputs.iter().enumerate() {
        for (output_index, output) in outputs.iter().enumerate() {
            if may_overlap(
                input.data as usize,
                input.offset_bytes,
                input.stride_bytes,
                output.data as usize,
                output.offset_bytes,
                output.stride_bytes,
                count,
            ) && !(!promotion && input_index == output_index && exact[input_index])
            {
                return Err(Error::Buffer(
                    "ambiguous geocentric input/output overlap".into(),
                ));
            }
        }
    }
    for left in 0..outputs.len() {
        for right in left + 1..outputs.len() {
            if may_overlap(
                outputs[left].data as usize,
                outputs[left].offset_bytes,
                outputs[left].stride_bytes,
                outputs[right].data as usize,
                outputs[right].offset_bytes,
                outputs[right].stride_bytes,
                count,
            ) {
                return Err(Error::Buffer(
                    "ambiguous geocentric output/output overlap".into(),
                ));
            }
        }
    }
    let numeric_spans = inputs
        .iter()
        .chain(outputs.iter())
        .map(|buffer| {
            byte_span(
                buffer.data as usize,
                buffer.offset_bytes,
                buffer.stride_bytes,
                8,
                count,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let status_span = byte_span(
        io.status.data as usize,
        io.status.offset_bytes,
        io.status.stride_bytes,
        1,
        count,
    )?;
    if numeric_spans
        .iter()
        .any(|numeric| spans_overlap(*numeric, status_span))
    {
        return Err(Error::Buffer(
            "ambiguous geocentric ordinate/status overlap".into(),
        ));
    }
    let input_bitmap = io
        .input_validity
        .as_ref()
        .map(|bitmap| bitmap_span(bitmap.data as usize, bitmap.bit_offset, count))
        .transpose()?
        .flatten();
    let output_bitmap = io
        .output_validity
        .as_ref()
        .map(|bitmap| bitmap_span(bitmap.data as usize, bitmap.bit_offset, count))
        .transpose()?
        .flatten();
    for bitmap in [input_bitmap, output_bitmap].into_iter().flatten() {
        if spans_overlap(Some(bitmap), status_span)
            || numeric_spans
                .iter()
                .any(|numeric| spans_overlap(Some(bitmap), *numeric))
        {
            return Err(Error::Buffer(
                "ambiguous geocentric validity/output overlap".into(),
            ));
        }
    }
    if let (Some(input), Some(output)) = (io.input_validity.as_ref(), io.output_validity.as_ref()) {
        let exact_bitmap = input.data == output.data && input.bit_offset == output.bit_offset;
        if !exact_bitmap && spans_overlap(input_bitmap, output_bitmap) {
            return Err(Error::Buffer(
                "ambiguous geocentric input/output validity overlap".into(),
            ));
        }
    }
    Ok(ValidatedGeocentricIo {
        raw: io,
        count,
        _lifetime: std::marker::PhantomData,
    })
}
#[no_mangle]
pub unsafe extern "C" fn cugeo_proj_geocentric_transform_host_v1(
    plan: *const GeocentricPlanV1,
    io: *const CGeocentricIoV1,
    error: *mut CError,
) -> u32 {
    call(error, || {
        let plan = plan
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("geocentric plan is null".into()))?;
        if !plan.is_exact() {
            return Err(Error::Unsupported(
                "geocentric descriptor does not match the registered immutable profile".into(),
            ));
        }
        let runtime = geocentric_runtime_profile(plan.profile, plan.direction == 1)?;
        let validated = validate_geocentric_io(plan, io)?;
        let raw = &*validated.raw;
        let x = Buffer::from_raw(
            raw.x.data.cast(),
            raw.x.extent_bytes,
            raw.x.offset_bytes,
            raw.x.stride_bytes,
            validated.count,
        )?;
        let y = Buffer::from_raw(
            raw.y.data.cast(),
            raw.y.extent_bytes,
            raw.y.offset_bytes,
            raw.y.stride_bytes,
            validated.count,
        )?;
        let z = if plan.profile != 1 {
            None
        } else {
            Some(Buffer::from_raw(
                raw.z.data.cast(),
                raw.z.extent_bytes,
                raw.z.offset_bytes,
                raw.z.stride_bytes,
                validated.count,
            )?)
        };
        let mut outputs = [
            BufferMut::from_raw(
                raw.out_x.data.cast(),
                raw.out_x.extent_bytes,
                raw.out_x.offset_bytes,
                raw.out_x.stride_bytes,
                validated.count,
            )?,
            BufferMut::from_raw(
                raw.out_y.data.cast(),
                raw.out_y.extent_bytes,
                raw.out_y.offset_bytes,
                raw.out_y.stride_bytes,
                validated.count,
            )?,
            BufferMut::from_raw(
                raw.out_z.data.cast(),
                raw.out_z.extent_bytes,
                raw.out_z.offset_bytes,
                raw.out_z.stride_bytes,
                validated.count,
            )?,
        ];
        GEOCENTRIC_HOST_EXECUTORS.with(|cache| -> Result<()> {
            let mut cache = cache.borrow_mut();
            let executors = geocentric_host_executor(&mut cache, plan)?;
            for row in 0..validated.count {
                let input_valid = if let Some(bitmap) = raw.input_validity.as_ref() {
                    let bit = bitmap.bit_offset + row;
                    (*bitmap.data.add(bit / 8) & (1 << (bit % 8))) != 0
                } else {
                    true
                };
                if let Some(bitmap) = raw.output_validity.as_mut() {
                    let bit = bitmap.bit_offset + row;
                    let pointer = bitmap.data.add(bit / 8);
                    let mask = 1 << (bit % 8);
                    if input_valid {
                        *pointer |= mask;
                    } else {
                        *pointer &= !mask;
                    }
                }
                let values = [
                    x.get(row),
                    y.get(row),
                    z.as_ref().map_or(0.0, |value| value.get(row)),
                ];
                let forward_out_of_domain = plan.direction == 0
                    && if let Some(projection) = runtime.projection {
                        !projected_input_in_domain(projection.domain, values[0], values[1])
                    } else {
                        values[0] < -180.0
                            || values[0] > 180.0
                            || values[1] < -90.0
                            || values[1] > 90.0
                            || values[2] < plan.height_min_metres
                            || values[2] > plan.height_max_metres
                    };
                let (status, transformed) = if !input_valid {
                    (RowStatus::NullInput, None)
                } else if values.iter().any(|value| !value.is_finite()) {
                    (RowStatus::InvalidInput, None)
                } else if forward_out_of_domain {
                    (RowStatus::OutOfDomain, None)
                } else if let Some(projection) = runtime
                    .projection
                    .filter(|projection| projection.has_recovered_geographic_guard())
                {
                    match executors
                        .recovered_geographic
                        .as_mut()
                        .expect("UTM profile has a recovered-domain transform")
                        .transform3d(values[0], values[1], 0.0)
                    {
                        Ok((longitude, latitude, _))
                            if recovered_geographic_in_domain(
                                projection.domain,
                                longitude,
                                latitude,
                            ) =>
                        {
                            match executors.transform.transform3d(values[0], values[1], 0.0) {
                                Ok(output) => (RowStatus::Ok, Some(output)),
                                Err(failure) => (failure.status(), None),
                            }
                        }
                        Ok(_) => (RowStatus::OutOfDomain, None),
                        Err(failure) => (failure.status(), None),
                    }
                } else if plan.direction == 1 {
                    let radius = values[0].hypot(values[1]).hypot(values[2]);
                    if values[0].abs() > plan.ecef_component_xy_max_metres
                        || values[1].abs() > plan.ecef_component_xy_max_metres
                        || values[2].abs() > plan.ecef_component_z_max_metres
                        || radius < plan.ecef_radius_min_metres
                        || radius > plan.ecef_radius_max_metres
                    {
                        (RowStatus::OutOfDomain, None)
                    } else {
                        match executors
                            .transform
                            .transform3d(values[0], values[1], values[2])
                        {
                            Ok(output)
                                if plan
                                    .inverse_height_in_domain(values[0], values[1], output.2) =>
                            {
                                (RowStatus::Ok, Some(output))
                            }
                            Ok(_) => (RowStatus::OutOfDomain, None),
                            Err(failure) => (failure.status(), None),
                        }
                    }
                } else {
                    match executors
                        .transform
                        .transform3d(values[0], values[1], values[2])
                    {
                        Ok(output) => (RowStatus::Ok, Some(output)),
                        Err(failure) => (failure.status(), None),
                    }
                };
                let output = transformed.unwrap_or((f64::NAN, f64::NAN, f64::NAN));
                outputs[0].set(row, output.0);
                outputs[1].set(row, output.1);
                outputs[2].set(row, output.2);
                *raw.status
                    .data
                    .add(raw.status.offset_bytes + row * raw.status.stride_bytes) = status as u8;
            }
            Ok(())
        })?;
        Ok(())
    })
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::*;

    #[test]
    fn prepare_failure_clears_stale_output_after_registry_lowering() {
        let plan = GeocentricPlanV1::exact(3, 0);
        let mut prepared = std::ptr::NonNull::<c_void>::dangling().as_ptr();
        let mut error = CError {
            abi_size: std::mem::size_of::<CError>() as u32,
            code: 0,
            message: [0; 512],
        };
        let code = unsafe {
            cugeo_proj_geocentric_prepare_cuda(
                std::ptr::from_ref(&plan).cast(),
                0,
                std::ptr::null_mut(),
                &mut prepared,
                &mut error,
            )
        };
        assert_eq!(code, Code::Invalid as u32);
        assert!(prepared.is_null());
    }
}
