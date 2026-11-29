// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::memory::DeviceResource;
use super::runtime::invoke;
use crate::ffi::{CTransformIo, ValidatedIo};
use crate::operation::CudaPlanWire;
use crate::Result;
use std::ffi::{c_char, c_int, c_void};

unsafe extern "C" {
    pub(crate) fn cugeo_proj_cuda_preload_bytes() -> usize;
    fn cugeo_proj_cuda_launch(
        io: *const CTransformIo,
        plan: *const CudaPlanWire,
        stream: usize,
        event: *mut c_void,
        captured: c_int,
        finalize: c_int,
        derived: c_int,
        message: *mut c_char,
        capacity: usize,
    ) -> c_int;
    fn cugeo_proj_cuda_validate_enqueue(
        io: *const CTransformIo,
        plan: *const CudaPlanWire,
        context: usize,
        stream: usize,
        captured: *mut c_int,
        message: *mut c_char,
        capacity: usize,
    ) -> c_int;
    fn cugeo_proj_cuda_preload(
        plan: *const CudaPlanWire,
        context: usize,
        resource: *const c_void,
        message: *mut c_char,
        capacity: usize,
    ) -> c_int;
    fn cugeo_proj_cuda_merge_statuses(
        first: *const u8,
        first_stride: usize,
        final_status: *mut u8,
        final_stride: usize,
        count: usize,
        context: usize,
        stream: usize,
        message: *mut c_char,
        capacity: usize,
    ) -> c_int;
    fn cugeo_proj_cuda_finalize_statuses(
        status: *mut u8,
        status_stride: usize,
        causes: *mut u8,
        causes_stride: usize,
        count: usize,
        context: usize,
        stream: usize,
        message: *mut c_char,
        capacity: usize,
    ) -> c_int;
}

/// Run every launch shape of `plan` once on scratch from `resource`.
pub(crate) fn preload(
    plan: &CudaPlanWire,
    context: usize,
    resource: &DeviceResource,
) -> Result<()> {
    invoke(|message, capacity| unsafe {
        cugeo_proj_cuda_preload(plan, context, resource.as_ptr(), message, capacity)
    })
}

pub(crate) fn validate_enqueue(
    plan: &CudaPlanWire,
    context: usize,
    stream: usize,
    io: &ValidatedIo<'_>,
) -> Result<bool> {
    let mut captured = 0;
    invoke(|message, capacity| unsafe {
        cugeo_proj_cuda_validate_enqueue(
            io.raw,
            plan,
            context,
            stream,
            &mut captured,
            message,
            capacity,
        )
    })?;
    Ok(captured != 0)
}

/// Launch `plan` on `io` and `stream` without revalidating them.
///
/// `plan` must come from a preparation whose preload accepted it, and `io`
/// and `stream` must have passed [`validate_enqueue`] on this thread, which
/// returned `captured`. Records `event` unless `captured` or `event` is null.
/// With `finalize` the statuses are public and the causes written; without it
/// a row outside an implementation bound keeps the kernels' private status for
/// [`merge_statuses`] and [`finalize_statuses`]. With `derived`, forward
/// general TM snaps computed geographic inputs within its boundary allowance.
pub(crate) fn launch(
    plan: &CudaPlanWire,
    event: *mut c_void,
    stream: usize,
    io: &ValidatedIo<'_>,
    captured: bool,
    finalize: bool,
    derived: bool,
) -> Result<()> {
    invoke(|message, capacity| unsafe {
        cugeo_proj_cuda_launch(
            io.raw,
            plan,
            stream,
            event,
            c_int::from(captured),
            c_int::from(finalize),
            c_int::from(derived),
            message,
            capacity,
        )
    })
}

pub(crate) fn merge_statuses(
    first: *const u8,
    first_stride: usize,
    final_status: *mut u8,
    final_stride: usize,
    count: usize,
    context: usize,
    stream: usize,
) -> Result<()> {
    invoke(|message, capacity| unsafe {
        cugeo_proj_cuda_merge_statuses(
            first,
            first_stride,
            final_status,
            final_stride,
            count,
            context,
            stream,
            message,
            capacity,
        )
    })
}

/// Enqueue the public form of final two-dimensional row statuses that
/// unfinalized [`launch`]es wrote and, when `causes` is not null, one
/// `cugeo_proj_row_failure` byte per row.
pub(crate) fn finalize_statuses(
    status: *mut u8,
    status_stride: usize,
    causes: *mut u8,
    causes_stride: usize,
    count: usize,
    context: usize,
    stream: usize,
) -> Result<()> {
    invoke(|message, capacity| unsafe {
        cugeo_proj_cuda_finalize_statuses(
            status,
            status_stride,
            causes,
            causes_stride,
            count,
            context,
            stream,
            message,
            capacity,
        )
    })
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::*;
    use crate::generated::cuda_argument_layouts::{slot, variant, ARGUMENT_LAYOUT_VERSION};
    use crate::operation::Method;
    use crate::registry::registry;
    use crate::{Error, Plan};

    unsafe extern "C" {
        fn cuInit(flags: u32) -> c_int;
        fn cuDeviceGet(device: *mut c_int, ordinal: c_int) -> c_int;
        fn cuDevicePrimaryCtxRetain(context: *mut usize, device: c_int) -> c_int;
        fn cuCtxSetCurrent(context: usize) -> c_int;
    }

    const LAUNCH_REJECTION: &str = "projection transform kernel launch: invalid argument";
    const HEADER_REJECTION: &str = "invalid prepared CUDA plan or IO descriptor";

    /// One `(profile id, source, target)` per registered two-dimensional
    /// profile with a CUDA C implementation; a zone range contributes its
    /// first and last zone.
    fn registered_cases() -> Vec<(String, String, String)> {
        let mut cases = Vec::new();
        for profile in registry()
            .operations
            .iter()
            .flat_map(|operation| &operation.profiles)
            .filter(|profile| {
                profile.dimensions == 2
                    && profile
                        .implementations
                        .iter()
                        .any(|implementation| implementation.backend == "cuda-c")
            })
        {
            let source = profile
                .source
                .clone()
                .unwrap_or_else(|| panic!("{}: no source CRS", profile.id));
            let mut targets: Vec<String> = profile.target.iter().cloned().collect();
            for range in profile
                .targets
                .iter()
                .flat_map(|targets| std::iter::once(&targets.north).chain(&targets.south))
            {
                let (first, last) = range
                    .split_once('-')
                    .unwrap_or_else(|| panic!("{}: target range {range}", profile.id));
                let (authority, _) = first.split_once(':').unwrap();
                targets.push(first.to_owned());
                targets.push(format!("{authority}:{last}"));
            }
            assert!(!targets.is_empty(), "{}: no target CRS", profile.id);
            cases.extend(
                targets
                    .into_iter()
                    .map(|target| (profile.id.clone(), source.clone(), target)),
            );
        }
        cases
    }

    /// The preparation outcome of an unknown header variant: `None` where the
    /// method's kernel reads no header variant.
    fn variant_rejection(method: Method) -> Option<&'static str> {
        match method {
            Method::Utm => Some("invalid prepared UTM variant"),
            Method::LambertConformalConic
            | Method::PolarStereographic
            | Method::Sinusoidal
            | Method::Robinson
            | Method::WinkelTripel => None,
            Method::WebMercator
            | Method::Mercator
            | Method::EquidistantCylindrical
            | Method::AlbersEqualArea
            | Method::CylindricalEqualArea
            | Method::LambertAzimuthalEqualArea
            | Method::Orthographic
            | Method::Gnomonic
            | Method::AzimuthalEquidistant
            | Method::EqualEarth
            | Method::Mollweide
            | Method::EckertIv
            | Method::EckertVi
            | Method::NaturalEarth
            | Method::ObliqueMercator
            | Method::Krovak
            | Method::Geostationary
            | Method::ObliqueStereographic => Some(LAUNCH_REJECTION),
        }
    }

    fn current_context() -> usize {
        let mut device = 0;
        let mut context = 0;
        let ready = unsafe {
            cuInit(0) == 0
                && cuDeviceGet(&mut device, 0) == 0
                && cuDevicePrimaryCtxRetain(&mut context, device) == 0
                && cuCtxSetCurrent(context) == 0
        };
        assert!(ready, "CUDA context unavailable");
        context
    }

    fn rejection(plan: &CudaPlanWire, context: usize) -> Option<String> {
        match preload(plan, context, &DeviceResource::builtin()) {
            Ok(()) => None,
            Err(Error::Cuda(message)) => Some(message),
            Err(error) => panic!("plan rejection changed class: {error:?}"),
        }
    }

    fn fixed_utm(plan: &CudaPlanWire) -> bool {
        plan.method == Method::Utm as u32 && plan.variant == variant::utm::FIXED_ZONE
    }

    #[test]
    #[ignore = "needs a CUDA device; tools/test-gpu.sh runs it"]
    fn preparation_rejects_every_tampered_plan_before_launch() {
        let context = current_context();
        let cases = registered_cases();
        let mut checked = 0;
        for (profile, source, target) in &cases {
            let name = format!("{profile} {target}");
            let plan = Plan::from_crs(source, target, None)
                .unwrap_or_else(|error| panic!("{name}: create from {source}: {error}"));
            assert!(
                plan.explain()
                    .stage_graph
                    .iter()
                    .any(|stage| stage.method_profile.as_deref() == Some(profile.as_str())),
                "{name}: resolved {}",
                plan.explain().method_profile
            );
            match plan.validate_cuda_proj_version() {
                Ok(()) => {}
                Err(Error::ProjVersionRequired(reason)) => {
                    println!("UNTESTED: {name}: {reason}");
                    continue;
                }
                Err(error) => panic!("{name}: {error}"),
            }
            assert_eq!(plan.cuda_stages().unwrap().len(), 1, "{name}: CUDA stages");
            let stage = &plan.cuda_stages().unwrap()[0];
            assert_eq!(stage.method, plan.method() as u32, "{name}: stage method");
            assert_eq!(rejection(stage, context), None, "{name}: valid plan");

            let mut tampered = *stage;
            if fixed_utm(stage) {
                tampered.parameters[slot::utm_fixed::ZONE] = 61.0;
                assert_eq!(
                    rejection(&tampered, context).as_deref(),
                    Some("invalid prepared UTM zone"),
                    "{name}"
                );
                tampered = *stage;
                tampered.parameters[slot::utm_fixed::ARITHMETIC_PROFILE] = 99.0;
                assert_eq!(
                    rejection(&tampered, context).as_deref(),
                    Some("unsupported UTM arithmetic profile"),
                    "{name}"
                );
                tampered = *stage;
                tampered.parameters[slot::utm_fixed::ELLIPSOID] = 2.0;
                assert_eq!(
                    rejection(&tampered, context).as_deref(),
                    Some("invalid prepared UTM ellipsoid"),
                    "{name}"
                );
            } else {
                tampered.parameters.fill(f64::NAN);
                assert_eq!(
                    rejection(&tampered, context).as_deref(),
                    Some(LAUNCH_REJECTION),
                    "{name}: non-finite parameters"
                );
            }

            tampered = *stage;
            tampered.variant = u32::MAX;
            assert_eq!(
                rejection(&tampered, context).as_deref(),
                variant_rejection(plan.method()),
                "{name}: unknown variant"
            );

            tampered = *stage;
            tampered.argument_layout_version = ARGUMENT_LAYOUT_VERSION + 1;
            assert_eq!(
                rejection(&tampered, context).as_deref(),
                Some(HEADER_REJECTION),
                "{name}"
            );
            tampered = *stage;
            tampered.direction = 3;
            assert_eq!(
                rejection(&tampered, context).as_deref(),
                Some(HEADER_REJECTION),
                "{name}"
            );
            tampered = *stage;
            tampered.method = u32::MAX;
            assert_eq!(
                rejection(&tampered, context).as_deref(),
                Some(LAUNCH_REJECTION),
                "{name}"
            );
            checked += 1;
        }
        assert_ne!(checked, 0, "no registered profile ran");
        println!("checked {checked} of {} registered cases", cases.len());
    }
}
