// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::common::{
    abi, call, prepared as admit_preparation, write_json, write_string, CError, CPreparationInfo,
};
#[cfg(feature = "cuda")]
use super::descriptors::ValidatedIo;
use super::descriptors::{validate_io, with_failure_causes, CTransformIo};
#[cfg(any(test, feature = "cuda"))]
use super::descriptors::{CBitmap, CBuffer, CStatus};
#[cfg(feature = "cuda")]
use crate::buffer::{validate_bitmap_words, BITMAP_WORD_BYTES};
use crate::buffer::{Buffer, BufferMut, Validity, ValidityMut};
#[cfg(feature = "cuda")]
use crate::cuda as gpu;
use crate::plan::{Plan, RowStatus};
#[cfg(any(test, feature = "cuda"))]
use crate::proj::crs::preparation::Preparation;
use crate::proj::crs::preparation::{add, product, HeapStorage};
use crate::{capabilities_json, Error, Result};
#[cfg(feature = "cuda")]
use sha2::{Digest, Sha256};
use std::ffi::{c_char, c_void};
use std::ptr;
#[cfg(any(test, feature = "cuda"))]
use std::sync::atomic::AtomicU64;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

#[repr(C)]
pub struct DeviceUtmDescriptor {
    abi_size: u32,
    api_version: u32,
    direction: u32,
    zone: u32,
    south: u32,
    arithmetic_profile: u32,
    reserved: [u32; 2],
    semi_major_metres: f64,
    false_easting_metres: f64,
    false_northing_metres: f64,
    qn: f64,
    gaussian_to_geodetic: [f64; 6],
    geodetic_to_gaussian: [f64; 6],
    ellipsoidal_to_spherical: [f64; 6],
    spherical_to_ellipsoidal: [f64; 6],
    identity_sha256: [u8; 32],
}

const _: () = assert!(std::mem::size_of::<DeviceUtmDescriptor>() == 288);

#[no_mangle]
pub unsafe extern "C" fn cugeo_proj_experimental_device_utm_export(
    plan: *const Arc<Plan>,
    out: *mut DeviceUtmDescriptor,
    error: *mut CError,
) -> u32 {
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (plan, out);
        super::common::cuda_only(error)
    }
    #[cfg(feature = "cuda")]
    call(error, || {
        use crate::cuda_arguments::{wgs84_utm_coefficients, FixedUtmParameters};
        if out.is_null() {
            return Err(Error::InvalidArgument(
                "out device UTM descriptor is null".into(),
            ));
        }
        if (*out).abi_size != std::mem::size_of::<DeviceUtmDescriptor>() as u32
            || (*out).api_version != 4
        {
            return Err(Error::Unsupported(
                "unsupported device UTM descriptor format".into(),
            ));
        }
        *out = std::mem::zeroed();
        let logical = plan_ref(plan)?;
        let stages = logical.cuda_stages()?;
        if stages.len() != 1 {
            return Err(Error::Unsupported(
                "device UTM export requires one fixed-zone WGS84/UTM stage".into(),
            ));
        }
        let stage = &stages[0];
        let (parameters, direction) = FixedUtmParameters::unpack(stage)?;
        let coefficients = wgs84_utm_coefficients();
        let mut descriptor = DeviceUtmDescriptor {
            abi_size: std::mem::size_of::<DeviceUtmDescriptor>() as u32,
            api_version: 4,
            direction: direction as u32,
            zone: u32::from(parameters.zone),
            south: u32::from(parameters.south),
            arithmetic_profile: parameters.arithmetic as u32,
            reserved: [0; 2],
            semi_major_metres: 6_378_137.0,
            false_easting_metres: 500_000.0,
            false_northing_metres: if parameters.south { 10_000_000.0 } else { 0.0 },
            qn: coefficients.qn,
            gaussian_to_geodetic: coefficients.gaussian_to_geodetic,
            geodetic_to_gaussian: coefficients.geodetic_to_gaussian,
            ellipsoidal_to_spherical: coefficients.ellipsoidal_to_spherical,
            spherical_to_ellipsoidal: coefficients.spherical_to_ellipsoidal,
            identity_sha256: [0; 32],
        };
        let identity_bytes = std::slice::from_raw_parts(
            (&descriptor as *const DeviceUtmDescriptor).cast::<u8>(),
            std::mem::size_of::<DeviceUtmDescriptor>() - descriptor.identity_sha256.len(),
        );
        descriptor
            .identity_sha256
            .copy_from_slice(&Sha256::digest(identity_bytes));
        *out = descriptor;
        Ok(())
    })
}

#[repr(C)]
pub struct PlanOptions {
    abi_size: u32,
    source_epsg: u32,
    target_epsg: u32,
    dimensions: u32,
    always_xy: u32,
    allow_ballpark: u32,
    allow_network: u32,
    reserved: u32,
}

#[repr(C)]
pub struct CrsPlanOptions {
    abi_size: u32,
    source_crs: *const c_char,
    target_crs: *const c_char,
    dimensions: u32,
    always_xy: u32,
    allow_ballpark: u32,
    allow_network: u32,
    allow_identity: u32,
}

#[allow(dead_code)]
pub struct Prepared {
    plan: Arc<Plan>,
    #[cfg(any(test, feature = "cuda"))]
    stages: Vec<crate::operation::CudaPlanWire>,
    context: usize,
    id: u64,
    explain: String,
    #[cfg(feature = "cuda")]
    resource: gpu::DeviceResource,
}
#[cfg(any(test, feature = "cuda"))]
impl Prepared {
    pub(super) fn from_plan(
        plan: &Arc<Plan>,
        context: usize,
        budget: &Preparation,
    ) -> Result<Self> {
        plan.validate_cuda_proj_version()?;
        Ok(Self {
            plan: Arc::clone(plan),
            stages: budget.collect(plan.cuda_stages()?.iter().copied())?,
            context,
            id: NEXT_PREPARED_ID.fetch_add(1, Ordering::Relaxed),
            explain: String::new(),
            #[cfg(feature = "cuda")]
            resource: gpu::DeviceResource::builtin(),
        })
    }

    pub(super) fn convergence(&self) -> Result<(crate::cuda_arguments::FixedUtmParameters, usize)> {
        let [stage] = self.stages.as_slice() else {
            return Err(Error::Unsupported(
                "convergence requires one fixed WGS84 UTM prepared stage".into(),
            ));
        };
        let (parameters, _) = crate::cuda_arguments::FixedUtmParameters::unpack(stage)?;
        Ok((parameters, self.context))
    }
}

impl HeapStorage for Prepared {
    fn heap_bytes(&self) -> Result<usize> {
        let bytes = self.explain.heap_bytes()?;
        #[cfg(any(test, feature = "cuda"))]
        let bytes = add(
            bytes,
            product(
                self.stages.capacity(),
                std::mem::size_of::<crate::operation::CudaPlanWire>(),
            )?,
        )?;
        Ok(bytes)
    }
}

#[allow(dead_code)]
pub struct Workspace {
    event: *mut c_void,
    prepared_id: u64,
    context: usize,
    #[cfg(feature = "cuda")]
    scratch: gpu::DeviceAllocation,
    maximum_rows: usize,
    busy: AtomicBool,
    captured: AtomicBool,
    stream: AtomicUsize,
}

#[cfg(feature = "cuda")]
#[derive(Clone, Copy)]
struct ScratchLayout {
    y_offset: usize,
    status_offset: usize,
    validity_offset: usize,
    bytes: usize,
}

#[cfg(feature = "cuda")]
fn scratch_layout(maximum_rows: usize, composed: bool) -> Result<ScratchLayout> {
    if !composed || maximum_rows == 0 {
        return Ok(ScratchLayout {
            y_offset: 0,
            status_offset: 0,
            validity_offset: 0,
            bytes: 0,
        });
    }
    let y_offset = maximum_rows
        .checked_mul(std::mem::size_of::<f64>())
        .ok_or_else(|| Error::InvalidArgument("workspace row capacity overflows size_t".into()))?;
    let status_offset = y_offset
        .checked_add(y_offset)
        .ok_or_else(|| Error::InvalidArgument("workspace row capacity overflows size_t".into()))?;
    let validity_offset = status_offset
        .checked_add(maximum_rows)
        .and_then(|end| end.checked_next_multiple_of(BITMAP_WORD_BYTES))
        .ok_or_else(|| Error::InvalidArgument("workspace row capacity overflows size_t".into()))?;
    let validity_bytes = maximum_rows.div_ceil(8).next_multiple_of(BITMAP_WORD_BYTES);
    let bytes = validity_offset
        .checked_add(validity_bytes)
        .ok_or_else(|| Error::InvalidArgument("workspace row capacity overflows size_t".into()))?;
    Ok(ScratchLayout {
        y_offset,
        status_offset,
        validity_offset,
        bytes,
    })
}

#[cfg(any(test, feature = "cuda"))]
static NEXT_PREPARED_ID: AtomicU64 = AtomicU64::new(1);

unsafe fn plan_ref<'a>(plan: *const Arc<Plan>) -> Result<&'a Arc<Plan>> {
    plan.as_ref()
        .ok_or_else(|| Error::InvalidArgument("plan is null".into()))
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_proj_plan_create(
    options: *const PlanOptions,
    memory_budget_bytes: usize,
    retained_input_bytes: usize,
    memory_info: *mut CPreparationInfo,
    out: *mut *mut Arc<Plan>,
    error: *mut CError,
) -> u32 {
    call(error, || {
        if out.is_null() {
            return Err(Error::InvalidArgument("out plan pointer is null".into()));
        }
        *out = ptr::null_mut();
        let (mut owned, facts) = admit_preparation(
            memory_budget_bytes,
            retained_input_bytes,
            memory_info,
            |budget| {
                let o = options.as_ref().ok_or_else(|| {
                    budget.error(Error::InvalidArgument, format_args!("options is null"))
                })?;
                abi(o.abi_size, std::mem::size_of::<PlanOptions>(), "options")?;
                validate_plan_options(
                    o.dimensions,
                    o.always_xy,
                    o.allow_ballpark,
                    o.allow_network,
                    o.reserved,
                )?;
                let owned = budget.scoped(|| {
                    let plan = Plan::from_identities(
                        crate::lowering::CrsIdentity::from_epsg(o.source_epsg, budget)?,
                        crate::lowering::CrsIdentity::from_epsg(o.target_epsg, budget)?,
                    )?;
                    budget.boxed(budget.arc(plan)?)
                })?;
                Ok((owned, 0))
            },
        )?;
        Arc::get_mut(&mut owned)
            .expect("unpublished plan is uniquely owned")
            .preparation = facts;
        *out = Box::into_raw(owned);
        Ok(())
    })
}

fn validate_plan_options(
    dimensions: u32,
    always_xy: u32,
    allow_ballpark: u32,
    allow_network: u32,
    reserved: u32,
) -> Result<()> {
    if dimensions != 2
        || always_xy != 1
        || allow_ballpark != 0
        || allow_network != 0
        || reserved != 0
    {
        return Err(Error::Unsupported(
            "ABI v1 requires dimensions=2, always_xy=1, ballpark=0, network=0, reserved=0".into(),
        ));
    }
    Ok(())
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_proj_plan_create_crs(
    options: *const CrsPlanOptions,
    memory_budget_bytes: usize,
    retained_input_bytes: usize,
    memory_info: *mut CPreparationInfo,
    out: *mut *mut Arc<Plan>,
    error: *mut CError,
) -> u32 {
    call(error, || {
        if out.is_null() {
            return Err(Error::InvalidArgument("out plan pointer is null".into()));
        }
        *out = ptr::null_mut();
        let (mut owned, facts) = admit_preparation(
            memory_budget_bytes,
            retained_input_bytes,
            memory_info,
            |budget| {
                let o = options.as_ref().ok_or_else(|| {
                    budget.error(Error::InvalidArgument, format_args!("options is null"))
                })?;
                abi(o.abi_size, std::mem::size_of::<CrsPlanOptions>(), "options")?;
                validate_plan_options(
                    o.dimensions,
                    o.always_xy,
                    o.allow_ballpark,
                    o.allow_network,
                    0,
                )?;
                if o.allow_identity > 1 {
                    return Err(budget.error(
                        Error::Unsupported,
                        format_args!("allow_identity must be zero or one"),
                    ));
                }
                let source = super::resolution::text(o.source_crs, "source CRS")?;
                let target = super::resolution::text(o.target_crs, "target CRS")?;
                let borrowed = source
                    .len()
                    .checked_add(target.len())
                    .and_then(|n| n.checked_add(2))
                    .ok_or_else(crate::proj::crs::preparation::exhausted)?;
                let owned = budget.scoped(|| {
                    let source = crate::lowering::CrsIdentity::parse(source, budget)?;
                    let target = crate::lowering::CrsIdentity::parse(target, budget)?;
                    crate::lowering::CrsIdentity::admit_pair(&source, &target)?;
                    if o.allow_identity == 1
                        && source
                            .horizontal()?
                            .equivalent(target.horizontal()?, true)?
                    {
                        return Ok(None);
                    }
                    let plan = Plan::from_identities(source, target)?;
                    budget.boxed(budget.arc(plan)?).map(Some)
                })?;
                Ok((owned, borrowed))
            },
        )?;
        if let Some(plan) = owned.as_mut() {
            Arc::get_mut(plan)
                .expect("unpublished plan is uniquely owned")
                .preparation = facts;
        }
        *out = owned.map_or(ptr::null_mut(), Box::into_raw);
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_proj_plan_release(plan: *mut Arc<Plan>) {
    if !plan.is_null() {
        drop(Box::from_raw(plan));
    }
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_proj_plan_explain(
    plan: *const Arc<Plan>,
    buffer: *mut c_char,
    capacity: usize,
    required: *mut usize,
    error: *mut CError,
) -> u32 {
    call(error, || {
        write_json(plan_ref(plan)?.explain(), true, buffer, capacity, required)
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_proj_capabilities(
    buffer: *mut c_char,
    capacity: usize,
    required: *mut usize,
    error: *mut CError,
) -> u32 {
    call(error, || {
        write_string(&capabilities_json(), buffer, capacity, required)
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_proj_transform_host(
    plan: *const Arc<Plan>,
    io: *const CTransformIo,
    memory_budget_bytes: usize,
    retained_input_bytes: usize,
    memory_info: *mut CPreparationInfo,
    error: *mut CError,
) -> u32 {
    call(error, || {
        admit_preparation(
            memory_budget_bytes,
            retained_input_bytes,
            memory_info,
            |budget| {
                let p = plan_ref(plan)?;
                let v = validate_io(io)?;
                let raw = &*v.raw;

                let before = p.heap_bytes()?;
                let rows = product(
                    v.count,
                    std::mem::size_of::<RowStatus>() + usize::from(!raw.failure_causes.is_null()),
                )?;
                let workspace = budget.reserve(add(rows, p.host_working_bytes(v.count)?)?)?;
                let result: Result<()> = (|| {
                    let x = Buffer::from_raw(
                        raw.x.data.cast(),
                        raw.x.extent_bytes,
                        raw.x.offset_bytes,
                        raw.x.stride_bytes,
                        v.count,
                    )?;
                    let y = Buffer::from_raw(
                        raw.y.data.cast(),
                        raw.y.extent_bytes,
                        raw.y.offset_bytes,
                        raw.y.stride_bytes,
                        v.count,
                    )?;
                    let out_x = BufferMut::from_raw(
                        raw.out_x.data.cast(),
                        raw.out_x.extent_bytes,
                        raw.out_x.offset_bytes,
                        raw.out_x.stride_bytes,
                        v.count,
                    )?;
                    let out_y = BufferMut::from_raw(
                        raw.out_y.data.cast(),
                        raw.out_y.extent_bytes,
                        raw.out_y.offset_bytes,
                        raw.out_y.stride_bytes,
                        v.count,
                    )?;
                    let input_validity = if let Some(bitmap) = raw.input_validity.as_ref() {
                        Some(Validity::from_raw(
                            bitmap.data,
                            bitmap.extent_bytes,
                            bitmap.bit_offset,
                            v.count,
                        )?)
                    } else {
                        None
                    };
                    let output_validity = if let Some(bitmap) = raw.output_validity.as_mut() {
                        Some(ValidityMut::from_raw(
                            bitmap.data,
                            bitmap.extent_bytes,
                            bitmap.bit_offset,
                            v.count,
                        )?)
                    } else {
                        None
                    };
                    let mut contiguous_status = crate::proj::crs::preparation::vector(v.count)?;
                    contiguous_status.resize(v.count, RowStatus::Ok);
                    with_failure_causes(raw.failure_causes.as_ref(), v.count, |failures| {
                        p.transform_host(
                            x,
                            y,
                            out_x,
                            out_y,
                            input_validity,
                            output_validity,
                            &mut contiguous_status,
                            failures,
                        )
                    })?;
                    let status_ptr = raw.status.data.add(raw.status.offset_bytes);
                    for (i, s) in contiguous_status.iter().enumerate() {
                        *status_ptr.add(i * raw.status.stride_bytes) = *s as u8;
                    }
                    Ok(())
                })();
                workspace.finish(p.heap_bytes()?.saturating_sub(before))?;
                result?;
                Ok(((), 0))
            },
        )
        .map(|_| ())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_proj_prepare_cuda(
    plan: *const Arc<Plan>,
    context: usize,
    resource: *mut c_void,
    memory_budget_bytes: usize,
    retained_input_bytes: usize,
    memory_info: *mut CPreparationInfo,
    out: *mut *mut Prepared,
    error: *mut CError,
) -> u32 {
    if !out.is_null() {
        *out = ptr::null_mut();
    }
    call(error, || {
        admit_preparation::<()>(
            memory_budget_bytes,
            retained_input_bytes,
            memory_info,
            |budget| {
                if out.is_null() {
                    return Err(budget.error(
                        Error::InvalidArgument,
                        format_args!("out prepared pointer is null"),
                    ));
                }
                if context == 0 {
                    return Err(budget.error(
                        Error::InvalidArgument,
                        format_args!("an explicit CUDA context is required"),
                    ));
                }
                #[cfg(not(feature = "cuda"))]
                {
                    let _ = (plan, resource);
                    Err(budget.error(
                        Error::CudaUnavailable,
                        format_args!("library was built without the cuda feature"),
                    ))
                }
                #[cfg(feature = "cuda")]
                {
                    gpu::validate_context(context)?;
                    let p = plan_ref(plan)?;
                    budget.external(p.heap_bytes()?)?;
                    let value = budget.scoped(|| {
                        let resource = gpu::DeviceResource::retain(resource);
                        resource.admit(context)?;
                        let mut value = Prepared::from_plan(p, context, budget)?;
                        value.resource = resource;
                        for stage in &value.stages {
                            let _device = budget.reserve(gpu::preload_requested_bytes())?;
                            gpu::preload(stage, context, &value.resource)?;
                        }
                        let stages = budget.try_collect(value.stages.iter().enumerate().map(
                            |(index, stage)| {
                                budget.object([
                                    ("index", index.into()),
                                    ("method", stage.method.into()),
                                    ("direction", stage.direction.into()),
                                    (
                                        "argument_layout_version",
                                        stage.argument_layout_version.into(),
                                    ),
                                ])
                            },
                        ))?;
                        let stage_sequence = serde_json::Value::Array(stages);
                        let compiler_options =
                            budget.value(&["-O3", "--prec-div=true", "--prec-sqrt=true"])?;
                        let artifacts = budget.value(&p.explain().cuda_artifacts)?;
                        let identity = budget.object([
                            ("schema", budget.text("cugeo.proj.prepared.v1")?),
                            (
                                "semantic_fingerprint",
                                budget.text(&p.explain().semantic_fingerprint)?,
                            ),
                            ("backend", budget.text("cuda-c")?),
                            ("artifact_id", budget.text(p.explain().cuda_artifact)?),
                            (
                                "source_digest",
                                budget.text(env!("CUGEO_PROJ_CUDA_SOURCE_SHA256"))?,
                            ),
                            (
                                "cuda_architectures",
                                budget.text(env!("CUGEO_PROJ_CUDA_ARCHS"))?,
                            ),
                            ("compiler_options", compiler_options),
                            (
                                "argument_layout_version",
                                crate::ARGUMENT_LAYOUT_VERSION.into(),
                            ),
                            ("stage_sequence", stage_sequence),
                            ("cuda_artifacts", artifacts),
                        ])?;
                        let identity_bytes = budget.json_bytes(&identity)?;
                        let fingerprint =
                            budget.format(format_args!("{:x}", Sha256::digest(&identity_bytes)))?;
                        let preload = budget.object([
                            ("completed_during_preparation", true.into()),
                            (
                                "layouts",
                                budget.value(&["contiguous", "strided-validity"])?,
                            ),
                            ("batch_classes", budget.value(&["small", "normal"])?),
                            ("includes_status_merge", true.into()),
                        ])?;
                        let explain = budget.object([
                            ("schema", budget.text("cugeo.proj.prepared-explain.v1")?),
                            (
                                "semantic_fingerprint",
                                budget.cloned(&identity["semantic_fingerprint"])?,
                            ),
                            ("backend", budget.text("cuda-c")?),
                            ("artifact_id", budget.cloned(&identity["artifact_id"])?),
                            (
                                "artifact_fingerprint",
                                serde_json::Value::String(fingerprint),
                            ),
                            ("source_digest", budget.cloned(&identity["source_digest"])?),
                            (
                                "cuda_architectures",
                                budget.cloned(&identity["cuda_architectures"])?,
                            ),
                            (
                                "compiler_options",
                                budget.cloned(&identity["compiler_options"])?,
                            ),
                            (
                                "argument_layout_version",
                                crate::ARGUMENT_LAYOUT_VERSION.into(),
                            ),
                            (
                                "stage_sequence",
                                budget.cloned(&identity["stage_sequence"])?,
                            ),
                            (
                                "cuda_artifacts",
                                budget.cloned(&identity["cuda_artifacts"])?,
                            ),
                            ("context_bound", true.into()),
                            ("kernel_preload", preload),
                            ("preparation_allocation_count", value.stages.len().into()),
                            (
                                "preparation_allocated_bytes",
                                product(value.stages.len(), gpu::preload_requested_bytes())?.into(),
                            ),
                            ("preparation_wait_count", value.stages.len().into()),
                            ("preparation_host_to_device_transfer_bytes", 0.into()),
                            ("scratch_bytes", 0.into()),
                            (
                                "workspace_scratch",
                                budget.value(&p.explain().workspace_scratch)?,
                            ),
                        ])?;
                        value.explain = budget.json_string(&explain, true)?;
                        Ok(value)
                    })?;
                    *out = Box::into_raw(budget.boxed(value)?);
                    Ok(((), 0))
                }
            },
        )
        .map(|_| ())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_proj_prepared_explain(
    prepared: *const Prepared,
    buffer: *mut c_char,
    capacity: usize,
    required: *mut usize,
    error: *mut CError,
) -> u32 {
    call(error, || {
        let prepared = prepared
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("prepared is null".into()))?;
        write_string(&prepared.explain, buffer, capacity, required)
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_proj_prepared_release(p: *mut Prepared) {
    if !p.is_null() {
        drop(Box::from_raw(p));
    }
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_proj_workspace_create(
    prepared: *const Prepared,
    memory_budget_bytes: usize,
    retained_input_bytes: usize,
    memory_info: *mut CPreparationInfo,
    out: *mut *mut Workspace,
    error: *mut CError,
) -> u32 {
    cugeo_proj_workspace_create_for_count(
        prepared,
        0,
        memory_budget_bytes,
        retained_input_bytes,
        memory_info,
        out,
        error,
    )
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_proj_workspace_requested_bytes(
    workspace: *const Workspace,
    bytes: *mut usize,
    error: *mut CError,
) -> u32 {
    if !bytes.is_null() {
        *bytes = 0;
    }
    call(error, || {
        if bytes.is_null() || workspace.is_null() {
            return Err(Error::InvalidArgument("workspace/bytes is null".into()));
        }
        #[cfg(feature = "cuda")]
        {
            *bytes = (*workspace).scratch.bytes();
            Ok(())
        }
        #[cfg(not(feature = "cuda"))]
        Err(Error::CudaUnavailable(
            "library was built without the cuda feature".into(),
        ))
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_proj_workspace_create_for_count(
    prepared: *const Prepared,
    maximum_rows: usize,
    memory_budget_bytes: usize,
    retained_input_bytes: usize,
    memory_info: *mut CPreparationInfo,
    out: *mut *mut Workspace,
    error: *mut CError,
) -> u32 {
    if !out.is_null() {
        *out = ptr::null_mut();
    }
    call(error, || {
        admit_preparation::<()>(
            memory_budget_bytes,
            retained_input_bytes,
            memory_info,
            |budget| {
                let _ = budget;
                (|| {
                    #[cfg(not(feature = "cuda"))]
                    let _ = maximum_rows;
                    if prepared.is_null() || out.is_null() {
                        return Err(Error::InvalidArgument("prepared/out is null".into()));
                    }
                    *out = ptr::null_mut();
                    #[cfg(feature = "cuda")]
                    {
                        let prepared = &*prepared;
                        gpu::validate_context(prepared.context)?;
                        let layout =
                            scratch_layout(maximum_rows, prepared.plan.cuda_stage_count() == 2)?;
                        prepared.resource.admit(prepared.context)?;
                        let _device = budget.reserve(layout.bytes)?;
                        let scratch = prepared.resource.allocate(layout.bytes)?;
                        scratch.zero(
                            layout.validity_offset,
                            layout.bytes - layout.validity_offset,
                        )?;
                        let event = gpu::event_create()?;
                        *out = Box::into_raw(budget.boxed(Workspace {
                            event,
                            prepared_id: prepared.id,
                            context: prepared.context,
                            scratch,
                            maximum_rows,
                            busy: AtomicBool::new(false),
                            captured: AtomicBool::new(false),
                            stream: AtomicUsize::new(0),
                        })?);
                        Ok(())
                    }
                    #[cfg(not(feature = "cuda"))]
                    Err(Error::CudaUnavailable(
                        "library was built without the cuda feature".into(),
                    ))
                })()
                .map(|value| (value, 0))
            },
        )
        .map(|_| ())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_proj_workspace_release(w: *mut Workspace) {
    if !w.is_null() {
        #[cfg(feature = "cuda")]
        {
            let _ = finish(&mut *w, true);
            gpu::event_destroy((*w).event);
        }
        drop(Box::from_raw(w));
    }
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_proj_enqueue(
    prepared: *const Prepared,
    workspace: *mut Workspace,
    io: *const CTransformIo,
    stream: usize,
    out: *mut *mut Workspace,
    error: *mut CError,
) -> u32 {
    call(error, || {
        if prepared.is_null() || workspace.is_null() || out.is_null() {
            return Err(Error::InvalidArgument(
                "prepared/workspace/out is null".into(),
            ));
        }
        *out = ptr::null_mut();
        if (*workspace).prepared_id != (*prepared).id || (*workspace).context != (*prepared).context
        {
            return Err(Error::InvalidArgument(
                "workspace was created for a different prepared transform".into(),
            ));
        }
        let validated = validate_io(io)?;
        let stages = (*prepared).plan.cuda_stage_count();
        if stages == 2 && validated.count > (*workspace).maximum_rows {
            return Err(Error::Buffer(format!(
                "workspace capacity is {} rows, but enqueue requires {}; create it with cugeo_proj_workspace_create_for_count",
                (*workspace).maximum_rows, validated.count
            )));
        }
        #[cfg(feature = "cuda")]
        let captured = validate_cuda_binding(&*prepared, &*workspace, stream, &validated)?;
        if (*workspace)
            .busy
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return Err(Error::Busy);
        }
        #[cfg(feature = "cuda")]
        let launch = enqueue_cuda_stages(&*prepared, &*workspace, stream, &validated, captured)
            .map(|()| captured);
        #[cfg(not(feature = "cuda"))]
        let launch: Result<bool> = {
            let _ = (&validated, stream);
            Err(Error::CudaUnavailable(
                "library was built without the cuda feature".into(),
            ))
        };
        let captured = match launch {
            Ok(captured) => captured,
            Err(e) => {
                if validated.count == 0 {
                    (*workspace).busy.store(false, Ordering::Release);
                } else {
                    // A launch helper can report an error after it submitted
                    // earlier kernels. Preserve cleanup ownership and fall
                    // back to stream completion before this workspace can be
                    // reused.
                    (*workspace).captured.store(true, Ordering::Release);
                    (*workspace).stream.store(stream, Ordering::Release);
                    *out = workspace;
                }
                return Err(e);
            }
        };
        (*workspace).captured.store(captured, Ordering::Release);
        (*workspace).stream.store(stream, Ordering::Release);
        // The workspace reserves completion storage. Returning it as the
        // opaque execution handle avoids allocation on the hot enqueue path.
        *out = workspace;
        Ok(())
    })
}

/// Validate the context, stream, capture state and buffers of one enqueue for
/// every stage, and return whether the stream is capturing.
#[cfg(feature = "cuda")]
unsafe fn validate_cuda_binding(
    prepared: &Prepared,
    workspace: &Workspace,
    stream: usize,
    io: &ValidatedIo<'_>,
) -> Result<bool> {
    if let Some(bitmap) = (*io.raw).output_validity.as_ref() {
        validate_bitmap_words(
            bitmap.data as usize,
            bitmap.extent_bytes,
            bitmap.bit_offset,
            io.count,
        )?;
    }
    let stages = &prepared.stages;
    if stages.len() == 1 {
        return gpu::validate_enqueue(&stages[0], prepared.context, stream, io);
    }

    let raw = &*io.raw;
    let layout = scratch_layout(workspace.maximum_rows, true)?;
    if layout.bytes != workspace.scratch.bytes() {
        return Err(Error::InvalidArgument(
            "workspace scratch layout does not match its prepared capacity".into(),
        ));
    }
    let base = workspace.scratch.as_ptr().cast::<u8>();
    let scratch_x = CBuffer {
        abi_size: std::mem::size_of::<CBuffer>() as u32,
        reserved: 0,
        data: base.cast(),
        extent_bytes: layout.bytes,
        offset_bytes: 0,
        stride_bytes: std::mem::size_of::<f64>(),
        count: io.count,
    };
    let scratch_y = CBuffer {
        offset_bytes: layout.y_offset,
        ..scratch_x
    };
    let scratch_status = CStatus {
        abi_size: std::mem::size_of::<CStatus>() as u32,
        reserved: 0,
        data: base,
        extent_bytes: layout.bytes,
        offset_bytes: layout.status_offset,
        stride_bytes: 1,
        count: io.count,
    };
    let mut intermediate_validity = CBitmap {
        abi_size: std::mem::size_of::<CBitmap>() as u32,
        reserved: 0,
        data: base,
        extent_bytes: layout.bytes,
        bit_offset: layout.validity_offset * 8,
        count: io.count,
    };
    let first_io = CTransformIo {
        abi_size: std::mem::size_of::<CTransformIo>() as u32,
        reserved: 0,
        x: raw.x,
        y: raw.y,
        out_x: scratch_x,
        out_y: scratch_y,
        input_validity: raw.input_validity,
        output_validity: &mut intermediate_validity,
        status: scratch_status,
        failure_causes: ptr::null_mut(),
    };
    let first = ValidatedIo {
        raw: &first_io,
        count: io.count,
        _lifetime: std::marker::PhantomData,
    };
    let second_io = CTransformIo {
        abi_size: std::mem::size_of::<CTransformIo>() as u32,
        reserved: 0,
        x: scratch_x,
        y: scratch_y,
        out_x: raw.out_x,
        out_y: raw.out_y,
        input_validity: &intermediate_validity,
        output_validity: raw.output_validity,
        status: raw.status,
        // Validation checks the caller's cause buffer against the context here;
        // enqueue writes it after the status merge.
        failure_causes: raw.failure_causes,
    };
    let second = ValidatedIo {
        raw: &second_io,
        count: io.count,
        _lifetime: std::marker::PhantomData,
    };
    let first_capture = gpu::validate_enqueue(&stages[0], prepared.context, stream, &first)?;
    let second_capture = gpu::validate_enqueue(&stages[1], prepared.context, stream, &second)?;
    if first_capture != second_capture {
        return Err(Error::Capture(
            "CUDA stream capture state changed during composed validation".into(),
        ));
    }
    Ok(first_capture)
}

/// Launch every stage of an enqueue that [`validate_cuda_binding`] accepted,
/// which returned `captured`.
#[cfg(feature = "cuda")]
unsafe fn enqueue_cuda_stages(
    prepared: &Prepared,
    workspace: &Workspace,
    stream: usize,
    io: &ValidatedIo<'_>,
    captured: bool,
) -> Result<()> {
    let stages = &prepared.stages;
    if stages.len() == 1 {
        return gpu::launch(
            &stages[0],
            workspace.event,
            stream,
            io,
            captured,
            true,
            false,
        );
    }

    let raw = &*io.raw;
    let layout = scratch_layout(workspace.maximum_rows, true)?;
    if layout.bytes != workspace.scratch.bytes() {
        return Err(Error::InvalidArgument(
            "workspace scratch layout does not match its prepared capacity".into(),
        ));
    }
    let base = workspace.scratch.as_ptr().cast::<u8>();
    let scratch_x = CBuffer {
        abi_size: std::mem::size_of::<CBuffer>() as u32,
        reserved: 0,
        data: base.cast(),
        extent_bytes: layout.bytes,
        offset_bytes: 0,
        stride_bytes: std::mem::size_of::<f64>(),
        count: io.count,
    };
    let scratch_y = CBuffer {
        offset_bytes: layout.y_offset,
        ..scratch_x
    };
    let scratch_status = CStatus {
        abi_size: std::mem::size_of::<CStatus>() as u32,
        reserved: 0,
        data: base,
        extent_bytes: layout.bytes,
        offset_bytes: layout.status_offset,
        stride_bytes: 1,
        count: io.count,
    };
    let mut intermediate_validity = CBitmap {
        abi_size: std::mem::size_of::<CBitmap>() as u32,
        reserved: 0,
        data: base,
        extent_bytes: layout.bytes,
        bit_offset: layout.validity_offset * 8,
        count: io.count,
    };
    let first_io = CTransformIo {
        abi_size: std::mem::size_of::<CTransformIo>() as u32,
        reserved: 0,
        x: raw.x,
        y: raw.y,
        out_x: scratch_x,
        out_y: scratch_y,
        input_validity: raw.input_validity,
        output_validity: &mut intermediate_validity,
        status: scratch_status,
        failure_causes: ptr::null_mut(),
    };
    let first = ValidatedIo {
        raw: &first_io,
        count: io.count,
        _lifetime: std::marker::PhantomData,
    };
    let second_io = CTransformIo {
        abi_size: std::mem::size_of::<CTransformIo>() as u32,
        reserved: 0,
        x: scratch_x,
        y: scratch_y,
        out_x: raw.out_x,
        out_y: raw.out_y,
        input_validity: &intermediate_validity,
        output_validity: raw.output_validity,
        status: raw.status,
        failure_causes: ptr::null_mut(),
    };
    let second = ValidatedIo {
        raw: &second_io,
        count: io.count,
        _lifetime: std::marker::PhantomData,
    };

    gpu::launch(
        &stages[0],
        ptr::null_mut(),
        stream,
        &first,
        captured,
        false,
        false,
    )?;
    gpu::launch(
        &stages[1],
        ptr::null_mut(),
        stream,
        &second,
        captured,
        false,
        true,
    )?;
    gpu::merge_statuses(
        base.add(layout.status_offset),
        1,
        raw.status.data.add(raw.status.offset_bytes),
        raw.status.stride_bytes,
        io.count,
        prepared.context,
        stream,
    )?;
    let (causes, causes_stride) = raw
        .failure_causes
        .as_ref()
        .map_or((ptr::null_mut(), 0), |causes| {
            (causes.data.add(causes.offset_bytes), causes.stride_bytes)
        });
    gpu::finalize_statuses(
        raw.status.data.add(raw.status.offset_bytes),
        raw.status.stride_bytes,
        causes,
        causes_stride,
        io.count,
        prepared.context,
        stream,
    )?;
    if !captured {
        gpu::event_record(workspace.event, stream)?;
    }
    Ok(())
}

#[cfg(feature = "cuda")]
unsafe fn finish(execution: &mut Workspace, wait: bool) -> Result<bool> {
    if !execution.busy.load(Ordering::Acquire) {
        return Ok(true);
    }
    let captured = execution.captured.load(Ordering::Acquire);
    let done = if captured && wait {
        gpu::stream_wait(execution.stream.load(Ordering::Acquire))?;
        true
    } else if captured {
        gpu::stream_query(execution.stream.load(Ordering::Acquire))?
    } else if wait {
        gpu::event_wait(execution.event)?;
        true
    } else {
        gpu::event_query(execution.event)?
    };
    Ok(done)
}

#[cfg(not(feature = "cuda"))]
unsafe fn finish(_execution: &mut Workspace, _wait: bool) -> Result<bool> {
    Err(Error::CudaUnavailable(
        "library was built without the cuda feature".into(),
    ))
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_proj_execution_query(
    execution: *mut Workspace,
    complete: *mut i32,
    error: *mut CError,
) -> u32 {
    call(error, || {
        if complete.is_null() {
            return Err(Error::InvalidArgument("complete is null".into()));
        }
        let e = execution
            .as_mut()
            .ok_or_else(|| Error::InvalidArgument("execution is null".into()))?;
        *complete = finish(e, false)? as i32;
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_proj_execution_wait(
    execution: *mut Workspace,
    error: *mut CError,
) -> u32 {
    call(error, || {
        let e = execution
            .as_mut()
            .ok_or_else(|| Error::InvalidArgument("execution is null".into()))?;
        finish(e, true)?;
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_proj_execution_release(execution: *mut Workspace) {
    if !execution.is_null() {
        // Synchronization can report an asynchronous CUDA failure after the
        // submitted work has settled. Release still has to end execution
        // ownership so callers can tear down retained buffers and workspaces.
        let _ = finish(&mut *execution, true);
        (*execution).captured.store(false, Ordering::Release);
        (*execution).stream.store(0, Ordering::Release);
        (*execution).busy.store(false, Ordering::Release);
    }
}

#[cfg(test)]
#[allow(clippy::items_after_test_module)]
mod tests {
    use super::*;
    use crate::ffi::common::Code;
    use crate::ffi::geocentric::*;
    #[cfg(not(feature = "cuda"))]
    use crate::ffi::helmert::*;
    use std::ffi::CString;

    #[test]
    fn prepared_convergence_consumes_facts_without_runtime_selection_or_allocations() {
        for zone in [1_u32, 31, 60] {
            for south in [false, true] {
                let epsg = (if south { 32700 } else { 32600 }) + zone;
                for (source, target) in [(4326, epsg), (epsg, 4326)] {
                    let plan = Arc::new(Plan::from_epsg(source, target, None).unwrap());
                    let prepared =
                        Prepared::from_plan(&plan, 42, &Preparation::new(None, 0).unwrap())
                            .unwrap();
                    drop(plan);
                    let before = crate::cuda_arguments::runtime_selection_queries();
                    let (result, allocations) =
                        crate::test_allocations::allocations(|| prepared.convergence());
                    let (parameters, context) = result.unwrap();
                    assert_eq!(context, 42);
                    assert_eq!(
                        (u32::from(parameters.zone), parameters.south),
                        (zone, south)
                    );
                    // Native enqueue consumes resolved arithmetic without runtime selection or allocation.
                    assert_eq!(crate::cuda_arguments::runtime_selection_queries(), before);
                    assert_eq!(allocations, 0);
                }
            }
        }
    }

    #[test]
    fn prepared_convergence_rejects_unrelated_and_composed_plans() {
        for (source, target) in [(4326, 3857), (32631, 32731)] {
            let plan = Arc::new(Plan::from_epsg(source, target, None).unwrap());
            let prepared =
                Prepared::from_plan(&plan, 42, &Preparation::new(None, 0).unwrap()).unwrap();
            assert!(matches!(prepared.convergence(), Err(Error::Unsupported(_))));
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn fixed_utm_export_preserves_runtime_arithmetic_errors_without_a_device() {
        let plan = Arc::new(Plan::from_epsg(4326, 32631, None).unwrap());
        let mut descriptor: DeviceUtmDescriptor = unsafe { std::mem::zeroed() };
        descriptor.abi_size = std::mem::size_of::<DeviceUtmDescriptor>() as u32;
        descriptor.api_version = 4;
        let status = unsafe {
            cugeo_proj_experimental_device_utm_export(&plan, &mut descriptor, ptr::null_mut())
        };
        match crate::UtmProfile::current() {
            Ok(profile) => {
                assert_eq!(status, Code::Success as u32);
                assert_eq!(descriptor.arithmetic_profile, profile as u32);
            }
            Err(error) => {
                assert_eq!(plan.cuda_stages().err(), Some(error));
                assert_eq!(status, Code::Unsupported as u32);
                assert_eq!(descriptor.abi_size, 0);
            }
        }
    }

    #[cfg(not(feature = "cuda"))]
    #[test]
    fn execution_release_clears_ownership_after_wait_failure() {
        let mut workspace = Workspace {
            event: ptr::null_mut(),
            prepared_id: 1,
            context: 2,
            maximum_rows: 0,
            busy: AtomicBool::new(true),
            captured: AtomicBool::new(true),
            stream: AtomicUsize::new(3),
        };

        unsafe { cugeo_proj_execution_release(&mut workspace) };

        assert!(!workspace.busy.load(Ordering::Acquire));
        assert!(!workspace.captured.load(Ordering::Acquire));
        assert_eq!(workspace.stream.load(Ordering::Acquire), 0);
    }

    fn buffer(values: &mut [f64]) -> CBuffer {
        CBuffer {
            abi_size: std::mem::size_of::<CBuffer>() as u32,
            reserved: 0,
            data: values.as_mut_ptr().cast(),
            extent_bytes: std::mem::size_of_val(values),
            offset_bytes: 0,
            stride_bytes: 8,
            count: values.len(),
        }
    }

    fn status(values: &mut [u8]) -> CStatus {
        CStatus {
            abi_size: std::mem::size_of::<CStatus>() as u32,
            reserved: 0,
            data: values.as_mut_ptr(),
            extent_bytes: values.len(),
            offset_bytes: 0,
            stride_bytes: 1,
            count: values.len(),
        }
    }

    fn error() -> CError {
        CError {
            abi_size: std::mem::size_of::<CError>() as u32,
            code: 0,
            message: [0; 512],
        }
    }

    #[test]
    fn explanation_transport_uses_caller_storage_and_preserves_guards() {
        fn transport(
            mut query: impl FnMut(*mut c_char, usize, *mut usize) -> u32,
        ) -> serde_json::Value {
            let mut required = 0;
            let (code, allocations) =
                crate::test_allocations::allocations(|| query(ptr::null_mut(), 0, &mut required));
            assert_eq!(code, Code::Success as u32);
            assert!(required > 1);
            assert_eq!(
                allocations, 0,
                "explanation transports borrow their metadata without owned JSON storage"
            );
            let mut backing = vec![0x5a_u8; required + 2];
            assert_eq!(
                query(
                    unsafe { backing.as_mut_ptr().add(1).cast() },
                    required - 1,
                    &mut required
                ),
                Code::Buffer as u32
            );
            assert!(backing.iter().all(|byte| *byte == 0x5a));
            let (code, allocations) = crate::test_allocations::allocations(|| {
                query(
                    unsafe { backing.as_mut_ptr().add(1).cast() },
                    required,
                    &mut required,
                )
            });
            assert_eq!(code, Code::Success as u32);
            assert_eq!(allocations, 0);
            assert_eq!(
                (backing[0], backing[required], backing[required + 1]),
                (0x5a, 0, 0x5a)
            );
            serde_json::from_slice(&backing[1..required]).unwrap()
        }
        let options = PlanOptions {
            abi_size: std::mem::size_of::<PlanOptions>() as u32,
            source_epsg: 4326,
            target_epsg: 3857,
            dimensions: 2,
            always_xy: 1,
            allow_ballpark: 0,
            allow_network: 0,
            reserved: 0,
        };
        let mut plan = ptr::null_mut();
        let mut failure = error();
        assert_eq!(
            unsafe {
                cugeo_proj_plan_create(
                    &options,
                    0,
                    0,
                    std::ptr::null_mut(),
                    &mut plan,
                    &mut failure,
                )
            },
            0
        );
        let value = transport(|buffer, capacity, required| unsafe {
            cugeo_proj_plan_explain(plan, buffer, capacity, required, &mut failure)
        });
        assert_eq!(value["source_crs"], "EPSG:4326");
        assert_eq!(value["target_crs"], "EPSG:3857");
        unsafe { cugeo_proj_plan_release(plan) };
        use crate::ffi::resolution::{
            cugeo_proj_resolution_create, cugeo_proj_resolution_explain,
            cugeo_proj_resolution_release,
        };
        let mut resolution = ptr::null_mut();
        assert_eq!(
            unsafe {
                cugeo_proj_resolution_create(
                    c"{\"source\":\"EPSG:4326\",\"target\":\"EPSG:3857\"}".as_ptr(),
                    0,
                    0,
                    std::ptr::null_mut(),
                    &mut resolution,
                    &mut failure,
                )
            },
            0
        );
        let value = transport(|buffer, capacity, required| unsafe {
            cugeo_proj_resolution_explain(resolution, buffer, capacity, required, &mut failure)
        });
        assert_eq!(value["resolution"]["source"], "EPSG:4326");
        assert_eq!(value["resolution"]["target"], "EPSG:3857");
        assert_eq!(value["drift"], serde_json::json!([]));
        unsafe { cugeo_proj_resolution_release(resolution) };
    }

    #[cfg(not(feature = "cuda"))]
    #[test]
    fn cuda_stubs_do_not_write_through_an_invalid_error_abi() {
        let mut invalid = CError {
            abi_size: 0,
            code: 73,
            message: [0; 512],
        };
        invalid.message[0] = b'x' as c_char;
        assert_eq!(
            unsafe { cugeo_proj_helmert_completion_wait_v1(0, &mut invalid) },
            Code::Invalid as u32
        );
        assert_eq!(invalid.code, 73);
        assert_eq!(invalid.message[0], b'x' as c_char);
    }

    #[test]
    fn crs_string_constructor_is_an_additive_c_entry_point() {
        let source = CString::new("epsg:32631").unwrap();
        let target = CString::new("EPSG:3857").unwrap();
        let options = CrsPlanOptions {
            abi_size: std::mem::size_of::<CrsPlanOptions>() as u32,
            source_crs: source.as_ptr(),
            target_crs: target.as_ptr(),
            dimensions: 2,
            always_xy: 1,
            allow_ballpark: 0,
            allow_network: 0,
            allow_identity: 0,
        };
        let mut plan = ptr::null_mut();
        let mut error = error();
        assert_eq!(
            unsafe {
                cugeo_proj_plan_create_crs(
                    &options,
                    0,
                    0,
                    std::ptr::null_mut(),
                    &mut plan,
                    &mut error,
                )
            },
            0
        );
        assert!(!plan.is_null());
        unsafe { cugeo_proj_plan_release(plan) };
    }

    #[test]
    fn c_abi_rejects_metadata_aliases_and_allows_exact_validity_alias() {
        let plan = Arc::new(Plan::from_epsg(4326, 32631, None).unwrap());
        let plan = &plan as *const Arc<Plan>;
        let mut x = [3.0, 4.0];
        let mut y = [0.0, 1.0];
        let mut out_x = [0.0; 2];
        let mut out_y = [0.0; 2];
        let mut statuses = [0u8; 2];
        let mut bits = [0b0000_0011u8, 0u8];
        let mut input_validity = CBitmap {
            abi_size: std::mem::size_of::<CBitmap>() as u32,
            reserved: 0,
            data: bits.as_mut_ptr(),
            extent_bytes: bits.len(),
            bit_offset: 0,
            count: 2,
        };
        let mut output_validity = input_validity;
        let mut io = CTransformIo {
            abi_size: std::mem::size_of::<CTransformIo>() as u32,
            reserved: 0,
            x: buffer(&mut x),
            y: buffer(&mut y),
            out_x: buffer(&mut out_x),
            out_y: buffer(&mut out_y),
            input_validity: &input_validity,
            output_validity: &mut output_validity,
            status: status(&mut statuses),
            failure_causes: ptr::null_mut(),
        };
        let mut error = error();
        assert_eq!(
            unsafe { cugeo_proj_transform_host(plan, &io, 0, 0, std::ptr::null_mut(), &mut error) },
            0
        );

        io.status.data = io.x.data.cast();
        io.status.extent_bytes = io.x.extent_bytes;
        assert_eq!(
            unsafe { cugeo_proj_transform_host(plan, &io, 0, 0, std::ptr::null_mut(), &mut error) },
            Code::Buffer as u32
        );
        io.status = status(&mut statuses);

        input_validity.data = io.x.data.cast();
        input_validity.extent_bytes = io.x.extent_bytes;
        io.input_validity = &input_validity;
        assert_eq!(
            unsafe { cugeo_proj_transform_host(plan, &io, 0, 0, std::ptr::null_mut(), &mut error) },
            Code::Buffer as u32
        );

        input_validity.data = bits.as_mut_ptr();
        input_validity.extent_bytes = bits.len();
        output_validity = input_validity;
        output_validity.bit_offset = 1;
        io.input_validity = &input_validity;
        io.output_validity = &mut output_validity;
        assert_eq!(
            unsafe { cugeo_proj_transform_host(plan, &io, 0, 0, std::ptr::null_mut(), &mut error) },
            Code::Buffer as u32
        );

        output_validity.bit_offset = 0;
        output_validity.data = usize::MAX as *mut u8;
        output_validity.extent_bytes = 1;
        io.input_validity = ptr::null();
        io.output_validity = &mut output_validity;
        assert_eq!(
            unsafe { cugeo_proj_transform_host(plan, &io, 0, 0, std::ptr::null_mut(), &mut error) },
            Code::Buffer as u32
        );
    }

    #[test]
    fn geocentric_host_surface_is_typed_three_dimensional_and_status_preserving() {
        let forward_options = GeocentricPlanOptionsV1 {
            abi_size: std::mem::size_of::<GeocentricPlanOptionsV1>() as u32,
            profile: 1,
            direction: 0,
            dimensions: 3,
            always_xy: 1,
            allow_ballpark: 0,
            allow_network: 0,
            reserved: 0,
        };
        let mut forward = GeocentricPlanV1::exact(1, 1);
        let mut error = error();
        assert_eq!(
            unsafe {
                cugeo_proj_geocentric_plan_create_v1(&forward_options, &mut forward, &mut error)
            },
            Code::Success as u32
        );
        assert_eq!(forward, GeocentricPlanV1::exact(1, 0));

        let mut longitude = [0.0, 90.0, 0.0, 0.0, f64::NAN, 45.0];
        let mut latitude = [0.0, 0.0, 90.0, 91.0, 0.0, 45.0];
        let mut height = [0.0; 6];
        let mut out_x = [0.0; 6];
        let mut out_y = [0.0; 6];
        let mut out_z = [0.0; 6];
        let mut statuses = [99u8; 6];
        let mut validity_bits = [0b0001_1111u8];
        let mut output_bits = [0b1100_0000u8];
        let validity = CBitmap {
            abi_size: std::mem::size_of::<CBitmap>() as u32,
            reserved: 0,
            data: validity_bits.as_mut_ptr(),
            extent_bytes: validity_bits.len(),
            bit_offset: 0,
            count: longitude.len(),
        };
        let mut output_validity = CBitmap {
            data: output_bits.as_mut_ptr(),
            extent_bytes: output_bits.len(),
            ..validity
        };
        let io = CGeocentricIoV1 {
            abi_size: std::mem::size_of::<CGeocentricIoV1>() as u32,
            reserved: 0,
            x: buffer(&mut longitude),
            y: buffer(&mut latitude),
            z: buffer(&mut height),
            out_x: buffer(&mut out_x),
            out_y: buffer(&mut out_y),
            out_z: buffer(&mut out_z),
            input_validity: &validity,
            output_validity: &mut output_validity,
            status: status(&mut statuses),
        };
        assert_eq!(
            unsafe { cugeo_proj_geocentric_transform_host_v1(&forward, &io, &mut error) },
            Code::Success as u32
        );
        assert_eq!(
            statuses,
            [
                RowStatus::Ok as u8,
                RowStatus::Ok as u8,
                RowStatus::Ok as u8,
                RowStatus::OutOfDomain as u8,
                RowStatus::InvalidInput as u8,
                RowStatus::NullInput as u8,
            ]
        );
        assert_eq!(output_bits[0] & 0b0011_1111, 0b0001_1111);
        assert!((out_x[0] - 6378137.0).abs() < 1.0e-9);
        assert!(out_y[0].abs() < 1.0e-9 && out_z[0].abs() < 1.0e-9);
        assert!(out_x[1].abs() < 1.0e-9);
        assert!((out_y[1] - 6378137.0).abs() < 1.0e-9);
        assert!((out_z[2] - 6356752.314245179).abs() < 1.0e-6);
        for row in 3..6 {
            assert!(out_x[row].is_nan() && out_y[row].is_nan() && out_z[row].is_nan());
        }

        let inverse_options = GeocentricPlanOptionsV1 {
            direction: 1,
            ..forward_options
        };
        let mut inverse = forward;
        assert_eq!(
            unsafe {
                cugeo_proj_geocentric_plan_create_v1(&inverse_options, &mut inverse, &mut error)
            },
            Code::Success as u32
        );
        let mut ecef_x = out_x[..3].to_vec();
        let mut ecef_y = out_y[..3].to_vec();
        let mut ecef_z = out_z[..3].to_vec();
        let mut recovered_lon = [0.0; 3];
        let mut recovered_lat = [0.0; 3];
        let mut recovered_height = [0.0; 3];
        let mut inverse_status = [99u8; 3];
        let inverse_io = CGeocentricIoV1 {
            abi_size: std::mem::size_of::<CGeocentricIoV1>() as u32,
            reserved: 0,
            x: buffer(&mut ecef_x),
            y: buffer(&mut ecef_y),
            z: buffer(&mut ecef_z),
            out_x: buffer(&mut recovered_lon),
            out_y: buffer(&mut recovered_lat),
            out_z: buffer(&mut recovered_height),
            input_validity: ptr::null(),
            output_validity: ptr::null_mut(),
            status: status(&mut inverse_status),
        };
        assert_eq!(
            unsafe { cugeo_proj_geocentric_transform_host_v1(&inverse, &inverse_io, &mut error) },
            Code::Success as u32
        );
        assert_eq!(inverse_status, [RowStatus::Ok as u8; 3]);
        for row in 0..3 {
            assert!((recovered_longitude(row, &recovered_lon) - longitude[row]).abs() < 1.0e-12);
            assert!((recovered_lat[row] - latitude[row]).abs() < 1.0e-12);
            assert!(recovered_height[row].abs() < 1.0e-6);
        }

        let mut required = 0;
        assert_eq!(
            unsafe {
                cugeo_proj_geocentric_plan_explain_v1(
                    &forward,
                    ptr::null_mut(),
                    0,
                    &mut required,
                    &mut error,
                )
            },
            Code::Success as u32
        );
        let mut explain = vec![0u8; required];
        assert_eq!(
            unsafe {
                cugeo_proj_geocentric_plan_explain_v1(
                    &forward,
                    explain.as_mut_ptr().cast(),
                    explain.len(),
                    &mut required,
                    &mut error,
                )
            },
            Code::Success as u32
        );
        let explain = std::str::from_utf8(&explain[..explain.len() - 1]).unwrap();
        assert!(explain.contains("EPSG:9602"));
        assert!(explain.contains("semantic_fingerprint"));
    }

    fn recovered_longitude(row: usize, values: &[f64]) -> f64 {
        if row == 2 {
            0.0
        } else {
            values[row]
        }
    }
}
