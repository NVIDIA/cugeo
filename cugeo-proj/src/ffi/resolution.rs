// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::common::{call, prepared, write_json, write_string, CError, CPreparationInfo};
use super::descriptors::{
    validate_io_3d, validate_io_3d_outputs, with_failure_causes, CTransformIo3d,
};
use crate::proj::crs::preparation::{self, HeapStorage};
use crate::resolution::{
    AreaOfInterest, AxisOrder, EpochChoice, Executor, GridDigest, HostTransform, OperationPin,
    RecordDifference, Resolution, ResolutionRequest, ResolvedOperationRecord, ResourceDirectory,
    RowFailure,
};
use crate::{Buffer, BufferMut, Error, Plan, Result, RowStatus, Validity, ValidityMut};
use serde::Deserialize;
use std::ffi::{c_char, CStr};
use std::sync::{Arc, Mutex};

pub struct ResolutionHandle {
    pub(super) resolution: Resolution,
    drift: Vec<RecordDifference>,
    /// Grid digests of the loaded record, which device preparation verifies.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(super) record_grids: Option<Vec<GridDigest>>,
}

pub struct HostTransformHandle(Mutex<HostTransform>);

preparation::json_struct! {
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RequestJson {
    source: String,
    target: String,
    #[serde(default)]
    area_of_interest: Option<[f64; 4]>,
    #[serde(default)]
    resource_directory: Option<String>,
    #[serde(default)]
    pin: Option<OperationPin>,
    #[serde(default)]
    epoch: Option<EpochChoice>,
}
}

pub(super) unsafe fn text<'a>(value: *const c_char, name: &str) -> Result<&'a str> {
    if value.is_null() {
        return Err(Error::InvalidArgument(format!("{name} is null")));
    }
    CStr::from_ptr(value)
        .to_str()
        .map_err(|_| Error::InvalidArgument(format!("{name} is not UTF-8")))
}

pub(super) unsafe fn store<T>(out: *mut *mut T, value: T) -> Result<()> {
    if out.is_null() {
        return Err(Error::InvalidArgument(
            "output handle pointer is null".into(),
        ));
    }
    *out = Box::into_raw(Box::new(value));
    Ok(())
}

pub(super) unsafe fn handle<'a, T>(value: *const T, name: &str) -> Result<&'a T> {
    value
        .as_ref()
        .ok_or_else(|| Error::InvalidArgument(format!("{name} is null")))
}

/// Resolve a JSON request. See `cugeo/proj/resolution.h` for its fields.
#[no_mangle]
pub unsafe extern "C" fn cugeo_proj_resolution_create(
    request: *const c_char,
    memory_budget_bytes: usize,
    retained_input_bytes: usize,
    memory_info: *mut CPreparationInfo,
    out: *mut *mut ResolutionHandle,
    error: *mut CError,
) -> u32 {
    call(error, || {
        if out.is_null() {
            return Err(Error::InvalidArgument(
                "output handle pointer is null".into(),
            ));
        }
        *out = std::ptr::null_mut();
        let (mut owned, facts) = prepared(
            memory_budget_bytes,
            retained_input_bytes,
            memory_info,
            |budget| {
                let input = text(request, "request")?;
                let borrowed = input.len() + 1;
                let owned = budget.scoped_with(
                    || {
                        let (request, _) = preparation::parse_json::<RequestJson>(
                            input,
                            "resolution request",
                            budget,
                        )?;
                        let area_of_interest = request
                            .area_of_interest
                            .map(|[west, south, east, north]| {
                                AreaOfInterest::new(west, south, east, north)
                            })
                            .transpose()?;
                        let resources = request
                            .resource_directory
                            .as_deref()
                            .map(|path| {
                                ResourceDirectory::new_in(std::path::Path::new(path), budget)
                            })
                            .transpose()?;
                        let resolution = crate::resolution::resolve_in(
                            &ResolutionRequest {
                                preparation: None,
                                source: &request.source,
                                target: &request.target,
                                area_of_interest,
                                resources: resources.as_ref(),
                                pin: request.pin.as_ref(),
                                epoch: request.epoch,
                            },
                            budget,
                        )?;
                        budget.boxed(ResolutionHandle {
                            resolution,
                            drift: Vec::new(),
                            record_grids: None,
                        })
                    },
                    |owned| {
                        owned
                            .resolution
                            .heap_bytes()?
                            .checked_add(std::mem::size_of::<ResolutionHandle>())
                            .ok_or_else(preparation::exhausted)
                    },
                )?;
                Ok((owned, borrowed))
            },
        )?;
        owned.resolution.preparation = facts;
        *out = Box::into_raw(owned);
        Ok(())
    })
}

/// Load a resolved-operation record. `resource_directory` may be null.
#[no_mangle]
pub unsafe extern "C" fn cugeo_proj_resolution_load_record(
    record: *const c_char,
    resource_directory: *const c_char,
    out: *mut *mut ResolutionHandle,
    error: *mut CError,
) -> u32 {
    call(error, || {
        let record: ResolvedOperationRecord = serde_json::from_str(text(record, "record")?)
            .map_err(|error| {
                Error::InvalidArgument(format!("resolved-operation record: {error}"))
            })?;
        let resources = if resource_directory.is_null() {
            None
        } else {
            Some(ResourceDirectory::new(text(
                resource_directory,
                "resource directory",
            )?)?)
        };
        let record_grids = record.grids.clone();
        let loaded = record.load(resources.as_ref())?;
        store(
            out,
            ResolutionHandle {
                resolution: loaded.resolution,
                drift: loaded.drift,
                record_grids: Some(record_grids),
            },
        )
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_proj_resolution_explain(
    resolution: *const ResolutionHandle,
    buffer: *mut c_char,
    capacity: usize,
    required: *mut usize,
    error: *mut CError,
) -> u32 {
    call(error, || {
        let handle = handle(resolution, "resolution")?;
        #[derive(serde::Serialize)]
        struct Explanation<'a> {
            drift: &'a [RecordDifference],
            resolution: &'a Resolution,
        }
        write_json(
            &Explanation {
                drift: &handle.drift,
                resolution: &handle.resolution,
            },
            false,
            buffer,
            capacity,
            required,
        )
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_proj_resolution_record(
    resolution: *const ResolutionHandle,
    buffer: *mut c_char,
    capacity: usize,
    required: *mut usize,
    error: *mut CError,
) -> u32 {
    call(error, || {
        let record = handle(resolution, "resolution")?.resolution.record()?;
        write_string(
            &serde_json::to_string(&record).expect("serialize record"),
            buffer,
            capacity,
            required,
        )
    })
}

/// Write 3 when the source and target CRSs both have three ordinates, and 2
/// otherwise.
#[no_mangle]
pub unsafe extern "C" fn cugeo_proj_resolution_dimensions(
    resolution: *const ResolutionHandle,
    dimensions: *mut u32,
    error: *mut CError,
) -> u32 {
    call(error, || {
        let resolution = &handle(resolution, "resolution")?.resolution;
        let dimensions = dimensions
            .as_mut()
            .ok_or_else(|| Error::InvalidArgument("dimensions pointer is null".into()))?;
        *dimensions = if resolution.is_three_dimensional() {
            3
        } else {
            2
        };
        Ok(())
    })
}

/// Write the executor of the selected operation in `axis_order`:
/// 1 for a projection plan, 2 for a route.
#[no_mangle]
pub unsafe extern "C" fn cugeo_proj_resolution_executor(
    resolution: *const ResolutionHandle,
    axis_order: u32,
    memory_budget_bytes: usize,
    retained_input_bytes: usize,
    memory_info: *mut CPreparationInfo,
    executor: *mut u32,
    error: *mut CError,
) -> u32 {
    call(error, || {
        let (selected, _) = prepared(
            memory_budget_bytes,
            retained_input_bytes,
            memory_info,
            |budget| {
                let axis_order = axis_order_value(axis_order)?;
                let resolution = &handle(resolution, "resolution")?.resolution;
                if executor.is_null() {
                    return Err(budget.error(
                        Error::InvalidArgument,
                        format_args!("executor pointer is null"),
                    ));
                }
                let selected = budget.scoped(|| resolution.executor_in(axis_order, budget))?;
                Ok((selected, resolution.heap_bytes()?))
            },
        )?;
        if memory_budget_bytes != 0 && !memory_info.is_null() {
            (*memory_info).external_retained_bytes = 0;
        }
        *executor = match selected {
            Executor::ProjectionPlan => EXECUTOR_PROJECTION_PLAN,
            Executor::Route => EXECUTOR_ROUTE,
        };
        Ok(())
    })
}

/// Create the two-dimensional projection plan that executes the selected
/// operation.
#[no_mangle]
pub unsafe extern "C" fn cugeo_proj_plan_create_resolution(
    resolution: *const ResolutionHandle,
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
        *out = std::ptr::null_mut();
        let (mut owned, facts) = prepared(
            memory_budget_bytes,
            retained_input_bytes,
            memory_info,
            |budget| {
                let resolution = &handle(resolution, "resolution")?.resolution;
                let owned = budget.scoped(|| {
                    let plan = resolution.prepare_projection_in(budget)?;
                    budget.boxed(budget.arc(plan)?)
                })?;
                Ok((owned, resolution.heap_bytes()?))
            },
        )?;
        Arc::get_mut(&mut owned)
            .expect("unpublished plan is uniquely owned")
            .preparation = facts;
        *out = Box::into_raw(owned);
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_proj_resolution_release(resolution: *mut ResolutionHandle) {
    if !resolution.is_null() {
        drop(Box::from_raw(resolution));
    }
}

/// `cugeo_proj_axis_order` and `cugeo_proj_executor` in
/// `include/cugeo/proj/resolution.h`.
const AXIS_ORDER_ALWAYS_XY: u32 = 0;
const AXIS_ORDER_NATIVE: u32 = 1;
const EXECUTOR_PROJECTION_PLAN: u32 = 1;
const EXECUTOR_ROUTE: u32 = 2;

pub(super) fn axis_order_value(axis_order: u32) -> Result<AxisOrder> {
    match axis_order {
        AXIS_ORDER_ALWAYS_XY => Ok(AxisOrder::AlwaysXy),
        AXIS_ORDER_NATIVE => Ok(AxisOrder::Native),
        other => Err(Error::InvalidArgument(format!(
            "axis order {other} is not 0 (always_xy) or 1 (native)"
        ))),
    }
}

/// `axis_order` is 0 for longitude/easting first and 1 for native CRS order.
#[no_mangle]
pub unsafe extern "C" fn cugeo_proj_host_transform_create(
    resolution: *const ResolutionHandle,
    axis_order: u32,
    memory_budget_bytes: usize,
    retained_input_bytes: usize,
    memory_info: *mut CPreparationInfo,
    out: *mut *mut HostTransformHandle,
    error: *mut CError,
) -> u32 {
    call(error, || {
        if out.is_null() {
            return Err(Error::InvalidArgument(
                "output handle pointer is null".into(),
            ));
        }
        *out = std::ptr::null_mut();
        let (mut owned, facts) = prepared(
            memory_budget_bytes,
            retained_input_bytes,
            memory_info,
            |budget| {
                let axis_order = axis_order_value(axis_order)?;
                let resolution = &handle(resolution, "resolution")?.resolution;
                let owned = budget.scoped_with(
                    || {
                        let transform = resolution.prepare_host_in(axis_order, budget)?;
                        budget.boxed(HostTransformHandle(Mutex::new(transform)))
                    },
                    |owned| {
                        owned
                            .0
                            .lock()
                            .expect("unpublished host has no other caller")
                            .heap_bytes()?
                            .checked_add(std::mem::size_of::<HostTransformHandle>())
                            .ok_or_else(preparation::exhausted)
                    },
                )?;
                Ok((owned, resolution.heap_bytes()?))
            },
        )?;
        owned
            .0
            .get_mut()
            .expect("unpublished host has no other caller")
            .preparation = facts;
        *out = Box::into_raw(owned);
        Ok(())
    })
}

/// Prepare the inverse of the retained selected host operation.
#[no_mangle]
pub unsafe extern "C" fn cugeo_proj_host_transform_create_inverse(
    source: *const HostTransformHandle,
    memory_budget_bytes: usize,
    retained_input_bytes: usize,
    memory_info: *mut CPreparationInfo,
    out: *mut *mut HostTransformHandle,
    error: *mut CError,
) -> u32 {
    if !out.is_null() {
        *out = std::ptr::null_mut();
    }
    call(error, || {
        if out.is_null() {
            return Err(Error::InvalidArgument(
                "output handle pointer is null".into(),
            ));
        }
        let (mut owned, facts) = prepared(
            memory_budget_bytes,
            retained_input_bytes,
            memory_info,
            |budget| {
                let source = handle(source, "host transform")?.0.lock().map_err(|_| {
                    budget.error(Error::Proj, format_args!("host transform lock poisoned"))
                })?;
                budget.external(source.shared_selection_bytes()?)?;
                let owned = budget.scoped_with(
                    || {
                        let transform = source.prepare_inverse_in(budget)?;
                        budget.boxed(HostTransformHandle(Mutex::new(transform)))
                    },
                    |owned| {
                        owned
                            .0
                            .lock()
                            .expect("unpublished host has no other caller")
                            .preparation_storage(false)?
                            .checked_add(std::mem::size_of::<HostTransformHandle>())
                            .ok_or_else(preparation::exhausted)
                    },
                )?;
                Ok((owned, source.heap_bytes()?))
            },
        )?;
        owned
            .0
            .get_mut()
            .expect("unpublished host has no other caller")
            .preparation = facts;
        *out = Box::into_raw(owned);
        Ok(())
    })
}

/// Certify a closed rectangle in the prepared host executor's input axes and units.
#[no_mangle]
pub unsafe extern "C" fn cugeo_proj_host_transform_certify_rectangle(
    transform: *const HostTransformHandle,
    min_first: f64,
    min_second: f64,
    max_first: f64,
    max_second: f64,
    error: *mut CError,
) -> u32 {
    call(error, || {
        let transform = handle(transform, "host transform")?
            .0
            .lock()
            .map_err(|_| Error::Proj("host transform lock poisoned".into()))?;
        transform.certify_rectangle([min_first, min_second, max_first, max_second])
    })
}

/// Transform host rows. `io.failure_causes` may be null; otherwise it
/// receives one byte per row: 0 none, 1 invalid input, 2 outside the operation domain,
/// 3 outside grid coverage, 4 grid nodata, 5 numerical failure.
#[no_mangle]
pub unsafe extern "C" fn cugeo_proj_host_transform_3d(
    transform: *const HostTransformHandle,
    io: *const CTransformIo3d,
    memory_budget_bytes: usize,
    retained_input_bytes: usize,
    memory_info: *mut CPreparationInfo,
    error: *mut CError,
) -> u32 {
    call(error, || {
        prepared(
            memory_budget_bytes,
            retained_input_bytes,
            memory_info,
            |budget| {
                let transform = handle(transform, "host transform")?;
                let io = handle(io, "io")?;
                let mut transform = transform
                    .0
                    .lock()
                    .map_err(|_| Error::Proj("host transform lock poisoned".into()))?;
                let dimensions = transform.dimensions();
                let count = validate_io_3d(io, dimensions)?;
                validate_io_3d_outputs(io, count, dimensions)?;

                use crate::proj::crs::preparation::{add, product};
                let before = transform.heap_bytes()?;
                let failures = if io.failure_causes.is_null() {
                    0
                } else {
                    std::mem::size_of::<Option<RowFailure>>() + 1
                };
                let rows = product(count, std::mem::size_of::<RowStatus>() + failures)?;
                let workspace = budget.reserve(add(rows, transform.host_working_bytes(count)?)?)?;
                let result: Result<()> = (|| {
                    let mut input = crate::proj::crs::preparation::vector(dimensions)?;
                    for buffer in [&io.x, &io.y, &io.z].iter().take(dimensions) {
                        input.push(Buffer::from_raw(
                            buffer.data.cast(),
                            buffer.extent_bytes,
                            buffer.offset_bytes,
                            buffer.stride_bytes,
                            count,
                        )?);
                    }
                    let mut output = crate::proj::crs::preparation::vector(dimensions)?;
                    for buffer in [&io.out_x, &io.out_y, &io.out_z].iter().take(dimensions) {
                        output.push(BufferMut::from_raw(
                            buffer.data.cast(),
                            buffer.extent_bytes,
                            buffer.offset_bytes,
                            buffer.stride_bytes,
                            count,
                        )?);
                    }
                    let validity = match io.input_validity.as_ref() {
                        Some(bitmap) => Some(Validity::from_raw(
                            bitmap.data,
                            bitmap.extent_bytes,
                            bitmap.bit_offset,
                            count,
                        )?),
                        None => None,
                    };
                    let output_validity = match io.output_validity.as_ref() {
                        Some(bitmap) => Some(ValidityMut::from_raw(
                            bitmap.data,
                            bitmap.extent_bytes,
                            bitmap.bit_offset,
                            count,
                        )?),
                        None => None,
                    };
                    let mut status = crate::proj::crs::preparation::vector(count)?;
                    status.resize(count, RowStatus::Ok);
                    let mut failures = if io.failure_causes.is_null() {
                        None
                    } else {
                        let mut values = crate::proj::crs::preparation::vector(count)?;
                        values.resize(count, None);
                        Some(values)
                    };
                    with_failure_causes(io.failure_causes.as_ref(), count, |bytes| {
                        transform.transform(
                            input,
                            output,
                            validity,
                            output_validity,
                            &mut status,
                            failures.as_deref_mut(),
                        )?;
                        let status_base = io.status.data.add(io.status.offset_bytes);
                        for (row, value) in status.iter().enumerate() {
                            *status_base.add(row * io.status.stride_bytes) = *value as u8;
                        }
                        if let (Some(bytes), Some(failures)) = (bytes, failures) {
                            for (byte, failure) in bytes.iter_mut().zip(failures) {
                                *byte = failure.map_or(0, RowFailure::code);
                            }
                        }
                        Ok(())
                    })
                })();
                workspace.finish(transform.heap_bytes()?.saturating_sub(before))?;
                result?;
                Ok(((), 0))
            },
        )
        .map(|_| ())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_proj_host_transform_release(transform: *mut HostTransformHandle) {
    if !transform.is_null() {
        drop(Box::from_raw(transform));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exhausted_native_preparation_refuses_before_operation_growth() {
        fn refused(operation: impl FnOnce(*mut CPreparationInfo, *mut CError) -> u32) {
            let mut facts = CPreparationInfo {
                abi_size: std::mem::size_of::<CPreparationInfo>() as u32,
                admitted: 0,
                retained_bytes: usize::MAX,
                peak_bytes: 0,
                metadata_axis_count: usize::MAX,
                borrowed_input_bytes: usize::MAX,
                external_retained_bytes: usize::MAX,
            };
            let mut error = CError {
                abi_size: std::mem::size_of::<CError>() as u32,
                code: 0,
                message: [0; 512],
            };
            let (code, allocations) =
                crate::test_allocations::allocations(|| operation(&mut facts, &mut error));
            assert_eq!(code, super::super::common::Code::ResourceLimit as u32);
            assert_eq!(error.code, code);
            assert_eq!(facts.admitted, 0);
            assert_eq!(facts.retained_bytes, usize::MAX);
            assert!(facts.peak_bytes > 1);
            assert_eq!(
                allocations, 0,
                "native refusal precedes first-party operation growth"
            );
        }
        unsafe {
            let request = c"{\"source\":\"EPSG:4326\",\"target\":\"EPSG:3857\"}";
            let mut selected = std::ptr::null_mut();
            refused(|facts, error| {
                cugeo_proj_resolution_create(request.as_ptr(), 1, 0, facts, &mut selected, error)
            });
            assert!(selected.is_null());
            assert_eq!(
                cugeo_proj_resolution_create(
                    request.as_ptr(),
                    0,
                    0,
                    std::ptr::null_mut(),
                    &mut selected,
                    std::ptr::null_mut()
                ),
                0
            );
            let mut executor = u32::MAX;
            refused(|facts, error| {
                cugeo_proj_resolution_executor(selected, 0, 1, 0, facts, &mut executor, error)
            });
            assert_eq!(executor, u32::MAX);
            let mut projection = std::ptr::null_mut();
            refused(|facts, error| {
                cugeo_proj_plan_create_resolution(selected, 1, 0, facts, &mut projection, error)
            });
            assert!(projection.is_null());
            let mut host = std::ptr::null_mut();
            refused(|facts, error| {
                cugeo_proj_host_transform_create(selected, 0, 1, 0, facts, &mut host, error)
            });
            assert!(host.is_null());
            assert_eq!(
                cugeo_proj_host_transform_create(
                    selected,
                    0,
                    0,
                    0,
                    std::ptr::null_mut(),
                    &mut host,
                    std::ptr::null_mut()
                ),
                0
            );
            let mut inverse = std::ptr::null_mut();
            refused(|facts, error| {
                cugeo_proj_host_transform_create_inverse(host, 1, 0, facts, &mut inverse, error)
            });
            assert!(inverse.is_null());
            refused(|facts, error| {
                cugeo_proj_host_transform_3d(host, std::ptr::null(), 1, 0, facts, error)
            });
            assert_eq!(
                cugeo_proj_plan_create_resolution(
                    selected,
                    0,
                    0,
                    std::ptr::null_mut(),
                    &mut projection,
                    std::ptr::null_mut()
                ),
                0
            );
            refused(|facts, error| {
                crate::ffi::projection::cugeo_proj_transform_host(
                    projection,
                    std::ptr::null(),
                    1,
                    0,
                    facts,
                    error,
                )
            });
            let mut prepared = std::ptr::dangling_mut();
            refused(|facts, error| {
                crate::ffi::projection::cugeo_proj_prepare_cuda(
                    projection,
                    0,
                    std::ptr::null_mut(),
                    1,
                    0,
                    facts,
                    &mut prepared,
                    error,
                )
            });
            assert!(prepared.is_null());
            let mut workspace = std::ptr::dangling_mut();
            refused(|facts, error| {
                crate::ffi::projection::cugeo_proj_workspace_create_for_count(
                    prepared,
                    1,
                    1,
                    0,
                    facts,
                    &mut workspace,
                    error,
                )
            });
            assert!(workspace.is_null());
            let mut route = std::ptr::dangling_mut();
            refused(|facts, error| {
                crate::ffi::route::cugeo_proj_route_prepare_cuda(
                    selected,
                    0,
                    0,
                    std::ptr::null_mut(),
                    1,
                    0,
                    facts,
                    &mut route,
                    error,
                )
            });
            assert!(route.is_null());
            let mut route_workspace = std::ptr::dangling_mut();
            refused(|facts, error| {
                crate::ffi::route::cugeo_proj_route_workspace_create(
                    route,
                    1,
                    1,
                    0,
                    facts,
                    &mut route_workspace,
                    error,
                )
            });
            assert!(route_workspace.is_null());
            let mut resource = std::ptr::dangling_mut();
            refused(|facts, error| {
                crate::ffi::resource::cugeo_proj_device_resource_create(
                    std::ptr::null(),
                    1,
                    0,
                    facts,
                    &mut resource,
                    error,
                )
            });
            assert!(resource.is_null());
            crate::ffi::projection::cugeo_proj_plan_release(projection);
            cugeo_proj_host_transform_release(host);
            cugeo_proj_resolution_release(selected);
        }
    }

    fn enumerator(name: &str) -> u32 {
        let header = include_str!("../../include/cugeo/proj/resolution.h");
        let line = header
            .lines()
            .find(|line| line.trim_start().starts_with(&format!("{name} =")))
            .unwrap_or_else(|| panic!("{name} is not in resolution.h"));
        line.split('=')
            .nth(1)
            .unwrap()
            .trim()
            .trim_end_matches(',')
            .parse()
            .unwrap()
    }

    #[test]
    fn enum_values_match_the_c_header() {
        for (name, value) in [
            ("CUGEO_PROJ_AXIS_ORDER_ALWAYS_XY", AXIS_ORDER_ALWAYS_XY),
            ("CUGEO_PROJ_AXIS_ORDER_NATIVE", AXIS_ORDER_NATIVE),
            (
                "CUGEO_PROJ_EXECUTOR_PROJECTION_PLAN",
                EXECUTOR_PROJECTION_PLAN,
            ),
            ("CUGEO_PROJ_EXECUTOR_ROUTE", EXECUTOR_ROUTE),
        ] {
            assert_eq!(enumerator(name), value, "{name}");
        }
    }
}
