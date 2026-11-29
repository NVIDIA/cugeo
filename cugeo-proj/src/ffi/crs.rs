// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::common::{
    call, contain_panic, preparation, preparation_output, prepared, write_string, CError,
    CPreparationInfo,
};
use super::resolution::{handle, store, text};
use crate::proj::crs::{json_length, preparation};
use crate::{Crs, Error, Result, WktVersion};
use serde::Deserialize;
use serde_json::{Map, Value};
use std::ffi::c_char;
use std::ptr;

pub struct CrsHandle(Crs);

#[no_mangle]
pub unsafe extern "C" fn cugeo_proj_validate_horizontal_epsg(code: u32, error: *mut CError) -> u32 {
    call(error, || {
        let info = Crs::from_authority("EPSG", &code.to_string())?.info()?;
        if !matches!(info.kind, 12 | 15) || info.axis_info.len() != 2 {
            return Err(Error::Unsupported(
                "missing capability: raster coordinates require a two-dimensional horizontal CRS"
                    .into(),
            ));
        }
        Ok(())
    })
}

preparation::json_struct! {
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    format: String,
    #[serde(default)]
    value: Field<Value>,
    #[serde(default)]
    authority: Field<String>,
    #[serde(default)]
    code: Field<String>,
}
}

enum Field<T> {
    Missing,
    Present(T),
}

impl<T> Default for Field<T> {
    fn default() -> Self {
        Self::Missing
    }
}

impl<T: preparation::JsonSchema> preparation::JsonSchema for Field<T> {
    const BUFFERED: bool = T::BUFFERED;
    fn error_context() -> Result<usize> {
        T::error_context()
    }
}

impl<'de, T: Deserialize<'de>> Deserialize<'de> for Field<T> {
    fn deserialize<D: serde::Deserializer<'de>>(decoder: D) -> std::result::Result<Self, D::Error> {
        T::deserialize(decoder).map(Self::Present)
    }
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_proj_crs_create(
    request: *const c_char,
    memory_budget_bytes: usize,
    retained_input_bytes: usize,
    memory_info: *mut CPreparationInfo,
    out: *mut *mut CrsHandle,
    error: *mut CError,
) -> u32 {
    if !out.is_null() {
        *out = ptr::null_mut();
    }
    call(error, || {
        if out.is_null() {
            return Err(Error::InvalidArgument("output CRS pointer is null".into()));
        }
        let budget = preparation(memory_budget_bytes, retained_input_bytes, memory_info)?;
        let result = (|| {
            let diagnostic_bytes = 511 + 2 * std::mem::size_of::<String>();
            budget.retain(diagnostic_bytes)?;
            let request_text = text(request, "request")?;
            if !memory_info.is_null() {
                (*memory_info).borrowed_input_bytes = request_text.len() + 1;
            }
            let (request, bytes) =
                preparation::parse_json::<Input>(request_text, "CRS request", &budget)?;
            let controls = std::mem::size_of::<CrsHandle>() + 3 * std::mem::size_of::<usize>();
            budget.retain(controls)?;
            let invalid = || Error::InvalidArgument("invalid CRS request fields".into());
            let crs = match (
                request.format.as_str(),
                &request.value,
                &request.authority,
                &request.code,
            ) {
                (
                    "definition",
                    Field::Present(Value::String(value)),
                    Field::Missing,
                    Field::Missing,
                ) => Crs::prepared_definition(value, &budget),
                ("wkt", Field::Present(Value::String(value)), Field::Missing, Field::Missing) => {
                    Crs::prepared_wkt(value, &budget)
                }
                ("proj4", Field::Present(Value::String(value)), Field::Missing, Field::Missing) => {
                    Crs::prepared_proj4(value, &budget)
                }
                (
                    "mapping",
                    Field::Present(Value::Object(value)),
                    Field::Missing,
                    Field::Missing,
                ) => Crs::prepared_mapping(value, &budget),
                ("authority", Field::Missing, Field::Present(authority), Field::Present(code)) => {
                    Crs::prepared_authority(authority, code, &budget)
                }
                _ => Err(invalid()),
            }?;
            drop(request);
            budget.release(bytes);
            budget.release(diagnostic_bytes);
            store(out, CrsHandle(crs))
        })();
        preparation_output(
            memory_info,
            &budget,
            usize::MAX,
            result.is_ok() && memory_budget_bytes != 0,
        );
        result
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_proj_crs_release(crs: *mut CrsHandle) {
    contain_panic(|| {
        if !crs.is_null() {
            drop(Box::from_raw(crs));
        }
    });
}

fn json(value: impl serde::Serialize) -> Result<String> {
    serde_json::to_string(&value).map_err(|e| Error::Io(e.to_string()))
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_proj_crs_info(
    crs: *const CrsHandle,
    memory_budget_bytes: usize,
    retained_input_bytes: usize,
    memory_info: *mut CPreparationInfo,
    buffer: *mut c_char,
    capacity: usize,
    required: *mut usize,
    error: *mut CError,
) -> u32 {
    if !required.is_null() {
        *required = 0;
    }
    call(error, || {
        let budget = preparation(memory_budget_bytes, retained_input_bytes, memory_info)?;
        let mut axes = usize::MAX;
        let result = (|| {
            if required.is_null() {
                return Err(Error::InvalidArgument("invalid CRS info output".into()));
            }
            let (info, bytes, count) = handle(crs, "CRS")?.0.prepared_info(&budget)?;
            axes = count;
            *required = json_length(&info, false)?
                .checked_add(1)
                .ok_or_else(preparation::exhausted)?;
            let result = if buffer.is_null() {
                if capacity == 0 {
                    Ok(())
                } else {
                    Err(Error::InvalidArgument(
                        "string buffer is null with nonzero capacity".into(),
                    ))
                }
            } else if capacity < *required {
                Err(Error::Buffer("CRS info output is too small".into()))
            } else {
                let output = std::slice::from_raw_parts_mut(buffer.cast::<u8>(), *required - 1);
                serde_json::to_writer(output, &info)
                    .map_err(|error| Error::Io(error.to_string()))?;
                *buffer.add(*required - 1) = 0;
                Ok(())
            };
            drop(info);
            budget.release(bytes);
            result
        })();
        preparation_output(
            memory_info,
            &budget,
            axes,
            result.is_ok() && memory_budget_bytes != 0,
        );
        result
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_proj_crs_is_geographic(
    crs: *const CrsHandle,
    is_geographic: *mut u32,
    error: *mut CError,
) -> u32 {
    if !is_geographic.is_null() {
        *is_geographic = 0;
    }
    call(error, || {
        if is_geographic.is_null() {
            return Err(Error::InvalidArgument("geographic output is null".into()));
        }
        *is_geographic = u32::from(handle(crs, "CRS")?.0.info()?.is_geographic);
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_proj_crs_runtime(
    crs: *const CrsHandle,
    buffer: *mut c_char,
    capacity: usize,
    required: *mut usize,
    error: *mut CError,
) -> u32 {
    if !required.is_null() {
        *required = 0;
    }
    call(error, || {
        write_string(
            &json(handle(crs, "CRS")?.0.runtime()?)?,
            buffer,
            capacity,
            required,
        )
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_proj_crs_identify(
    crs: *const CrsHandle,
    authority: *const c_char,
    threshold: i32,
    buffer: *mut c_char,
    capacity: usize,
    required: *mut usize,
    error: *mut CError,
) -> u32 {
    if !required.is_null() {
        *required = 0;
    }
    call(error, || {
        let authority = if authority.is_null() {
            None
        } else {
            Some(text(authority, "authority")?)
        };
        write_string(
            &json(handle(crs, "CRS")?.0.identify(authority, threshold)?)?,
            buffer,
            capacity,
            required,
        )
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_proj_crs_export(
    crs: *const CrsHandle,
    format: u32,
    buffer: *mut c_char,
    capacity: usize,
    required: *mut usize,
    error: *mut CError,
) -> u32 {
    if !required.is_null() {
        *required = 0;
    }
    call(error, || {
        let crs = &handle(crs, "CRS")?.0;
        let dialect = match format {
            0 => Some(WktVersion::Wkt1Gdal),
            1 => Some(WktVersion::Wkt2_2015),
            2 => Some(WktVersion::Wkt2_2019),
            _ => None,
        };
        if let Some(version) = dialect {
            return crs.with_wkt(version, |value| {
                write_string(value, buffer, capacity, required)
            });
        }
        let value = match format {
            3 => crs.to_projjson()?,
            4 => crs.to_proj4()?,
            5 => crs.to_definition()?,
            6 => {
                let mut mapping = Map::new();
                for parameter in crs.to_proj4()?.split_whitespace() {
                    let parameter = parameter.trim_start_matches('+');
                    let (key, value) = if let Some((key, value)) = parameter.split_once('=') {
                        let value = serde_json::from_str::<Value>(value)
                            .ok()
                            .filter(|v| v.is_number())
                            .unwrap_or_else(|| Value::String(value.into()));
                        (key, value)
                    } else {
                        (parameter, Value::Bool(true))
                    };
                    if key != "type" {
                        mapping.insert(key.into(), value);
                    }
                }
                json(mapping)?
            }
            _ => return Err(Error::InvalidArgument("unknown CRS export format".into())),
        };
        write_string(&value, buffer, capacity, required)
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_proj_crs_equals(
    left: *const CrsHandle,
    right: *const CrsHandle,
    criterion: u32,
    equal: *mut u32,
    error: *mut CError,
) -> u32 {
    if !equal.is_null() {
        *equal = 0;
    }
    call(error, || {
        if equal.is_null() {
            return Err(Error::InvalidArgument("equality output is null".into()));
        }
        if criterion > 1 {
            return Err(Error::InvalidArgument(
                "unknown CRS comparison criterion".into(),
            ));
        }
        *equal = u32::from(
            handle(left, "left CRS")?
                .0
                .equivalent(&handle(right, "right CRS")?.0, criterion == 1)?,
        );
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_proj_crs_family(
    crs: *const CrsHandle,
    memory_budget_bytes: usize,
    retained_input_bytes: usize,
    memory_info: *mut CPreparationInfo,
    family: *mut u32,
    error: *mut CError,
) -> u32 {
    if !family.is_null() {
        *family = 0;
    }
    call(error, || {
        let (value, _) = prepared(
            memory_budget_bytes,
            retained_input_bytes,
            memory_info,
            |budget| {
                if family.is_null() {
                    return Err(budget.error(
                        Error::InvalidArgument,
                        format_args!("CRS family output is null"),
                    ));
                }
                let crs = &handle(crs, "CRS")?.0;
                let value = budget
                    .scoped(|| crate::lowering::family(crs, budget).map(|family| family as u32))?;
                Ok((value, 0))
            },
        )?;
        *family = value;
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_proj_crs_equivalent_epsg(
    crs: *const CrsHandle,
    criterion: u32,
    memory_budget_bytes: usize,
    retained_input_bytes: usize,
    memory_info: *mut CPreparationInfo,
    code: *mut u32,
    error: *mut CError,
) -> u32 {
    if !code.is_null() {
        *code = 0;
    }
    call(error, || {
        let (value, _) = prepared(
            memory_budget_bytes,
            retained_input_bytes,
            memory_info,
            |budget| {
                if code.is_null() || criterion > 1 {
                    return Err(budget.error(
                        Error::InvalidArgument,
                        format_args!("invalid EPSG comparison output or criterion"),
                    ));
                }
                let value = handle(crs, "CRS")?
                    .0
                    .equivalent_epsg_prepared(criterion == 1, budget)?;
                Ok((value.unwrap_or(0), 0))
            },
        )?;
        *code = value;
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_proj_crs_component(
    crs: *const CrsHandle,
    role: u32,
    index: usize,
    out: *mut *mut CrsHandle,
    error: *mut CError,
) -> u32 {
    if !out.is_null() {
        *out = ptr::null_mut();
    }
    call(error, || {
        if out.is_null() {
            return Err(Error::InvalidArgument("output CRS pointer is null".into()));
        }
        let crs = &handle(crs, "CRS")?.0;
        let child = match (role, index) {
            (0, index) => crs.components()?.into_iter().nth(index),
            (1, 0) => crs.bound_crs(false)?,
            (2, 0) => crs.bound_crs(true)?,
            _ => {
                return Err(Error::InvalidArgument(
                    "invalid CRS component role/index".into(),
                ))
            }
        };
        if let Some(child) = child {
            store(out, CrsHandle(child))?;
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ffi::common::Code;

    #[test]
    fn typed_json_error_workspace_is_admitted_before_formatting() {
        let mut request = [0x7f_u8; 1027];
        request[0] = b'"';
        request[1025] = b'"';
        request[1026] = 0;
        for (capacity, expected) in [(8192, Code::ResourceLimit), (65536, Code::Invalid)] {
            let mut info = CPreparationInfo {
                abi_size: std::mem::size_of::<CPreparationInfo>() as u32,
                admitted: 9,
                retained_bytes: 0,
                peak_bytes: 0,
                metadata_axis_count: 0,
                borrowed_input_bytes: 0,
                external_retained_bytes: usize::MAX,
            };
            let mut out = ptr::dangling_mut();
            let mut error = CError {
                abi_size: std::mem::size_of::<CError>() as u32,
                code: 0,
                message: [0; 512],
            };
            let (code, allocations) = crate::test_allocations::allocations(|| unsafe {
                cugeo_proj_crs_create(
                    request.as_ptr().cast(),
                    capacity,
                    0,
                    &mut info,
                    &mut out,
                    &mut error,
                )
            });
            assert_eq!(code, expected as u32);
            assert_eq!(error.code, code);
            assert!(out.is_null());
            assert_eq!(info.admitted, 0);
            assert_eq!(info.retained_bytes, usize::MAX);
            if code == Code::ResourceLimit as u32 {
                assert!(info.peak_bytes > capacity);
                assert_eq!(
                    allocations, 0,
                    "budget refusal precedes owned error formatting"
                );
            } else {
                assert!(allocations > 0);
                assert_eq!(error.message.last(), Some(&0));
            }
        }
    }
}
