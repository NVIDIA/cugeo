// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::proj_abi::{self, ProjError};
use crate::tiff::writer_session::{
    writer_json_into, writer_prepare, writer_vec, GuardedString, WriterVec,
};
use crate::{Error, MemoryAdmissionLease, Result};
use std::ffi::{c_char, c_void, CStr};
use std::ptr;

mod info;

pub(crate) const GEOGRAPHIC_2D_CRS: i64 = 12;
pub(crate) const PROJECTED_CRS: i64 = 15;

/// Borrow a required UTF-8 definition from a native request.
///
/// # Safety
/// A non-null pointer must address a terminated string valid for the borrow.
pub(crate) unsafe fn definition<'a>(pointer: *const c_char) -> Result<&'a str> {
    if pointer.is_null() {
        return Err(Error::InvalidArgument("CRS definition is null".into()));
    }
    CStr::from_ptr(pointer)
        .to_str()
        .map_err(|_| Error::InvalidArgument("CRS definition must be UTF-8".into()))
}

pub(crate) struct NativeCrs(*mut c_void, Option<MemoryAdmissionLease>);

pub(crate) fn preparation_info() -> proj_abi::ProjPreparationInfo {
    proj_abi::ProjPreparationInfo {
        abi_size: std::mem::size_of::<proj_abi::ProjPreparationInfo>() as u32,
        admitted: 0,
        retained_bytes: usize::MAX,
        peak_bytes: 0,
        metadata_axis_count: usize::MAX,
        borrowed_input_bytes: usize::MAX,
        external_retained_bytes: usize::MAX,
    }
}

pub(crate) fn prepare<T>(
    context: &str,
    operation: impl FnOnce(usize, &mut proj_abi::ProjPreparationInfo, &str) -> Result<T>,
) -> Result<(T, Option<MemoryAdmissionLease>)> {
    let _error = error_workspace(context)?;
    writer_prepare(|capacity, retained, peak| {
        let mut facts = preparation_info();
        let result = operation(capacity, &mut facts, context);
        *retained = facts.retained_bytes;
        *peak = facts.peak_bytes;
        let value = result?;
        if capacity != 0 && facts.admitted != 1 {
            return Err(Error::Internal(
                "coordinate preparation returned no admission facts".into(),
            ));
        }
        Ok(value)
    })
}

fn error_workspace(context: &str) -> Result<Option<MemoryAdmissionLease>> {
    let bytes = crate::error::cugeo_proj_error_bytes(512, context.len())
        .ok_or_else(|| Error::ResourceLimit("coordinate diagnostic extent overflows".into()))?;
    crate::tiff::writer_session::writer_workspace(bytes)
}

impl NativeCrs {
    pub(crate) fn family(&self) -> Result<u32> {
        let mut profile = 0;
        let mut error = proj_abi::error_record();
        prepare("inspect native CRS family", |capacity, facts, operation| {
            proj_abi::check(
                unsafe {
                    proj_abi::cugeo_proj_crs_family(
                        self.0,
                        capacity,
                        0,
                        facts,
                        &mut profile,
                        &mut error,
                    )
                },
                &error,
                operation,
            )
        })?;
        Ok(profile)
    }

    pub(crate) fn require_horizontal(&self) -> Result<()> {
        self.horizontal_kind().map(|_| ())
    }

    pub(crate) fn horizontal_kind(&self) -> Result<i64> {
        let info = self.summary()?;
        if !matches!(info.kind, GEOGRAPHIC_2D_CRS | PROJECTED_CRS) || info.axes != 2 {
            return Err(Error::Unsupported(
                "coordinate operation requires complete two-dimensional horizontal CRSs".into(),
            ));
        }
        Ok(info.kind)
    }

    pub(crate) fn summary(&self) -> Result<info::Info> {
        let text = self.metadata_text()?;
        let parser_bytes = text
            .len()
            .checked_mul(3)
            .and_then(|n| {
                n.checked_add(std::mem::size_of::<
                    serde_json::Deserializer<serde_json::de::StrRead<'_>>,
                >())
            })
            .ok_or_else(|| Error::ResourceLimit("CRS parser extent overflows".into()))?;
        let _parser = crate::tiff::writer_session::writer_workspace(parser_bytes)?;
        serde_json::from_str(&text)
            .map_err(|error| Error::Internal(format!("invalid CRS info: {error}")))
    }

    pub(crate) fn equivalent(&self, other: &Self, always_xy: bool) -> Result<bool> {
        let mut equal = 0;
        let mut error = proj_abi::error_record();
        proj_abi::check(
            unsafe {
                proj_abi::cugeo_proj_crs_equals(
                    self.0,
                    other.0,
                    u32::from(always_xy),
                    &mut equal,
                    &mut error,
                )
            },
            &error,
            "compare complete CRS definitions",
        )?;
        Ok(equal == 1)
    }

    pub(crate) fn component(&self, index: usize) -> Result<Option<Self>> {
        let mut output = ptr::null_mut();
        let mut error = proj_abi::error_record();
        let code = unsafe {
            proj_abi::cugeo_proj_crs_component(self.0, 0, index, &mut output, &mut error)
        };
        let owner = Self(output, None);
        proj_abi::check(code, &error, "inspect CRS component")?;
        Ok((!owner.0.is_null()).then_some(owner))
    }

    pub(crate) fn new(definition: &str) -> Result<Self> {
        proj_abi::check_abi()?;
        let mut request = writer_vec(0)?;
        request.extend_from_slice(b"{\"format\":\"definition\",\"value\":")?;
        writer_json_into(&mut request, &definition)?;
        request.extend_from_slice(b"}\0")?;
        let _error = error_workspace("interpret CRS")?;
        let (mut owner, lease) = writer_prepare(|capacity, retained, peak| {
            let mut output = ptr::null_mut();
            let mut error = proj_abi::error_record();
            let mut facts = preparation_info();
            let code = unsafe {
                proj_abi::cugeo_proj_crs_create(
                    request.as_ptr().cast(),
                    capacity,
                    0,
                    &mut facts,
                    &mut output,
                    &mut error,
                )
            };
            let owner = Self(output, None);
            *retained = facts.retained_bytes;
            *peak = facts.peak_bytes;
            proj_abi::check(code, &error, "interpret CRS")?;
            if owner.0.is_null() || capacity != 0 && facts.admitted != 1 {
                return Err(Error::Internal(
                    "CRS creation returned no admitted owner".into(),
                ));
            }
            Ok(owner)
        })?;
        owner.1 = lease;
        Ok(owner)
    }

    fn metadata_text(&self) -> Result<GuardedString> {
        self.text(|buffer, capacity, required, error| {
            let _error = error_workspace("inspect CRS metadata")?;
            let result = writer_prepare(|budget, _, peak| {
                let mut facts = preparation_info();
                let code = unsafe {
                    proj_abi::cugeo_proj_crs_info(
                        self.0, budget, 0, &mut facts, buffer, capacity, required, error,
                    )
                };
                *peak = facts.peak_bytes;
                proj_abi::check(code, unsafe { &*error }, "inspect CRS metadata")?;
                if budget != 0 && facts.admitted != 1 {
                    return Err(Error::Internal(
                        "CRS metadata returned no admission facts".into(),
                    ));
                }
                Ok(())
            });
            result.map(|_| ())
        })
    }

    fn text(
        &self,
        query: impl Fn(*mut c_char, usize, *mut usize, *mut ProjError) -> Result<()>,
    ) -> Result<GuardedString> {
        let mut required = 0;
        let mut error = proj_abi::error_record();
        query(ptr::null_mut(), 0, &mut required, &mut error)?;
        if required == 0 {
            return Err(Error::Internal("CRS text has no terminator".into()));
        }
        let mut buffer = writer_vec(required)?;
        for _ in 0..required {
            buffer.push(0_u8)?;
        }
        query(
            buffer.as_mut_ptr().cast(),
            buffer.len(),
            &mut required,
            &mut error,
        )?;
        if required != buffer.len() || buffer.last() != Some(&0) {
            return Err(Error::Internal("CRS text length changed".into()));
        }
        buffer.pop();
        GuardedString::from_bytes(buffer)
    }

    pub(crate) fn wkt(&self) -> Result<GuardedString> {
        let _error = error_workspace("export CRS text")?;
        self.text(|buffer, capacity, required, error| unsafe {
            proj_abi::check(
                proj_abi::cugeo_proj_crs_export(self.0, 2, buffer, capacity, required, error),
                &*error,
                "export CRS text",
            )
        })
    }

    pub(crate) fn info(&self) -> Result<serde_json::Value> {
        let text = self.metadata_text()?;
        serde_json::from_str(&text)
            .map_err(|error| Error::Internal(format!("invalid CRS info: {error}")))
    }

    pub(crate) fn equivalent_epsg(
        &self,
        ignore_geographic_axis_order: bool,
    ) -> Result<Option<u32>> {
        let mut code = 0;
        let mut error = proj_abi::error_record();
        prepare(
            "find equivalent EPSG definition",
            |capacity, facts, operation| {
                proj_abi::check(
                    unsafe {
                        proj_abi::cugeo_proj_crs_equivalent_epsg(
                            self.0,
                            u32::from(ignore_geographic_axis_order),
                            capacity,
                            0,
                            facts,
                            &mut code,
                            &mut error,
                        )
                    },
                    &error,
                    operation,
                )
            },
        )?;
        Ok((code != 0).then_some(code))
    }
}

/// Return an owned projection plan, or null for a validated AlwaysXY identity.
/// Both complete definitions are borrowed only until return.
pub(crate) fn coordinate_plan(
    source: &str,
    target: &str,
) -> Result<(*mut c_void, Option<MemoryAdmissionLease>)> {
    proj_abi::check_abi()?;
    let terminated = |definition: &str| -> Result<WriterVec<u8>> {
        if definition.as_bytes().contains(&0) {
            return Err(Error::InvalidArgument("CRS contains NUL".into()));
        }
        let capacity = definition
            .len()
            .checked_add(1)
            .ok_or_else(|| Error::ResourceLimit("CRS definition size overflows".into()))?;
        let mut bytes = writer_vec(capacity)?;
        bytes.extend_from_slice(definition.as_bytes())?;
        bytes.push(0)?;
        Ok(bytes)
    };
    let source = terminated(source)?;
    let target = terminated(target)?;
    let options = proj_abi::CrsPlanOptions {
        abi_size: std::mem::size_of::<proj_abi::CrsPlanOptions>() as u32,
        source_crs: source.as_ptr().cast(),
        target_crs: target.as_ptr().cast(),
        dimensions: 2,
        always_xy: 1,
        allow_ballpark: 0,
        allow_network: 0,
        allow_identity: 1,
    };
    let (output, lease) = prepare(
        "create complete-CRS coordinate plan",
        |capacity, facts, operation| {
            let mut output = ptr::null_mut();
            let mut error = proj_abi::error_record();
            let code = unsafe {
                proj_abi::cugeo_proj_plan_create_crs(
                    &options,
                    capacity,
                    0,
                    facts,
                    &mut output,
                    &mut error,
                )
            };
            if code != 0 {
                unsafe { proj_abi::cugeo_proj_plan_release(output) };
                proj_abi::check(code, &error, operation)?;
            }
            Ok(output)
        },
    )?;
    Ok((output, lease))
}

impl Drop for NativeCrs {
    fn drop(&mut self) {
        unsafe { proj_abi::cugeo_proj_crs_release(self.0) };
    }
}

mod coordinate;
pub(crate) use coordinate::CoordinatePlan;
