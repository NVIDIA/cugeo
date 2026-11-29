// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::BATCH;
use crate::crs::{NativeCrs, GEOGRAPHIC_2D_CRS};
use crate::proj_abi::{self, ProjBuffer, StatusBuffer, TransformIo3d};
use crate::tiff::writer_session::{writer_json_into, writer_vec, WriterVec};
use crate::{Error, Result};
use std::ffi::c_void;
use std::ptr;

struct Resolution(*mut c_void, Option<crate::MemoryAdmissionLease>);

impl Drop for Resolution {
    fn drop(&mut self) {
        unsafe { proj_abi::cugeo_proj_resolution_release(self.0) };
    }
}

pub(super) struct Operation {
    handle: *mut c_void,
    lease: Option<crate::MemoryAdmissionLease>,
    working_leases: std::cell::RefCell<WriterVec<crate::MemoryAdmissionLease>>,
    pub(super) source_geographic: bool,
    pub(super) target_geographic: bool,
    pub(super) same_crs: bool,
}

impl Operation {
    pub(super) fn new(source: &str, target: &str) -> Result<Self> {
        Self::prepare(source, target, false)
    }

    pub(super) fn for_suggestion(source: &str, target: &str) -> Result<Self> {
        Self::prepare(source, target, true)
    }

    fn prepare(source: &str, target: &str, suggestion: bool) -> Result<Self> {
        let source = NativeCrs::new(source)?;
        let target = NativeCrs::new(target)?;
        let source_geographic = source.horizontal_kind()? == GEOGRAPHIC_2D_CRS;
        let target_geographic = target.horizontal_kind()? == GEOGRAPHIC_2D_CRS;
        let same_crs = source.equivalent(&target, true)?;
        if suggestion {
            let source_family = source.family()?;
            let target_family = target.family()?;
            let projected = |family| {
                matches!(
                    family,
                    proj_abi::FAMILY_WGS84_UTM | proj_abi::FAMILY_WEB_MERCATOR
                )
            };
            let permitted = if same_crs {
                source_family == target_family
                    && (source_family == proj_abi::FAMILY_WGS84_GEOGRAPHIC
                        || projected(source_family))
            } else if source_family == proj_abi::FAMILY_WGS84_GEOGRAPHIC {
                projected(target_family)
            } else if target_family == proj_abi::FAMILY_WGS84_GEOGRAPHIC {
                projected(source_family)
            } else {
                false
            };
            if !permitted {
                return Err(Error::Unsupported(
                    "missing capability: CRS pair is outside finite suggestion profiles".into(),
                ));
            }
        }
        let mut request = writer_vec(0)?;
        request.extend_from_slice(b"{\"source\":")?;
        writer_json_into(&mut request, &source.wkt()?.as_str())?;
        request.extend_from_slice(b",\"target\":")?;
        writer_json_into(&mut request, &target.wkt()?.as_str())?;
        request.extend_from_slice(b"}\0")?;
        let mut error = proj_abi::error_record();
        let mut resolution = Resolution(ptr::null_mut(), None);
        resolution.1 = crate::crs::prepare(
            "select grid coordinate operation",
            |capacity, facts, operation| {
                proj_abi::check(
                    unsafe {
                        proj_abi::cugeo_proj_resolution_create(
                            request.as_ptr().cast(),
                            capacity,
                            0,
                            facts,
                            &mut resolution.0,
                            &mut error,
                        )
                    },
                    &error,
                    operation,
                )
            },
        )?
        .1;
        let mut owner = Self {
            handle: ptr::null_mut(),
            lease: None,
            working_leases: std::cell::RefCell::new(writer_vec(0)?),
            source_geographic,
            target_geographic,
            same_crs,
        };
        owner.lease = crate::crs::prepare(
            "prepare grid coordinate operation",
            |capacity, facts, operation| {
                proj_abi::check(
                    unsafe {
                        proj_abi::cugeo_proj_host_transform_create(
                            resolution.0,
                            0,
                            capacity,
                            0,
                            facts,
                            &mut owner.handle,
                            &mut error,
                        )
                    },
                    &error,
                    operation,
                )
            },
        )?
        .1;
        Ok(owner)
    }

    pub(super) fn inverse(&self) -> Result<Self> {
        let mut owner = Self {
            handle: ptr::null_mut(),
            lease: None,
            working_leases: std::cell::RefCell::new(writer_vec(0)?),
            source_geographic: self.target_geographic,
            target_geographic: self.source_geographic,
            same_crs: self.same_crs,
        };
        let mut error = proj_abi::error_record();
        owner.lease = crate::crs::prepare(
            "prepare retained grid operation inverse",
            |capacity, facts, operation| {
                proj_abi::check(
                    unsafe {
                        proj_abi::cugeo_proj_host_transform_create_inverse(
                            self.handle,
                            capacity,
                            0,
                            facts,
                            &mut owner.handle,
                            &mut error,
                        )
                    },
                    &error,
                    operation,
                )
            },
        )?
        .1;
        Ok(owner)
    }

    pub(super) fn certify(&self, bounds: [f64; 4]) -> Result<()> {
        let mut error = proj_abi::error_record();
        proj_abi::check(
            unsafe {
                proj_abi::cugeo_proj_host_transform_certify_rectangle(
                    self.handle,
                    bounds[0],
                    bounds[1],
                    bounds[2],
                    bounds[3],
                    &mut error,
                )
            },
            &error,
            "certify complete grid coordinate domain",
        )
    }

    pub(super) fn transform(&self, x: &mut [f64], y: &mut [f64]) -> Result<()> {
        if self.transform_rows(x, y)?.contains(&false) {
            return Err(Error::Unsupported(
                "unsupported domain: a required grid coordinate failed".into(),
            ));
        }
        Ok(())
    }

    pub(super) fn transform_rows(&self, x: &mut [f64], y: &mut [f64]) -> Result<WriterVec<bool>> {
        if x.len() != y.len() || x.len() > BATCH {
            return Err(Error::Internal("invalid grid coordinate batch".into()));
        }
        let mut valid = writer_vec(x.len())?;
        let buffer = |values: &mut [f64]| ProjBuffer {
            abi_size: std::mem::size_of::<ProjBuffer>() as u32,
            reserved: 0,
            data: values.as_mut_ptr().cast(),
            extent_bytes: std::mem::size_of_val(values),
            offset_bytes: 0,
            stride_bytes: 8,
            count: values.len(),
        };
        let mut status = [u8::MAX; BATCH];
        let empty = || ProjBuffer {
            abi_size: 0,
            reserved: 0,
            data: ptr::null_mut(),
            extent_bytes: 0,
            offset_bytes: 0,
            stride_bytes: 0,
            count: 0,
        };
        let io = TransformIo3d {
            abi_size: std::mem::size_of::<TransformIo3d>() as u32,
            reserved: 0,
            x: buffer(x),
            y: buffer(y),
            z: empty(),
            out_x: buffer(x),
            out_y: buffer(y),
            out_z: empty(),
            input_validity: ptr::null(),
            output_validity: ptr::null_mut(),
            status: StatusBuffer {
                abi_size: std::mem::size_of::<StatusBuffer>() as u32,
                reserved: 0,
                data: status.as_mut_ptr(),
                extent_bytes: x.len(),
                offset_bytes: 0,
                stride_bytes: 1,
                count: x.len(),
            },
            failure_causes: ptr::null_mut(),
        };
        let mut error = proj_abi::error_record();
        let mut leases = self.working_leases.borrow_mut();
        leases.reserve_for(1)?;
        let (_, lease) = crate::crs::prepare(
            "transform grid coordinates",
            |capacity, facts, operation| {
                proj_abi::check(
                    unsafe {
                        proj_abi::cugeo_proj_host_transform_3d(
                            self.handle,
                            &io,
                            capacity,
                            0,
                            facts,
                            &mut error,
                        )
                    },
                    &error,
                    operation,
                )
            },
        )?;
        if let Some(lease) = lease {
            leases.push(lease)?;
        }
        for i in 0..x.len() {
            let success = status[i] == 0 && x[i].is_finite() && y[i].is_finite();
            if !success {
                x[i] = f64::INFINITY;
                y[i] = f64::INFINITY;
            }
            valid.push(success)?;
        }
        Ok(valid)
    }
}

impl Drop for Operation {
    fn drop(&mut self) {
        unsafe { proj_abi::cugeo_proj_host_transform_release(self.handle) };
    }
}
