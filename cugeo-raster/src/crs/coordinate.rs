// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::proj_abi::{
    self, cugeo_proj_plan_release, cugeo_proj_transform_host, ProjBuffer, StatusBuffer, TransformIo,
};
use crate::{Error, Result};
use std::ffi::c_void;
use std::ptr;
pub(crate) struct CoordinatePlan {
    handle: *mut c_void,
    stage: &'static str,
    _lease: Option<crate::MemoryAdmissionLease>,
    working_leases:
        std::sync::Mutex<crate::tiff::writer_session::WriterVec<crate::MemoryAdmissionLease>>,
}

// SAFETY: cugeo-proj plans are immutable handles to an Arc-owned Plan. Its host
// executor is mutex-protected, and cugeo_proj_transform_host accepts concurrent
// calls by serializing access to that executor. This wrapper owns one retained
// handle and releases it only after all Rust borrows end.

unsafe impl Send for CoordinatePlan {}

unsafe impl Sync for CoordinatePlan {}

impl CoordinatePlan {
    pub(crate) fn between(source: &str, target: &str, stage: &'static str) -> Result<Option<Self>> {
        let (handle, lease) = crate::crs::coordinate_plan(source, target)?;
        Ok((!handle.is_null()).then_some(Self {
            handle,
            stage,
            _lease: lease,
            working_leases: std::sync::Mutex::new(crate::tiff::writer_session::WriterVec::empty()),
        }))
    }

    pub(crate) fn transform_in_place(
        &self,
        x: &mut [f64],
        y: &mut [f64],
        status: &mut [u8],
    ) -> Result<()> {
        if x.len() != y.len() || x.len() != status.len() {
            return Err(Error::Internal(
                "coordinate array and status lengths do not match".into(),
            ));
        }
        let count = x.len();
        let bytes = count
            .checked_mul(std::mem::size_of::<f64>())
            .ok_or_else(|| Error::ResourceLimit("coordinate array size overflows size_t".into()))?;
        let buffer = |data: *mut f64| ProjBuffer {
            abi_size: std::mem::size_of::<ProjBuffer>() as u32,
            reserved: 0,
            data: data.cast(),
            extent_bytes: bytes,
            offset_bytes: 0,
            stride_bytes: std::mem::size_of::<f64>(),
            count,
        };
        let x_pointer = x.as_mut_ptr();
        let y_pointer = y.as_mut_ptr();
        let io = TransformIo {
            abi_size: std::mem::size_of::<TransformIo>() as u32,
            reserved: 0,
            x: buffer(x_pointer),
            y: buffer(y_pointer),
            out_x: buffer(x_pointer),
            out_y: buffer(y_pointer),
            input_validity: ptr::null(),
            output_validity: ptr::null_mut(),
            status: StatusBuffer {
                abi_size: std::mem::size_of::<StatusBuffer>() as u32,
                reserved: 0,
                data: status.as_mut_ptr(),
                extent_bytes: status.len(),
                offset_bytes: 0,
                stride_bytes: 1,
                count,
            },
            failure_causes: ptr::null_mut(),
        };
        let mut error = proj_abi::error_record();
        let mut leases = self
            .working_leases
            .lock()
            .map_err(|_| Error::Internal("coordinate working lease lock poisoned".into()))?;
        leases.reserve_for(1)?;
        let operation = crate::tiff::writer_session::GuardedString::from_bytes(
            crate::tiff::writer_session::writer_format(format_args!(
                "execute {} coordinate plan",
                self.stage
            ))?,
        )?;
        let (_, lease) = crate::crs::prepare(&operation, |capacity, facts, operation| {
            let code = unsafe {
                cugeo_proj_transform_host(self.handle, &io, capacity, 0, facts, &mut error)
            };
            proj_abi::check(code, &error, operation)
        })?;
        if let Some(lease) = lease {
            leases.push(lease)?;
        }
        Ok(())
    }
}

impl Drop for CoordinatePlan {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { cugeo_proj_plan_release(self.handle) };
            self.handle = ptr::null_mut();
        }
    }
}
