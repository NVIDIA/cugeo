// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Device-resident FileGDB geometry fields through the blocking SDK decoder.
use super::*;

impl Context {
    /// Decode bounded FileGDB fields into an owned SDK geometry, retaining row
    /// order, encoded axes, NULL/EMPTY and the descriptor's source identity.
    /// `FILEGDB_ADMIT_REJECTED` returns bounded malformed rows as NULL with
    /// their rejection codes; positive row counts require writable statuses.
    ///
    /// # Safety
    /// All device spans in `input`, including row statuses, must belong
    /// to its CUDA context/device and remain live and immutable (outputs writable)
    /// until this blocking call returns. Producer writes must be ordered on
    /// `producer_stream`. `allowed_axes` is explicit admission, not a schema
    /// HasM/HasZ inference. The C descriptor owns the remaining span/grid rules.
    ///
    /// # Errors
    /// Propagates native descriptor, field-decode, capacity, allocation or device
    /// errors and rejects inconsistent returned geometry metadata.
    pub unsafe fn decode_filegdb_device(
        &self,
        input: &raw::CudaFilegdbDesc,
    ) -> Result<(Geometry, Stats)> {
        let mut handle = std::ptr::null_mut();
        let mut stats = Stats::default();
        let mut diagnostic = raw::Diagnostic::default();
        // SAFETY: caller supplies the device-span/stream lifetime contract.
        let status = unsafe {
            (self.inner.client.api.decode_filegdb_device)(
                self.inner.handle.as_ptr(),
                input,
                &mut handle,
                &mut stats,
                &mut diagnostic,
            )
        };
        if let Err(mut error) = checked(status, &diagnostic) {
            error.stats = Some(Box::new(stats));
            return Err(error);
        }
        let geometry = Geometry {
            identity: input.identity,
            handle: nonnull(handle)?,
            context: self.clone(),
            rows: input.rows,
            kind: if input.geometry_type == 1 {
                raw::POINT
            } else {
                raw::REGION
            },
        };
        let mut info = raw::GeometryInfo::default();
        // SAFETY: geometry retains its context and the newly returned handle.
        checked(
            unsafe {
                (self.inner.client.api.geometry_info)(
                    self.inner.handle.as_ptr(),
                    geometry.handle.as_ptr(),
                    &mut info,
                    &mut diagnostic,
                )
            },
            &diagnostic,
        )?;
        geometry.validate_info(&info)?;
        Ok((geometry, stats))
    }
}
