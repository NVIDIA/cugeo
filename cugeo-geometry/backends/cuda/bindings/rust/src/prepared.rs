// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Operation-preserving prepared CountRows over the complete declared join domain.
use super::*;
pub(super) struct PreparedApi {
    pub info: raw::IndexGetInfo,
    pub(super) execute: raw::ExecutePrepared,
}
impl PreparedApi {
    pub(super) unsafe fn load(library: &Library) -> Result<Self> {
        // SAFETY: Client::load requires trusted code implementing public signatures.
        unsafe {
            Ok(Self {
                info: *library
                    .get(b"cugeo_geometry_cuda_index_get_info\0")
                    .map_err(load_error)?,
                execute: *library
                    .get(b"cugeo_geometry_cuda_execute_prepared\0")
                    .map_err(load_error)?,
            })
        }
    }
}
impl Context {
    pub(super) fn index_info(&self, index: &Index) -> Result<raw::IndexInfo> {
        let api = &self.inner.client.api.prepared;
        let mut info = raw::IndexInfo::default();
        let mut diagnostic = raw::Diagnostic::default();
        checked(
            unsafe { (api.info)(index.handle.as_ptr(), &mut info, &mut diagnostic) },
            &diagnostic,
        )?;
        if info.provider != self.inner.client.api.build.provider {
            return Err(Error::new(9, "prepared index provider differs"));
        }
        Ok(info)
    }
    /// Group by original nullable region keys with CountRows, preserving SQL
    /// operand orientation. The selected left domain is its complete input;
    /// native evaluation applies strictness/empty/CRS guards before pruning.
    ///
    /// # Errors
    /// Returns `WRONG_OWNER` for foreign contexts, or native stale-index, evaluated
    /// CRS, capacity, allocation or device errors.
    pub fn grouped_predicate_counts(
        &self,
        points: &Geometry,
        index: &Index,
        operation: PointRegionOperation,
        order: OperandOrder,
    ) -> Result<DeviceResult> {
        self.same(&points.context)?;
        self.same(&index.context)?;
        let api = &self.inner.client.api.prepared;
        let info = &index.prepared_info;
        let request = raw::PreparedRequest {
            operation: operation as u32,
            operand_order: order as u32,
            consumer: 1,
            left_count: match order {
                OperandOrder::PointRegion => points.rows,
                OperandOrder::RegionPoint => info.rows,
            },
            expected_region_identity: info.region_identity,
            expected_key_version_hi: info.key_version_hi,
            expected_key_version_lo: info.key_version_lo,
            ..Default::default()
        };
        let mut handle = std::ptr::null_mut();
        let mut stats = Stats::default();
        let mut diagnostic = raw::Diagnostic::default();
        let code = unsafe {
            (api.execute)(
                self.inner.handle.as_ptr(),
                points.handle.as_ptr(),
                index.handle.as_ptr(),
                &request,
                &mut handle,
                &mut stats,
                &mut diagnostic,
            )
        };
        self.result(code, handle, stats, &diagnostic)
    }
}
impl Index {
    /// Metadata captured and validated once at preparation.
    pub fn prepared_info(&self) -> &raw::IndexInfo {
        &self.prepared_info
    }
}
