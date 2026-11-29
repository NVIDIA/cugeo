// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Host-resident WKB/EWKB decode (`cugeo_geometry_cuda_geometry_decode_wkb_host`).
//!
//! The SDK stages the column in its own device memory and runs the device
//! decoder, so the record, SRID and per-row status contracts are exactly those
//! of `cugeo_geometry_cuda_geometry_decode_wkb_device`.
use super::*;

/// Arrow `Binary` (`i32`) or `LargeBinary` (`i64`) offsets: `rows + 1`
/// nondecreasing byte offsets into the payload.
#[derive(Clone, Copy, Debug)]
pub enum HostWkbOffsets<'a> {
    I32(&'a [i32]),
    I64(&'a [i64]),
}

/// A borrowed host WKB column in Arrow binary layout.
#[derive(Clone, Copy, Debug)]
pub struct HostWkbColumn<'a> {
    pub payload: &'a [u8],
    pub offsets: HostWkbOffsets<'a>,
    /// Arrow LSB-first validity bitmap and its starting bit, or `None` when
    /// every row is present.
    pub validity: Option<(&'a [u8], u64)>,
}

/// Decode request options.
#[derive(Clone, Copy, Debug)]
pub struct WkbDecodeOptions {
    /// [`raw::POINT`], [`raw::REGION`] or [`raw::ANY`].
    pub kind: u32,
    /// Validate Z/M but lay every row out as XY ([`raw::WKB_DECODE_PROJECT_XY`]).
    pub project_xy: bool,
    /// Its `srid` is the column SRID: a record without an EWKB SRID inherits
    /// it, and an EWKB SRID that differs is `SRID_MISMATCH` (the decode then
    /// fails with [`raw::CRS_MISMATCH`]), unless `explicit_srid` overrides it.
    pub identity: GeometryIdentity,
    /// Records are EWKB: one without an EWKB SRID has SRID 0 rather
    /// than inheriting `identity.srid` ([`raw::WKB_POSTGIS_SRID`]).
    pub postgis_srid: bool,
    /// Every present record uses `identity.srid`, including zero, overriding
    /// root EWKB SRIDs and `postgis_srid` ([`raw::WKB_EXPLICIT_SRID`]).
    /// Coordinates, dimensions and member-SRID refusals are unchanged.
    pub explicit_srid: bool,
    /// Request the per-row `CUGEO_GEOMETRY_CUDA_WKB_ROW_*` statuses.
    pub row_status: bool,
    /// Request the per-row SRIDs.
    pub row_srid: bool,
}

/// Column facts and the requested per-row outputs. The row vectors are empty
/// unless requested and `report.row_statuses_final` is 1.
#[derive(Clone, Debug)]
pub struct WkbDecodeOutputs {
    pub report: raw::CudaWkbDecodeReport,
    pub row_status: Vec<u8>,
    pub row_srid: Vec<i32>,
}

/// A successful host decode.
pub struct HostWkbDecoded {
    pub geometry: Geometry,
    pub stats: Stats,
    pub outputs: WkbDecodeOutputs,
}

/// A failed host decode, with whatever facts the decoder reported.
#[derive(Debug)]
pub struct HostWkbFailure {
    pub error: Error,
    pub outputs: WkbDecodeOutputs,
}

impl fmt::Display for HostWkbFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.error.fmt(f)
    }
}

impl std::error::Error for HostWkbFailure {}

impl Context {
    /// Decode a host WKB/EWKB column into provider-owned device geometry.
    ///
    /// The call is blocking; `column` is borrowed only until it returns. The
    /// decode fails closed: any failing row fails the whole column, and the
    /// failure carries the report and (when final) the per-row outputs.
    ///
    /// # Errors
    /// Returns a [`HostWkbFailure`] for invalid offsets, malformed or unsupported
    /// records, SRID mismatch, native resource/device failures or inconsistent output
    /// metadata. Row outputs are cleared unless the native report marks them final.
    pub fn decode_wkb_host(
        &self,
        column: &HostWkbColumn<'_>,
        options: &WkbDecodeOptions,
    ) -> std::result::Result<HostWkbDecoded, Box<HostWkbFailure>> {
        let mut outputs = WkbDecodeOutputs {
            report: raw::CudaWkbDecodeReport::default(),
            row_status: Vec::new(),
            row_srid: Vec::new(),
        };
        let fail =
            |error: Error, outputs: WkbDecodeOutputs| Box::new(HostWkbFailure { error, outputs });
        let api = &self.inner.client.api;
        let (decode, geometry_info) = (api.decode_wkb_host, api.geometry_info);
        let (offsets, offsets_bytes, rows, mut flags) = match column.offsets {
            HostWkbOffsets::I32(values) => (values.as_ptr(), bytes(values), values.len(), 0),
            HostWkbOffsets::I64(values) => (
                values.as_ptr().cast::<i32>(),
                bytes(values),
                values.len(),
                raw::WKB_OFFSETS_INT64,
            ),
        };
        let offsets_bytes = match offsets_bytes {
            Ok(value) => value,
            Err(error) => return Err(fail(error, outputs)),
        };
        let Some(rows) = rows.checked_sub(1) else {
            return Err(fail(
                Error::new(1, "WKB offsets need rows + 1 entries"),
                outputs,
            ));
        };
        if options.project_xy {
            flags |= raw::WKB_DECODE_PROJECT_XY;
        }
        if options.postgis_srid {
            flags |= raw::WKB_POSTGIS_SRID;
        }
        if options.explicit_srid {
            flags |= raw::WKB_EXPLICIT_SRID;
        }
        if options.row_status {
            outputs.row_status = vec![0; rows];
        }
        if options.row_srid {
            outputs.row_srid = vec![0; rows];
        }
        let mut descriptor = raw::WkbHostColumnDesc {
            kind: options.kind,
            flags,
            rows: rows as u64,
            payload_bytes: column.payload.len() as u64,
            payload: column.payload.as_ptr(),
            offsets,
            offsets_bytes,
            identity: options.identity,
            validity_encoding: raw::WKB_VALIDITY_ALL_VALID,
            report: &mut outputs.report,
            ..Default::default()
        };
        if let Some((bitmap, bit_offset)) = column.validity {
            descriptor.validity = bitmap.as_ptr();
            descriptor.validity_bytes = bitmap.len() as u64;
            descriptor.validity_bit_offset = bit_offset;
            descriptor.validity_encoding = raw::WKB_VALIDITY_ARROW_BITMAP;
        }
        if options.row_status {
            descriptor.row_status = outputs.row_status.as_mut_ptr();
            descriptor.row_status_bytes = rows as u64;
        }
        if options.row_srid {
            descriptor.row_srid = outputs.row_srid.as_mut_ptr();
            descriptor.row_srid_bytes = rows as u64 * 4;
        }
        let mut handle = std::ptr::null_mut();
        let mut stats = Stats::default();
        let mut d = raw::Diagnostic::default();
        // SAFETY: every descriptor span is a checked host slice borrowed (or,
        // for the outputs, exclusively owned) for this blocking call.
        let status = unsafe {
            decode(
                self.inner.handle.as_ptr(),
                &descriptor,
                &mut handle,
                &mut stats,
                &mut d,
            )
        };
        if outputs.report.row_statuses_final != 1 {
            outputs.row_status.clear();
            outputs.row_srid.clear();
        }
        if let Err(mut error) = checked(status, &d) {
            error.stats = Some(Box::new(stats));
            return Err(fail(error, outputs));
        }
        let handle = match nonnull(handle) {
            Ok(handle) => handle,
            Err(error) => return Err(fail(error, outputs)),
        };
        let mut geometry = Geometry {
            identity: options.identity,
            handle,
            context: self.clone(),
            rows: rows as u64,
            kind: 0,
        };
        let mut info = raw::GeometryInfo::default();
        // SAFETY: `geometry` owns the handle and retains this context.
        let described = checked(
            unsafe {
                geometry_info(
                    self.inner.handle.as_ptr(),
                    geometry.handle.as_ptr(),
                    &mut info,
                    &mut d,
                )
            },
            &d,
        );
        if let Err(error) = described {
            return Err(fail(error, outputs));
        }
        if options.kind != raw::ANY && info.kind != options.kind {
            return Err(fail(
                Error::new(3, "decoded geometry kind differs from the request"),
                outputs,
            ));
        }
        geometry.kind = info.kind;
        if let Err(error) = geometry.validate_info(&info) {
            return Err(fail(error, outputs));
        }
        Ok(HostWkbDecoded {
            geometry,
            stats,
            outputs,
        })
    }
}
