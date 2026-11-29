// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::{
    copy_binary::{PgBatch, PgColumnValues},
    plan::{GeometryLayout, PostgisScanPlan},
};
use cugeo_geometry_cuda::{
    raw, Context, GeometryIdentity, HostWkbColumn, HostWkbDecoded, HostWkbFailure, HostWkbOffsets,
    WkbDecodeOptions,
};
use std::fmt;

/// How a batch's geometry column is decoded.
#[derive(Clone, Copy, Debug)]
pub struct GeometryDecodeOptions {
    /// Lay Z/M rows out as XY after validating them (planar operations).
    pub project_xy: bool,
    /// Request per-row statuses and SRIDs.
    pub row_outputs: bool,
    /// Geometry version identity. The caller asserts topology validity for
    /// this version, exactly as for any other ingest; decoding establishes no validity.
    pub version: (u64, u64),
}

#[derive(Debug)]
pub enum GeometryDecodeError {
    /// The named output is not a planned geometry column of this batch.
    NotGeometry(String),
    /// The batch does not have the plan's columns, so it came from another
    /// plan.
    BatchMismatch {
        plan_columns: usize,
        batch_columns: usize,
    },
    Decode(Box<HostWkbFailure>),
}

impl fmt::Display for GeometryDecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotGeometry(column) => {
                write!(f, "{column:?} is not a planned geometry column")
            }
            Self::BatchMismatch {
                plan_columns,
                batch_columns,
            } => write!(
                f,
                "batch has {batch_columns} columns but the plan has {plan_columns}"
            ),
            Self::Decode(failure) => failure.fmt(f),
        }
    }
}

impl std::error::Error for GeometryDecodeError {}

/// Decode geometry output `column` of `batch` on the device with the plan's
/// SRID as `identity.srid`. A row whose EWKB SRID differs fails the whole
/// batch with [`raw::CRS_MISMATCH`]; row numbers in diagnostics are relative
/// to `batch.first_row()`.
///
/// # Errors
/// Returns `BatchMismatch` for different column counts, `NotGeometry` for an
/// absent/nongeometry column or incompatible batch storage, or `Decode` with
/// the native WKB failure and any final row outputs.
pub fn decode_geometry_column(
    context: &Context,
    plan: &PostgisScanPlan,
    batch: &PgBatch,
    column: &str,
    options: GeometryDecodeOptions,
) -> Result<HostWkbDecoded, GeometryDecodeError> {
    if batch.columns().len() != plan.columns().len() {
        return Err(GeometryDecodeError::BatchMismatch {
            plan_columns: plan.columns().len(),
            batch_columns: batch.columns().len(),
        });
    }
    let not_geometry = || GeometryDecodeError::NotGeometry(column.to_string());
    let index = plan.column_index(column).ok_or_else(not_geometry)?;
    let geometry = plan.columns()[index].geometry.ok_or_else(not_geometry)?;
    let values = &batch.columns()[index];
    let PgColumnValues::Ewkb { offsets, data } = values.values() else {
        return Err(not_geometry());
    };
    let kind = match geometry.layout() {
        GeometryLayout::Point => raw::POINT,
        GeometryLayout::Region => raw::REGION,
        GeometryLayout::Any => raw::ANY,
    };
    let host = HostWkbColumn {
        payload: data,
        offsets: HostWkbOffsets::I32(offsets),
        validity: values.validity().map(|bitmap| (bitmap, 0)),
    };
    let (hi, lo) = options.version;
    let decode = WkbDecodeOptions {
        kind,
        project_xy: options.project_xy,
        identity: GeometryIdentity {
            hi,
            lo,
            assurance_hi: 0,
            assurance_lo: 0,
            assurance: raw::ASSURANCE_MISSING,
            srid: geometry.srid,
            srid_mode: cugeo_geometry_cuda::raw::SRID_UNIFORM,
        },
        // geometry_send omits the SRID exactly when it is 0; such a row
        // must not inherit a nonzero column SRID.
        postgis_srid: true,
        explicit_srid: false,
        row_status: options.row_outputs,
        row_srid: options.row_outputs,
    };
    context
        .decode_wkb_host(&host, &decode)
        .map_err(GeometryDecodeError::Decode)
}
