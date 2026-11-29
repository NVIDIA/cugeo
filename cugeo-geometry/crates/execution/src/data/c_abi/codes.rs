// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

/// Largest row count of one materialized cugeo-geometry-cudf table: a complete input,
/// one streamed chunk, or a result. libcudf columns are indexed by the signed
/// Int32 `size_type`, so this bound is inherent per table.
pub const CUGEO_GEOMETRY_CUDF_MAX_ROWS: u64 = i32::MAX as u64;
/// Largest total row count of one streamed input. Chunks stay within
/// [`CUGEO_GEOMETRY_CUDF_MAX_ROWS`]; the total is bounded only by the signed Int64 COUNT/SUM
/// domain its exact aggregate state must represent.
pub const CUGEO_GEOMETRY_CUDF_MAX_STREAMED_ROWS: u64 = i64::MAX as u64;

/// The C enumerator name of `status`, such as `"CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE"`;
/// `None` for a value the ABI does not define.
pub fn cugeo_geometry_cudf_status_name(status: i32) -> Option<&'static str> {
    CUGEO_GEOMETRY_CUDF_STATUSES
        .iter()
        .find(|&&(_, value)| value == status)
        .map(|&(name, _)| name)
}
