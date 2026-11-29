// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The refusal class, SQLSTATE and memory exhaustion a native failure with
//! each `cugeo_geometry_cudf_status` carries, written by hand from the statuses' meaning in
//! `cugeo/geometry/cudf/api.h`, the refusal-class rule and PostgreSQL's SQLSTATEs:
//! the oracle for the generated functions of
//! `backends/cudf/contracts/status-classes.toml` and the failure
//! records built from them. It never reads the table or its renderings, so a
//! changed row fails the tests until this table changes with it. Included by
//! `#[path]` from the crate's unit tests and its integration tests.

/// What a failure with one status carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Expected {
    /// The C enumerator name.
    pub name: &'static str,
    /// The refusal class's record name; `None` when the failure is no refusal.
    pub refusal: Option<&'static str>,
    /// The failure's SQLSTATE; `None` when neither the status nor a refusal
    /// class determines one.
    pub sqlstate: Option<&'static str>,
    /// Whether a smaller unit of work may fit.
    pub exhausts_resources: bool,
    /// Whether host memory, not device memory, ran out.
    pub exhausts_host_memory: bool,
}

/// The memory a resource-limit status reports exhausted, if any.
#[derive(Clone, Copy)]
enum Exhausts {
    Nothing,
    Device,
    Host,
}
use Exhausts::{Device, Host, Nothing};

const fn error(name: &'static str, sqlstate: Option<&'static str>) -> Expected {
    Expected {
        name,
        refusal: None,
        sqlstate,
        exhausts_resources: false,
        exhausts_host_memory: false,
    }
}

const fn refused(
    name: &'static str,
    refusal: &'static str,
    sqlstate: &'static str,
    exhausts: Exhausts,
) -> Expected {
    Expected {
        name,
        refusal: Some(refusal),
        sqlstate: Some(sqlstate),
        exhausts_resources: !matches!(exhausts, Nothing),
        exhausts_host_memory: matches!(exhausts, Host),
    }
}

/// One row per failure status of `cugeo/geometry/cudf/api.h` (every status but
/// `CUGEO_GEOMETRY_CUDF_SUCCESS`).
pub const EXPECTED: &[Expected] = &[
    // ABI misuse, mismatched inputs and contract violations: errors with no
    // SQLSTATE of their own.
    error("CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT", None),
    error("CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO", None),
    // A configured extent or capacity: PostgreSQL's insufficient resources.
    refused(
        "CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED",
        "resource_limit",
        "53000",
        Device,
    ),
    error("CUGEO_GEOMETRY_CUDF_INVALID_IDENTITY", None),
    error("CUGEO_GEOMETRY_CUDF_DUPLICATE_FIELD", None),
    error("CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH", None),
    error("CUGEO_GEOMETRY_CUDF_NULLABILITY_MISMATCH", None),
    error("CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH", None),
    error("CUGEO_GEOMETRY_CUDF_INVALID_VALIDITY", None),
    error("CUGEO_GEOMETRY_CUDF_RESIDENCY_MISMATCH", None),
    error("CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH", None),
    error("CUGEO_GEOMETRY_CUDF_DEVICE_MISMATCH", None),
    error("CUGEO_GEOMETRY_CUDF_PRODUCER_MISMATCH", None),
    error("CUGEO_GEOMETRY_CUDF_STALE_DATA", None),
    error("CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH", None),
    // Device memory, or the backend's own host containers: PostgreSQL's out
    // of memory.
    refused(
        "CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED",
        "resource_limit",
        "53200",
        Device,
    ),
    error("CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE", Some("XX000")),
    // The image lacks the operation: a capability gap, feature not supported.
    refused(
        "CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH",
        "missing_capability",
        "0A000",
        Nothing,
    ),
    error("CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH", None),
    error("CUGEO_GEOMETRY_CUDF_QUALIFICATION_MISMATCH", None),
    error("CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL", None),
    // An I/O failure is no refusal and no resource a retry may find: io_error.
    error("CUGEO_GEOMETRY_CUDF_IO_ERROR", Some("58030")),
    error("CUGEO_GEOMETRY_CUDF_CARDINALITY_VIOLATION", Some("21000")),
    // Refused by admission or the data's layout; another route may answer.
    refused(
        "CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE",
        "missing_capability",
        "0A000",
        Nothing,
    ),
    error("CUGEO_GEOMETRY_CUDF_DATA_CONTRACT", None),
    // PostgreSQL's value-domain data exceptions, one status per condition.
    error(
        "CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE",
        Some("22003"),
    ),
    // PostgreSQL answers; cuGeo's implementation bound is a capability gap.
    refused(
        "CUGEO_GEOMETRY_CUDF_VALUE_LIMIT_EXCEEDED",
        "missing_capability",
        "0A000",
        Nothing,
    ),
    // The SQL oracle's "Geometry SRID (x) does not match column SRID (y)".
    error("CUGEO_GEOMETRY_CUDF_SRID_MISMATCH", Some("22023")),
    error("CUGEO_GEOMETRY_CUDF_INVALID_GEOGRAPHY_CRS", Some("22023")),
    // The SQL oracle's "Operation on mixed SRID geometries".
    error("CUGEO_GEOMETRY_CUDF_MIXED_SRID", Some("XX000")),
    // Host memory, of staging or of the SDK: PostgreSQL's out of memory.
    refused(
        "CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED",
        "resource_limit",
        "53200",
        Host,
    ),
    // The SQL oracle's "Tolerance cannot be less than zero".
    error("CUGEO_GEOMETRY_CUDF_NEGATIVE_RADIUS", Some("XX000")),
    // Captured ST_Buffer "distance must be a finite value".
    error("CUGEO_GEOMETRY_CUDF_NON_FINITE_DISTANCE", Some("XX000")),
    error(
        "CUGEO_GEOMETRY_CUDF_DISTANCE_EVALUATION_FAILED",
        Some("XX000"),
    ),
    error("CUGEO_GEOMETRY_CUDF_INVALID_NTILE_ARGUMENT", Some("22014")),
    error(
        "CUGEO_GEOMETRY_CUDF_INVALID_PRECEDING_OR_FOLLOWING_SIZE",
        Some("22013"),
    ),
    error("CUGEO_GEOMETRY_CUDF_INVALID_BUFFER_STYLE", Some("XX000")),
    // The SQL oracle's WKB parser errors on an evaluated row.
    error("CUGEO_GEOMETRY_CUDF_INVALID_WKB", Some("XX000")),
    // A geometry engine's failure on a demanded row, the SQL oracle's XX000.
    error(
        "CUGEO_GEOMETRY_CUDF_GEOMETRY_EVALUATION_FAILED",
        Some("XX000"),
    ),
    error(
        "CUGEO_GEOMETRY_CUDF_INVALID_MAKEVALID_PARAMETERS",
        Some("XX000"),
    ),
    error("CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO", Some("22012")),
    error(
        "CUGEO_GEOMETRY_CUDF_DATETIME_VALUE_OUT_OF_RANGE",
        Some("22008"),
    ),
    // PostGIS's ST_Transform SRID errors ("Cannot find SRID (n) in
    // spatial_ref_sys", target or source 0, an invalid reserved SRID).
    error("CUGEO_GEOMETRY_CUDF_TRANSFORM_SRID", Some("XX000")),
    // PostGIS's "transform: Invalid coordinate".
    error("CUGEO_GEOMETRY_CUDF_TRANSFORM_COORDINATE", Some("XX000")),
];

/// The expected row of the status named `name`; panics when the table has
/// none, so a status added to `cugeo/geometry/cudf/api.h` fails until it gets one.
pub fn expected(name: &str) -> Expected {
    let rows: Vec<&Expected> = EXPECTED.iter().filter(|row| row.name == name).collect();
    assert_eq!(rows.len(), 1, "{name}: expected rows {rows:?}");
    *rows[0]
}
