// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The `cugeo-geometry-query` failure record: one JSON object per failed run, written as
//! a single standard-error line, and the exit status of each failure kind.

use super::{CliArgumentError, LoadQueryError, LocalFileQueryError};
use crate::{
    data::c_abi::cugeo_geometry_cudf_status_name,
    failure::RefusalClass,
    file_query::{FileQueryError, RejectionLayer},
};

/// The `query_error` value of every record this module writes; it changes
/// only when a field changes meaning or is removed.
pub const FAILURE_RECORD_FORMAT: u32 = 2;

/// The step of `cugeo-geometry-query` a failure belongs to, each with its own exit status.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CliFailureKind {
    /// Invalid command-line arguments. Exit status 2.
    Usage,
    /// The SQL file cannot be read or is empty. Exit status 3.
    Input,
    /// The native image or the device cannot be set up: bootstrap
    /// environment, digest pin, image load, device memory configuration.
    /// Exit status 4.
    Bootstrap,
    /// The query failed or was refused, including a result with no text
    /// output; a stage failure carries its stage, layer, refusal class and
    /// native status. Exit status 5.
    Query,
    /// The result cannot be written. Exit status 6.
    Output,
}

impl CliFailureKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Usage => "usage",
            Self::Input => "input",
            Self::Bootstrap => "bootstrap",
            Self::Query => "query",
            Self::Output => "output",
        }
    }

    pub const fn exit_status(self) -> i32 {
        match self {
            Self::Usage => 2,
            Self::Input => 3,
            Self::Bootstrap => 4,
            Self::Query => 5,
            Self::Output => 6,
        }
    }
}

/// A failed `cugeo-geometry-query` run.
#[derive(Debug)]
pub enum CliFailure {
    Usage(CliArgumentError),
    Input(LoadQueryError),
    /// Bootstrap, query execution or writing the result; the error's variant
    /// decides the kind: a native failure outside a query stage is a
    /// bootstrap's ([`LocalFileQueryError::Native`]) or a query's
    /// ([`LocalFileQueryError::QuerySizing`]), whatever its status.
    Run(LocalFileQueryError),
}

impl CliFailure {
    pub fn kind(&self) -> CliFailureKind {
        match self {
            Self::Usage(_) => CliFailureKind::Usage,
            Self::Input(_) => CliFailureKind::Input,
            Self::Run(error) => match error {
                LocalFileQueryError::MissingEnvironment(_)
                | LocalFileQueryError::EmptyEnvironment(_)
                | LocalFileQueryError::InvalidDigest(_)
                | LocalFileQueryError::Native(_)
                | LocalFileQueryError::ConflictingLibrary(_)
                | LocalFileQueryError::DeviceMemoryLimitBelowMinimum { .. } => {
                    CliFailureKind::Bootstrap
                }
                LocalFileQueryError::QuerySizing(_)
                | LocalFileQueryError::Query(_)
                | LocalFileQueryError::Failed(_)
                | LocalFileQueryError::FrontendExport(_)
                | LocalFileQueryError::ResourceLimit { .. }
                | LocalFileQueryError::SessionClosed => CliFailureKind::Query,
                LocalFileQueryError::Output(_) => CliFailureKind::Output,
            },
        }
    }

    fn run_error(&self) -> Option<&LocalFileQueryError> {
        match self {
            Self::Run(error) => Some(error),
            Self::Usage(_) | Self::Input(_) => None,
        }
    }

    /// The failure record. Every field is present; a field the failure does
    /// not determine is `null`.
    ///
    /// - `query_error`: [`FAILURE_RECORD_FORMAT`].
    /// - `kind`: [`CliFailureKind::as_str`].
    /// - `stage`:
    ///   [`FileQueryStage::as_str`](crate::file_query::FileQueryStage::as_str)
    ///   of a query stage failure, or `export` for a frontend export refusal.
    /// - `layer`: [`RejectionLayer::as_str`] of
    ///   [`LocalFileQueryError::layer`]: a query stage failure's, or `native`
    ///   for a native failure outside a stage that has a native status, or
    ///   `frontend` for a frontend export refusal.
    /// - `refusal_class`: [`RefusalClass::as_str`] of
    ///   [`LocalFileQueryError::refusal_class`]: a query stage's refusal, the
    ///   class of a native status outside a stage, `resource_limit` for a
    ///   device with no free MiB to size a context or query from, or
    ///   `missing_capability` for a bootstrap failure whose image a library
    ///   loaded first keeps from loading.
    /// - `native_status`, `native_status_name`: the `CUGEO_GEOMETRY_CUDF_*` status and its
    ///   C enumerator name, when the native image raised the failure, in a
    ///   query stage or outside one.
    /// - `sql_code`: the SQL frontend's `SqlCode` name, for `sql_compilation`.
    /// - `deciding_origin`, `deciding_code`, `deciding_subject`, `deciding_source`,
    ///   `deciding_payload`: the common cause's origin/code, tagged subject,
    ///   optional Source and structured payload; all null without a cause.
    /// - `sqlstate`: [`LocalFileQueryError::sqlstate`].
    /// - `device_memory_exhausted`:
    ///   [`LocalFileQueryError::exhausts_device_memory`]; for a failure with
    ///   neither a stage nor a native status, `true` only for a device with
    ///   no free MiB to size a context or query from, which has no `stage`,
    ///   `layer` or `native_status` and the `sqlstate` of
    ///   `CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED`.
    /// - `host_memory_exhausted`: [`LocalFileQueryError::exhausts_host_memory`],
    ///   including frontend export refusals.
    /// - `message`: the human-readable text; never parse it.
    pub fn record(&self) -> serde_json::Value {
        let run = self.run_error();
        let stage = run.and_then(LocalFileQueryError::stage_failure);
        let native_status = run.and_then(LocalFileQueryError::native_status);
        let message = match self {
            Self::Usage(error) => format!("{error}; run cugeo-geometry-query --help for usage"),
            Self::Input(error) => error.to_string(),
            Self::Run(error) => error.to_string(),
        };
        let mut record = serde_json::json!({
            "query_error": FAILURE_RECORD_FORMAT,
            "kind": self.kind().as_str(),
            "stage": run.and_then(LocalFileQueryError::stage),
            "layer": run.and_then(LocalFileQueryError::layer).map(RejectionLayer::as_str),
            "refusal_class": run.and_then(LocalFileQueryError::refusal_class).map(RefusalClass::as_str),
            "native_status": native_status,
            "native_status_name": native_status.and_then(cugeo_geometry_cudf_status_name),
            "sql_code": stage.and_then(FileQueryError::sql_code).map(|code| format!("{code:?}")),
            "sqlstate": run.and_then(LocalFileQueryError::sqlstate),
            "device_memory_exhausted": run.is_some_and(LocalFileQueryError::exhausts_device_memory),
            "host_memory_exhausted": run.is_some_and(LocalFileQueryError::exhausts_host_memory),
            "message": message,
        });
        let fields = crate::failure::DecidingFields::of(stage.and_then(FileQueryError::cause));
        record.as_object_mut().unwrap().extend(
            serde_json::to_value(fields)
                .unwrap()
                .as_object()
                .unwrap()
                .clone(),
        );
        record
    }
}
