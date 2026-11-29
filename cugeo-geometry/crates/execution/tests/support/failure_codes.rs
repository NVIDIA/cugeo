// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The codes a failed local-file query reports (stage, layer, native
//! status by C name, refusal class), as one value a test compares.

use cugeo_geometry_execution::failure::RefusalClass;
use cugeo_geometry_execution::{
    data::c_abi::cugeo_geometry_cudf_status_name,
    file_query::{FileQueryStage, RejectionLayer},
    query_cli::LocalFileQueryError,
};

/// The codes of a query stage failure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Codes {
    pub stage: FileQueryStage,
    pub layer: RejectionLayer,
    /// The `CUGEO_GEOMETRY_CUDF_*` C name of the native status, when the image raised it.
    pub native_status: Option<&'static str>,
    pub refusal_class: Option<RefusalClass>,
}

/// The codes of `error`; `None` when no query stage raised it.
pub fn codes(error: &LocalFileQueryError) -> Option<Codes> {
    error.stage_failure().map(|failure| Codes {
        stage: failure.stage(),
        layer: failure.layer(),
        native_status: failure
            .native_status()
            .map(|status| cugeo_geometry_cudf_status_name(status).unwrap_or("an undefined status")),
        refusal_class: failure.refusal_class(),
    })
}
