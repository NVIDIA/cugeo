// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The SQLSTATE and resource exhaustion of every `cugeo_geometry_cudf_status`. The build script renders them from
//! `backends/cudf/contracts/status-classes.toml` and `cugeo/geometry/cudf/api.h`
//! (`tools/abi_mirrors.py`).

include!(concat!(
    env!("OUT_DIR"),
    "/cugeo_geometry_cudf_status_classes.rs"
));

#[cfg(test)]
mod tests {
    #[test]
    fn buffer_errors_have_sqlstates_without_refusal_or_exhaustion() {
        use crate::data::c_abi::{
            cugeo_geometry_cudf_status_exhausts_host_memory,
            cugeo_geometry_cudf_status_exhausts_resources, cugeo_geometry_cudf_status_sqlstate,
            CUGEO_GEOMETRY_CUDF_INVALID_BUFFER_STYLE,
            CUGEO_GEOMETRY_CUDF_INVALID_MAKEVALID_PARAMETERS,
        };
        use crate::failure::{Cause, Outcome};
        use cugeo_geometry_plan::{Diagnostic, DiagnosticCode};
        for (code, state) in [
            (DiagnosticCode::InvalidBufferStyle, "XX000"),
            (DiagnosticCode::InvalidMakeValidParameters, "XX000"),
            (DiagnosticCode::NonFiniteDistance, "XX000"),
            (DiagnosticCode::NumericValueOutOfRange, "22003"),
            (DiagnosticCode::DivisionByZero, "22012"),
        ] {
            let cause = Cause::Binder(Diagnostic {
                code,
                subject: "ST_Buffer".into(),
                source: None,
                detail: "bounded error".into(),
            });
            assert_eq!(cause.outcome(), Outcome::Error);
            assert_eq!(cause.sqlstate(), Some(state));
        }
        assert_eq!(
            cugeo_geometry_cudf_status_sqlstate(CUGEO_GEOMETRY_CUDF_INVALID_BUFFER_STYLE),
            Some("XX000")
        );
        assert!(!cugeo_geometry_cudf_status_exhausts_host_memory(
            CUGEO_GEOMETRY_CUDF_INVALID_BUFFER_STYLE
        ));
        assert!(!cugeo_geometry_cudf_status_exhausts_resources(
            CUGEO_GEOMETRY_CUDF_INVALID_BUFFER_STYLE
        ));
        assert_eq!(
            cugeo_geometry_cudf_status_sqlstate(CUGEO_GEOMETRY_CUDF_INVALID_MAKEVALID_PARAMETERS),
            Some("XX000")
        );
        assert!(!cugeo_geometry_cudf_status_exhausts_resources(
            CUGEO_GEOMETRY_CUDF_INVALID_MAKEVALID_PARAMETERS
        ));
    }
}
