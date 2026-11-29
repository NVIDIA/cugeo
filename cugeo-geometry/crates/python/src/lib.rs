// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![warn(clippy::missing_errors_doc)]

//! Python marshaling for SQL and local-file query execution.
use cugeo_geometry_execution as sx;
use pyo3::prelude::*;

mod capsules;
mod dataframe;
mod geometry;
mod handle_slot;
mod memory_resource;
mod query;

#[pymodule]
fn _rust(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<dataframe::LazyFrame>()?;
    m.add_class::<dataframe::ColumnExpr>()?;
    m.add_class::<dataframe::LazyGrouped>()?;
    m.add_class::<query::Session>()?;
    m.add_class::<query::DeviceResult>()?;
    m.add_class::<query::ChunkedReader>()?;
    m.add_class::<query::PreparedGeometry>()?;
    m.add_class::<query::RegisteredTable>()?;
    m.add_class::<query::HostTable>()?;
    m.add_function(wrap_pyfunction!(query::build_identity, m)?)?;
    m.add_function(wrap_pyfunction!(query::set_device_reserve_policy, m)?)?;
    m.add_function(wrap_pyfunction!(query::check_capsule_kwargs, m)?)?;
    m.add_function(wrap_pyfunction!(query::missing_capability_error, m)?)?;
    m.add_function(wrap_pyfunction!(query::resource_limit_error, m)?)?;
    m.add_function(wrap_pyfunction!(query::live_device_export_schemas, m)?)?;
    m.add_function(wrap_pyfunction!(geometry::geometry_srid, m)?)?;
    m.add("QueryError", query::query_error_type(m.py())?)?;
    m.add("NATIVE_STATUS", query::native_status_codes(m.py())?)?;
    m.add(
        "CRS_DEFINITION_DIGEST",
        cugeo_geometry_plan::property_digest("spatial:crs")
            .expect("registered CRS property")
            .to_string(),
    )?;
    m.add(
        "MINIMUM_DEVICE_MEMORY_LIMIT_BYTES",
        sx::data::c_abi::CUGEO_GEOMETRY_CUDF_MINIMUM_DEVICE_MEMORY_LIMIT_BYTES,
    )?;
    Ok(())
}
