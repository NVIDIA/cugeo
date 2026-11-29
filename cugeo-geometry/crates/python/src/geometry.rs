// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Marshalling of retained geometry requests into shared typed execution.
use crate::query::{native_error, DeviceResult, RegisteredTable, Session};
use cugeo_geometry_execution::{
    data::InputId,
    engine::geometry::{self, GeometryRequest},
    file_query::{BoundQuery, FileQueryError, FileQueryStage},
    source::{BoundParquetSource, FileRelation, LocalFileCatalog},
};
use cugeo_geometry_plan::{CompilerLimits, SchemaSnapshot};
use pyo3::{exceptions::PyValueError, prelude::*};

pub(crate) fn submit(
    py: Python<'_>,
    session: &Session,
    rows: &RegisteredTable,
    scalar: Option<&RegisteredTable>,
    request: GeometryRequest,
) -> PyResult<DeviceResult> {
    let rows = rows.table()?;
    let scalar = scalar.map(RegisteredTable::table).transpose()?;
    submit_owned(py, session, &rows, scalar.as_ref(), request, false)
}

pub(crate) fn submit_owned(
    py: Python<'_>,
    session: &Session,
    rows: &cugeo_geometry_execution::native_grouped_request::RegisteredTable,
    scalar: Option<&cugeo_geometry_execution::native_grouped_request::RegisteredTable>,
    request: GeometryRequest,
    mapped: bool,
) -> PyResult<DeviceResult> {
    if let (
        Some(right),
        GeometryRequest::Paired {
            left,
            right: column,
            ..
        },
    ) = (scalar, &request)
    {
        if right.row_count() != rows.row_count() {
            return Err(PyValueError::new_err(
                "paired geometry sources must have equal lengths",
            ));
        }
        if !mapped {
            rows.require_paired_geometry(left, right, column)
                .map_err(native_error)?;
        }
    }
    if let Some(scalar) = scalar.filter(|_| {
        !matches!(
            request,
            GeometryRequest::Join { .. }
                | GeometryRequest::Nearest { .. }
                | GeometryRequest::Paired { .. }
        )
    }) {
        if scalar.row_count() != 1 {
            return Err(PyValueError::new_err(
                "a geometry scalar source must contain exactly one row",
            ));
        }
    }
    let mut inherited = Vec::new();
    let encoding = if matches!(
        request,
        GeometryRequest::SetSrid { .. } | GeometryRequest::Envelope { .. }
    ) {
        // ISO WKB canonicalizes all-empty Multi members that these requests retain.
        "ewkb"
    } else if matches!(request, GeometryRequest::Buffer { .. }) {
        "auto"
    } else {
        "geoarrow"
    };
    let result = session.submit_whole(
        py,
        encoding,
        || {
            let mut catalog = LocalFileCatalog::new();
            let mut bindings = vec![];
            for (name, table) in [("rows", Some(rows)), ("scalar", scalar)] {
                if let Some(table) = table {
                    let locator = FileRelation::new(name)
                        .map_err(|e| PyValueError::new_err(e.to_string()))?;
                    catalog
                        .insert_registered(locator.clone(), table.clone())
                        .map_err(|e| PyValueError::new_err(e.to_string()))?;
                    let source = catalog
                        .get(&locator)
                        .ok_or_else(|| PyValueError::new_err("missing geometry input"))?;
                    let input =
                        InputId::try_new(name).map_err(|e| PyValueError::new_err(e.to_string()))?;
                    bindings.push((
                        BoundParquetSource::new(source, input),
                        format!("{name}_occurrences"),
                    ));
                }
            }
            Ok(bindings)
        },
        |session, bindings, encoding| {
            session.execute_compiled(bindings, encoding, |discovery, environment, options| {
                if let GeometryRequest::Centroid { column }
                | GeometryRequest::Envelope { column }
                | GeometryRequest::SetSrid { column, .. }
                | GeometryRequest::Buffer { column, .. } = &request
                {
                    let mut declaration = discovery
                        .source_geometry()
                        .get(&("rows".into(), column.clone()))
                        .cloned()
                        .ok_or_else(|| {
                            FileQueryError::caused(
                                FileQueryStage::DataFrameCompilation,
                                cugeo_geometry_execution::engine::EngineError::MissingField.into(),
                            )
                        })?;
                    if matches!(
                        request,
                        GeometryRequest::Centroid { .. }
                            | GeometryRequest::Envelope { .. }
                            | GeometryRequest::Buffer { .. }
                    ) {
                        declaration.name = "0".into();
                    }
                    inherited.push(declaration);
                }
                let schema = SchemaSnapshot {
                    inputs: discovery.declarations().to_vec(),
                    ..SchemaSnapshot::default()
                };
                let outcome = geometry::compile(
                    &request,
                    "rows",
                    "scalar",
                    discovery.geometry_srids(),
                    &schema,
                    environment,
                    &CompilerLimits::default(),
                )
                .map_err(|error| {
                    FileQueryError::caused(FileQueryStage::DataFrameCompilation, error.into())
                })?;
                Ok(BoundQuery {
                    parameters: Vec::new(),
                    plan: FileQueryError::dataframe_plan(outcome)?,
                    declarations: schema,
                    semantics: environment.clone(),
                    options: options.clone(),
                })
            })
        },
    );
    let mut result = result?;
    result.source_geometry = inherited;
    Ok(result)
}

/// Stored identity of an authority pair in the pinned native metadata catalog.
#[pyfunction]
pub(crate) fn geometry_srid(authority: &str, code: i32) -> PyResult<Option<i32>> {
    let catalog = cugeo_geometry_plan::srid_catalog::catalog().map_err(|error| {
        PyValueError::new_err(format!("invalid stored SRID catalog: {error:?}"))
    })?;
    Ok(catalog.rows().iter().find_map(|row| {
        (row.auth_name.as_deref() == Some(authority) && row.auth_srid == Some(code))
            .then_some(row.srid)
    }))
}
