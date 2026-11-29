// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Owned deferred intent and release-aware registration dependencies. Only
//! collection acquires native handles or discovers declarations.
mod read_file;
mod scalar;
use crate::query::{query_error, ChunkedReader, DeviceResult, RegisteredTable, Session};
use cugeo_geometry_execution::{
    data::InputId,
    dataframe::{self as df, SourceDescriptor},
    file_query::{BoundQuery, BoundQueryOptions, FileQueryError},
    native_grouped_request::NativeFileCatalogDiscovery,
    query_cli::LocalFileQueryError,
    source::{BoundParquetSource, FileRelation, FileSource, LocalFileCatalog},
};
use cugeo_geometry_plan::{CompilerLimits, SchemaSnapshot, SemanticEnvironment};
use pyo3::{
    exceptions::{PyTypeError, PyValueError},
    prelude::*,
    types::{PyBool, PyList, PyString, PyTuple},
};
pub(crate) use read_file::read_file;

fn intent_error(error: df::DataFrameError) -> PyErr {
    if matches!(error, df::DataFrameError::InvalidOption { .. }) {
        return PyValueError::new_err(error.to_string());
    }
    query_error(LocalFileQueryError::Failed(FileQueryError::dataframe(
        error,
    )))
}
fn catalog_error(error: cugeo_geometry_execution::source::FileCatalogError) -> PyErr {
    query_error(LocalFileQueryError::Failed(FileQueryError::source_binding(
        &error,
    )))
}

#[pyclass(frozen, name = "LazyFrame", module = "cugeo.geometry._rust")]
pub(crate) struct LazyFrame {
    intent: df::LazyFrame,
    registered: Vec<(df::SourceKey, Py<RegisteredTable>)>,
}

#[pyclass(frozen, name = "ColumnExpr", module = "cugeo.geometry._rust")]
pub(crate) struct ColumnExpr {
    _intent: df::ColumnExpr,
    _registered: Vec<(df::SourceKey, Py<RegisteredTable>)>,
}

#[pyclass(frozen, name = "LazyGrouped", module = "cugeo.geometry._rust")]
pub(crate) struct LazyGrouped {
    intent: df::LazyGrouped,
    registered: Vec<(df::SourceKey, Py<RegisteredTable>)>,
}

fn call_error(error: df::DataFrameError) -> PyErr {
    match error {
        df::DataFrameError::EmptyGroupingKeys
        | df::DataFrameError::EmptyAggregates
        | df::DataFrameError::UnknownAggregate(_) => PyValueError::new_err(error.to_string()),
        other => intent_error(other),
    }
}

#[pymethods]
impl LazyGrouped {
    fn agg(&self, py: Python<'_>, named: Vec<(String, Bound<'_, PyAny>)>) -> PyResult<LazyFrame> {
        let mut descriptors = vec![];
        for (name, descriptor) in named {
            let pair = descriptor.cast::<PyTuple>().map_err(|_| {
                PyTypeError::new_err("aggregate descriptor must be a two-tuple of text")
            })?;
            if pair.len() != 2 {
                return Err(PyTypeError::new_err(
                    "aggregate descriptor must be a two-tuple of text",
                ));
            }
            descriptors.push((
                name,
                (
                    pair.get_item(0)?.extract::<String>()?,
                    pair.get_item(1)?.extract::<String>()?,
                ),
            ));
        }
        let named = descriptors
            .iter()
            .map(|(name, (column, aggregate))| {
                (name.as_str(), (column.as_str(), aggregate.as_str()))
            })
            .collect::<Vec<_>>();
        Ok(LazyFrame {
            intent: self.intent.agg(&named).map_err(call_error)?,
            registered: clone_dependencies(py, &self.registered),
        })
    }
    fn size(&self, py: Python<'_>, name: &str) -> PyResult<LazyFrame> {
        Ok(LazyFrame {
            intent: self.intent.size(name).map_err(call_error)?,
            registered: clone_dependencies(py, &self.registered),
        })
    }
}

#[pymethods]
impl LazyFrame {
    #[new]
    #[pyo3(signature = (source_json=None, registered=None))]
    fn new(source_json: Option<&str>, registered: Option<Py<RegisteredTable>>) -> PyResult<Self> {
        let source = match (source_json, &registered) {
            (Some(json), None) => {
                let file: FileSource = serde_json::from_str(json)
                    .map_err(|error| PyValueError::new_err(error.to_string()))?;
                df::Source::new(&file).map_err(intent_error)?
            }
            (None, Some(_)) => df::Source::registered(),
            _ => {
                return Err(PyValueError::new_err(
                    "supply one file or registered source",
                ))
            }
        };
        Ok(Self {
            intent: source.read().map_err(intent_error)?,
            registered: registered
                .into_iter()
                .map(|table| (source.key().clone(), table))
                .collect(),
        })
    }

    fn groupby(
        &self,
        py: Python<'_>,
        keys: &Bound<'_, PyAny>,
        dropna: &Bound<'_, PyAny>,
        sort: &Bound<'_, PyAny>,
        as_index: &Bound<'_, PyAny>,
    ) -> PyResult<LazyGrouped> {
        let labels = if keys.is_instance_of::<PyString>() {
            vec![keys.extract::<String>()?]
        } else if keys.is_instance_of::<PyList>() || keys.is_instance_of::<PyTuple>() {
            keys.extract::<Vec<String>>()?
        } else {
            return Err(PyTypeError::new_err(
                "keys must be text or a nonempty list/tuple of text",
            ));
        };
        let boolean = |value: &Bound<'_, PyAny>| {
            if !value.is_instance_of::<PyBool>() {
                return Err(PyTypeError::new_err("grouping options must be bool"));
            }
            value.extract::<bool>()
        };
        let intent = self
            .intent
            .groupby(
                &labels.iter().map(String::as_str).collect::<Vec<_>>(),
                boolean(dropna)?,
                boolean(sort)?,
                boolean(as_index)?,
            )
            .map_err(call_error)?;
        Ok(LazyGrouped {
            intent,
            registered: clone_dependencies(py, &self.registered),
        })
    }

    fn column(&self, py: Python<'_>, name: &str) -> PyResult<ColumnExpr> {
        Ok(ColumnExpr {
            _intent: self.intent.column(name).map_err(intent_error)?,
            _registered: clone_dependencies(py, &self.registered),
        })
    }

    #[getter]
    fn geometry(&self, py: Python<'_>) -> PyResult<ColumnExpr> {
        Ok(ColumnExpr {
            _intent: self.intent.geometry().map_err(intent_error)?,
            _registered: clone_dependencies(py, &self.registered),
        })
    }

    fn set_geometry(&self, py: Python<'_>, label: &str) -> PyResult<Self> {
        Ok(Self {
            intent: self.intent.set_geometry(label).map_err(intent_error)?,
            registered: clone_dependencies(py, &self.registered),
        })
    }

    fn select(
        &self,
        py: Python<'_>,
        labels: Vec<String>,
        named: Vec<(String, PyRef<'_, ColumnExpr>)>,
    ) -> PyResult<Self> {
        let mut columns = labels
            .iter()
            .map(|label| self.intent.column(label))
            .collect::<Result<Vec<_>, _>>()
            .map_err(intent_error)?;
        let mut registered = clone_dependencies(py, &self.registered);
        for (name, column) in named {
            merge_dependencies(py, &mut registered, &column._registered);
            columns.push(column._intent.alias(&name).map_err(intent_error)?);
        }
        Ok(Self {
            intent: self.intent.select(&columns).map_err(intent_error)?,
            registered,
        })
    }

    fn filter(&self, py: Python<'_>, condition: &Bound<'_, PyAny>) -> PyResult<Self> {
        let (condition, dependencies) = scalar::operand(py, condition)?;
        let mut registered = clone_dependencies(py, &self.registered);
        merge_dependencies(py, &mut registered, &dependencies);
        Ok(Self {
            intent: self.intent.filter(&condition).map_err(intent_error)?,
            registered,
        })
    }

    #[getter]
    fn requires_session(&self) -> PyResult<bool> {
        Ok(df::reachable_sources(&self.intent)
            .map_err(intent_error)?
            .iter()
            .any(|source| self.registered.iter().any(|(key, _)| key == source.key())))
    }

    fn sjoin(
        &self,
        py: Python<'_>,
        right: &Self,
        how: &str,
        predicate: &str,
        lsuffix: &str,
        rsuffix: &str,
    ) -> PyResult<Self> {
        let options =
            df::JoinOptions::new(how, predicate, lsuffix, rsuffix).map_err(intent_error)?;
        let mut registered = clone_dependencies(py, &self.registered);
        merge_dependencies(py, &mut registered, &right.registered);
        Ok(Self {
            intent: self
                .intent
                .sjoin(&right.intent, &options)
                .map_err(intent_error)?,
            registered,
        })
    }

    fn __repr__(&self) -> &'static str {
        "LazyFrame(<deferred>)"
    }

    fn collect(
        &self,
        py: Python<'_>,
        session: &Session,
        geometry_encoding: &str,
    ) -> PyResult<DeviceResult> {
        let root = self.intent.clone();
        session.submit_whole(
            py,
            geometry_encoding,
            || self.assignments(),
            |session, (bindings, assignments), encoding| {
                session.execute_compiled(bindings, encoding, |discovery, environment, options| {
                    compile(&root, &assignments, discovery, environment, options)
                })
            },
        )
    }

    fn collect_chunked(
        &self,
        py: Python<'_>,
        session: &Session,
        geometry_encoding: &str,
        chunk_read_limit: u64,
    ) -> PyResult<ChunkedReader> {
        let root = self.intent.clone();
        session.submit_chunked(
            py,
            geometry_encoding,
            || self.assignments(),
            |session, (bindings, assignments), encoding| {
                session.execute_compiled_chunked(
                    bindings,
                    encoding,
                    chunk_read_limit,
                    |discovery, environment, options| {
                        compile(&root, &assignments, discovery, environment, options)
                    },
                )
            },
        )
    }
}

fn compile(
    root: &df::LazyFrame,
    assignments: &[df::SourceAssignment],
    discovery: &NativeFileCatalogDiscovery,
    environment: &SemanticEnvironment,
    options: &BoundQueryOptions,
) -> Result<BoundQuery, FileQueryError> {
    let schema = SchemaSnapshot {
        inputs: discovery.declarations().to_vec(),
        ..SchemaSnapshot::default()
    };
    let compiled = df::compile(
        root,
        assignments,
        &schema,
        environment,
        &CompilerLimits::default(),
    )
    .map_err(FileQueryError::dataframe)?;
    Ok(BoundQuery {
        parameters: Vec::new(),
        plan: FileQueryError::dataframe_plan(compiled.outcome)?,
        declarations: compiled.declarations,
        semantics: compiled.environment.clone(),
        options: options.clone(),
    })
}

type Assignments = (Vec<(BoundParquetSource, String)>, Vec<df::SourceAssignment>);
impl LazyFrame {
    fn assignments(&self) -> PyResult<Assignments> {
        let mut catalog = LocalFileCatalog::new();
        let mut bindings = vec![];
        let mut assignments = vec![];
        for (ordinal, source) in df::reachable_sources(&self.intent)
            .map_err(intent_error)?
            .iter()
            .enumerate()
        {
            let name = format!("input_{ordinal}");
            let input = InputId::try_new(&name)
                .map_err(|error| PyValueError::new_err(error.to_string()))?;
            let locator = FileRelation::new(&name).map_err(catalog_error)?;
            match source.descriptor() {
                SourceDescriptor::File(file) => catalog
                    .insert_file_source("public", &name, file.clone())
                    .map_err(catalog_error)?,
                SourceDescriptor::Registered => {
                    let registered = self
                        .registered
                        .iter()
                        .find(|(key, _)| key == source.key())
                        .map(|(_, table)| table)
                        .ok_or_else(|| PyValueError::new_err("missing registered source"))?;
                    catalog
                        .insert_registered(locator.clone(), registered.get().table()?)
                        .map_err(catalog_error)?;
                }
            }
            let row_domain = format!("rows_{ordinal}");
            let physical = catalog
                .get(&locator)
                .ok_or_else(|| PyValueError::new_err("missing source assignment"))?;
            bindings.push((
                BoundParquetSource::new(physical, input.clone()),
                row_domain.clone(),
            ));
            assignments.push(df::SourceAssignment {
                source: source.key().clone(),
                input,
                row_domain,
                locator,
            });
        }
        Ok((bindings, assignments))
    }
}

#[pymethods]
impl ColumnExpr {
    #[getter]
    fn area(&self, py: Python<'_>) -> PyResult<Self> {
        Ok(Self {
            _intent: self._intent.area().map_err(intent_error)?,
            _registered: clone_dependencies(py, &self._registered),
        })
    }
    fn binary(
        &self,
        py: Python<'_>,
        operation: &str,
        other: &Bound<'_, PyAny>,
        reflected: bool,
    ) -> PyResult<Self> {
        scalar::binary(py, self, operation, other, reflected)
    }
    fn unary(&self, py: Python<'_>, operation: &str) -> PyResult<Self> {
        scalar::unary(py, self, operation)
    }
    fn __bool__(&self) -> PyResult<bool> {
        Err(PyTypeError::new_err(
            "ColumnExpr has no Python truth value; use &, | and ~",
        ))
    }
    fn __repr__(&self) -> &'static str {
        "ColumnExpr(<deferred>)"
    }
}

fn clone_dependencies(
    py: Python<'_>,
    dependencies: &[(df::SourceKey, Py<RegisteredTable>)],
) -> Vec<(df::SourceKey, Py<RegisteredTable>)> {
    dependencies
        .iter()
        .map(|(key, table)| (key.clone(), table.clone_ref(py)))
        .collect()
}
fn merge_dependencies(
    py: Python<'_>,
    retained: &mut Vec<(df::SourceKey, Py<RegisteredTable>)>,
    dependencies: &[(df::SourceKey, Py<RegisteredTable>)],
) {
    for (key, table) in dependencies {
        if !retained.iter().any(|(existing, _)| existing == key) {
            retained.push((key.clone(), table.clone_ref(py)));
        }
    }
}
