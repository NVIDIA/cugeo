// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Immediate file projection through discovery, typed execution and retained results.
use super::*;
use cugeo_geometry_execution::data::c_abi as abi;
use cugeo_geometry_execution::native_grouped_request::SourceGeometryDeclaration;
use cugeo_geometry_plan::{Crs, DataType, Family, PropertyState, PropertyValue, ValueType};
use std::collections::{BTreeMap, BTreeSet};

pub(crate) fn read_file(
    py: Python<'_>,
    session: &Session,
    source_json: &str,
    columns: Option<Vec<String>>,
    declarations: Vec<(String, String)>,
    geometry_is_name: bool,
    active_geometry: Option<String>,
) -> PyResult<(DeviceResult, String)> {
    let frame = LazyFrame::new(Some(source_json), None)?;
    let mut resolved = None;
    let mut invalid = None;
    let result = session.submit_whole(
        py,
        "ewkb",
        || frame.assignments(),
        |session, (bindings, assignments), encoding| {
            session.execute_compiled(bindings, encoding, |discovery, environment, options| {
                let input = &discovery.declarations()[0];
                let selection = resolve(
                    input,
                    discovery,
                    columns,
                    declarations,
                    geometry_is_name,
                    active_geometry,
                );
                let (names, active, geometry) = match selection {
                    Ok(value) => value,
                    Err(message) => {
                        invalid = Some(message.clone());
                        return Err(FileQueryError::dataframe(
                            df::DataFrameError::InvalidOption {
                                option: "read_file",
                                value: message,
                            },
                        ));
                    }
                };
                for column in &geometry {
                    if column.edges > 1 || !column.supported_encoding {
                        return Err(FileQueryError::dataframe(
                            df::DataFrameError::MissingCapability {
                                option: "geometry",
                                value: format!(
                                    "{} has an unsupported source geometry profile",
                                    column.name
                                ),
                            },
                        ));
                    }
                }
                let mut input = input.clone();
                for field in &mut input.fields {
                    if let Some(declaration) =
                        geometry.iter().find(|column| column.name == field.name)
                    {
                        if !matches!(field.value_type.data, DataType::Geometry(_)) {
                            if !matches!(field.value_type.data, DataType::Binary) {
                                return Err(FileQueryError::dataframe(
                                    df::DataFrameError::MissingCapability {
                                        option: "geometry",
                                        value: format!(
                                            "{} is not an executable geometry encoding",
                                            field.name
                                        ),
                                    },
                                ));
                            }
                            let families = [
                                (abi::CUGEO_GEOMETRY_CUDF_FAMILY_POINT, Family::Point),
                                (
                                    abi::CUGEO_GEOMETRY_CUDF_FAMILY_LINESTRING,
                                    Family::LineString,
                                ),
                                (abi::CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON, Family::Polygon),
                                (
                                    abi::CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOINT,
                                    Family::MultiPoint,
                                ),
                                (
                                    abi::CUGEO_GEOMETRY_CUDF_FAMILY_MULTILINESTRING,
                                    Family::MultiLineString,
                                ),
                                (
                                    abi::CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOLYGON,
                                    Family::MultiPolygon,
                                ),
                                (
                                    abi::CUGEO_GEOMETRY_CUDF_FAMILY_GEOMETRYCOLLECTION,
                                    Family::GeometryCollection,
                                ),
                            ]
                            .into_iter()
                            .filter_map(|(mask, family)| {
                                (declaration.families & mask != 0).then_some(family)
                            })
                            .collect::<BTreeSet<_>>();
                            field.value_type = ValueType::geometry(
                                if families.is_empty() {
                                    Family::all()
                                } else {
                                    families
                                },
                                field.value_type.nullable,
                            );
                            if let DataType::Geometry(ref mut value) = field.value_type.data {
                                let property = value
                                    .properties
                                    .iter_mut()
                                    .find(|property| property.id == "spatial:crs")
                                    .unwrap();
                                property.value = if declaration.srid == 0 {
                                    if declaration.crs_state
                                        == abi::CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_NULL
                                    {
                                        PropertyState::Unknown
                                    } else {
                                        PropertyState::Absent
                                    }
                                } else {
                                    PropertyState::Uniform(Some(PropertyValue::Crs(Crs::Opaque {
                                        producer: "postgis:srid".into(),
                                        identity: declaration.srid.to_string(),
                                    })))
                                };
                            }
                        }
                    }
                }
                input.active_geometry = input
                    .fields
                    .iter()
                    .find(|field| field.name == active)
                    .map(|field| field.id);
                let schema = SchemaSnapshot {
                    inputs: vec![input],
                    ..SchemaSnapshot::default()
                };
                let expressions = names
                    .iter()
                    .map(|name| frame.intent.column(name))
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(FileQueryError::dataframe)?;
                let root = frame
                    .intent
                    .select(&expressions)
                    .map_err(FileQueryError::dataframe)?;
                let compiled = df::compile(
                    &root,
                    &assignments,
                    &schema,
                    environment,
                    &CompilerLimits::default(),
                )
                .map_err(FileQueryError::dataframe)?;
                resolved = Some((active, geometry));
                Ok(BoundQuery {
                    parameters: Vec::new(),
                    plan: FileQueryError::dataframe_plan(compiled.outcome)?,
                    declarations: compiled.declarations,
                    semantics: compiled.environment.clone(),
                    options: options.clone(),
                })
            })
        },
    );
    if let Some(message) = invalid {
        return Err(PyValueError::new_err(message));
    }
    let mut result = result?;
    let (active, geometry) = resolved.expect("successful file projection has resolved columns");
    result.source_geometry = geometry;
    Ok((result, active))
}

type Selection = (Vec<String>, String, Vec<SourceGeometryDeclaration>);
fn resolve(
    input: &cugeo_geometry_plan::InputSchema,
    discovery: &NativeFileCatalogDiscovery,
    columns: Option<Vec<String>>,
    declarations: Vec<(String, String)>,
    geometry_is_name: bool,
    active: Option<String>,
) -> Result<Selection, String> {
    let fields = input
        .fields
        .iter()
        .map(|field| field.name.clone())
        .collect::<Vec<_>>();
    if fields.iter().collect::<BTreeSet<_>>().len() != fields.len() {
        return Err("source column names must be unique".into());
    }
    let mut geometry = discovery
        .source_geometry()
        .iter()
        .filter(|((name, _), _)| name == &input.name)
        .map(|((_, name), value)| (name.clone(), value.clone()))
        .collect::<BTreeMap<_, _>>();
    for (name, encoding) in declarations {
        let field = input
            .fields
            .iter()
            .find(|field| field.name == name)
            .ok_or_else(|| format!("geometry column {name:?} is absent"))?;
        if let Some(source) = geometry.get(&name) {
            if !geometry_is_name && !source.encoding.eq_ignore_ascii_case(&encoding) {
                return Err(format!(
                    "geometry encoding for {name:?} disagrees with authoritative metadata"
                ));
            }
        } else {
            if !matches!(
                field.value_type.data,
                DataType::Binary | DataType::Geometry(_)
            ) {
                return Err(format!(
                    "geometry column {name:?} requires Binary WKB or declared Geometry"
                ));
            }
            geometry.insert(
                name.clone(),
                SourceGeometryDeclaration {
                    name,
                    encoding,
                    supported_encoding: true,
                    families: 0,
                    axes: 0,
                    srid: 0,
                    edges: 0,
                    crs_state: abi::CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_NONE,
                    crs_format: abi::CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_FORMAT_NONE,
                    crs: String::new(),
                    primary: false,
                },
            );
        }
    }
    let active = match active {
        Some(name) if geometry.contains_key(&name) => name,
        Some(_) => return Err("active_geometry must select a declared geometry column".into()),
        None => match geometry.values().find(|value| value.primary) {
            Some(value) => value.name.clone(),
            None if geometry.len() == 1 => geometry.keys().next().unwrap().clone(),
            None if geometry.is_empty() => {
                return Err("source has no declared geometry; supply geometry".into())
            }
            None => return Err("source has multiple geometries; supply active_geometry".into()),
        },
    };
    let mut names = columns.unwrap_or(fields.clone());
    if names.iter().collect::<BTreeSet<_>>().len() != names.len() {
        return Err("projected column names must be unique".into());
    }
    if names.iter().any(|name| !fields.contains(name)) {
        return Err("projected column is absent".into());
    }
    if !names.contains(&active) {
        names.push(active.clone());
    }
    let geometry = names
        .iter()
        .filter_map(|name| geometry.remove(name))
        .collect();
    Ok((names, active, geometry))
}
