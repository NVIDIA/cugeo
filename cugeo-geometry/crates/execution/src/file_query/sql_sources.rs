// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! SQL namespace assignment and installation over canonical source discovery.

use super::{FileQueryError, FileQueryStage};
use crate::{
    data::InputId,
    native_grouped_request::NativeFileCatalogDiscovery,
    source::{BoundParquetSource, FileCatalogError, LocalFileCatalog, DEFAULT_FILE_SCHEMA},
};
use cugeo_geometry_plan::DataType;
use cugeo_geometry_sql::{
    GeometryTypmod, SqlCatalog, SqlColumnSchema, SqlRelationSchema, SqlSourceProfile, SqlTypeKey,
};

/// Assign SQL input names and row domains in the file catalog's BTreeMap order.
/// Physical locators remain separate from canonical input identities.
///
/// # Errors
/// Returns an `InputLoad` contract error for an invalid canonical input name.
pub fn sql_source_assignments(
    files: &LocalFileCatalog,
) -> Result<Vec<(BoundParquetSource, String)>, FileQueryError> {
    files
        .iter()
        .map(|source| {
            let relation = source.relation();
            let name = if relation.schema() == DEFAULT_FILE_SCHEMA {
                relation.name().to_owned()
            } else {
                format!("{}.{}", relation.schema(), relation.name())
            };
            let input = InputId::try_new(name.clone())
                .map_err(|_| FileCatalogError::InvalidCanonicalInput(name.clone()))?;
            Ok((
                BoundParquetSource::new(source, input),
                format!("{name}-rows"),
            ))
        })
        .collect::<Result<_, FileCatalogError>>()
        .map_err(|error| {
            FileQueryError::runtime::<crate::native_grouped_request::NativeGroupedRequestRuntime>(
                FileQueryStage::InputLoad,
                crate::native_grouped_request::NativeGroupedRequestError::contract(
                    "bind discovered Parquet catalog",
                    error.to_string(),
                ),
            )
        })
}

/// Install discovered SQL relations atomically through `register_relations`.
/// The returned records also feed schema export. Fields must retain their
/// native ordinals; SQL validates its own names, types and namespace.
///
/// # Errors
/// Returns `SourceBinding` errors for invalid inputs, absent sources or changed
/// field ordinals, or a SQL diagnostic for invalid/conflicting catalog declarations.
pub fn install_sql_sources(
    discovery: &NativeFileCatalogDiscovery,
    mut catalog: SqlCatalog,
) -> Result<(SqlCatalog, Vec<SqlRelationSchema>), FileQueryError> {
    let mut records = Vec::with_capacity(discovery.declarations().len());
    for declaration in discovery.declarations() {
        let input = InputId::try_new(declaration.name.clone()).map_err(|error| {
            FileQueryError::new(FileQueryStage::SourceBinding, error.to_string())
        })?;
        let source = discovery.bound_catalog().require(&input).map_err(|error| {
            FileQueryError::new(FileQueryStage::SourceBinding, error.to_string())
        })?;
        if declaration
            .fields
            .iter()
            .enumerate()
            .any(|(ordinal, field)| field.id.0 as usize != ordinal)
        {
            return Err(FileQueryError::new(
                FileQueryStage::SourceBinding,
                "discovered fields must retain native ordinals",
            ));
        }
        let columns: Vec<_> = declaration
            .fields
            .iter()
            .map(|field| {
                let column = SqlColumnSchema::new(&field.name, field.value_type.clone());
                let (DataType::Geometry(geometry) | DataType::Geography(geometry)) =
                    &field.value_type.data
                else {
                    return column;
                };
                let Some(srid) = discovery
                    .geometry_srids()
                    .get(&(declaration.name.clone(), field.name.clone()))
                else {
                    return column;
                };
                if geometry.families.len() != 1 || geometry.axes.len() != 1 {
                    return column;
                }
                let typmod = GeometryTypmod {
                    family: geometry.families.iter().next().copied(),
                    axes: *geometry.axes.iter().next().expect("single native axes"),
                    srid: *srid as u32,
                };
                if typmod.agrees_with(&field.value_type) {
                    column.with_geometry_typmod(typmod)
                } else {
                    column
                }
            })
            .collect();
        let mut source_types = SqlSourceProfile {
            text: SqlTypeKey::new("pg_catalog", "text"),
            geometry: SqlTypeKey::new("public", "geometry"),
        }
        .columns(&columns);
        for column in &columns {
            if matches!(column.value_type.data, DataType::Geography(_)) {
                source_types.insert(column.name.clone(), SqlTypeKey::new("public", "geography"));
            }
        }
        records.push(SqlRelationSchema::new(
            source.relation().schema(),
            source.relation().name(),
            &declaration.name,
            &declaration.row_domain,
            columns,
            source_types,
        ));
    }
    catalog
        .register_relations(records.clone())
        .map_err(|error| {
            FileQueryError::runtime::<crate::native_grouped_request::NativeGroupedRequestRuntime>(
                FileQueryStage::InputLoad,
                crate::native_grouped_request::NativeGroupedRequestError::contract(
                    "register discovered Parquet schema",
                    format!("{:?}: {}", error.code, error.detail),
                ),
            )
        })?;
    Ok((catalog, records))
}
