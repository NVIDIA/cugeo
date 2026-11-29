// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Retained source geometry selection, metadata and explicit host export.
use super::*;
use crate::data::arrow::{release_schema, ArrowArray, ArrowSchema};

impl NativeGroupedRequestRuntime {
    /// # Errors
    /// Returns context/image mismatch, invalid ordinal, resource or native geometry-source errors.
    pub fn geometry_source(
        &self,
        context: &NativeGroupedContext,
        table: &RegisteredTable,
        ordinals: &[u64],
    ) -> Result<RegisteredTable, NativeGroupedRequestError> {
        Self::require_registered_context(
            context,
            table,
            "cugeo_geometry_cudf_table_geometry_source",
        )?;
        let mut raw = ptr::null_mut();
        let mut diagnostic = new_diagnostic();
        // SAFETY: table, ordinal slice and initialized outputs stay live until return.
        let status = unsafe {
            (self.image.symbols.table_geometry_source)(
                table.0.raw,
                pointer_or_null(ordinals),
                ordinals.len() as u64,
                &mut raw,
                &mut diagnostic,
            )
        };
        self.registered_table(
            context,
            raw,
            "cugeo_geometry_cudf_table_geometry_source",
            status,
            &diagnostic,
        )
    }
}

fn source_crs(
    column: &CugeoGeometryCudfParquetColumnInfo,
) -> Result<PropertyState, NativeGroupedRequestError> {
    use crate::data::c_abi::{
        CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_FORMAT_JSON,
        CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_FORMAT_POSTGIS_SRID,
        CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_FORMAT_TEXT, CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_FORMAT_WKT,
        CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_NONE, CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_NULL,
        CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_OMITTED,
    };
    if column.geometry_crs_state == CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_NULL {
        return Ok(PropertyState::Unknown);
    }
    if column.geometry_crs_state == CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_NONE
        && column.geometry_srid == 0
    {
        return Ok(PropertyState::Absent);
    }
    let definition = |format: &str, text: String| {
        PropertyState::Uniform(Some(PropertyValue::Crs(Crs::Definition {
            format: format.into(),
            version: "source".into(),
            text,
        })))
    };
    if column.geometry_crs_state == CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_OMITTED {
        return Ok(definition("PROJ", "OGC:CRS84".into()));
    }
    let text = String::from_utf8(borrowed_bytes(column.geometry_crs)?).map_err(|_| {
        NativeGroupedRequestError::contract("source CRS metadata", "CRS declaration is not UTF-8")
    })?;
    match column.geometry_crs_format {
        CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_FORMAT_JSON => {
            let value: serde_json::Value = serde_json::from_str(&text).map_err(|_| {
                NativeGroupedRequestError::contract(
                    "source CRS metadata",
                    "invalid CRS declaration JSON",
                )
            })?;
            Ok(match value {
                serde_json::Value::Object(ref object)
                    if object.len() == 1 && object.contains_key("id") =>
                {
                    let id = &object["id"];
                    match (id["authority"].as_str(), &id["code"]) {
                        (Some(authority), serde_json::Value::String(code)) => {
                            PropertyState::Uniform(Some(PropertyValue::Crs(Crs::Authority {
                                authority: authority.into(),
                                code: code.clone(),
                                definition_version: "source".into(),
                            })))
                        }
                        (Some(authority), serde_json::Value::Number(code)) => {
                            PropertyState::Uniform(Some(PropertyValue::Crs(Crs::Authority {
                                authority: authority.into(),
                                code: code.to_string(),
                                definition_version: "source".into(),
                            })))
                        }
                        _ => definition("PROJJSON", text),
                    }
                }
                serde_json::Value::Object(_) => definition("PROJJSON", text),
                serde_json::Value::String(text) => definition("PROJ", text),
                _ => PropertyState::Uniform(Some(PropertyValue::Crs(Crs::Opaque {
                    producer: "source:crs".into(),
                    identity: text,
                }))),
            })
        }
        CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_FORMAT_WKT => Ok(definition("WKT", text)),
        CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_FORMAT_TEXT => Ok(definition("PROJ", text)),
        CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_FORMAT_POSTGIS_SRID => Ok(PropertyState::Uniform(Some(
            PropertyValue::Crs(Crs::Opaque {
                producer: "postgis:srid".into(),
                identity: column.geometry_srid.to_string(),
            }),
        ))),
        _ => Err(NativeGroupedRequestError::contract(
            "source CRS metadata",
            "unrecognized CRS declaration format",
        )),
    }
}

pub(super) fn require_paired_geometry_srids(
    left: i32,
    right: i32,
    validate_mismatch: impl FnOnce() -> Result<(), NativeGroupedRequestError>,
) -> Result<(), NativeGroupedRequestError> {
    if left == right {
        return Ok(());
    }
    validate_mismatch()?;
    Err(NativeGroupedRequestError::not_executable(
        "paired geometry sources",
        "paired geometry columns require equal stored SRIDs",
    ))
}

impl RegisteredTable {
    pub(super) fn geometry_column(
        &self,
        ordinal: u64,
    ) -> Result<CugeoGeometryCudfParquetColumnInfo, NativeGroupedRequestError> {
        let mut diagnostic = new_diagnostic();
        let mut column = parquet_column_info();
        // SAFETY: table and initialized outputs remain live.
        let status = unsafe {
            (self.0.image.symbols.table_get_source_column_info)(
                self.0.raw,
                ordinal,
                &mut column,
                &mut diagnostic,
            )
        };
        check_status(
            "cugeo_geometry_cudf_table_get_source_column_info",
            status,
            &diagnostic,
        )?;
        Ok(column)
    }

    /// Eager computation retains the reader's unspecified/default CRS admission.
    /// Other known declarations require the source's native stored integer SRID.
    ///
    /// # Errors
    /// Returns a capability gap for a declared CRS without an admitted stored SRID,
    /// or native geometry-column inspection errors.
    pub fn require_geometry_execution(&self) -> Result<(), NativeGroupedRequestError> {
        for ordinal in 0..self.column_count() {
            let column = self.geometry_column(ordinal)?;
            if column.geometry_srid == 0
                && !matches!(
                    column.geometry_crs_state,
                    crate::data::c_abi::CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_NONE
                        | crate::data::c_abi::CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_NULL
                        | crate::data::c_abi::CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_OMITTED
                )
            {
                return Err(NativeGroupedRequestError::capability_gap(
                    "eager geometry source",
                    "source CRS has no executable PostGIS integer SRID",
                ));
            }
        }
        Ok(())
    }

    /// Paired predicates require the selected columns' actual stored SRIDs to agree.
    ///
    /// # Errors
    /// Returns a metadata or geometry-column contract error for invalid input,
    /// or a capability error when the stored SRIDs differ.
    pub fn require_paired_geometry(
        &self,
        column: &str,
        right: &Self,
        right_column: &str,
    ) -> Result<(), NativeGroupedRequestError> {
        let srid = |table: &Self, name: &str| {
            for ordinal in 0..table.column_count() {
                let column = table.geometry_column(ordinal)?;
                if borrowed_bytes(column.name)? == name.as_bytes() {
                    return Ok(column.geometry_srid);
                }
            }
            Err(NativeGroupedRequestError::contract(
                "paired geometry sources",
                "selected geometry column is missing",
            ))
        };
        require_paired_geometry_srids(srid(self, column)?, srid(right, right_column)?, || Ok(()))
    }

    /// # Errors
    /// Returns native metadata errors or contract errors for invalid geometry
    /// types, CRS declarations or non-UTF-8 field names.
    pub fn geometry_fields(&self) -> Result<Vec<Field>, NativeGroupedRequestError> {
        let mut fields = Vec::new();
        for ordinal in 0..self.column_count() {
            let column = self.geometry_column(ordinal)?;
            let families = [
                (CUGEO_GEOMETRY_CUDA_FAMILY_POINT, Family::Point),
                (CUGEO_GEOMETRY_CUDA_FAMILY_LINESTRING, Family::LineString),
                (CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON, Family::Polygon),
                (
                    CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOLYGON,
                    Family::MultiPolygon,
                ),
            ]
            .into_iter()
            .filter_map(|(mask, family)| {
                (column.geometry_family_mask & mask != 0).then_some(family)
            })
            .collect();
            let mut value_type =
                native_geometry_type(&column, families, [cugeo_geometry_plan::Axes::XY].into())?;
            if let DataType::Geometry(geometry) = &mut value_type.data {
                geometry
                    .properties
                    .iter_mut()
                    .find(|property| property.id == "spatial:crs")
                    .expect("canonical CRS property")
                    .value = source_crs(&column)?;
            }
            fields.push(Field {
                id: FieldId((ordinal + 1) as u32),
                name: String::from_utf8(borrowed_bytes(column.name)?).map_err(|_| {
                    NativeGroupedRequestError::contract(
                        "source geometry metadata",
                        "column name is not UTF-8",
                    )
                })?,
                value_type,
            });
        }
        Ok(fields)
    }

    /// Independent host Arrow field/array from the table's retained context.
    /// None requests only schema metadata. Logical Session closure is irrelevant.
    ///
    /// # Errors
    /// Propagates native geometry export status for invalid ordinals, budgets or device failures.
    pub fn export_geometry(
        &self,
        ordinal: u64,
        values: bool,
    ) -> Result<(ArrowSchema, Option<ArrowArray>), NativeGroupedRequestError> {
        let mut schema = ArrowSchema::default();
        let mut array = ArrowArray::default();
        let mut diagnostic = new_diagnostic();
        // SAFETY: table and initialized output records remain live through export.
        let status = unsafe {
            (self.0.image.symbols.table_export_geometry_arrow)(
                self.0.raw,
                ordinal,
                ptr::from_mut(&mut schema).cast(),
                if values {
                    ptr::from_mut(&mut array).cast()
                } else {
                    ptr::null_mut()
                },
                &mut diagnostic,
            )
        };
        if let Err(error) = check_status(
            "cugeo_geometry_cudf_table_export_geometry_arrow",
            status,
            &diagnostic,
        ) {
            // SAFETY: a successful partial schema would be owned by this frame.
            unsafe { release_schema(&mut schema) };
            return Err(error);
        }
        Ok((schema, values.then_some(array)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::c_abi::*;

    #[test]
    fn source_crs_presence_default_and_full_definition() {
        let mut column = parquet_column_info();
        assert_eq!(source_crs(&column).unwrap(), PropertyState::Absent);
        column.geometry_crs_state = CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_NULL;
        assert_eq!(source_crs(&column).unwrap(), PropertyState::Unknown);
        column.geometry_crs_state = CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_OMITTED;
        assert_eq!(
            source_crs(&column).unwrap(),
            PropertyState::Uniform(Some(PropertyValue::Crs(Crs::Definition {
                format: "PROJ".into(),
                version: "source".into(),
                text: "OGC:CRS84".into(),
            })))
        );
        let text = r#"{"type":"GeographicCRS","name":"Declared axes","id":{"authority":"EPSG","code":4326}}"#;
        column.geometry_crs_state = CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_OBJECT;
        column.geometry_crs_format = CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_FORMAT_JSON;
        column.geometry_srid = 4326;
        column.geometry_crs = CugeoGeometryCudfBytes {
            data: text.as_ptr(),
            size: text.len() as u64,
        };
        assert_eq!(
            source_crs(&column).unwrap(),
            PropertyState::Uniform(Some(PropertyValue::Crs(Crs::Definition {
                format: "PROJJSON".into(),
                version: "source".into(),
                text: text.into(),
            })))
        );
    }
}
