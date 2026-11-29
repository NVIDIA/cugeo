// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Owned host table descriptions for the cugeo-geometry-cudf C ABI.
//!
//! This adapter intentionally accepts only ordinary, geometry-free host inputs.
//! Provider-specific geometry attachment and device synchronization belong to
//! their respective adapters.

use super::{
    c_abi::{
        identity_from_owner, identity_from_version, validate_table_metadata, CAbiError,
        CugeoGeometryCudfBytes, CugeoGeometryCudfColumnDesc, CugeoGeometryCudfStatusCode,
        CugeoGeometryCudfTableDesc, CugeoGeometryCudfValidityDesc,
        CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH, CUGEO_GEOMETRY_CUDF_LAYOUT_UTF8_TEXT,
        CUGEO_GEOMETRY_CUDF_RESIDENCY_HOST, CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN,
        CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64, CUGEO_GEOMETRY_CUDF_TYPE_INT32,
        CUGEO_GEOMETRY_CUDF_TYPE_INT64, CUGEO_GEOMETRY_CUDF_TYPE_TEXT,
        CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID, CUGEO_GEOMETRY_CUDF_VALIDITY_BYTE_PER_ROW,
    },
    BoundColumn, BoundInput, DataResidency, HostColumnValues, HostValidity,
};
use cugeo_geometry_plan::DataType;
use std::{ffi::c_void, mem::size_of, ptr};

/// An owned, pointer-stable ordinary-host `cugeo_geometry_cudf_table_desc_v1`.
///
/// The retained [`BoundInput`] owns every value and validity buffer referenced
/// by the descriptor. Text and descriptor arrays are copied into boxed storage,
/// so moving this value does not invalidate any pointer returned by
/// [`Self::descriptor`]. The type deliberately does not implement `Clone`:
/// callers that need a second descriptor should reconstruct one from the same
/// `BoundInput`, preserving its complete-input identities.
#[derive(Debug)]
pub struct CugeoGeometryCudfOwnedInputDesc {
    source: BoundInput,
    input_id: Box<[u8]>,
    row_domain_name: Box<[u8]>,
    field_names: Box<[Box<[u8]>]>,
    _text_offsets: Box<[Box<[i32]>]>,
    _text_chars: Box<[Box<[u8]>]>,
    columns: Box<[CugeoGeometryCudfColumnDesc]>,
    table: CugeoGeometryCudfTableDesc,
}

type Utf8Storage = (Box<[i32]>, Box<[u8]>);

impl CugeoGeometryCudfOwnedInputDesc {
    /// Copy the metadata and retain the buffers of a geometry-free host input.
    ///
    /// # Errors
    /// Returns `NotOperational` for geometry sidecars, or typed C ABI errors for
    /// non-host storage, unsupported/mismatched types, extents, identities or table metadata.
    pub fn try_from_bound_input(source: &BoundInput) -> Result<Self, CAbiError> {
        if !source.geometries().is_empty() {
            return Err(CAbiError::new(
                CugeoGeometryCudfStatusCode::NotOperational,
                "geometry sidecars require a spatial table adapter",
            ));
        }

        let input_id: Box<[u8]> = source.input().as_str().as_bytes().into();
        let row_domain_name: Box<[u8]> = source.row_domain().name().as_bytes().into();
        let field_names = source
            .table()
            .fields()
            .iter()
            .map(|field| field.name.as_bytes().into())
            .collect::<Vec<Box<[u8]>>>()
            .into_boxed_slice();

        let text_storage = source
            .table()
            .columns()
            .iter()
            .map(utf8_parts)
            .collect::<Result<Vec<_>, _>>()?;
        let text_offsets = text_storage
            .iter()
            .map(|(offsets, _)| offsets.clone())
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let text_chars = text_storage
            .into_iter()
            .map(|(_, chars)| chars)
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let mut columns = Vec::with_capacity(source.table().len());
        for (index, ((field, column), field_name)) in source
            .table()
            .fields()
            .iter()
            .zip(source.table().columns())
            .zip(&field_names)
            .enumerate()
        {
            require_host(column.residency())?;
            let text = matches!(column.values(), HostColumnValues::Text(_));
            let (logical_type, values, values_bytes) = if text {
                (CUGEO_GEOMETRY_CUDF_TYPE_TEXT, ptr::null(), 0)
            } else {
                fixed_width_parts(column)?
            };
            let type_metadata = super::c_abi::logical_type_metadata(&field.value_type)?;
            if type_metadata.logical_type != logical_type {
                return Err(CAbiError::new(
                    CugeoGeometryCudfStatusCode::TypeMismatch,
                    "host column logical type",
                ));
            }
            let offsets = &text_offsets[index];
            let chars = &text_chars[index];
            columns.push(CugeoGeometryCudfColumnDesc {
                field_id: field.id.0,
                logical_type,
                decimal_precision: type_metadata.decimal_precision,
                decimal_scale: type_metadata.decimal_scale,
                time_unit: type_metadata.time_unit,
                timestamp_adjusted_to_utc: type_metadata.timestamp_adjusted_to_utc,
                type_digest: type_metadata.type_digest,
                nullable: u32::from(field.value_type.nullable),
                residency: CUGEO_GEOMETRY_CUDF_RESIDENCY_HOST,
                layout: if text {
                    CUGEO_GEOMETRY_CUDF_LAYOUT_UTF8_TEXT
                } else {
                    CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH
                },
                field_name: bytes_span(field_name),
                row_count: column.row_count(),
                values,
                values_bytes,
                text_offset_width: if text { size_of::<i32>() as u32 } else { 0 },
                text_offsets: if text {
                    offsets.as_ptr().cast()
                } else {
                    ptr::null()
                },
                text_offsets_bytes: if text {
                    usize_to_u64(offsets.len() * size_of::<i32>(), "text offsets")?
                } else {
                    0
                },
                text_chars: if text && !chars.is_empty() {
                    chars.as_ptr()
                } else {
                    ptr::null()
                },
                text_chars_bytes: if text {
                    usize_to_u64(chars.len(), "text chars")?
                } else {
                    0
                },
                validity: validity_desc(column, field.value_type.nullable)?,
                column_version: identity_from_version(column.version())?,
                column_owner: identity_from_owner(column.owner())?,
                storage_owner: ptr::null_mut(),
                cuda: ptr::null(),
                ..CugeoGeometryCudfColumnDesc::new()
            });
        }
        let columns = columns.into_boxed_slice();
        let table = CugeoGeometryCudfTableDesc {
            input_id: bytes_span(&input_id),
            row_domain_name: bytes_span(&row_domain_name),
            row_count: source.row_count(),
            column_count: usize_to_u64(columns.len(), "table column count")?,
            columns: slice_ptr(&columns),
            // These are the complete BoundInput identities. BoundTable's
            // attribute-only identities would omit geometry-sidecar state.
            table_version: identity_from_version(source.version())?,
            table_owner: identity_from_owner(source.owner())?,
            row_domain_version: identity_from_version(source.row_domain().version())?,
            row_domain_owner: identity_from_owner(source.row_domain().owner())?,
            ..CugeoGeometryCudfTableDesc::new()
        };
        let owned = Self {
            source: source.clone(),
            input_id,
            row_domain_name,
            field_names,
            _text_offsets: text_offsets,
            _text_chars: text_chars,
            columns,
            table,
        };
        owned.validate_metadata()?;
        Ok(owned)
    }

    /// Return a descriptor copy whose pointers remain valid for `self`'s life.
    pub fn descriptor(&self) -> CugeoGeometryCudfTableDesc {
        let mut table = self.table;
        table.input_id = bytes_span(&self.input_id);
        table.row_domain_name = bytes_span(&self.row_domain_name);
        table.columns = slice_ptr(&self.columns);
        table
    }

    /// Return the exact descriptor array referenced by [`Self::descriptor`].
    pub fn columns(&self) -> &[CugeoGeometryCudfColumnDesc] {
        &self.columns
    }

    /// Return the retained complete input that owns all payload buffers.
    pub fn source(&self) -> &BoundInput {
        &self.source
    }

    /// Re-run the production Rust metadata validator over the owned storage.
    ///
    /// # Errors
    /// Returns the metadata errors of [`super::c_abi::validate_table_metadata`].
    pub fn validate_metadata(&self) -> Result<(), CAbiError> {
        let field_names = self.field_names.iter().map(Box::as_ref).collect::<Vec<_>>();
        let cuda_access = vec![None; self.columns.len()];
        validate_table_metadata(
            &self.descriptor(),
            &self.columns,
            &self.input_id,
            &self.row_domain_name,
            &field_names,
            &cuda_access,
        )
    }
}

fn utf8_parts(column: &BoundColumn) -> Result<Utf8Storage, CAbiError> {
    let HostColumnValues::Text(values) = column.values() else {
        return Ok((Box::default(), Box::default()));
    };
    let mut offsets = Vec::with_capacity(values.len() + 1);
    let mut chars = Vec::new();
    offsets.push(0);
    for (index, value) in values.iter().enumerate() {
        let valid = match column.validity() {
            HostValidity::AllValid => true,
            HostValidity::Bytes(validity) => validity[index] != 0,
        };
        if valid {
            chars.extend_from_slice(value.as_bytes());
        }
        offsets.push(i32::try_from(chars.len()).map_err(|_| {
            CAbiError::new(CugeoGeometryCudfStatusCode::LimitExceeded, "text chars")
        })?);
    }
    Ok((offsets.into_boxed_slice(), chars.into_boxed_slice()))
}

fn fixed_width_parts(column: &BoundColumn) -> Result<(u32, *const c_void, u64), CAbiError> {
    let (logical_type, data, len, width) = match (column.values(), &column.value_type().data) {
        (HostColumnValues::Boolean(values), DataType::Boolean) => (
            CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN,
            values.as_ptr().cast(),
            values.len(),
            1,
        ),
        (HostColumnValues::Int32(values), DataType::Int32) => (
            CUGEO_GEOMETRY_CUDF_TYPE_INT32,
            values.as_ptr().cast(),
            values.len(),
            size_of::<i32>(),
        ),
        (HostColumnValues::Int64(values), DataType::Int64) => (
            CUGEO_GEOMETRY_CUDF_TYPE_INT64,
            values.as_ptr().cast(),
            values.len(),
            size_of::<i64>(),
        ),
        (HostColumnValues::Float64(values), DataType::Float64) => (
            CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64,
            values.as_ptr().cast(),
            values.len(),
            size_of::<f64>(),
        ),
        _ => {
            return Err(CAbiError::new(
                CugeoGeometryCudfStatusCode::TypeMismatch,
                "ordinary table fixed-width type",
            ));
        }
    };
    let bytes = len.checked_mul(width).ok_or_else(|| {
        CAbiError::new(CugeoGeometryCudfStatusCode::LimitExceeded, "column values")
    })?;
    Ok((
        logical_type,
        if len == 0 { ptr::null() } else { data },
        usize_to_u64(bytes, "column values")?,
    ))
}

fn require_host(residency: &DataResidency) -> Result<(), CAbiError> {
    if matches!(residency, DataResidency::Host) {
        Ok(())
    } else {
        Err(CAbiError::new(
            CugeoGeometryCudfStatusCode::ResidencyMismatch,
            "ordinary table adapter requires host columns",
        ))
    }
}

fn validity_desc(
    column: &BoundColumn,
    nullable: bool,
) -> Result<CugeoGeometryCudfValidityDesc, CAbiError> {
    let (encoding, data, byte_length) = match column.validity() {
        // The native ABI requires this normalized form for nonnullable columns.
        HostValidity::AllValid | HostValidity::Bytes(_) if !nullable => {
            (CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID, ptr::null(), 0)
        }
        HostValidity::AllValid => (CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID, ptr::null(), 0),
        HostValidity::Bytes(bytes) if bytes.is_empty() => {
            (CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID, ptr::null(), 0)
        }
        HostValidity::Bytes(bytes) => (
            CUGEO_GEOMETRY_CUDF_VALIDITY_BYTE_PER_ROW,
            if bytes.is_empty() {
                ptr::null()
            } else {
                bytes.as_ptr().cast()
            },
            usize_to_u64(bytes.len(), "column validity")?,
        ),
    };
    Ok(CugeoGeometryCudfValidityDesc {
        encoding,
        data,
        byte_length,
        bit_offset: 0,
        ..CugeoGeometryCudfValidityDesc::new()
    })
}

fn bytes_span(bytes: &[u8]) -> CugeoGeometryCudfBytes {
    CugeoGeometryCudfBytes {
        data: if bytes.is_empty() {
            ptr::null()
        } else {
            bytes.as_ptr()
        },
        size: u64::try_from(bytes.len()).unwrap_or(u64::MAX),
    }
}

fn slice_ptr<T>(values: &[T]) -> *const T {
    if values.is_empty() {
        ptr::null()
    } else {
        values.as_ptr()
    }
}

fn usize_to_u64(value: usize, subject: &'static str) -> Result<u64, CAbiError> {
    u64::try_from(value)
        .map_err(|_| CAbiError::new(CugeoGeometryCudfStatusCode::LimitExceeded, subject))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::{
        BoundTable, ContextIdentity, DeviceIdentity, InputId, ProducerSynchronization, RowDomain,
    };
    use crate::{PointBuilder, ZoneBuilder};
    use cugeo_geometry_plan::{
        Axes, Crs, Family, Field, FieldId, PropertyState, PropertyValue, ValueType,
    };
    use std::{collections::BTreeSet, sync::Arc};

    fn field(id: u32, name: &str, value_type: ValueType) -> Field {
        Field {
            id: FieldId(id),
            name: name.into(),
            value_type,
        }
    }

    fn identity_tuple(identity: super::super::c_abi::CugeoGeometryCudfIdentity) -> (u64, u64) {
        (identity.hi, identity.lo)
    }

    fn four_type_input() -> BoundInput {
        let domain = Arc::new(RowDomain::try_new("rows/東京", 3).unwrap());
        let entries = vec![
            (
                field(9, "boolean flag", ValueType::boolean(true)),
                BoundColumn::try_new_host(
                    domain.clone(),
                    ValueType::boolean(true),
                    HostColumnValues::Boolean(Arc::from([1, 255, 0])),
                    HostValidity::bytes(Arc::<[u8]>::from([1, 0, 1])),
                )
                .unwrap(),
            ),
            (
                field(3, "int32", ValueType::int32(false)),
                BoundColumn::try_new_host(
                    domain.clone(),
                    ValueType::int32(false),
                    HostColumnValues::Int32(Arc::from([1, -2, 3])),
                    HostValidity::bytes(Arc::<[u8]>::from([1, 1, 1])),
                )
                .unwrap(),
            ),
            (
                field(27, "int64", ValueType::int64(true)),
                BoundColumn::try_new_host(
                    domain.clone(),
                    ValueType::int64(true),
                    HostColumnValues::Int64(Arc::from([i64::MIN, 0, i64::MAX])),
                    HostValidity::AllValid,
                )
                .unwrap(),
            ),
            (
                field(4, "float64 café", ValueType::float64(true)),
                BoundColumn::try_new_host(
                    domain.clone(),
                    ValueType::float64(true),
                    HostColumnValues::Float64(Arc::from([f64::NAN, -0.0, f64::INFINITY])),
                    HostValidity::bytes(Arc::<[u8]>::from([0, 1, 1])),
                )
                .unwrap(),
            ),
        ];
        let table =
            BoundTable::try_new(InputId::try_new("input/évidence").unwrap(), domain, entries)
                .unwrap();
        BoundInput::try_new(table, vec![]).unwrap()
    }

    #[test]
    fn emits_every_host_type_and_normalizes_validity() {
        let input = four_type_input();
        let owned = CugeoGeometryCudfOwnedInputDesc::try_from_bound_input(&input).unwrap();
        let table = owned.descriptor();

        assert_eq!(table.row_count, 3);
        assert_eq!(table.column_count, 4);
        assert_eq!(table.columns, owned.columns().as_ptr());
        assert_eq!(
            owned
                .columns()
                .iter()
                .map(|column| column.field_id)
                .collect::<Vec<_>>(),
            [9, 3, 27, 4]
        );
        assert_eq!(
            owned
                .columns()
                .iter()
                .map(|column| column.logical_type)
                .collect::<Vec<_>>(),
            [
                CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN,
                CUGEO_GEOMETRY_CUDF_TYPE_INT32,
                CUGEO_GEOMETRY_CUDF_TYPE_INT64,
                CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64
            ]
        );
        assert_eq!(
            owned
                .columns()
                .iter()
                .map(|column| column.values_bytes)
                .collect::<Vec<_>>(),
            [3, 12, 24, 24]
        );
        assert_eq!(
            owned
                .columns()
                .iter()
                .map(|column| column.validity.encoding)
                .collect::<Vec<_>>(),
            [
                CUGEO_GEOMETRY_CUDF_VALIDITY_BYTE_PER_ROW,
                CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID,
                CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID,
                CUGEO_GEOMETRY_CUDF_VALIDITY_BYTE_PER_ROW
            ]
        );
        assert_eq!(owned.columns()[0].validity.byte_length, 3);
        assert!(owned.columns()[1].validity.data.is_null());
        assert_eq!(owned.columns()[3].validity.byte_length, 3);
        assert!(owned.validate_metadata().is_ok());
    }

    #[test]
    fn utf8_adapter_canonicalizes_hidden_null_payload_to_empty_range() {
        let domain = Arc::new(RowDomain::try_new("text-rows", 3).unwrap());
        let column = BoundColumn::try_new_host(
            domain.clone(),
            ValueType::text(true),
            HostColumnValues::Text(Arc::from([
                "a".to_owned(),
                "hidden-null-payload".to_owned(),
                "β".to_owned(),
            ])),
            HostValidity::bytes(Arc::<[u8]>::from([1, 0, 1])),
        )
        .unwrap();
        let table = BoundTable::try_new(
            InputId::try_new("text").unwrap(),
            domain,
            vec![(field(1, "value", ValueType::text(true)), column)],
        )
        .unwrap();
        let input = BoundInput::try_new(table, vec![]).unwrap();
        let owned = CugeoGeometryCudfOwnedInputDesc::try_from_bound_input(&input).unwrap();
        let column = &owned.columns()[0];

        assert_eq!(column.logical_type, CUGEO_GEOMETRY_CUDF_TYPE_TEXT);
        assert_eq!(column.layout, CUGEO_GEOMETRY_CUDF_LAYOUT_UTF8_TEXT);
        assert_eq!(column.text_offset_width, size_of::<i32>() as u32);
        assert_eq!(column.text_offsets_bytes, 4 * size_of::<i32>() as u64);
        assert_eq!(column.text_chars_bytes, 3);
        // SAFETY: both pointers address boxed buffers retained by `owned` and
        // the byte extents above establish the exact element counts.
        assert_eq!(
            unsafe { std::slice::from_raw_parts(column.text_offsets.cast::<i32>(), 4) },
            [0, 1, 1, 3]
        );
        // SAFETY: same retained ownership and exact byte extent as offsets.
        assert_eq!(
            unsafe { std::slice::from_raw_parts(column.text_chars, 3) },
            "aβ".as_bytes()
        );
        assert!(owned.validate_metadata().is_ok());
    }

    #[test]
    fn complete_input_identity_is_stable_for_clones_and_fresh_for_reconstruction() {
        let input = four_type_input();
        let attribute_identity = (
            identity_tuple(identity_from_version(input.table().version()).unwrap()),
            identity_tuple(identity_from_owner(input.table().owner()).unwrap()),
        );
        let expected = (
            identity_tuple(identity_from_version(input.version()).unwrap()),
            identity_tuple(identity_from_owner(input.owner()).unwrap()),
        );
        let first = CugeoGeometryCudfOwnedInputDesc::try_from_bound_input(&input).unwrap();
        let clone = CugeoGeometryCudfOwnedInputDesc::try_from_bound_input(&input.clone()).unwrap();
        let first_desc = first.descriptor();
        let clone_desc = clone.descriptor();

        assert_eq!(
            (
                identity_tuple(first_desc.table_version),
                identity_tuple(first_desc.table_owner)
            ),
            expected
        );
        assert_eq!(
            (
                identity_tuple(clone_desc.table_version),
                identity_tuple(clone_desc.table_owner)
            ),
            expected
        );
        assert_ne!(expected, attribute_identity);

        let reconstructed = BoundInput::try_new(input.table().clone(), vec![]).unwrap();
        let rebuilt =
            CugeoGeometryCudfOwnedInputDesc::try_from_bound_input(&reconstructed).unwrap();
        assert_ne!(
            (
                identity_tuple(rebuilt.descriptor().table_version),
                identity_tuple(rebuilt.descriptor().table_owner)
            ),
            expected
        );
    }

    #[test]
    fn boxed_storage_and_cloned_source_survive_caller_drop_and_move() {
        fn move_value(value: CugeoGeometryCudfOwnedInputDesc) -> CugeoGeometryCudfOwnedInputDesc {
            value
        }

        let input = four_type_input();
        let owned = CugeoGeometryCudfOwnedInputDesc::try_from_bound_input(&input).unwrap();
        let before = owned.descriptor();
        let column_array = before.columns;
        let input_name = before.input_id.data;
        let domain_name = before.row_domain_name.data;
        let values = owned.columns()[0].values;
        let validity = owned.columns()[0].validity.data;
        drop(input);

        let owned = move_value(owned);
        let after = owned.descriptor();
        assert_eq!(after.columns, column_array);
        assert_eq!(after.input_id.data, input_name);
        assert_eq!(after.row_domain_name.data, domain_name);
        assert_eq!(owned.columns()[0].values, values);
        assert_eq!(owned.columns()[0].validity.data, validity);
        let HostColumnValues::Boolean(retained) = owned.source().table().columns()[0].values()
        else {
            panic!("expected Boolean values")
        };
        assert_eq!(values, retained.as_ptr().cast());
        assert!(owned.validate_metadata().is_ok());
    }

    #[test]
    fn zero_columns_and_zero_rows_use_canonical_null_pointers() {
        let domain = Arc::new(RowDomain::try_new("empty projection", 7).unwrap());
        let no_columns = BoundInput::try_new(
            BoundTable::try_new(InputId::try_new("no columns").unwrap(), domain, vec![]).unwrap(),
            vec![],
        )
        .unwrap();
        let owned = CugeoGeometryCudfOwnedInputDesc::try_from_bound_input(&no_columns).unwrap();
        assert_eq!(owned.descriptor().row_count, 7);
        assert_eq!(owned.descriptor().column_count, 0);
        assert!(owned.descriptor().columns.is_null());

        let domain = Arc::new(RowDomain::try_new("zero rows", 0).unwrap());
        let empty_column = BoundColumn::try_new_host(
            domain.clone(),
            ValueType::int64(true),
            HostColumnValues::Int64(Arc::from([])),
            HostValidity::bytes(Arc::<[u8]>::from([])),
        )
        .unwrap();
        let zero_rows = BoundInput::try_new(
            BoundTable::try_new(
                InputId::try_new("zero rows").unwrap(),
                domain,
                vec![(field(1, "", ValueType::int64(true)), empty_column)],
            )
            .unwrap(),
            vec![],
        )
        .unwrap();
        let owned = CugeoGeometryCudfOwnedInputDesc::try_from_bound_input(&zero_rows).unwrap();
        let column = &owned.columns()[0];
        assert_eq!(column.values_bytes, 0);
        assert!(column.values.is_null());
        assert_eq!(
            column.validity.encoding,
            CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID
        );
        assert_eq!(column.validity.byte_length, 0);
        assert!(column.validity.data.is_null());
        assert!(column.field_name.data.is_null());
        assert!(owned.validate_metadata().is_ok());
    }

    #[test]
    fn device_residency_is_rejected_before_descriptor_emission() {
        let context = ContextIdentity::fresh().unwrap();
        let device =
            DeviceIdentity::try_new("cuda", 0, context, ProducerSynchronization::Ready).unwrap();
        let error = require_host(&DataResidency::Device(device)).unwrap_err();
        assert_eq!(error.code(), CugeoGeometryCudfStatusCode::ResidencyMismatch);
        assert_eq!(
            error.subject(),
            "ordinary table adapter requires host columns"
        );
    }

    #[test]
    fn geometry_input_is_rejected_before_ordinary_table_emission() {
        let mut point_bytes = vec![1];
        point_bytes.extend(1_u32.to_le_bytes());
        point_bytes.extend(1.0_f64.to_le_bytes());
        point_bytes.extend(2.0_f64.to_le_bytes());
        let mut points = PointBuilder::new(4326);
        points.push(Some(&point_bytes)).unwrap();
        let points = points
            .finish()
            .unwrap()
            .declare_validity("adapter test", true)
            .unwrap();

        let mut polygon_bytes = vec![1];
        polygon_bytes.extend(3_u32.to_le_bytes());
        polygon_bytes.extend(1_u32.to_le_bytes());
        polygon_bytes.extend(4_u32.to_le_bytes());
        for (x, y) in [(0.0_f64, 0.0_f64), (2.0, 0.0), (2.0, 2.0), (0.0, 0.0)] {
            polygon_bytes.extend(x.to_le_bytes());
            polygon_bytes.extend(y.to_le_bytes());
        }
        let mut zones = ZoneBuilder::new(4326);
        zones.push(Some(&polygon_bytes), None).unwrap();
        let zones = zones
            .finish()
            .unwrap()
            .declare_validity("adapter test", true)
            .unwrap();

        drop(zones);

        let mut value_type = ValueType::geometry([Family::Point], false);
        let cugeo_geometry_plan::DataType::Geometry(geometry_type) = &mut value_type.data else {
            unreachable!()
        };
        geometry_type.axes = BTreeSet::from([Axes::XY]);
        geometry_type.may_be_empty = false;
        geometry_type
            .properties
            .iter_mut()
            .find(|property| property.id == "spatial:crs")
            .unwrap()
            .value = PropertyState::Uniform(Some(PropertyValue::Crs(Crs::Opaque {
            producer: "postgis:srid".into(),
            identity: "4326".into(),
        })));
        let input_id = InputId::try_new("points").unwrap();
        let row_domain = Arc::new(RowDomain::try_new("point rows", 1).unwrap());
        let geometry = super::super::BoundGeometryColumn::try_new(
            input_id.clone(),
            field(8, "geom", value_type),
            row_domain.clone(),
            super::super::GeometryValues::Points(points),
        )
        .unwrap();
        let input = BoundInput::try_new(
            BoundTable::try_new(input_id, row_domain, vec![]).unwrap(),
            vec![geometry],
        )
        .unwrap();

        let error = CugeoGeometryCudfOwnedInputDesc::try_from_bound_input(&input).unwrap_err();
        assert_eq!(error.code(), CugeoGeometryCudfStatusCode::NotOperational);
        assert_eq!(
            error.subject(),
            "geometry sidecars require a spatial table adapter"
        );
    }
}
