// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::{
    column::BoundColumn,
    identity::{DataVersion, IdentityError, OwnerIdentity, RowDomain},
};
use cugeo_geometry_plan::{Field, FieldId};
use serde::Serialize;
use std::{collections::BTreeMap, fmt, sync::Arc};

/// Typed bridge to the canonical plan's current string input identity.
///
/// This wrapper is process data, not serialized execution authority.  It can be
/// replaced by a plan-level typed ID once canonical plans expose one.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct InputId(Arc<str>);

impl InputId {
    /// # Errors
    /// Returns `InvalidInputIdentity` for an empty input identity.
    pub fn try_new(value: impl Into<String>) -> Result<Self, TableBindingError> {
        let value = value.into();
        if value.is_empty() {
            return Err(TableBindingError::new(
                TableBindingCode::InvalidInputIdentity,
            ));
        }
        Ok(Self(Arc::from(value)))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for InputId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(formatter)
    }
}

/// Stable categories for host column and table binding failures.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TableBindingCode {
    InvalidInputIdentity,
    IdentityExhausted,
    RowCountNotAddressable,
    ValueLengthMismatch,
    ValidityLengthMismatch,
    InvalidValidityByte,
    NonNullableNull,
    UnsupportedValueType,
    ValueTypeMismatch,
    InvalidBooleanValue,
    InvalidTextValue,
    DuplicateFieldId,
    RowDomainMismatch,
    NullabilityMismatch,
}

/// Bounded structured context for a table-binding failure.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct TableBindingError {
    code: TableBindingCode,
    field: Option<FieldId>,
    row: Option<u64>,
    expected: Option<u64>,
    actual: Option<u64>,
}

impl TableBindingError {
    pub(super) const fn new(code: TableBindingCode) -> Self {
        Self {
            code,
            field: None,
            row: None,
            expected: None,
            actual: None,
        }
    }

    pub(super) const fn with_field(mut self, field: FieldId) -> Self {
        self.field = Some(field);
        self
    }

    pub(super) const fn with_row(mut self, row: u64) -> Self {
        self.row = Some(row);
        self
    }

    pub(super) const fn with_expected(mut self, expected: u64) -> Self {
        self.expected = Some(expected);
        self
    }

    pub(super) const fn with_actual(mut self, actual: u64) -> Self {
        self.actual = Some(actual);
        self
    }

    pub const fn code(&self) -> TableBindingCode {
        self.code
    }

    pub const fn field(&self) -> Option<FieldId> {
        self.field
    }

    pub const fn row(&self) -> Option<u64> {
        self.row
    }

    pub const fn expected(&self) -> Option<u64> {
        self.expected
    }

    pub const fn actual(&self) -> Option<u64> {
        self.actual
    }
}

impl fmt::Display for TableBindingError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "table binding failed: {:?}", self.code)?;
        if let Some(field) = self.field {
            write!(formatter, ", field {field}")?;
        }
        if let Some(row) = self.row {
            write!(formatter, ", row {row}")?;
        }
        if let Some(expected) = self.expected {
            write!(formatter, ", expected {expected}")?;
        }
        if let Some(actual) = self.actual {
            write!(formatter, ", actual {actual}")?;
        }
        Ok(())
    }
}

impl std::error::Error for TableBindingError {}

/// An immutable ordered input table bound to one exact row domain.
#[derive(Clone, Debug)]
pub struct BoundTable {
    input: InputId,
    row_domain: Arc<RowDomain>,
    fields: Arc<[Field]>,
    columns: Arc<[BoundColumn]>,
    field_slots: BTreeMap<FieldId, usize>,
    owner: OwnerIdentity,
    version: DataVersion,
}

impl BoundTable {
    /// Validate an ordered set of field/column pairs.
    ///
    /// Field names may repeat.  Field IDs must be unique because they are the
    /// canonical lookup key.  Every column must retain the same `Arc<RowDomain>`
    /// allocation as the table, rather than a reconstructed equal value.
    ///
    /// # Errors
    /// Returns typed table-binding errors for duplicate field IDs, row-domain,
    /// nullability or type mismatches, or identity exhaustion.
    pub fn try_new(
        input: InputId,
        row_domain: Arc<RowDomain>,
        entries: Vec<(Field, BoundColumn)>,
    ) -> Result<Self, TableBindingError> {
        let mut fields = Vec::with_capacity(entries.len());
        let mut columns = Vec::with_capacity(entries.len());
        let mut field_slots = BTreeMap::new();

        for (slot, (field, column)) in entries.into_iter().enumerate() {
            if field_slots.insert(field.id, slot).is_some() {
                return Err(
                    TableBindingError::new(TableBindingCode::DuplicateFieldId).with_field(field.id)
                );
            }
            if !Arc::ptr_eq(&row_domain, column.row_domain()) {
                return Err(TableBindingError::new(TableBindingCode::RowDomainMismatch)
                    .with_field(field.id));
            }
            if field.value_type.nullable != column.value_type().nullable {
                return Err(
                    TableBindingError::new(TableBindingCode::NullabilityMismatch)
                        .with_field(field.id),
                );
            }
            if field.value_type.data != column.value_type().data {
                return Err(TableBindingError::new(TableBindingCode::ValueTypeMismatch)
                    .with_field(field.id));
            }
            fields.push(field);
            columns.push(column);
        }

        let owner = OwnerIdentity::fresh().map_err(identity_error)?;
        let version = DataVersion::fresh().map_err(identity_error)?;
        Ok(Self {
            input,
            row_domain,
            fields: fields.into(),
            columns: columns.into(),
            field_slots,
            owner,
            version,
        })
    }

    pub fn input(&self) -> &InputId {
        &self.input
    }

    pub fn row_domain(&self) -> &Arc<RowDomain> {
        &self.row_domain
    }

    pub fn row_count(&self) -> u64 {
        self.row_domain.row_count()
    }

    pub fn fields(&self) -> &[Field] {
        &self.fields
    }

    pub fn columns(&self) -> &[BoundColumn] {
        &self.columns
    }

    pub fn field_slot(&self, field: FieldId) -> Option<usize> {
        self.field_slots.get(&field).copied()
    }

    pub fn field(&self, field: FieldId) -> Option<&Field> {
        self.field_slot(field).map(|slot| &self.fields[slot])
    }

    pub fn column(&self, field: FieldId) -> Option<&BoundColumn> {
        self.field_slot(field).map(|slot| &self.columns[slot])
    }

    pub const fn owner(&self) -> OwnerIdentity {
        self.owner
    }

    pub const fn version(&self) -> DataVersion {
        self.version
    }

    pub fn len(&self) -> usize {
        self.columns.len()
    }

    pub fn is_empty(&self) -> bool {
        self.columns.is_empty()
    }
}

fn identity_error(_: IdentityError) -> TableBindingError {
    TableBindingError::new(TableBindingCode::IdentityExhausted)
}
