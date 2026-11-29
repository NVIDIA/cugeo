// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::{
    identity::{DataVersion, IdentityError, OwnerIdentity, RowDomain},
    residency::DataResidency,
    table::{TableBindingCode, TableBindingError},
    validity::HostValidity,
};
use cugeo_geometry_plan::{DataType, ValueType};
use std::sync::Arc;

/// Immutable host storage for the relational logical types accepted at binding.
///
/// Boolean values use one byte per row.  The bytes are checked at column binding:
/// valid rows must contain zero or one, while NULL-row payloads remain opaque.
#[derive(Clone, Debug, PartialEq)]
pub enum HostColumnValues {
    Boolean(Arc<[u8]>),
    Int32(Arc<[i32]>),
    Int64(Arc<[i64]>),
    Float64(Arc<[f64]>),
    /// Valid UTF-8 is guaranteed by `String`; binding additionally rejects the
    /// NUL code point that PostgreSQL text cannot contain.
    Text(Arc<[String]>),
    /// Arbitrary bytes (PostgreSQL bytea).
    Binary(Arc<[Vec<u8>]>),
}

impl HostColumnValues {
    pub fn len(&self) -> usize {
        match self {
            Self::Boolean(values) => values.len(),
            Self::Int32(values) => values.len(),
            Self::Int64(values) => values.len(),
            Self::Float64(values) => values.len(),
            Self::Text(values) => values.len(),
            Self::Binary(values) => values.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn matches_data_type(&self, data_type: &DataType) -> bool {
        matches!(
            (self, data_type),
            (Self::Boolean(_), DataType::Boolean)
                | (Self::Int32(_), DataType::Int32)
                | (Self::Int64(_), DataType::Int64)
                | (Self::Float64(_), DataType::Float64)
                | (Self::Text(_), DataType::Text { .. })
                | (Self::Binary(_), DataType::Binary)
        )
    }
}

/// An immutable relational column bound to one concrete row domain.
///
/// Construction is the authority boundary for host buffers.  Owner and version
/// identities are process-local and deliberately cannot be deserialized.
#[derive(Clone, Debug)]
pub struct BoundColumn {
    row_domain: Arc<RowDomain>,
    value_type: ValueType,
    values: HostColumnValues,
    validity: HostValidity,
    residency: DataResidency,
    owner: OwnerIdentity,
    version: DataVersion,
}

impl BoundColumn {
    /// Validate and bind immutable host storage to an exact row domain and type.
    ///
    /// # Errors
    /// Returns typed table-binding errors for unsupported/mismatched types, row or
    /// validity lengths, invalid present Boolean/text values, nonnullable NULLs or
    /// identity exhaustion; invalid-row payloads are not interpreted.
    pub fn try_new_host(
        row_domain: Arc<RowDomain>,
        value_type: ValueType,
        values: HostColumnValues,
        validity: HostValidity,
    ) -> Result<Self, TableBindingError> {
        let row_count = usize::try_from(row_domain.row_count()).map_err(|_| {
            TableBindingError::new(TableBindingCode::RowCountNotAddressable)
                .with_expected(row_domain.row_count())
        })?;

        if values.len() != row_count {
            return Err(
                TableBindingError::new(TableBindingCode::ValueLengthMismatch)
                    .with_expected(row_domain.row_count())
                    .with_actual(usize_as_u64(values.len())),
            );
        }

        match &value_type.data {
            DataType::Boolean
            | DataType::Int32
            | DataType::Int64
            | DataType::Float64
            | DataType::Text { .. } => {}
            _ => {
                return Err(TableBindingError::new(
                    TableBindingCode::UnsupportedValueType,
                ));
            }
        }
        if !values.matches_data_type(&value_type.data) {
            return Err(TableBindingError::new(TableBindingCode::ValueTypeMismatch));
        }

        if let HostValidity::Bytes(bytes) = &validity {
            if bytes.len() != row_count {
                return Err(
                    TableBindingError::new(TableBindingCode::ValidityLengthMismatch)
                        .with_expected(row_domain.row_count())
                        .with_actual(usize_as_u64(bytes.len())),
                );
            }
            for (row, byte) in bytes.iter().copied().enumerate() {
                if byte > 1 {
                    return Err(
                        TableBindingError::new(TableBindingCode::InvalidValidityByte)
                            .with_row(usize_as_u64(row))
                            .with_actual(u64::from(byte)),
                    );
                }
                if !value_type.nullable && byte == 0 {
                    return Err(TableBindingError::new(TableBindingCode::NonNullableNull)
                        .with_row(usize_as_u64(row)));
                }
            }
        }

        if let HostColumnValues::Boolean(bytes) = &values {
            for row in 0..row_count {
                let valid = match &validity {
                    HostValidity::AllValid => true,
                    HostValidity::Bytes(validity) => validity[row] == 1,
                };
                if !valid {
                    continue;
                }
                let byte = bytes[row];
                if byte > 1 {
                    return Err(
                        TableBindingError::new(TableBindingCode::InvalidBooleanValue)
                            .with_row(usize_as_u64(row))
                            .with_actual(u64::from(byte)),
                    );
                }
            }
        }
        if let HostColumnValues::Text(strings) = &values {
            for row in 0..row_count {
                let valid = match &validity {
                    HostValidity::AllValid => true,
                    HostValidity::Bytes(validity) => validity[row] == 1,
                };
                if valid && strings[row].as_bytes().contains(&0) {
                    return Err(TableBindingError::new(TableBindingCode::InvalidTextValue)
                        .with_row(usize_as_u64(row)));
                }
            }
        }

        let owner = OwnerIdentity::fresh().map_err(identity_error)?;
        let version = DataVersion::fresh().map_err(identity_error)?;
        Ok(Self {
            row_domain,
            value_type,
            values,
            validity,
            residency: DataResidency::Host,
            owner,
            version,
        })
    }

    pub fn row_domain(&self) -> &Arc<RowDomain> {
        &self.row_domain
    }

    pub fn value_type(&self) -> &ValueType {
        &self.value_type
    }

    pub fn values(&self) -> &HostColumnValues {
        &self.values
    }

    pub fn validity(&self) -> &HostValidity {
        &self.validity
    }

    /// Return the validity of one row, or `None` when the row is outside this
    /// column's exact domain.
    pub fn is_valid(&self, row: u64) -> Option<bool> {
        if row >= self.row_count() {
            return None;
        }
        let row = usize::try_from(row).ok()?;
        let row_count = usize::try_from(self.row_count()).ok()?;
        self.validity.is_valid(row, row_count)
    }

    pub fn residency(&self) -> &DataResidency {
        &self.residency
    }

    pub const fn owner(&self) -> OwnerIdentity {
        self.owner
    }

    pub const fn version(&self) -> DataVersion {
        self.version
    }

    pub fn row_count(&self) -> u64 {
        self.row_domain.row_count()
    }
}

fn identity_error(_: IdentityError) -> TableBindingError {
    TableBindingError::new(TableBindingCode::IdentityExhausted)
}

pub(super) fn usize_as_u64(value: usize) -> u64 {
    u64::try_from(value).unwrap_or(u64::MAX)
}
