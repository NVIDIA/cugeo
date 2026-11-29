// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Geometry sidecars backed by immutable geometry inputs.

use super::{
    identity::{DataVersion, IdentityError, OwnerIdentity, RowDomain},
    residency::DataResidency,
    table::InputId,
};
use crate::{Points, Zones};
use cugeo_geometry_plan::{Field, FieldId, ValueType};
use serde::Serialize;
use std::{fmt, sync::Arc};

/// Immutable storage retained by a geometry sidecar.
#[derive(Clone)]
pub enum GeometryValues {
    Points(Points),
    Zones(Zones),
}

impl GeometryValues {
    pub fn len(&self) -> usize {
        match self {
            Self::Points(values) => values.len(),
            Self::Zones(values) => values.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn source_kind(&self) -> GeometrySourceKind {
        match self {
            Self::Points(_) => GeometrySourceKind::Points,
            Self::Zones(_) => GeometrySourceKind::Zones,
        }
    }

    pub fn source_version(&self) -> GeometrySourceVersion {
        let (high, low) = match self {
            Self::Points(values) => values.version(),
            Self::Zones(values) => values.version(),
        };
        GeometrySourceVersion { high, low }
    }

    /// Compare the retained physical owner without exposing its address.
    pub fn same_source_owner(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Points(left), Self::Points(right)) => left.same_storage(right),
            (Self::Zones(left), Self::Zones(right)) => left.same_storage(right),
            _ => false,
        }
    }

    pub fn srid(&self) -> i32 {
        match self {
            Self::Points(values) => values.srid(),
            Self::Zones(values) => values.srid(),
        }
    }

    pub fn states(&self) -> &[u8] {
        match self {
            Self::Points(values) => values.states(),
            Self::Zones(values) => values.states(),
        }
    }

    fn is_empty_geometry(&self, row: usize) -> Option<bool> {
        match self {
            Self::Points(values) => values.states().get(row).map(|state| *state == 1),
            Self::Zones(values) => {
                let state = *values.states().get(row)?;
                if state == 1 {
                    return Some(true);
                }
                if state != 2 {
                    return Some(false);
                }
                let part_start = usize::try_from(*values.row_parts().get(row)?).ok()?;
                let part_end = usize::try_from(*values.row_parts().get(row + 1)?).ok()?;
                Some(values.part_rings().get(part_start)? == values.part_rings().get(part_end)?)
            }
        }
    }
}

impl fmt::Debug for GeometryValues {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("GeometryValues")
            .field("source_kind", &self.source_kind())
            .field("rows", &self.len())
            .field("source_version", &self.source_version())
            .finish()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum GeometrySourceKind {
    Points,
    Zones,
}

/// Opaque comparable version of the retained geometry source.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GeometrySourceVersion {
    high: u64,
    low: u64,
}

impl GeometrySourceVersion {
    pub const fn high(self) -> u64 {
        self.high
    }

    pub const fn low(self) -> u64 {
        self.low
    }
}

/// Stable failures while wrapping an immutable geometry source.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum GeometryBindingCode {
    DeclarationMismatch,
    RowCountMismatch,
    IdentityExhausted,
}

/// Bounded context for geometry-sidecar construction failure.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct GeometryBindingError {
    code: GeometryBindingCode,
    field: FieldId,
    expected: Option<u64>,
    actual: Option<u64>,
}

impl GeometryBindingError {
    const fn new(code: GeometryBindingCode, field: FieldId) -> Self {
        Self {
            code,
            field,
            expected: None,
            actual: None,
        }
    }

    const fn with_counts(mut self, expected: u64, actual: u64) -> Self {
        self.expected = Some(expected);
        self.actual = Some(actual);
        self
    }

    pub const fn code(&self) -> GeometryBindingCode {
        self.code
    }

    pub const fn field(&self) -> FieldId {
        self.field
    }

    pub const fn expected(&self) -> Option<u64> {
        self.expected
    }

    pub const fn actual(&self) -> Option<u64> {
        self.actual
    }
}

impl fmt::Display for GeometryBindingError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "geometry binding failed: {:?}, field {}",
            self.code, self.field
        )?;
        if let (Some(expected), Some(actual)) = (self.expected, self.actual) {
            write!(formatter, ", expected {expected}, actual {actual}")?;
        }
        Ok(())
    }
}

impl std::error::Error for GeometryBindingError {}

/// An immutable geometry field aligned to one exact row-domain object.
///
/// The wrapper retains the acquired physical source.  Its owner/version identify
/// this wrapper, while [`Self::source_version`] and [`Self::same_source_owner`]
/// preserve the independent source relationship.
#[derive(Clone, Debug)]
pub struct BoundGeometryColumn {
    input: InputId,
    field: Field,
    row_domain: Arc<RowDomain>,
    values: GeometryValues,
    residency: DataResidency,
    owner: OwnerIdentity,
    version: DataVersion,
}

impl BoundGeometryColumn {
    /// # Errors
    /// Returns `DeclarationMismatch`, `RowCountMismatch` or an identity-allocation
    /// error; retains the field ID and expected/actual counts where applicable.
    pub fn try_new(
        input: InputId,
        field: Field,
        row_domain: Arc<RowDomain>,
        values: GeometryValues,
    ) -> Result<Self, GeometryBindingError> {
        let declaration_matches = match &values {
            GeometryValues::Points(points) => {
                crate::binding::point_declaration_matches(points, &field.value_type)
            }
            GeometryValues::Zones(zones) => {
                crate::binding::zone_declaration_matches(zones, &field.value_type)
            }
        };
        if !declaration_matches {
            return Err(GeometryBindingError::new(
                GeometryBindingCode::DeclarationMismatch,
                field.id,
            ));
        }
        let actual = u64::try_from(values.len()).unwrap_or(u64::MAX);
        if row_domain.row_count() != actual {
            return Err(
                GeometryBindingError::new(GeometryBindingCode::RowCountMismatch, field.id)
                    .with_counts(row_domain.row_count(), actual),
            );
        }
        let owner = OwnerIdentity::fresh().map_err(|error| identity_error(error, field.id))?;
        let version = DataVersion::fresh().map_err(|error| identity_error(error, field.id))?;
        Ok(Self {
            input,
            field,
            row_domain,
            values,
            residency: DataResidency::Host,
            owner,
            version,
        })
    }

    pub fn input(&self) -> &InputId {
        &self.input
    }

    pub fn field(&self) -> &Field {
        &self.field
    }

    pub fn value_type(&self) -> &ValueType {
        &self.field.value_type
    }

    pub fn row_domain(&self) -> &Arc<RowDomain> {
        &self.row_domain
    }

    pub fn row_count(&self) -> u64 {
        self.row_domain.row_count()
    }

    pub fn values(&self) -> &GeometryValues {
        &self.values
    }

    pub fn source_version(&self) -> GeometrySourceVersion {
        self.values.source_version()
    }

    pub fn same_source_owner(&self, other: &Self) -> bool {
        self.values.same_source_owner(&other.values)
    }

    pub fn is_valid(&self, row: u64) -> Option<bool> {
        let row = usize::try_from(row).ok()?;
        self.values.states().get(row).map(|state| *state != 0)
    }

    pub fn is_empty_geometry(&self, row: u64) -> Option<bool> {
        let row = usize::try_from(row).ok()?;
        self.values.is_empty_geometry(row)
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
}

fn identity_error(_: IdentityError, field: FieldId) -> GeometryBindingError {
    GeometryBindingError::new(GeometryBindingCode::IdentityExhausted, field)
}
