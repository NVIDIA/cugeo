// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Inputs composed from relational attributes and geometry sidecars.

use super::{
    column::BoundColumn,
    geometry::BoundGeometryColumn,
    identity::{DataVersion, IdentityError, OwnerIdentity, RowDomain},
    table::{BoundTable, InputId},
};
use cugeo_geometry_plan::FieldId;
use serde::Serialize;
use std::{collections::BTreeMap, fmt, sync::Arc};

/// Stable failures while composing a complete input.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum BoundInputCode {
    IdentityExhausted,
    GeometryInputMismatch,
    GeometryRowDomainMismatch,
    DuplicateGeometryField,
    FieldCollision,
}

/// Bounded context for an input-composition failure.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct BoundInputError {
    code: BoundInputCode,
    field: Option<FieldId>,
}

impl BoundInputError {
    const fn new(code: BoundInputCode) -> Self {
        Self { code, field: None }
    }

    const fn with_field(mut self, field: FieldId) -> Self {
        self.field = Some(field);
        self
    }

    pub const fn code(&self) -> BoundInputCode {
        self.code
    }

    pub const fn field(&self) -> Option<FieldId> {
        self.field
    }
}

impl fmt::Display for BoundInputError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "bound input failed: {:?}", self.code)?;
        if let Some(field) = self.field {
            write!(formatter, ", field {field}")?;
        }
        Ok(())
    }
}

impl std::error::Error for BoundInputError {}

/// One field resolved from an input's `(InputId, FieldId)` namespace.
#[derive(Clone, Copy, Debug)]
pub enum BoundInputColumn<'a> {
    Attribute(&'a BoundColumn),
    Geometry(&'a BoundGeometryColumn),
}

/// An immutable input with relational attributes and ordered geometry sidecars.
#[derive(Clone, Debug)]
pub struct BoundInput {
    table: BoundTable,
    geometries: Arc<[BoundGeometryColumn]>,
    geometry_slots: BTreeMap<FieldId, usize>,
    owner: OwnerIdentity,
    version: DataVersion,
}

impl BoundInput {
    /// # Errors
    /// Returns typed input errors for mismatched input/domain ownership, field
    /// collisions or duplicate geometry fields, or identity exhaustion.
    pub fn try_new(
        table: BoundTable,
        geometries: Vec<BoundGeometryColumn>,
    ) -> Result<Self, BoundInputError> {
        let mut geometry_slots = BTreeMap::new();
        for (slot, geometry) in geometries.iter().enumerate() {
            let field = geometry.field().id;
            if geometry.input() != table.input() {
                return Err(
                    BoundInputError::new(BoundInputCode::GeometryInputMismatch).with_field(field)
                );
            }
            if !Arc::ptr_eq(geometry.row_domain(), table.row_domain()) {
                return Err(
                    BoundInputError::new(BoundInputCode::GeometryRowDomainMismatch)
                        .with_field(field),
                );
            }
            if table.field_slot(field).is_some() {
                return Err(BoundInputError::new(BoundInputCode::FieldCollision).with_field(field));
            }
            if geometry_slots.insert(field, slot).is_some() {
                return Err(
                    BoundInputError::new(BoundInputCode::DuplicateGeometryField).with_field(field)
                );
            }
        }

        let owner = OwnerIdentity::fresh().map_err(identity_error)?;
        let version = DataVersion::fresh().map_err(identity_error)?;
        Ok(Self {
            table,
            geometries: geometries.into(),
            geometry_slots,
            owner,
            version,
        })
    }

    pub fn input(&self) -> &InputId {
        self.table.input()
    }

    pub fn row_domain(&self) -> &Arc<RowDomain> {
        self.table.row_domain()
    }

    pub fn row_count(&self) -> u64 {
        self.table.row_count()
    }

    pub fn table(&self) -> &BoundTable {
        &self.table
    }

    pub fn geometries(&self) -> &[BoundGeometryColumn] {
        &self.geometries
    }

    pub fn geometry(&self, field: FieldId) -> Option<&BoundGeometryColumn> {
        self.geometry_slots
            .get(&field)
            .map(|slot| &self.geometries[*slot])
    }

    /// Resolve a field only when both the input and field identities match.
    pub fn column(&self, input: &InputId, field: FieldId) -> Option<BoundInputColumn<'_>> {
        if input != self.input() {
            return None;
        }
        self.table
            .column(field)
            .map(BoundInputColumn::Attribute)
            .or_else(|| self.geometry(field).map(BoundInputColumn::Geometry))
    }

    pub const fn owner(&self) -> OwnerIdentity {
        self.owner
    }

    pub const fn version(&self) -> DataVersion {
        self.version
    }
}

fn identity_error(_: IdentityError) -> BoundInputError {
    BoundInputError::new(BoundInputCode::IdentityExhausted)
}
