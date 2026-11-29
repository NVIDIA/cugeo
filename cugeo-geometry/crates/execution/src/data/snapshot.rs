// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Immutable reconciliation between verified logical reads and bound inputs.

use super::{BoundInput, BoundTable, DataVersion, GeometrySourceVersion, InputId, OwnerIdentity};
use cugeo_geometry_plan::{
    BoundRelationKind, CanonicalPlan, FieldId, FieldLineage, SchemaSnapshot, SemanticEnvironment,
    Shape,
};
use serde::Serialize;
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
    sync::Arc,
};

/// Stable failure categories for canonical table reconciliation and stale checks.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum BindingSnapshotCode {
    PlanDeclarationMismatch,
    PlanReadMismatch,
    DuplicateInput,
    MissingInput,
    UnexpectedInput,
    MissingDeclaration,
    RowDomainMismatch,
    ShapeMismatch,
    FieldNotDeclared,
    FieldMismatch,
    MissingRequiredField,
    CurrentBindingCountMismatch,
    StaleRowDomain,
    StaleColumn,
    StaleGeometry,
    StaleTable,
    StaleInput,
}

/// Fixed-shape context for a snapshot failure.
///
/// Input names are intentionally represented by their stable sorted slot rather
/// than retained in diagnostics, so an arbitrarily long canonical identifier
/// cannot make an error unbounded.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct BindingSnapshotError {
    code: BindingSnapshotCode,
    input_slot: Option<u64>,
    field: Option<FieldId>,
    expected: Option<u64>,
    actual: Option<u64>,
}

impl BindingSnapshotError {
    const fn new(code: BindingSnapshotCode) -> Self {
        Self {
            code,
            input_slot: None,
            field: None,
            expected: None,
            actual: None,
        }
    }

    fn with_input_slot(mut self, input_slot: usize) -> Self {
        self.input_slot = Some(usize_as_u64(input_slot));
        self
    }

    const fn with_field(mut self, field: FieldId) -> Self {
        self.field = Some(field);
        self
    }

    fn with_counts(mut self, expected: usize, actual: usize) -> Self {
        self.expected = Some(usize_as_u64(expected));
        self.actual = Some(usize_as_u64(actual));
        self
    }

    pub const fn code(&self) -> BindingSnapshotCode {
        self.code
    }

    pub const fn input_slot(&self) -> Option<u64> {
        self.input_slot
    }

    pub const fn field(&self) -> Option<FieldId> {
        self.field
    }

    pub const fn expected(&self) -> Option<u64> {
        self.expected
    }

    pub const fn actual(&self) -> Option<u64> {
        self.actual
    }
}

impl fmt::Display for BindingSnapshotError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "binding snapshot failed: {:?}", self.code)?;
        if let Some(input) = self.input_slot {
            write!(formatter, ", input slot {input}")?;
        }
        if let Some(field) = self.field {
            write!(formatter, ", field {field}")?;
        }
        if let (Some(expected), Some(actual)) = (self.expected, self.actual) {
            write!(formatter, ", expected {expected}, actual {actual}")?;
        }
        Ok(())
    }
}

impl std::error::Error for BindingSnapshotError {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ColumnVersion {
    field: FieldId,
    owner: OwnerIdentity,
    version: DataVersion,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct GeometryVersion {
    field: FieldId,
    owner: OwnerIdentity,
    version: DataVersion,
    source_version: GeometrySourceVersion,
}

/// Exact immutable versions retained for one bound input table.
#[derive(Clone, Debug)]
pub struct TableSnapshot {
    input: InputId,
    row_domain_owner: OwnerIdentity,
    row_domain_version: DataVersion,
    columns: Arc<[ColumnVersion]>,
    geometries: Arc<[GeometryVersion]>,
    table_owner: OwnerIdentity,
    table_version: DataVersion,
    input_owner: OwnerIdentity,
    input_version: DataVersion,
}

impl TableSnapshot {
    fn capture(input: &BoundInput) -> Self {
        let table = input.table();
        Self {
            input: table.input().clone(),
            row_domain_owner: table.row_domain().owner(),
            row_domain_version: table.row_domain().version(),
            columns: table
                .fields()
                .iter()
                .zip(table.columns())
                .map(|(field, column)| ColumnVersion {
                    field: field.id,
                    owner: column.owner(),
                    version: column.version(),
                })
                .collect(),
            geometries: input
                .geometries()
                .iter()
                .map(|geometry| GeometryVersion {
                    field: geometry.field().id,
                    owner: geometry.owner(),
                    version: geometry.version(),
                    source_version: geometry.source_version(),
                })
                .collect(),
            table_owner: table.owner(),
            table_version: table.version(),
            input_owner: input.owner(),
            input_version: input.version(),
        }
    }

    pub fn input(&self) -> &InputId {
        &self.input
    }

    pub const fn table_owner(&self) -> OwnerIdentity {
        self.table_owner
    }

    pub const fn table_version(&self) -> DataVersion {
        self.table_version
    }

    pub const fn row_domain_owner(&self) -> OwnerIdentity {
        self.row_domain_owner
    }

    pub const fn row_domain_version(&self) -> DataVersion {
        self.row_domain_version
    }

    pub fn column_count(&self) -> usize {
        self.columns.len()
    }

    pub fn geometry_count(&self) -> usize {
        self.geometries.len()
    }

    pub const fn input_owner(&self) -> OwnerIdentity {
        self.input_owner
    }

    pub const fn input_version(&self) -> DataVersion {
        self.input_version
    }

    fn validate(
        &self,
        original: &BoundInput,
        current: &BoundInput,
        input_slot: usize,
    ) -> Result<(), BindingSnapshotError> {
        let table = current.table();
        if self.input != *current.input() {
            return Err(
                BindingSnapshotError::new(BindingSnapshotCode::PlanReadMismatch)
                    .with_input_slot(input_slot),
            );
        }
        let domain = table.row_domain();
        if self.row_domain_owner != domain.owner() || self.row_domain_version != domain.version() {
            return Err(
                BindingSnapshotError::new(BindingSnapshotCode::StaleRowDomain)
                    .with_input_slot(input_slot),
            );
        }
        if self.columns.len() != table.columns().len() {
            return Err(BindingSnapshotError::new(
                BindingSnapshotCode::CurrentBindingCountMismatch,
            )
            .with_input_slot(input_slot)
            .with_counts(self.columns.len(), table.columns().len()));
        }
        for (expected, (field, column)) in self
            .columns
            .iter()
            .zip(table.fields().iter().zip(table.columns()))
        {
            if expected.field != field.id
                || expected.owner != column.owner()
                || expected.version != column.version()
            {
                return Err(BindingSnapshotError::new(BindingSnapshotCode::StaleColumn)
                    .with_input_slot(input_slot)
                    .with_field(field.id));
            }
        }
        if self.geometries.len() != current.geometries().len() {
            return Err(BindingSnapshotError::new(
                BindingSnapshotCode::CurrentBindingCountMismatch,
            )
            .with_input_slot(input_slot)
            .with_counts(self.geometries.len(), current.geometries().len()));
        }
        for (expected, (old, geometry)) in self
            .geometries
            .iter()
            .zip(original.geometries().iter().zip(current.geometries()))
        {
            if expected.field != geometry.field().id
                || expected.owner != geometry.owner()
                || expected.version != geometry.version()
                || expected.source_version != geometry.source_version()
                || !old.same_source_owner(geometry)
            {
                return Err(
                    BindingSnapshotError::new(BindingSnapshotCode::StaleGeometry)
                        .with_input_slot(input_slot)
                        .with_field(geometry.field().id),
                );
            }
        }
        if self.table_owner != table.owner() || self.table_version != table.version() {
            return Err(BindingSnapshotError::new(BindingSnapshotCode::StaleTable)
                .with_input_slot(input_slot));
        }
        if self.input_owner != current.owner() || self.input_version != current.version() {
            return Err(BindingSnapshotError::new(BindingSnapshotCode::StaleInput)
                .with_input_slot(input_slot));
        }
        Ok(())
    }
}

/// Opaque, retained bindings reconciled to one canonical declaration snapshot.
///
/// The snapshot owns clones of every input, and therefore every immutable Arc
/// attribute and geometry buffer. It is reusable only for plans with the same
/// declarations and exact read inventory. It has no deserializer or constructor
/// from version DTOs.
#[derive(Clone, Debug)]
pub struct BindingSnapshot {
    declaration_fingerprint: String,
    reads: BTreeMap<InputId, BTreeSet<FieldId>>,
    input_slots: BTreeMap<InputId, usize>,
    inputs: Arc<[BoundInput]>,
    versions: Arc<[TableSnapshot]>,
}

impl BindingSnapshot {
    /// # Errors
    /// Returns typed snapshot errors for changed declarations, invalid Reads,
    /// missing/duplicate/unexpected inputs, or incompatible fields, domains and versions.
    pub fn try_new(
        plan: &CanonicalPlan,
        schema: &SchemaSnapshot,
        environment: &SemanticEnvironment,
        inputs: Vec<BoundInput>,
    ) -> Result<Self, BindingSnapshotError> {
        if !plan.matches_declarations(schema, environment) {
            return Err(BindingSnapshotError::new(
                BindingSnapshotCode::PlanDeclarationMismatch,
            ));
        }

        let reads = plan_reads(plan)?;
        let mut provided = BTreeMap::new();
        for input in inputs {
            let key = input.input().clone();
            if provided.insert(key, input).is_some() {
                return Err(BindingSnapshotError::new(
                    BindingSnapshotCode::DuplicateInput,
                ));
            }
        }

        if let Some((slot, _)) = reads
            .keys()
            .enumerate()
            .find(|(_, input)| !provided.contains_key(*input))
        {
            return Err(
                BindingSnapshotError::new(BindingSnapshotCode::MissingInput).with_input_slot(slot)
            );
        }
        if provided.keys().any(|input| !reads.contains_key(input)) {
            return Err(BindingSnapshotError::new(
                BindingSnapshotCode::UnexpectedInput,
            ));
        }

        let declarations: BTreeMap<_, _> = schema
            .inputs
            .iter()
            .map(|input| (input.name.as_str(), input))
            .collect();
        let mut ordered = Vec::with_capacity(reads.len());
        for (slot, (input, required)) in reads.iter().enumerate() {
            let declaration = declarations.get(input.as_str()).ok_or_else(|| {
                BindingSnapshotError::new(BindingSnapshotCode::MissingDeclaration)
                    .with_input_slot(slot)
            })?;
            let bound = provided
                .remove(input)
                .expect("required input presence checked above");
            validate_input(slot, required, declaration, &bound)?;
            ordered.push(bound);
        }
        let versions = ordered.iter().map(TableSnapshot::capture).collect();
        let input_slots = ordered
            .iter()
            .enumerate()
            .map(|(slot, input)| (input.input().clone(), slot))
            .collect();
        Ok(Self {
            declaration_fingerprint: plan.declaration_fingerprint().to_owned(),
            reads,
            input_slots,
            inputs: ordered.into(),
            versions,
        })
    }

    pub fn declaration_fingerprint(&self) -> &str {
        &self.declaration_fingerprint
    }

    pub fn inputs(&self) -> &[BoundInput] {
        &self.inputs
    }

    pub fn input(&self, input: &InputId) -> Option<&BoundInput> {
        self.input_slots.get(input).map(|slot| &self.inputs[*slot])
    }

    pub fn table(&self, input: &InputId) -> Option<&BoundTable> {
        self.input_slots
            .get(input)
            .map(|slot| self.inputs[*slot].table())
    }

    pub fn table_snapshots(&self) -> &[TableSnapshot] {
        &self.versions
    }

    /// Confirm that a plan uses the same canonical declarations and read fields.
    ///
    /// # Errors
    /// Returns `PlanDeclarationMismatch` or `PlanReadMismatch` if the plan differs
    /// from the captured declaration/Read set, or a diagnostic for invalid Reads.
    pub fn validate_plan(&self, plan: &CanonicalPlan) -> Result<(), BindingSnapshotError> {
        if self.declaration_fingerprint != plan.declaration_fingerprint() {
            return Err(BindingSnapshotError::new(
                BindingSnapshotCode::PlanDeclarationMismatch,
            ));
        }
        if self.reads != plan_reads(plan)? {
            return Err(BindingSnapshotError::new(
                BindingSnapshotCode::PlanReadMismatch,
            ));
        }
        Ok(())
    }

    /// Compare replacement bindings with the exact versions captured here.
    ///
    /// Callers pass current inputs in any order. Domain freshness is checked before
    /// attributes, geometry, table and input wrappers, producing stable stale codes.
    ///
    /// # Errors
    /// Returns typed snapshot errors for missing/duplicate inputs, count mismatch
    /// or changed table, column, geometry or row-domain ownership/version facts.
    pub fn validate_current(&self, current: &[BoundInput]) -> Result<(), BindingSnapshotError> {
        if current.len() != self.inputs.len() {
            return Err(BindingSnapshotError::new(
                BindingSnapshotCode::CurrentBindingCountMismatch,
            )
            .with_counts(self.inputs.len(), current.len()));
        }
        let by_input: BTreeMap<_, _> = current
            .iter()
            .map(|input| (input.input().as_str(), input))
            .collect();
        if by_input.len() != current.len() {
            return Err(BindingSnapshotError::new(
                BindingSnapshotCode::DuplicateInput,
            ));
        }
        for (slot, version) in self.versions.iter().enumerate() {
            let current = by_input.get(version.input().as_str()).ok_or_else(|| {
                BindingSnapshotError::new(BindingSnapshotCode::MissingInput).with_input_slot(slot)
            })?;
            version.validate(&self.inputs[slot], current, slot)?;
        }
        Ok(())
    }
}

fn plan_reads(
    plan: &CanonicalPlan,
) -> Result<BTreeMap<InputId, BTreeSet<FieldId>>, BindingSnapshotError> {
    let mut reads = BTreeMap::new();
    for relation in &plan.graph().relations {
        let BoundRelationKind::Read { input, .. } = &relation.kind else {
            continue;
        };
        let input_id = InputId::try_new(input.clone())
            .map_err(|_| BindingSnapshotError::new(BindingSnapshotCode::PlanReadMismatch))?;
        let required = reads.entry(input_id).or_insert_with(BTreeSet::new);
        for field in &relation.fields {
            let FieldLineage::Input {
                input: lineage_input,
                field,
            } = &field.lineage
            else {
                return Err(BindingSnapshotError::new(
                    BindingSnapshotCode::PlanReadMismatch,
                ));
            };
            if lineage_input != input {
                return Err(BindingSnapshotError::new(
                    BindingSnapshotCode::PlanReadMismatch,
                ));
            }
            required.insert(*field);
        }
    }
    Ok(reads)
}

fn validate_input(
    input_slot: usize,
    required: &BTreeSet<FieldId>,
    declaration: &cugeo_geometry_plan::InputSchema,
    input: &BoundInput,
) -> Result<(), BindingSnapshotError> {
    let table = input.table();
    if table.row_domain().name() != declaration.row_domain {
        return Err(
            BindingSnapshotError::new(BindingSnapshotCode::RowDomainMismatch)
                .with_input_slot(input_slot),
        );
    }
    if declaration.shape == Shape::Scalar && table.row_count() != 1 {
        return Err(
            BindingSnapshotError::new(BindingSnapshotCode::ShapeMismatch)
                .with_input_slot(input_slot),
        );
    }

    let declared: BTreeMap<_, _> = declaration
        .fields
        .iter()
        .map(|field| (field.id, field))
        .collect();
    for field in table.fields() {
        let expected = declared.get(&field.id).ok_or_else(|| {
            BindingSnapshotError::new(BindingSnapshotCode::FieldNotDeclared)
                .with_input_slot(input_slot)
                .with_field(field.id)
        })?;
        if *expected != field {
            return Err(
                BindingSnapshotError::new(BindingSnapshotCode::FieldMismatch)
                    .with_input_slot(input_slot)
                    .with_field(field.id),
            );
        }
    }
    for geometry in input.geometries() {
        let field = geometry.field();
        let expected = declared.get(&field.id).ok_or_else(|| {
            BindingSnapshotError::new(BindingSnapshotCode::FieldNotDeclared)
                .with_input_slot(input_slot)
                .with_field(field.id)
        })?;
        if *expected != field {
            return Err(
                BindingSnapshotError::new(BindingSnapshotCode::FieldMismatch)
                    .with_input_slot(input_slot)
                    .with_field(field.id),
            );
        }
    }
    if let Some(field) = required
        .iter()
        .find(|field| input.column(input.input(), **field).is_none())
    {
        return Err(
            BindingSnapshotError::new(BindingSnapshotCode::MissingRequiredField)
                .with_input_slot(input_slot)
                .with_field(*field),
        );
    }
    Ok(())
}

fn usize_as_u64(value: usize) -> u64 {
    match u64::try_from(value) {
        Ok(value) => value,
        Err(_) => u64::MAX,
    }
}
