// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Residency, layout, row-index and ordering contracts, stage
//! boundaries, canonical subjects, unsupported reasons and assignment
//! dispositions.

use super::{
    validate_text, IrValidationCode, IrValidationError, PhysicalBoundaryId, PhysicalLimits,
    PhysicalStageId,
};
use cugeo_geometry_plan::{
    EvaluationDomain, Field, FieldId, OccurrenceId, RelationId, RequirementId, RowIdentity,
};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Residency {
    Host,
    Device,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ColumnarLayout {
    Canonical,
    FixedWidth,
    Utf8Text,
    /// One EWKB geometry per row.
    GeometrySidecar,
    PairRows,
    /// One ISO WKB geometry per row; only a RESULT field publishes it.
    GeometryWkb,
    /// Native GeoArrow of one geometry type; only a RESULT field publishes
    /// it. `None` leaves the type to the export of the whole result.
    GeometryGeoArrow(Option<GeoArrowType>),
    /// Native GeoArrow of a MultiLineString or MultiPolygon type when the
    /// result's rows hold no LineString or Polygon it would promote, ISO WKB
    /// otherwise, as the native runtime decides from the rows' family mask;
    /// only a RESULT field publishes it.
    GeometryGeoArrowOrWkb(GeoArrowType),
}

/// A native GeoArrow geometry type, by its ISO WKB type code: the family
/// (1 Point through 6 MultiPolygon) plus 1000 for XYZ, 2000 for XYM or 3000
/// for XYZM.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(transparent)]
pub struct GeoArrowType(u32);

impl GeoArrowType {
    /// The type of `family` at `axes`; `None` for a GeometryCollection,
    /// which GeoArrow has no native type for.
    pub fn new(
        family: cugeo_geometry_plan::Family,
        axes: cugeo_geometry_plan::Axes,
    ) -> Option<Self> {
        use cugeo_geometry_plan::{Axes, Family};
        let family = match family {
            Family::Point => 1,
            Family::LineString => 2,
            Family::Polygon => 3,
            Family::MultiPoint => 4,
            Family::MultiLineString => 5,
            Family::MultiPolygon => 6,
            Family::GeometryCollection => return None,
        };
        let dimension = match axes {
            Axes::XY => 0,
            Axes::XYZ => 1000,
            Axes::XYM => 2000,
            Axes::XYZM => 3000,
        };
        Some(Self(family + dimension))
    }

    /// The ISO WKB type code (`cugeo_geometry_cudf_geometry_type`).
    pub const fn iso_code(self) -> u32 {
        self.0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RowIndexType {
    Unsigned32,
    Unsigned64,
    Signed32,
    Signed64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct RowIndexContract {
    pub index_type: RowIndexType,
    pub maximum_inclusive: u64,
    pub missing_sentinel: Option<u64>,
    pub checked_conversion: bool,
}

impl RowIndexContract {
    /// # Errors
    /// Returns an IR validation error if the row-index type cannot represent its
    /// maximum value or required invalid sentinel.
    pub fn validate(self) -> Result<Self, IrValidationError> {
        let representable = match self.index_type {
            RowIndexType::Unsigned32 => u32::MAX as u64,
            RowIndexType::Unsigned64 => u64::MAX,
            RowIndexType::Signed64 => i64::MAX as u64,
            RowIndexType::Signed32 => i32::MAX as u64,
        };
        if self.maximum_inclusive > representable {
            return Err(IrValidationError::new(
                IrValidationCode::InvalidBoundary,
                "row index",
                "declared maximum is not representable by the index type",
            ));
        }
        if self
            .missing_sentinel
            .is_some_and(|sentinel| sentinel > representable || sentinel <= self.maximum_inclusive)
        {
            return Err(IrValidationError::new(
                IrValidationCode::InvalidBoundary,
                "row index",
                "missing sentinel must be representable and outside the valid row range",
            ));
        }
        Ok(self)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum OrderingContract {
    Unspecified,
    PreserveInput,
    CanonicalPairOrder,
    GroupKeyOrder,
    ExplicitKeys,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum BoundaryDomain {
    Scalar {
        domain: EvaluationDomain,
    },
    RelationRows {
        relation: RelationId,
        row_identity: RowIdentity,
    },
    JoinPairs {
        join: RelationId,
        left: RelationId,
        right: RelationId,
        left_index: RowIndexContract,
        right_index: RowIndexContract,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct BoundaryField {
    pub(super) field: Field,
    layout: ColumnarLayout,
}

impl BoundaryField {
    pub fn new(field: Field, layout: ColumnarLayout) -> Self {
        Self { field, layout }
    }
    pub fn field(&self) -> &Field {
        &self.field
    }
    pub const fn layout(&self) -> ColumnarLayout {
        self.layout
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct PhysicalBoundary {
    pub(super) id: PhysicalBoundaryId,
    pub(super) domain: BoundaryDomain,
    pub(super) residency: Residency,
    pub(super) fields: Vec<BoundaryField>,
    pub(super) ordering: OrderingContract,
}

impl PhysicalBoundary {
    /// # Errors
    /// Returns IR validation errors for invalid row-index domains, duplicate
    /// field IDs or incompatible field layouts.
    pub fn try_new(
        id: PhysicalBoundaryId,
        domain: BoundaryDomain,
        residency: Residency,
        fields: Vec<BoundaryField>,
        ordering: OrderingContract,
    ) -> Result<Self, IrValidationError> {
        match &domain {
            BoundaryDomain::Scalar { .. } if fields.len() > 1 => {
                return Err(IrValidationError::new(
                    IrValidationCode::InvalidBoundary,
                    id.to_string(),
                    "a scalar boundary carries at most one field",
                ));
            }
            BoundaryDomain::JoinPairs {
                left_index,
                right_index,
                ..
            } => {
                left_index.validate()?;
                right_index.validate()?;
                if !fields.is_empty() {
                    return Err(IrValidationError::new(
                        IrValidationCode::InvalidBoundary,
                        id.to_string(),
                        "pair-row boundaries carry row indices, not canonical fields",
                    ));
                }
            }
            _ => {}
        }
        let mut ids = BTreeSet::new();
        if fields.iter().any(|field| !ids.insert(field.field.id)) {
            return Err(IrValidationError::new(
                IrValidationCode::DuplicateField,
                id.to_string(),
                "a field occurs more than once on the boundary",
            ));
        }
        Ok(Self {
            id,
            domain,
            residency,
            fields,
            ordering,
        })
    }

    pub const fn id(&self) -> PhysicalBoundaryId {
        self.id
    }
    pub fn domain(&self) -> &BoundaryDomain {
        &self.domain
    }
    pub const fn residency(&self) -> Residency {
        self.residency
    }
    pub fn fields(&self) -> &[BoundaryField] {
        &self.fields
    }
    pub const fn ordering(&self) -> OrderingContract {
        self.ordering
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(tag = "kind", content = "id", rename_all = "snake_case")]
pub enum CanonicalSubject {
    Relation(RelationId),
    Occurrence(OccurrenceId),
    Field(FieldId),
    Requirement(RequirementId),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum UnsupportedReasonCode {
    UnsupportedOperator,
    UnsupportedSignature,
    MissingImplementation,
    AmbiguousImplementation,
    IncompatibleBoundary,
    RowWidthUnproven,
    LimitExceeded,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct UnsupportedReason {
    code: UnsupportedReasonCode,
    pub(super) detail: String,
}

impl UnsupportedReason {
    /// # Errors
    /// Returns an IR text-validation error for an empty or oversized reason.
    pub fn try_new(
        code: UnsupportedReasonCode,
        detail: impl Into<String>,
        limits: PhysicalLimits,
    ) -> Result<Self, IrValidationError> {
        let detail = detail.into();
        validate_text("unsupported reason", &detail, limits.string_bytes)?;
        Ok(Self { code, detail })
    }
    pub const fn code(&self) -> UnsupportedReasonCode {
        self.code
    }
    pub fn detail(&self) -> &str {
        &self.detail
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum Disposition {
    Assigned { stage: PhysicalStageId },
    Unsupported { reason: UnsupportedReason },
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct AssignmentDisposition {
    pub(super) relations: BTreeMap<RelationId, Disposition>,
    pub(super) occurrences: BTreeMap<OccurrenceId, Disposition>,
    pub(super) requirements: BTreeMap<RequirementId, Disposition>,
}

impl AssignmentDisposition {
    /// # Errors
    /// Returns IR limit errors for assignment counts, diagnostic counts or text bounds.
    pub fn try_new(
        relations: BTreeMap<RelationId, Disposition>,
        occurrences: BTreeMap<OccurrenceId, Disposition>,
        requirements: BTreeMap<RequirementId, Disposition>,
        limits: PhysicalLimits,
    ) -> Result<Self, IrValidationError> {
        let count = relations
            .len()
            .checked_add(occurrences.len())
            .and_then(|n| n.checked_add(requirements.len()))
            .ok_or_else(|| IrValidationError::limit("assignments", "assignment count overflow"))?;
        if count > limits.assignments {
            return Err(IrValidationError::limit(
                "assignments",
                "too many canonical assignments",
            ));
        }
        let mut unsupported = 0usize;
        let mut text_bytes = 0usize;
        for disposition in relations
            .values()
            .chain(occurrences.values())
            .chain(requirements.values())
        {
            if let Disposition::Unsupported { reason } = disposition {
                validate_text("unsupported reason", &reason.detail, limits.string_bytes)?;
                unsupported = unsupported.checked_add(1).ok_or_else(|| {
                    IrValidationError::limit("assignments", "diagnostic count overflow")
                })?;
                text_bytes = text_bytes.checked_add(reason.detail.len()).ok_or_else(|| {
                    IrValidationError::limit("assignments", "diagnostic text size overflow")
                })?;
            }
        }
        if unsupported > limits.diagnostics || text_bytes > limits.string_bytes {
            return Err(IrValidationError::limit(
                "assignments",
                "unsupported diagnostics exceed count or text limits",
            ));
        }
        Ok(Self {
            relations,
            occurrences,
            requirements,
        })
    }

    pub fn relations(&self) -> &BTreeMap<RelationId, Disposition> {
        &self.relations
    }
    pub fn occurrences(&self) -> &BTreeMap<OccurrenceId, Disposition> {
        &self.occurrences
    }
    pub fn requirements(&self) -> &BTreeMap<RequirementId, Disposition> {
        &self.requirements
    }
}
