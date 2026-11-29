// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Deterministic capability requirements derived from canonical logical meaning.
//!
//! This module consumes declarations only.  A [`RequiredCapabilitySet`] is a
//! matching input for physical planning; it is neither executable authority nor
//! evidence that a provider actually implements the contracts it advertises.

use super::{capability, PlanningFailureKind};
use super::{
    capability::{
        expected_output_behavior, AggregateContract, AllocationFailureContract, AverageContract,
        AverageOverflowContract, AverageRoundingContract, CapabilityContract, CapabilityError,
        CapabilityLimits, CountContract, CountLowering, DeviceAllocationContract,
        EvaluationDomainClass, GeometryCollectContract, GeometryUnionContract, NullContract,
        OperatorContract, OutputOwnershipContract, OverflowContract, PinnedHostContract,
        RequirementContract, RequirementGuardContract, ResourceContract, StableErrorPhase,
        StableJoinKind, StableRequirementKind, StableShape, StreamContract,
        SynchronizationContract, ValueAggregateContract, ValueAggregateKind, ValueContract,
    },
    ir::{ColumnarLayout, PhysicalCountKind, PhysicalLimits, Residency},
};
use cugeo_geometry_plan::{
    catalog::Operation, evidence::Dependency, evidence::Subject, BoundAggregateFunction,
    BoundExprKind, BoundExpression, BoundRelation, BoundRelationKind, BoundRoot, BoundSortExpr,
    CanonicalPlan, DataType, EvaluationDomain, Field, FieldId, FieldLineage, Guard, JoinKind,
    NullConversion, OccurrenceId, PairingRelation, PlanGraph, PropertyState, RelationId,
    Requirement, RequirementId, ResultContract, RowIdentity, Shape, Source, TimeUnit, ValueType,
};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

mod builders;
mod graph_index;
mod requirements;
mod validation;
use builders::*;
use graph_index::*;
use requirements::*;
use validation::*;

/// Backend-neutral choices applied consistently while deriving exact contracts.
///
/// Intermediate and final ownership are separate because an execution stage may
/// retire its output after downstream stream completion, while a final result is
/// retained by the caller.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct ContractTarget {
    residency: Residency,
    fixed_width_layout: ColumnarLayout,
    text_layout: ColumnarLayout,
    geometry_layout: ColumnarLayout,
    opaque_layout: ColumnarLayout,
    stream: StreamContract,
    synchronization: SynchronizationContract,
    intermediate_resources: ResourceContract,
    result_resources: ResourceContract,
    count_rows_lowering: CountLowering,
    count_valid_lowering: CountLowering,
    #[serde(skip_serializing_if = "ResultGeometryEncoding::is_auto")]
    result_geometry_encoding: ResultGeometryEncoding,
}

/// The encoding a query asks its RESULT geometry fields to be published in.
/// The encoding each field gets is [`result_geometry_layout`]'s.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ResultGeometryEncoding {
    /// Native GeoArrow where the facts prove one type, ISO WKB
    /// (`geoarrow.wkb`) where they do not, for a field whose CRS the GeoArrow
    /// metadata names ([`result_geometry_srid`]); EWKB otherwise.
    #[default]
    Auto,
    /// Native GeoArrow; a field it cannot carry is refused.
    #[serde(rename = "geoarrow")]
    GeoArrow,
    /// ISO WKB (`geoarrow.wkb`) where the GeoArrow metadata names the
    /// field's CRS; EWKB otherwise.
    IsoWkb,
    /// EWKB (geometry_send's bytes; the SRID inline when nonzero).
    Ewkb,
}

impl ResultGeometryEncoding {
    fn is_auto(&self) -> bool {
        *self == Self::Auto
    }
}

/// Why a RESULT geometry field cannot be published in the encoding asked
/// for. Each reason is of one refusal class.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ResultEncodingRefusal {
    /// The producer retains WKB storage, whose native GeoArrow export is absent.
    WkbStorage,
    /// The facts admit more than one GeoArrow type (a missing capability:
    /// GeoArrow's mixed-type union is not produced).
    MixedTypes,
    /// The field's CRS is a Uniform CRS other than a positive `postgis:srid`,
    /// which the GeoArrow result metadata does not name (a missing capability).
    CrsMetadata,
    /// Each value carries its own CRS, which one GeoArrow field cannot
    /// mean (unsupported meaning).
    PerValueCrs,
}

impl ResultEncodingRefusal {
    pub const fn detail(self) -> &'static str {
        match self {
            Self::WkbStorage => "native GeoArrow export of WKB-backed geometry is not implemented",
            Self::MixedTypes => {
                "native GeoArrow carries one geometry type and the facts admit several"
            }
            Self::CrsMetadata => "native GeoArrow result metadata names no CRS but a PostGIS SRID",
            Self::PerValueCrs => "a per-value CRS has no meaning in one GeoArrow field",
        }
    }
}

/// The GeoArrow type the facts of `geometry` prove: `Ok(Some(type))` for one
/// family group ({Point}, {LineString, MultiLineString}, {Polygon,
/// MultiPolygon} or {MultiPoint}; the Multi member when it is admitted) at
/// one axes set, `Ok(None)` when the facts leave the families or the axes
/// open or ambiguous, and `Err(())` when closed families span type groups.
fn proven_geoarrow_type(
    geometry: &cugeo_geometry_plan::GeometryType,
) -> Result<Option<super::ir::GeoArrowType>, ()> {
    use cugeo_geometry_plan::Family;
    const GROUPS: [&[Family]; 4] = [
        &[Family::Point],
        &[Family::LineString, Family::MultiLineString],
        &[Family::Polygon, Family::MultiPolygon],
        &[Family::MultiPoint],
    ];
    let families_open = geometry.families.is_empty() || geometry.families == Family::all();
    let axes_open = geometry.axes.len() != 1;
    let group = GROUPS.iter().find(|group| {
        geometry
            .families
            .iter()
            .all(|family| group.contains(family))
    });
    if !families_open && group.is_none() {
        return Err(());
    }
    if families_open || axes_open {
        return Ok(None);
    }
    let family = *geometry
        .families
        .last()
        .expect("closed families are not empty");
    let axes = *geometry.axes.first().expect("closed axes are not empty");
    Ok(super::ir::GeoArrowType::new(family, axes))
}

/// The SRID the ISO WKB and GeoArrow metadata of a RESULT geometry field
/// names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResultSrid {
    /// This PostGIS SRID, 0 for no CRS.
    Declared(i32),
    /// The one SRID the field's geometry carries at execution.
    FromRows,
}

/// The PostGIS SRID the ISO WKB and GeoArrow metadata of a RESULT geometry
/// field of `geometry` names: `Declared(0)` for a CRS-free field
/// (`spatial:crs` Absent or Uniform without a value), `Declared(srid)` for a
/// Uniform positive SRID (`Crs::Opaque` of producer `postgis:srid` whose
/// identity is a positive `i32` in canonical decimal), `FromRows` for an
/// Unknown CRS, which the rows determine (a decoded geometry carries one
/// SRID), and `None` for any other CRS, which that metadata does not name.
/// This is the one place that maps a result field's CRS to its published
/// SRID.
pub fn result_geometry_srid(geometry: &cugeo_geometry_plan::GeometryType) -> Option<ResultSrid> {
    use cugeo_geometry_plan::{Crs, PropertyState, PropertyValue};
    let mut srid = 0;
    let mut from_rows = false;
    for property in geometry
        .properties
        .iter()
        .filter(|property| property.id == "spatial:crs")
    {
        match &property.value {
            PropertyState::Absent | PropertyState::Uniform(None) => {}
            PropertyState::Unknown => from_rows = true,
            PropertyState::Uniform(Some(PropertyValue::Crs(Crs::Opaque {
                producer,
                identity,
            }))) if producer == "postgis:srid" => {
                let value = identity.parse::<i32>().ok().filter(|value| {
                    *value > 0 && value.to_string() == *identity && (srid == 0 || srid == *value)
                })?;
                srid = value;
            }
            _ => return None,
        }
    }
    match (from_rows, srid) {
        (false, srid) => Some(ResultSrid::Declared(srid)),
        (true, 0) => Some(ResultSrid::FromRows),
        (true, _) => None,
    }
}

/// The layout of a RESULT geometry field of `geometry` under `encoding`. This
/// is the one place that chooses a result geometry encoding.
///
/// A field whose CRS the GeoArrow metadata names ([`result_geometry_srid`]:
/// none, a positive `postgis:srid`, or the one SRID an Unknown CRS's rows
/// carry) is SRID-carried. `Auto` keeps each row's type:
/// it gives an SRID-carried field whose facts prove one family at one axes
/// set native GeoArrow of that type; one whose facts prove a single family
/// and its Multi family (LineString and MultiLineString, Polygon and
/// MultiPolygon) native GeoArrow of the Multi type when the rows hold no
/// single-family row and ISO WKB otherwise (`GeometryGeoArrowOrWkb`,
/// decided at execution); ISO WKB to any other SRID-carried field; and EWKB
/// to the rest. `GeoArrow` gives native GeoArrow of the proven type,
/// promoting single-family rows to the Multi type, or of the type the
/// export of the whole result finds when families are open or axes are
/// ambiguous. It refuses incompatible closed family groups and every field
/// that is not SRID-carried; runtime observation refuses incompatible rows. `IsoWkb` gives ISO WKB to an SRID-carried field and EWKB
/// to the rest; `Ewkb` gives EWKB.
///
/// # Errors
/// Returns `PerValueCrs`, `CrsMetadata` or `MixedTypes` when the requested
/// encoding cannot preserve the geometry declaration.
pub fn result_geometry_layout(
    geometry: &cugeo_geometry_plan::GeometryType,
    encoding: ResultGeometryEncoding,
) -> Result<ColumnarLayout, ResultEncodingRefusal> {
    use cugeo_geometry_plan::PropertyState;
    let srid_carried = result_geometry_srid(geometry).is_some();
    let per_value_crs = geometry.properties.iter().any(|property| {
        property.id == "spatial:crs" && matches!(property.value, PropertyState::PerValue(_))
    });
    Ok(match encoding {
        ResultGeometryEncoding::Ewkb => ColumnarLayout::GeometrySidecar,
        ResultGeometryEncoding::IsoWkb | ResultGeometryEncoding::Auto if !srid_carried => {
            ColumnarLayout::GeometrySidecar
        }
        ResultGeometryEncoding::IsoWkb => ColumnarLayout::GeometryWkb,
        ResultGeometryEncoding::Auto => match proven_geoarrow_type(geometry) {
            Ok(Some(geometry_type)) if geometry.families.len() > 1 => {
                ColumnarLayout::GeometryGeoArrowOrWkb(geometry_type)
            }
            Ok(Some(geometry_type)) => ColumnarLayout::GeometryGeoArrow(Some(geometry_type)),
            Ok(None) | Err(()) => ColumnarLayout::GeometryWkb,
        },
        ResultGeometryEncoding::GeoArrow if per_value_crs => {
            return Err(ResultEncodingRefusal::PerValueCrs)
        }
        ResultGeometryEncoding::GeoArrow if !srid_carried => {
            return Err(ResultEncodingRefusal::CrsMetadata)
        }
        ResultGeometryEncoding::GeoArrow => ColumnarLayout::GeometryGeoArrow(
            proven_geoarrow_type(geometry).map_err(|()| ResultEncodingRefusal::MixedTypes)?,
        ),
    })
}

/// The first RESULT geometry field of `graph` that `encoding` refuses, by
/// name, with the reason. A scalar result publishes no RESULT field.
pub fn result_encoding_refusal(
    graph: &PlanGraph,
    encoding: ResultGeometryEncoding,
) -> Option<(String, ResultEncodingRefusal)> {
    if graph.result.scalar_type.is_some() {
        return None;
    }
    let wkb = constructor_wkb_fields(graph);
    graph
        .result
        .fields
        .iter()
        .find_map(|field| match &field.value_type.data {
            DataType::Geometry(geometry) | DataType::Geography(geometry) => {
                result_geometry_storage_layout(geometry, encoding, wkb.contains(&field.id))
                    .err()
                    .map(|refusal| (field.name.clone(), refusal))
            }
            _ => None,
        })
}

fn result_geometry_storage_layout(
    geometry: &cugeo_geometry_plan::GeometryType,
    encoding: ResultGeometryEncoding,
    wkb: bool,
) -> Result<ColumnarLayout, ResultEncodingRefusal> {
    let encoding = match (wkb, encoding) {
        (true, ResultGeometryEncoding::Auto) => ResultGeometryEncoding::IsoWkb,
        (true, ResultGeometryEncoding::GeoArrow) => return Err(ResultEncodingRefusal::WkbStorage),
        _ => encoding,
    };
    result_geometry_layout(geometry, encoding)
}

fn constructor_wkb_fields(graph: &PlanGraph) -> BTreeSet<FieldId> {
    #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
    enum Node {
        Field(FieldId),
        Expression(OccurrenceId),
    }
    let mut edges: BTreeMap<Node, Vec<Node>> = BTreeMap::new();
    let mut pending = Vec::new();
    for expression in &graph.expressions {
        let output = Node::Expression(expression.id);
        match &expression.kind {
            BoundExprKind::Call {
                operation: Operation::MakePoint | Operation::MakeEnvelope,
                ..
            } => pending.push(output),
            BoundExprKind::Field { field } => {
                edges.entry(Node::Field(*field)).or_default().push(output)
            }
            BoundExprKind::Call {
                operation: Operation::CaseWhen | Operation::SetSrid,
                arguments,
                ..
            } => {
                for argument in arguments {
                    edges
                        .entry(Node::Expression(*argument))
                        .or_default()
                        .push(output);
                }
            }
            _ => {}
        }
    }
    for relation in &graph.relations {
        for field in &relation.fields {
            if let FieldLineage::Expression { occurrence } = field.lineage {
                edges
                    .entry(Node::Expression(occurrence))
                    .or_default()
                    .push(Node::Field(field.field.id));
            }
        }
    }
    let mut visited = BTreeSet::new();
    let mut fields = BTreeSet::new();
    while let Some(node) = pending.pop() {
        if !visited.insert(node) {
            continue;
        }
        if let Node::Field(field) = node {
            fields.insert(field);
        }
        if let Some(users) = edges.get(&node) {
            pending.extend(users);
        }
    }
    fields
}

impl ContractTarget {
    /// # Errors
    /// Returns `InvalidTarget` for incompatible residency/layout/stream choices
    /// or an invalid count lowering.
    #[allow(clippy::too_many_arguments)]
    pub fn try_new(
        residency: Residency,
        fixed_width_layout: ColumnarLayout,
        text_layout: ColumnarLayout,
        geometry_layout: ColumnarLayout,
        opaque_layout: ColumnarLayout,
        stream: StreamContract,
        synchronization: SynchronizationContract,
        intermediate_resources: ResourceContract,
        result_resources: ResourceContract,
        count_rows_lowering: CountLowering,
        count_valid_lowering: CountLowering,
    ) -> Result<Self, ContractError> {
        if !matches!(
            fixed_width_layout,
            ColumnarLayout::Canonical | ColumnarLayout::FixedWidth
        ) || text_layout != ColumnarLayout::Utf8Text
            || !matches!(
                geometry_layout,
                ColumnarLayout::Canonical | ColumnarLayout::GeometrySidecar
            )
            || opaque_layout != ColumnarLayout::Canonical
        {
            return Err(ContractError::internal(
                ContractErrorCode::InvalidTarget,
                "contract target",
                "value layouts must be canonical/fixed-width, UTF-8 text, canonical/geometry-sidecar, and canonical for fixed-width, text, geometry, and opaque values respectively",
            ));
        }
        if residency == Residency::Host
            && (intermediate_resources.device != DeviceAllocationContract::NoDeviceAllocations
                || result_resources.device != DeviceAllocationContract::NoDeviceAllocations)
        {
            return Err(ContractError::internal(
                ContractErrorCode::InvalidTarget,
                "contract target",
                "host residency cannot require device allocation",
            ));
        }
        if intermediate_resources.output != OutputOwnershipContract::StageLocalUntilStreamCompletion
            || result_resources.output
                != OutputOwnershipContract::CallerRetainsUntilStreamCompletion
        {
            return Err(ContractError::internal(
                ContractErrorCode::InvalidTarget,
                "contract target",
                "intermediate ownership must be stage-local and final ownership must be caller-retained",
            ));
        }
        validate_count_lowering(PhysicalCountKind::CountRows, count_rows_lowering)?;
        validate_count_lowering(PhysicalCountKind::CountValid, count_valid_lowering)?;
        Ok(Self {
            residency,
            fixed_width_layout,
            text_layout,
            geometry_layout,
            opaque_layout,
            stream,
            synchronization,
            intermediate_resources,
            result_resources,
            count_rows_lowering,
            count_valid_lowering,
            result_geometry_encoding: ResultGeometryEncoding::Auto,
        })
    }

    /// This target with RESULT geometry fields published under `encoding`.
    pub const fn with_result_geometry_encoding(self, encoding: ResultGeometryEncoding) -> Self {
        Self {
            result_geometry_encoding: encoding,
            ..self
        }
    }

    pub const fn result_geometry_encoding(self) -> ResultGeometryEncoding {
        self.result_geometry_encoding
    }

    pub const fn residency(self) -> Residency {
        self.residency
    }
    pub const fn fixed_width_layout(self) -> ColumnarLayout {
        self.fixed_width_layout
    }
    pub const fn text_layout(self) -> ColumnarLayout {
        self.text_layout
    }
    pub const fn geometry_layout(self) -> ColumnarLayout {
        self.geometry_layout
    }
    pub const fn opaque_layout(self) -> ColumnarLayout {
        self.opaque_layout
    }
    pub const fn stream(self) -> StreamContract {
        self.stream
    }
    pub const fn synchronization(self) -> SynchronizationContract {
        self.synchronization
    }
    pub const fn intermediate_resources(self) -> ResourceContract {
        self.intermediate_resources
    }
    pub const fn result_resources(self) -> ResourceContract {
        self.result_resources
    }
    pub const fn count_rows_lowering(self) -> CountLowering {
        self.count_rows_lowering
    }
    pub const fn count_valid_lowering(self) -> CountLowering {
        self.count_valid_lowering
    }

    fn layout(self, value_type: &ValueType) -> ColumnarLayout {
        match &value_type.data {
            DataType::Geometry(_) | DataType::Geography(_) => self.geometry_layout,
            DataType::Text { .. } | DataType::Numeric => self.text_layout,
            DataType::Binary => ColumnarLayout::Canonical,
            DataType::Opaque { .. } => self.opaque_layout,
            DataType::Boolean
            | DataType::Int32
            | DataType::Int64
            | DataType::Float64
            | DataType::Decimal { .. }
            | DataType::Timestamp { .. }
            | DataType::Date
            | DataType::Duration { .. } => self.fixed_width_layout,
        }
    }

    fn value(self, value_type: &ValueType) -> ValueContract {
        ValueContract::new(value_type.clone(), self.residency, self.layout(value_type))
    }

    /// A value a RESULT field publishes: a geometry in its selected encoding,
    /// every other value as [`Self::value`] lays it out. An encoding the
    /// field refuses is an `UnsupportedEncoding` error.
    fn result_value(
        self,
        value_type: &ValueType,
        wkb: bool,
    ) -> Result<ValueContract, ContractError> {
        match &value_type.data {
            DataType::Geometry(geometry) | DataType::Geography(geometry)
                if self.geometry_layout == ColumnarLayout::GeometrySidecar =>
            {
                let layout =
                    result_geometry_storage_layout(geometry, self.result_geometry_encoding, wkb)
                        .map_err(|refusal| {
                            ContractError::missing_capability(
                                ContractErrorCode::UnsupportedEncoding,
                                "result geometry",
                                refusal.detail(),
                            )
                        })?;
                Ok(ValueContract::new(
                    value_type.clone(),
                    self.residency,
                    layout,
                ))
            }
            _ => Ok(self.value(value_type)),
        }
    }
}

impl Default for ContractTarget {
    fn default() -> Self {
        Self::try_new(
            Residency::Device,
            ColumnarLayout::FixedWidth,
            ColumnarLayout::Utf8Text,
            ColumnarLayout::GeometrySidecar,
            ColumnarLayout::Canonical,
            StreamContract::CallerProvidedNonBlocking,
            SynchronizationContract::StreamOrdered,
            ResourceContract {
                device: DeviceAllocationContract::ExplicitQueryResource,
                pinned_host: PinnedHostContract::ProcessDeclaredEnvelope,
                failure: AllocationFailureContract::TypedBeforeOvercommit,
                output: OutputOwnershipContract::StageLocalUntilStreamCompletion,
            },
            ResourceContract {
                device: DeviceAllocationContract::ExplicitQueryResource,
                pinned_host: PinnedHostContract::ProcessDeclaredEnvelope,
                failure: AllocationFailureContract::TypedBeforeOvercommit,
                output: OutputOwnershipContract::CallerRetainsUntilStreamCompletion,
            },
            CountLowering::Direct,
            CountLowering::Direct,
        )
        .expect("the built-in physical contract target is valid")
    }
}

/// Stable identity of the canonical item requiring an implementation contract.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(tag = "kind", content = "id", rename_all = "snake_case")]
pub enum RequiredSubject {
    Relation(RelationId),
    Occurrence(OccurrenceId),
    Requirement(RequirementId),
    Result,
}

/// Exact canonical facts retained beside the provider-matchable contract.
///
/// Some canonical facts are deliberately more precise than a provider-neutral
/// capability class: domains carry relation identities, guards carry operand
/// occurrence IDs, and aggregates carry every CountValid argument occurrence.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum CanonicalContractDetail {
    Relation {
        relation_kind: BoundRelationKind,
        shape: Shape,
        fields: Vec<Field>,
        active_geometry: Option<FieldId>,
        row_identity: RowIdentity,
    },
    Expression {
        origin: cugeo_geometry_plan::ExprId,
        expression_kind: BoundExprKind,
        value_type: ValueType,
        domain: EvaluationDomain,
        dependencies: Vec<Dependency>,
    },
    Requirement {
        requirement: Requirement,
    },
    Result {
        root: BoundRoot,
        result: ResultContract,
    },
    TopK {
        limit_relation: RelationId,
        sort_relation: RelationId,
        input: RelationId,
        keys: Vec<BoundSortExpr>,
        limit: u64,
        shape: Shape,
        fields: Vec<Field>,
        active_geometry: Option<FieldId>,
        row_identity: RowIdentity,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct RequiredCapability {
    subject: RequiredSubject,
    source: Option<Source>,
    canonical: CanonicalContractDetail,
    contract: CapabilityContract,
}

impl RequiredCapability {
    pub const fn subject(&self) -> RequiredSubject {
        self.subject
    }
    pub fn source(&self) -> Option<&Source> {
        self.source.as_ref()
    }
    pub fn canonical(&self) -> &CanonicalContractDetail {
        &self.canonical
    }
    pub fn contract(&self) -> &CapabilityContract {
        &self.contract
    }
}

/// Complete deterministic contract inventory for one canonical graph.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct RequiredCapabilitySet {
    target: ContractTarget,
    requirements: Vec<RequiredCapability>,
}

impl RequiredCapabilitySet {
    pub const fn target(&self) -> ContractTarget {
        self.target
    }

    pub fn requirements(&self) -> &[RequiredCapability] {
        &self.requirements
    }

    pub fn get(&self, subject: RequiredSubject) -> Option<&RequiredCapability> {
        self.requirements
            .binary_search_by_key(&subject, RequiredCapability::subject)
            .ok()
            .map(|index| &self.requirements[index])
    }
}

/// Derive from opaque, already-bound canonical authority.  This is the normal
/// entry point for physical planning.
///
/// # Errors
/// Returns `ContractError` for invalid graph/operation contracts, unsupported
/// result encoding, capability derivation failures or compiler inventory limits.
pub fn derive_required_capabilities(
    plan: &CanonicalPlan,
    target: ContractTarget,
    physical_limits: PhysicalLimits,
    capability_limits: CapabilityLimits,
) -> Result<RequiredCapabilitySet, ContractError> {
    validate_authoritative_requirement_profiles(
        plan.requirements(),
        plan.semantic_profile(),
        plan.semantic_profile_digest(),
    )?;
    derive_graph_requirements(plan.graph(), target, physical_limits, capability_limits)
}

/// Validate and derive from a graph DTO.  The result remains descriptive and
/// cannot replace [`CanonicalPlan`] authority.
///
/// # Errors
/// Returns `ContractError` for invalid graph/operation contracts, unsupported
/// result encodings, capability derivation failures or inventory limits.
pub fn derive_graph_requirements(
    graph: &PlanGraph,
    target: ContractTarget,
    physical_limits: PhysicalLimits,
    capability_limits: CapabilityLimits,
) -> Result<RequiredCapabilitySet, ContractError> {
    let index = GraphIndex::validate(graph, physical_limits)?;
    let fused_top_k = fused_top_k_relations(graph, &index)?;
    let total = index
        .relations
        .len()
        .checked_sub(fused_top_k.len())
        .ok_or_else(|| {
            ContractError::internal(
                ContractErrorCode::InvalidCapabilityContract,
                "contract inventory",
                "record count underflow",
            )
        })?
        .checked_add(index.expressions.len())
        .and_then(|count| count.checked_add(index.requirements.len()))
        .and_then(|count| count.checked_add(1))
        .ok_or_else(|| ContractError::limit("contract inventory", "record count overflow"))?;
    if total > physical_limits.assignments() || total > capability_limits.capabilities_per_offer() {
        return Err(ContractError::limit(
            "contract inventory",
            "required capability count exceeds planning limits",
        ));
    }

    let mut required = Vec::with_capacity(total);
    for relation in index.relations.values() {
        if fused_top_k.values().any(|sort| sort.id == relation.id) {
            continue;
        }
        if let Some(sort) = fused_top_k.get(&relation.id) {
            required.push(top_k_requirement(
                relation,
                sort,
                &index,
                target,
                capability_limits,
            )?);
        } else {
            required.push(relation_requirement(
                relation,
                &index,
                target,
                capability_limits,
            )?);
        }
    }
    for expression in index.expressions.values() {
        required.push(expression_requirement(
            expression,
            &index,
            target,
            capability_limits,
        )?);
    }
    for requirement in index.requirements.values() {
        required.push(requirement_requirement(
            requirement,
            &index,
            target,
            capability_limits,
        )?);
    }
    required.push(result_requirement(
        graph,
        &index,
        target,
        capability_limits,
    )?);
    required.sort_by_key(RequiredCapability::subject);

    let text_bytes = json_text_bytes(&required)?;
    if text_bytes > physical_limits.string_bytes() || text_bytes > capability_limits.string_bytes()
    {
        return Err(ContractError::limit(
            "contract inventory",
            "total canonical/capability text exceeds planning limits",
        ));
    }
    Ok(RequiredCapabilitySet {
        target,
        requirements: required,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ContractErrorCode {
    InvalidTarget,
    LimitExceeded,
    DuplicateId,
    DanglingReference,
    Cycle,
    InvalidDomain,
    InvalidRowIdentity,
    InvalidAggregate,
    InvalidRequirement,
    InvalidResult,
    TypeMismatch,
    InvalidCapabilityContract,
    Serialization,
    /// A canonical operator (or operand type) with no physical
    /// implementation yet: a missing implementation, not invalid meaning.
    UnsupportedOperator,
    /// A RESULT geometry field the asked encoding refuses
    /// ([`ResultEncodingRefusal`]).
    UnsupportedEncoding,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ContractError {
    kind: PlanningFailureKind,
    code: ContractErrorCode,
    subject: String,
    detail: String,
}

impl ContractError {
    fn internal(
        code: ContractErrorCode,
        subject: impl Into<String>,
        detail: impl Into<String>,
    ) -> Self {
        Self {
            kind: PlanningFailureKind::Internal,
            code,
            subject: subject.into(),
            detail: detail.into(),
        }
    }

    fn missing_capability(
        code: ContractErrorCode,
        subject: impl Into<String>,
        detail: impl Into<String>,
    ) -> Self {
        Self {
            kind: PlanningFailureKind::MissingCapability,
            ..Self::internal(code, subject, detail)
        }
    }

    fn limit(subject: impl Into<String>, detail: impl Into<String>) -> Self {
        Self {
            kind: PlanningFailureKind::ResourceLimit,
            ..Self::internal(ContractErrorCode::LimitExceeded, subject, detail)
        }
    }

    fn duplicate(subject: &str, id: impl fmt::Display) -> Self {
        Self::internal(
            ContractErrorCode::DuplicateId,
            format!("{subject}:{id}"),
            "canonical id occurs more than once",
        )
    }

    fn dangling(subject: &str, id: impl fmt::Display) -> Self {
        Self::internal(
            ContractErrorCode::DanglingReference,
            format!("{subject}:{id}"),
            "canonical reference does not resolve",
        )
    }

    fn capability(error: CapabilityError) -> Self {
        let code = match error.kind() {
            PlanningFailureKind::ResourceLimit => ContractErrorCode::LimitExceeded,
            PlanningFailureKind::MissingCapability => ContractErrorCode::UnsupportedOperator,
            PlanningFailureKind::Internal => ContractErrorCode::InvalidCapabilityContract,
        };
        Self {
            kind: error.kind(),
            code,
            subject: error.subject().into(),
            detail: error.detail().into(),
        }
    }

    pub const fn kind(&self) -> PlanningFailureKind {
        self.kind
    }

    pub const fn code(&self) -> ContractErrorCode {
        self.code
    }
    pub fn subject(&self) -> &str {
        &self.subject
    }
    pub fn detail(&self) -> &str {
        &self.detail
    }
}

impl fmt::Display for ContractError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{:?} for {}: {}",
            self.code, self.subject, self.detail
        )
    }
}

impl std::error::Error for ContractError {}

#[cfg(test)]
mod tests;
