// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Engine-neutral spatial decisions for embeddings that own relational execution.
//! Uses the same lineage/family/driver analysis as stage selection; never emits
//! cuDF stage descriptors or claims the surrounding relational operators.
//!
//! The fragment runtime is what an embedding executes for a compiled fragment
//! (`crate::fragment`): an inner ST_Within (bound as the converse
//! ST_Contains) or ST_Intersects join of a declared Point input against a
//! declared Polygon input, and
//! a row-preserving scalar call from [`SCALAR_FRAGMENT_OPERATIONS`] over
//! Point or Polygon arguments. Each decision here refuses with
//! [`NotExecutable`] what that runtime lacks, and [`fragment_extent`] bounds
//! every declared field and projection list.
use super::analysis::{Analysis, Verdict};
use super::joins::JoinStatus;
use super::NotExecutable;
use super::{GeometryHints, JoinSides, ObservedFamilies, UniqueKeys};
use cugeo_geometry_plan::{
    catalog::Operation, BoundExprKind, CanonicalPlan, DataType, Family, JoinKind, OccurrenceId,
    RelationId, ValueType,
};
use std::fmt;

/// Validate one scalar spatial call with the same capability rules used by
/// native stage selection, without claiming its surrounding relational work.
/// The canonical binder remains the authority for typing and evaluation
/// domains (including CASE demand). The embedding owns delivery and must
/// implement the call only over its demanded rows.
fn select_scalar_spatial_call(
    plan: &CanonicalPlan,
    occurrence: OccurrenceId,
    relation: RelationId,
) -> Result<Operation, NotExecutable> {
    let hints = GeometryHints::new();
    let observed = ObservedFamilies::new();
    let keys = UniqueKeys::new();
    let analysis = Analysis::new(plan, &hints, &observed, &keys, JoinSides::Declared);
    let (operation, _) = analysis
        .call(occurrence)
        .ok_or_else(|| NotExecutable::new("CALL", "the occurrence is not a call"))?;
    if !operation.is_spatial() {
        return Err(NotExecutable::new(
            operation.id(),
            "the requested occurrence is not spatial",
        ));
    }
    if let Some((subject, reason)) = &analysis.family_conflict {
        return Err(NotExecutable::new(subject, reason));
    }
    analysis
        .check_call(occurrence, Some(relation))
        .map_err(|Verdict::NotExecutable(subject, reason)| NotExecutable::new(subject, reason))?;
    Ok(operation)
}

/// Point/region driver and its evaluation domain. Residuals remain ordered and
/// must be applied before an embedding decides whether an outer row matched.
#[derive(Clone, Debug)]
pub struct PointRegionJoinDecision {
    pub kind: JoinKind,
    pub operation: Operation,
    pub residuals: Vec<OccurrenceId>,
    pub point_operand: usize,
    pub point_left: bool,
    pub point_read: RelationId,
    pub region_read: RelationId,
    pub point_input: RelationId,
    pub region_input: RelationId,
}

/// Select a declared Point/region join independently of the stage ABI. Runtime
/// decoding must reject geometry contradicting the declarations. An observed
/// family route, radius-bearing route, or another join strategy is a capability
/// gap here, rather than permission to reinterpret its semantics.
///
/// # Errors
/// Returns `NotExecutable` with a subject and reason when the selected node
/// is absent, has an incompatible shape/meaning or exceeds fragment capabilities.
pub fn select_point_region_join(
    plan: &CanonicalPlan,
    relation: RelationId,
) -> Result<PointRegionJoinDecision, NotExecutable> {
    let hints = GeometryHints::new();
    let observed = ObservedFamilies::new();
    let keys = UniqueKeys::new();
    let analysis = Analysis::new(plan, &hints, &observed, &keys, JoinSides::Declared);
    if let Some((subject, reason)) = &analysis.family_conflict {
        return Err(NotExecutable::new(subject, reason));
    }
    match analysis.joins.get(&relation) {
        Some(JoinStatus::Spatial(roles)) if roles.radius.is_none() => Ok(PointRegionJoinDecision {
            kind: roles.kind,
            operation: roles.operation,
            residuals: roles.residuals.clone(),
            point_operand: roles.point_operand,
            point_left: roles.point_left,
            point_read: roles.point_read,
            region_read: roles.region_read,
            point_input: roles.point_input,
            region_input: roles.region_input,
        }),
        Some(JoinStatus::NotExecutable(subject, reason)) => {
            Err(NotExecutable::new(subject, reason))
        }
        Some(_) => Err(NotExecutable::new(
            "JOIN",
            "no declared Point/region topology driver capability",
        )),
        None => Err(NotExecutable::new(
            "JOIN",
            "the relation has no spatial join decision",
        )),
    }
}

/// Most fields one fragment input declares, and most projections one join
/// fragment emits.
pub const FRAGMENT_EXTENT_LIMIT: usize = 4096;

/// A declared list longer than [`FRAGMENT_EXTENT_LIMIT`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExtentExceeded {
    /// The bounded list, such as `input0 fields`.
    pub subject: String,
    pub count: usize,
    pub limit: usize,
}

impl fmt::Display for ExtentExceeded {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} entries exceed the fragment limit of {}",
            self.count, self.limit
        )
    }
}

/// Bound one declared field or projection list of a fragment request.
///
/// # Errors
/// Returns `ExtentExceeded` when `count` exceeds `FRAGMENT_EXTENT_LIMIT`.
pub fn fragment_extent(subject: impl Into<String>, count: usize) -> Result<(), ExtentExceeded> {
    if count > FRAGMENT_EXTENT_LIMIT {
        return Err(ExtentExceeded {
            subject: subject.into(),
            count,
            limit: FRAGMENT_EXTENT_LIMIT,
        });
    }
    Ok(())
}

/// Topology evidence an embedding declares for a geometry field, the SDK's
/// assurance tags: `Valid` and `Invalid` are the embedding's claims, never
/// inferred from WKB; `Missing` declares none. No fragment operation requires
/// `Valid`: the SDK answers unchecked and invalid geometry by its validity
/// contract.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Assurance {
    #[default]
    Missing,
    Valid,
    Invalid,
}

/// The value kinds the fragment runtime carries in a column.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FieldKind {
    Boolean,
    Int32,
    Int64,
    Float64,
    Text,
    Binary,
    /// WKB, planar XY, SRID 0.
    Geometry,
}

impl FieldKind {
    /// The canonical type of a column of this kind; a geometry column takes
    /// its declared family set.
    pub fn value_type(
        self,
        nullable: bool,
        families: impl IntoIterator<Item = Family>,
    ) -> ValueType {
        match self {
            Self::Boolean => ValueType::boolean(nullable),
            Self::Int32 => ValueType::int32(nullable),
            Self::Int64 => ValueType::int64(nullable),
            Self::Float64 => ValueType::float64(nullable),
            Self::Text => ValueType::text(nullable),
            Self::Binary => ValueType::binary(nullable),
            Self::Geometry => ValueType::geometry(families, nullable),
        }
    }

    /// The kind and optional single geometry family of an evaluated operand or
    /// emitted scalar result; `None` outside that type contract. Carried columns
    /// are not classified here.
    fn of(value: &ValueType) -> Option<(Self, Option<Family>)> {
        Some(match &value.data {
            DataType::Boolean => (Self::Boolean, None),
            DataType::Int32 => (Self::Int32, None),
            DataType::Int64 => (Self::Int64, None),
            DataType::Float64 => (Self::Float64, None),
            DataType::Text { .. } => (Self::Text, None),
            DataType::Binary => (Self::Binary, None),
            DataType::Geometry(geometry) => {
                let mut families = geometry.families.iter();
                let family = *families.next()?;
                if families.next().is_some() {
                    return None;
                }
                (Self::Geometry, Some(family))
            }
            _ => return None,
        })
    }
}

/// The single family of a geometry operand the fragment runtime decodes:
/// Point or Polygon.
fn operand_family(value: &ValueType) -> Option<Family> {
    match FieldKind::of(value)? {
        (FieldKind::Geometry, Some(family @ (Family::Point | Family::Polygon))) => Some(family),
        _ => None,
    }
}

fn operand_types(plan: &CanonicalPlan, call: OccurrenceId) -> Vec<&ValueType> {
    let expressions = &plan.graph().expressions;
    let find = |id: OccurrenceId| expressions.iter().find(|e| e.id == id);
    match find(call).map(|e| &e.kind) {
        Some(BoundExprKind::Call { arguments, .. }) => arguments
            .iter()
            .filter_map(|argument| find(*argument).map(|e| &e.value_type))
            .collect(),
        _ => Vec::new(),
    }
}

/// The join the fragment runtime executes for a selected relation:
/// `operation(point, polygon)` with the Point operand at `point_operand`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JoinFragmentDecision {
    pub operation: Operation,
    /// The join input (0 left, 1 right) whose geometry is the Point operand.
    pub point_input: usize,
    /// The predicate argument position of the Point operand.
    pub point_operand: usize,
}

/// Decide whether the fragment runtime executes join `relation` of `plan`.
/// `projections` is the number of emitted columns. The runtime evaluates
/// ST_Within(point, polygon), which the plan holds as ST_Contains(polygon,
/// point), or ST_Intersects(point, polygon), over inner pairs with no
/// residual, probing a declared Point left input against a declared Polygon
/// right input, and emits at least one column. The decision states the
/// operation with the Point operand first.
///
/// # Errors
/// Returns `NotExecutable` with a subject and reason when the selected node
/// is absent, has an incompatible shape/meaning or exceeds fragment capabilities.
pub fn select_join_fragment(
    plan: &CanonicalPlan,
    relation: RelationId,
    projections: usize,
) -> Result<JoinFragmentDecision, NotExecutable> {
    let decision = select_point_region_join(plan, relation)?;
    let subject = decision.operation.id();
    if decision.kind != JoinKind::Inner {
        return Err(NotExecutable::new(
            "JOIN",
            format!(
                "the fragment runtime emits inner pairs, not {:?}",
                decision.kind
            ),
        ));
    }
    if !decision.residuals.is_empty() {
        return Err(NotExecutable::new(
            "JOIN",
            "the fragment runtime applies no residual predicate",
        ));
    }
    // The plan holds ST_Within(point, polygon) as ST_Contains(polygon, point).
    let (operation, expected) = match (decision.operation, decision.point_operand) {
        (Operation::Contains, 1) => (Operation::Within, [Family::Polygon, Family::Point]),
        (Operation::Intersects, 0) => (Operation::Intersects, [Family::Point, Family::Polygon]),
        _ => {
            return Err(NotExecutable::new(
                subject,
                "the fragment runtime evaluates ST_Within(point, polygon) and ST_Intersects(point, polygon) only",
            ))
        }
    };
    if !decision.point_left {
        return Err(NotExecutable::new(
            subject,
            "the fragment runtime takes the Point input first",
        ));
    }
    let condition = plan.graph().relations.iter().find_map(|r| match r.kind {
        cugeo_geometry_plan::BoundRelationKind::Join { condition, .. } if r.id == relation => {
            Some(condition)
        }
        _ => None,
    });
    let families: Vec<_> = condition
        .map(|condition| operand_types(plan, condition))
        .unwrap_or_default()
        .into_iter()
        .map(operand_family)
        .collect();
    if families != expected.map(Some) {
        return Err(NotExecutable::new(
            subject,
            "the fragment runtime decodes a declared Point operand and a declared Polygon operand",
        ));
    }
    if projections == 0 {
        return Err(NotExecutable::new(
            "PROJECT",
            "the fragment runtime emits at least one column",
        ));
    }
    Ok(JoinFragmentDecision {
        operation,
        point_input: 0,
        point_operand: 0,
    })
}

/// The scalar operations the fragment runtime evaluates.
pub const SCALAR_FRAGMENT_OPERATIONS: [Operation; 6] = [
    Operation::Area,
    Operation::Centroid,
    Operation::Distance,
    Operation::XMin,
    Operation::NPoints,
    Operation::DWithin,
];

/// The scalar call the fragment runtime evaluates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScalarFragmentDecision {
    pub operation: Operation,
    pub families: [Option<Family>; 2],
    pub result_kind: FieldKind,
    pub result_family: Option<Family>,
}

/// Decide whether the fragment runtime evaluates call `occurrence`, projected
/// by `relation` of `plan`, alone or under a CASE that yields NULL where a
/// guard is not TRUE.
///
/// # Errors
/// Returns `NotExecutable` with a subject and reason when the selected node
/// is absent, has an incompatible shape/meaning or exceeds fragment capabilities.
pub fn select_scalar_fragment(
    plan: &CanonicalPlan,
    occurrence: OccurrenceId,
    relation: RelationId,
) -> Result<ScalarFragmentDecision, NotExecutable> {
    let operation = select_scalar_spatial_call(plan, occurrence, relation)?;
    let subject = operation.id();
    if !SCALAR_FRAGMENT_OPERATIONS.contains(&operation) {
        return Err(NotExecutable::new(
            subject,
            "the fragment runtime has no scalar implementation",
        ));
    }
    let types = operand_types(plan, occurrence);
    let geometry: Vec<_> = types
        .iter()
        .filter(|value| matches!(value.data, DataType::Geometry(_)))
        .collect();
    let mut families = [None; 2];
    for (slot, value) in geometry.iter().enumerate() {
        let family = operand_family(value).filter(|_| slot < 2).ok_or_else(|| {
            NotExecutable::new(
                subject,
                "the fragment runtime decodes declared Point or Polygon arguments",
            )
        })?;
        families[slot] = Some(family);
    }
    let result = plan
        .graph()
        .expressions
        .iter()
        .find(|e| e.id == occurrence)
        .and_then(|e| FieldKind::of(&e.value_type))
        .ok_or_else(|| {
            NotExecutable::new(
                subject,
                "the fragment runtime carries no column of this type",
            )
        })?;
    Ok(ScalarFragmentDecision {
        operation,
        families,
        result_kind: result.0,
        result_family: result.1,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{EngineBuilder, EngineJoin};
    use cugeo_geometry_plan::*;
    /// `operation(side0 shape, side1 shape)` joining the two sides.
    fn plan(families: [Family; 2], operation: Operation) -> CanonicalPlan {
        let schema = SchemaSnapshot {
            inputs: families
                .iter()
                .enumerate()
                .map(|(side, family)| InputSchema {
                    name: format!("side{side}"),
                    fields: vec![Field {
                        id: FieldId(97),
                        name: "shape".into(),
                        value_type: ValueType::geometry([*family], true),
                    }],
                    shape: Shape::Relation,
                    row_domain: format!("rows{side}"),
                    active_geometry: Some(FieldId(97)),
                    host: None,
                })
                .collect(),
            ..Default::default()
        };
        let environment = SemanticEnvironment::default();
        let limits = CompilerLimits::default();
        let mut builder = EngineBuilder::new(&schema, &environment, &limits);
        let left = builder.read("side0").unwrap();
        let right = builder.read("side1").unwrap();
        let a = builder
            .field(&builder.source_field(&left, FieldId(97)).unwrap())
            .unwrap();
        let b = builder
            .field(&builder.source_field(&right, FieldId(97)).unwrap())
            .unwrap();
        let condition = builder.call(operation, &[&a, &b]).unwrap();
        let root = builder
            .join(&left, &right, EngineJoin::Inner, &condition)
            .unwrap();
        match builder.bind(&root).unwrap() {
            BindingOutcome::Bound { plan, .. } => plan,
            other => panic!("{other:?}"),
        }
    }
    fn root(plan: &CanonicalPlan) -> RelationId {
        let BoundRoot::Relation { relation } = plan.graph().root else {
            panic!()
        };
        relation
    }
    #[test]
    fn typed_fields_decide_roles_and_preserve_operand_order() {
        // Within(point, polygon) binds as Contains(polygon, point).
        for (operation, point_operand) in [(Operation::Within, 1), (Operation::Contains, 0)] {
            let plan = plan([Family::Point, Family::Polygon], operation);
            let decision = select_point_region_join(&plan, root(&plan)).unwrap();
            assert_eq!(decision.operation, Operation::Contains);
            assert!(decision.point_left);
            assert_eq!(decision.point_operand, point_operand);
            assert!(decision.residuals.is_empty());
            assert_ne!(decision.point_read, decision.region_read);
        }
    }
    #[test]
    fn direction_does_not_override_two_declared_point_inputs() {
        let plan = plan([Family::Point, Family::Point], Operation::Within);
        let refusal = select_point_region_join(&plan, root(&plan)).unwrap_err();
        assert!(!refusal.subject.is_empty() && !refusal.reason.is_empty());
    }
    #[test]
    fn join_fragment_takes_within_and_intersects_point_first() {
        for operation in [Operation::Within, Operation::Intersects] {
            let point_first = plan([Family::Point, Family::Polygon], operation);
            assert_eq!(
                select_join_fragment(&point_first, root(&point_first), 1),
                Ok(JoinFragmentDecision {
                    operation,
                    point_input: 0,
                    point_operand: 0
                })
            );
        }
        for (families, operation, subject) in [
            (
                [Family::Point, Family::Polygon],
                Operation::Contains,
                "spatial:contains",
            ),
            (
                [Family::Polygon, Family::Point],
                Operation::Intersects,
                "spatial:intersects",
            ),
        ] {
            let refused = plan(families, operation);
            assert_eq!(
                select_join_fragment(&refused, root(&refused), 1)
                    .unwrap_err()
                    .subject,
                subject
            );
        }
        let within = plan([Family::Point, Family::Polygon], Operation::Within);
        assert!(select_join_fragment(&within, root(&within), 0).is_err());
        let multi = plan([Family::Point, Family::MultiPolygon], Operation::Within);
        assert!(select_join_fragment(&multi, root(&multi), 1).is_err());
    }
    #[test]
    fn fragment_extent_bounds_declared_lists() {
        assert_eq!(fragment_extent("fields", FRAGMENT_EXTENT_LIMIT), Ok(()));
        assert_eq!(
            fragment_extent("fields", FRAGMENT_EXTENT_LIMIT + 1),
            Err(ExtentExceeded {
                subject: "fields".into(),
                count: FRAGMENT_EXTENT_LIMIT + 1,
                limit: FRAGMENT_EXTENT_LIMIT
            })
        );
    }
}
