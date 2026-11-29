// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::{
    catalog::Operation,
    dto::*,
    evidence::{Dependency, Subject},
};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", deny_unknown_fields)]
pub enum EvaluationDomain {
    Scalar,
    Rows {
        relation: RelationId,
    },
    JoinPairs {
        join: RelationId,
        left: RelationId,
        right: RelationId,
    },
    Pair {
        left: Option<RelationId>,
        right: Option<RelationId>,
        policy: PairPolicy,
    },
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", deny_unknown_fields)]
pub enum Guard {
    Always,
    OperandsNonNull { operands: Vec<OccurrenceId> },
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum RequirementKind {
    CompatibleCrs,
    Interpretation { property: String },
    ProfileEvaluation,
    EqualLength,
    LengthOne { side: Side },
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ErrorPhase {
    DescriptorBinding,
    OperationBody,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Requirement {
    pub id: RequirementId,
    pub kind: RequirementKind,
    pub subject: Subject,
    pub occurrence: Option<OccurrenceId>,
    pub domain: EvaluationDomain,
    pub guard: Guard,
    pub dependencies: Vec<Dependency>,
    pub profile: String,
    pub profile_digest: crate::ContentDigest,
    pub error_phase: ErrorPhase,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", deny_unknown_fields)]
pub enum BoundExprKind {
    Field {
        field: FieldId,
    },
    Literal {
        value: Literal,
    },
    Parameter {
        name: String,
    },
    Call {
        operation: Operation,
        overload: String,
        arguments: Vec<OccurrenceId>,
        #[serde(default, skip_serializing_if = "CallVariant::is_catalog")]
        variant: CallVariant,
    },
}
/// A call's meaning where the references of the semantic profiles differ.
/// The binder sets it from the plan's profile
/// ([`crate::catalog::Profile::variant`]); later layers read the variant,
/// never the profile. The default is the catalog contract; a default variant
/// is not serialized, so it enters no plan digest.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CallVariant {
    #[serde(default, skip_serializing_if = "RingClosure::is_counted")]
    pub ring_closure: RingClosure,
    #[serde(default, skip_serializing_if = "EmptyResult::is_empty")]
    pub empty_result: EmptyResult,
}
impl CallVariant {
    pub fn is_catalog(&self) -> bool {
        *self == Self::default()
    }
    /// The result type of a call of this variant whose catalog result type
    /// is `catalog`: nullable where an EMPTY operand yields NULL.
    pub fn result_type(self, catalog: ValueType) -> ValueType {
        ValueType {
            nullable: catalog.nullable || self.empty_result == EmptyResult::Null,
            ..catalog
        }
    }
}
/// What `spatial:centroid` returns for an EMPTY operand.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum EmptyResult {
    /// POINT EMPTY.
    #[default]
    Empty,
    /// NULL (Presto `ST_Centroid`), so the result is nullable whatever the
    /// operand's nullability.
    Null,
}
impl EmptyResult {
    pub fn is_empty(&self) -> bool {
        *self == Self::Empty
    }
}
/// Whether `spatial:npoints` counts each ring's closing point.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RingClosure {
    /// Counts every stored vertex, including ring closures.
    #[default]
    Counted,
    /// Each ring of a Polygon contributes its vertices less its closing
    /// point (Presto `ST_NumPoints`); other families count every vertex.
    Omitted,
}
impl RingClosure {
    pub fn is_counted(&self) -> bool {
        *self == Self::Counted
    }
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BoundExpression {
    pub id: OccurrenceId,
    pub origin: ExprId,
    pub kind: BoundExprKind,
    pub value_type: ValueType,
    pub domain: EvaluationDomain,
    pub dependencies: Vec<Dependency>,
    pub inference: String,
    pub presentation: Presentation,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", deny_unknown_fields)]
pub enum FieldLineage {
    Input {
        input: String,
        field: FieldId,
    },
    Expression {
        occurrence: OccurrenceId,
    },
    Count {
        relation: RelationId,
        argument: Option<OccurrenceId>,
    },
    Average {
        relation: RelationId,
        argument: OccurrenceId,
    },
    CollectGeometry {
        relation: RelationId,
        argument: OccurrenceId,
    },
    UnionGeometry {
        relation: RelationId,
        argument: OccurrenceId,
    },
    Sum {
        relation: RelationId,
        argument: OccurrenceId,
    },
    Min {
        relation: RelationId,
        argument: OccurrenceId,
    },
    Max {
        relation: RelationId,
        argument: OccurrenceId,
    },
    /// A window function's value over its partition of `relation` (the
    /// Window's input).
    Window {
        relation: RelationId,
        arguments: Vec<OccurrenceId>,
    },
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BoundField {
    pub field: Field,
    pub lineage: FieldLineage,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", deny_unknown_fields)]
pub enum RowIdentity {
    Unit {
        occurrence: RelationId,
    },
    Source {
        input: String,
        domain: String,
        occurrence: RelationId,
    },
    Preserve {
        input: RelationId,
    },
    Join {
        left: RelationId,
        right: RelationId,
        null_extended: bool,
    },
    Group {
        input: RelationId,
        keys: Vec<OccurrenceId>,
    },
    Scalarize {
        input: RelationId,
    },
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BoundAggregate {
    pub output: FieldId,
    pub argument: Option<OccurrenceId>,
    pub function: BoundAggregateFunction,
    /// `DISTINCT`: each distinct non-NULL argument value contributes once.
    /// Normalize rewrites it into a grouping below the aggregate where that is
    /// exact; a plan that keeps it needs an implementation that declares it.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub distinct: bool,
    /// `FILTER (WHERE condition)`: only input rows where the Boolean
    /// condition is TRUE contribute. Normalize folds it into the argument.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub filter: Option<OccurrenceId>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum BoundAggregateFunction {
    Count,
    Average,
    CollectGeometry,
    UnionGeometry,
    Sum,
    Min,
    Max,
}
/// A bound window function; `arguments` follow [`WindowFunction::arguments`]
/// (value, then Lag/Lead default; Ntile buckets; an aggregate's argument).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BoundWindowFunction {
    pub output: FieldId,
    pub kind: BoundWindowKind,
    pub arguments: Vec<OccurrenceId>,
    pub frame: WindowFrame,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", deny_unknown_fields)]
pub enum BoundWindowKind {
    RowNumber,
    Rank,
    DenseRank,
    PercentRank,
    CumeDist,
    Ntile,
    Lag {
        offset: u64,
    },
    Lead {
        offset: u64,
    },
    FirstValue,
    LastValue,
    /// COUNT with no argument counts the frame's rows.
    Aggregate {
        function: BoundAggregateFunction,
    },
}
impl BoundWindowKind {
    /// Whether the value depends on the frame (PostgreSQL ignores the frame
    /// of ranking and offset functions).
    pub const fn reads_frame(self) -> bool {
        matches!(
            self,
            Self::FirstValue | Self::LastValue | Self::Aggregate { .. }
        )
    }
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", deny_unknown_fields)]
pub enum BoundRelationKind {
    Unit,
    Read {
        input: String,
        host: Option<HostBoundary>,
    },
    Project {
        input: RelationId,
        expressions: Vec<OccurrenceId>,
    },
    Filter {
        input: RelationId,
        condition: OccurrenceId,
    },
    Join {
        left: RelationId,
        right: RelationId,
        join: JoinKind,
        condition: OccurrenceId,
    },
    /// Exact planar per-left KNN pair selection. The two occurrences retain
    /// query/target orientation. Equal-distance boundary selection is not SQL
    /// observable unless projected target identity makes it observable.
    KnnJoin {
        left: RelationId,
        right: RelationId,
        query: OccurrenceId,
        target: OccurrenceId,
        selection: KnnSelection,
        distance: KnnDistanceMode,
        absent: KnnAbsent,
    },
    Aggregate {
        input: RelationId,
        keys: Vec<OccurrenceId>,
        aggregates: Vec<BoundAggregate>,
    },
    Sort {
        input: RelationId,
        keys: Vec<BoundSortExpr>,
    },
    /// The input's fields followed by one field per function.
    Window {
        input: RelationId,
        partition: Vec<OccurrenceId>,
        order: Vec<BoundSortExpr>,
        functions: Vec<BoundWindowFunction>,
    },
    Limit {
        input: RelationId,
        count: u64,
    },
    /// SQL scalar-subquery cardinality: zero rows become one NULL row, one row
    /// preserves its value, and multiple rows raise a cardinality error.
    Scalarize {
        input: RelationId,
    },
}
impl BoundRelationKind {
    /// The relations this one reads, in operand order.
    pub fn inputs(&self) -> Vec<RelationId> {
        match self {
            Self::Unit | Self::Read { .. } => vec![],
            Self::Join { left, right, .. } | Self::KnnJoin { left, right, .. } => {
                vec![*left, *right]
            }
            Self::Project { input, .. }
            | Self::Filter { input, .. }
            | Self::Aggregate { input, .. }
            | Self::Sort { input, .. }
            | Self::Window { input, .. }
            | Self::Limit { input, .. }
            | Self::Scalarize { input } => vec![*input],
        }
    }
    /// Every occurrence this relation evaluates directly (not their
    /// arguments).
    pub fn occurrences(&self) -> Vec<OccurrenceId> {
        match self {
            Self::Unit | Self::Read { .. } | Self::Limit { .. } | Self::Scalarize { .. } => vec![],
            Self::Project { expressions, .. } => expressions.clone(),
            Self::Filter { condition, .. } | Self::Join { condition, .. } => vec![*condition],
            Self::KnnJoin { query, target, .. } => vec![*query, *target],
            Self::Aggregate {
                keys, aggregates, ..
            } => keys
                .iter()
                .copied()
                .chain(
                    aggregates
                        .iter()
                        .flat_map(|a| a.argument.into_iter().chain(a.filter)),
                )
                .collect(),
            Self::Sort { keys, .. } => keys.iter().map(|key| key.expression).collect(),
            Self::Window {
                partition,
                order,
                functions,
                ..
            } => partition
                .iter()
                .copied()
                .chain(order.iter().map(|key| key.expression))
                .chain(functions.iter().flat_map(|f| f.arguments.iter().copied()))
                .collect(),
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BoundSortExpr {
    pub expression: OccurrenceId,
    pub direction: SortDirection,
    pub nulls: NullPlacement,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BoundRelation {
    pub id: RelationId,
    pub kind: BoundRelationKind,
    /// Validated planning-literal boundary, retained in complete graph identity.
    pub literal_boundary: bool,
    pub fields: Vec<BoundField>,
    pub shape: Shape,
    pub active_geometry: Option<FieldId>,
    pub row_identity: RowIdentity,
    pub presentation: Presentation,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", deny_unknown_fields)]
pub enum BoundRoot {
    Relation {
        relation: RelationId,
    },
    Evaluate {
        expression: OccurrenceId,
        domain: EvaluationDomain,
        nulls: NullConversion,
    },
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResultContract {
    pub shape: Shape,
    pub fields: Vec<Field>,
    pub scalar_type: Option<ValueType>,
    pub multiplicity: String,
    pub order: String,
    pub restoration: Option<String>,
}
/// An untrusted serialized graph, useful for explain and interchange. Possession
/// of this DTO does not prove verification; consumers execute only CanonicalPlan.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlanGraph {
    pub relations: Vec<BoundRelation>,
    pub expressions: Vec<BoundExpression>,
    pub requirements: Vec<Requirement>,
    pub root: BoundRoot,
    pub result: ResultContract,
    pub pairing: Option<PairingRelation>,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CachedPlan {
    pub schema_digest: crate::ContentDigest,
    pub catalog_digest: crate::ContentDigest,
    pub profile: String,
    pub profile_digest: crate::ContentDigest,
    pub declaration_fingerprint: String,
    pub normalized: NormalizedPlan,
    pub graph: PlanGraph,
}
/// Opaque proof that binding and verification succeeded under these declarations.
/// This type intentionally implements neither Deserialize nor public constructors.
/// Serializes as CachedPlan; serialized data carries no verification authority.
#[derive(Clone, Debug, Serialize)]
#[serde(transparent)]
pub struct CanonicalPlan {
    pub(crate) wire: CachedPlan,
    #[serde(skip)]
    pub(crate) declarations: crate::semantic::SemanticDeclarations,
}
impl CanonicalPlan {
    pub fn graph(&self) -> &PlanGraph {
        &self.wire.graph
    }
    pub fn requirements(&self) -> &[Requirement] {
        &self.wire.graph.requirements
    }
    pub fn to_wire(&self) -> CachedPlan {
        self.wire.clone()
    }
    pub fn explain(&self) -> String {
        serde_json::to_string_pretty(&self.wire.graph).expect("finite DTO")
    }
    pub fn semantically_equivalent(&self, other: &Self) -> bool {
        self.semantic_view() == other.semantic_view()
    }
    /// SHA-256 of the canonical semantic view without global catalog/profile
    /// content identities. Graph structure, used property definitions and
    /// parameters remain significant across catalog identities. Planning-literal
    /// boundaries are excluded; graph equality and cache validation retain them.
    pub fn plan_fingerprint(&self) -> String {
        self.fingerprint_of(self.semantic_view())
    }
    /// [`Self::plan_fingerprint`] as if the plan had been bound under the
    /// semantic profile id `profile`. Snapshots written under an earlier
    /// pinned reference compare with it, so a change of the reference alone
    /// does not read as a reshaped plan.
    pub fn plan_fingerprint_under_profile(&self, profile: &str) -> String {
        fn rebind(value: &mut serde_json::Value, from: &str, to: &str) {
            match value {
                serde_json::Value::String(text) if text == from => *text = to.into(),
                serde_json::Value::Array(items) => {
                    items.iter_mut().for_each(|item| rebind(item, from, to))
                }
                serde_json::Value::Object(map) => {
                    map.values_mut().for_each(|item| rebind(item, from, to))
                }
                _ => {}
            }
        }
        let mut view = self.semantic_view();
        rebind(&mut view, &self.wire.profile, profile);
        self.fingerprint_of(view)
    }
    fn semantic_view(&self) -> serde_json::Value {
        crate::semantic::semantic_view(&self.wire, &self.declarations)
    }
    fn fingerprint_of(&self, mut view: serde_json::Value) -> String {
        if let Some(view) = view.as_object_mut() {
            view.remove("catalog_digest");
            view.remove("profile_digest");
            if let Some(requirements) = view["graph"]["requirements"].as_array_mut() {
                for requirement in requirements {
                    requirement
                        .as_object_mut()
                        .expect("requirement")
                        .remove("profile_digest");
                }
            }
        }
        let bytes = serde_json::to_vec(&view).expect("finite semantic view");
        format!("{:x}", <sha2::Sha256 as sha2::Digest>::digest(bytes))
    }
    pub fn declaration_fingerprint(&self) -> &str {
        &self.wire.declaration_fingerprint
    }
    /// Semantic profile under which every operation and requirement was bound.
    pub fn semantic_profile(&self) -> &str {
        &self.wire.profile
    }
    pub fn semantic_profile_digest(&self) -> crate::ContentDigest {
        self.wire.profile_digest
    }
    /// Check backend declarations against the snapshot used to verify this plan.
    pub fn matches_declarations(&self, schema: &SchemaSnapshot, env: &SemanticEnvironment) -> bool {
        self.wire.declaration_fingerprint == crate::wire::fingerprint(schema, env)
    }
}
