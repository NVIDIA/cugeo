// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Lineage facts over one canonical plan: zero-or-one relations,
//! broadcast constant fields and expressions, decoded sources and
//! declared or literal geometry families, and the stage scalar vocabulary
//! check. It reads the plan only; it must not decide stages or fusion.

use super::{GeometryHints, JoinSides, ObservedFamilies, UniqueKeys};
use crate::data::c_abi::{
    CUGEO_GEOMETRY_CUDF_FAMILY_LINESTRING as FAMILY_LINESTRING,
    CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOLYGON as FAMILY_MULTIPOLYGON,
    CUGEO_GEOMETRY_CUDF_FAMILY_POINT as FAMILY_POINT,
    CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON as FAMILY_POLYGON,
};
use cugeo_geometry_plan::{
    catalog::Operation, BoundExprKind, BoundExpression, BoundRelation, BoundRelationKind,
    BoundRoot, CanonicalPlan, DataType, Family, FieldId, FieldLineage, Literal, OccurrenceId,
    RelationId,
};
use std::collections::{BTreeMap, BTreeSet};

use super::demand::Demand;
use super::hull::HullStatus;
use super::joins::{JoinStatus, JOIN_OPERAND_FAMILIES};
use super::knn::KnnStatus;
use super::relation_inputs;
use super::solver::Fam;

/// The stage expression vocabulary by catalog operation.
pub(super) fn vocabulary(operation: Operation) -> bool {
    use Operation::*;
    matches!(
        operation,
        And | Or
            | Not
            | IsNull
            | Equal
            | NotDistinct
            | LessThan
            | LessEqual
            | InList
            | DateTrunc
            | SubtractTimestamp
            | ToTimestamp
            | AddDays
            | SubtractDays
            | SubtractDate
            | ToInt64
            | ToText
            | TextConcat
            | Replace
            | ToFloat64
            | ToNumeric
            | ToDecimal
            | Modulo
            | GeomFromWkb
            | MakePoint
            | MakeEnvelope
            | MakeLine
            | IsEmpty
            | X
            | Y
            | Area
            | Length
            | Perimeter
            | Centroid
            | Envelope
            | ConvexHull
            | Boundary
            | Buffer
            | SetSrid
            | ToGeography
            | UnaryUnion
            | CollectionExtract
            | Transform
            | NPoints
            | Srid
            | AsBinary
            | AsEwkb
            | GeometryType
            | StGeometryType
            | AsText
            | AsEwkt
            | XMin
            | YMin
            | XMax
            | YMax
            | Floor
            | Extract
            | DatePart
            | Distance
            | DistanceSphere
            | Intersects
            | Contains
            | Within
            | Covers
            | CoveredBy
            | Touches
            | Equals
            | DWithin
            | Intersection
            | Difference
            | Union
            | SymDifference
            | MakeValid
            | Greatest
            | Least
    )
}

/// The per-row calls whose cugeo-geometry-cuda implementation reads Polygon and
/// MultiPolygon operand rows only: the overlays of two region geometries
/// (cugeo_geometry_cuda_geometry_overlay_device), unary union and the repair of one
/// (cugeo_geometry_cuda_geometry_make_valid_device).
pub(super) const fn reads_region_operands(operation: Operation) -> bool {
    matches!(
        operation,
        Operation::Intersection
            | Operation::Difference
            | Operation::Union
            | Operation::SymDifference
            | Operation::MakeValid
            | Operation::UnaryUnion
    )
}

/// The geometry operands of a call [`reads_region_operands`] admits.
fn region_operands(operation: Operation, arguments: &[OccurrenceId]) -> &[OccurrenceId] {
    &arguments[..arguments.len().min(
        if matches!(operation, Operation::MakeValid | Operation::UnaryUnion) {
            1
        } else {
            2
        },
    )]
}

/// The generic Float64 arithmetic calls.
pub(super) const fn is_arithmetic(operation: Operation) -> bool {
    matches!(
        operation,
        Operation::Add
            | Operation::Subtract
            | Operation::Multiply
            | Operation::Divide
            | Operation::NullIf
            | Operation::CaseWhen
            | Operation::Coalesce
    )
}

/// The bound overloads the stage arithmetic evaluator executes, by call.
fn arithmetic_overloads(operation: Operation) -> &'static [&'static str] {
    match operation {
        Operation::Add | Operation::Subtract | Operation::Multiply => &[
            "float64",
            "int32_int32",
            "int64_int64",
            "decimal_decimal",
            "numeric_numeric",
        ],
        Operation::Divide => &[
            "float64_nonzero_literal",
            "float64_nullif_zero",
            "float64_checked",
            "int32_int32",
            "int64_int64",
            "numeric_numeric",
        ],
        Operation::NullIf => &["float64_equality"],
        Operation::CaseWhen => &[
            "searched_float64",
            "searched_float64_guarded_nonnull",
            "searched_value",
            "searched_geometry",
        ],
        Operation::Coalesce => &["coalesce_float64", "coalesce_value", "coalesce_geometry"],
        _ => &[],
    }
}

/// A literal DWithin radius: a Float64 value, or a typed NULL
/// float8, which makes the predicate NULL on every row (SQL three-valued
/// logic; never rewritten to FALSE, so `NOT ST_DWithin(.., NULL)` stays NULL).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Radius {
    Value(f64),
    Null,
}

impl std::fmt::Display for Radius {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Value(value) => write!(formatter, "{value}"),
            Self::Null => formatter.write_str("NULL"),
        }
    }
}

pub(super) const fn is_topology(operation: Operation) -> bool {
    matches!(
        operation,
        Operation::Intersects
            | Operation::Contains
            | Operation::Covers
            | Operation::CoveredBy
            | Operation::Touches
    )
}

/// The operations a region×region spatial join pairs its sides under (the
/// region-pair cursor): the topology predicates and ST_DWithin.
pub(super) const fn pairs_regions(operation: Operation) -> bool {
    is_topology(operation) || matches!(operation, Operation::DWithin)
}

pub(super) const fn is_spatial_pair(operation: Operation) -> bool {
    is_topology(operation) || matches!(operation, Operation::DWithin | Operation::Distance)
}

/// Statically known family of a constant geometry expression.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ConstantFamily {
    Point,
    Region,
    /// Observed at run time (a zero-or-one geometry field of unknown family).
    Discovered,
    Other,
}

pub(super) struct Analysis<'a> {
    pub(super) plan: &'a CanonicalPlan,
    pub(super) hints: &'a GeometryHints,
    /// Families observed in the data (statistics), by source column.
    pub(super) observed: &'a ObservedFamilies,
    /// The decoded columns whose family an observation decided, with that
    /// observation (EXPLAIN evidence).
    pub(super) observed_columns: BTreeMap<super::solver::Column, super::ObservedEvidence>,
    /// Declared key columns (see [`UniqueKeys`]).
    pub(super) unique_keys: &'a UniqueKeys,
    pub(super) relations: BTreeMap<RelationId, &'a BoundRelation>,
    pub(super) expressions: BTreeMap<OccurrenceId, &'a BoundExpression>,
    pub(super) zero_or_one: BTreeMap<RelationId, bool>,
    /// The broadcast constant fields of each relation: a SCALARIZE's, the
    /// broadcast side's of a CONSTANT_JOIN, and the projections of
    /// constants. A field of any other zero-or-one relation (a LIMIT 1, an
    /// Aggregate without keys) is a one-row operand, not a constant.
    pub(super) constant_fields: BTreeMap<RelationId, BTreeSet<FieldId>>,
    /// The fields of each relation that carry a constant source's value (a
    /// SCALARIZE's, or a CONSTANT_JOIN's broadcast side's, as
    /// [`Self::constant_join_sides`] names it), through Filters, Sorts,
    /// Limits, joins and Projects that read only such fields. Pair joins do
    /// not carry these facts from a zero-or-one side.
    pub(super) scalar_fields: BTreeMap<RelationId, BTreeSet<FieldId>>,
    /// Relational consumers of each relation (the Result counts).
    pub(super) consumers: BTreeMap<RelationId, usize>,
    /// The relations consuming each relation, in graph order.
    pub(super) consumer_relations: BTreeMap<RelationId, Vec<RelationId>>,
    /// Relations whose rows feed a constant (a SCALARIZE input or the
    /// broadcast side of a CONSTANT_JOIN), and the relations under them.
    pub(super) constant_relations: BTreeSet<RelationId>,
    /// The Read columns a constant reads (see
    /// [`Self::compute_constant_demand`]).
    pub(super) constant_columns: BTreeSet<super::solver::Column>,
    /// The expressions only constants evaluate: those of the relations whose
    /// rows reach the result only through a constant source. They are no
    /// per-row operands and no per-row family evidence.
    pub(super) constant_work: BTreeSet<OccurrenceId>,
    /// The Read columns row-side work takes as an operand (a call argument
    /// or a KNN operand outside [`Self::constant_work`]).
    pub(super) row_operands: BTreeSet<super::solver::Column>,
    /// Decoded per-row families of Read columns (columns only constants
    /// read excluded).
    pub(super) families: BTreeMap<super::solver::Column, Fam>,
    /// A column decoded as both a Point and a region operand.
    pub(super) family_conflict: Option<(String, String)>,
    pub(super) joins: BTreeMap<RelationId, JoinStatus>,
    /// The (ordered) Read pairs of the joins whose sides are observed at
    /// run time ([`super::joins::ObservedJoin`]).
    pub(super) observed_pairs: BTreeSet<(RelationId, RelationId)>,
    /// Which evidence may decide join sides.
    pub(super) join_sides: JoinSides,
    pub(super) knn: BTreeMap<RelationId, KnnStatus>,
    /// Point-hull compounds by Aggregate relation.
    pub(super) hulls: BTreeMap<RelationId, HullStatus>,
    /// The `ConvexHull`/`Area` calls a claimed compound evaluates.
    pub(super) hull_calls: BTreeSet<OccurrenceId>,
    /// The verdict of every call the point-pair and region-pair rules decide
    /// (`MakeLine`, `Length(MakeLine)`, `Area`, `Intersection`,
    /// a region self-join's `Intersects`): claimed, or the refusal.
    pub(super) pair_calls: BTreeMap<OccurrenceId, Result<(), (String, String)>>,
    /// `MakeLine` values and generic point-pair metrics, with their operands.
    pub(super) generic_metrics: Vec<(OccurrenceId, [OccurrenceId; 2])>,
    /// Columns decoded with the family-discovering decode: the undecided
    /// Intersects prefilter columns of a join operand's Read (which may hold
    /// Points or regions).
    pub(super) discovered: BTreeSet<super::solver::Column>,
    /// Relations delivered resident: a consumer needs their rows at once
    /// while they would otherwise be another join's PAIRS pages
    /// (materialize.rs).
    pub(super) materialized: BTreeSet<RelationId>,
}

/// A refusal: the operation or implementation that refused, and why.
pub(super) enum Verdict {
    NotExecutable(String, String),
}

impl<'a> Analysis<'a> {
    pub(super) fn new(
        plan: &'a CanonicalPlan,
        hints: &'a GeometryHints,
        observed: &'a ObservedFamilies,
        unique_keys: &'a UniqueKeys,
        join_sides: JoinSides,
    ) -> Self {
        // Materializing a relation changes what its consumers see (rows
        // instead of pages), so the analysis runs again until every
        // relation a consumer needs resident is (at most once per relation).
        let mut materialized = BTreeSet::new();
        loop {
            let analysis = Self::with_materialized(
                plan,
                hints,
                observed,
                unique_keys,
                join_sides,
                materialized.clone(),
            );
            let wanted = analysis.wanted_materializations();
            if wanted.is_subset(&materialized) {
                return analysis;
            }
            materialized.extend(wanted);
        }
    }

    fn with_materialized(
        plan: &'a CanonicalPlan,
        hints: &'a GeometryHints,
        observed: &'a ObservedFamilies,
        unique_keys: &'a UniqueKeys,
        join_sides: JoinSides,
        materialized: BTreeSet<RelationId>,
    ) -> Self {
        let graph = plan.graph();
        let relations = graph.relations.iter().map(|r| (r.id, r)).collect();
        let expressions = graph.expressions.iter().map(|e| (e.id, e)).collect();
        let mut analysis = Self {
            plan,
            hints,
            observed,
            observed_columns: BTreeMap::new(),
            unique_keys,
            relations,
            expressions,
            zero_or_one: BTreeMap::new(),
            constant_fields: BTreeMap::new(),
            scalar_fields: BTreeMap::new(),
            consumers: BTreeMap::new(),
            consumer_relations: BTreeMap::new(),
            constant_relations: BTreeSet::new(),
            constant_columns: BTreeSet::new(),
            constant_work: BTreeSet::new(),
            row_operands: BTreeSet::new(),
            families: BTreeMap::new(),
            family_conflict: None,
            joins: BTreeMap::new(),
            observed_pairs: BTreeSet::new(),
            join_sides,
            knn: BTreeMap::new(),
            hulls: BTreeMap::new(),
            hull_calls: BTreeSet::new(),
            pair_calls: BTreeMap::new(),
            generic_metrics: Vec::new(),
            discovered: BTreeSet::new(),
            materialized,
        };
        for relation in &graph.relations {
            for input in relation_inputs(&relation.kind) {
                *analysis.consumers.entry(input).or_default() += 1;
                analysis
                    .consumer_relations
                    .entry(input)
                    .or_default()
                    .push(relation.id);
            }
        }
        if let BoundRoot::Relation { relation } = graph.root {
            *analysis.consumers.entry(relation).or_default() += 1;
        }
        // Relations are topologically ordered in the graph (inputs first).
        for relation in &graph.relations {
            let zo = analysis.compute_zero_or_one(relation);
            analysis.zero_or_one.insert(relation.id, zo);
            let constant = analysis.compute_constant_fields(relation);
            analysis.constant_fields.insert(relation.id, constant);
            let scalar = analysis.compute_scalar_fields(relation);
            analysis.scalar_fields.insert(relation.id, scalar);
        }
        analysis.compute_constant_demand();
        analysis.classify_knn_joins();
        analysis.classify_hulls();
        analysis.classify_point_pair_metrics();
        analysis.infer_families();
        analysis.classify_computed_joins();
        analysis
    }

    pub(super) fn zo(&self, relation: RelationId) -> bool {
        self.zero_or_one.get(&relation).copied().unwrap_or(false)
    }

    pub(super) fn compute_zero_or_one(&self, relation: &BoundRelation) -> bool {
        match &relation.kind {
            BoundRelationKind::Unit => true,
            BoundRelationKind::Limit { count, .. } => *count <= 1 || self.zo_input(relation),
            BoundRelationKind::Scalarize { .. } => true,
            BoundRelationKind::Aggregate { keys, .. } => keys.is_empty() || self.zo_input(relation),
            BoundRelationKind::Filter { input, .. }
            | BoundRelationKind::Sort { input, .. }
            | BoundRelationKind::Window { input, .. }
            | BoundRelationKind::Project { input, .. } => self.zo(*input),
            BoundRelationKind::Join { left, right, .. }
            | BoundRelationKind::KnnJoin { left, right, .. } => self.zo(*left) && self.zo(*right),
            _ => false,
        }
    }

    pub(super) fn zo_input(&self, relation: &BoundRelation) -> bool {
        relation_inputs(&relation.kind)
            .into_iter()
            .all(|input| self.zo(input))
    }

    pub(super) fn compute_constant_fields(&self, relation: &BoundRelation) -> BTreeSet<FieldId> {
        let of = |input: &RelationId| self.constant_fields.get(input).cloned().unwrap_or_default();
        if let Some(fields) = self.join_constant_fields(relation, &self.constant_fields, true) {
            return fields;
        }
        match &relation.kind {
            BoundRelationKind::Scalarize { .. } => {
                relation.fields.iter().map(|f| f.field.id).collect()
            }
            BoundRelationKind::Filter { input, .. }
            | BoundRelationKind::Sort { input, .. }
            | BoundRelationKind::Window { input, .. }
            | BoundRelationKind::Limit { input, .. } => of(input),
            BoundRelationKind::Project { input, .. } => relation
                .fields
                .iter()
                .filter(|field| match &field.lineage {
                    FieldLineage::Expression { occurrence } => {
                        self.is_constant(*occurrence, *input)
                    }
                    FieldLineage::Input { .. } => self
                        .constant_fields
                        .get(input)
                        .is_some_and(|set| set.contains(&field.field.id)),
                    _ => false,
                })
                .map(|field| field.field.id)
                .collect(),
            _ => BTreeSet::new(),
        }
    }

    pub(super) fn expression(&self, occurrence: OccurrenceId) -> Option<&'a BoundExpression> {
        self.expressions.get(&occurrence).copied()
    }

    /// Whether `occurrence`, evaluated over `relation`, is a broadcast
    /// constant (see [`Self::constant_fields`]). Over a zero-or-one relation
    /// a field is a one-row operand, which a per-row route takes as it takes
    /// any row.
    pub(super) fn is_constant(&self, occurrence: OccurrenceId, relation: RelationId) -> bool {
        let Some(expression) = self.expression(occurrence) else {
            return false;
        };
        match &expression.kind {
            BoundExprKind::Literal { .. } => true,
            BoundExprKind::Parameter { .. } => false,
            BoundExprKind::Field { field } => {
                self.constant_field(occurrence, relation, *field, &self.constant_fields)
            }
            BoundExprKind::Call { arguments, .. } => arguments
                .iter()
                .all(|argument| self.is_constant(*argument, relation)),
        }
    }

    pub(super) fn call(&self, occurrence: OccurrenceId) -> Option<(Operation, &'a [OccurrenceId])> {
        match &self.expression(occurrence)?.kind {
            BoundExprKind::Call {
                operation,
                arguments,
                ..
            } => Some((*operation, arguments.as_slice())),
            _ => None,
        }
    }

    /// A literal DWithin radius for scalar and indexed specializations.
    pub(super) fn radius_literal(&self, occurrence: OccurrenceId) -> Option<Radius> {
        let expression = self.expression(occurrence)?;
        match &expression.kind {
            BoundExprKind::Literal {
                value: Literal::Float64(bits),
            } => Some(Radius::Value(f64::from_bits(*bits))),
            BoundExprKind::Literal {
                value: Literal::Null,
            } if expression.value_type.data == DataType::Float64 => Some(Radius::Null),
            _ => None,
        }
    }

    pub(super) fn radius_operand(&self, occurrence: OccurrenceId) -> bool {
        self.expression(occurrence)
            .is_some_and(|expression| expression.value_type.data == DataType::Float64)
    }

    pub(super) fn float_literal(&self, occurrence: OccurrenceId) -> Option<f64> {
        match &self.expression(occurrence)?.kind {
            BoundExprKind::Literal {
                value: Literal::Float64(bits),
            } => Some(f64::from_bits(*bits)),
            _ => None,
        }
    }

    /// The Read relation and Read output field a field id resolves to,
    /// following Project pass-through (a projected plain field) lineage like
    /// native's `origin_read`. Filter, Sort, Limit, Scalarize and joins keep
    /// their input field ids, so only Project needs following.
    pub(super) fn origin_read(&self, field: FieldId) -> Option<(RelationId, FieldId)> {
        let mut field = field;
        for _ in 0..=self.relations.len() {
            if let Some(read) = self.relations.values().find(|relation| {
                matches!(relation.kind, BoundRelationKind::Read { .. })
                    && relation.fields.iter().any(|f| f.field.id == field)
            }) {
                return Some((read.id, field));
            }
            field = self.relations.values().find_map(|relation| {
                relation.fields.iter().find_map(|f| match f.lineage {
                    FieldLineage::Expression { occurrence } if f.field.id == field => {
                        match self.expression(occurrence)?.kind {
                            BoundExprKind::Field { field } => Some(field),
                            _ => None,
                        }
                    }
                    _ => None,
                })
            })?;
        }
        None
    }

    /// The Read a `spatial:geom_from_wkb(field)` call decodes, if any.
    pub(super) fn decoded_read(&self, occurrence: OccurrenceId) -> Option<(RelationId, FieldId)> {
        let (Operation::GeomFromWkb, arguments) = self.call(occurrence)? else {
            return None;
        };
        let BoundExprKind::Field { field } = &self.expression(*arguments.first()?)?.kind else {
            return None;
        };
        self.origin_read(*field)
    }

    /// The Read field a geometry value decodes (`spatial:geom_from_wkb`),
    /// followed through pass-through and projected fields.
    pub(super) fn decoded_source(
        &self,
        occurrence: OccurrenceId,
        depth: usize,
    ) -> Option<(RelationId, FieldId)> {
        if depth > self.relations.len() + self.expressions.len() {
            return None;
        }
        // Native typed geometry sources have already bound their geometry
        // meaning. Resolve only an actual input lineage, preserving the same
        // occurrence/domain checks as the explicit WKB conversion route.
        let expression = self.expression(occurrence)?;
        if matches!(
            expression.value_type.data,
            DataType::Geometry(_) | DataType::Geography(_)
        ) {
            if let BoundExprKind::Field { field } = expression.kind {
                if let Some(source) = self.origin_read(field) {
                    return Some(source);
                }
            }
        }
        match &self.expression(occurrence)?.kind {
            BoundExprKind::Call {
                operation: Operation::SetSrid,
                arguments,
                ..
            } if matches!(
                self.expression(arguments[1])?.kind,
                BoundExprKind::Literal {
                    value: Literal::Int32(_)
                }
            ) =>
            {
                self.decoded_source(arguments[0], depth + 1)
            }
            BoundExprKind::Call {
                operation: Operation::GeomFromWkb,
                ..
            } => self.decoded_read(occurrence),
            BoundExprKind::Field { field } => self.relations.values().find_map(|relation| {
                relation.fields.iter().find_map(|f| match f.lineage {
                    FieldLineage::Expression { occurrence } if f.field.id == *field => {
                        self.decoded_source(occurrence, depth + 1)
                    }
                    _ => None,
                })
            }),
            _ => None,
        }
    }

    /// The declared family mask of a typed or decoded Read value,
    /// followed through pass-through and projected fields.
    pub(super) fn declared_family(&self, occurrence: OccurrenceId) -> Option<u32> {
        self.declared_mask(&self.decoded_source(occurrence, 0)?)
    }

    pub(super) fn constant_family(&self, occurrence: OccurrenceId) -> ConstantFamily {
        let Some(expression) = self.expression(occurrence) else {
            return ConstantFamily::Other;
        };
        if let Some(mask) = self.declared_family(occurrence) {
            return if mask == FAMILY_POINT {
                ConstantFamily::Point
            } else if mask & !(FAMILY_POLYGON | FAMILY_MULTIPOLYGON) == 0 {
                ConstantFamily::Region
            } else if mask & (FAMILY_POINT | FAMILY_POLYGON | FAMILY_MULTIPOLYGON) != 0 {
                ConstantFamily::Discovered
            } else {
                ConstantFamily::Other
            };
        }
        if let BoundExprKind::Literal {
            value: Literal::GeometryWkt { text },
        } = &expression.kind
        {
            let upper = text.trim_start().to_ascii_uppercase();
            return if upper.starts_with("POINT") {
                ConstantFamily::Point
            } else if upper.starts_with("POLYGON") || upper.starts_with("MULTIPOLYGON") {
                ConstantFamily::Region
            } else {
                ConstantFamily::Other
            };
        }
        match &expression.value_type.data {
            DataType::Geometry(geometry) | DataType::Geography(geometry) => {
                let families = &geometry.families;
                if families.iter().all(|f| *f == Family::Point) && !families.is_empty() {
                    ConstantFamily::Point
                } else if !families.is_empty()
                    && families
                        .iter()
                        .all(|f| matches!(f, Family::Polygon | Family::MultiPolygon))
                {
                    ConstantFamily::Region
                } else if families.contains(&Family::Point)
                    || families.contains(&Family::Polygon)
                    || families.contains(&Family::MultiPolygon)
                {
                    ConstantFamily::Discovered
                } else {
                    ConstantFamily::Other
                }
            }
            _ => ConstantFamily::Other,
        }
    }

    pub(super) fn planar_pair(&self, arguments: &[OccurrenceId]) -> bool {
        arguments.get(..2).is_some_and(|operands| {
            operands.iter().all(|operand| {
                self.expression(*operand)
                    .is_some_and(|e| matches!(e.value_type.data, DataType::Geometry(_)))
            })
        })
    }

    /// The per-row and constant operands of a binary planar spatial call evaluated
    /// over `relation`, with `true` when the constant is the first operand.
    pub(super) fn point_constant_operands(
        &self,
        arguments: &[OccurrenceId],
        relation: RelationId,
    ) -> Option<(OccurrenceId, OccurrenceId, bool)> {
        if !self.planar_pair(arguments) {
            return None;
        }
        let (a, b) = (*arguments.first()?, *arguments.get(1)?);
        match (self.is_constant(a, relation), self.is_constant(b, relation)) {
            (false, true) => Some((a, b, false)),
            (true, false) => Some((b, a, true)),
            _ => None,
        }
    }

    /// The operation of the call `occurrence` is, followed through projected
    /// fields; None for a literal, a Read field or anything else.
    pub(super) fn producing_call(&self, occurrence: OccurrenceId) -> Option<Operation> {
        let mut occurrence = occurrence;
        for _ in 0..=self.relations.len() {
            match self.expression(occurrence).map(|e| &e.kind) {
                Some(BoundExprKind::Call { operation, .. }) => return Some(*operation),
                Some(BoundExprKind::Field { field }) => {
                    occurrence = self.relations.values().find_map(|relation| {
                        relation.fields.iter().find_map(|f| match f.lineage {
                            FieldLineage::Expression { occurrence } if f.field.id == *field => {
                                Some(occurrence)
                            }
                            _ => None,
                        })
                    })?;
                }
                _ => return None,
            }
        }
        None
    }

    /// Structural identity of two geometry operands: the same occurrence, the
    /// same literal text, the same field, or decodes of the same field.
    pub(super) fn same_geometry(&self, a: OccurrenceId, b: OccurrenceId) -> bool {
        if a == b {
            return true;
        }
        let (Some(x), Some(y)) = (self.expression(a), self.expression(b)) else {
            return false;
        };
        if let (Some((left, lp)), Some((right, rp))) = (
            cugeo_geometry_plan::functions::wkb_decode(x, &self.plan.graph().expressions),
            cugeo_geometry_plan::functions::wkb_decode(y, &self.plan.graph().expressions),
        ) {
            return lp == rp && self.same_geometry(left, right);
        }
        match (&x.kind, &y.kind) {
            (BoundExprKind::Literal { value: l }, BoundExprKind::Literal { value: r }) => l == r,
            (BoundExprKind::Field { field: l }, BoundExprKind::Field { field: r }) => l == r,
            (
                BoundExprKind::Call {
                    operation: lo,
                    arguments: la,
                    ..
                },
                BoundExprKind::Call {
                    operation: ro,
                    arguments: ra,
                    ..
                },
            ) => {
                lo == ro
                    && la.len() == ra.len()
                    && la.iter().zip(ra).all(|(l, r)| self.same_geometry(*l, *r))
            }
            _ => false,
        }
    }

    /// Whether one literal has a stage encoding (native
    /// stage_plan_expressions.cpp): a value or NULL of Boolean, int4/int8,
    /// float8, text, date, timestamp, interval or Geometry (a present Geometry is
    /// validated WKT), a NULL Decimal or a Decimal of any precision whose
    /// unscaled coefficient is a signed 64-bit integer (a wider Decimal's
    /// coefficient widens to Decimal128 exactly), and a NULL bytea.
    /// Unconstrained numeric constants are Decimal literals converted by
    /// `core:to_numeric`.
    pub(super) fn check_literal(&self, occurrence: OccurrenceId) -> Result<(), Verdict> {
        let Some(BoundExpression {
            kind: BoundExprKind::Literal { value },
            value_type,
            ..
        }) = self.expression(occurrence)
        else {
            return Ok(());
        };
        let null = matches!(value, Literal::Null);
        let encoded = match &value_type.data {
            DataType::Boolean
            | DataType::Int32
            | DataType::Int64
            | DataType::Float64
            | DataType::Text { .. }
            | DataType::Date
            | DataType::Timestamp { .. }
            | DataType::Duration { .. }
            | DataType::Geometry(_) => true,
            DataType::Geography(_) => null,
            DataType::Decimal { .. } => match value {
                Literal::Null => true,
                Literal::Decimal(coefficient) => coefficient.parse::<i64>().is_ok(),
                _ => false,
            },
            DataType::Binary => null,
            _ => false,
        };
        if encoded {
            return Ok(());
        }
        let reason = match (&value_type.data, value) {
            (DataType::Decimal { .. }, Literal::Decimal(_)) => {
                "a Decimal constant whose unscaled coefficient is outside signed 64 bits has no \
                 stage encoding"
                    .to_owned()
            }
            _ => format!(
                "a {} literal of type {:?} has no stage encoding",
                if null { "NULL" } else { "constant" },
                value_type.data
            ),
        };
        Err(Verdict::NotExecutable("LITERAL".to_owned(), reason))
    }

    /// Vocabulary check of one scalar call evaluated over `relation`.
    pub(super) fn check_call(
        &self,
        occurrence: OccurrenceId,
        relation: Option<RelationId>,
    ) -> Result<(), Verdict> {
        let Some((operation, arguments)) = self.call(occurrence) else {
            return Ok(());
        };
        if self.hull_calls.contains(&occurrence) {
            return Ok(());
        }
        if operation == Operation::Distance
            && relation.is_some_and(|relation| self.knn_distance(arguments, relation))
        {
            return Ok(());
        }
        if operation == Operation::ToGeography
            || matches!(operation, Operation::Distance | Operation::DWithin)
                && arguments.first().is_some_and(|argument| {
                    self.expression(*argument)
                        .is_some_and(|e| matches!(e.value_type.data, DataType::Geography(_)))
                })
        {
            return Ok(());
        }
        if let Some(verdict) = self.pair_calls.get(&occurrence) {
            return verdict
                .clone()
                .map_err(|(subject, reason)| Verdict::NotExecutable(subject, reason));
        }
        if is_arithmetic(operation) {
            return self.check_arithmetic(occurrence, operation, arguments);
        }
        if !vocabulary(operation) {
            return Err(Verdict::NotExecutable(
                operation.id().to_owned(),
                "outside the stage expression vocabulary".to_owned(),
            ));
        }
        if matches!(
            operation,
            Operation::X | Operation::Y | Operation::DistanceSphere
        ) {
            // A coordinate and a spherical distance have only a Point
            // implementation. Row-side use decides their operands Point;
            // constant work reads the row side's decode, which may be a
            // region side.
            let points = if operation == Operation::DistanceSphere {
                2
            } else {
                1
            };
            for operand in arguments.iter().take(points) {
                if let Some(DataType::Geometry(geometry)) =
                    self.expression(*operand).map(|e| &e.value_type.data)
                {
                    if !geometry.families.contains(&Family::Point) {
                        return Err(Verdict::NotExecutable(
                            operation.id().to_owned(),
                            format!(
                                "needs a Point operand, but its type admits only {:?}",
                                geometry.families
                            ),
                        ));
                    }
                }
                let family = self
                    .operand_read(*operand)
                    .and_then(|column| self.families.get(&column).copied());
                if family == Some(Fam::Region) {
                    return Err(Verdict::NotExecutable(
                        operation.id().to_owned(),
                        format!(
                            "needs a Point operand, but {}",
                            self.family_evidence(*operand, family)
                        ),
                    ));
                }
            }
        }
        // Under ST_Area an intersection is measured without being written
        // (cugeo-geometry-cudf contracts/expressions.md, "Overlap areas"): every
        // family a decoded row holds is measured, the area of an
        // intersection with a Point or a LineString being +0.
        let measured_overlap = operation == Operation::Intersection
            && self
                .parents()
                .get(&occurrence)
                .is_some_and(|parent| matches!(self.call(*parent), Some((Operation::Area, _))));
        if reads_region_operands(operation) {
            // The call reads Polygon and MultiPolygon rows only (or, as a
            // measured overlap, the Point, LineString, Polygon and
            // MultiPolygon rows a decode holds): an operand declared, or
            // bound by the statistics of every row group, to hold no such
            // family, or observed to hold only Points, is refused here when
            // the call is evaluated on every row of its Read. A Point side
            // the query shape chose is no such evidence (the decode refuses
            // region rows and the adapter plans again with them observed).
            let (verb, families, operands) = if measured_overlap {
                (
                    "measures the overlap area of",
                    FAMILY_POINT | FAMILY_LINESTRING | FAMILY_POLYGON | FAMILY_MULTIPOLYGON,
                    "Point, LineString, Polygon and MultiPolygon operands",
                )
            } else {
                (
                    match operation {
                        Operation::MakeValid => "repairs",
                        Operation::UnaryUnion => "unions",
                        _ => "overlays",
                    },
                    FAMILY_POLYGON | FAMILY_MULTIPOLYGON,
                    "Polygon and MultiPolygon operands",
                )
            };
            for operand in region_operands(operation, arguments) {
                if let Some(evidence) =
                    self.unexecutable_operand(Demand::Call(occurrence), *operand, families, false)
                {
                    return Err(Verdict::NotExecutable(
                        operation.id().to_owned(),
                        format!("{verb} {operands}, but {evidence}"),
                    ));
                }
                if measured_overlap {
                    continue;
                }
                let Some(column) = self.operand_read(*operand) else {
                    continue;
                };
                let points = self
                    .observed_family(&column)
                    .is_some_and(|observed| observed.fact() == Some(Fam::Point))
                    && self.demands_every_read_row(Demand::Call(occurrence), *operand);
                let family = self.families.get(&column).copied();
                if points && family == Some(Fam::Point) {
                    return Err(Verdict::NotExecutable(
                        operation.id().to_owned(),
                        format!(
                            "{verb} {operands}, but {}",
                            self.family_evidence(*operand, family)
                        ),
                    ));
                }
            }
        }
        if operation == Operation::Buffer {
            // cugeo-geometry-cuda buffers every family; the curves are built for
            // one distance.
            let constant = match (arguments.get(1), relation) {
                // One row has one distance, whatever it reads.
                (Some(distance), Some(relation)) => {
                    self.zo(relation) || self.is_constant(*distance, relation)
                }
                (Some(distance), None) => self.float_literal(*distance).is_some(),
                (None, _) => false,
            };
            if !constant {
                return Err(Verdict::NotExecutable(
                    operation.id().to_owned(),
                    "ST_Buffer distance must be constant over the rows".to_owned(),
                ));
            }
        }
        if matches!(operation, Operation::AsText | Operation::AsEwkt) {
            // cugeo-geometry-cuda writes a column's text at one maxdecimaldigits.
            let constant = match (arguments.get(1), relation) {
                (None, _) => true,
                (Some(digits), Some(relation)) => self.is_constant(*digits, relation),
                (Some(digits), None) => self.expression(*digits).is_some_and(|expression| {
                    matches!(expression.kind, BoundExprKind::Literal { .. })
                }),
            };
            if !constant {
                return Err(Verdict::NotExecutable(
                    operation.id().to_owned(),
                    "maxdecimaldigits must be constant over the rows".to_owned(),
                ));
            }
        }
        if operation == Operation::Equals
            && relation.is_none_or(|relation| {
                arguments
                    .iter()
                    .all(|operand| self.is_constant(*operand, relation))
            })
        {
            return Err(Verdict::NotExecutable(
                operation.id().to_owned(),
                "needs a per-row operand".to_owned(),
            ));
        }
        if is_spatial_pair(operation) {
            let Some(relation) = relation else {
                return Err(Verdict::NotExecutable(
                    operation.id().to_owned(),
                    "no row evaluation relation".to_owned(),
                ));
            };
            if arguments.len() >= 2
                && arguments.iter().take(2).all(|operand| {
                    self.row_column(*operand).is_some() || !self.is_constant(*operand, relation)
                })
            {
                return self.check_pair_call(occurrence, operation, arguments);
            }
            let Some((row_operand, constant, _)) =
                self.point_constant_operands(arguments, relation)
            else {
                return Err(Verdict::NotExecutable(
                    operation.id().to_owned(),
                    "needs one per-row operand and one constant operand, or two per-row operands"
                        .to_owned(),
                ));
            };
            let row_family = self
                .operand_read(row_operand)
                .and_then(|column| self.families.get(&column).copied());
            if matches!(operation, Operation::Distance | Operation::DWithin) {
                // Distance and DWithin measure a per-row operand of any
                // family against a constant the stage decodes.
                if operation == Operation::DWithin
                    && arguments.get(2).is_none_or(|r| !self.radius_operand(*r))
                {
                    return Err(Verdict::NotExecutable(
                        operation.id().to_owned(),
                        "needs a FLOAT64 radius".to_owned(),
                    ));
                }
                let family = self.constant_family(constant);
                return if family == ConstantFamily::Other {
                    Err(Verdict::NotExecutable(
                        operation.id().to_owned(),
                        format!("constant operand family {family:?} has no stage implementation"),
                    ))
                } else {
                    Ok(())
                };
            }
            if row_family == Some(Fam::Region) {
                // A per-row region against a constant: every topology
                // predicate pairs the rows with it through a region-pair
                // cursor, a Point constant indexed as a single-vertex row
                // (ST_Intersects against a Polygon takes the literal
                // prefilter). The cursor pairs no other family.
                if let Some(evidence) = self.unexecutable_operand(
                    Demand::Call(occurrence),
                    row_operand,
                    JOIN_OPERAND_FAMILIES,
                    false,
                ) {
                    return Err(Verdict::NotExecutable(
                        operation.id().to_owned(),
                        format!(
                            "{evidence}; a topology predicate pairs Point, LineString, Polygon and MultiPolygon operands"
                        ),
                    ));
                }
                let family = self.constant_family(constant);
                return if is_topology(operation) && family != ConstantFamily::Other {
                    Ok(())
                } else {
                    Err(Verdict::NotExecutable(
                        operation.id().to_owned(),
                        format!(
                            "a per-row region operand against a {family:?} constant has no stage implementation; a topology predicate against a Point or region constant executes"
                        ),
                    ))
                };
            }
            // A topology predicate's per-row operand against a constant has
            // a Point or region implementation: the region cases above, and
            // a family-discovering decode of a declaration that admits an
            // executable family, whose rows the decode verifies per chunk.
            if let Some(mask) = self
                .declared_family(row_operand)
                .filter(|mask| *mask & JOIN_OPERAND_FAMILIES == 0)
            {
                return Err(Verdict::NotExecutable(
                    operation.id().to_owned(),
                    format!(
                        "{}; per-row operand declared family mask {mask:#x} holds no Point, LineString, Polygon or MultiPolygon",
                        self.family_evidence(row_operand, row_family)
                    ),
                ));
            }
            let family = self.constant_family(constant);
            if family == ConstantFamily::Other {
                return Err(Verdict::NotExecutable(
                    operation.id().to_owned(),
                    format!("constant operand family {family:?} has no stage implementation"),
                ));
            }
        }
        Ok(())
    }

    /// The bound overload of an arithmetic call against the ones the stage
    /// evaluator executes; a divisor is proved nonzero from its structure
    /// (a nonzero Float64 literal, or `NULLIF(v, ±0 literal)`), never from
    /// the overload name.
    fn check_arithmetic(
        &self,
        occurrence: OccurrenceId,
        operation: Operation,
        arguments: &[OccurrenceId],
    ) -> Result<(), Verdict> {
        let overload = match self.expression(occurrence).map(|e| &e.kind) {
            Some(BoundExprKind::Call { overload, .. }) => overload.as_str(),
            _ => "",
        };
        let refuse =
            |reason: String| Err(Verdict::NotExecutable(operation.id().to_owned(), reason));
        if !arithmetic_overloads(operation).contains(&overload) {
            return refuse(format!("arithmetic overload {overload}"));
        }
        // Exact division raises PostgreSQL's division by zero itself.
        if operation == Operation::Divide
            && matches!(overload, "float64_nonzero_literal" | "float64_nullif_zero")
        {
            let divisor = arguments.get(1).copied();
            let nonzero_literal = divisor
                .and_then(|d| self.float_literal(d))
                .is_some_and(|value| value != 0.0);
            let nullif_zero =
                divisor
                    .and_then(|d| self.call(d))
                    .is_some_and(|(inner, inner_arguments)| {
                        inner == Operation::NullIf
                            && inner_arguments
                                .get(1)
                                .and_then(|zero| self.float_literal(*zero))
                                .is_some_and(|value| value == 0.0)
                    });
            if !(nonzero_literal || nullif_zero) {
                return refuse(
                    "division needs a nonzero literal or NULLIF(v, 0) divisor".to_owned(),
                );
            }
        }
        Ok(())
    }
}
