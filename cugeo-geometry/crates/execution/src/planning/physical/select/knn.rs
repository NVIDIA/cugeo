// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! KNN joins: whether Select claims each `KnnJoin` as `KNN_JOIN`, the
//! assumed family roles of its decoded query and target columns, the binding of
//! `ST_Distance(query, target)` over KNN pairs to the join's distance column,
//! the ordered Float8 AVERAGE decision, and the KNN_JOIN parameters.
//! It must not assign stages (mod.rs) or match fused regions (fusion.rs).

use super::analysis::{Analysis, Verdict};
use super::solver::{Column, Fam, Solver};
use crate::planning::physical::ir::{PhysicalAggregateKind, PhysicalOperation};
use cugeo_geometry_plan::{
    BoundExprKind, BoundRelationKind, DataType, FieldLineage, OccurrenceId, RelationId,
};
use std::collections::{BTreeMap, BTreeSet};

/// The records of one claimed `KnnJoin`. The query operand reads the left
/// input and the target operand the right one (the binder's contract).
#[derive(Clone, Debug)]
pub(super) struct KnnRoles {
    pub(super) query: OccurrenceId,
    pub(super) target: OccurrenceId,
    pub(super) query_operand: KnnOperand,
    pub(super) target_operand: KnnOperand,
    pub(super) query_input: RelationId,
    pub(super) target_input: RelationId,
    pub(super) selection: cugeo_geometry_plan::KnnSelection,
}

/// A claimed KNN operand. KNN_JOIN evaluates either kind over each frame of
/// its input into one geometry per row, so the cursor and the target index
/// see a per-row geometry column either way.
#[derive(Clone, Debug)]
pub(super) enum KnnOperand {
    /// A decoded per-row source column.
    Column(Column),
    /// A per-row geometry expression computed from these Reads' fields, all
    /// under the operand's join input ([`Analysis::per_row_reads`]).
    Computed(BTreeSet<RelationId>),
}

impl KnnOperand {
    fn column(&self) -> Option<Column> {
        match self {
            Self::Column(column) => Some(*column),
            Self::Computed(_) => None,
        }
    }

    fn reads(&self) -> BTreeSet<RelationId> {
        match self {
            Self::Column((read, _)) => BTreeSet::from([*read]),
            Self::Computed(reads) => reads.clone(),
        }
    }
}

/// Select's view of one `KnnJoin`.
#[derive(Clone, Debug)]
pub(super) enum KnnStatus {
    Claimed(KnnRoles),
    NotExecutable(String, String),
}

impl KnnStatus {
    pub(super) fn verdict(&self) -> Result<(), Verdict> {
        match self {
            Self::Claimed(_) => Ok(()),
            Self::NotExecutable(subject, reason) => {
                Err(Verdict::NotExecutable(subject.clone(), reason.clone()))
            }
        }
    }
}

impl Analysis<'_> {
    /// Classify every `KnnJoin` of the plan.
    pub(super) fn classify_knn_joins(&mut self) {
        let graph = self.plan.graph();
        for relation in &graph.relations {
            let BoundRelationKind::KnnJoin {
                left,
                right,
                query,
                target,
                selection,
                ..
            } = relation.kind
            else {
                continue;
            };
            let status = self.knn_status(left, right, query, target, selection);
            self.knn.insert(relation.id, status);
        }
    }

    fn knn_status(
        &self,
        left: RelationId,
        right: RelationId,
        query: OccurrenceId,
        target: OccurrenceId,
        selection: cugeo_geometry_plan::KnnSelection,
    ) -> KnnStatus {
        let (Some(query_operand), Some(target_operand)) = (
            self.knn_operand(query, left),
            self.knn_operand(target, right),
        ) else {
            return KnnStatus::NotExecutable(
                "KNN_JOIN".to_owned(),
                "a KNN operand is not a per-row geometry of its input".to_owned(),
            );
        };
        // A target derived from a join's PAIRS is materialized
        // (materialize.rs).
        KnnStatus::Claimed(KnnRoles {
            query,
            target,
            query_operand,
            target_operand,
            query_input: left,
            target_input: right,
            selection,
        })
    }

    /// A decoded per-row source column, else a per-row geometry expression
    /// over Reads under `input`; None for anything else (a constant, or a
    /// value an Aggregate or another non-row relation computes).
    fn knn_operand(&self, operand: OccurrenceId, input: RelationId) -> Option<KnnOperand> {
        if let Some(column) = self.row_column(operand) {
            return Some(KnnOperand::Column(column));
        }
        self.per_row_reads(operand, input).map(KnnOperand::Computed)
    }

    fn claimed_knn(&self, join: RelationId) -> Option<&KnnRoles> {
        match self.knn.get(&join)? {
            KnnStatus::Claimed(roles) => Some(roles),
            _ => None,
        }
    }

    /// The claimed KNN joins' operand roles, as assumed evidence: the
    /// nearest cursor pairs a query of any family with any family a target
    /// index holds, so a declared or observed family always wins and no
    /// family is refused. Only a decoded operand column takes a role: the
    /// source columns of a computed operand decode independently of its
    /// result. An undecided query column is assumed a Point side
    /// and an undecided target column a region side (the layouts the
    /// radius-round search, the fused KNN aggregate and a streamed query
    /// side take); data that refutes the assumption replans the column with
    /// its observed family (`file_query/replan.rs`). A KNN join of one
    /// source column with itself assumes nothing: its undecided decodes use
    /// the family-discovering decode (an all-Point column as Points,
    /// anything else in the region layout).
    pub(super) fn assume_knn_roles(&mut self, solver: &mut Solver) {
        let claimed: Vec<KnnRoles> = self
            .knn
            .values()
            .filter_map(|status| match status {
                KnnStatus::Claimed(roles) => Some(roles.clone()),
                KnnStatus::NotExecutable(..) => None,
            })
            .collect();
        for roles in claimed {
            let (query, target) = (roles.query_operand.column(), roles.target_operand.column());
            if let (Some(query), Some(target)) = (query, target) {
                let one_source = query == target
                    || self.source_column(&query).is_some_and(|source| {
                        self.source_column(&target).as_ref() == Some(&source)
                    });
                if one_source {
                    self.discovered.extend(
                        [query, target]
                            .into_iter()
                            .filter(|column| !solver.families.contains_key(column)),
                    );
                    continue;
                }
            }
            for (column, fam) in [(query, Fam::Point), (target, Fam::Region)] {
                let Some(column) = column else { continue };
                if !solver.families.contains_key(&column) && !self.discovered.contains(&column) {
                    solver.set(&column, fam);
                }
            }
            solver.propagate();
        }
    }

    /// `input.column is <family>` for a geometry operand: its declared
    /// family mask when the column has one, else the family Select decided.
    pub(super) fn family_evidence(&self, operand: OccurrenceId, family: Option<Fam>) -> String {
        let Some(column) = self.operand_read(operand) else {
            return "operand is not a decoded source column".to_owned();
        };
        let input = self.read_input(column.0);
        let observed = match self.declared_mask(&column) {
            Some(mask) if mask != 0 => format!("declared {}", family_names(mask)),
            _ => match family {
                Some(Fam::Point) => "a Point side".to_owned(),
                Some(Fam::Region) => "a region side".to_owned(),
                None => "undecided".to_owned(),
            },
        };
        format!("{input}.{} is {observed}", self.column_name(&column))
    }

    /// The Reads the target operands of the claimed KNN joins read: resident
    /// or partitioned, never streamed.
    pub(super) fn knn_target_reads(&self) -> BTreeSet<RelationId> {
        self.knn
            .values()
            .flat_map(|status| match status {
                KnnStatus::Claimed(roles) => roles.target_operand.reads(),
                _ => BTreeSet::new(),
            })
            .collect()
    }

    /// The claimed KNN join whose pairs `relation` is, row-locally (through
    /// Filters and Projects, which keep the pair order and distance).
    pub(super) fn pairs_knn(&self, mut relation: RelationId) -> Option<RelationId> {
        for _ in 0..=self.relations.len() {
            match &self.relations.get(&relation)?.kind {
                BoundRelationKind::KnnJoin { .. } => {
                    return self.claimed_knn(relation).map(|_| relation)
                }
                BoundRelationKind::Filter { input, .. }
                | BoundRelationKind::Project { input, .. } => relation = *input,
                _ => return None,
            }
        }
        None
    }

    /// Whether a distance call over `relation` is the pair distance of the
    /// claimed KNN join whose pairs `relation` is: its operands are that
    /// join's query and target (either order; planar distance is
    /// symmetric), up to decoding the same source column or projecting the
    /// same expression. The KNN_JOIN stage publishes that exact binary64
    /// distance per pair.
    pub(super) fn knn_distance(&self, arguments: &[OccurrenceId], relation: RelationId) -> bool {
        let ([a, b], Some(join)) = (arguments, self.pairs_knn(relation)) else {
            return false;
        };
        let Some(roles) = self.claimed_knn(join) else {
            return false;
        };
        let same = |x: OccurrenceId, y: OccurrenceId| {
            self.same_operand(x, y)
                || matches!(
                    (self.decoded_source(x, 0), self.decoded_source(y, 0)),
                    (Some(p), Some(q)) if p == q
                )
        };
        (same(*a, roles.query) && same(*b, roles.target))
            || (same(*a, roles.target) && same(*b, roles.query))
    }

    /// [`Analysis::same_geometry`] with every projected field read as the
    /// expression it holds, and a parameter equal to every reference to it
    /// (same name and type).
    fn same_operand(&self, a: OccurrenceId, b: OccurrenceId) -> bool {
        let (a, b) = (self.projected(a), self.projected(b));
        if self.same_geometry(a, b) {
            return true;
        }
        if let (Some(x), Some(y)) = (self.expression(a), self.expression(b)) {
            if let (BoundExprKind::Parameter { name: l }, BoundExprKind::Parameter { name: r }) =
                (&x.kind, &y.kind)
            {
                return l == r && x.value_type == y.value_type;
            }
        }
        match (self.call(a), self.call(b)) {
            (Some((x, xs)), Some((y, ys))) => {
                x == y
                    && xs.len() == ys.len()
                    && xs.iter().zip(ys).all(|(l, r)| self.same_operand(*l, *r))
            }
            _ => false,
        }
    }

    /// The expression a projected field holds, followed through Projects;
    /// `occurrence` itself when it is no projected field.
    fn projected(&self, mut occurrence: OccurrenceId) -> OccurrenceId {
        for _ in 0..=self.relations.len() {
            let Some(BoundExprKind::Field { field }) = self.expression(occurrence).map(|e| &e.kind)
            else {
                break;
            };
            let Some(defining) = self.relations.values().find_map(|relation| {
                relation.fields.iter().find_map(|f| match f.lineage {
                    FieldLineage::Expression { occurrence } if f.field.id == *field => {
                        Some(occurrence)
                    }
                    _ => None,
                })
            }) else {
                break;
            };
            occurrence = defining;
        }
        occurrence
    }

    /// Whether a Float8 AVERAGE over `input` grouped by `keys` is marked
    /// ORDERED: folded in the KNN pair order, which native reproduces bit for
    /// bit, and which matches PostgreSQL only where each group is one query
    /// row's pairs (PostgreSQL then folds them in its nearest-first order;
    /// a group spanning query rows goes through its Sort + GroupAggregate,
    /// whose order within a group is not fixed). So:
    /// - `input` is a claimed fixed-k KNN join's pairs (through Filters and
    ///   Projects);
    /// - both join sides reach a Read through row-preserving Filters,
    ///   Projects, Sorts and Limits, whose delivered order native defines
    ///   (so the query side's rows are its Read's rows);
    /// - every key reads only the query-side Read's fields, and one key is a
    ///   column of that Read declared a key ([`super::UniqueKeys`]), so a
    ///   group holds exactly one query row's pairs.
    ///
    /// Everything else keeps the tolerance contract. The rule is stated in
    /// `backends/cudf/include/cugeo/geometry/cudf/api.h`
    /// (`cugeo_geometry_cudf_average_rounding`).
    pub(super) fn ordered_average(&self, input: RelationId, keys: &[OccurrenceId]) -> bool {
        let Some(roles) = self
            .pairs_knn(input)
            .and_then(|join| self.claimed_knn(join))
        else {
            return false;
        };
        let Some(query_read) = self.row_preserving_read(roles.query_input) else {
            return false;
        };
        matches!(
            roles.selection,
            cugeo_geometry_plan::KnnSelection::FixedK(_)
        ) && self.row_preserving_read(roles.target_input).is_some()
            && keys.iter().any(|key| self.declared_key(*key, query_read))
            && keys.iter().all(|key| {
                let fields = self.fields_read(*key);
                !fields.is_empty()
                    && fields.iter().all(|field| {
                        self.origin_read(*field)
                            .is_some_and(|(read, _)| read == query_read)
                    })
            })
    }

    /// Whether `key` is a plain column of `read` declared a key of its input.
    fn declared_key(&self, key: OccurrenceId, read: RelationId) -> bool {
        let Some(BoundExprKind::Field { field }) = self.expression(key).map(|e| &e.kind) else {
            return false;
        };
        let Some((origin, field)) = self.origin_read(*field) else {
            return false;
        };
        let Some(relation) = self.relations.get(&origin).filter(|_| origin == read) else {
            return false;
        };
        let BoundRelationKind::Read { input, .. } = &relation.kind else {
            return false;
        };
        relation
            .fields
            .iter()
            .find(|f| f.field.id == field)
            .is_some_and(|column| {
                self.unique_keys
                    .contains(&(input.clone(), column.field.name.to_ascii_lowercase()))
            })
    }

    /// The Read `relation` derives from through Filters, Projects, Sorts and
    /// Limits: each of its rows is one row of that Read, in an order native
    /// defines (source order, sorted with ties by row, or a prefix).
    fn row_preserving_read(&self, mut relation: RelationId) -> Option<RelationId> {
        for _ in 0..=self.relations.len() {
            match &self.relations.get(&relation)?.kind {
                BoundRelationKind::Read { .. } => return Some(relation),
                BoundRelationKind::Filter { input, .. }
                | BoundRelationKind::Project { input, .. }
                | BoundRelationKind::Sort { input, .. }
                | BoundRelationKind::Limit { input, .. } => relation = *input,
                _ => return None,
            }
        }
        None
    }
}

/// `0x4 (Polygon)`: a family mask and its WKB family names.
pub(super) fn family_names(mask: u32) -> String {
    const NAMES: [&str; 7] = [
        "Point",
        "LineString",
        "Polygon",
        "MultiPoint",
        "MultiLineString",
        "MultiPolygon",
        "GeometryCollection",
    ];
    let names: Vec<&str> = NAMES
        .iter()
        .enumerate()
        .filter(|(bit, _)| mask & (1 << bit) != 0)
        .map(|(_, name)| *name)
        .collect();
    format!("{mask:#x} ({})", names.join("|"))
}

/// The Float8 AVERAGE aggregates of an Aggregate at lowered `position` whose
/// input order is defined (see [`Analysis::ordered_average`]), as (position,
/// ordinal).
pub(super) fn ordered_averages(
    analysis: &Analysis<'_>,
    position: usize,
    operation: &PhysicalOperation,
) -> Vec<(usize, u64)> {
    let PhysicalOperation::Aggregate {
        relation,
        input,
        keys,
        aggregates,
    } = operation
    else {
        return Vec::new();
    };
    // A point-hull compound keeps tolerance: under ORDERED its member side
    // table would stay one device-resident range, never partitioned or
    // spilled (aggregate-state.md).
    if analysis.hull_region(*relation).is_some() || !analysis.ordered_average(*input, keys) {
        return Vec::new();
    }
    aggregates
        .iter()
        .enumerate()
        .filter(|(_, aggregate)| {
            aggregate.kind() == PhysicalAggregateKind::Average
                && aggregate
                    .argument_type()
                    .is_some_and(|value_type| value_type.data == DataType::Float64)
        })
        .map(|(ordinal, _)| (position, ordinal as u64))
        .collect()
}

/// Descriptive KNN_JOIN parameters (all from the join records). `query` and
/// `target` name the inputs of the Reads each operand reads, comma-separated.
pub(super) fn knn_parameters(
    analysis: &Analysis<'_>,
    join: RelationId,
) -> BTreeMap<&'static str, String> {
    let Some(roles) = analysis.claimed_knn(join) else {
        return BTreeMap::new();
    };
    let operand_inputs = |operand: &KnnOperand| {
        let inputs: BTreeSet<String> = operand
            .reads()
            .into_iter()
            .map(|read| analysis.read_input(read))
            .collect();
        inputs.into_iter().collect::<Vec<_>>().join(",")
    };
    let (selection_key, selection_value) = match roles.selection {
        cugeo_geometry_plan::KnnSelection::FixedK(k) => ("k", k.to_string()),
        cugeo_geometry_plan::KnnSelection::AllMinimum { max_distance } => {
            ("all_minimum", format!("{max_distance:?}"))
        }
    };
    BTreeMap::from([
        (selection_key, selection_value),
        ("distance", "planar".to_owned()),
        ("query", operand_inputs(&roles.query_operand)),
        ("target", operand_inputs(&roles.target_operand)),
        (
            "query_side",
            super::joins::side_path(analysis, roles.query_input),
        ),
        (
            "target_side",
            super::joins::side_path(analysis, roles.target_input),
        ),
    ])
}
