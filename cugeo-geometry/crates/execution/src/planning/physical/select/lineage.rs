// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Relation-lineage facts for joins: conjuncts, the fields an expression
//! reads and which join input provides them, constant joins, relations
//! carrying PAIRS, constant-side Reads, the Read columns a constant reads,
//! constant work and row-side operands, and the Read a geometry operand
//! decodes. Facts only: it must not decide
//! families, stages or fusion.

use super::analysis::Analysis;
use super::relation_inputs;
use super::solver::Column;
use crate::data::c_abi::geometry_facts;
use cugeo_geometry_plan::{
    catalog::Operation, BoundExprKind, BoundRelation, BoundRelationKind, BoundRoot, DataType,
    FieldId, FieldLineage, JoinKind, Literal, OccurrenceId, RelationId,
};
use std::collections::{BTreeMap, BTreeSet};

impl Analysis<'_> {
    /// The conjuncts of a bound condition, in written order.
    pub(super) fn conjuncts(&self, condition: OccurrenceId) -> Vec<OccurrenceId> {
        let mut out = Vec::new();
        let mut pending = vec![condition];
        while let Some(occurrence) = pending.pop() {
            match self.call(occurrence) {
                Some((Operation::And, [a, b])) => {
                    pending.push(*b);
                    pending.push(*a);
                }
                _ => out.push(occurrence),
            }
        }
        out
    }

    pub(super) fn fields_read(&self, occurrence: OccurrenceId) -> BTreeSet<FieldId> {
        let mut fields = BTreeSet::new();
        let mut pending = vec![occurrence];
        while let Some(occurrence) = pending.pop() {
            match self.expression(occurrence).map(|e| &e.kind) {
                Some(BoundExprKind::Field { field }) => {
                    fields.insert(*field);
                }
                Some(BoundExprKind::Call { arguments, .. }) => pending.extend(arguments),
                _ => {}
            }
        }
        fields
    }

    pub(super) fn has_field(&self, relation: RelationId, field: FieldId) -> bool {
        self.relations
            .get(&relation)
            .is_some_and(|r| r.fields.iter().any(|f| f.field.id == field))
    }

    /// `Some(true)` when every field `occurrence` reads is a field of
    /// `left`, `Some(false)` when every one is of `right`.
    pub(super) fn input_side(
        &self,
        occurrence: OccurrenceId,
        left: RelationId,
        right: RelationId,
    ) -> Option<bool> {
        let fields = self.fields_read(occurrence);
        if fields.is_empty() {
            return None;
        }
        if fields.iter().all(|f| self.has_field(left, *f)) {
            Some(true)
        } else if fields.iter().all(|f| self.has_field(right, *f)) {
            Some(false)
        } else {
            None
        }
    }

    /// The relation a scalar occurrence is evaluated over per row.
    pub(super) fn row_relation(&self, occurrence: OccurrenceId) -> Option<RelationId> {
        match self.expression(occurrence).map(|e| &e.domain) {
            Some(cugeo_geometry_plan::EvaluationDomain::Rows { relation }) => Some(*relation),
            Some(cugeo_geometry_plan::EvaluationDomain::JoinPairs { join, .. }) => Some(*join),
            _ => None,
        }
    }

    /// A constant join's (row side, broadcast side): native broadcasts the
    /// right side when it is zero-or-one, else the left. The row side is a
    /// row side even when it is zero-or-one too. None for any other relation.
    pub(super) fn constant_join_sides(
        &self,
        relation: RelationId,
    ) -> Option<(RelationId, RelationId)> {
        match self.relations.get(&relation).map(|r| &r.kind) {
            Some(BoundRelationKind::Join { left, right, .. }) if self.constant_join(relation) => {
                Some(if self.zo(*right) {
                    (*left, *right)
                } else {
                    (*right, *left)
                })
            }
            _ => None,
        }
    }

    /// Whether `occurrence` is the literal TRUE.
    pub(super) fn true_literal(&self, occurrence: OccurrenceId) -> bool {
        matches!(
            self.expression(occurrence).map(|e| &e.kind),
            Some(BoundExprKind::Literal {
                value: Literal::Boolean(true)
            })
        )
    }

    /// Whether a join is a constant join (inner, TRUE, a zero-or-one side).
    pub(super) fn constant_join(&self, relation: RelationId) -> bool {
        match self.relations.get(&relation).map(|r| &r.kind) {
            Some(BoundRelationKind::Join {
                left,
                right,
                join: JoinKind::Inner,
                condition,
            }) => self.true_literal(*condition) && (self.zo(*left) || self.zo(*right)),
            _ => false,
        }
    }

    /// Whether `relation`'s rows are row-locally the PAIRS of a non-constant
    /// join, as native admission assigns the page role (`classify_stages`
    /// in `backends/cudf/src/stage_plan/stage_roles.cpp`): a pair
    /// join's output, kept through Filters, Projects and a constant join,
    /// whose output pages with its PAIRS side (native refuses a constant
    /// side over PAIRS outright), unless materialized. Every input that must be resident and
    /// unpaged (a region or KNN target side, a stream's join partner) and
    /// the chained-join Point evidence ask this one fact.
    pub(super) fn carries_pairs(&self, relation: RelationId) -> bool {
        // A materialized relation is delivered resident (materialize.rs).
        if self.materialized.contains(&relation) {
            return false;
        }
        match self.relations.get(&relation).map(|r| &r.kind) {
            Some(BoundRelationKind::Join { left, right, .. }) if self.constant_join(relation) => {
                self.carries_pairs(*left) || self.carries_pairs(*right)
            }
            Some(BoundRelationKind::Join { .. }) | Some(BoundRelationKind::KnnJoin { .. }) => true,
            Some(BoundRelationKind::Filter { input, .. })
            | Some(BoundRelationKind::Project { input, .. }) => self.carries_pairs(*input),
            _ => false,
        }
    }

    /// Whether `read` lies in the input closure of `relation`.
    pub(super) fn reads_under(&self, relation: RelationId, read: RelationId) -> bool {
        let mut pending = vec![relation];
        let mut seen = BTreeSet::new();
        while let Some(relation) = pending.pop() {
            if relation == read {
                return true;
            }
            if seen.insert(relation) {
                if let Some(bound) = self.relations.get(&relation) {
                    pending.extend(relation_inputs(&bound.kind));
                }
            }
        }
        false
    }

    /// Whether every consumer of `read` can take its rows as a stream, as the
    /// native stream contract admits them. The stream's rows flow through
    /// Filters, Projects and joins (the join's pairs move with the stream);
    /// a breaker (Aggregate, Sort, Limit) or a materialized relation ends the
    /// flow, as its output exists only once the stream is exhausted. They must not reach a SCALARIZE or
    /// a KNN target, and a join meeting them on one input must not read
    /// `read` on the other: that input is then the stream again (a CTE
    /// joined to itself) or waits for the stream's end (a breaker over it),
    /// while the join needs it resident throughout the stream. Nor may that
    /// other input be the PAIRS of another join ([`Self::carries_pairs`]): its pages
    /// then drive the join, which needs the stream's side resident.
    pub(super) fn streams_to_every_consumer(&self, read: RelationId) -> bool {
        let mut rows = BTreeSet::from([read]);
        let mut pending = vec![read];
        while let Some(relation) = pending.pop() {
            for consumer in self.consumer_relations.get(&relation).into_iter().flatten() {
                let Some(bound) = self.relations.get(consumer) else {
                    continue;
                };
                match &bound.kind {
                    BoundRelationKind::Scalarize { .. } => return false,
                    BoundRelationKind::KnnJoin { right, .. } if *right == relation => return false,
                    BoundRelationKind::Join { left, right, .. }
                    | BoundRelationKind::KnnJoin { left, right, .. } => {
                        let other = if *left == relation { *right } else { *left };
                        if self.reads_under(other, read) || self.carries_pairs(other) {
                            return false;
                        }
                    }
                    BoundRelationKind::Filter { .. } | BoundRelationKind::Project { .. } => {}
                    _ => continue,
                }
                // A materialized relation collects the stream like a breaker.
                if self.materialized.contains(consumer) {
                    continue;
                }
                if rows.insert(*consumer) {
                    pending.push(*consumer);
                }
            }
        }
        true
    }

    /// Whether a Read's rows reach a SCALARIZE or the broadcast side of a
    /// CONSTANT_JOIN: a delivery fact of the relation (its source is
    /// resident, never streamed). Which of its columns the constant reads is
    /// the per-column fact [`Self::constant_column`].
    pub(super) fn constant_side(&self, read: RelationId) -> bool {
        self.constant_relations.contains(&read)
    }

    /// Whether a constant reads Read column `column`. Unless row-side work
    /// decides its family, it is decoded with the family-discovering decode
    /// (`Any`).
    pub(super) fn constant_column(&self, column: &Column) -> bool {
        self.constant_columns.contains(column)
    }

    /// Whether only constants read `column`: no row-side work takes it as an
    /// operand, so it has no per-row family and no per-row operand.
    pub(super) fn constant_only_column(&self, column: &Column) -> bool {
        self.constant_column(column) && !self.row_operands.contains(column)
    }

    /// [`Self::scalar_fields`] of `relation`, from its inputs'.
    pub(super) fn compute_scalar_fields(&self, relation: &BoundRelation) -> BTreeSet<FieldId> {
        let of = |input: &RelationId| self.scalar_fields.get(input).cloned().unwrap_or_default();
        let all = |input: &RelationId| -> BTreeSet<FieldId> {
            self.relations
                .get(input)
                .into_iter()
                .flat_map(|r| r.fields.iter().map(|f| f.field.id))
                .collect()
        };
        if let Some(fields) = self.join_constant_fields(relation, &self.scalar_fields, true) {
            return fields;
        }
        match &relation.kind {
            BoundRelationKind::Scalarize { input } => all(input),
            BoundRelationKind::Filter { input, .. }
            | BoundRelationKind::Sort { input, .. }
            | BoundRelationKind::Limit { input, .. } => of(input),
            BoundRelationKind::Project { input, .. } => {
                let scalar = of(input);
                relation
                    .fields
                    .iter()
                    .filter(|field| match &field.lineage {
                        FieldLineage::Expression { occurrence } => {
                            let read = self.fields_read(*occurrence);
                            !read.is_empty() && read.is_subset(&scalar)
                        }
                        FieldLineage::Input { .. } => scalar.contains(&field.field.id),
                        _ => false,
                    })
                    .map(|field| field.field.id)
                    .collect()
            }
            _ => BTreeSet::new(),
        }
    }

    /// Broadcast facts crossing a join. A zero-or-one pair side supplies row
    /// operands, including its projected literals. A LEFT pair join's right
    /// side can be NULL-extended in the output, so its output facts require
    /// a zero-or-one join. Its ON condition reads the pairs before extension.
    pub(super) fn join_constant_fields(
        &self,
        relation: &BoundRelation,
        fields: &BTreeMap<RelationId, BTreeSet<FieldId>>,
        null_extend: bool,
    ) -> Option<BTreeSet<FieldId>> {
        let of = |input: RelationId| fields.get(&input).cloned().unwrap_or_default();
        if let Some((rows, broadcast)) = self.constant_join_sides(relation.id) {
            let mut set = of(rows);
            set.extend(self.relations[&broadcast].fields.iter().map(|f| f.field.id));
            return Some(set);
        }
        let (left, right) = match relation.kind {
            BoundRelationKind::Join { left, right, .. }
            | BoundRelationKind::KnnJoin { left, right, .. } => (left, right),
            _ => return None,
        };
        let mut set = BTreeSet::new();
        if !self.zo(left) {
            set.extend(of(left));
        }
        let null_extended = null_extend
            && matches!(
                relation.kind,
                BoundRelationKind::Join {
                    join: JoinKind::Left,
                    ..
                }
            )
            && !self.zo(relation.id);
        if !self.zo(right) && !null_extended {
            set.extend(of(right));
        }
        Some(set)
    }

    /// A field's broadcast fact in its evaluation domain. Join-pair reads
    /// precede NULL extension; reads of the join output include that extension.
    pub(super) fn constant_field(
        &self,
        occurrence: OccurrenceId,
        relation: RelationId,
        field: FieldId,
        fields: &BTreeMap<RelationId, BTreeSet<FieldId>>,
    ) -> bool {
        if matches!(
            self.expression(occurrence).map(|e| &e.domain),
            Some(cugeo_geometry_plan::EvaluationDomain::JoinPairs { join, .. }) if *join == relation
        ) {
            return self
                .relations
                .get(&relation)
                .and_then(|join| self.join_constant_fields(join, fields, false))
                .is_some_and(|set| set.contains(&field));
        }
        fields
            .get(&relation)
            .is_some_and(|set| set.contains(&field))
    }

    /// The expressions a relation evaluates directly (not their arguments).
    fn relation_expressions(relation: &BoundRelation) -> Vec<OccurrenceId> {
        match &relation.kind {
            BoundRelationKind::Project { expressions, .. } => expressions.clone(),
            BoundRelationKind::Filter { condition, .. }
            | BoundRelationKind::Join { condition, .. } => vec![*condition],
            BoundRelationKind::KnnJoin { query, target, .. } => vec![*query, *target],
            BoundRelationKind::Aggregate {
                keys, aggregates, ..
            } => keys
                .iter()
                .copied()
                .chain(aggregates.iter().filter_map(|a| a.argument))
                .collect(),
            BoundRelationKind::Sort { keys, .. } => keys.iter().map(|k| k.expression).collect(),
            _ => Vec::new(),
        }
    }

    /// The inputs of `relation` whose rows feed a constant: a SCALARIZE's
    /// input, a CONSTANT_JOIN's broadcast side.
    fn constant_sources(&self, relation: &BoundRelation) -> Vec<RelationId> {
        match relation.kind {
            BoundRelationKind::Scalarize { input } => vec![input],
            _ => self
                .constant_join_sides(relation.id)
                .map(|(_, broadcast)| broadcast)
                .into_iter()
                .collect(),
        }
    }

    /// Computes [`Self::constant_relations`] and [`Self::constant_columns`]
    /// by demand from each constant source (a SCALARIZE input, the
    /// broadcast side of a CONSTANT_JOIN), whose every field the constant
    /// reads, down to the Reads. A relation under a source demands the input
    /// fields that carry its demanded fields (a Project only the lineage of
    /// its demanded outputs) and every field that decides its rows or groups
    /// (filter, join and KNN conditions, sort and grouping keys, aggregate
    /// arguments). Normalize dropped every output no consumer reads (an
    /// unread `ST_Y` is never evaluated), so a Project's demanded outputs are
    /// all its constant work. So a geometry column only a row-side consumer
    /// of a shared Read uses keeps its per-row facts, while the shared Read
    /// is resident.
    ///
    /// It also records [`Self::constant_work`] (the expressions of the
    /// relations whose rows reach the result only through constant sources)
    /// and [`Self::row_operands`] (the columns the remaining calls and KNN
    /// joins take as operands). A column in both a constant's demand and the
    /// row operands is decoded once, with the family the row side decides,
    /// and constants read that decode.
    pub(super) fn compute_constant_demand(&mut self) {
        let graph = self.plan.graph();
        // Relations whose rows reach the result other than through a
        // constant source.
        let mut row_side = BTreeSet::new();
        let mut pending: Vec<RelationId> = match &graph.root {
            BoundRoot::Relation { relation } => vec![*relation],
            BoundRoot::Evaluate { .. } => Vec::new(),
        };
        while let Some(relation) = pending.pop() {
            if !row_side.insert(relation) {
                continue;
            }
            let Some(bound) = self.relations.get(&relation) else {
                continue;
            };
            let sources = self.constant_sources(bound);
            pending.extend(
                relation_inputs(&bound.kind)
                    .into_iter()
                    .filter(|input| !sources.contains(input)),
            );
        }
        let mut demand: BTreeMap<RelationId, BTreeSet<FieldId>> = BTreeMap::new();
        let mut pending = Vec::new();
        for relation in &graph.relations {
            for source in self.constant_sources(relation) {
                let fields = self
                    .relations
                    .get(&source)
                    .into_iter()
                    .flat_map(|bound| bound.fields.iter().map(|f| f.field.id));
                demand.entry(source).or_default().extend(fields);
                pending.push(source);
            }
        }
        // Demand only grows, so this reaches a fixpoint in any relation order.
        while let Some(id) = pending.pop() {
            let Some(relation) = self.relations.get(&id) else {
                continue;
            };
            let mut fields = demand.get(&id).cloned().unwrap_or_default();
            let mut deciding = Vec::new();
            match &relation.kind {
                BoundRelationKind::Project { .. } => {
                    deciding.extend(relation.fields.iter().filter_map(
                        |field| match field.lineage {
                            FieldLineage::Expression { occurrence }
                                if fields.contains(&field.field.id) =>
                            {
                                Some(occurrence)
                            }
                            _ => None,
                        },
                    ))
                }
                BoundRelationKind::Filter { condition, .. }
                | BoundRelationKind::Join { condition, .. } => deciding.push(*condition),
                BoundRelationKind::KnnJoin { query, target, .. } => {
                    deciding.extend([*query, *target])
                }
                BoundRelationKind::Aggregate {
                    keys, aggregates, ..
                } => {
                    deciding.extend(keys);
                    deciding.extend(aggregates.iter().filter_map(|a| a.argument));
                }
                BoundRelationKind::Sort { keys, .. } => {
                    deciding.extend(keys.iter().map(|key| key.expression))
                }
                _ => {}
            }
            for occurrence in deciding {
                fields.extend(self.fields_read(occurrence));
            }
            for input in relation_inputs(&relation.kind) {
                let first = !demand.contains_key(&input);
                let wanted = demand.entry(input).or_default();
                let before = wanted.len();
                wanted.extend(
                    fields
                        .iter()
                        .copied()
                        .filter(|field| self.has_field(input, *field)),
                );
                if first || wanted.len() != before {
                    pending.push(input);
                }
            }
        }
        // Constant work: every expression of a relation whose rows reach
        // the result only through constant sources, with its arguments.
        let mut work: Vec<OccurrenceId> = graph
            .relations
            .iter()
            .filter(|relation| !row_side.contains(&relation.id))
            .flat_map(Self::relation_expressions)
            .collect();
        while let Some(occurrence) = work.pop() {
            if self.constant_work.insert(occurrence) {
                if let Some(BoundExprKind::Call { arguments, .. }) =
                    self.expression(occurrence).map(|e| &e.kind)
                {
                    work.extend(arguments);
                }
            }
        }
        // Row-side operands: the per-row operands (call arguments, KNN
        // operands, aggregate arguments) that are no constant work.
        let mut operands: Vec<OccurrenceId> = graph
            .expressions
            .iter()
            .filter_map(|e| match &e.kind {
                BoundExprKind::Call { arguments, .. } => Some(arguments.clone()),
                _ => None,
            })
            .flatten()
            .collect();
        operands.extend(graph.relations.iter().flat_map(|r| match &r.kind {
            BoundRelationKind::KnnJoin { query, target, .. } => vec![*query, *target],
            BoundRelationKind::Aggregate { aggregates, .. } => {
                aggregates.iter().filter_map(|a| a.argument).collect()
            }
            _ => Vec::new(),
        }));
        self.row_operands = operands
            .into_iter()
            .filter(|operand| self.row_operand(*operand))
            .filter_map(|operand| self.operand_read(operand))
            .collect();
        self.constant_columns = graph
            .relations
            .iter()
            .filter(|r| matches!(r.kind, BoundRelationKind::Read { .. }))
            .flat_map(|r| {
                demand
                    .get(&r.id)
                    .into_iter()
                    .flatten()
                    .map(move |field| (r.id, *field))
            })
            .collect();
        self.constant_relations = demand.into_keys().collect();
    }

    /// The Read a geometry operand decodes per row: a decoded source column
    /// that row-side work reads, from an operand that is no constant work. A
    /// column a constant also reads is still a per-row operand of the row
    /// side (its rows are decoded once, with the row side's family). A
    /// zero-or-one relation joined by a spatial join (e.g. `LIMIT 1` under
    /// Q4) is still a row side.
    pub(super) fn row_read(&self, occurrence: OccurrenceId) -> Option<RelationId> {
        self.row_column(occurrence).map(|(read, _)| read)
    }

    /// [`Self::row_read`] with the decoded column.
    pub(super) fn row_column(&self, occurrence: OccurrenceId) -> Option<Column> {
        if !self.row_operand(occurrence) {
            return None;
        }
        let column = self.operand_read(occurrence)?;
        (!self.constant_only_column(&column)).then_some(column)
    }

    /// Whether `occurrence` is a row-side operand: no constant work, and not
    /// a constant source's value where it is evaluated (a scalar subquery's
    /// geometry is a constant, whichever column it reads; a zero-or-one side
    /// of a spatial join is still a row side).
    fn row_operand(&self, occurrence: OccurrenceId) -> bool {
        if self.constant_work.contains(&occurrence) {
            return false;
        }
        let read = self.fields_read(occurrence);
        !self.row_relation(occurrence).is_some_and(|relation| {
            !read.is_empty()
                && read.iter().all(|field| {
                    self.constant_field(occurrence, relation, *field, &self.scalar_fields)
                })
        })
    }

    /// The Reads a per-row expression computes from: a row-side operand
    /// (no constant work) every field of which, followed through Projects'
    /// expressions, is a field of a Read under `input`; it reads at least
    /// one. None when a field it reads is an Aggregate's (a group key
    /// included), a window's or any other non-Project relation's output.
    pub(super) fn per_row_reads(
        &self,
        occurrence: OccurrenceId,
        input: RelationId,
    ) -> Option<BTreeSet<RelationId>> {
        if !self.row_operand(occurrence) {
            return None;
        }
        let mut reads = BTreeSet::new();
        let mut pending = vec![occurrence];
        let mut seen = BTreeSet::new();
        while let Some(occurrence) = pending.pop() {
            if !seen.insert(occurrence) {
                continue;
            }
            let field = match &self.expression(occurrence)?.kind {
                BoundExprKind::Call { arguments, .. } => {
                    pending.extend(arguments);
                    continue;
                }
                BoundExprKind::Field { field } => *field,
                _ => continue,
            };
            let mut defining = self.relations.values().filter_map(|relation| {
                let output = relation.fields.iter().find(|f| f.field.id == field)?;
                Some((relation, &output.lineage))
            });
            if let Some((read, _)) = defining
                .clone()
                .find(|(relation, _)| matches!(relation.kind, BoundRelationKind::Read { .. }))
            {
                if !self.reads_under(input, read.id) {
                    return None;
                }
                reads.insert(read.id);
                continue;
            }
            let projected =
                defining.find_map(|(relation, lineage)| match (&relation.kind, lineage) {
                    (
                        BoundRelationKind::Project { .. },
                        FieldLineage::Expression { occurrence },
                    ) => Some(*occurrence),
                    _ => None,
                })?;
            pending.push(projected);
        }
        (!reads.is_empty()).then_some(reads)
    }

    /// The Read and Read field a geometry operand decodes.
    pub(super) fn operand_read(&self, occurrence: OccurrenceId) -> Option<Column> {
        let (read, field) = self.decoded_source(occurrence, 0)?;
        self.has_field(read, field).then_some((read, field))
    }

    /// The decoded columns whose rows a geometry operand holds: its
    /// [`Self::operand_read`], or the operands' of a geometry CASE (its arms)
    /// or COALESCE (whose rows are its operands' rows), followed through
    /// projected fields and nesting.
    pub(super) fn operand_sources(&self, occurrence: OccurrenceId) -> BTreeSet<Column> {
        let mut sources = BTreeSet::new();
        let mut pending = vec![occurrence];
        let mut seen = BTreeSet::new();
        while let Some(occurrence) = pending.pop() {
            if !seen.insert(occurrence) {
                continue;
            }
            if let Some(column) = self.operand_read(occurrence) {
                sources.insert(column);
                continue;
            }
            if let Some(rows) = self.passed_rows(occurrence) {
                pending.extend(rows);
                continue;
            }
            if let Some(BoundExprKind::Field { field }) =
                self.expression(occurrence).map(|e| &e.kind)
            {
                pending.extend(self.relations.values().flat_map(|relation| {
                    relation.fields.iter().filter_map(|f| match f.lineage {
                        FieldLineage::Expression { occurrence } if f.field.id == *field => {
                            Some(occurrence)
                        }
                        _ => None,
                    })
                }));
            }
        }
        sources
    }

    /// Arguments whose rows a call returns, with only the SRID changed for
    /// ST_SetSRID: its operand, a geometry CASE's arms or COALESCE's operands.
    pub(super) fn passed_rows(&self, occurrence: OccurrenceId) -> Option<&[OccurrenceId]> {
        let (operation, arguments) = self.call(occurrence)?;
        match operation {
            Operation::SetSrid => Some(&arguments[..1]),
            Operation::CaseWhen | Operation::Coalesce
                if self
                    .expression(occurrence)
                    .is_some_and(|e| matches!(e.value_type.data, DataType::Geometry(_))) =>
            {
                Some(&arguments[usize::from(operation == Operation::CaseWhen)..])
            }
            _ => None,
        }
    }

    /// Expression dependencies, following calls and projected field lineage.
    pub(super) fn expression_dependencies(
        &self,
        occurrence: OccurrenceId,
    ) -> BTreeSet<OccurrenceId> {
        let mut pending = vec![occurrence];
        let mut seen = BTreeSet::new();
        while let Some(occurrence) = pending.pop() {
            if !seen.insert(occurrence) {
                continue;
            }
            match self.expression(occurrence).map(|e| &e.kind) {
                Some(BoundExprKind::Call { arguments, .. }) => pending.extend(arguments),
                Some(BoundExprKind::Field { field }) => {
                    for relation in self.relations.values() {
                        for output in &relation.fields {
                            if output.field.id == *field {
                                if let FieldLineage::Expression { occurrence } = output.lineage {
                                    pending.push(occurrence);
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        seen
    }

    /// Actual decoded source dependencies, including projected expressions.
    pub(super) fn decode_dependencies(&self, occurrence: OccurrenceId) -> BTreeSet<Column> {
        self.expression_dependencies(occurrence)
            .into_iter()
            .filter_map(|occurrence| self.operand_read(occurrence))
            .collect()
    }

    /// The source column name of a Read field, as the input spells it.
    pub(super) fn column_name(&self, (read, field): &Column) -> String {
        self.relations
            .get(read)
            .and_then(|relation| relation.fields.iter().find(|f| f.field.id == *field))
            .map(|f| f.field.name.clone())
            .unwrap_or_default()
    }

    /// The input and source field a Read field reads: two Reads of one input
    /// decode one source column exactly when these agree.
    pub(super) fn source_column(&self, (read, field): &Column) -> Option<(String, FieldId)> {
        let relation = self.relations.get(read)?;
        match &relation
            .fields
            .iter()
            .find(|f| f.field.id == *field)?
            .lineage
        {
            FieldLineage::Input { input, field } => Some((input.clone(), *field)),
            _ => None,
        }
    }

    /// The Read column's canonical geometry families, or its declared
    /// GeoParquet families when it carries physical WKB.
    pub(super) fn declared_mask(&self, column: &Column) -> Option<u32> {
        let field = &self
            .relations
            .get(&column.0)?
            .fields
            .iter()
            .find(|f| f.field.id == column.1)?
            .field;
        if matches!(
            field.value_type.data,
            DataType::Geometry(_) | DataType::Geography(_)
        ) {
            return geometry_facts(&field.value_type).map(|(mask, _, _)| mask);
        }
        self.hints
            .get(&(self.read_input(column.0), self.column_name(column)))
            .copied()
    }

    /// The observed family of a Read column, if its data was observed.
    pub(super) fn observed_family(&self, column: &Column) -> Option<super::ObservedFamily> {
        self.observed
            .get(&(self.read_input(column.0), self.column_name(column)))
            .copied()
    }

    pub(super) fn read_input(&self, read: RelationId) -> String {
        match self.relations.get(&read).map(|r| &r.kind) {
            Some(BoundRelationKind::Read { input, .. }) => input.clone(),
            _ => format!("relation {}", read.0),
        }
    }
}
