// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Rewrites may narrow row demand without cloning shared relations or
//! changing conjunct order or NULL behavior. Errors surface only where the
//! result depends on the erroring value. Rebinding derives the result
//! types, requirements and lineage.

use crate::{
    catalog::Operation,
    diagnostic::{Diagnostic, DiagnosticCode},
    dto::*,
    evidence::Dependency,
    plan::*,
};
mod constants;
mod demand;
mod filters;
mod float8;
mod integer;
mod merge;
mod modifiers;
mod narrowing;
mod outputs;
mod placement;
mod reads;
mod srid;

use std::collections::{BTreeMap, BTreeSet};

/// Rewrite `input`, bound as `graph`, or return `None` at a fixed point.
pub(crate) fn rewrite(
    input: &NormalizedPlan,
    graph: &PlanGraph,
) -> Result<Option<NormalizedPlan>, Diagnostic> {
    let facts = Facts::new(input, graph);
    let mut plan = input.clone();
    let identities: BTreeMap<_, _> = input
        .expressions
        .iter()
        .filter_map(|expression| {
            let ExprKind::Call {
                operation,
                arguments,
            } = &expression.kind
            else {
                return None;
            };
            if operation != Operation::GeomFromWkb.id() {
                return None;
            }
            facts
                .agreed(expression.id, |occurrence| {
                    let BoundExprKind::Call { overload, .. } = &occurrence.kind else {
                        return None;
                    };
                    (overload == "geometry_identity").then_some(arguments[0])
                })
                .map(|argument| (expression.id, argument))
        })
        .collect();
    // Rebind changed fields and fresh identifiers before reading bound facts again.
    if !identities.is_empty() {
        for expression in &mut plan.expressions {
            if let Some(argument) = identities.get(&expression.id) {
                expression.kind = input
                    .expressions
                    .iter()
                    .find(|e| e.id == *argument)
                    .expect("bound identity operand")
                    .kind
                    .clone();
            }
        }
        prune_expressions(&mut plan);
        return Ok(Some(plan));
    }
    if reads::narrow_reads(&mut plan, graph) {
        prune_expressions(&mut plan);
        return Ok(Some(plan));
    }
    if outputs::drop_unread_outputs(&mut plan, graph) {
        prune_expressions(&mut plan);
        return Ok(Some(plan));
    }
    if modifiers::fold_filters(&mut plan, graph) || modifiers::group_distinct(&mut plan, graph) {
        prune_expressions(&mut plan);
        return Ok(Some(plan));
    }
    let mut changed = right_to_left(&mut plan, graph);
    changed |= transform_identities(&mut plan, &facts);
    changed |= srid::label_decodes(&mut plan, &facts);
    changed |= fold_constructors(&mut plan, &facts);
    changed |= order_operands(&mut plan, &facts);
    changed |= converse_within(&mut plan);
    changed |= count_constant(&mut plan, &facts);
    if !changed {
        changed = placement::place_conjuncts(&mut plan, &facts);
    }
    if !changed {
        changed = placement::place_project_guard(&mut plan, &facts);
    }
    if !changed {
        changed = narrowing::narrow_left_breakers(&mut plan, graph);
    }
    if !changed {
        changed = merge::merge_projects(&mut plan, graph);
    }
    if !changed {
        changed = filters::merge_filters(&mut plan);
    }
    if !changed {
        return Ok(None);
    }
    prune_expressions(&mut plan);
    Ok(Some(plan))
}

struct Facts<'a> {
    graph: &'a PlanGraph,
    relations: BTreeMap<RelationId, &'a BoundRelation>,
    /// Bound occurrences of each intent expression.
    occurrences: BTreeMap<ExprId, Vec<&'a BoundExpression>>,
    shared: BTreeSet<RelationId>,
}

impl<'a> Facts<'a> {
    fn new(input: &NormalizedPlan, graph: &'a PlanGraph) -> Self {
        let mut consumers = BTreeMap::<RelationId, usize>::new();
        for relation in &input.relations {
            for source in relation.kind.inputs() {
                *consumers.entry(source).or_default() += 1;
            }
        }
        match &input.root {
            Root::Relation { relation } => *consumers.entry(*relation).or_default() += 1,
            Root::Evaluate { left, right, .. } => {
                for source in left.iter().chain(right) {
                    *consumers.entry(*source).or_default() += 1;
                }
            }
        }
        let mut occurrences: BTreeMap<ExprId, Vec<&BoundExpression>> = BTreeMap::new();
        for expression in &graph.expressions {
            occurrences
                .entry(expression.origin)
                .or_default()
                .push(expression);
        }
        Self {
            graph,
            relations: graph.relations.iter().map(|r| (r.id, r)).collect(),
            occurrences,
            shared: consumers
                .into_iter()
                .filter_map(|(id, count)| (count > 1).then_some(id))
                .collect(),
        }
    }

    fn expression(&self, id: OccurrenceId) -> &'a BoundExpression {
        &self.graph.expressions[id.0 as usize]
    }

    /// The one decision every occurrence of `id` agrees on, if any.
    fn agreed<T: PartialEq>(
        &self,
        id: ExprId,
        decide: impl Fn(&'a BoundExpression) -> Option<T>,
    ) -> Option<T> {
        let occurrences = self.occurrences.get(&id)?;
        let first = decide(occurrences.first()?)?;
        occurrences[1..]
            .iter()
            .all(|occurrence| decide(occurrence).as_ref() == Some(&first))
            .then_some(first)
    }

    /// No row field contributes: a literal, a parameter, or a call over them.
    fn constant(&self, id: OccurrenceId) -> bool {
        !self
            .expression(id)
            .dependencies
            .iter()
            .any(|dependency| matches!(dependency, Dependency::Field { .. }))
    }

    /// A constant, or an operand whose every field is provided by a relation
    /// of at most one row within its evaluation domain (a scalar subquery, a
    /// `LIMIT 1` or keyless-aggregate derived table).
    fn constant_or_single_row(&self, id: OccurrenceId) -> bool {
        let expression = self.expression(id);
        // The operand's own field references, which its evaluation domain
        // provides (dependencies also carry upstream lineage fields).
        let mut pending = vec![id];
        while let Some(id) = pending.pop() {
            match &self.expression(id).kind {
                BoundExprKind::Field { field } => {
                    if !self.single_row_field(&expression.domain, *field) {
                        return false;
                    }
                }
                BoundExprKind::Call { arguments, .. } => pending.extend(arguments),
                BoundExprKind::Literal { .. } | BoundExprKind::Parameter { .. } => {}
            }
        }
        true
    }

    fn single_row_field(&self, domain: &EvaluationDomain, field: FieldId) -> bool {
        let inputs: Vec<RelationId> = match domain {
            EvaluationDomain::Rows { relation } => vec![*relation],
            EvaluationDomain::JoinPairs { left, right, .. } => vec![*left, *right],
            EvaluationDomain::Pair { left, right, .. } => {
                left.iter().chain(right.iter()).copied().collect()
            }
            EvaluationDomain::Scalar => vec![],
        };
        inputs
            .into_iter()
            .find(|relation| self.has_field(*relation, field))
            .is_some_and(|relation| self.provided_by_single_row(relation, field))
    }

    fn has_field(&self, relation: RelationId, field: FieldId) -> bool {
        self.relations[&relation]
            .fields
            .iter()
            .any(|candidate| candidate.field.id == field)
    }

    /// Whether `field` of `relation` passes through a relation of at most one
    /// row on its way from where it is defined.
    fn provided_by_single_row(&self, mut relation: RelationId, field: FieldId) -> bool {
        loop {
            if self.at_most_one_row(relation) {
                return true;
            }
            relation = match &self.relations[&relation].kind {
                BoundRelationKind::Filter { input, .. }
                | BoundRelationKind::Sort { input, .. }
                | BoundRelationKind::Limit { input, .. } => *input,
                BoundRelationKind::Join { left, right, .. }
                | BoundRelationKind::KnnJoin { left, right, .. } => {
                    if self.has_field(*left, field) {
                        *left
                    } else {
                        *right
                    }
                }
                _ => return false,
            };
        }
    }

    fn at_most_one_row(&self, relation: RelationId) -> bool {
        let mut pending = vec![relation];
        while let Some(relation) = pending.pop() {
            match &self.relations[&relation].kind {
                BoundRelationKind::Unit | BoundRelationKind::Scalarize { .. } => {}
                BoundRelationKind::Limit { count, .. } if *count <= 1 => {}
                BoundRelationKind::Aggregate { keys, .. } if keys.is_empty() => {}
                BoundRelationKind::Project { input, .. }
                | BoundRelationKind::Filter { input, .. }
                | BoundRelationKind::Sort { input, .. }
                | BoundRelationKind::Limit { input, .. } => pending.push(*input),
                BoundRelationKind::Join { left, right, .. } => {
                    pending.extend([*left, *right]);
                }
                _ => return false,
            }
        }
        true
    }
}

fn right_to_left(plan: &mut NormalizedPlan, graph: &PlanGraph) -> bool {
    let mut changed = false;
    let mut fresh = Fresh::new(plan);
    for index in 0..plan.relations.len() {
        let RelationKind::Join {
            left,
            right,
            join: JoinKind::Right,
            condition,
        } = plan.relations[index].kind
        else {
            continue;
        };
        let id = plan.relations[index].id;
        plan.relations[index].kind = RelationKind::Join {
            left: right,
            right: left,
            join: JoinKind::Left,
            condition,
        };
        changed = true;
        // Consumers address fields by identity, so only the result observes
        // the join's column order: through relations that keep their input's
        // columns in order (Filter, Sort, Limit, Scalarize) or concatenate
        // them (Join, KnnJoin). A Project, Aggregate or Evaluate root names
        // its columns itself.
        let Root::Relation { relation: root } = plan.root else {
            continue;
        };
        let mut pending = vec![root];
        let mut visited = BTreeSet::new();
        let mut observed = false;
        while let Some(cursor) = pending.pop() {
            if cursor == id {
                observed = true;
                break;
            }
            if !visited.insert(cursor) {
                continue;
            }
            match plan
                .relations
                .iter()
                .find(|r| r.id == cursor)
                .map(|r| &r.kind)
            {
                Some(
                    RelationKind::Filter { input, .. }
                    | RelationKind::Sort { input, .. }
                    | RelationKind::Limit { input, .. }
                    | RelationKind::Scalarize { input },
                ) => pending.push(*input),
                Some(
                    RelationKind::Join { left, right, .. }
                    | RelationKind::KnnJoin { left, right, .. },
                ) => pending.extend([*left, *right]),
                _ => {}
            }
        }
        if !observed {
            continue;
        }
        // Restore the root's bound column order. The root is still an
        // intent relation of `graph`: once a Project is placed above it, no
        // later RIGHT join is observed through that Project.
        let bound = graph
            .relations
            .iter()
            .find(|r| r.id == root)
            .expect("every intent relation is bound");
        let mut expressions = Vec::with_capacity(bound.fields.len());
        for field in &bound.fields {
            let expression = fresh.expression();
            plan.expressions.push(Expression {
                id: expression,
                kind: ExprKind::Field {
                    reference: FieldRef::Id {
                        field: field.field.id,
                    },
                },
                presentation: Presentation::default(),
            });
            expressions.push(NamedExpr {
                output: fresh.field(),
                name: field.field.name.clone(),
                expression,
            });
        }
        let project = fresh.relation();
        plan.relations.push(Relation {
            literal_boundary: false,
            id: project,
            kind: RelationKind::Project {
                input: root,
                expressions,
            },
            presentation: Presentation::default(),
        });
        plan.root = Root::Relation { relation: project };
    }
    changed
}

fn fold_constructors(plan: &mut NormalizedPlan, facts: &Facts) -> bool {
    // Occurrence ids are assigned children first, so one ascending pass sees
    // every folded argument before its consumer.
    let mut folded: BTreeMap<OccurrenceId, (Literal, ValueType)> = BTreeMap::new();
    for occurrence in &facts.graph.expressions {
        if let Some(Ok(value)) = fold(occurrence, facts, &folded) {
            folded.insert(occurrence.id, value);
        }
    }
    // What a constant condition leaves unevaluated is not folded at all.
    let unfolded = float8::unfolded(facts, &folded);
    folded.retain(|id, _| !unfolded.contains(id));
    let mut changed = false;
    for expression in &mut plan.expressions {
        if let ExprKind::Call {
            operation,
            arguments,
        } = &mut expression.kind
        {
            if operation == Operation::Buffer.id()
                && arguments.len() == 3
                && facts
                    .agreed(expression.id, |occurrence| {
                        let BoundExprKind::Call { arguments, .. } = &occurrence.kind else {
                            return None;
                        };
                        matches!(
                            facts.expression(arguments[2]).kind,
                            BoundExprKind::Literal {
                                value: Literal::Int32(8)
                            }
                        )
                        .then_some(())
                    })
                    .is_some()
            {
                arguments.pop();
                changed = true;
            }
        }
        if !matches!(expression.kind, ExprKind::Call { .. }) {
            continue;
        }
        if let Some((value, value_type)) = facts.agreed(expression.id, |occurrence| {
            folded.get(&occurrence.id).cloned()
        }) {
            expression.kind = ExprKind::Literal { value, value_type };
            changed = true;
        }
    }
    changed
}

/// The literal one occurrence folds to, or the error folding it raises.
type Fold = Result<(Literal, ValueType), (Operation, DiagnosticCode, &'static str)>;

fn fold(
    occurrence: &BoundExpression,
    facts: &Facts,
    folded: &BTreeMap<OccurrenceId, (Literal, ValueType)>,
) -> Option<Fold> {
    let BoundExprKind::Call {
        operation,
        arguments,
        ..
    } = &occurrence.kind
    else {
        return None;
    };
    if let Some(value) = integer::fold(occurrence, *operation, arguments, facts, folded) {
        return Some(value);
    }
    if matches!(
        operation,
        Operation::Add
            | Operation::Subtract
            | Operation::Multiply
            | Operation::Divide
            | Operation::NullIf
    ) && occurrence.value_type.data == DataType::Float64
    {
        let float = |id: OccurrenceId| match folded.get(&id) {
            Some((Literal::Float64(bits), _)) => Some(Some(f64::from_bits(*bits))),
            Some((Literal::Null, _)) => Some(None),
            Some(_) => None,
            None => constants::constant_float(facts, id),
        };
        return float8::fold_arithmetic(*operation, arguments, float).map(|value| match value {
            Ok(Some(value)) => Ok((Literal::Float64(value.to_bits()), ValueType::float64(false))),
            Ok(None) => Ok((Literal::Null, ValueType::float64(true))),
            Err((code, error)) => Err((*operation, code, error)),
        });
    }
    fold_constant(occurrence, facts, folded).map(Ok)
}

fn fold_constant(
    occurrence: &BoundExpression,
    facts: &Facts,
    folded: &BTreeMap<OccurrenceId, (Literal, ValueType)>,
) -> Option<(Literal, ValueType)> {
    let BoundExprKind::Call {
        operation,
        arguments,
        ..
    } = &occurrence.kind
    else {
        return None;
    };
    let literal = |id: OccurrenceId| -> Option<(Literal, ValueType)> {
        folded.get(&id).cloned().or_else(|| {
            constants::literal(facts, id).map(|(value, ty)| (value.into_owned(), ty.clone()))
        })
    };
    let null =
        |families: BTreeSet<Family>| Some((Literal::Null, ValueType::geometry(families, true)));
    let wkt = |text: String| {
        let value_type = geometry_wkt_literal_type(&text)?;
        Some((Literal::GeometryWkt { text }, value_type))
    };
    match operation {
        Operation::MakePoint | Operation::MakeEnvelope => {
            let family = if *operation == Operation::MakePoint {
                Family::Point
            } else {
                Family::Polygon
            };
            let mut ordinates = Vec::with_capacity(arguments.len());
            for argument in arguments {
                match constants::constant_float(facts, *argument)? {
                    Some(value) => ordinates.push(value),
                    None => return null([family].into()),
                }
            }
            if *operation == Operation::MakePoint {
                wkt(format!("POINT ({} {})", ordinates[0], ordinates[1]))
            } else {
                // ST_MakeEnvelope keeps argument order:
                // (x1 y1, x1 y2, x2 y2, x2 y1, x1 y1).
                let [x1, y1, x2, y2] = ordinates[..] else {
                    return None;
                };
                wkt(format!(
                    "POLYGON (({x1} {y1}, {x1} {y2}, {x2} {y2}, {x2} {y1}, {x1} {y1}))"
                ))
            }
        }
        Operation::Transform
        | Operation::ToGeography
        | Operation::Distance
        | Operation::AsText
        | Operation::AsEwkt
        | Operation::Buffer
        | Operation::AsBinary
        | Operation::AsEwkb
        | Operation::MakeValid => {
            if arguments
                .iter()
                .any(|id| matches!(literal(*id), Some((Literal::Null, _))))
            {
                return Some((Literal::Null, occurrence.value_type.clone()));
            }
            None
        }
        Operation::SetSrid => {
            let (geometry, geometry_type) = literal(arguments[0])?;
            let DataType::Geometry(_) = &geometry_type.data else {
                return None;
            };
            match literal(arguments[1])?.0 {
                Literal::Null => Some((Literal::Null, occurrence.value_type.clone())),
                Literal::Int32(_) if geometry == Literal::Null => {
                    Some((Literal::Null, occurrence.value_type.clone()))
                }
                Literal::Int32(_) if geometry_type.data == occurrence.value_type.data => {
                    Some((geometry, geometry_type))
                }
                _ => None,
            }
        }
        Operation::GeomFromText => match literal(arguments[0])?.0 {
            Literal::Null => null(Family::all()),
            Literal::Text(text) => wkt(text),
            _ => None,
        },
        Operation::ToFloat64 => constants::fold_to_float64(facts, arguments[0]),
        _ => None,
    }
}

fn transform_identities(plan: &mut NormalizedPlan, facts: &Facts) -> bool {
    let mut replacements = BTreeMap::new();
    for expression in &plan.expressions {
        let operand = facts.agreed(expression.id, |e| {
            let BoundExprKind::Call {
                operation: Operation::Transform,
                arguments,
                ..
            } = &e.kind
            else {
                return None;
            };
            let BoundExprKind::Literal {
                value: Literal::Int32(target),
            } = facts.expression(arguments[1]).kind
            else {
                return None;
            };
            if target == 0 {
                return None;
            }
            let geometry = facts.expression(arguments[0]);
            let DataType::Geometry(g) = &geometry.value_type.data else {
                return None;
            };
            g.properties
                .iter()
                .any(|p| {
                    p.id == "spatial:crs"
                        && matches!(&p.value,
                PropertyState::Uniform(Some(PropertyValue::Crs(Crs::Opaque { producer, identity })))
                if producer == "postgis:srid" && *identity == target.to_string())
                })
                .then_some(geometry.origin)
        });
        if let Some(operand) = operand {
            replacements.insert(
                expression.id,
                plan.expressions
                    .iter()
                    .find(|e| e.id == operand)
                    .expect("bound origin")
                    .kind
                    .clone(),
            );
        }
    }
    let changed = !replacements.is_empty();
    for expression in &mut plan.expressions {
        if let Some(kind) = replacements.remove(&expression.id) {
            expression.kind = kind;
        }
    }
    changed
}

fn order_operands(plan: &mut NormalizedPlan, facts: &Facts) -> bool {
    let mut changed = false;
    for expression in &mut plan.expressions {
        let ExprKind::Call { arguments, .. } = &mut expression.kind else {
            continue;
        };
        let swap = facts.agreed(expression.id, |occurrence| {
            let BoundExprKind::Call {
                operation,
                arguments,
                ..
            } = &occurrence.kind
            else {
                return None;
            };
            Some(if *operation == Operation::Equal {
                facts.constant(arguments[0]) && !facts.constant(arguments[1])
            } else if operation.symmetric_geometry_operands() {
                facts.constant_or_single_row(arguments[0])
                    && !facts.constant_or_single_row(arguments[1])
            } else {
                false
            })
        });
        if swap == Some(true) {
            arguments.swap(0, 1);
            changed = true;
        }
    }
    changed
}

fn converse_within(plan: &mut NormalizedPlan) -> bool {
    let mut changed = false;
    for expression in &mut plan.expressions {
        if let ExprKind::Call {
            operation,
            arguments,
        } = &mut expression.kind
        {
            if operation == Operation::Within.id() && arguments.len() == 2 {
                *operation = Operation::Contains.id().to_owned();
                arguments.swap(0, 1);
                changed = true;
            }
        }
    }
    changed
}

fn count_constant(plan: &mut NormalizedPlan, facts: &Facts) -> bool {
    let mut changed = false;
    let NormalizedPlan {
        relations,
        expressions,
        ..
    } = plan;
    let literal = |id: ExprId| {
        expressions.iter().any(|expression| {
            expression.id == id
                && matches!(
                    &expression.kind,
                    ExprKind::Literal { value, .. } if !matches!(value, Literal::Null)
                )
        })
    };
    for relation in relations {
        let RelationKind::Aggregate { aggregates, .. } = &mut relation.kind else {
            continue;
        };
        let Some(BoundRelationKind::Aggregate {
            aggregates: bound, ..
        }) = facts.relations.get(&relation.id).map(|r| &r.kind)
        else {
            continue;
        };
        for aggregate in aggregates {
            let AggregateKind::CountValid { expression } = aggregate.aggregate else {
                continue;
            };
            if !literal(expression) {
                continue;
            }
            let counts_rows = bound
                .iter()
                .find(|candidate| candidate.output == aggregate.output)
                .and_then(|candidate| candidate.argument)
                .is_some_and(|argument| {
                    facts.constant(argument) && !facts.expression(argument).value_type.nullable
                });
            if counts_rows {
                aggregate.aggregate = AggregateKind::CountRows;
                changed = true;
            }
        }
    }
    changed
}

fn prune_expressions(plan: &mut NormalizedPlan) {
    let mut pending: Vec<ExprId> = plan
        .relations
        .iter()
        .flat_map(|relation| relation.kind.expressions())
        .collect();
    if let Root::Evaluate { expression, .. } = &plan.root {
        pending.push(*expression);
    }
    let by_id: BTreeMap<ExprId, &Expression> = plan.expressions.iter().map(|e| (e.id, e)).collect();
    let mut used = BTreeSet::new();
    while let Some(id) = pending.pop() {
        if used.insert(id) {
            if let Some(ExprKind::Call { arguments, .. }) = by_id.get(&id).map(|e| &e.kind) {
                pending.extend(arguments.iter().copied());
            }
        }
    }
    plan.expressions.retain(|e| used.contains(&e.id));
}

/// Identifiers unused by the intent being rewritten.
struct Fresh {
    relation: u32,
    expression: u32,
    field: u32,
}

impl Fresh {
    fn new(plan: &NormalizedPlan) -> Self {
        let next = |ids: &mut dyn Iterator<Item = u32>| ids.max().map_or(0, |id| id + 1);
        let fields = plan.relations.iter().flat_map(|r| -> Vec<u32> {
            match &r.kind {
                RelationKind::Read { fields, .. } => fields.iter().map(|f| f.output.0).collect(),
                RelationKind::Project { expressions, .. } => {
                    expressions.iter().map(|e| e.output.0).collect()
                }
                RelationKind::Aggregate {
                    keys, aggregates, ..
                } => keys
                    .iter()
                    .map(|k| k.output.0)
                    .chain(aggregates.iter().map(|a| a.output.0))
                    .collect(),
                _ => vec![],
            }
        });
        Self {
            relation: next(&mut plan.relations.iter().map(|r| r.id.0)),
            expression: next(&mut plan.expressions.iter().map(|e| e.id.0)),
            field: next(&mut fields.into_iter()),
        }
    }
    fn relation(&mut self) -> RelationId {
        self.relation += 1;
        RelationId(self.relation - 1)
    }
    fn expression(&mut self) -> ExprId {
        self.expression += 1;
        ExprId(self.expression - 1)
    }
    fn field(&mut self) -> FieldId {
        self.field += 1;
        FieldId(self.field - 1)
    }
}
