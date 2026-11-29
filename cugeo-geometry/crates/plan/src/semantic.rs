// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::binder::{bound_deps, root_relations};
use crate::{
    dto::*,
    evidence::{Dependency, Subject},
    plan::*,
};
use std::collections::{BTreeMap, BTreeSet};

/// The declarations a plan's semantic view reads besides its wire form: the
/// declaration of each input a Read binds, the parameters and the CRS
/// equivalences, as bound.
#[derive(Clone, Debug)]
pub(crate) struct SemanticDeclarations {
    inputs: Vec<InputSchema>,
    parameters: BTreeMap<String, ValueType>,
    crs_equivalences: Vec<(Crs, Crs)>,
}
impl SemanticDeclarations {
    pub(crate) fn new(
        graph: &PlanGraph,
        env: &SemanticEnvironment,
        schema: &SchemaSnapshot,
    ) -> Self {
        let read: BTreeSet<&String> = graph
            .relations
            .iter()
            .filter_map(|r| match &r.kind {
                BoundRelationKind::Read { input, .. } => Some(input),
                _ => None,
            })
            .collect();
        Self {
            inputs: schema
                .inputs
                .iter()
                .filter(|s| read.contains(&s.name))
                .cloned()
                .collect(),
            parameters: schema.parameters.clone(),
            crs_equivalences: env.crs_equivalences.clone(),
        }
    }
}

/// Canonical binding-number normalization is distinct from explain rendering.
/// Walk ordered inputs from the root, assign field bindings at their defining
/// node, then renumber expression occurrences in each ordered evaluation context.
pub(crate) fn semantic_view(
    wire: &CachedPlan,
    declared: &SemanticDeclarations,
) -> serde_json::Value {
    let graph = &wire.graph;
    let relations: BTreeMap<_, _> = graph.relations.iter().map(|r| (r.id, r)).collect();
    let mut order = vec![];
    let mut seen = BTreeSet::new();
    let mut stack: Vec<_> = root_relations(&graph.root)
        .into_iter()
        .rev()
        .map(|id| (id, false))
        .collect();
    while let Some((id, finish)) = stack.pop() {
        if finish {
            order.push(id);
        } else if seen.insert(id) {
            stack.push((id, true));
            for child in bound_deps(relations[&id]).into_iter().rev() {
                stack.push((child, false));
            }
        }
    }
    let rm: BTreeMap<_, _> = order
        .iter()
        .enumerate()
        .map(|(i, id)| (*id, RelationId(i as u32)))
        .collect();
    let mut fm = BTreeMap::new();
    let mut em = BTreeMap::new();
    let mut expr_order = vec![];
    let mut append_expr = |root: OccurrenceId| {
        let mut stack = vec![(root, false)];
        while let Some((id, finish)) = stack.pop() {
            if finish {
                em.insert(id, OccurrenceId(em.len() as u32));
                expr_order.push(id);
            } else {
                stack.push((id, true));
                if let BoundExprKind::Call { arguments, .. } =
                    &graph.expressions[id.0 as usize].kind
                {
                    for a in arguments.iter().rev() {
                        stack.push((*a, false));
                    }
                }
            }
        }
    };
    for id in &order {
        let r = relations[id];
        for f in &r.fields {
            let next = fm.len() as u32;
            fm.entry(f.field.id).or_insert(FieldId(next));
        }
        for e in r.kind.occurrences() {
            append_expr(e);
        }
    }
    if let BoundRoot::Evaluate { expression, .. } = graph.root {
        append_expr(expression);
    }
    let maps = Maps {
        relations: rm,
        fields: fm,
        expressions: em,
    };
    let mut g = graph.clone();
    g.relations = order.iter().map(|id| (*relations[id]).clone()).collect();
    g.expressions = expr_order
        .iter()
        .map(|id| graph.expressions[id.0 as usize].clone())
        .collect();
    for r in &mut g.relations {
        r.id = maps.r(r.id);
        r.presentation = Presentation::default();
        r.active_geometry = r.active_geometry.map(|f| maps.f(f));
        for f in &mut r.fields {
            maps.field(&mut f.field);
            match &mut f.lineage {
                FieldLineage::Input { .. } => (), // external schema identity
                FieldLineage::Expression { occurrence } => *occurrence = maps.e(*occurrence),
                FieldLineage::Count { relation, argument } => {
                    *relation = maps.r(*relation);
                    *argument = argument.map(|e| maps.e(e));
                }
                FieldLineage::Average { relation, argument } => {
                    *relation = maps.r(*relation);
                    *argument = maps.e(*argument);
                }
                FieldLineage::CollectGeometry { relation, argument }
                | FieldLineage::UnionGeometry { relation, argument }
                | FieldLineage::Sum { relation, argument }
                | FieldLineage::Min { relation, argument }
                | FieldLineage::Max { relation, argument } => {
                    *relation = maps.r(*relation);
                    *argument = maps.e(*argument);
                }
                FieldLineage::Window {
                    relation,
                    arguments,
                } => {
                    *relation = maps.r(*relation);
                    for argument in arguments {
                        *argument = maps.e(*argument);
                    }
                }
            }
        }
        match &mut r.kind {
            BoundRelationKind::Unit | BoundRelationKind::Read { .. } => (),
            BoundRelationKind::Project { input, expressions } => {
                *input = maps.r(*input);
                for e in expressions {
                    *e = maps.e(*e);
                }
            }
            BoundRelationKind::Filter { input, condition } => {
                *input = maps.r(*input);
                *condition = maps.e(*condition);
            }
            BoundRelationKind::Join {
                left,
                right,
                condition,
                ..
            } => {
                *left = maps.r(*left);
                *right = maps.r(*right);
                *condition = maps.e(*condition);
            }
            BoundRelationKind::KnnJoin {
                left,
                right,
                query,
                target,
                ..
            } => {
                *left = maps.r(*left);
                *right = maps.r(*right);
                *query = maps.e(*query);
                *target = maps.e(*target);
            }
            BoundRelationKind::Aggregate {
                input,
                keys,
                aggregates,
            } => {
                *input = maps.r(*input);
                for e in keys {
                    *e = maps.e(*e);
                }
                for a in aggregates {
                    a.output = maps.f(a.output);
                    a.argument = a.argument.map(|e| maps.e(e));
                    a.filter = a.filter.map(|e| maps.e(e));
                }
            }
            BoundRelationKind::Sort { input, keys } => {
                *input = maps.r(*input);
                for key in keys {
                    key.expression = maps.e(key.expression);
                }
            }
            BoundRelationKind::Window {
                input,
                partition,
                order,
                functions,
            } => {
                *input = maps.r(*input);
                for e in partition {
                    *e = maps.e(*e);
                }
                for key in order {
                    key.expression = maps.e(key.expression);
                }
                for function in functions {
                    function.output = maps.f(function.output);
                    for e in &mut function.arguments {
                        *e = maps.e(*e);
                    }
                }
            }
            BoundRelationKind::Limit { input, .. } => *input = maps.r(*input),
            BoundRelationKind::Scalarize { input } => *input = maps.r(*input),
        }
        match &mut r.row_identity {
            RowIdentity::Unit { occurrence } | RowIdentity::Source { occurrence, .. } => {
                *occurrence = maps.r(*occurrence)
            }
            RowIdentity::Preserve { input } => *input = maps.r(*input),
            RowIdentity::Join { left, right, .. } => {
                *left = maps.r(*left);
                *right = maps.r(*right);
            }
            RowIdentity::Group { input, keys } => {
                *input = maps.r(*input);
                for e in keys {
                    *e = maps.e(*e);
                }
            }
            RowIdentity::Scalarize { input } => *input = maps.r(*input),
        }
    }
    for e in &mut g.expressions {
        e.id = maps.e(e.id);
        e.origin = ExprId(0);
        e.presentation = Presentation::default();
        maps.domain(&mut e.domain);
        maps.ty(&mut e.value_type);
        maps.dependencies(&mut e.dependencies);
        match &mut e.kind {
            // Spellings of one admitted geometry denote the same value.
            BoundExprKind::Literal {
                value: Literal::GeometryWkt { text },
            } => {
                if let Some(canonical) = canonical_geometry_wkt(text) {
                    *text = canonical;
                }
            }
            BoundExprKind::Field { field } => *field = maps.f(*field),
            BoundExprKind::Call { arguments, .. } => {
                for arg in arguments {
                    *arg = maps.e(*arg);
                }
            }
            _ => (),
        }
    }
    for r in &mut g.requirements {
        r.occurrence = r.occurrence.map(|e| maps.e(e));
        maps.domain(&mut r.domain);
        maps.dependencies(&mut r.dependencies);
        match &mut r.subject {
            Subject::Field { field } => *field = maps.f(*field),
            Subject::Expression { occurrence } => *occurrence = maps.e(*occurrence),
            Subject::Relation { relation } => *relation = maps.r(*relation),
            Subject::Pairing { .. } => (),
        }
        if let Guard::OperandsNonNull { operands } = &mut r.guard {
            for e in operands {
                *e = maps.e(*e);
            }
        }
    }
    g.requirements.sort_by_key(|r| {
        (
            r.occurrence,
            serde_json::to_string(&r.kind).expect("finite DTO"),
        )
    });
    for (i, r) in g.requirements.iter_mut().enumerate() {
        r.id = RequirementId(i as u32);
    }
    match &mut g.root {
        BoundRoot::Relation { relation } => *relation = maps.r(*relation),
        BoundRoot::Evaluate {
            expression, domain, ..
        } => {
            *expression = maps.e(*expression);
            maps.domain(domain);
        }
    }
    for f in &mut g.result.fields {
        maps.field(f);
    }
    if let Some(ty) = &mut g.result.scalar_type {
        maps.ty(ty);
    }
    // The declaration of each read input, narrowed to the source fields its
    // Reads bind: a column the plan does not read is not part of its meaning.
    let mut read_fields: BTreeMap<&String, BTreeSet<FieldId>> = BTreeMap::new();
    for r in &graph.relations {
        if let BoundRelationKind::Read { input, .. } = &r.kind {
            read_fields
                .entry(input)
                .or_default()
                .extend(r.fields.iter().filter_map(|f| match &f.lineage {
                    FieldLineage::Input { field, .. } => Some(*field),
                    _ => None,
                }));
        }
    }
    let mut declarations: Vec<_> = declared
        .inputs
        .iter()
        .filter(|s| read_fields.contains_key(&s.name))
        .cloned()
        .collect();
    declarations.sort_by(|a, b| a.name.cmp(&b.name));
    for s in &mut declarations {
        let read = &read_fields[&s.name];
        s.fields.retain(|f| read.contains(&f.id));
        s.active_geometry = s.active_geometry.filter(|f| read.contains(f));
        for f in &mut s.fields {
            f.name.clear();
        }
    }
    let mut graph = serde_json::to_value(g).expect("finite DTO");
    for relation in graph["relations"].as_array_mut().expect("graph relations") {
        relation
            .as_object_mut()
            .expect("relation")
            .remove("literal_boundary");
    }
    let mut view = serde_json::json!({"profile": wire.profile, "profile_digest": wire.profile_digest, "catalog_digest": wire.catalog_digest,
        "graph": null, "inputs": declarations, "parameters": declared.parameters, "equivalences": declared.crs_equivalences});
    view["graph"] = graph;
    view
}

struct Maps {
    relations: BTreeMap<RelationId, RelationId>,
    fields: BTreeMap<FieldId, FieldId>,
    expressions: BTreeMap<OccurrenceId, OccurrenceId>,
}
impl Maps {
    fn r(&self, id: RelationId) -> RelationId {
        self.relations[&id]
    }
    fn f(&self, id: FieldId) -> FieldId {
        self.fields[&id]
    }
    fn e(&self, id: OccurrenceId) -> OccurrenceId {
        self.expressions[&id]
    }
    fn ty(&self, ty: &mut ValueType) {
        if let DataType::Geometry(g) | DataType::Geography(g) = &mut ty.data {
            for p in &mut g.properties {
                if let PropertyState::PerValue(id) = &mut p.value {
                    *id = self.f(*id);
                }
            }
            g.properties.sort_by(|a, b| a.id.cmp(&b.id));
        }
    }
    fn field(&self, f: &mut Field) {
        f.id = self.f(f.id);
        f.name.clear();
        self.ty(&mut f.value_type);
    }
    fn domain(&self, d: &mut EvaluationDomain) {
        match d {
            EvaluationDomain::Scalar => (),
            EvaluationDomain::Rows { relation } => *relation = self.r(*relation),
            EvaluationDomain::JoinPairs { join, left, right } => {
                *join = self.r(*join);
                *left = self.r(*left);
                *right = self.r(*right);
            }
            EvaluationDomain::Pair { left, right, .. } => {
                *left = left.map(|r| self.r(r));
                *right = right.map(|r| self.r(r));
            }
        }
    }
    fn dependencies(&self, deps: &mut Vec<Dependency>) {
        for d in deps.iter_mut() {
            match d {
                Dependency::Field { field } | Dependency::Interpretation { field, .. } => {
                    *field = self.f(*field)
                }
                _ => (),
            }
        }
        deps.sort();
        deps.dedup();
    }
}
