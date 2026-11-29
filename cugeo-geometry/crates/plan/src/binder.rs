// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Binds a normalized plan into a `CanonicalPlan` without resolving parameter values
//! or accessing data.
//!
//! Owns: the binding entry point, binder state and scopes, field-claim budgeting, root
//! binding and reachability checks. Does not own: relation binding (`relations`),
//! expression binding (`expressions`), operation requirements (`requirements`) or the
//! shared type/overload helpers (`typing`).

use crate::validation::{budget, expression_deps, relation_deps, validate_declarations};
use crate::{
    arithmetic,
    catalog::{Operation, Profile},
    diagnostic::{Diagnostic, DiagnosticCode as Code, DiagnosticSubject},
    dto::*,
    evidence::{Dependency, Subject},
    plan::*,
    wire,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

mod expression_types;
mod expressions;
mod relations;
mod requirements;
mod typing;
mod windows;
pub use expression_types::ExpressionTypes;
use typing::*;
use windows::{aggregate_result, sortable};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MissingBinding {
    pub name: String,
    pub constraint: String,
    pub source: Option<Source>,
}
#[derive(Clone, Debug)]
pub enum BindingOutcome {
    Bound {
        plan: CanonicalPlan,
        trace: Vec<String>,
    },
    NeedsBindings {
        missing: Vec<MissingBinding>,
        diagnostics: Vec<Diagnostic>,
    },
    Invalid {
        diagnostics: Vec<Diagnostic>,
    },
}
type Result<T> = std::result::Result<T, Diagnostic>;
fn err(code: Code, subject: impl Into<DiagnosticSubject>, detail: impl ToString) -> Diagnostic {
    Diagnostic::new(code, subject, detail)
}

/// Bind a normalized plan without resolving parameter values or accessing data.
pub fn bind(
    input: &NormalizedPlan,
    schema: &SchemaSnapshot,
    env: &SemanticEnvironment,
    limits: &CompilerLimits,
) -> BindingOutcome {
    match bind_inner(input, schema, env, limits) {
        Ok(plan) => {
            let mut trace: Vec<_> = plan
                .graph()
                .relations
                .iter()
                .map(|r| {
                    let rule = match r.kind {
                        BoundRelationKind::Unit => "Unit; exactly one empty row",
                        BoundRelationKind::Read { .. } => {
                            "declared Read; preserve host evaluation boundary"
                        }
                        BoundRelationKind::Project { .. } => {
                            "Project; preserve original row occurrences"
                        }
                        BoundRelationKind::Filter { .. } => "Filter; retain TRUE only",
                        BoundRelationKind::Join {
                            join: JoinKind::Left,
                            ..
                        } => "left Join; retain TRUE pairs and NULL-extend unmatched right",
                        BoundRelationKind::Join {
                            join: JoinKind::Right,
                            ..
                        } => "right Join; retain TRUE pairs and NULL-extend unmatched left",
                        BoundRelationKind::Join { .. } => "inner Join; retain TRUE pairs",
                        BoundRelationKind::KnnJoin { selection: KnnSelection::AllMinimum { .. }, .. } => "nearest Join; exact native all-minimum with inclusive cutoff; demanded unresolved distance refuses",
                        BoundRelationKind::KnnJoin {
                            absent: KnnAbsent::Skip,
                            ..
                        } => "KNN Join; retain each left row's fixed-k nearest present, nonempty right rows by exact planar distance; equal-distance boundary choice is SQL-unspecified",
                        BoundRelationKind::KnnJoin {
                            absent: KnnAbsent::RankLast,
                            ..
                        } => "KNN Join; retain min(k, right rows) right rows per left row by exact planar distance, a NULL distance (a NULL or EMPTY operand, or a distance not below the binary32 maximum) ranking last; equal-distance boundary choice is SQL-unspecified",
                        BoundRelationKind::Aggregate { .. } => {
                            "Aggregate; NULL keys equal; COUNT and AVG preserve their declared SQL null/type meanings"
                        }
                        BoundRelationKind::Sort { .. } => {
                            "Sort; explicit lexicographic order, ties unspecified"
                        }
                        BoundRelationKind::Window { .. } => {
                            "Window; every input row once, partition peers by ORDER BY, frame per function"
                        }
                        BoundRelationKind::Limit { .. } => "Limit; retain at most count rows",
                        BoundRelationKind::Scalarize { .. } => {
                            "Scalarize; zero rows become NULL, one row becomes its value, multiple rows raise a cardinality error"
                        }
                    };
                    format!(
                        "relation {}: {rule}; {:?}, {} output fields",
                        r.id,
                        r.shape,
                        r.fields.len()
                    )
                })
                .collect();
            trace.extend(plan.graph().expressions.iter().map(|e| {
                let meaning = match &e.kind {
                    BoundExprKind::Call {
                        operation,
                        overload,
                        ..
                    } => format!("{}/{overload}", operation.id()),
                    BoundExprKind::Field { field } => format!("bound field {field}"),
                    BoundExprKind::Literal { .. } => "typed literal".into(),
                    BoundExprKind::Parameter { .. } => {
                        "declared parameter; value remains external".into()
                    }
                };
                let ty = match e.value_type.data {
                    DataType::Boolean => "Boolean",
                    DataType::Int32 => "Int32",
                    DataType::Float64 => "Float64",
                    DataType::Binary => "Binary",
                    DataType::Int64 => "Int64",
                    DataType::Text { .. } => "Text",
                    DataType::Decimal { .. } => "Decimal",
                    DataType::Numeric => "Numeric",
                    DataType::Timestamp { .. } => "Timestamp",
                    DataType::Date => "Date",
                    DataType::Duration { .. } => "Duration",
                    DataType::Geometry(_) => "Geometry",
                    DataType::Geography(_) => "Geography",
                    DataType::Opaque { .. } => "Opaque",
                };
                format!(
                    "expression {} occurrence {}: {meaning} -> {ty}, nullable={}; rule={}",
                    e.origin, e.id, e.value_type.nullable, e.inference
                )
            }));
            trace.extend(plan.requirements().iter().map(|r| {
                format!(
                    "requirement {}: {:?}; occurrence={:?}; guard={:?}; phase={:?}",
                    r.id, r.kind, r.occurrence, r.guard, r.error_phase
                )
            }));
            BindingOutcome::Bound { plan, trace }
        }
        Err(diagnostic) if diagnostic.code == Code::MissingDeclaration => {
            BindingOutcome::NeedsBindings {
                missing: vec![MissingBinding {
                    name: diagnostic.subject.to_string(),
                    constraint: diagnostic.detail.clone(),
                    source: diagnostic.source.clone(),
                }],
                diagnostics: vec![diagnostic],
            }
        }
        Err(diagnostic) => BindingOutcome::Invalid {
            diagnostics: vec![diagnostic],
        },
    }
}

struct Binder<'a> {
    schema: &'a SchemaSnapshot,
    env: &'a SemanticEnvironment,
    profile: Profile,
    limits: &'a CompilerLimits,
    normalized: BTreeMap<ExprId, &'a Expression>,
    relations: BTreeMap<RelationId, BoundRelation>,
    expressions: Vec<BoundExpression>,
    requirements: Vec<Requirement>,
    field_ids: BTreeSet<FieldId>,
    used_expressions: BTreeSet<ExprId>,
    expanded_units: usize,
    expanded_bytes: usize,
}
#[derive(Clone)]
struct Scope {
    fields: Vec<BoundField>,
    qualifiers: BTreeMap<RelationId, Vec<BoundField>>,
    domain: EvaluationDomain,
}

fn bind_inner(
    input: &NormalizedPlan,
    schema: &SchemaSnapshot,
    env: &SemanticEnvironment,
    limits: &CompilerLimits,
) -> Result<CanonicalPlan> {
    budget(input, schema, env, limits)?;
    if input.schema_digest != crate::plan_schema_digest() {
        return Err(err(
            Code::UnsupportedVersion,
            "normalized",
            input.schema_digest,
        ));
    }
    validate_declarations(schema, env)?;
    // Normalize to a fixed point. Every rewrite is bound again, so the graph
    // is exactly the binding of the normalized intent.
    let mut current = std::borrow::Cow::Borrowed(input);
    let mut rounds = 0usize;
    let graph = loop {
        let graph = bind_graph(&current, schema, env, limits)?;
        let Some(next) = crate::normalize::rewrite(&current, &graph)? else {
            break graph;
        };
        rounds += 1;
        if rounds > limits.depth {
            return Err(err(
                Code::LimitExceeded,
                "normalize",
                "rewrite rounds exceed the depth limit",
            ));
        }
        budget(&next, schema, env, limits)?;
        current = std::borrow::Cow::Owned(next);
    };
    let declarations = crate::semantic::SemanticDeclarations::new(&graph, env, schema);
    let wire = CachedPlan {
        schema_digest: crate::plan_schema_digest(),
        catalog_digest: env.catalog_digest,
        profile: env.profile.clone(),
        profile_digest: env.profile_digest,
        declaration_fingerprint: wire::fingerprint(schema, env),
        // The intent as supplied: restore replays Normalize deterministically.
        normalized: input.clone(),
        graph,
    };
    wire::check_size(&wire, limits)?;
    Ok(CanonicalPlan { wire, declarations })
}

/// Bind one intent graph without normalizing it.
fn bind_graph(
    input: &NormalizedPlan,
    schema: &SchemaSnapshot,
    env: &SemanticEnvironment,
    limits: &CompilerLimits,
) -> Result<PlanGraph> {
    let mut rels = BTreeMap::new();
    let mut exprs = BTreeMap::new();
    for r in &input.relations {
        if rels.insert(r.id, r).is_some() {
            return Err(err(Code::DuplicateId, r.id, "relation").at(&r.presentation.source));
        }
    }
    for e in &input.expressions {
        if exprs.insert(e.id, e).is_some() {
            return Err(err(Code::DuplicateId, e.id, "expression").at(&e.presentation.source));
        }
    }
    let order = crate::validation::graph_order(input, limits.depth)?;
    let mut b = Binder {
        schema,
        env,
        profile: crate::validation::profile(env)?,
        limits,
        normalized: exprs,
        relations: BTreeMap::new(),
        expressions: vec![],
        requirements: vec![],
        field_ids: BTreeSet::new(),
        used_expressions: BTreeSet::new(),
        expanded_units: 0,
        expanded_bytes: 0,
    };
    for id in order {
        let r = rels[&id];
        let bound = b.relation(r).map_err(|e| e.at(&r.presentation.source))?;
        b.relations.insert(id, bound);
    }
    let (root, result, pairing) = b.root(&input.root)?;
    if b.used_expressions.len() != input.expressions.len() {
        return Err(err(
            Code::InvalidScope,
            "expressions",
            "unused expression declarations are not admitted",
        ));
    }
    let graph = PlanGraph {
        relations: b.relations.into_values().collect(),
        expressions: b.expressions,
        requirements: b.requirements,
        root,
        result,
        pairing,
    };
    verify_reachable(&graph)?;
    Ok(graph)
}

impl Binder<'_> {
    /// Refuses an operation the plan's profile does not admit.
    fn admit(&self, operation: Operation, subject: impl Into<DiagnosticSubject>) -> Result<()> {
        if self.profile.admits(operation) {
            return Ok(());
        }
        Err(err(
            Code::OperationOutsideProfile,
            subject,
            format!("{} is outside {}", operation.id(), self.profile.id()),
        ))
    }
    /// Refuses an admitted operation over arguments the profile does not admit.
    fn admit_operands(
        &self,
        operation: Operation,
        arguments: &[&BoundExpression],
        subject: impl Into<DiagnosticSubject>,
    ) -> Result<()> {
        let types: Vec<_> = arguments.iter().map(|a| &a.value_type.data).collect();
        if self.profile.admits_operands(operation, &types) {
            return Ok(());
        }
        Err(err(
            Code::OperationOutsideProfile,
            subject,
            format!(
                "{} over these operand types is outside {}",
                operation.id(),
                self.profile.id()
            ),
        ))
    }
    fn reserve(&self, additional: usize) -> Result<()> {
        if self.expanded_units.saturating_add(additional) > self.limits.nodes {
            Err(err(
                Code::LimitExceeded,
                "canonical",
                "expanded nodes/occurrences/requirements",
            ))
        } else {
            Ok(())
        }
    }
    fn charge(&mut self, additional: usize) -> Result<()> {
        self.reserve(additional)?;
        self.expanded_units += additional;
        Ok(())
    }
    fn charge_bytes(&mut self, additional: usize) -> Result<()> {
        if self.expanded_bytes.saturating_add(additional) > self.limits.wire_bytes {
            return Err(err(
                Code::LimitExceeded,
                "canonical",
                "expanded declaration bytes",
            ));
        }
        self.expanded_bytes += additional;
        Ok(())
    }
    fn scope(&self, id: RelationId, domain: EvaluationDomain) -> Result<Scope> {
        let r = self
            .relations
            .get(&id)
            .ok_or_else(|| err(Code::DanglingReference, id, "relation"))?;
        Ok(Scope {
            fields: r.fields.clone(),
            qualifiers: BTreeMap::from([(id, r.fields.clone())]),
            domain,
        })
    }
    fn joined_scope(
        &self,
        left: RelationId,
        right: RelationId,
        domain: EvaluationDomain,
    ) -> Result<Scope> {
        let mut l = self.scope(left, domain.clone())?;
        let r = self.scope(right, domain)?;
        if l.fields
            .iter()
            .any(|a| r.fields.iter().any(|b| a.field.id == b.field.id))
        {
            return Err(err(Code::InvalidScope, left, "join/pair operands need distinct field bindings; alias a self-join with separate Reads/Projects"));
        }
        l.fields.extend(r.fields);
        l.qualifiers.extend(r.qualifiers);
        Ok(l)
    }
    fn claim(&mut self, id: FieldId) -> Result<()> {
        if !self.field_ids.insert(id) {
            Err(err(Code::DuplicateId, id, "output field binding"))
        } else {
            Ok(())
        }
    }

    fn root(
        &mut self,
        root: &Root,
    ) -> Result<(BoundRoot, ResultContract, Option<PairingRelation>)> {
        match root {
            Root::Relation { relation } => {
                let r = self
                    .relations
                    .get(relation)
                    .ok_or_else(|| err(Code::DanglingReference, *relation, "root"))?;
                // A Project maps rows one to one in order, so the result keeps
                // the order of the Sort (or Sort + Limit) below its Projects
                // (ORDER BY keys the projection drops).
                let mut ordered = r;
                while let BoundRelationKind::Project { input, .. } = &ordered.kind {
                    match self.relations.get(input) {
                        Some(input) => ordered = input,
                        None => break,
                    }
                }
                let order = match &ordered.kind {
                    BoundRelationKind::Sort { .. } => {
                        "relation-defined lexicographic order; ties unspecified"
                    }
                    BoundRelationKind::Limit { input, .. }
                        if self.relations.get(input).is_some_and(|input| {
                            matches!(input.kind, BoundRelationKind::Sort { .. })
                        }) =>
                    {
                        "relation-defined lexicographic TopK order; ties unspecified"
                    }
                    _ => "unspecified",
                };
                Ok((BoundRoot::Relation { relation: *relation }, ResultContract { shape: r.shape, fields: r.fields.iter().map(|f| f.field.clone()).collect(), scalar_type: None,
                    multiplicity: "original row occurrences; grouping and NULL extension follow relation contracts".into(), order: order.into(), restoration: None }, None))
            }
            Root::Evaluate {
                left,
                right,
                expression,
                policy,
                nulls,
            } => {
                if matches!(policy, PairPolicy::Declarative { .. }) {
                    return Err(err(
                        Code::UnsupportedPairingPolicy,
                        "pairing",
                        "use a host-resolved PairingRelation reference",
                    ));
                }
                let domain = if matches!(policy, PairPolicy::ScalarScalar)
                    && left.is_none()
                    && right.is_none()
                {
                    EvaluationDomain::Scalar
                } else {
                    EvaluationDomain::Pair {
                        left: *left,
                        right: *right,
                        policy: policy.clone(),
                    }
                };
                let mut scope = match (left, right) {
                    (Some(l), Some(r)) => self.joined_scope(*l, *r, domain.clone())?,
                    (Some(id), None) | (None, Some(id)) => self.scope(*id, domain.clone())?,
                    _ => Scope {
                        fields: vec![],
                        qualifiers: BTreeMap::new(),
                        domain: domain.clone(),
                    },
                };
                let shape_of = |id: &Option<RelationId>| -> Result<Shape> {
                    match id {
                        None => Ok(Shape::Scalar),
                        Some(id) => self
                            .relations
                            .get(id)
                            .map(|r| r.shape)
                            .ok_or_else(|| err(Code::DanglingReference, *id, "pair input")),
                    }
                };
                let l = shape_of(left)?;
                let r = shape_of(right)?;
                let vectors = l == Shape::Vector && r == Shape::Vector;
                let mut pairing = None;
                let shape = match policy {
                    PairPolicy::ScalarScalar if l == Shape::Scalar && r == Shape::Scalar => {
                        Shape::Scalar
                    }
                    PairPolicy::Positional | PairPolicy::SingletonBroadcast { .. } if vectors => {
                        Shape::Vector
                    }
                    PairPolicy::ScalarBroadcast { scalar }
                        if (*scalar == Side::Left && l == Shape::Scalar && r == Shape::Vector)
                            || (*scalar == Side::Right
                                && r == Shape::Scalar
                                && l == Shape::Vector) =>
                    {
                        Shape::Vector
                    }
                    PairPolicy::External { pairing: name } if vectors => {
                        let p = self
                            .schema
                            .pairing_relations
                            .iter()
                            .find(|p| p.name == *name)
                            .ok_or_else(|| {
                                err(
                                    Code::MissingDeclaration,
                                    name,
                                    "pairing relation declaration",
                                )
                            })?;
                        for (id, expected) in [
                            (left.unwrap(), &p.left_row_domain),
                            (right.unwrap(), &p.right_row_domain),
                        ] {
                            if self.row_domain(id).as_ref() != Some(expected) {
                                return Err(err(
                                    Code::InvalidProperty,
                                    name,
                                    "pairing input occurrence domain mismatch",
                                ));
                            }
                        }
                        if p.missing_rows {
                            for f in &mut scope.fields {
                                f.field.value_type.nullable = true;
                            }
                            for fields in scope.qualifiers.values_mut() {
                                for f in fields {
                                    f.field.value_type.nullable = true;
                                }
                            }
                        }
                        pairing = Some(p.clone());
                        Shape::Vector
                    }
                    _ => {
                        return Err(err(
                            Code::InvalidResult,
                            "pairing",
                            "policy incompatible with scalar/vector input shapes",
                        ))
                    }
                };
                let deps: Vec<_> = [left, right]
                    .into_iter()
                    .flatten()
                    .flat_map(|id| self.input_dependencies(*id))
                    .collect();
                match policy {
                    PairPolicy::Positional => self.require(
                        RequirementKind::EqualLength,
                        None,
                        &domain,
                        Guard::Always,
                        deps,
                        ErrorPhase::DescriptorBinding,
                    )?,
                    PairPolicy::SingletonBroadcast { singleton } => self.require(
                        RequirementKind::LengthOne { side: *singleton },
                        None,
                        &domain,
                        Guard::Always,
                        deps,
                        ErrorPhase::DescriptorBinding,
                    )?,
                    _ => (),
                }
                let expression = self.expression(*expression, &scope)?;
                let mut ty = self.expressions[expression.0 as usize].value_type.clone();
                if *nulls == NullConversion::False {
                    self.boolean(expression)?;
                    ty.nullable = false;
                }
                let result = ResultContract {
                    shape,
                    fields: vec![],
                    scalar_type: Some(ty),
                    multiplicity: "one result per declared pair occurrence".into(),
                    order: pairing
                        .as_ref()
                        .map(|p| p.order.clone())
                        .unwrap_or_else(|| "input occurrence order".into()),
                    restoration: pairing.as_ref().map(|p| p.restoration.clone()),
                };
                Ok((
                    BoundRoot::Evaluate {
                        expression,
                        domain,
                        nulls: *nulls,
                    },
                    result,
                    pairing,
                ))
            }
        }
    }
    fn row_domain(&self, mut id: RelationId) -> Option<String> {
        loop {
            match &self.relations[&id].row_identity {
                RowIdentity::Source { domain, .. } => return Some(domain.clone()),
                RowIdentity::Preserve { input } => id = *input,
                _ => return None,
            }
        }
    }
    fn input_dependencies(&self, id: RelationId) -> Vec<Dependency> {
        let mut stack = vec![id];
        let mut deps = BTreeSet::new();
        let mut seen = BTreeSet::new();
        while let Some(id) = stack.pop() {
            if !seen.insert(id) {
                continue;
            }
            match &self.relations[&id].kind {
                BoundRelationKind::Unit => (),
                BoundRelationKind::Read { input, host } => {
                    deps.insert(Dependency::Input {
                        name: input.clone(),
                    });
                    if let Some(h) = host {
                        deps.insert(Dependency::Host {
                            token: h.token.clone(),
                        });
                    }
                }
                kind => {
                    stack.extend(kind.inputs());
                    for e in kind.occurrences() {
                        deps.extend(self.expressions[e.0 as usize].dependencies.clone());
                    }
                }
            }
        }
        deps.into_iter().collect()
    }
}

pub(crate) fn bound_deps(r: &BoundRelation) -> Vec<RelationId> {
    r.kind.inputs()
}
fn verify_reachable(graph: &PlanGraph) -> Result<()> {
    let mut stack = root_relations(&graph.root);
    let rels: BTreeMap<_, _> = graph.relations.iter().map(|r| (r.id, r)).collect();
    let mut visited = BTreeSet::new();
    while let Some(id) = stack.pop() {
        if visited.insert(id) {
            stack.extend(bound_deps(rels[&id]));
        }
    }
    if visited.len() != graph.relations.len() {
        return Err(err(
            Code::InvalidScope,
            "relations",
            "unreachable relation declarations",
        ));
    }
    Ok(())
}
pub(crate) fn root_relations(root: &BoundRoot) -> Vec<RelationId> {
    match root {
        BoundRoot::Relation { relation } => vec![*relation],
        BoundRoot::Evaluate {
            domain: EvaluationDomain::Pair { left, right, .. },
            ..
        } => [*left, *right].into_iter().flatten().collect(),
        _ => vec![],
    }
}
