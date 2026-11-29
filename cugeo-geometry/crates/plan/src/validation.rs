// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

mod payload;

use crate::{
    catalog::{self, Operation},
    diagnostic::{Diagnostic, DiagnosticCode as Code, DiagnosticSubject, Node},
    dto::*,
    properties::Property,
    wire,
};
use std::collections::{BTreeMap, BTreeSet};
type Result<T> = std::result::Result<T, Diagnostic>;
fn err(code: Code, subject: impl Into<DiagnosticSubject>, detail: impl ToString) -> Diagnostic {
    Diagnostic::new(code, subject, detail)
}

pub(crate) fn graph_order(input: &NormalizedPlan, depth: usize) -> Result<Vec<RelationId>> {
    let mut graph = BTreeMap::new();
    let mut sources = BTreeMap::new();
    for r in &input.relations {
        if r.literal_boundary
            && !matches!(
                r.kind,
                RelationKind::Project { .. }
                    | RelationKind::Aggregate { .. }
                    | RelationKind::Sort { .. }
                    | RelationKind::Limit { .. }
            )
        {
            return Err(err(
                Code::InvalidProperty,
                r.id,
                "literal boundary requires a query-output relation",
            ));
        }
        let mut deps: Vec<_> = relation_deps(&r.kind)
            .into_iter()
            .map(Node::Relation)
            .collect();
        let expressions = r.kind.expressions();
        deps.extend(expressions.into_iter().map(Node::Expression));
        graph.insert(Node::Relation(r.id), deps);
        sources.insert(Node::Relation(r.id), r.presentation.source.clone());
    }
    for e in &input.expressions {
        graph.insert(
            Node::Expression(e.id),
            expression_deps(&e.kind)
                .into_iter()
                .map(Node::Expression)
                .collect(),
        );
        sources.insert(Node::Expression(e.id), e.presentation.source.clone());
    }
    let root = match &input.root {
        Root::Relation { relation } => vec![Node::Relation(*relation)],
        Root::Evaluate {
            left,
            right,
            expression,
            ..
        } => left
            .iter()
            .chain(right)
            .copied()
            .map(Node::Relation)
            .chain([Node::Expression(*expression)])
            .collect(),
    };
    graph.insert(Node::Root, root);
    let order = topological(&graph, depth).map_err(|mut d| {
        if let DiagnosticSubject::Node(node) = &d.subject {
            d.source = sources.get(node).cloned().flatten();
        }
        d
    })?;
    Ok(order
        .into_iter()
        .filter_map(|n| match n {
            Node::Relation(id) => Some(id),
            _ => None,
        })
        .collect())
}

pub(crate) fn relation_deps(kind: &RelationKind) -> Vec<RelationId> {
    kind.inputs()
}
pub(crate) fn expression_deps(kind: &ExprKind) -> Vec<ExprId> {
    match kind {
        ExprKind::Call { arguments, .. } => arguments.clone(),
        _ => vec![],
    }
}

/// Iterative graph walk checks every node, including disconnected components.
pub(crate) fn topological(graph: &BTreeMap<Node, Vec<Node>>, limit: usize) -> Result<Vec<Node>> {
    let mut done = BTreeMap::<Node, usize>::new();
    let mut active = BTreeSet::new();
    let mut order = vec![];
    for &root in graph.keys() {
        let mut stack = vec![(root, false)];
        while let Some((id, finish)) = stack.pop() {
            if done.contains_key(&id) {
                continue;
            }
            let deps = graph
                .get(&id)
                .ok_or_else(|| Diagnostic::new(Code::DanglingReference, id, "graph node"))?;
            if finish {
                let depth = 1 + deps.iter().map(|d| done[d]).max().unwrap_or(0);
                if depth > limit {
                    return Err(Diagnostic::new(Code::LimitExceeded, id, "dependency depth"));
                }
                active.remove(&id);
                done.insert(id, depth);
                order.push(id);
            } else {
                if !active.insert(id) {
                    return Err(Diagnostic::new(Code::Cycle, id, "graph cycle"));
                }
                if active.len() > limit {
                    return Err(Diagnostic::new(Code::LimitExceeded, id, "dependency depth"));
                }
                stack.push((id, true));
                for &dep in deps.iter().rev() {
                    stack.push((dep, false));
                }
            }
        }
    }
    Ok(order)
}

pub(crate) fn decimal_type_valid(precision: u8, scale: u8) -> bool {
    precision > 0 && precision <= crate::arithmetic::MAX_DECIMAL_PRECISION && scale <= precision
}

pub(crate) fn literal_matches_type(value: &Literal, value_type: &ValueType) -> bool {
    if let DataType::Decimal { precision, scale } = value_type.data {
        if !decimal_type_valid(precision, scale) {
            return false;
        }
    }
    match value {
        Literal::Null => value_type.nullable,
        Literal::Boolean(_) => value_type.data == DataType::Boolean,
        Literal::Int32(_) => value_type.data == DataType::Int32,
        Literal::Float64(_) => value_type.data == DataType::Float64,
        Literal::Text(_) => value_type.data == ValueType::text(false).data,
        Literal::Int64(_) => value_type.data == DataType::Int64,
        Literal::Decimal(unscaled) => matches!(
            value_type.data,
            DataType::Decimal { precision, scale }
                if crate::arithmetic::validate_decimal_literal(unscaled, precision, scale).is_ok()
        ),
        Literal::Timestamp(_) => {
            matches!(value_type.data, DataType::Timestamp { .. })
        }
        Literal::Date(_) => value_type.data == DataType::Date,
        Literal::Duration(_) => matches!(value_type.data, DataType::Duration { .. }),
        Literal::GeometryWkt { text } => {
            crate::dto::geometry_wkt_literal_type(text).as_ref() == Some(value_type)
        }
    }
}

pub(crate) fn validate_type(
    ty: &ValueType,
    subject: impl ToString,
    fields: &BTreeSet<FieldId>,
) -> Result<()> {
    if let DataType::Decimal { precision, scale } = ty.data {
        if !decimal_type_valid(precision, scale) {
            return Err(err(
                Code::InvalidProperty,
                subject.to_string(),
                "decimal precision must be 1..=38 and scale must not exceed precision",
            ));
        }
    }
    if let DataType::Geometry(g) | DataType::Geography(g) = &ty.data {
        if g.families.is_empty() || g.axes.is_empty() {
            return Err(err(
                Code::InvalidProperty,
                subject.to_string(),
                "empty possible family/axis set",
            ));
        }
        let mut ids = BTreeSet::new();
        for p in &g.properties {
            if !p.id.contains(':') || p.definition_digest.is_missing() || !ids.insert(&p.id) {
                return Err(err(
                    Code::InvalidProperty,
                    subject.to_string(),
                    "property ID/content identity/uniqueness",
                ));
            }
            if let PropertyState::PerValue(id) = p.value {
                if !fields.contains(&id) {
                    return Err(err(
                        Code::InvalidProperty,
                        subject.to_string(),
                        format!("per-value field {id} outside declaration scope"),
                    ));
                }
            }
            let definition = Property::lookup(&p.id);
            if definition.is_some_and(|definition| !definition.declaration_valid(&p.value)) {
                return Err(err(
                    Code::InvalidProperty,
                    subject.to_string(),
                    "CRS requires a typed reference",
                ));
            }
            if definition != Some(Property::Crs)
                && p.id.starts_with("spatial:")
                && matches!(p.value, PropertyState::Absent)
            {
                return Err(err(
                    Code::InvalidProperty,
                    subject.to_string(),
                    "absent is only meaningful for CRS",
                ));
            }
        }
    }
    Ok(())
}

/// The registered profile `env` names by id and digest.
pub(crate) fn profile(env: &SemanticEnvironment) -> Result<catalog::Profile> {
    catalog::Profile::registered(&env.profile, env.profile_digest)
        .ok_or_else(|| err(Code::UnsupportedProfile, "profile", &env.profile))
}

pub(crate) fn validate_declarations(
    schema: &SchemaSnapshot,
    env: &SemanticEnvironment,
) -> Result<()> {
    if env.catalog_digest != catalog::catalog_digest() {
        return Err(err(Code::UnsupportedVersion, "catalog", env.catalog_digest));
    }
    profile(env)?;
    for (id, version) in &env.required_properties {
        if Property::lookup(id).is_none_or(|definition| *version != definition.digest()) {
            return Err(err(Code::UnsupportedSemanticProperty, id, version));
        }
    }
    for (symbol, operation) in &env.symbols {
        if Operation::resolve(operation).is_none() {
            return Err(err(Code::UnsupportedOperation, symbol, operation));
        }
    }
    let mut names = BTreeSet::new();
    for input in &schema.inputs {
        if input.name.is_empty() {
            return Err(err(
                Code::InvalidProperty,
                "input",
                "nonempty input identity required",
            ));
        }
        if !names.insert(&input.name) {
            return Err(err(Code::DuplicateId, &input.name, "input"));
        }
        if input.row_domain.is_empty() {
            return Err(err(
                Code::InvalidProperty,
                &input.name,
                "row domain required",
            ));
        }
        let mut ids = BTreeSet::new();
        for f in &input.fields {
            if !ids.insert(f.id) {
                return Err(err(Code::DuplicateId, f.id, "schema field"));
            }
        }
        for f in &input.fields {
            validate_type(&f.value_type, f.id, &ids)?;
        }
        if let Some(active) = input.active_geometry {
            if !input.fields.iter().any(|f| {
                f.id == active
                    && matches!(
                        f.value_type.data,
                        DataType::Geometry(_) | DataType::Geography(_)
                    )
            }) {
                return Err(err(Code::InvalidProperty, active, "active geometry field"));
            }
        }
        if let Some(host) = &input.host {
            if host.token.is_empty()
                || host.evaluation_scope.is_empty()
                || host.fresh_version_domain.is_empty()
                || host.dependencies.is_empty()
            {
                return Err(err(
                    Code::InvalidProperty,
                    &input.name,
                    "host token, scope, dependencies and fresh version domain required",
                ));
            }
            if host.preservation.is_some() {
                return Err(err(
                    Code::UnsupportedConstruct,
                    &host.token,
                    "no registered host preservation rule in v1",
                ));
            }
            if host.cardinality != Cardinality::Preserved
                && host.parent_row_domains.contains(&input.row_domain)
            {
                return Err(err(
                    Code::InvalidProperty,
                    &input.name,
                    "row-changing host work requires new occurrence domain",
                ));
            }
        }
    }
    for (name, ty) in &schema.parameters {
        validate_type(ty, name, &BTreeSet::new())?;
    }
    let mut pairs = BTreeSet::new();
    for p in &schema.pairing_relations {
        if !pairs.insert(&p.name) {
            return Err(err(Code::DuplicateId, &p.name, "pairing declaration"));
        }
        if p.contract.is_empty()
            || p.contract_version == 0
            || p.order.is_empty()
            || p.restoration.is_empty()
            || p.duplicates.is_empty()
        {
            return Err(err(
                Code::InvalidProperty,
                &p.name,
                "complete external pairing contract required",
            ));
        }
        let mut ids = BTreeSet::new();
        for f in &p.attributes {
            if !ids.insert(f.id) {
                return Err(err(Code::DuplicateId, f.id, "pairing attribute"));
            }
        }
        for f in &p.attributes {
            validate_type(&f.value_type, f.id, &ids)?;
        }
    }
    Ok(())
}

pub(crate) fn budget(
    input: &NormalizedPlan,
    schema: &SchemaSnapshot,
    env: &SemanticEnvironment,
    limits: &CompilerLimits,
) -> Result<()> {
    if limits.depth == 0 || limits.nodes == 0 || limits.diagnostics == 0 {
        return Err(err(
            Code::LimitExceeded,
            "limits",
            "limits must permit finite work and one diagnostic",
        ));
    }
    wire::check_size(&(input, schema, env), limits)?;
    let fields = schema
        .inputs
        .iter()
        .map(|s| s.fields.len())
        .chain(schema.pairing_relations.iter().map(|p| p.attributes.len()))
        .sum::<usize>();
    if fields > limits.fields {
        return Err(err(Code::LimitExceeded, "schema", "declared fields"));
    }
    if env.symbols.len() + env.required_properties.len() + env.crs_equivalences.len()
        > limits.environment_entries
    {
        return Err(err(Code::LimitExceeded, "environment", "entries"));
    }
    let mut nodes = input.relations.len()
        + input.expressions.len()
        + schema.inputs.len()
        + schema.pairing_relations.len()
        + schema.parameters.len();
    nodes += env.symbols.len() + env.required_properties.len() + 2 * env.crs_equivalences.len();
    nodes += match &input.root {
        Root::Relation { .. } => 1,
        Root::Evaluate { left, right, .. } => {
            1 + usize::from(left.is_some()) + usize::from(right.is_some())
        }
    };
    let property_units = |ty: &ValueType| match &ty.data {
        DataType::Geometry(g) | DataType::Geography(g) => g
            .properties
            .iter()
            .map(|p| 1 + usize::from(matches!(p.value, PropertyState::PerValue(_))))
            .sum::<usize>(),
        _ => 0,
    };
    for declaration in &schema.inputs {
        nodes += usize::from(declaration.active_geometry.is_some());
        nodes += declaration
            .fields
            .iter()
            .map(|f| property_units(&f.value_type))
            .sum::<usize>();
        if let Some(host) = &declaration.host {
            nodes += host.dependencies.len() + host.parent_row_domains.len() + 1;
        }
    }
    for declaration in &schema.pairing_relations {
        nodes += 2 + declaration
            .attributes
            .iter()
            .map(|f| property_units(&f.value_type))
            .sum::<usize>();
    }
    nodes += schema
        .parameters
        .values()
        .map(property_units)
        .sum::<usize>();
    for r in &input.relations {
        nodes += relation_deps(&r.kind).len() + r.presentation.annotations.len();
        nodes += match &r.kind {
            RelationKind::Read { fields, .. } => fields.len(),
            RelationKind::Project { expressions, .. } => expressions.len(),
            RelationKind::Filter { .. } | RelationKind::Join { .. } => 1,
            RelationKind::KnnJoin { .. } => 2,
            RelationKind::Aggregate {
                keys, aggregates, ..
            } => {
                keys.len()
                    + aggregates
                        .iter()
                        .map(|a| 1 + a.order.len() + usize::from(a.filter.is_some()))
                        .sum::<usize>()
            }
            RelationKind::Sort { keys, .. } => keys.len(),
            RelationKind::Window {
                partition,
                order,
                functions,
                ..
            } => {
                partition.len()
                    + order.len()
                    + functions
                        .iter()
                        .map(|f| 1 + f.function.arguments().len())
                        .sum::<usize>()
            }
            RelationKind::Limit { .. } | RelationKind::Scalarize { .. } => 0,
            _ => 0,
        };
    }
    for e in &input.expressions {
        nodes += expression_deps(&e.kind).len() + e.presentation.annotations.len();
        if let ExprKind::Literal { value_type, .. } = &e.kind {
            nodes += property_units(value_type);
        }
    }
    if payload::exceeds(input, schema, env, limits.payload_bytes) {
        return Err(err(
            Code::LimitExceeded,
            "payload",
            "literal/property/provenance bytes",
        ));
    }
    if nodes > limits.nodes {
        return Err(err(
            Code::LimitExceeded,
            "graph",
            "nodes/references/annotations",
        ));
    }
    Ok(())
}
