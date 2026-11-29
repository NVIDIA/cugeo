// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! ORDER BY, DISTINCT ON and LIMIT binding: top-k recognition, projected and
//! source key expressions and identities, prefix matching and LIMIT counts.
//!
//! Does not own: SELECT assembly (`relations`), FROM binding (`from`), SELECT
//! output targets (`targets`) or output identity and name resolution
//! (`outputs`).

use super::*;
use crate::frontend::scalar::{invalid_text, out_of_range_text};

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
enum OrderIdentity {
    Selected(usize),
    Hidden(String),
}

pub(super) fn sort_expressions(sort_clause: &[pg::Node]) -> Result<Vec<&pg::Node>> {
    sort_clause
        .iter()
        .map(|item| {
            let N::SortBy(sort) = node(item)? else {
                return Err(unsupported(item, "invalid ORDER BY item"));
            };
            required(&sort.node)
        })
        .collect()
}

impl Builder<'_> {
    // PostgreSQL evaluates cheap targets before Sort. This bounded rule moves
    // one Float64 Add/Subtract/Divide over fields/literals; other targets keep
    // their existing phase.
    // https://github.com/postgres/postgres/blob/REL_18_6/src/backend/optimizer/plan/planner.c
    pub(in crate::frontend) fn sort_input_targets(&mut self, plan: &CanonicalPlan) -> Result<bool> {
        use cugeo_geometry_plan::catalog::Operation;
        let graph = plan.graph();
        let mut changed = false;
        for project in self.sort_input_projects.clone() {
            let RelationKind::Project {
                input: late,
                expressions: mut targets,
            } = self.relations[project.0 as usize].kind.clone()
            else {
                continue;
            };
            let sort = match self.relations[late.0 as usize].kind {
                RelationKind::Limit { input, .. } => input,
                _ => late,
            };
            let RelationKind::Sort { input, mut keys } =
                self.relations[sort.0 as usize].kind.clone()
            else {
                continue;
            };
            // Facts must describe this exact input edge, without moving any
            // expression through a normalized producer or another frontier.
            if !graph.relations.iter().any(|r| r.id == sort && matches!(r.kind, BoundRelationKind::Sort { input: bound, .. } if bound == input)) { continue; }
            let occurrence = |id, relation| {
                graph
                    .expressions
                    .iter()
                    .find(|e| e.origin == id && e.domain == EvaluationDomain::Rows { relation })
            };
            targets.retain(|t| occurrence(t.expression, late).is_some());
            let bound: Vec<_> = targets
                .iter()
                .map(|t| occurrence(t.expression, late))
                .collect();
            let early: Vec<_> = bound.iter().enumerate().filter(|(_, e)| {
                let Some(e) = e else { return false; };
                e.value_type.data == DataType::Float64 && matches!(&e.kind,
                    BoundExprKind::Call { operation: Operation::Add | Operation::Subtract | Operation::Divide, arguments, .. }
                    if arguments.iter().all(|a| matches!(graph.expressions[a.0 as usize].kind,
                        BoundExprKind::Field { .. } | BoundExprKind::Literal { .. })))
            }).map(|(i, _)| i).collect();
            if early.is_empty() {
                continue;
            }
            if keys
                .iter()
                .any(|k| occurrence(k.expression, input).is_none())
            {
                continue;
            }
            let source = graph
                .relations
                .iter()
                .find(|r| r.id == input)
                .expect("bound Sort input");
            let mut carried = Vec::new();
            let mut values = BTreeMap::new();
            let mut fields = BTreeMap::new();
            let saved = (self.expressions.len(), self.field);
            for field in &source.fields {
                let value = self.field_ref(field.field.id, field.field.value_type.clone(), -1)?;
                let output = self.field();
                carried.push(NamedExpr {
                    output,
                    name: field.field.name.clone(),
                    expression: value.id,
                });
                fields.insert(field.field.id, output);
            }
            for i in early {
                let output = self.field();
                carried.push(NamedExpr {
                    output,
                    ..targets[i].clone()
                });
                values.insert(
                    targets[i].expression,
                    self.field_ref(
                        output,
                        bound[i].expect("eligible target").value_type.clone(),
                        -1,
                    )?
                    .id,
                );
            }
            let mut matched = true;
            for root in targets
                .iter_mut()
                .map(|t| &mut t.expression)
                .chain(keys.iter_mut().map(|k| &mut k.expression))
            {
                if let Some(value) = self.carry_sort_expression(*root, &mut values, &fields)? {
                    *root = value;
                } else {
                    matched = false;
                    break;
                }
            }
            if !matched {
                self.expressions.truncate(saved.0);
                self.field = saved.1;
                continue;
            }
            let projected = self.rel(RelationKind::Project {
                input,
                expressions: carried,
            })?;
            self.relations[sort.0 as usize].kind = RelationKind::Sort {
                input: projected,
                keys,
            };
            self.relations[project.0 as usize].kind = RelationKind::Project {
                input: late,
                expressions: targets,
            };
            changed = true;
        }
        Ok(changed)
    }

    fn carry_sort_expression(
        &mut self,
        id: ExprId,
        values: &mut BTreeMap<ExprId, ExprId>,
        fields: &BTreeMap<FieldId, FieldId>,
    ) -> Result<Option<ExprId>> {
        if let Some(value) = values.get(&id) {
            return Ok(Some(*value));
        }
        let mut expression = self.expressions[id.0 as usize].clone();
        match &mut expression.kind {
            ExprKind::Field {
                reference: FieldRef::Id { field },
            } => {
                let Some(output) = fields.get(field) else {
                    return Ok(None);
                };
                *field = *output;
            }
            ExprKind::Call { arguments, .. } => {
                for argument in arguments {
                    let Some(value) = self.carry_sort_expression(*argument, values, fields)? else {
                        return Ok(None);
                    };
                    *argument = value;
                }
            }
            _ => return Ok(Some(id)),
        }
        self.reserve()?;
        expression.id = ExprId(self.expressions.len() as u32);
        let copied = expression.id;
        self.expressions.push(expression);
        values.insert(id, copied);
        Ok(Some(copied))
    }

    pub(super) fn validate_hidden_keys<'a>(
        &mut self,
        expressions: impl IntoIterator<Item = &'a pg::Node>,
        targets: &[Target],
        identities: &[OutputIdentity],
        scope: &Scope,
        clause: OutputClause,
        post: bool,
    ) -> Result<(Vec<pg::WindowDef>, Option<D>)> {
        let previous = self.windows.order_definitions.replace(Vec::new());
        let allowed = self.windows.allowed;
        self.windows.allowed = true;
        let mut capability = None;
        let result = (|| {
            for expression in expressions {
                if self
                    .order_target(expression, targets, identities, scope, clause)?
                    .is_none()
                {
                    let validation = self
                        .infer(expression, scope, None, 0)
                        .and_then(|_| self.expr(expression, scope, None, post, 0).map(|_| ()));
                    match validation {
                        Err(error) if error.code == Code::Unsupported => {
                            capability.get_or_insert(error);
                        }
                        Err(error) => return Err(error),
                        Ok(()) => {}
                    }
                }
            }
            Ok(())
        })();
        self.windows.allowed = allowed;
        let definitions = self
            .windows
            .order_definitions
            .take()
            .expect("hidden-key window analysis");
        self.windows.order_definitions = previous;
        result.map(|()| (definitions, capability))
    }

    pub(super) fn top_k(
        &mut self,
        input: RelationId,
        sort_clause: &[pg::Node],
        limit_count: &pg::Node,
        limit_option: i32,
        outputs: (&[Target], &[OutputIdentity], &[NamedExpr], &[ValueType]),
        scope: &Scope,
    ) -> Result<RelationId> {
        if pg::LimitOption::try_from(limit_option).ok() == Some(pg::LimitOption::WithTies) {
            return Err(unsupported(limit_count, "LIMIT WITH TIES"));
        }
        let limit = self.limit_count(limit_count)?;
        let keys = self.order_keys(sort_clause, outputs, scope, None)?;
        let sorted = self.rel(RelationKind::Sort { input, keys })?;
        self.rel(RelationKind::Limit {
            input: sorted,
            count: limit,
        })
    }

    pub(super) fn order_keys(
        &mut self,
        sort_clause: &[pg::Node],
        outputs: (&[Target], &[OutputIdentity], &[NamedExpr], &[ValueType]),
        scope: &Scope,
        source: Option<&Scope>,
    ) -> Result<Vec<SortExpr>> {
        Ok(self
            .bound_order_keys(sort_clause, outputs, scope, source)?
            .into_iter()
            .map(|(_, key)| key)
            .collect())
    }

    fn key_binding(
        &mut self,
        expression: &pg::Node,
        selected_location: i32,
        outputs: (&[Target], &[OutputIdentity], &[NamedExpr], &[ValueType]),
        scope: &Scope,
        source: Option<&Scope>,
        clause: OutputClause,
    ) -> Result<(OrderIdentity, ExprId, ValueType)> {
        let (targets, identities, projected, types) = outputs;
        if let Some(index) = self.order_target(expression, targets, identities, scope, clause)? {
            let id = if source.is_some() {
                projected[index].expression
            } else {
                self.field_ref(
                    projected[index].output,
                    types[index].clone(),
                    selected_location,
                )?
                .id
            };
            Ok((OrderIdentity::Selected(index), id, types[index].clone()))
        } else if let Some(scope) = source {
            let scalar = self.expr(expression, scope, None, false, 0)?;
            Ok((OrderIdentity::Hidden(scalar.key), scalar.id, scalar.ty))
        } else {
            Err(D::new(
                Code::InvalidName,
                location(expression),
                "ORDER BY",
                "ordering keys must reference one selected output",
            ))
        }
    }

    fn bound_order_keys(
        &mut self,
        sort_clause: &[pg::Node],
        outputs: (&[Target], &[OutputIdentity], &[NamedExpr], &[ValueType]),
        scope: &Scope,
        source: Option<&Scope>,
    ) -> Result<Vec<(OrderIdentity, SortExpr)>> {
        let mut keys = Vec::with_capacity(sort_clause.len());
        let mut seen = BTreeSet::new();
        for item in sort_clause {
            let N::SortBy(sort) = node(item)? else {
                return Err(unsupported(item, "invalid ORDER BY item"));
            };
            if !sort.use_op.is_empty() {
                return Err(unsupported(item, "ORDER BY USING"));
            }
            let (identity, expression, _) = self.key_binding(
                required(&sort.node)?,
                sort.location,
                outputs,
                scope,
                source,
                OutputClause::OrderBy,
            )?;
            if !seen.insert(identity.clone()) {
                continue;
            }
            let direction = match pg::SortByDir::try_from(sort.sortby_dir).ok() {
                Some(pg::SortByDir::SortbyDefault | pg::SortByDir::SortbyAsc) => {
                    SortDirection::Ascending
                }
                Some(pg::SortByDir::SortbyDesc) => SortDirection::Descending,
                _ => return Err(unsupported(item, "ORDER BY direction")),
            };
            let nulls = match pg::SortByNulls::try_from(sort.sortby_nulls).ok() {
                Some(pg::SortByNulls::SortbyNullsDefault) => match direction {
                    SortDirection::Ascending => NullPlacement::Last,
                    SortDirection::Descending => NullPlacement::First,
                },
                Some(pg::SortByNulls::SortbyNullsFirst) => NullPlacement::First,
                Some(pg::SortByNulls::SortbyNullsLast) => NullPlacement::Last,
                _ => return Err(unsupported(item, "ORDER BY NULL placement")),
            };
            keys.push((
                identity,
                SortExpr {
                    expression,
                    direction,
                    nulls,
                },
            ));
        }
        Ok(keys)
    }

    pub(super) fn distinct_on_keys(
        &mut self,
        distinct_clause: &[pg::Node],
        sort_clause: &[pg::Node],
        outputs: (&[Target], &[OutputIdentity], &[NamedExpr], &[ValueType]),
        scope: &Scope,
        aggregate: bool,
    ) -> Result<(Vec<ExprId>, Vec<SortExpr>)> {
        let mut partition = Vec::new();
        let mut distinct = BTreeMap::new();
        for item in distinct_clause {
            if aggregate
                && self
                    .order_target(item, outputs.0, outputs.1, scope, OutputClause::DistinctOn)?
                    .is_none()
            {
                return Err(D::new(
                    Code::Unsupported,
                    location(item),
                    "DISTINCT ON",
                    "aggregate keys must reference selected outputs",
                ));
            }
            let (identity, expression, ty) = self.key_binding(
                item,
                location(item),
                outputs,
                scope,
                Some(scope),
                OutputClause::DistinctOn,
            )?;
            if !cugeo_geometry_plan::catalog::grouping_key_type(&ty.data) {
                return Err(D::new(
                    Code::Unsupported,
                    location(item),
                    "DISTINCT ON",
                    "key type has no admitted equality contract",
                ));
            }
            if let std::collections::btree_map::Entry::Vacant(entry) = distinct.entry(identity) {
                entry.insert(location(item));
                partition.push(expression);
            }
        }
        let order = self.bound_order_keys(sort_clause, outputs, scope, Some(scope))?;
        let mut matched = BTreeSet::new();
        let mut skipped = false;
        for (identity, _) in &order {
            if let Some(&key_location) = distinct.get(identity) {
                if skipped {
                    return Err(D::new(
                        Code::InvalidName,
                        key_location,
                        "DISTINCT ON",
                        "DISTINCT ON expressions must match initial ORDER BY expressions",
                    ));
                }
                matched.insert(identity.clone());
            } else {
                skipped = true;
            }
        }
        if let Some((_, &key_location)) = distinct
            .iter()
            .filter(|(key, _)| !matched.contains(*key))
            .min_by_key(|(_, key_location)| **key_location)
            .filter(|_| skipped)
        {
            return Err(D::new(
                Code::InvalidName,
                key_location,
                "DISTINCT ON",
                "DISTINCT ON expressions must match initial ORDER BY expressions",
            ));
        }
        Ok((partition, order.into_iter().map(|(_, key)| key).collect()))
    }

    pub(super) fn limit_count(&self, limit_count: &pg::Node) -> Result<u64> {
        Ok(match node(limit_count)? {
            // PostgreSQL's LIMIT is a bigint: literals above 2^31-1 arrive as
            // numeric constants, and LIMIT 0 is a valid empty result.
            N::AConst(c) => match &c.val {
                Some(pg::a_const::Val::Ival(value)) => u64::try_from(value.ival).ok(),
                Some(pg::a_const::Val::Fval(value)) => value
                    .fval
                    .parse::<i64>()
                    .ok()
                    .and_then(|value| u64::try_from(value).ok()),
                Some(pg::a_const::Val::Sval(value)) if !c.isnull => {
                    u64::try_from(bigint_text(&value.sval, "LIMIT", c.location)?).ok()
                }
                _ => None,
            }
            .ok_or_else(|| {
                D::new(
                    Code::Unsupported,
                    c.location,
                    "LIMIT",
                    "LIMIT requires a nonnegative bigint literal",
                )
            })?,
            _ => return Err(unsupported(limit_count, "nonliteral LIMIT")),
        })
    }

    /// The refusal of OFFSET, which is not admitted, after constant text in
    /// it is read as the bigint PostgreSQL coerces it to.
    pub(super) fn refuse_offset(&self, offset: &pg::Node) -> D {
        if let Some(N::AConst(c)) = offset.node.as_ref() {
            if let (false, Some(pg::a_const::Val::Sval(value))) = (c.isnull, &c.val) {
                if let Err(error) = bigint_text(&value.sval, "OFFSET", c.location) {
                    return error;
                }
            }
        }
        unsupported(offset, "OFFSET is not admitted")
    }
}

/// Constant text in LIMIT or OFFSET as `int8in` reads it.
fn bigint_text(text: &str, clause: &str, loc: i32) -> Result<i64> {
    literals::integer_input(text, 64).map_err(|error| match error {
        literals::IntegerInputError::Syntax => invalid_text(loc, clause, "bigint", text),
        literals::IntegerInputError::Range => out_of_range_text(loc, clause, "bigint", text),
    })
}
