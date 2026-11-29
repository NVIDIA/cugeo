// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! SQL relation scopes, grouping and SELECT output binding.
//!
//! Owns: SELECT assembly (WITH/CTE visibility, the SELECT body, DISTINCT and scalar
//! subquery hoisting). Does not own: FROM binding (`from`), ORDER BY/LIMIT
//! (`ordering`), output identity and name resolution (`outputs`), output
//! targets, grouping and HAVING aliases (`targets`) or the common types of
//! VALUES lists and set operations (`common_types`).
use super::*;
use cugeo_geometry_plan::catalog::Operation;

mod common_types;
mod from;
mod lateral;
mod ordering;
mod outputs;
mod sublinks;
mod targets;
use outputs::{output_by_name, output_position, OutputClause, OutputIdentity};
use sublinks::*;
use targets::*;

impl Builder<'_> {
    pub(super) fn select(
        &mut self,
        s: &pg::SelectStmt,
        nested: bool,
    ) -> Result<(RelationId, Scope)> {
        let parent_groups = std::mem::take(&mut self.groups);
        let parent_aggregates = std::mem::take(&mut self.aggregates);
        let parent_aggregate_keys = std::mem::take(&mut self.aggregate_keys);
        let parent_windows = std::mem::take(&mut self.windows);
        let result = self.select_with(s).map(|(relation, scope)| {
            if nested && s.with_clause.is_some() {
                self.relations[relation.0 as usize].literal_boundary = true;
            }
            (relation, scope)
        });
        self.windows = parent_windows;
        self.groups = parent_groups;
        self.aggregates = parent_aggregates;
        self.aggregate_keys = parent_aggregate_keys;
        result
    }

    fn select_with(&mut self, s: &pg::SelectStmt) -> Result<(RelationId, Scope)> {
        let Some(with) = &s.with_clause else {
            return self.select_inner(s);
        };
        if with.recursive {
            return Err(D::new(
                Code::Unsupported,
                with.location,
                "WITH",
                "recursive CTEs are not admitted",
            ));
        }
        self.cte_definitions = self.cte_definitions.saturating_add(with.ctes.len());
        if self.cte_definitions > self.limits.nesting
            || self.ctes.len().saturating_add(1) > self.limits.nesting
        {
            return Err(D::new(
                Code::LimitExceeded,
                with.location,
                "CTE",
                "CTE count/depth budget",
            ));
        }

        let mut frame = BTreeMap::new();
        for item in &with.ctes {
            let N::CommonTableExpr(cte) = node(item)? else {
                return Err(unsupported(
                    item,
                    "WITH item must be a common-table expression",
                ));
            };
            if cte.ctename.is_empty() {
                return Err(D::new(
                    Code::Syntax,
                    cte.location,
                    "CTE",
                    "missing CTE name",
                ));
            }
            if cte.cterecursive || cte.search_clause.is_some() || cte.cycle_clause.is_some() {
                return Err(D::new(
                    Code::Unsupported,
                    cte.location,
                    &cte.ctename,
                    "recursive/search/cycle CTEs are not admitted",
                ));
            }
            match pg::CteMaterialize::try_from(cte.ctematerialized).ok() {
                Some(pg::CteMaterialize::CtematerializeUndefined | pg::CteMaterialize::Default) => {
                }
                _ => {
                    return Err(D::new(
                        Code::Unsupported,
                        cte.location,
                        &cte.ctename,
                        "MATERIALIZED/NOT MATERIALIZED CTEs are not admitted",
                    ))
                }
            }
            if frame
                .insert(
                    cte.ctename.clone(),
                    CteBinding {
                        location: cte.location,
                        state: CteState::Pending,
                    },
                )
                .is_some()
            {
                return Err(D::new(
                    Code::AmbiguousName,
                    cte.location,
                    &cte.ctename,
                    "duplicate CTE name",
                ));
            }
        }

        self.ctes.push(frame);
        let result = (|| {
            for item in &with.ctes {
                let N::CommonTableExpr(cte) = node(item)? else {
                    unreachable!("WITH items were checked above")
                };
                let query = required(&cte.ctequery)?;
                let N::SelectStmt(select) = node(query)? else {
                    return Err(D::new(
                        Code::Unsupported,
                        cte.location,
                        &cte.ctename,
                        "data-modifying and non-SELECT CTEs are not admitted",
                    ));
                };
                let (relation, mut scope) = self.select(select, true)?;
                let aliases = names(&cte.aliascolnames)?;
                if aliases.len() > scope.columns.len() {
                    return Err(D::new(
                        Code::InvalidName,
                        cte.location,
                        &cte.ctename,
                        "too many CTE column aliases",
                    ));
                }
                for (index, alias) in aliases.into_iter().enumerate() {
                    scope.columns[index].name = alias;
                }
                let binding = self
                    .ctes
                    .last_mut()
                    .and_then(|frame| frame.get_mut(&cte.ctename))
                    .expect("predeclared CTE binding");
                binding.state = CteState::Ready {
                    relation,
                    scope,
                    references: 0,
                    source_references: BTreeSet::new(),
                };
            }

            let result = self.select_inner(s)?;
            if let Some((name, binding)) = self.ctes.last().and_then(|frame| {
                frame.iter().find(|(_, binding)| {
                    !matches!(binding.state, CteState::Ready { references, .. } if references > 0)
                })
            }) {
                return Err(D::new(
                    Code::Unsupported,
                    binding.location,
                    name,
                    "each bounded CTE must be referenced at least once",
                ));
            }
            Ok(result)
        })();
        self.ctes.pop().expect("CTE scope frame");
        result
    }

    fn take_visible_cte(
        &mut self,
        name: &str,
        location: i32,
    ) -> Result<(Option<(RelationId, Scope)>, bool)> {
        // PostgreSQL's nonrecursive declaration-order rule means a pending
        // definition is not a visible binding: its own query and earlier
        // siblings may still resolve an outer CTE or base relation of the same
        // name. Remember pending matches only to improve the diagnostic if no
        // legitimate visible binding exists.
        let mut pending = false;
        let mut visible = None;
        for (index, frame) in self.ctes.iter().enumerate().rev() {
            let Some(binding) = frame.get(name) else {
                continue;
            };
            if matches!(binding.state, CteState::Pending) {
                pending = true;
                continue;
            }
            visible = Some(index);
            break;
        }
        let Some(index) = visible else {
            return Ok((None, pending));
        };
        let binding = self.ctes[index]
            .get_mut(name)
            .expect("CTE binding found above");
        let CteState::Ready {
            relation,
            scope,
            references,
            source_references,
        } = &mut binding.state
        else {
            unreachable!("pending CTEs are not visible")
        };
        *references += 1;
        source_references.insert(location);
        if source_references.len() > 1 {
            self.relations[relation.0 as usize].literal_boundary = true;
        }
        let (relation, mut scope, first) = (*relation, scope.clone(), *references == 1);
        if first {
            return Ok((Some((relation, scope)), pending));
        }
        // Every reference shares the CTE's one relation node. A later
        // reference only renames its outputs to fresh fields, so a self-join
        // over the CTE still has distinct field bindings on each side.
        let mut expressions = Vec::with_capacity(scope.columns.len());
        for column in &mut scope.columns {
            let value = self.field_ref(column.id, column.ty.clone(), location)?;
            let output = self.field();
            self.field_presentation.insert(output, value.presentation);
            expressions.push(NamedExpr {
                output,
                name: column.name.clone(),
                expression: value.id,
            });
            column.id = output;
        }
        let renamed = self.rel(RelationKind::Project {
            input: relation,
            expressions,
        })?;
        Ok((Some((renamed, scope)), pending))
    }

    fn select_inner(&mut self, s: &pg::SelectStmt) -> Result<(RelationId, Scope)> {
        // Predicate subqueries among WHERE's conjuncts become semi/anti
        // joins of the WHERE's input; the rest of WHERE stays a filter.
        let Some((predicates, rest)) = s
            .where_clause
            .as_deref()
            .map(split_where)
            .filter(|(predicates, _)| !predicates.is_empty())
        else {
            return self.select_body(s, &[]);
        };
        let mut remaining = s.clone();
        remaining.where_clause = conjunction(rest.into_iter().cloned().collect()).map(Box::new);
        self.select_body(&remaining, &predicates)
    }

    fn select_body(
        &mut self,
        s: &pg::SelectStmt,
        predicates: &[Predicate<'_>],
    ) -> Result<(RelationId, Scope)> {
        // Plain DISTINCT is one empty item; DISTINCT ON lists expressions.
        let distinct_on = s.distinct_clause.iter().any(|item| item.node.is_some());
        let distinct = !distinct_on && !s.distinct_clause.is_empty();
        self.unadmitted_common_types(s)?;
        if s.into_clause.is_some()
            || s.group_distinct
            || !s.values_lists.is_empty()
            || !s.locking_clause.is_empty()
            || s.op != pg::SetOperation::SetopNone as i32
            || s.larg.is_some()
            || s.rarg.is_some()
        {
            return Err(D::new(
                Code::Unsupported,
                -1,
                "SELECT clause",
                "INTO/VALUES/locking/set operations are not admitted",
            ));
        }
        let (mut input, mut scope) = if s.from_clause.is_empty() {
            (self.rel(RelationKind::Unit)?, Scope::default())
        } else {
            self.from(&s.from_clause[0], 0)?
        };
        for item in s.from_clause.iter().skip(1) {
            (input, scope) = self.comma_item(input, scope, item)?;
        }
        let scalars = self.bind_scalar_subqueries(s, &mut scope)?;
        let targets = self.targets(&s.target_list, &scope, !s.from_clause.is_empty())?;
        if distinct && targets.is_empty() {
            return Err(D::new(
                Code::Syntax,
                -1,
                "SELECT DISTINCT",
                "must have at least one column",
            ));
        }
        let mut having_expansion_nodes = self.limits.ast_nodes;
        let mut having_expansion_bytes = self.limits.compiler.wire_bytes;
        let having_node = s
            .having_clause
            .as_ref()
            .map(|having| {
                expand_having_aliases(
                    having,
                    &targets,
                    &scope,
                    &self.enclosing,
                    &mut having_expansion_nodes,
                    &mut having_expansion_bytes,
                    self.limits.nesting,
                )
            })
            .transpose()?;
        // PostgreSQL resolves targets before WHERE/HAVING. An earlier untyped
        // parameter occurrence must not be retroactively assigned a later type.
        for t in &targets {
            if t.bound.is_none() {
                self.infer(&t.node, &scope, None, 0)?;
            }
        }
        if let Some(w) = &s.where_clause {
            self.infer(w, &scope, Some(DataType::Boolean), 0)?;
        }
        if let Some(h) = &having_node {
            self.infer(h, &scope, Some(DataType::Boolean), 0)?;
        }
        input = self.filter_with_scalars(input, &scope, s.where_clause.as_deref(), scalars)?;
        input = self.predicate_joins(input, &scope, predicates)?;
        let aggregate_without_order = !s.group_clause.is_empty()
            || s.having_clause.is_some()
            || targets.iter().any(|t| has_aggregate(&t.node));
        let aggregate = aggregate_without_order
            || s.distinct_clause
                .iter()
                .filter(|item| item.node.is_some())
                .any(has_aggregate)
            || s.sort_clause.iter().any(|item| match &item.node {
                Some(N::SortBy(sort)) => sort.node.as_deref().is_some_and(has_aggregate),
                _ => false,
            });
        let aggregated_scalars = if aggregate {
            self.bind_aggregated_scalar_subqueries(s, &mut scope)?
        } else {
            Vec::new()
        };
        let identities = if s.sort_clause.is_empty() && !distinct_on {
            Vec::new()
        } else {
            targets
                .iter()
                .map(|target| OutputIdentity::new(target, &scope, self))
                .collect::<Result<Vec<_>>>()?
        };
        // HAVING name errors and ORDER key errors precede GROUP BY binding errors.
        let having_name_error = (|| -> Result<()> {
            if let Some(h) = &having_node {
                for column in column_refs(h) {
                    if let Ok(parts) = names(&column.fields) {
                        scope.column(&parts, column.location)?;
                    }
                }
            }
            Ok(())
        })()
        .err();
        let early_order = (|| -> Result<()> {
            let mut unresolved_order = false;
            for item in &s.sort_clause {
                if unresolved_order {
                    break;
                }
                if let Some(N::SortBy(sort)) = &item.node {
                    if let Some(expression) = sort.node.as_deref() {
                        unresolved_order = self
                            .order_target(
                                expression,
                                &targets,
                                &identities,
                                &scope,
                                OutputClause::OrderBy,
                            )?
                            .is_none();
                    }
                }
            }
            Ok(())
        })();
        let keys = (|| -> Result<Vec<NamedExpr>> {
            let mut keys = vec![];
            for g in &s.group_clause {
                let selected = self.group_target(g, &targets, &scope)?;
                if selected.bound.is_none() {
                    self.infer(&selected.node, &scope, None, 0)?;
                }
                let e = self.target_expr(&selected, &scope, false)?;
                // numeric groups by value: 1.5 and 1.50 are one group; float8
                // groups by PostgreSQL's float8 equality (NaN equals NaN, -0
                // equals +0).
                if !integers(&e.ty.data)
                    && !matches!(
                        e.ty.data,
                        DataType::Boolean
                            | DataType::Float64
                            | DataType::Decimal { .. }
                            | DataType::Numeric
                            | DataType::Text { .. }
                            | DataType::Date
                            | DataType::Timestamp { .. }
                    )
                {
                    return Err(D::new(
                        Code::Unsupported,
                        location(g),
                        "GROUP BY",
                        "only Boolean, int4/int8, float8, numeric, date, Timestamp, or explicitly UTF-8 binary-comparison text grouping is admitted",
                    ));
                }
                if let std::collections::btree_map::Entry::Vacant(entry) = self.groups.entry(e.key) {
                    let output = FieldId(self.field);
                    self.field += 1;
                    self.field_presentation.insert(output, e.presentation);
                    entry.insert((output, e.ty));
                    keys.push(NamedExpr {
                        output,
                        name: format!("group_{}", output.0),
                        expression: e.id,
                    });
                }
            }
            Ok(keys)
        })()
        .or_else(|group_error| {
            if let Some(error) = &having_name_error {
                return Err(error.clone());
            }
            early_order.clone()?;
            let (order, _) = self.with_ungrouped_deferred(|builder| {
                builder.validate_hidden_keys(
                    ordering::sort_expressions(&s.sort_clause)?,
                    &targets,
                    &identities,
                    &scope,
                    OutputClause::OrderBy,
                    true,
                )
            });
            order?;
            Err(group_error)
        })?;
        self.named_windows(&s.window_clause)?;
        let (mut projected, projected_types, having, hidden_order_location) = self
            .defer_ungrouped(|builder| {
                builder.ungrouped_phase(scalar::UngroupedPhase::Target);
                let mut projected = vec![];
                let mut projected_types = vec![];
                for t in &targets {
                    builder.windows.allowed = true;
                    let e = builder.target_expr(t, &scope, aggregate);
                    builder.windows.allowed = false;
                    let e = e.map_err(|error| {
                        if error.code == Code::Unsupported {
                            if let Some(error) = &having_name_error {
                                return error.clone();
                            }
                            if let Err(order_error) = &early_order {
                                if order_error.code != Code::Unsupported {
                                    return order_error.clone();
                                }
                            }
                        }
                        error
                    })?;
                    let output = builder.field();
                    builder
                        .field_presentation
                        .insert(output, e.presentation.output());
                    projected.push(NamedExpr {
                        output,
                        name: t.name.clone(),
                        expression: e.id,
                    });
                    projected_types.push(e.ty);
                }
                if let Some(error) = &having_name_error {
                    return Err(error.clone());
                }
                early_order?;
                builder.check_named_windows(&scope, aggregate)?;
                builder.ungrouped_phase(scalar::UngroupedPhase::Having);
                let having = having_node
                    .as_ref()
                    .map(|h| builder.expr(h, &scope, Some(DataType::Boolean), true, 0))
                    .transpose()?;
                if let Some((node, expression)) = having_node.as_ref().zip(having.as_ref()) {
                    if expression.ty.data != DataType::Boolean {
                        return Err(D::new(
                            Code::TypeMismatch,
                            location(node),
                            "HAVING",
                            "argument of HAVING must be type boolean",
                        ));
                    }
                }
                let hidden_order_location =
                    s.sort_clause.iter().try_fold(None, |first, item| {
                        let N::SortBy(sort) = node(item)? else {
                            return Err(unsupported(item, "invalid ORDER BY item"));
                        };
                        let expression = required(&sort.node)?;
                        Ok(
                            if first.is_none()
                                && builder
                                    .order_target(
                                        expression,
                                        &targets,
                                        &identities,
                                        &scope,
                                        OutputClause::OrderBy,
                                    )?
                                    .is_none()
                            {
                                Some(location(expression))
                            } else {
                                first
                            },
                        )
                    })?;
                let (order_windows, order_capability) =
                    if hidden_order_location.is_some() && aggregate {
                        builder.ungrouped_phase(scalar::UngroupedPhase::Order);
                        builder.validate_hidden_keys(
                            ordering::sort_expressions(&s.sort_clause)?,
                            &targets,
                            &identities,
                            &scope,
                            OutputClause::OrderBy,
                            true,
                        )?
                    } else {
                        (vec![], None)
                    };
                if let Some(hidden_location) =
                    hidden_order_location.filter(|_| aggregate && distinct)
                {
                    return Err(D::new(
                        Code::InvalidName,
                        hidden_location,
                        "ORDER BY",
                        "for SELECT DISTINCT, ORDER BY expressions must appear in select list",
                    ));
                }
                builder.check_key_windows(&order_windows, &scope, aggregate)?;
                let distinct_capability = if distinct_on && aggregate {
                    builder.ungrouped_phase(scalar::UngroupedPhase::Order);
                    let (windows, capability) = builder.validate_hidden_keys(
                        &s.distinct_clause,
                        &targets,
                        &identities,
                        &scope,
                        OutputClause::DistinctOn,
                        true,
                    )?;
                    builder.check_key_windows(&windows, &scope, aggregate)?;
                    capability
                } else {
                    None
                };
                if let Some(error) = order_capability.or(distinct_capability) {
                    return Err(error);
                }
                Ok((projected, projected_types, having, hidden_order_location))
            })?;
        if hidden_order_location.is_some() && aggregate {
            return Err(D::new(
                Code::Unsupported,
                -1,
                "ORDER BY",
                if s.limit_count.is_some() {
                    "aggregate TopK keys must reference one selected output"
                } else {
                    "aggregate ORDER BY keys must reference selected outputs"
                },
            ));
        }
        if aggregate {
            input = self.rel(RelationKind::Aggregate {
                input,
                keys,
                aggregates: self.aggregates.clone(),
            })?;
        }
        input = self.attach_scalar_subqueries(
            input,
            aggregated_scalars.into_iter().map(|scalar| (scalar, -1)),
        )?;
        if let Some(h) = having {
            input = self.rel(RelationKind::Filter {
                input,
                condition: h.id,
            })?;
        }
        // Windows see the grouped, HAVING-filtered rows (PostgreSQL's
        // WindowAgg sits above Agg and below the projection, DISTINCT,
        // ORDER BY and LIMIT).
        input = self.window_relations(input)?;
        // PostgreSQL evaluates a window call written in ORDER BY like one in
        // the SELECT list; this frontend only translates SELECT-list calls.
        if let Some(item) = s.sort_clause.iter().find(|item| {
            matches!(&item.node, Some(N::SortBy(sort))
                if sort.node.as_deref().is_some_and(windows::has_window))
        }) {
            return Err(unsupported(
                item,
                "window calls in ORDER BY are not admitted; select the window call and order by its output",
            ));
        }
        if let Some(item) = s
            .distinct_clause
            .iter()
            .find(|item| windows::has_window(item))
        {
            if !aggregate {
                let (definitions, _) = self.validate_hidden_keys(
                    &s.distinct_clause,
                    &targets,
                    &identities,
                    &scope,
                    OutputClause::DistinctOn,
                    false,
                )?;
                for definition in &definitions {
                    if let Err(error) =
                        self.check_key_windows(std::slice::from_ref(definition), &scope, false)
                    {
                        if error.code != Code::Unsupported {
                            return Err(error);
                        }
                    }
                }
            }
            return Err(unsupported(
                item,
                "window calls in DISTINCT ON are not admitted; select the window call and use its output",
            ));
        }
        // ORDER BY keys that are not selected outputs (hidden keys) order the
        // rows before the projection drops them: a Sort (and a LIMIT's
        // Limit) below the row-local Project, which keeps their order.
        let mut pre_projection_order = false;
        let mut unselected_code = Code::InvalidName;
        for item in &s.sort_clause {
            if pre_projection_order && !distinct {
                break;
            }
            let N::SortBy(sort) = node(item)? else {
                return Err(unsupported(item, "invalid ORDER BY item"));
            };
            let expression = required(&sort.node)?;
            if self
                .order_target(
                    expression,
                    &targets,
                    &identities,
                    &scope,
                    OutputClause::OrderBy,
                )?
                .is_none()
            {
                if distinct {
                    if let Err(error) = self.validate_distinct_order_expression(expression, &scope)
                    {
                        let whole_row = column_refs(expression).iter().any(|column| {
                            names(&column.fields).ok().is_some_and(|parts| {
                                scope
                                    .column(&parts, column.location)
                                    .is_err_and(|diagnostic| diagnostic.code == Code::Unsupported)
                            })
                        });
                        if error.code != Code::Unsupported || !whole_row {
                            return Err(error);
                        }
                    }
                    if self.unselected_order_code(expression, &identities, &scope)
                        == Code::Unsupported
                    {
                        unselected_code = Code::Unsupported;
                    }
                }
                pre_projection_order = true;
            }
        }
        if let Some(offset) = &s.limit_offset {
            return Err(self.refuse_offset(offset));
        }
        if distinct_on {
            let (partition, order) = self.distinct_on_keys(
                &s.distinct_clause,
                &s.sort_clause,
                (&targets, &identities, &projected, &projected_types),
                &scope,
                aggregate,
            )?;
            let row_number = self.field();
            input = self.rel(RelationKind::Window {
                input,
                partition,
                order: order.clone(),
                functions: vec![WindowExpr {
                    output: row_number,
                    name: format!("window_{}", row_number.0),
                    function: WindowFunction::RowNumber,
                    frame: WindowFrame::default(),
                }],
            })?;
            let row_number = self.field_ref(row_number, ValueType::int64(false), -1)?;
            let one = self.literal(Literal::Int64(1), ValueType::int64(false), -1)?;
            let condition = self.call(
                Operation::Equal.id(),
                vec![row_number, one],
                ValueType::boolean(false),
                -1,
            )?;
            input = self.rel(RelationKind::Filter {
                input,
                condition: condition.id,
            })?;
            if !order.is_empty() {
                input = self.rel(RelationKind::Sort { input, keys: order })?;
            }
            if let Some(limit) = &s.limit_count {
                if pg::LimitOption::try_from(s.limit_option).ok() == Some(pg::LimitOption::WithTies)
                {
                    return Err(unsupported(limit, "LIMIT WITH TIES"));
                }
                input = self.rel(RelationKind::Limit {
                    input,
                    count: self.limit_count(limit)?,
                })?;
            }
        } else if pre_projection_order {
            if distinct {
                // PostgreSQL: "for SELECT DISTINCT, ORDER BY expressions must
                // appear in select list".
                return Err(D::new(
                    unselected_code,
                    -1,
                    "ORDER BY",
                    "for SELECT DISTINCT, ORDER BY expressions must appear in select list",
                ));
            }
            if let Some(limit) = &s.limit_count {
                if pg::LimitOption::try_from(s.limit_option).ok() == Some(pg::LimitOption::WithTies)
                {
                    return Err(unsupported(limit, "LIMIT WITH TIES"));
                }
            }
            let keys = self.order_keys(
                &s.sort_clause,
                (&targets, &identities, &projected, &projected_types),
                &scope,
                Some(&scope),
            )?;
            input = self.rel(RelationKind::Sort { input, keys })?;
            if let Some(limit) = &s.limit_count {
                input = self.rel(RelationKind::Limit {
                    input,
                    count: self.limit_count(limit)?,
                })?;
            }
        }
        input = self.rel(RelationKind::Project {
            input,
            expressions: projected.clone(),
        })?;
        if pre_projection_order {
            self.sort_input_projects.push(input);
        }
        if distinct {
            input = self.distinct(input, &mut projected, &projected_types)?;
        }
        if !distinct_on && !s.sort_clause.is_empty() && hidden_order_location.is_none() {
            input = if let Some(limit) = &s.limit_count {
                self.top_k(
                    input,
                    &s.sort_clause,
                    limit,
                    s.limit_option,
                    (&targets, &identities, &projected, &projected_types),
                    &scope,
                )?
            } else {
                let keys = self.order_keys(
                    &s.sort_clause,
                    (&targets, &identities, &projected, &projected_types),
                    &scope,
                    None,
                )?;
                self.rel(RelationKind::Sort { input, keys })?
            };
        } else if !distinct_on && s.sort_clause.is_empty() && s.limit_count.is_some() {
            let limit = s.limit_count.as_ref().expect("checked above");
            let count = self.limit_count(limit)?;
            input = self.rel(RelationKind::Limit { input, count })?;
        }
        let columns = projected
            .iter()
            .zip(&projected_types)
            .map(|(projected, ty)| Column {
                id: projected.output,
                name: projected.name.clone(),
                qualifiers: vec![],
                ty: ty.clone(),
            })
            .collect();
        Ok((
            input,
            Scope {
                columns,
                relations: BTreeSet::new(),
                scalar_subqueries: BTreeMap::new(),
                aggregated_scalar_subqueries: BTreeMap::new(),
                outer: None,
            },
        ))
    }

    /// SELECT DISTINCT: an Aggregate over the projection whose keys are
    /// every selected output and which computes no aggregate, so each
    /// distinct row (NULLs grouping together, as DISTINCT compares them)
    /// appears once. The outputs are renamed to the Aggregate's keys, which
    /// later ORDER BY / LIMIT read.
    fn distinct(
        &mut self,
        input: RelationId,
        projected: &mut [NamedExpr],
        projected_types: &[ValueType],
    ) -> Result<RelationId> {
        let mut keys = Vec::with_capacity(projected.len());
        for (output, ty) in projected.iter_mut().zip(projected_types) {
            if !cugeo_geometry_plan::catalog::grouping_key_type(&ty.data) {
                return Err(D::new(
                    Code::Unsupported,
                    -1,
                    "SELECT DISTINCT",
                    format!(
                        "output {:?} is of a type DISTINCT cannot compare yet; admitted: \
                         Boolean, int4/int8, float8, numeric, text, date and timestamp",
                        output.name
                    ),
                ));
            }
            let value = self.field_ref(output.output, ty.clone(), -1)?;
            let key = self.field();
            self.field_presentation.insert(key, value.presentation);
            keys.push(NamedExpr {
                output: key,
                name: output.name.clone(),
                expression: value.id,
            });
            output.output = key;
        }
        self.rel(RelationKind::Aggregate {
            input,
            keys,
            aggregates: vec![],
        })
    }

    fn bind_scalar_subqueries(
        &mut self,
        select: &pg::SelectStmt,
        scope: &mut Scope,
    ) -> Result<Vec<(RelationId, i32)>> {
        let mut roots = Vec::new();
        for target in &select.target_list {
            let N::ResTarget(target) = node(target)? else {
                return Err(unsupported(target, "invalid SELECT target"));
            };
            roots.push(required(&target.val)?);
        }
        roots.extend(select.where_clause.as_deref());
        roots.extend(select.having_clause.as_deref());
        roots.extend(
            select
                .distinct_clause
                .iter()
                .filter(|item| item.node.is_some()),
        );
        roots.extend(&select.group_clause);
        for item in &select.sort_clause {
            let N::SortBy(sort) = node(item)? else {
                return Err(unsupported(item, "invalid ORDER BY item"));
            };
            roots.push(required(&sort.node)?);
        }

        let mut sublinks = Vec::new();
        for root in roots {
            let mut stack = vec![root];
            while let Some(candidate) = stack.pop() {
                if matches!(candidate.node, Some(N::SubLink(_))) {
                    sublinks.push(candidate);
                } else {
                    stack.extend(children(candidate));
                }
            }
        }

        let mut scalars = Vec::new();
        for sublink_node in sublinks {
            let key = scalar_subquery_key(sublink_node);
            if scope.scalar_subqueries.contains_key(&key) {
                continue;
            }
            let (scalarized, column) = self.scalar_sublink(sublink_node, scope)?;
            scope.scalar_subqueries.insert(key, column);
            scalars.push((scalarized, location(sublink_node)));
        }
        Ok(scalars)
    }

    fn attach_scalar_subqueries(
        &mut self,
        mut input: RelationId,
        scalars: impl IntoIterator<Item = (RelationId, i32)>,
    ) -> Result<RelationId> {
        for (scalarized, location) in scalars {
            let condition =
                self.literal(Literal::Boolean(true), ValueType::boolean(false), location)?;
            input = self.rel(RelationKind::Join {
                left: input,
                right: scalarized,
                join: JoinKind::Inner,
                condition: condition.id,
            })?;
        }
        Ok(input)
    }

    fn filter_with_scalars(
        &mut self,
        mut input: RelationId,
        scope: &Scope,
        condition: Option<&pg::Node>,
        scalars: Vec<(RelationId, i32)>,
    ) -> Result<RelationId> {
        let (source, dependent) = if condition.is_some_and(has_scalar_subquery) {
            (None, condition)
        } else {
            (condition, None)
        };
        if let Some(guard) = source {
            let condition = self.expr(guard, scope, Some(DataType::Boolean), false, 0)?;
            input = self.rel(RelationKind::Filter {
                input,
                condition: condition.id,
            })?;
        }
        input = self.attach_scalar_subqueries(input, scalars)?;
        if let Some(guard) = dependent {
            let condition = self.expr(guard, scope, Some(DataType::Boolean), false, 0)?;
            input = self.rel(RelationKind::Filter {
                input,
                condition: condition.id,
            })?;
        }
        Ok(input)
    }

    /// Binds again, as constants over the aggregate's output, the scalar
    /// subqueries an aggregate SELECT reads after aggregation: in HAVING, or
    /// in a target, ORDER BY or DISTINCT ON key outside every aggregate
    /// argument. Each occurrence is also hoisted over the aggregate's input (where WHERE,
    /// GROUP BY and aggregate arguments read it); a copy nothing reads is
    /// dropped by Normalize. Returns the Scalarize relations, in occurrence
    /// order, for the caller to join after the Aggregate.
    fn bind_aggregated_scalar_subqueries(
        &mut self,
        select: &pg::SelectStmt,
        scope: &mut Scope,
    ) -> Result<Vec<RelationId>> {
        let mut roots = Vec::new();
        for target in &select.target_list {
            let N::ResTarget(target) = node(target)? else {
                return Err(unsupported(target, "invalid SELECT target"));
            };
            roots.push(required(&target.val)?);
        }
        roots.extend(select.having_clause.as_deref());
        roots.extend(
            select
                .distinct_clause
                .iter()
                .filter(|item| item.node.is_some()),
        );
        for item in &select.sort_clause {
            let N::SortBy(sort) = node(item)? else {
                return Err(unsupported(item, "invalid ORDER BY item"));
            };
            roots.push(required(&sort.node)?);
        }
        let mut relations = Vec::new();
        for root in roots {
            let mut stack = vec![root];
            while let Some(candidate) = stack.pop() {
                if is_aggregate_call(candidate) {
                    continue;
                }
                if !matches!(candidate.node, Some(N::SubLink(_))) {
                    stack.extend(children(candidate));
                    continue;
                }
                let key = scalar_subquery_key(candidate);
                if scope.aggregated_scalar_subqueries.contains_key(&key) {
                    continue;
                }
                // The input-side hoist already checked the form.
                let (scalarized, column) = self.scalar_sublink(candidate, scope)?;
                relations.push(scalarized);
                scope.aggregated_scalar_subqueries.insert(key, column);
            }
        }
        Ok(relations)
    }
}
