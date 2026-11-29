// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! LATERAL scalar projections and per-row nearest-neighbor joins.
//!
//! `left CROSS JOIN LATERAL (SELECT targets FROM inner [WHERE local]
//! ORDER BY outer_geom <-> inner_geom LIMIT k) [alias]` lowers to KnnJoin
//! with KnnAbsent::RankLast. Targets outside the retained k rows demand no
//! evaluation. The right input is lateral FROM/WHERE; INNER JOIN LATERAL
//! ON sees only that join's inputs. Earlier comma items are visible.
//!
//! The key is ascending `<->` or two-argument ST_Distance, NULLs last, with
//! one operand from each side. A scalar projection has no FROM, WHERE,
//! ordering or limit. Both forms refuse LEFT JOIN LATERAL, query-level
//! grouping/aggregates/windows, DISTINCT, WITH and set operations. Nearest
//! joins also refuse other keys, OFFSET, LIMIT WITH TIES, nonliteral k or k
//! outside 1..=2147483647, outer references outside the key, geography, and
//! nested/aliased joins that read earlier comma items.

use super::from::join_alias;
use super::*;

/// The enclosing query levels `node`'s column references resolve at (0: its
/// own FROM items), or `None` when a name resolves nowhere (binding reports
/// it). A qualified star counts at the level whose FROM items it names.
fn reference_levels(node: &pg::Node, scope: &Scope) -> Option<BTreeSet<usize>> {
    let mut levels = BTreeSet::new();
    for column in column_refs(node) {
        let star = column
            .fields
            .last()
            .is_some_and(|field| matches!(field.node, Some(N::AStar(_))));
        let level = if star {
            let qualifier = names(&column.fields[..column.fields.len() - 1]).ok()?;
            star_level(&qualifier, scope)?
        } else {
            scope.level(&names(&column.fields).ok()?)?
        };
        levels.insert(level);
    }
    Some(levels)
}

fn star_level(qualifier: &[String], scope: &Scope) -> Option<usize> {
    if qualifier.is_empty() || scope.relations.contains(qualifier) {
        return Some(0);
    }
    star_level(qualifier, scope.outer.as_deref()?).map(|level| level + 1)
}

/// Whether a column reference anywhere in `nodes`, nested subqueries
/// included, names a column or relation of one of `scopes`, or a qualified
/// star names a relation of one.
fn names_any(nodes: &[&pg::Node], scopes: &[&Scope]) -> bool {
    nodes
        .iter()
        .filter_map(|node| node.node.as_ref())
        .flat_map(|node| node.nodes())
        .any(|(found, ..)| match found {
            pg_query::NodeRef::ColumnRef(column) => match column.fields.split_last() {
                Some((last, qualifier)) if matches!(last.node, Some(N::AStar(_))) => {
                    names(qualifier)
                        .is_ok_and(|qualifier| scopes.iter().any(|s| s.names_qualifier(&qualifier)))
                }
                _ => names(&column.fields)
                    .is_ok_and(|parts| scopes.iter().any(|scope| scope.resolves(&parts))),
            },
            _ => false,
        })
}

/// Whether `error` is invalid SQL, which the reference rejects, rather
/// than a missing capability, an unsupported meaning or a resource limit.
fn reference_rejects(error: &D) -> bool {
    !matches!(
        error.code,
        Code::Unsupported
            | Code::UnadmittedType
            | Code::UnadmittedFunction
            | Code::UnadmittedForm
            | Code::MissingDeclaration
            | Code::LimitExceeded
            | Code::Binder
    )
}

fn lateral_unsupported(location: i32, detail: impl ToString) -> D {
    D::new(Code::Unsupported, location, "LATERAL", detail)
}

/// `scope` with each column's field renamed by `renamed`.
fn renamed_scope(scope: &Scope, renamed: &BTreeMap<FieldId, FieldId>) -> Scope {
    let mut scope = scope.clone();
    for column in &mut scope.columns {
        column.id = renamed[&column.id];
    }
    scope
}

struct LateralContext<'a> {
    range: &'a pg::RangeSubselect,
    quals: Option<&'a pg::Node>,
    at: i32,
}

impl Builder<'_> {
    fn scalar_lateral(
        &mut self,
        left: RelationId,
        ls: Scope,
        earlier: Option<&(RelationId, Scope)>,
        select: &pg::SelectStmt,
        context: LateralContext<'_>,
    ) -> Result<(RelationId, Scope, bool)> {
        let at = context.at;
        if select.where_clause.is_some()
            || !select.sort_clause.is_empty()
            || select.limit_count.is_some()
            || select.limit_offset.is_some()
            || select.limit_option != pg::LimitOption::Default as i32
        {
            return Err(lateral_unsupported(
                at,
                "a scalar LATERAL SELECT must return one row without WHERE, ORDER BY or LIMIT",
            ));
        }
        let reads_earlier = earlier.is_some_and(|(_, scope)| {
            select
                .target_list
                .iter()
                .any(|target| names_any(&[target], &[scope]))
        });
        let (mut input, mut visible, absorbed) = match (earlier, reads_earlier) {
            (Some((earlier_input, earlier_scope)), true) => {
                let (input, scope) =
                    self.cross_join(*earlier_input, earlier_scope.clone(), left, ls.clone(), at)?;
                (input, scope, true)
            }
            _ => (left, ls.clone(), false),
        };
        for target in &select.target_list {
            let N::ResTarget(written) = node(target)? else {
                return Err(unsupported(target, "invalid SELECT target"));
            };
            let value = required(&written.val)?;
            if let N::ColumnRef(column) = node(value)? {
                if column.fields.len() == 1 && matches!(column.fields[0].node, Some(N::AStar(_))) {
                    return Err(D::star(
                        Code::InvalidName,
                        column.location,
                        &[],
                        "no relation to expand",
                    ));
                }
            }
            if has_aggregate(value) || windows::has_window(value) {
                return Err(lateral_unsupported(
                    location(target),
                    "aggregates and windows in a scalar LATERAL SELECT are not admitted",
                ));
            }
        }
        let scalars = self.bind_scalar_subqueries(select, &mut visible)?;
        input = self.attach_scalar_subqueries(input, scalars)?;
        let targets = self.targets(&select.target_list, &visible, false)?;
        let mut values = Vec::with_capacity(targets.len());
        for target in &targets {
            if target.bound.is_none() {
                self.infer(&target.node, &visible, None, 0)?;
            }
            values.push(self.target_expr(target, &visible, false)?);
        }
        let (relation, scope) =
            self.finish_lateral_projection(input, visible, &ls, &targets, values, context)?;
        Ok((relation, scope, absorbed))
    }

    /// The join `j` (`larg [CROSS | INNER] JOIN LATERAL (...) [alias] [ON
    /// quals]`) at `n`. With `earlier`, the relation and scope of the comma
    /// items before it in the same FROM, which the LATERAL may also read; the
    /// result then holds their rows and columns first, as a comma join does.
    pub(super) fn join_lateral(
        &mut self,
        n: &pg::Node,
        j: &pg::JoinExpr,
        depth: usize,
        earlier: Option<(RelationId, Scope)>,
    ) -> Result<(RelationId, Scope)> {
        if j.is_natural || !j.using_clause.is_empty() || j.join_using_alias.is_some() {
            return Err(unsupported(n, "NATURAL/USING joins are not admitted"));
        }
        let rarg = required(&j.rarg)?;
        let Some(N::RangeSubselect(range)) = &rarg.node else {
            return Err(D::new(Code::Syntax, location(n), "AST", "missing LATERAL"));
        };
        if pg::JoinType::try_from(j.jointype).ok() != Some(pg::JoinType::JoinInner) {
            return Err(lateral_unsupported(
                location(rarg),
                "only CROSS and INNER JOIN LATERAL are admitted",
            ));
        }
        let (left, ls) = self.from(required(&j.larg)?, depth + 1)?;
        self.visit(depth + 1, rarg)?;
        let (relation, mut scope, absorbed) =
            self.lateral_join(left, ls, earlier.as_ref(), rarg, range, j.quals.as_deref())?;
        if absorbed {
            if j.alias.is_some() {
                return Err(lateral_unsupported(
                    location(rarg),
                    "a JOIN LATERAL under a join alias may not read the comma items before it",
                ));
            }
            return Ok((relation, scope));
        }
        join_alias(&mut scope, j.alias.as_ref())?;
        match earlier {
            Some((input, earlier)) => self.cross_join(input, earlier, relation, scope, location(n)),
            None => Ok((relation, scope)),
        }
    }

    /// `left` joined (CROSS, or INNER on `quals`) with the LATERAL derived
    /// table `item`, whose SELECT `range` holds. With `earlier` (comma items
    /// before an explicit JOIN LATERAL), the lateral may also read them; the
    /// returned flag says it did, and the relation and scope then start with
    /// `earlier`'s rows and columns.
    pub(super) fn lateral_join(
        &mut self,
        left: RelationId,
        ls: Scope,
        earlier: Option<&(RelationId, Scope)>,
        item: &pg::Node,
        range: &pg::RangeSubselect,
        quals: Option<&pg::Node>,
    ) -> Result<(RelationId, Scope, bool)> {
        let at = location(item);
        let context = LateralContext { range, quals, at };
        let subquery = required(&range.subquery)?;
        let N::SelectStmt(select) = node(subquery)? else {
            return Err(unsupported(subquery, "derived table must contain SELECT"));
        };
        if select.with_clause.is_some()
            || !select.distinct_clause.is_empty()
            || !select.group_clause.is_empty()
            || select.group_distinct
            || select.having_clause.is_some()
            || !select.window_clause.is_empty()
            || !select.values_lists.is_empty()
            || select.into_clause.is_some()
            || !select.locking_clause.is_empty()
            || select.op != pg::SetOperation::SetopNone as i32
            || select.larg.is_some()
            || select.rarg.is_some()
        {
            return Err(lateral_unsupported(
                at,
                "a LATERAL SELECT must be a scalar projection with no FROM or \
                 SELECT ... FROM ... [WHERE ...] ORDER BY outer <-> inner LIMIT k; \
                 neither form admits WITH, DISTINCT, grouping, windows or set operations",
            ));
        }
        if select.from_clause.is_empty() {
            return self.scalar_lateral(left, ls, earlier, select, context);
        }
        let visible = match earlier {
            Some((_, earlier)) => earlier.clone().merge(ls.clone())?,
            None => ls.clone(),
        };
        let (k, order) = self
            .lateral_top_k(select, at)
            .map_err(|refusal| self.lateral_shape_refusal(select, &visible, refusal))?;
        for target in &select.target_list {
            let value = match node(target)? {
                N::ResTarget(written) => required(&written.val)?,
                _ => target,
            };
            if has_aggregate(value) || windows::has_window(value) {
                return Err(lateral_unsupported(
                    location(target),
                    "aggregates and window calls in a LATERAL SELECT are not admitted",
                ));
            }
        }
        // A name of the enclosing FROM items read where this dialect binds
        // the lateral SELECT without them (its FROM, its targets' subqueries)
        // fails to resolve; that is a correlation PostgreSQL admits.
        let enclosing = self.earlier_items.clone();
        let enclosing: Vec<&Scope> = [Some(&visible), enclosing.as_ref()]
            .into_iter()
            .flatten()
            .collect();
        let correlated = |error: D, nodes: &[&pg::Node]| {
            if error.code == Code::InvalidName && names_any(nodes, &enclosing) {
                lateral_unsupported(
                    at,
                    "a LATERAL SELECT may reference the enclosing FROM items only in its \
                     ORDER BY key",
                )
            } else {
                error
            }
        };
        let body: Vec<&pg::Node> = select
            .from_clause
            .iter()
            .chain(select.where_clause.as_deref())
            .chain(&select.target_list)
            .collect();
        let inner = self
            .plain_subquery_input(select, &visible, false)
            .map_err(|error| correlated(error, &body))?;
        if let Some(conjunct) = inner.correlated.first() {
            return Err(lateral_unsupported(
                location(conjunct),
                "a LATERAL WHERE conjunct may not reference the enclosing FROM items; \
                 only the ORDER BY key may",
            ));
        }
        let (mut input, mut scope) = (inner.input, inner.scope);
        for target in &select.target_list {
            let N::ResTarget(written) = node(target)? else {
                return Err(unsupported(target, "invalid SELECT target"));
            };
            let value = required(&written.val)?;
            if reference_levels(value, &scope).is_some_and(|levels| levels.iter().any(|&l| l > 0)) {
                return Err(lateral_unsupported(
                    location(target),
                    "a LATERAL SELECT target may not reference the enclosing FROM items; \
                     only the ORDER BY key may",
                ));
            }
        }
        // The operands: one reads only the enclosing FROM items, the other
        // only the lateral FROM items. A name that resolves nowhere is left
        // for binding to report.
        let levels = |operand: &pg::Node| reference_levels(operand, &scope);
        let (outer, inner_operand) = match (levels(order[0]), levels(order[1])) {
            (Some(a), Some(b)) if a == BTreeSet::from([1]) && b == BTreeSet::from([0]) => {
                (order[0], order[1])
            }
            (Some(a), Some(b)) if a == BTreeSet::from([0]) && b == BTreeSet::from([1]) => {
                (order[1], order[0])
            }
            (Some(_), Some(_)) => {
                return Err(lateral_unsupported(
                    location(order[0]),
                    "the LATERAL ORDER BY distance must compare a geometry of the enclosing \
                     FROM items with one of the lateral FROM items",
                ))
            }
            _ => (order[0], order[1]),
        };
        let targets_only = pg::SelectStmt {
            target_list: select.target_list.clone(),
            ..Default::default()
        };
        let target_nodes: Vec<&pg::Node> = select.target_list.iter().collect();
        let scalars = self
            .bind_scalar_subqueries(&targets_only, &mut scope)
            .map_err(|error| correlated(error, &target_nodes))?;
        input = self.attach_scalar_subqueries(input, scalars)?;
        let targets = self
            .targets(&select.target_list, &scope, !select.from_clause.is_empty())
            .map_err(|error| correlated(error, &target_nodes))?;
        let mut values = Vec::with_capacity(targets.len());
        for target in &targets {
            if target.bound.is_none() {
                self.infer(&target.node, &scope, None, 0)?;
            }
            values.push(self.target_expr(target, &scope, false)?);
        }
        let geometry = Some(generic_geometry().data);
        let earlier_items = self.earlier_items.clone();
        let earlier_only: Vec<&Scope> = earlier_items.iter().collect();
        let outer_error = |error: D| {
            if error.code == Code::InvalidName && names_any(&[outer], &earlier_only) {
                lateral_unsupported(
                    location(outer),
                    "a JOIN LATERAL nested in a join tree may read only that join's left input, \
                     not the comma items before it",
                )
            } else {
                error
            }
        };
        self.infer(outer, &visible, geometry.clone(), 0)
            .map_err(outer_error)?;
        let query = self
            .expr(outer, &visible, geometry.clone(), false, 0)
            .map_err(outer_error)?;
        self.infer(inner_operand, &scope, geometry.clone(), 0)?;
        let target = self.expr(inner_operand, &scope, geometry, false, 0)?;
        for operand in [&query, &target] {
            match operand.ty.data {
                DataType::Geometry(_) => {}
                DataType::Geography(_) => {
                    return Err(lateral_unsupported(
                        at,
                        "geography nearest-neighbor ordering is not admitted",
                    ))
                }
                _ => {
                    return Err(D::new(
                        Code::TypeMismatch,
                        at,
                        "<->",
                        "geometry operands required",
                    ))
                }
            }
        }
        // With earlier comma items, the query reads them when one of its
        // columns is theirs; the kNN then runs over their product with the
        // join's left input.
        let absorbed = match earlier {
            Some((_, earlier)) => column_refs(outer).into_iter().any(|column| {
                names(&column.fields).is_ok_and(|parts| {
                    visible
                        .column(&parts, -1)
                        .is_ok_and(|found| earlier.columns.iter().any(|c| c.id == found.id))
                })
            }),
            None => false,
        };
        let (left, carried) = match (absorbed, earlier) {
            (true, Some((earlier, _))) => {
                let always = self.literal(Literal::Boolean(true), ValueType::boolean(false), at)?;
                let product = self.rel(RelationKind::Join {
                    left: *earlier,
                    right: left,
                    join: JoinKind::Inner,
                    condition: always.id,
                })?;
                (product, visible.clone())
            }
            _ => (left, ls.clone()),
        };
        let pairs = self.rel(RelationKind::KnnJoin {
            left,
            right: input,
            query: query.id,
            target: target.id,
            selection: cugeo_geometry_plan::KnnSelection::FixedK(k),
            distance: KnnDistanceMode::Planar,
            absent: KnnAbsent::RankLast,
        })?;
        let (relation, scope) =
            self.finish_lateral_projection(pairs, carried, &ls, &targets, values, context)?;
        Ok((relation, scope, absorbed))
    }

    fn finish_lateral_projection(
        &mut self,
        input: RelationId,
        carried: Scope,
        ls: &Scope,
        targets: &[Target],
        values: Vec<Scalar>,
        context: LateralContext<'_>,
    ) -> Result<(RelationId, Scope)> {
        let LateralContext { range, quals, at } = context;
        let mut projected = Vec::with_capacity(carried.columns.len() + targets.len());
        let mut renamed = BTreeMap::new();
        for column in &carried.columns {
            let value = self.field_ref(column.id, column.ty.clone(), at)?;
            let output = self.field();
            self.field_presentation
                .insert(output, value.presentation.output());
            projected.push(NamedExpr {
                output,
                name: column.name.clone(),
                expression: value.id,
            });
            renamed.insert(column.id, output);
        }
        let (qualifiers, renames) = match &range.alias {
            Some(alias) => (vec![vec![alias.aliasname.clone()]], names(&alias.colnames)?),
            None => (Vec::new(), Vec::new()),
        };
        if renames.len() > targets.len() {
            return Err(D::new(
                Code::InvalidName,
                at,
                range
                    .alias
                    .as_ref()
                    .map_or("derived table", |alias| alias.aliasname.as_str()),
                "too many derived-table column aliases",
            ));
        }
        let mut columns = Vec::with_capacity(targets.len());
        for (index, (target, value)) in targets.iter().zip(values).enumerate() {
            let output = self.field();
            self.field_presentation
                .insert(output, value.presentation.output());
            projected.push(NamedExpr {
                output,
                name: target.name.clone(),
                expression: value.id,
            });
            columns.push(Column {
                id: output,
                name: renames.get(index).unwrap_or(&target.name).clone(),
                qualifiers: qualifiers.clone(),
                ty: value.ty,
            });
        }
        let mut relation = self.rel(RelationKind::Project {
            input,
            expressions: projected,
        })?;
        let lateral = Scope {
            columns,
            relations: qualifiers.iter().cloned().collect(),
            ..Scope::default()
        };
        let scope = renamed_scope(&carried, &renamed).merge(lateral.clone())?;
        let always = |condition: &pg::Node| {
            matches!(&condition.node, Some(N::AConst(c))
                if matches!(c.val, Some(pg::a_const::Val::Boolval(ref value)) if value.boolval))
        };
        if let Some(condition) = quals.filter(|condition| !always(condition)) {
            let on = renamed_scope(ls, &renamed).merge(lateral)?;
            self.infer(condition, &on, Some(DataType::Boolean), 0)?;
            let condition = self.expr(condition, &on, Some(DataType::Boolean), false, 0)?;
            relation = self.rel(RelationKind::Filter {
                input: relation,
                condition: condition.id,
            })?;
        }
        Ok((relation, scope))
    }

    /// `refusal`, the top-k recognizer's refusal of the LATERAL SELECT
    /// `select`, or the error PostgreSQL raises first analyzing `select` in
    /// its own scope over `visible`, the FROM items it may read: its FROM,
    /// then its targets, WHERE and ORDER BY keys in that order. A missing
    /// capability or unsupported meaning in an expression is valid SQL there,
    /// so the next expression is analyzed. A bare name or position key, which
    /// may name an output column, is not analyzed; an aggregate or window
    /// call, or a subquery, which this analysis does not bind, keeps
    /// `refusal`.
    fn lateral_shape_refusal(&mut self, select: &pg::SelectStmt, visible: &Scope, refusal: D) -> D {
        if refusal.code != Code::Unsupported {
            return refusal;
        }
        let mut expressions = Vec::new();
        for target in &select.target_list {
            let Some(N::ResTarget(written)) = target.node.as_ref() else {
                return refusal;
            };
            expressions.extend(written.val.as_deref().map(|value| (value, None)));
        }
        if let Some(condition) = select.where_clause.as_deref() {
            expressions.push((condition, Some(DataType::Boolean)));
        }
        for item in &select.sort_clause {
            let Some(N::SortBy(sort)) = item.node.as_ref() else {
                return refusal;
            };
            match sort.node.as_deref().and_then(|key| key.node.as_ref()) {
                Some(N::ColumnRef(column)) if column.fields.len() == 1 => {}
                Some(N::AConst(_)) => {}
                _ => expressions.extend(sort.node.as_deref().map(|key| (key, None))),
            }
        }
        if expressions.iter().any(|(expression, _)| {
            has_aggregate(expression)
                || windows::has_window(expression)
                || has_scalar_subquery(expression)
        }) {
            return refusal;
        }
        let from = pg::SelectStmt {
            from_clause: select.from_clause.clone(),
            ..Default::default()
        };
        let scope = match self.plain_subquery_input(&from, visible, false) {
            Ok(input) => input.scope,
            Err(error) if reference_rejects(&error) => return error,
            Err(_) => return refusal,
        };
        for (expression, expected) in expressions {
            let analysis = self
                .infer(expression, &scope, expected.clone(), 0)
                .and_then(|()| self.expr(expression, &scope, expected, false, 0));
            match analysis {
                Err(error) if reference_rejects(&error) => return error,
                _ => {}
            }
        }
        refusal
    }

    /// The LIMIT k and the two distance operands of a LATERAL SELECT's
    /// ORDER BY.
    fn lateral_top_k<'a>(
        &self,
        select: &'a pg::SelectStmt,
        at: i32,
    ) -> Result<(i64, [&'a pg::Node; 2])> {
        if let Some(offset) = &select.limit_offset {
            return Err(lateral_unsupported(
                location(offset),
                "OFFSET in a LATERAL SELECT is not admitted",
            ));
        }
        if pg::LimitOption::try_from(select.limit_option).ok() == Some(pg::LimitOption::WithTies) {
            return Err(lateral_unsupported(at, "LIMIT WITH TIES is not admitted"));
        }
        let shape = "a LATERAL SELECT must end in ORDER BY outer <-> inner LIMIT k \
                     (ascending, NULLS LAST, one key)";
        let [item] = select.sort_clause.as_slice() else {
            return Err(lateral_unsupported(at, shape));
        };
        let N::SortBy(sort) = node(item)? else {
            return Err(lateral_unsupported(at, shape));
        };
        let ascending = matches!(
            pg::SortByDir::try_from(sort.sortby_dir).ok(),
            Some(pg::SortByDir::SortbyDefault | pg::SortByDir::SortbyAsc)
        );
        let nulls_last = matches!(
            pg::SortByNulls::try_from(sort.sortby_nulls).ok(),
            Some(pg::SortByNulls::SortbyNullsDefault | pg::SortByNulls::SortbyNullsLast)
        );
        if !ascending || !nulls_last || !sort.use_op.is_empty() {
            return Err(lateral_unsupported(sort.location, shape));
        }
        let key = required(&sort.node)?;
        let operands = match node(key)? {
            N::AExpr(a) if self.distance_operator(a) => [required(&a.lexpr)?, required(&a.rexpr)?],
            N::FuncCall(call)
                if call.args.len() == 2
                    && !call.agg_star
                    && !call.agg_distinct
                    && !call.func_variadic
                    && call.agg_order.is_empty()
                    && call.agg_filter.is_none()
                    && call.over.is_none()
                    && self.function(call).ok() == Some(SqlMeaning::Distance) =>
            {
                [&call.args[0], &call.args[1]]
            }
            _ => return Err(lateral_unsupported(location(key), shape)),
        };
        let Some(limit) = select.limit_count.as_deref().filter(|l| !untyped_null(l)) else {
            return Err(lateral_unsupported(
                at,
                "a LATERAL SELECT needs a positive literal LIMIT k",
            ));
        };
        let k = self.limit_count(limit)?;
        if k == 0 || k > i32::MAX as u64 {
            return Err(lateral_unsupported(
                location(limit),
                "LATERAL LIMIT k must be in 1..=2147483647",
            ));
        }
        Ok((k as i64, operands))
    }
}
