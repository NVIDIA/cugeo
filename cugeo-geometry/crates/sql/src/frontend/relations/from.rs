// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! FROM-clause binding: table references, subqueries, comma items, joins and
//! KNN join conditions. A LATERAL right join input goes to `lateral`.
//!
//! Does not own: SELECT assembly (`relations`), ordering (`ordering`) or output
//! targets (`targets`).

use super::*;

impl Builder<'_> {
    pub(super) fn from(&mut self, n: &pg::Node, depth: usize) -> Result<(RelationId, Scope)> {
        self.visit(depth, n)?;
        match node(n)? {
            N::RangeVar(r) => {
                if !r.catalogname.is_empty() || !r.inh {
                    return Err(unsupported(
                        n,
                        "cross-database names and ONLY are not admitted",
                    ));
                }
                let unavailable_cte = if r.schemaname.is_empty() {
                    let (cte, unavailable) = self.take_visible_cte(&r.relname, r.location)?;
                    if let Some((relation, mut scope)) = cte {
                        let alias = r
                            .alias
                            .as_ref()
                            .map(|alias| alias.aliasname.clone())
                            .unwrap_or_else(|| r.relname.clone());
                        let renames = r
                            .alias
                            .as_ref()
                            .map(|alias| names(&alias.colnames))
                            .transpose()?
                            .unwrap_or_default();
                        if renames.len() > scope.columns.len() {
                            return Err(D::new(
                                Code::InvalidName,
                                r.location,
                                &alias,
                                "too many CTE reference column aliases",
                            ));
                        }
                        for (index, column) in scope.columns.iter_mut().enumerate() {
                            column.qualifiers = vec![vec![alias.clone()]];
                            if let Some(name) = renames.get(index) {
                                column.name = name.clone();
                            }
                        }
                        scope.relations = BTreeSet::from([vec![alias]]);
                        return Ok((relation, scope));
                    }
                    unavailable
                } else {
                    false
                };
                let t = match self.catalog.table(&r.schemaname, &r.relname, r.location) {
                    Ok(table) => table,
                    Err(_) if unavailable_cte => {
                        return Err(D::new(
                            Code::Unsupported,
                            r.location,
                            &r.relname,
                            "forward, cyclic, and recursive CTE references are not admitted",
                        ));
                    }
                    Err(error) => return Err(error),
                };
                let alias = r
                    .alias
                    .as_ref()
                    .map(|a| a.aliasname.clone())
                    .unwrap_or_else(|| r.relname.clone());
                let qualifiers = if r.alias.is_some() {
                    vec![vec![alias.clone()]]
                } else {
                    vec![
                        vec![r.relname.clone()],
                        vec![t.schema.clone(), r.relname.clone()],
                    ]
                };
                let renames = r
                    .alias
                    .as_ref()
                    .map(|a| names(&a.colnames))
                    .transpose()?
                    .unwrap_or_default();
                if renames.len() > t.declaration.fields.len() {
                    return Err(D::new(
                        Code::InvalidName,
                        r.location,
                        &alias,
                        "too many column aliases",
                    ));
                }
                let mut fields = vec![];
                let mut columns = vec![];
                for (i, f) in t.declaration.fields.iter().enumerate() {
                    let output = self.field();
                    if let Some(key) = t.source_types.get(&f.id) {
                        let mut presentation = SqlPresentation::new(self.base_key(key));
                        presentation.modifier = t
                            .geometry_typmods
                            .get(&f.id)
                            .cloned()
                            .map(ExprTypmod::Geometry);
                        self.field_presentation.insert(output, presentation);
                    }
                    fields.push(ReadField {
                        source: f.id,
                        output,
                    });
                    columns.push(Column {
                        id: output,
                        name: renames.get(i).unwrap_or(&f.name).clone(),
                        qualifiers: qualifiers.clone(),
                        ty: f.value_type.clone(),
                    });
                }
                Ok((
                    self.rel(RelationKind::Read {
                        input: t.declaration.name.clone(),
                        fields,
                    })?,
                    Scope {
                        columns,
                        relations: qualifiers.iter().cloned().collect(),
                        scalar_subqueries: BTreeMap::new(),
                        aggregated_scalar_subqueries: BTreeMap::new(),
                        outer: None,
                    },
                ))
            }
            N::RangeSubselect(range) => {
                if range.lateral {
                    return Err(D::new(
                        Code::Unsupported,
                        location(n),
                        "LATERAL",
                        "a LATERAL derived table is admitted only after the FROM items it \
                         references, as a comma item or the right input of a CROSS or INNER join",
                    ));
                }
                let subquery = required(&range.subquery)?;
                let N::SelectStmt(select) = node(subquery)? else {
                    return Err(unsupported(subquery, "derived table must contain SELECT"));
                };
                // A derived table that is not LATERAL reads none of the
                // FROM items beside it.
                let earlier = self.earlier_items.take();
                let selected = self.select(select, true);
                self.earlier_items = earlier;
                let (relation, mut scope) = selected?;
                // Without an alias (PostgreSQL 16 and later) the columns
                // resolve only unqualified.
                let (qualifiers, renames) = match &range.alias {
                    Some(alias) => (vec![vec![alias.aliasname.clone()]], names(&alias.colnames)?),
                    None => (Vec::new(), Vec::new()),
                };
                if renames.len() > scope.columns.len() {
                    return Err(D::new(
                        Code::InvalidName,
                        location(n),
                        range
                            .alias
                            .as_ref()
                            .map_or("derived table", |alias| alias.aliasname.as_str()),
                        "too many derived-table column aliases",
                    ));
                }
                for (index, column) in scope.columns.iter_mut().enumerate() {
                    column.qualifiers = qualifiers.clone();
                    if let Some(name) = renames.get(index) {
                        column.name = name.clone();
                    }
                }
                scope.relations = qualifiers.iter().cloned().collect();
                Ok((relation, scope))
            }
            N::JoinExpr(j) => {
                if j.is_natural || !j.using_clause.is_empty() || j.join_using_alias.is_some() {
                    return Err(unsupported(n, "NATURAL/USING joins are not admitted"));
                }
                // `A RIGHT JOIN B` binds as written; Normalize rewrites it to
                // `B LEFT JOIN A`. The SQL scope keeps A's columns first so
                // star expansion and join aliases retain the written order.
                let join = match pg::JoinType::try_from(j.jointype).ok() {
                    Some(pg::JoinType::JoinInner) => JoinKind::Inner,
                    Some(pg::JoinType::JoinLeft) => JoinKind::Left,
                    Some(pg::JoinType::JoinRight) => JoinKind::Right,
                    _ => {
                        return Err(unsupported(
                            n,
                            "only inner/left/right/cross joins are admitted",
                        ))
                    }
                };
                if matches!(&j.rarg.as_deref().and_then(|r| r.node.as_ref()),
                    Some(N::RangeSubselect(range)) if range.lateral)
                {
                    return self.join_lateral(n, j, depth, None);
                }
                let (left, mut ls) = self.from(required(&j.larg)?, depth + 1)?;
                let rarg = required(&j.rarg)?;
                let (right, mut rs) = self.from(rarg, depth + 1)?;
                let on_scope = ls.clone().merge(rs.clone())?;
                let knn = j
                    .quals
                    .as_deref()
                    .map(|qualifier| self.knn_join_condition(qualifier, &on_scope))
                    .transpose()?
                    .flatten();
                let condition = if knn.is_none() {
                    if let Some(q) = &j.quals {
                        self.infer(q, &on_scope, Some(DataType::Boolean), 0)?;
                        Some(self.expr(q, &on_scope, Some(DataType::Boolean), false, 0)?)
                    } else {
                        Some(self.literal(Literal::Boolean(true), ValueType::boolean(false), -1)?)
                    }
                } else {
                    None
                };
                if knn.is_some() && join != JoinKind::Inner {
                    return Err(D::new(
                        Code::Unsupported,
                        location(n),
                        "ST_KNN",
                        "the current exact profile admits only INNER JOIN KNN selection",
                    ));
                }
                let null_extended = match join {
                    JoinKind::Left => Some(&mut rs),
                    JoinKind::Right => Some(&mut ls),
                    _ => None,
                };
                for c in null_extended
                    .into_iter()
                    .flat_map(|scope| &mut scope.columns)
                {
                    c.ty.nullable = true;
                }
                let mut scope = ls.merge(rs)?;
                join_alias(&mut scope, j.alias.as_ref())?;
                let relation = if let Some((query, target, k, distance)) = knn {
                    self.rel(RelationKind::KnnJoin {
                        left,
                        right,
                        query: query.id,
                        target: target.id,
                        selection: cugeo_geometry_plan::KnnSelection::FixedK(k),
                        distance,
                        absent: KnnAbsent::Skip,
                    })?
                } else {
                    self.rel(RelationKind::Join {
                        left,
                        right,
                        join,
                        condition: condition.expect("ordinary join condition exists").id,
                    })?
                };
                Ok((relation, scope))
            }
            _ => Err(unsupported(n, "FROM supports declared tables and joins")),
        }
    }

    /// `input` (the FROM items before `item`, with `scope`) joined with the
    /// comma item `item`. A LATERAL item reads every item before it; a join
    /// whose right input is LATERAL may read them too.
    pub(super) fn comma_item(
        &mut self,
        input: RelationId,
        scope: Scope,
        item: &pg::Node,
    ) -> Result<(RelationId, Scope)> {
        match &item.node {
            Some(N::RangeSubselect(range)) if range.lateral => {
                self.visit(0, item)?;
                let (relation, scope, _) =
                    self.lateral_join(input, scope, None, item, range, None)?;
                Ok((relation, scope))
            }
            Some(N::JoinExpr(j))
                if matches!(&j.rarg.as_deref().and_then(|r| r.node.as_ref()),
                    Some(N::RangeSubselect(range)) if range.lateral) =>
            {
                self.visit(0, item)?;
                let earlier = self.earlier_items.replace(scope.clone());
                let joined = self.join_lateral(item, j, 0, Some((input, scope)));
                self.earlier_items = earlier;
                joined
            }
            _ => {
                let earlier = self.earlier_items.replace(scope.clone());
                let right = self.from(item, 0);
                self.earlier_items = earlier;
                let (right, rs) = right?;
                self.cross_join(input, scope, right, rs, location(item))
            }
        }
    }

    /// Every row of `left` paired with every row of `right`.
    pub(super) fn cross_join(
        &mut self,
        left: RelationId,
        ls: Scope,
        right: RelationId,
        rs: Scope,
        at: i32,
    ) -> Result<(RelationId, Scope)> {
        let scope = ls.merge(rs)?;
        let always = self.literal(Literal::Boolean(true), ValueType::boolean(false), at)?;
        let relation = self.rel(RelationKind::Join {
            left,
            right,
            join: JoinKind::Inner,
            condition: always.id,
        })?;
        Ok((relation, scope))
    }

    fn knn_join_condition(
        &mut self,
        qualifier: &pg::Node,
        scope: &Scope,
    ) -> Result<Option<(Scalar, Scalar, i64, KnnDistanceMode)>> {
        let N::FuncCall(call) = node(qualifier)? else {
            return Ok(None);
        };
        // Any other call, or one that does not resolve, is the ordinary
        // condition's to lower and refuse.
        if !matches!(self.call_meaning(call, scope), Ok(SqlMeaning::Knn)) {
            return Ok(None);
        }
        let query = self.expr(
            &call.args[0],
            scope,
            Some(generic_geometry().data),
            false,
            0,
        )?;
        let target = self.expr(
            &call.args[1],
            scope,
            Some(generic_geometry().data),
            false,
            0,
        )?;
        if !matches!(query.ty.data, DataType::Geometry(_))
            || !matches!(target.ty.data, DataType::Geometry(_))
        {
            return Err(D::new(
                Code::TypeMismatch,
                call.location,
                "ST_KNN",
                "query and target operands must be Geometry",
            ));
        }
        let k = match node(&call.args[2])? {
            N::AConst(constant) if !constant.isnull => match &constant.val {
                Some(pg::a_const::Val::Ival(value)) => i64::from(value.ival),
                Some(pg::a_const::Val::Fval(value)) => value.fval.parse::<i64>().map_err(|_| {
                    D::new(
                        Code::TypeMismatch,
                        constant.location,
                        "ST_KNN k",
                        "positive Int64 literal required",
                    )
                })?,
                _ => {
                    return Err(D::new(
                        Code::TypeMismatch,
                        constant.location,
                        "ST_KNN k",
                        "positive Int64 literal required",
                    ))
                }
            },
            other => {
                return Err(D::new(
                    Code::Unsupported,
                    location(&call.args[2]),
                    "ST_KNN k",
                    format!("positive literal required, found {other:?}"),
                ))
            }
        };
        if k <= 0 || k > i64::from(i32::MAX) {
            return Err(D::new(
                Code::Unsupported,
                location(&call.args[2]),
                "ST_KNN k",
                "literal must be in 1..=2147483647",
            ));
        }
        let use_spheroid = match node(&call.args[3])? {
            N::AConst(constant) if !constant.isnull => match &constant.val {
                Some(pg::a_const::Val::Boolval(value)) => value.boolval,
                _ => {
                    return Err(D::new(
                        Code::TypeMismatch,
                        constant.location,
                        "ST_KNN use_spheroid",
                        "non-null Boolean literal required",
                    ))
                }
            },
            _ => {
                return Err(D::new(
                    Code::Unsupported,
                    location(&call.args[3]),
                    "ST_KNN use_spheroid",
                    "non-null Boolean literal required",
                ))
            }
        };
        if use_spheroid {
            return Err(D::new(
                Code::Unsupported,
                location(&call.args[3]),
                "ST_KNN use_spheroid",
                "TRUE spheroid distance is reserved but not admitted by the planar profile",
            ));
        }
        Ok(Some((query, target, k, KnnDistanceMode::Planar)))
    }
}

/// A join alias `AS a(c1, ...)`: every column is qualified by `a`, and the
/// first ones are renamed.
pub(super) fn join_alias(scope: &mut Scope, alias: Option<&pg::Alias>) -> Result<()> {
    let Some(a) = alias else {
        return Ok(());
    };
    let renames = names(&a.colnames)?;
    if renames.len() > scope.columns.len() {
        return Err(D::new(
            Code::InvalidName,
            -1,
            &a.aliasname,
            "too many join column aliases",
        ));
    }
    for (i, c) in scope.columns.iter_mut().enumerate() {
        c.qualifiers = vec![vec![a.aliasname.clone()]];
        if let Some(name) = renames.get(i) {
            c.name = name.clone();
        }
    }
    scope.relations = BTreeSet::from([vec![a.aliasname.clone()]]);
    Ok(())
}
