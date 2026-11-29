// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Predicate subqueries: `EXISTS`, `IN`, `op ANY` and `op ALL` over a
//! subquery, and their negations, as top-level WHERE conjuncts.
//!
//! Owns: splitting them out of WHERE, decorrelating each into SEMI or ANTI
//! joins of the enclosing query's input (the subquery's correlated WHERE
//! conjuncts, whatever their predicate, plus the written comparison become
//! the join condition), PostgreSQL's three-valued `NOT IN` / `ALL` meaning,
//! and the key-free case (no conjunct reads both sides) as a scalar EXISTS
//! over the subquery. Does not own: scalar subqueries (the hoist in
//! `relations.rs`), FROM binding (`from`) or the SELECT body.
//!
//! A semi join keeps each input row at most once, where some subquery row
//! makes the condition TRUE; an anti join keeps it where none does. Neither
//! expands the input, so its multiplicity and row lineage are preserved.
use super::*;
use crate::SqlSubject;

/// One predicate subquery conjunct of a WHERE clause.
pub(super) struct Predicate<'a> {
    link: &'a pg::SubLink,
    /// An odd number of NOTs wrapped the subquery.
    negated: bool,
}

/// What a subquery is tested by.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Test {
    Exists,
    Any,
    All,
}

/// The conjunct one join of a decorrelated predicate adds to the
/// subquery's correlated conjuncts.
#[derive(Clone, Copy)]
enum Piece {
    /// Nothing (EXISTS).
    None,
    /// The written comparison, negated for `ALL` (whose failing rows an
    /// anti join removes) and for a negated `ALL` (a semi join on a FALSE
    /// comparison).
    Comparison { negate: bool },
    /// The tested value is NULL (one of `NOT IN`'s UNKNOWN cases).
    LeftNull,
    /// The subquery's value is NULL (the other).
    RightNull,
}

/// A subquery bound as the right input of one decorrelated join.
pub(super) struct SubqueryInput {
    pub(super) input: RelationId,
    /// The subquery's own columns, its enclosing query's scope as `outer`.
    pub(super) scope: Scope,
    /// WHERE conjuncts that read the enclosing query.
    pub(super) correlated: Vec<pg::Node>,
    /// The subquery's SELECT targets.
    targets: Vec<pg::Node>,
}

fn boxed(node: pg::Node) -> Option<Box<pg::Node>> {
    Some(Box::new(node))
}

fn bool_node(op: pg::BoolExprType, args: Vec<pg::Node>) -> pg::Node {
    pg::Node {
        node: Some(N::BoolExpr(Box::new(pg::BoolExpr {
            xpr: None,
            boolop: op as i32,
            args,
            location: -1,
        }))),
    }
}

/// The conjunction of `conjuncts` (one conjunct is itself).
pub(super) fn conjunction(mut conjuncts: Vec<pg::Node>) -> Option<pg::Node> {
    match conjuncts.len() {
        0 => None,
        1 => conjuncts.pop(),
        _ => Some(bool_node(pg::BoolExprType::AndExpr, conjuncts)),
    }
}

fn null_test(argument: pg::Node, location: i32) -> pg::Node {
    pg::Node {
        node: Some(N::NullTest(Box::new(pg::NullTest {
            xpr: None,
            arg: boxed(argument),
            nulltesttype: pg::NullTestType::IsNull as i32,
            argisrow: false,
            location,
        }))),
    }
}

/// The top-level AND conjuncts of `condition`.
pub(super) fn conjuncts(condition: &pg::Node) -> Vec<&pg::Node> {
    let mut out = Vec::new();
    let mut stack = vec![condition];
    while let Some(node) = stack.pop() {
        match &node.node {
            Some(N::BoolExpr(b))
                if pg::BoolExprType::try_from(b.boolop).ok() == Some(pg::BoolExprType::AndExpr) =>
            {
                stack.extend(b.args.iter().rev());
            }
            _ => out.push(node),
        }
    }
    out
}

/// `conjunct` as a predicate subquery: a SubLink under zero or more NOTs.
fn predicate(conjunct: &pg::Node) -> Option<Predicate<'_>> {
    let mut negated = false;
    let mut node = conjunct;
    loop {
        match &node.node {
            Some(N::BoolExpr(b))
                if pg::BoolExprType::try_from(b.boolop).ok() == Some(pg::BoolExprType::NotExpr)
                    && b.args.len() == 1 =>
            {
                negated = !negated;
                node = &b.args[0];
            }
            Some(N::SubLink(link))
                if matches!(
                    pg::SubLinkType::try_from(link.sub_link_type).ok(),
                    Some(
                        pg::SubLinkType::ExistsSublink
                            | pg::SubLinkType::AnySublink
                            | pg::SubLinkType::AllSublink
                    )
                ) =>
            {
                return Some(Predicate { link, negated })
            }
            _ => return None,
        }
    }
}

/// Splits WHERE into its predicate subquery conjuncts and the rest.
pub(super) fn split_where(condition: &pg::Node) -> (Vec<Predicate<'_>>, Vec<&pg::Node>) {
    let (mut predicates, mut rest) = (Vec::new(), Vec::new());
    for conjunct in conjuncts(condition) {
        match predicate(conjunct) {
            Some(predicate) => predicates.push(predicate),
            None => rest.push(conjunct),
        }
    }
    (predicates, rest)
}

/// The column references of `node` outside nested subqueries.
/// Whether `error` is an unresolved name that `scope` resolves.
fn correlates(error: &D, scope: &Scope) -> bool {
    if error.code != Code::InvalidName {
        return false;
    }
    match &error.subject {
        SqlSubject::Name(parts) => scope.resolves(parts),
        SqlSubject::Star(qualifier) => scope.names_qualifier(qualifier),
        SqlSubject::TypeName(_)
        | SqlSubject::Symbol(_)
        | SqlSubject::Binder(_)
        | SqlSubject::Text(_) => false,
    }
}

pub(super) fn column_refs(node: &pg::Node) -> Vec<&pg::ColumnRef> {
    let mut out = Vec::new();
    let mut stack = vec![node];
    while let Some(node) = stack.pop() {
        match &node.node {
            Some(N::ColumnRef(c)) => out.push(c),
            Some(N::RowExpr(row)) => stack.extend(&row.args),
            _ => stack.extend(children(node)),
        }
    }
    out
}

/// The deepest enclosing query level `node`'s columns reference (0: its
/// own), or `None` when some name resolves at no level (binding reports
/// it).
fn reference_level(node: &pg::Node, scope: &Scope) -> Option<usize> {
    let mut deepest = 0;
    for column in column_refs(node) {
        let parts = names(&column.fields).ok()?;
        deepest = deepest.max(scope.level(&parts)?);
    }
    Some(deepest)
}

fn row_items(node: &pg::Node) -> Vec<pg::Node> {
    match &node.node {
        Some(N::RowExpr(row)) => row.args.clone(),
        _ => vec![node.clone()],
    }
}

/// The name of a synthetic column: NUL never occurs in a SQL identifier.
fn synthetic(kind: &str, id: FieldId) -> String {
    format!("\u{0}{kind}{}", id.0)
}

fn synthetic_ref(name: &str) -> pg::Node {
    pg::Node {
        node: Some(N::ColumnRef(pg::ColumnRef {
            fields: vec![pg::Node {
                node: Some(N::String(pg::String { sval: name.into() })),
            }],
            location: -1,
        })),
    }
}

impl Builder<'_> {
    /// Applies each predicate subquery conjunct of WHERE to `input`, whose
    /// columns `scope` names.
    pub(super) fn predicate_joins(
        &mut self,
        mut input: RelationId,
        scope: &Scope,
        predicates: &[Predicate<'_>],
    ) -> Result<RelationId> {
        for predicate in predicates {
            input = self.predicate_join(input, scope, predicate)?;
        }
        Ok(input)
    }

    fn predicate_join(
        &mut self,
        input: RelationId,
        scope: &Scope,
        predicate: &Predicate<'_>,
    ) -> Result<RelationId> {
        let link = predicate.link;
        let test = match pg::SubLinkType::try_from(link.sub_link_type).ok() {
            Some(pg::SubLinkType::ExistsSublink) => Test::Exists,
            Some(pg::SubLinkType::AnySublink) => Test::Any,
            _ => Test::All,
        };
        // `x op ALL S` holds where no row's comparison is other than TRUE:
        // an anti join on the comparison's failure. Negation swaps semi and
        // anti.
        let anti = predicate.negated != (test == Test::All);
        let piece = match test {
            Test::Exists => Piece::None,
            _ => Piece::Comparison {
                negate: test == Test::All,
            },
        };
        let (mut joined, nullable) = self.decorrelated_join(input, scope, link, piece, anti)?;
        if !anti || test == Test::Exists {
            return Ok(joined);
        }
        // An anti join on a comparison must also remove the rows for which
        // some subquery row's comparison is UNKNOWN (PostgreSQL: `x NOT IN
        // (S)` is NULL, so no row, when x is NULL and S is not empty, or S
        // holds a NULL and no value equals x). Over a strict comparison of
        // two scalars that is: x is NULL, or that row's value is. Each case
        // is one more anti join on the same correlated subquery rows.
        let (left_nullable, right_nullable) = nullable.expect("comparisons report nullability");
        if left_nullable {
            joined = self
                .decorrelated_join(joined, scope, link, Piece::LeftNull, true)?
                .0;
        }
        if right_nullable {
            joined = self
                .decorrelated_join(joined, scope, link, Piece::RightNull, true)?
                .0;
        }
        Ok(joined)
    }

    /// One SEMI (or ANTI) join of `left` with a fresh binding of `link`'s
    /// subquery, on its correlated conjuncts and `piece`. With a
    /// comparison, also whether its tested and subquery values are
    /// nullable.
    fn decorrelated_join(
        &mut self,
        left: RelationId,
        scope: &Scope,
        link: &pg::SubLink,
        piece: Piece,
        anti: bool,
    ) -> Result<(RelationId, Option<(bool, bool)>)> {
        let needs_targets = !matches!(piece, Piece::None);
        let subquery = self.subquery_input(link, scope, needs_targets)?;
        let mut pair = subquery.scope;
        let mut conjuncts = subquery.correlated;
        let mut nullable = None;
        if needs_targets {
            // The tested value is written in the enclosing query: its
            // columns resolve there, never to a subquery column of the
            // same name. Bind them through synthetic names.
            let tested = required(&link.testexpr)?;
            let tested = self.outer_bound(tested, scope, &mut pair)?;
            let left_items = row_items(&tested);
            let right_items = subquery.targets;
            if left_items.len() != right_items.len() {
                return Err(D::new(
                    Code::TypeMismatch,
                    link.location,
                    "subquery",
                    if left_items.len() < right_items.len() {
                        "subquery has too many columns"
                    } else {
                        "subquery has too few columns"
                    },
                ));
            }
            let mut left_nullable = false;
            let mut right_nullable = false;
            for (l, r) in left_items.iter().zip(&right_items) {
                self.infer(l, &pair, None, 0)?;
                self.infer(r, &pair, None, 0)?;
                left_nullable |= self.expr(l, &pair, None, false, 0)?.ty.nullable;
                right_nullable |= self.expr(r, &pair, None, false, 0)?.ty.nullable;
            }
            let rows = left_items.len() > 1;
            if anti && rows && (left_nullable || right_nullable) {
                return Err(D::new(
                    Code::Unsupported,
                    link.location,
                    "subquery",
                    "a row-valued NOT IN / ALL subquery over nullable values is not admitted",
                ));
            }
            nullable = Some((left_nullable, right_nullable));
            let operator = if link.oper_name.is_empty() {
                vec![pg::Node {
                    node: Some(N::String(pg::String { sval: "=".into() })),
                }]
            } else {
                link.oper_name.clone()
            };
            let written = names(&operator)?;
            let comparisons = left_items
                .iter()
                .zip(&right_items)
                .map(|(l, r)| pg::Node {
                    node: Some(N::AExpr(Box::new(pg::AExpr {
                        kind: pg::AExprKind::AexprOp as i32,
                        name: operator.clone(),
                        lexpr: boxed(l.clone()),
                        rexpr: boxed(r.clone()),
                        location: link.location,
                    }))),
                })
                .collect::<Vec<_>>();
            let comparison = if !rows {
                comparisons.into_iter().next().expect("one item")
            } else if written.last().is_some_and(|op| op == "=") {
                bool_node(pg::BoolExprType::AndExpr, comparisons)
            } else if written.last().is_some_and(|op| op == "<>") {
                bool_node(pg::BoolExprType::OrExpr, comparisons)
            } else {
                return Err(D::new(
                    Code::Unsupported,
                    link.location,
                    "subquery",
                    "row-valued subquery comparisons other than = and <> are not admitted",
                ));
            };
            match piece {
                Piece::Comparison { negate: false } => conjuncts.push(comparison),
                Piece::Comparison { negate: true } => {
                    conjuncts.push(bool_node(pg::BoolExprType::NotExpr, vec![comparison]))
                }
                Piece::LeftNull => conjuncts.push(null_test(left_items[0].clone(), -1)),
                Piece::RightNull => conjuncts.push(null_test(right_items[0].clone(), -1)),
                Piece::None => unreachable!("needs_targets"),
            }
        }
        let left_fields: BTreeSet<FieldId> = scope.columns.iter().map(|c| c.id).collect();
        let (mut right_only, mut left_only, mut mixed) = (Vec::new(), Vec::new(), Vec::new());
        for conjunct in &conjuncts {
            self.infer(conjunct, &pair, Some(DataType::Boolean), 0)?;
            let bound = self.expr(conjunct, &pair, Some(DataType::Boolean), false, 0)?;
            if bound.ty.data != DataType::Boolean {
                return Err(D::new(
                    Code::TypeMismatch,
                    location(conjunct),
                    "WHERE",
                    "argument of WHERE must be type boolean",
                ));
            }
            let fields = self.expression_fields(bound.id);
            let reads_left = fields.iter().any(|f| left_fields.contains(f));
            let reads_right = fields.iter().any(|f| !left_fields.contains(f));
            match (reads_left, reads_right) {
                (true, true) => mixed.push(bound),
                (true, false) => left_only.push(bound),
                (false, _) => right_only.push(bound),
            }
        }
        let mut right = subquery.input;
        if let Some(condition) = self.and_all(right_only)? {
            right = self.rel(RelationKind::Filter {
                input: right,
                condition: condition.id,
            })?;
        }
        if !mixed.is_empty() {
            mixed.extend(left_only);
            let condition = self.and_all(mixed)?.expect("nonempty");
            let joined = self.rel(RelationKind::Join {
                left,
                right,
                join: if anti { JoinKind::Anti } else { JoinKind::Semi },
                condition: condition.id,
            })?;
            return Ok((joined, nullable));
        }
        // No conjunct relates the two sides: every input row sees the same
        // subquery rows, so the test is one scalar EXISTS over them.
        let (joined, exists) = self.exists_column(left, right, link.location)?;
        let condition = match (self.and_all(left_only)?, anti) {
            (None, false) => exists,
            (None, true) => self.bool_call("core:not", vec![exists], link.location)?,
            (Some(left), false) => self.bool_call("core:and", vec![left, exists], link.location)?,
            // Kept unless some subquery row exists and the condition is
            // TRUE for this row.
            (Some(left), true) => {
                let truth = self.literal(Literal::Boolean(true), ValueType::boolean(false), -1)?;
                let holds = self.null_safe_equal(left, truth, link.location)?;
                let both = self.bool_call("core:and", vec![holds, exists], link.location)?;
                self.bool_call("core:not", vec![both], link.location)?
            }
        };
        let filtered = self.rel(RelationKind::Filter {
            input: joined,
            condition: condition.id,
        })?;
        Ok((filtered, nullable))
    }

    /// `tested` with each column reference replaced by a synthetic name
    /// that `pair` resolves to the enclosing query's column.
    fn outer_bound(
        &mut self,
        tested: &pg::Node,
        scope: &Scope,
        pair: &mut Scope,
    ) -> Result<pg::Node> {
        let mut tested = tested.clone();
        let mut stack = vec![&mut tested];
        while let Some(node) = stack.pop() {
            if let Some(N::ColumnRef(c)) = &node.node {
                let column = scope.column(&names(&c.fields)?, c.location)?.clone();
                let name = synthetic("outer", column.id);
                if pair.candidates(std::slice::from_ref(&name)).is_empty() {
                    pair.columns.push(Column {
                        name: name.clone(),
                        qualifiers: vec![],
                        ..column
                    });
                }
                *node = synthetic_ref(&name);
                continue;
            }
            if matches!(node.node, Some(N::SubLink(_))) {
                return Err(unsupported(
                    node,
                    "a subquery inside the value an IN/ANY/ALL subquery tests is not admitted",
                ));
            }
            // Binding refuses every expression form this does not descend.
            stack.extend(children_mut(node));
        }
        Ok(tested)
    }

    /// The fields expression `id` reads.
    fn expression_fields(&self, id: ExprId) -> BTreeSet<FieldId> {
        let mut fields = BTreeSet::new();
        let mut stack = vec![id];
        while let Some(id) = stack.pop() {
            match &self.expressions[id.0 as usize].kind {
                ExprKind::Field {
                    reference: FieldRef::Id { field },
                } => {
                    fields.insert(*field);
                }
                ExprKind::Call { arguments, .. } => stack.extend(arguments),
                _ => {}
            }
        }
        fields
    }

    fn and_all(&mut self, conjuncts: Vec<Scalar>) -> Result<Option<Scalar>> {
        let mut conjuncts = conjuncts.into_iter();
        let Some(mut all) = conjuncts.next() else {
            return Ok(None);
        };
        for conjunct in conjuncts {
            all = self.bool_call("core:and", vec![all, conjunct], -1)?;
        }
        Ok(Some(all))
    }

    /// `left` joined to the one-row relation `EXISTS (right)`. Returns the
    /// join and the value.
    fn exists_column(
        &mut self,
        left: RelationId,
        right: RelationId,
        loc: i32,
    ) -> Result<(RelationId, Scalar)> {
        let (scalarized, column) = self.exists_scalar(right, loc)?;
        let truth = self.literal(Literal::Boolean(true), ValueType::boolean(false), loc)?;
        let joined = self.rel(RelationKind::Join {
            left,
            right: scalarized,
            join: JoinKind::Inner,
            condition: truth.id,
        })?;
        let value = self.field_ref(column.id, column.ty, loc)?;
        Ok((joined, value))
    }

    /// The zero-or-one relation of whether `right` has a row (`count(*) >
    /// 0`) and its column.
    fn exists_scalar(&mut self, right: RelationId, loc: i32) -> Result<(RelationId, Column)> {
        let count = self.field();
        let counted = self.rel(RelationKind::Aggregate {
            input: right,
            keys: vec![],
            aggregates: vec![AggregateExpr {
                output: count,
                name: format!("aggregate_{}", count.0),
                aggregate: AggregateKind::CountRows,
                distinct: false,
                filter: None,
                order: vec![],
            }],
        })?;
        let zero = self.literal(Literal::Int64(0), ValueType::int64(false), loc)?;
        let rows = self.field_ref(count, ValueType::int64(false), loc)?;
        let positive = self.call(
            cugeo_geometry_plan::catalog::Operation::LessThan.id(),
            vec![zero, rows],
            ValueType::boolean(false),
            loc,
        )?;
        let output = self.field();
        let projected = self.rel(RelationKind::Project {
            input: counted,
            expressions: vec![NamedExpr {
                output,
                name: "exists".to_owned(),
                expression: positive.id,
            }],
        })?;
        let scalarized = self.rel(RelationKind::Scalarize { input: projected })?;
        Ok((
            scalarized,
            Column {
                id: output,
                name: synthetic("exists", output),
                qualifiers: vec![],
                ty: ValueType::boolean(true),
            },
        ))
    }

    /// A subquery read as a value outside a top-level WHERE conjunct: an
    /// uncorrelated scalar subquery, or an uncorrelated EXISTS. Returns its
    /// zero-or-one relation and value column, for the caller to join.
    pub(super) fn scalar_sublink(
        &mut self,
        sublink: &pg::Node,
        scope: &Scope,
    ) -> Result<(RelationId, Column)> {
        let N::SubLink(link) = node(sublink)? else {
            unreachable!("callers pass SubLink nodes")
        };
        let kind = pg::SubLinkType::try_from(link.sub_link_type).ok();
        let exists = kind == Some(pg::SubLinkType::ExistsSublink);
        if !(exists || kind == Some(pg::SubLinkType::ExprSublink))
            || link.testexpr.is_some()
            || !link.oper_name.is_empty()
        {
            return Err(unsupported(
                sublink,
                "IN/ANY/ALL subqueries are admitted only as top-level WHERE conjuncts, \
                 optionally negated",
            ));
        }
        let subselect = required(&link.subselect)?;
        let N::SelectStmt(subselect) = node(subselect)? else {
            return Err(unsupported(
                subselect,
                "scalar subquery must contain SELECT",
            ));
        };
        self.enclosing.push(scope.clone());
        let selected = self.select(subselect, true);
        self.enclosing.pop();
        let (subquery, output) = selected.map_err(|error| {
            if correlates(&error, scope) {
                unsupported(
                    sublink,
                    if exists {
                        "a correlated EXISTS is admitted only as a top-level WHERE conjunct, \
                         optionally negated"
                    } else {
                        "correlated scalar subqueries are not admitted"
                    },
                )
            } else {
                error
            }
        })?;
        if exists {
            return self.exists_scalar(subquery, link.location);
        }
        let [column] = output.columns.as_slice() else {
            return Err(D::new(
                Code::Unsupported,
                link.location,
                "scalar subquery",
                "scalar subquery must return exactly one column",
            ));
        };
        let scalarized = self.rel(RelationKind::Scalarize { input: subquery })?;
        let mut column = column.clone();
        column.ty.nullable = true;
        Ok((scalarized, column))
    }

    /// `link`'s subquery as a join input. A subquery of FROM and WHERE
    /// (DISTINCT, ORDER BY and, for EXISTS, a LIMIT above 0 do not change
    /// what it tests) keeps its correlated WHERE conjuncts apart for the
    /// join condition; any other subquery is bound whole and must not be
    /// correlated.
    fn subquery_input(
        &mut self,
        link: &pg::SubLink,
        outer: &Scope,
        needs_targets: bool,
    ) -> Result<SubqueryInput> {
        let subselect = required(&link.subselect)?;
        let N::SelectStmt(select) = node(subselect)? else {
            return Err(unsupported(subselect, "subquery must contain SELECT"));
        };
        let limit = match select.limit_count.as_deref() {
            Some(limit) if !untyped_null(limit) => Some(self.limit_count(limit)?),
            _ => None,
        };
        let plain = select.with_clause.is_none()
            && select.group_clause.is_empty()
            && !select.group_distinct
            && select.having_clause.is_none()
            && select.window_clause.is_empty()
            && select.values_lists.is_empty()
            && select.into_clause.is_none()
            && select.locking_clause.is_empty()
            && select.limit_offset.is_none()
            && select.op == pg::SetOperation::SetopNone as i32
            && select.larg.is_none()
            && select.rarg.is_none()
            && select
                .distinct_clause
                .iter()
                .all(|item| item.node.is_none())
            // An aggregate anywhere makes the subquery one group: one row
            // whatever its WHERE keeps.
            && !select
                .target_list
                .iter()
                .chain(&select.sort_clause)
                .any(|item| match &item.node {
                    Some(N::ResTarget(target)) => target.val.as_deref().is_some_and(has_aggregate),
                    Some(N::SortBy(sort)) => sort.node.as_deref().is_some_and(has_aggregate),
                    _ => has_aggregate(item),
                })
            && (limit.is_none() || limit == Some(0) || !needs_targets);
        if plain {
            return self
                .plain_subquery_input(select, outer, limit == Some(0))
                .map_err(|error| self.correlated_refusal(error, outer, link.location));
        }
        self.enclosing.push(outer.clone());
        let selected = self.select(select, true);
        self.enclosing.pop();
        let (input, mut output) =
            selected.map_err(|error| self.correlated_refusal(error, outer, link.location))?;
        let mut targets = Vec::with_capacity(output.columns.len());
        for column in &mut output.columns {
            column.name = synthetic("subquery", column.id);
            column.qualifiers = vec![];
            targets.push(synthetic_ref(&column.name));
        }
        Ok(SubqueryInput {
            input,
            scope: output,
            correlated: vec![],
            targets,
        })
    }

    /// `error` from binding a subquery under `outer`: `Unsupported` when it
    /// is an unresolved name that `outer` resolves, which this subquery form
    /// cannot read.
    fn correlated_refusal(&self, error: D, outer: &Scope, at: i32) -> D {
        if correlates(&error, outer) {
            D::new(
                Code::Unsupported,
                at,
                "subquery",
                "a correlated subquery is admitted only over FROM and WHERE \
                 (no grouping, aggregates, set operations, DISTINCT ON, OFFSET \
                 or, for IN/ANY/ALL, a LIMIT above 0)",
            )
        } else {
            error
        }
    }

    pub(super) fn plain_subquery_input(
        &mut self,
        select: &pg::SelectStmt,
        outer: &Scope,
        empty: bool,
    ) -> Result<SubqueryInput> {
        self.enclosing.push(outer.clone());
        let input = self.plain_subquery_body(select, outer, empty);
        self.enclosing.pop();
        input
    }

    fn plain_subquery_body(
        &mut self,
        select: &pg::SelectStmt,
        outer: &Scope,
        empty: bool,
    ) -> Result<SubqueryInput> {
        let (mut input, mut scope) = if select.from_clause.is_empty() {
            (self.rel(RelationKind::Unit)?, Scope::default())
        } else {
            self.from(&select.from_clause[0], 0)?
        };
        for item in select.from_clause.iter().skip(1) {
            let (right, rs) = self.from(item, 0)?;
            scope = scope.merge(rs)?;
            let t = self.literal(
                Literal::Boolean(true),
                ValueType::boolean(false),
                location(item),
            )?;
            input = self.rel(RelationKind::Join {
                left: input,
                right,
                join: JoinKind::Inner,
                condition: t.id,
            })?;
        }
        scope.outer = Some(Box::new(outer.clone()));
        let mut correlated = Vec::new();
        if let Some(condition) = &select.where_clause {
            let (predicates, rest) = split_where(condition);
            let mut local = Vec::new();
            for conjunct in rest {
                match reference_level(conjunct, &scope) {
                    Some(0) | None => local.push(conjunct.clone()),
                    Some(1) if !has_scalar_subquery(conjunct) => correlated.push(conjunct.clone()),
                    Some(1) => {
                        return Err(unsupported(
                            conjunct,
                            "a correlated WHERE conjunct containing a subquery is not admitted",
                        ))
                    }
                    Some(_) => {
                        return Err(unsupported(
                            conjunct,
                            "a subquery may reference only the query immediately enclosing it",
                        ))
                    }
                }
            }
            if let Some(condition) = conjunction(local) {
                let hoisted = pg::SelectStmt {
                    where_clause: boxed(condition.clone()),
                    ..Default::default()
                };
                let scalars = self.bind_scalar_subqueries(&hoisted, &mut scope)?;
                self.infer(&condition, &scope, Some(DataType::Boolean), 0)?;
                input = self.filter_with_scalars(input, &scope, Some(&condition), scalars)?;
            }
            input = self.predicate_joins(input, &scope, &predicates)?;
        }
        if empty {
            input = self.rel(RelationKind::Limit { input, count: 0 })?;
        }
        let targets = select
            .target_list
            .iter()
            .map(|target| match node(target)? {
                N::ResTarget(target) => Ok(required(&target.val)?.clone()),
                _ => Err(unsupported(target, "invalid SELECT target")),
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(SubqueryInput {
            input,
            scope,
            correlated,
            targets,
        })
    }
}
