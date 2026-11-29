// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! SELECT output targets and grouping: target lists, GROUP BY targets, target
//! expressions and HAVING alias expansion with its size bounds.
//!
//! Does not own: SELECT assembly (`relations`), FROM binding (`from`), ordering
//! (`ordering`) or output identity and name resolution (`outputs`).

use super::*;

impl Builder<'_> {
    /// The SELECT targets of one query level over `scope`. A star expands to
    /// the level's columns in order, and to none when the relation it names
    /// has none; a star outside any FROM item, or qualified by a name no FROM
    /// item carries, is `InvalidName`.
    pub(super) fn targets(
        &mut self,
        nodes: &[pg::Node],
        scope: &Scope,
        has_from: bool,
    ) -> Result<Vec<Target>> {
        let mut targets = vec![];
        for n in nodes {
            let N::ResTarget(t) = node(n)? else {
                return Err(unsupported(n, "invalid SELECT target"));
            };
            if !t.indirection.is_empty() {
                return Err(unsupported(n, "target indirection"));
            }
            let value = required(&t.val)?;
            if let N::ColumnRef(c) = node(value)? {
                if c.fields
                    .last()
                    .is_some_and(|n| matches!(n.node, Some(N::AStar(_))))
                {
                    if !t.name.is_empty() {
                        return Err(unsupported(n, "aliased star"));
                    }
                    let qualifier = names(&c.fields[..c.fields.len() - 1])?;
                    let selected: Vec<_> = scope
                        .columns
                        .iter()
                        .filter(|c| qualifier.is_empty() || c.qualifiers.contains(&qualifier))
                        .collect();
                    let names_relation = if qualifier.is_empty() {
                        has_from
                    } else {
                        scope.relations.contains(&qualifier)
                    };
                    if selected.is_empty() && !names_relation {
                        return Err(D::star(
                            Code::InvalidName,
                            c.location,
                            &qualifier,
                            "no relation to expand",
                        ));
                    }
                    let star_location = c.location;
                    for c in selected {
                        targets.push(Target {
                            node: column_node(c),
                            name: c.name.clone(),
                            bound: Some(c.clone()),
                            source_location: star_location,
                        });
                    }
                    continue;
                }
            }
            targets.push(Target {
                node: value.clone(),
                name: if t.name.is_empty() {
                    default_name(value, scope)
                } else {
                    t.name.clone()
                },
                bound: None,
                source_location: location(value),
            });
        }
        Ok(targets)
    }
    /// The target a GROUP BY item names, or the item itself as an unnamed
    /// target when it names none.
    ///
    /// A position or a bare name that no input column of this query level
    /// carries resolves as in `outputs`; an input column wins over an output
    /// name, the opposite of ORDER BY.
    pub(super) fn group_target(
        &self,
        n: &pg::Node,
        targets: &[Target],
        scope: &Scope,
    ) -> Result<Target> {
        let clause = OutputClause::GroupBy;
        if let Some(index) = output_position(n, clause, targets.len())? {
            return Ok(targets[index].clone());
        }
        if let N::ColumnRef(c) = node(n)? {
            if let [name] = names(&c.fields)?.as_slice() {
                if !scope.columns.iter().any(|input| input.name == *name) {
                    if let Some(index) = output_by_name(name, c.location, clause, targets, |i| {
                        OutputIdentity::new(&targets[i], scope, self)
                    })? {
                        return Ok(targets[index].clone());
                    }
                }
            }
        }
        Ok(Target {
            node: n.clone(),
            name: String::new(),
            bound: None,
            source_location: location(n),
        })
    }
    pub(super) fn target_expr(&mut self, t: &Target, scope: &Scope, post: bool) -> Result<Scalar> {
        if let Some(c) = &t.bound {
            let key = format!("field:{}", c.id.0);
            let loc = t.source_location;
            if post {
                if let Some((id, ty)) = self.groups.get(&key).cloned() {
                    return self.field_ref(id, ty, -1);
                }
                if self.deferred_ungrouped.is_some() {
                    self.ungrouped(D::new(
                        Code::InvalidAggregate,
                        loc,
                        &c.name,
                        "expanded column must be grouped",
                    ));
                    return self.field_ref(c.id, c.ty.clone(), -1);
                }
                return Err(D::new(
                    Code::InvalidAggregate,
                    loc,
                    &c.name,
                    "expanded column must be grouped",
                ));
            }
            self.field_ref(c.id, c.ty.clone(), -1)
        } else {
            self.expr(&t.node, scope, None, post, 0)
        }
    }
}

/// HAVING with each bare name replaced by the SELECT output that carries it,
/// when the name resolves nowhere in PostgreSQL's HAVING scope and exactly one
/// output carries it.
///
/// A name resolves in that scope when it is a column of this query level or of
/// an enclosing one (`enclosing`), or, failing that, names a visible relation
/// (a whole-row reference). Such a name is never replaced. PostgreSQL rejects
/// every other bare name that is also an output name with 42703; replacing it
/// is an extension that keeps SpatialBench Q5, which writes
/// `HAVING dropoff_count > 5`, compiling. The replaced query is then bound as
/// the query that writes the output's expression there, and is refused with
/// that query's code when it is invalid (an aggregate output inside an
/// aggregate, an ungrouped expression). A name carried by several outputs is
/// left alone and raises `InvalidName` (42703). `remaining_nodes`,
/// `remaining_bytes` and `maximum_depth` bound the expanded tree; exceeding
/// them is `LimitExceeded`.
pub(super) fn expand_having_aliases(
    node: &pg::Node,
    targets: &[Target],
    scope: &Scope,
    enclosing: &[Scope],
    remaining_nodes: &mut usize,
    remaining_bytes: &mut usize,
    maximum_depth: usize,
) -> Result<pg::Node> {
    measure_having_expression(node, *remaining_nodes, maximum_depth)?;
    let original_bytes = bounded_json_size(node, *remaining_bytes)?;
    *remaining_bytes -= original_bytes;
    let mut expanded = node.clone();
    expand_having_aliases_in_place(
        &mut expanded,
        targets,
        (scope, enclosing),
        remaining_nodes,
        remaining_bytes,
        0,
        maximum_depth,
    )?;
    Ok(expanded)
}

fn expand_having_aliases_in_place(
    node: &mut pg::Node,
    targets: &[Target],
    scopes: (&Scope, &[Scope]),
    remaining_nodes: &mut usize,
    remaining_bytes: &mut usize,
    depth: usize,
    maximum_depth: usize,
) -> Result<()> {
    if depth > maximum_depth || *remaining_nodes == 0 {
        return Err(D::new(
            Code::LimitExceeded,
            location(node),
            "HAVING",
            "alias expansion node/depth budget",
        ));
    }
    *remaining_nodes -= 1;
    if let Some(N::ColumnRef(column)) = &node.node {
        let parts = names(&column.fields)?;
        if let [name] = parts.as_slice() {
            let outputs = targets
                .iter()
                .filter(|target| target.name == *name)
                .collect::<Vec<_>>();
            if let [target] = outputs.as_slice() {
                if !(scopes.0.resolves(&parts) || scopes.1.iter().any(|s| s.resolves(&parts))) {
                    let shape =
                        measure_having_expression(&target.node, *remaining_nodes, maximum_depth)?;
                    if depth
                        .checked_add(shape.maximum_depth)
                        .is_none_or(|composed| composed > maximum_depth)
                    {
                        return Err(D::new(
                            Code::LimitExceeded,
                            column.location,
                            "HAVING",
                            "alias expansion composed-depth budget",
                        ));
                    }
                    *remaining_nodes -= shape.nodes;
                    let expanded_bytes = bounded_json_size(&target.node, *remaining_bytes)?;
                    *remaining_bytes -= expanded_bytes;
                    *node = target.node.clone();
                    return Ok(());
                }
            }
        }
    }

    macro_rules! expand_child {
        ($child:expr) => {
            expand_having_aliases_in_place(
                $child,
                targets,
                scopes,
                remaining_nodes,
                remaining_bytes,
                depth + 1,
                maximum_depth,
            )?
        };
    }
    match node.node.as_mut() {
        Some(N::FuncCall(call)) => {
            for argument in &mut call.args {
                expand_child!(argument);
            }
        }
        Some(N::BoolExpr(expression)) => {
            for argument in &mut expression.args {
                expand_child!(argument);
            }
        }
        Some(N::AExpr(expression)) => {
            if let Some(left) = expression.lexpr.as_deref_mut() {
                expand_child!(left);
            }
            if let Some(right) = expression.rexpr.as_deref_mut() {
                expand_child!(right);
            }
        }
        Some(N::NullTest(test)) => {
            if let Some(argument) = test.arg.as_deref_mut() {
                expand_child!(argument);
            }
        }
        Some(N::BooleanTest(test)) => {
            if let Some(argument) = test.arg.as_deref_mut() {
                expand_child!(argument);
            }
        }
        Some(N::List(list)) => {
            for item in &mut list.items {
                expand_child!(item);
            }
        }
        Some(N::TypeCast(cast)) => {
            if let Some(argument) = cast.arg.as_deref_mut() {
                expand_child!(argument);
            }
        }
        Some(N::CoalesceExpr(call)) => {
            for argument in &mut call.args {
                expand_child!(argument);
            }
        }
        Some(N::MinMaxExpr(call)) => {
            for argument in &mut call.args {
                expand_child!(argument);
            }
        }
        Some(N::CaseExpr(case)) => {
            if let Some(argument) = case.arg.as_deref_mut() {
                expand_child!(argument);
            }
            for arm in &mut case.args {
                if let Some(N::CaseWhen(when)) = arm.node.as_mut() {
                    if let Some(condition) = when.expr.as_deref_mut() {
                        expand_child!(condition);
                    }
                    if let Some(result) = when.result.as_deref_mut() {
                        expand_child!(result);
                    }
                }
            }
            if let Some(default) = case.defresult.as_deref_mut() {
                expand_child!(default);
            }
        }
        _ => {}
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct ExpressionShape {
    nodes: usize,
    maximum_depth: usize,
}

fn measure_having_expression(
    node: &pg::Node,
    maximum_nodes: usize,
    maximum_depth: usize,
) -> Result<ExpressionShape> {
    fn measure(
        node: &pg::Node,
        depth: usize,
        maximum_nodes: usize,
        maximum_depth: usize,
        shape: &mut ExpressionShape,
    ) -> Result<()> {
        if depth > maximum_depth || shape.nodes >= maximum_nodes {
            return Err(D::new(
                Code::LimitExceeded,
                location(node),
                "HAVING",
                "alias expansion subtree node/depth budget",
            ));
        }
        shape.nodes += 1;
        shape.maximum_depth = shape.maximum_depth.max(depth);
        macro_rules! measure_child {
            ($child:expr) => {
                measure($child, depth + 1, maximum_nodes, maximum_depth, shape)?
            };
        }
        match node.node.as_ref() {
            Some(N::FuncCall(call)) => {
                for argument in &call.args {
                    measure_child!(argument);
                }
            }
            Some(N::BoolExpr(expression)) => {
                for argument in &expression.args {
                    measure_child!(argument);
                }
            }
            Some(N::AExpr(expression)) => {
                if let Some(left) = expression.lexpr.as_deref() {
                    measure_child!(left);
                }
                if let Some(right) = expression.rexpr.as_deref() {
                    measure_child!(right);
                }
            }
            Some(N::NullTest(test)) => {
                if let Some(argument) = test.arg.as_deref() {
                    measure_child!(argument);
                }
            }
            Some(N::BooleanTest(test)) => {
                if let Some(argument) = test.arg.as_deref() {
                    measure_child!(argument);
                }
            }
            Some(N::List(list)) => {
                for item in &list.items {
                    measure_child!(item);
                }
            }
            Some(N::TypeCast(cast)) => {
                if let Some(argument) = cast.arg.as_deref() {
                    measure_child!(argument);
                }
            }
            Some(N::CoalesceExpr(call)) => {
                for argument in &call.args {
                    measure_child!(argument);
                }
            }
            Some(N::MinMaxExpr(call)) => {
                for argument in &call.args {
                    measure_child!(argument);
                }
            }
            Some(N::CaseExpr(case)) => {
                if let Some(argument) = case.arg.as_deref() {
                    measure_child!(argument);
                }
                for arm in &case.args {
                    if let Some(N::CaseWhen(when)) = arm.node.as_ref() {
                        if let Some(condition) = when.expr.as_deref() {
                            measure_child!(condition);
                        }
                        if let Some(result) = when.result.as_deref() {
                            measure_child!(result);
                        }
                    }
                }
                if let Some(default) = case.defresult.as_deref() {
                    measure_child!(default);
                }
            }
            _ => {}
        }
        Ok(())
    }

    let mut shape = ExpressionShape {
        nodes: 0,
        maximum_depth: 0,
    };
    measure(node, 0, maximum_nodes, maximum_depth, &mut shape)?;
    Ok(shape)
}

fn bounded_json_size(node: &pg::Node, maximum_bytes: usize) -> Result<usize> {
    struct CountingWriter {
        bytes: usize,
        maximum: usize,
    }
    impl std::io::Write for CountingWriter {
        fn write(&mut self, buffer: &[u8]) -> std::io::Result<usize> {
            let Some(next) = self.bytes.checked_add(buffer.len()) else {
                return Err(std::io::Error::other("serialized size overflow"));
            };
            if next > self.maximum {
                return Err(std::io::Error::other("serialized size limit"));
            }
            self.bytes = next;
            Ok(buffer.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    let mut writer = CountingWriter {
        bytes: 0,
        maximum: maximum_bytes,
    };
    serde_json::to_writer(&mut writer, node).map_err(|_| {
        D::new(
            Code::LimitExceeded,
            location(node),
            "HAVING",
            "alias expansion serialized-byte budget",
        )
    })?;
    Ok(writer.bytes)
}
