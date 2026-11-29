// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Small raw-AST queries; no canonical graph construction.
use super::*;
pub(super) fn children(n: &pg::Node) -> Vec<&pg::Node> {
    match n.node.as_ref() {
        Some(N::FuncCall(c)) => c
            .args
            .iter()
            .chain(c.over.iter().flat_map(|w| {
                w.partition_clause
                    .iter()
                    .chain(w.order_clause.iter().flat_map(|item| match &item.node {
                        Some(N::SortBy(sort)) => sort.node.as_deref(),
                        _ => Some(item),
                    }))
            }))
            .collect(),
        Some(N::BoolExpr(c)) => c.args.iter().collect(),
        Some(N::AExpr(c)) => c
            .lexpr
            .iter()
            .chain(c.rexpr.iter())
            .map(|n| n.as_ref())
            .collect(),
        Some(N::NullTest(c)) => c.arg.iter().map(|n| n.as_ref()).collect(),
        Some(N::BooleanTest(c)) => c.arg.iter().map(|n| n.as_ref()).collect(),
        Some(N::TypeCast(c)) => c.arg.iter().map(|n| n.as_ref()).collect(),
        Some(N::List(l)) => l.items.iter().collect(),
        Some(N::CoalesceExpr(c)) => c.args.iter().collect(),
        Some(N::MinMaxExpr(c)) => c.args.iter().collect(),
        Some(N::CaseExpr(c)) => c
            .arg
            .iter()
            .map(|node| node.as_ref())
            .chain(c.args.iter().flat_map(|when| {
                match when.node.as_ref() {
                    Some(N::CaseWhen(when)) => when
                        .expr
                        .iter()
                        .chain(when.result.iter())
                        .map(|node| node.as_ref())
                        .collect(),
                    _ => vec![when],
                }
            }))
            .chain(c.defresult.iter().map(|node| node.as_ref()))
            .collect(),
        _ => vec![],
    }
}
/// The expression children of `n` that `children` visits, plus row items,
/// mutably: for rewriting column references in place.
pub(super) fn children_mut(n: &mut pg::Node) -> Vec<&mut pg::Node> {
    match n.node.as_mut() {
        Some(N::FuncCall(c)) => c.args.iter_mut().collect(),
        Some(N::BoolExpr(c)) => c.args.iter_mut().collect(),
        Some(N::RowExpr(c)) => c.args.iter_mut().collect(),
        Some(N::AExpr(c)) => c
            .lexpr
            .iter_mut()
            .chain(c.rexpr.iter_mut())
            .map(|n| n.as_mut())
            .collect(),
        Some(N::NullTest(c)) => c.arg.iter_mut().map(|n| n.as_mut()).collect(),
        Some(N::BooleanTest(c)) => c.arg.iter_mut().map(|n| n.as_mut()).collect(),
        Some(N::TypeCast(c)) => c.arg.iter_mut().map(|n| n.as_mut()).collect(),
        Some(N::List(l)) => l.items.iter_mut().collect(),
        Some(N::CoalesceExpr(c)) => c.args.iter_mut().collect(),
        Some(N::MinMaxExpr(c)) => c.args.iter_mut().collect(),
        Some(N::CaseExpr(c)) => {
            let mut out: Vec<&mut pg::Node> = c.arg.iter_mut().map(|n| n.as_mut()).collect();
            for when in &mut c.args {
                if matches!(when.node, Some(N::CaseWhen(_))) {
                    let Some(N::CaseWhen(when)) = when.node.as_mut() else {
                        unreachable!("checked above")
                    };
                    out.extend(
                        when.expr
                            .iter_mut()
                            .chain(when.result.iter_mut())
                            .map(|n| n.as_mut()),
                    );
                } else {
                    out.push(when);
                }
            }
            out.extend(c.defresult.iter_mut().map(|n| n.as_mut()));
            out
        }
        _ => vec![],
    }
}
pub(super) fn has_aggregate(n: &pg::Node) -> bool {
    let mut stack = vec![n];
    while let Some(n) = stack.pop() {
        if is_aggregate_call(n) {
            return true;
        }
        stack.extend(children(n));
    }
    false
}
pub(super) fn is_aggregate_call(n: &pg::Node) -> bool {
    let Some(N::FuncCall(c)) = &n.node else {
        return false;
    };
    // `f(...) OVER (...)` is a window call, not an aggregate of this level.
    if c.over.is_some() {
        return false;
    }
    names(&c.funcname)
        .ok()
        .and_then(|v| v.last().cloned())
        .as_deref()
        .is_some_and(|name| {
            matches!(
                name,
                "count"
                    | "avg"
                    | "sum"
                    | "min"
                    | "max"
                    | "bool_and"
                    | "bool_or"
                    | "every"
                    | "array_agg"
                    | "st_collect"
            ) || (name == "st_union" && c.args.len() == 1 && !c.agg_star)
        })
}
pub(super) fn has_scalar_subquery(n: &pg::Node) -> bool {
    let mut stack = vec![n];
    while let Some(n) = stack.pop() {
        if matches!(n.node, Some(N::SubLink(_))) {
            return true;
        }
        stack.extend(children(n));
    }
    false
}
pub(super) fn has_column(n: &pg::Node) -> bool {
    let mut stack = vec![n];
    while let Some(n) = stack.pop() {
        if matches!(n.node, Some(N::ColumnRef(_))) {
            return true;
        }
        stack.extend(children(n));
    }
    false
}
/// PostgreSQL's `FigureColname` for an unaliased target. A scalar subquery
/// takes the name of its first bound output (`scope.scalar_subqueries`), as
/// PostgreSQL reads it from the analyzed subquery, so a `*` there names its
/// first expanded column.
pub(super) fn default_name(n: &pg::Node, scope: &Scope) -> String {
    fn candidate(n: &pg::Node, scope: &Scope) -> (String, u8) {
        let name = |parts: &[pg::Node]| {
            names(parts)
                .ok()
                .and_then(|v| v.last().cloned())
                .unwrap_or_else(|| "?column?".into())
        };
        match n.node.as_ref() {
            Some(N::ColumnRef(c)) => (name(&c.fields), 2),
            Some(N::FuncCall(c)) => (name(&c.funcname), 2),
            Some(N::TypeCast(c)) => {
                let arg = c
                    .arg
                    .as_ref()
                    .map(|a| candidate(a, scope))
                    .unwrap_or(("?column?".into(), 0));
                if arg.1 > 1 {
                    arg
                } else {
                    c.type_name
                        .as_ref()
                        .map(|t| (name(&t.names), 1))
                        .unwrap_or(arg)
                }
            }
            Some(N::AExpr(a)) if a.kind == pg::AExprKind::AexprNullif as i32 => {
                ("nullif".into(), 2)
            }
            Some(N::CoalesceExpr(_)) => ("coalesce".into(), 2),
            Some(N::MinMaxExpr(m)) if m.op == pg::MinMaxOp::IsGreatest as i32 => {
                ("greatest".into(), 2)
            }
            Some(N::MinMaxExpr(m)) if m.op == pg::MinMaxOp::IsLeast as i32 => ("least".into(), 2),
            Some(N::AArrayExpr(_)) => ("array".into(), 2),
            Some(N::RowExpr(_)) => ("row".into(), 2),
            Some(N::SubLink(s)) if s.sub_link_type == pg::SubLinkType::ExistsSublink as i32 => {
                ("exists".into(), 2)
            }
            Some(N::SubLink(s)) if s.sub_link_type == pg::SubLinkType::ArraySublink as i32 => {
                ("array".into(), 2)
            }
            Some(N::SubLink(s)) if s.sub_link_type == pg::SubLinkType::ExprSublink as i32 => scope
                .scalar_subqueries
                .get(&scalar_subquery_key(n))
                .map_or(("?column?".into(), 0), |column| (column.name.clone(), 2)),
            Some(N::CaseExpr(c)) => match c.defresult.as_ref().map(|d| candidate(d, scope)) {
                Some(named) if named.1 > 1 => named,
                _ => ("case".into(), 1),
            },
            _ => ("?column?".into(), 0),
        }
    }
    candidate(n, scope).0
}
pub(super) fn column_node(c: &Column) -> pg::Node {
    let mut parts = c.qualifiers[0].clone();
    parts.push(c.name.clone());
    pg::Node {
        node: Some(N::ColumnRef(pg::ColumnRef {
            fields: parts
                .into_iter()
                .map(|s| pg::Node {
                    node: Some(N::String(pg::String { sval: s })),
                })
                .collect(),
            location: -1,
        })),
    }
}
pub(super) fn ast_key(n: &pg::Node) -> serde_json::Value {
    let mut value = serde_json::to_value(n).expect("finite AST");
    let mut stack = vec![&mut value];
    while let Some(v) = stack.pop() {
        match v {
            serde_json::Value::Object(o) => {
                o.remove("location");
                stack.extend(o.values_mut());
            }
            serde_json::Value::Array(a) => stack.extend(a),
            _ => (),
        }
    }
    value
}
/// The node kinds `provable_tree` admits: a tree built only from them, with
/// columns resolved, is analyzed by PostgreSQL into the same expression
/// whenever it is written twice. Windows, aggregates with ORDER BY, FILTER or
/// WITHIN GROUP, subqueries and every other node kind are left
/// out.
const PROVABLE_NODES: [&str; 16] = [
    "ColumnRef",
    "AConst",
    "TypeCast",
    "AExpr",
    "BoolExpr",
    "NullTest",
    "BooleanTest",
    "List",
    "CaseExpr",
    "CaseWhen",
    "CoalesceExpr",
    "MinMaxExpr",
    "FuncCall",
    "String",
    "Integer",
    "ParamRef",
];

/// `n` without source locations, with every column reference replaced by the
/// field `scope` binds it to, so a qualified, an unqualified and a
/// `*`-expanded spelling of one column compare equal. Casts, operators,
/// operand order, function names and literals stay as written. `None` when
/// the tree holds a node kind outside `PROVABLE_NODES`, or a call with
/// `OVER`, an aggregate `ORDER BY`, `FILTER` or `WITHIN GROUP`: equal trees
/// are then no proof of one PostgreSQL expression. Equal results prove
/// equal expressions; unequal results prove nothing.
pub(super) fn provable_tree(n: &pg::Node, scope: &Scope) -> Result<Option<serde_json::Value>> {
    fn bind(value: &mut serde_json::Value, scope: &Scope) -> Result<bool> {
        match value {
            serde_json::Value::Object(object) => {
                if let Some(serde_json::Value::Object(kind)) = object.get("node") {
                    let [(name, body)] = kind.iter().collect::<Vec<_>>()[..] else {
                        return Ok(false);
                    };
                    if !PROVABLE_NODES.contains(&name.as_str()) {
                        return Ok(false);
                    }
                    if name == "FuncCall"
                        && (!body["over"].is_null()
                            || body["agg_order"]
                                .as_array()
                                .is_none_or(|order| !order.is_empty())
                            || !body["agg_filter"].is_null()
                            || body["agg_within_group"].as_bool() != Some(false))
                    {
                        return Ok(false);
                    }
                    if name == "ColumnRef" {
                        let parts: Option<Vec<String>> =
                            body["fields"].as_array().and_then(|fields| {
                                fields
                                    .iter()
                                    .map(|field| {
                                        field["node"]["String"]["sval"].as_str().map(String::from)
                                    })
                                    .collect()
                            });
                        let Some(parts) = parts else {
                            return Ok(false);
                        };
                        let id = scope.column(&parts, -1)?.id;
                        *value = serde_json::json!({ "field": id.0 });
                        return Ok(true);
                    }
                }
                for child in object.values_mut() {
                    if !bind(child, scope)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            serde_json::Value::Array(items) => {
                for child in items {
                    if !bind(child, scope)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            _ => Ok(true),
        }
    }
    let mut tree = ast_key(n);
    Ok(bind(&mut tree, scope)?.then_some(tree))
}
pub(super) fn scalar_subquery_key(n: &pg::Node) -> String {
    serde_json::to_string(&(location(n), ast_key(n))).expect("finite scalar subquery AST")
}
pub(super) fn parse_bool(s: &str) -> Option<bool> {
    let s = sql_trim(s).to_ascii_lowercase();
    if s == "1" {
        return Some(true);
    }
    if s == "0" {
        return Some(false);
    }
    if s.is_empty() {
        return None;
    }
    let yes = ["true", "yes", "on"].iter().any(|v| v.starts_with(&s));
    let no = ["false", "no", "off"].iter().any(|v| v.starts_with(&s));
    match (yes, no) {
        (true, false) => Some(true),
        (false, true) => Some(false),
        _ => None,
    }
}

// PostgreSQL's input functions trim ASCII space characters, not Unicode spaces.
pub(super) fn sql_trim(s: &str) -> &str {
    s.trim_matches(|c: char| c == ' ' || ('\t'..='\r').contains(&c))
}

/// An ORDER BY item's direction and SQL NULL placement (NULLS LAST for ASC,
/// NULLS FIRST for DESC unless written).
pub(super) fn sort_placement(
    sort: &pg::SortBy,
    item: &pg::Node,
) -> Result<(SortDirection, NullPlacement)> {
    let direction = match pg::SortByDir::try_from(sort.sortby_dir).ok() {
        Some(pg::SortByDir::SortbyDefault | pg::SortByDir::SortbyAsc) => SortDirection::Ascending,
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
    Ok((direction, nulls))
}
