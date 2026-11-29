// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! SELECT output identity and the resolution of GROUP BY, ORDER BY and
//! DISTINCT ON items against SELECT outputs.
//!
//! Owns: integer positions, output-name matching and the identity of the
//! outputs a name matches, and ordering-key target resolution. Does not own:
//! GROUP BY target selection (`targets`) or lowering the chosen output.

use super::*;

/// The clause an item resolves in; PostgreSQL words its errors by it.
#[derive(Clone, Copy)]
pub(super) enum OutputClause {
    GroupBy,
    OrderBy,
    DistinctOn,
}

impl OutputClause {
    fn label(self) -> &'static str {
        match self {
            Self::GroupBy => "GROUP BY",
            Self::OrderBy => "ORDER BY",
            Self::DistinctOn => "DISTINCT ON",
        }
    }
}

/// What the frontend can prove about a SELECT output's expression, as
/// PostgreSQL's parse analysis sees it.
#[derive(Clone)]
pub(super) enum OutputIdentity {
    /// A plain column reference, written or `*`-expanded, and the field it binds.
    Column(FieldId, Option<SqlTypeKey>),
    /// A literal: the `AConst` tree, constant NULL included.
    Literal(serde_json::Value, Option<SqlTypeKey>),
    /// Another expression whose `provable_tree` is available.
    Expression(serde_json::Value, Option<SqlTypeKey>),
    /// Anything else, with its tree as written (locations dropped, names
    /// unbound): equality with another output is decided only by equal
    /// written trees.
    Unproven(serde_json::Value),
}

enum Sameness {
    Same,
    Distinct,
    Undecided,
}

impl OutputIdentity {
    pub(super) fn new(target: &Target, scope: &Scope, builder: &Builder<'_>) -> Result<Self> {
        if let Some(column) = &target.bound {
            return Ok(Self::Column(
                column.id,
                builder
                    .field_presentation
                    .get(&column.id)
                    .and_then(|f| f.base.key(builder.catalog).ok()),
            ));
        }
        Self::from_expression(&target.node, scope, builder)
    }

    fn from_expression(
        expression: &pg::Node,
        scope: &Scope,
        builder: &Builder<'_>,
    ) -> Result<Self> {
        let mut normalized = expression.clone();
        fn strip_identity_casts(node: &mut pg::Node, scope: &Scope, builder: &Builder<'_>) {
            for child in children_mut(node) {
                strip_identity_casts(child, scope, builder);
            }
            let Some(N::TypeCast(cast)) = &node.node else {
                return;
            };
            let Some(argument) = cast.arg.as_deref() else {
                return;
            };
            if let Ok((_, modifier, base, values)) = builder.cast_target(cast) {
                let target = SqlPresentation {
                    base,
                    modifier: modifier.map(|value| value.typmod()),
                };
                if builder
                    .peek_presentation(argument, scope)
                    .same_type(&target)
                {
                    *node = argument.clone();
                } else if let Ok(key) = base.key(builder.catalog) {
                    if let Some(N::TypeCast(cast)) = &mut node.node {
                        if let Some(name) = &mut cast.type_name {
                            if modifier.is_some() {
                                name.typmods = values
                                    .iter()
                                    .map(|ival| pg::Node {
                                        node: Some(N::AConst(pg::AConst {
                                            val: Some(pg::a_const::Val::Ival(pg::Integer {
                                                ival: *ival,
                                            })),
                                            ..Default::default()
                                        })),
                                    })
                                    .collect();
                            }
                            name.names = [key.schema, key.name]
                                .into_iter()
                                .map(|sval| pg::Node {
                                    node: Some(N::String(pg::String { sval })),
                                })
                                .collect();
                        }
                    }
                }
            }
        }
        strip_identity_casts(&mut normalized, scope, builder);
        if let N::ColumnRef(column) = node(&normalized)? {
            if let Ok(parts) = names(&column.fields) {
                return Ok(Self::Column(
                    scope.column(&parts, column.location)?.id,
                    builder
                        .peek_presentation(expression, scope)
                        .base
                        .key(builder.catalog)
                        .ok(),
                ));
            }
        }
        let tree = provable_tree(&normalized, scope)?;
        Ok(match (&normalized.node, tree) {
            (Some(N::AConst(_)), Some(tree)) => Self::Literal(
                tree,
                builder
                    .peek_presentation(expression, scope)
                    .base
                    .key(builder.catalog)
                    .ok(),
            ),
            (_, Some(tree)) => Self::Expression(
                tree,
                builder
                    .peek_presentation(expression, scope)
                    .base
                    .key(builder.catalog)
                    .ok(),
            ),
            (_, None) => Self::Unproven(ast_key(&normalized)),
        })
    }

    fn result_key(&self) -> Option<&SqlTypeKey> {
        match self {
            Self::Column(_, key) | Self::Literal(_, key) | Self::Expression(_, key) => key.as_ref(),
            _ => None,
        }
    }

    fn compare(&self, other: &Self) -> Sameness {
        if let (Some(left), Some(right)) = (self.result_key(), other.result_key()) {
            if left != right {
                return Sameness::Distinct;
            }
        }
        match (self, other) {
            (Self::Column(left, _), Self::Column(right, _)) => {
                if left == right {
                    Sameness::Same
                } else {
                    Sameness::Distinct
                }
            }
            (Self::Expression(left, _), Self::Expression(right, _))
            | (Self::Literal(left, _), Self::Literal(right, _))
                if left == right =>
            {
                Sameness::Same
            }
            (Self::Unproven(left), Self::Unproven(right)) if left == right => Sameness::Same,
            (Self::Column(..), Self::Expression(..)) | (Self::Expression(..), Self::Column(..)) => {
                Sameness::Distinct
            }
            (Self::Literal(left, _), Self::Literal(right, _))
                if left.pointer("/node/AConst/val/Sval").is_some()
                    && right.pointer("/node/AConst/val/Sval").is_some() =>
            {
                Sameness::Distinct
            }
            (Self::Expression(left, _), Self::Expression(right, _))
            | (Self::Literal(left, _), Self::Literal(right, _)) => {
                if different_proof_leaves(left, right) || different_cast_chains(left, right) {
                    Sameness::Distinct
                } else {
                    Sameness::Undecided
                }
            }
            _ => Sameness::Undecided,
        }
    }
}

fn different_cast_chains(left: &serde_json::Value, right: &serde_json::Value) -> bool {
    fn base(mut value: &serde_json::Value) -> &serde_json::Value {
        while let Some(arg) = value.pointer("/node/TypeCast/arg") {
            value = arg;
        }
        value
    }
    left != right
        && base(left) == base(right)
        && (left.pointer("/node/TypeCast").is_some() || right.pointer("/node/TypeCast").is_some())
}

fn different_proof_leaves(left: &serde_json::Value, right: &serde_json::Value) -> bool {
    fn compare(left: &serde_json::Value, right: &serde_json::Value) -> Option<bool> {
        if left == right {
            return Some(false);
        }
        if [left, right]
            .iter()
            .any(|value| value.pointer("/node/TypeCast/arg/node/AConst").is_some())
        {
            return None;
        }
        for pointer in [
            "/field",
            "/node/ParamRef/number",
            "/node/AConst/val/Ival/ival",
            "/node/AConst/val/Boolval/boolval",
        ] {
            if let (Some(l), Some(r)) = (left.pointer(pointer), right.pointer(pointer)) {
                return Some(l != r);
            }
        }
        if let (Some(l), Some(r)) = (
            left.pointer("/node/FuncCall/funcname"),
            right.pointer("/node/FuncCall/funcname"),
        ) {
            if l.as_array()?.last()? != r.as_array()?.last()? {
                return Some(true);
            }
        }
        match (left, right) {
            (serde_json::Value::Object(l), serde_json::Value::Object(r))
                if l.keys().eq(r.keys()) =>
            {
                let mut different = false;
                for (key, l) in l {
                    different |= compare(l, &r[key])?;
                }
                Some(different)
            }
            (serde_json::Value::Array(l), serde_json::Value::Array(r)) if l.len() == r.len() => {
                let mut different = false;
                for (l, r) in l.iter().zip(r) {
                    different |= compare(l, r)?;
                }
                Some(different)
            }
            _ => None,
        }
    }
    compare(left, right) == Some(true)
}

/// The SELECT output a constant item names, or `None` when `item` is not a
/// constant. PostgreSQL's `findTargetlistEntrySQL92` gives an integer
/// constant a one-based position: outside `1..=outputs` it is `InvalidName`
/// (SQLSTATE 42P10), and every other constant (string, numeric with a
/// fraction or beyond int4, Boolean, NULL) is `Syntax` (SQLSTATE 42601).
pub(super) fn output_position(
    item: &pg::Node,
    clause: OutputClause,
    outputs: usize,
) -> Result<Option<usize>> {
    let N::AConst(constant) = node(item)? else {
        return Ok(None);
    };
    let label = clause.label();
    let Some(pg::a_const::Val::Ival(value)) = &constant.val else {
        return Err(D::new(
            Code::Syntax,
            constant.location,
            label,
            format!("non-integer constant in {label}"),
        ));
    };
    usize::try_from(value.ival)
        .ok()
        .filter(|position| (1..=outputs).contains(position))
        .map(|position| Some(position - 1))
        .ok_or_else(|| {
            D::new(
                Code::InvalidName,
                constant.location,
                label,
                format!("{label} position {} is not in select list", value.ival),
            )
        })
}

/// The SELECT output a bare name selects, or `None` when no output carries
/// it. `identity(i)` describes `targets[i]`.
///
/// A name that matches several outputs resolves to the first only when every
/// other match is provably the same expression: the same bound column, an
/// equal `provable_tree` (columns bound; operators, operand order and
/// literals as written; nodes limited to `PROVABLE_NODES`), or an equal
/// written tree outside that vocabulary.
/// `AmbiguousName` requires distinct bound leaves, exact result types or
/// retained cast structure. Proven no-op casts are removed before comparison.
/// Pairs whose parsed identity is unproven are `Unsupported`.
pub(super) fn output_by_name(
    name: &str,
    location: i32,
    clause: OutputClause,
    targets: &[Target],
    identity: impl Fn(usize) -> Result<OutputIdentity>,
) -> Result<Option<usize>> {
    let mut matches = targets
        .iter()
        .enumerate()
        .filter(|(_, target)| target.name == name)
        .map(|(index, _)| index);
    let Some(first) = matches.next() else {
        return Ok(None);
    };
    let first_identity = identity(first)?;
    for index in matches {
        match first_identity.compare(&identity(index)?) {
            Sameness::Same => {}
            Sameness::Distinct => {
                return Err(D::new(
                    Code::AmbiguousName,
                    location,
                    name,
                    format!("{} output name is ambiguous", clause.label()),
                ))
            }
            Sameness::Undecided => {
                return Err(D::new(
                    Code::Unsupported,
                    location,
                    name,
                    format!(
                        "{} name matches outputs whose expressions cannot be compared",
                        clause.label()
                    ),
                ))
            }
        }
    }
    Ok(Some(first))
}

impl Builder<'_> {
    pub(super) fn unselected_order_code(
        &self,
        expression: &pg::Node,
        identities: &[OutputIdentity],
        scope: &Scope,
    ) -> Code {
        let Ok(identity) = OutputIdentity::from_expression(expression, scope, self) else {
            return Code::InvalidName;
        };
        if identities
            .iter()
            .any(|selected| matches!(identity.compare(selected), Sameness::Undecided))
        {
            Code::Unsupported
        } else {
            Code::InvalidName
        }
    }

    /// The SELECT target an ORDER BY or DISTINCT ON item names, or `None`
    /// for an expression outside the SELECT list. `identities[i]` describes
    /// `targets[i]`.
    ///
    /// A position or a bare output name resolves as in `outputs`; an output
    /// name wins over an input column of the same name. Any other item
    /// resolves to the first target with the same proven expression identity.
    pub(super) fn order_target(
        &self,
        expression: &pg::Node,
        targets: &[Target],
        identities: &[OutputIdentity],
        scope: &Scope,
        clause: OutputClause,
    ) -> Result<Option<usize>> {
        if let Some(index) = output_position(expression, clause, targets.len())? {
            return Ok(Some(index));
        }
        if let N::ColumnRef(column) = node(expression)? {
            let parts = names(&column.fields)?;
            if let [name] = parts.as_slice() {
                if let Some(index) =
                    output_by_name(name, column.location, clause, targets, |index| {
                        Ok(identities[index].clone())
                    })?
                {
                    return Ok(Some(index));
                }
            }
        }
        let identity = match OutputIdentity::from_expression(expression, scope, self) {
            Ok(identity) => identity,
            Err(_) => return Ok(None),
        };
        Ok(identities
            .iter()
            .position(|selected| matches!(identity.compare(selected), Sameness::Same)))
    }
}
