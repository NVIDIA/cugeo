// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The column types of VALUES lists and set operations, which are not
//! admitted, resolved as PostgreSQL's analysis resolves them so their
//! errors come before the refusal: no common type (TypeMismatch, 42804), or
//! an unknown literal its column's type rejects (22P02, 22003).
//!
//! VALUES resolves each column in order: its typed values' common type,
//! then its unknown literals coerced to it. A set operation resolves its
//! operands left to right, depth first; each operation resolves its two
//! operands' columns in order and coerces an operand's unknown literal
//! output to the column's type there, so an earlier operation's literal
//! error comes before a later operation's TypeMismatch.
//!
//! Only these three codes are reported; any other analysis error, lists or
//! operands of unequal width, and a set operation operand with a `*` target
//! leave the caller's refusal.
use super::*;

/// One output column of a set operation's operand.
enum SetColumn {
    Typed(Scalar),
    /// An untyped NULL (`None`) or an unknown literal's text and location,
    /// which take the other operand's type.
    Unknown(Option<(String, i32)>),
}

impl Builder<'_> {
    /// The error PostgreSQL raises resolving `s`'s VALUES lists or set
    /// operation, if any.
    pub(super) fn unadmitted_common_types(&mut self, s: &pg::SelectStmt) -> Result<()> {
        let resolved = if !s.values_lists.is_empty() {
            self.values_common_types(s)
        } else if s.op != pg::SetOperation::SetopNone as i32 {
            self.set_operation_columns(s, 0).map(|_| ())
        } else {
            Ok(())
        };
        match resolved {
            Err(error)
                if matches!(
                    error.code,
                    Code::TypeMismatch
                        | Code::InvalidTextRepresentation
                        | Code::NumericValueOutOfRange
                ) =>
            {
                Err(error)
            }
            _ => Ok(()),
        }
    }

    fn values_common_types(&mut self, s: &pg::SelectStmt) -> Result<()> {
        let rows = s
            .values_lists
            .iter()
            .map(|row| match node(row)? {
                N::List(list) => Ok(list.items.iter().collect::<Vec<_>>()),
                _ => Err(unsupported(row, "VALUES row must be a list")),
            })
            .collect::<Result<Vec<_>>>()?;
        let width = rows[0].len();
        if rows.iter().any(|row| row.len() != width) {
            return Ok(());
        }
        let loc = location(&s.values_lists[0]);
        for column in 0..width {
            let values: Vec<_> = rows.iter().map(|row| row[column]).collect();
            self.common_arguments(&values, "VALUES", loc, &Scope::default(), false, 0)?;
        }
        Ok(())
    }

    /// The output columns of set operation operand `s`; `None` when its
    /// operands' widths differ, an operand's columns are not mapped or it
    /// nests past the nesting budget.
    fn set_operation_columns(
        &mut self,
        s: &pg::SelectStmt,
        depth: usize,
    ) -> Result<Option<Vec<SetColumn>>> {
        if depth > self.limits.nesting {
            return Ok(None);
        }
        if s.op == pg::SetOperation::SetopNone as i32 {
            return self.operand_columns(s);
        }
        let construct = match pg::SetOperation::try_from(s.op) {
            Ok(pg::SetOperation::SetopIntersect) => "INTERSECT",
            Ok(pg::SetOperation::SetopExcept) => "EXCEPT",
            _ => "UNION",
        };
        let (Some(left), Some(right)) = (s.larg.as_deref(), s.rarg.as_deref()) else {
            return Ok(None);
        };
        let Some(left) = self.set_operation_columns(left, depth + 1)? else {
            return Ok(None);
        };
        let Some(right) = self.set_operation_columns(right, depth + 1)? else {
            return Ok(None);
        };
        if left.len() != right.len() {
            return Ok(None);
        }
        left.into_iter()
            .zip(right)
            .map(|pair| self.set_column(pair, construct))
            .collect::<Result<Vec<_>>>()
            .map(Some)
    }

    /// A set operation's output column from its operands' columns.
    fn set_column(&mut self, pair: (SetColumn, SetColumn), construct: &str) -> Result<SetColumn> {
        use SetColumn::{Typed, Unknown};
        match pair {
            (Typed(left), Typed(right)) => {
                let mut values = self.value_common_type(vec![left, right], construct, -1)?;
                Ok(Typed(values.swap_remove(0)))
            }
            (Typed(value), Unknown(literal)) | (Unknown(literal), Typed(value)) => {
                if let Some((text, loc)) = literal {
                    if let Some(error) =
                        super::scalar::text_input_refusal(&text, &value.ty.data, loc, "literal")
                    {
                        return Err(error);
                    }
                }
                Ok(Typed(value))
            }
            (Unknown(_), Unknown(_)) => Ok(Typed(self.literal(
                Literal::Null,
                ValueType::text(true),
                -1,
            )?)),
        }
    }

    /// The output columns of a SELECT set operation operand, after its own
    /// analysis; `None` when a target is a `*` expansion, whose columns are
    /// not mapped to their targets. Every other target is one column.
    fn operand_columns(&mut self, s: &pg::SelectStmt) -> Result<Option<Vec<SetColumn>>> {
        let (_, scope) = self.select(s, true)?;
        let Some(targets) = s
            .target_list
            .iter()
            .map(|target| match target.node.as_ref() {
                Some(N::ResTarget(target)) => target.val.as_deref().filter(|value| !star(value)),
                _ => None,
            })
            .collect::<Option<Vec<&pg::Node>>>()
        else {
            return Ok(None);
        };
        targets
            .into_iter()
            .zip(&scope.columns)
            .map(|(target, column)| match target.node.as_ref() {
                Some(N::AConst(c)) if c.isnull => Ok(SetColumn::Unknown(None)),
                Some(N::AConst(pg::AConst {
                    val: Some(pg::a_const::Val::Sval(text)),
                    location,
                    ..
                })) => Ok(SetColumn::Unknown(Some((text.sval.clone(), *location)))),
                _ => self
                    .field_ref(column.id, column.ty.clone(), -1)
                    .map(SetColumn::Typed),
            })
            .collect::<Result<Vec<_>>>()
            .map(Some)
    }
}

/// Whether `value` is a `*` or `alias.*` target.
fn star(value: &pg::Node) -> bool {
    matches!(value.node.as_ref(), Some(N::ColumnRef(c))
        if c.fields.iter().any(|field| matches!(field.node, Some(N::AStar(_)))))
}
