// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

/// SQL base identity and modifier from statement Describe, in result order.
/// Keys resolve in the compilation catalog; modifiers use PostgreSQL encoding.
/// An opaque projection has no admitted SQL identity.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct SqlResultColumn {
    pub sql_type: Option<SqlTypeKey>,
    pub typmod: i32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SqlBase {
    Unknown,
    Unadmitted,
    Boolean,
    Int32,
    Int64,
    Float64,
    Binary,
    Text,
    Varchar,
    Numeric,
    Timestamp,
    Date,
    Interval,
    Geometry(usize),
    Geography(usize),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum ExprTypmod {
    Unknown,
    Geometry(GeometryTypmod),
    Sql(i32),
}
impl ExprTypmod {
    fn postgres(&self) -> i32 {
        match self {
            Self::Unknown => -1,
            Self::Geometry(value) => value.postgres_typmod(),
            Self::Sql(value) => *value,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct SqlPresentation {
    pub base: SqlBase,
    pub modifier: Option<ExprTypmod>,
}
impl SqlPresentation {
    /// Equality of proven SQL base identities and effective modifiers.
    pub fn same_type(&self, other: &Self) -> bool {
        !matches!(self.base, SqlBase::Unknown | SqlBase::Unadmitted)
            && self.base == other.base
            && self.modifier != Some(ExprTypmod::Unknown)
            && self.modifier == other.modifier
    }
    pub fn new(base: SqlBase) -> Self {
        Self {
            base,
            modifier: (base == SqlBase::Unknown).then_some(ExprTypmod::Unknown),
        }
    }
    pub fn coerce_base(&mut self, base: SqlBase) {
        if self.base != base {
            self.base = base;
            self.modifier = None;
        }
    }
    pub fn output(mut self) -> Self {
        if self.base == SqlBase::Unknown {
            self.base = SqlBase::Text;
            self.modifier = None;
        }
        self
    }
    pub fn seal(&self, catalog: &SqlCatalog) -> Result<SqlResultColumn> {
        if self.modifier == Some(ExprTypmod::Unknown) {
            return Err(D::new(
                Code::Unsupported,
                -1,
                "SQL result",
                "unproven SQL modifier",
            ));
        }
        Ok(SqlResultColumn {
            sql_type: if self.base == SqlBase::Unadmitted {
                None
            } else {
                Some(self.base.key(catalog)?)
            },
            typmod: self.modifier.as_ref().map_or(-1, ExprTypmod::postgres),
        })
    }
}

impl SqlBase {
    pub(super) fn common(bases: impl Iterator<Item = Self>) -> Option<Self> {
        let mut first = None;
        let mut promoted = None;
        for base in bases.filter(|base| *base != Self::Unknown) {
            first.get_or_insert(base);
            let rank = |base| match base {
                Self::Float64 => 4,
                Self::Numeric => 3,
                Self::Int64 => 2,
                Self::Timestamp => 1,
                _ => 0,
            };
            if rank(base) > promoted.map_or(0, rank) {
                promoted = Some(base);
            }
        }
        promoted.or(first)
    }
    pub(super) fn key(self, catalog: &SqlCatalog) -> Result<SqlTypeKey> {
        let name = match self {
            Self::Unadmitted => {
                return Err(D::new(
                    Code::UnadmittedType,
                    -1,
                    "SQL result",
                    "value has no admitted SQL base identity",
                ))
            }
            Self::Unknown => {
                return Err(D::new(
                    Code::MissingDeclaration,
                    -1,
                    "SQL result",
                    "unresolved SQL base identity",
                ))
            }
            Self::Text => "text",
            Self::Varchar => "varchar",
            Self::Boolean => "bool",
            Self::Int32 => "int4",
            Self::Int64 => "int8",
            Self::Float64 => "float8",
            Self::Binary => "bytea",
            Self::Numeric => "numeric",
            Self::Timestamp => "timestamp",
            Self::Date => "date",
            Self::Interval => "interval",
            Self::Geometry(index) | Self::Geography(index) => {
                let symbol = &catalog.types[index];
                return Ok(SqlTypeKey::new(&symbol.schema, &symbol.name));
            }
        };
        Ok(SqlTypeKey::new("pg_catalog", name))
    }
}

impl Builder<'_> {
    pub(super) fn base_key(&self, key: &SqlTypeKey) -> SqlBase {
        let index = self
            .catalog
            .types
            .iter()
            .position(|symbol| symbol.schema == key.schema && symbol.name == key.name)
            .expect("validated SQL type identity");
        self.base_symbol(index)
    }
    pub(super) fn base_symbol(&self, index: usize) -> SqlBase {
        let symbol = &self.catalog.types[index];
        match symbol.meaning {
            SqlTypeMeaning::Boolean => SqlBase::Boolean,
            SqlTypeMeaning::Int32 => SqlBase::Int32,
            SqlTypeMeaning::Int64 => SqlBase::Int64,
            SqlTypeMeaning::Float64 => SqlBase::Float64,
            SqlTypeMeaning::Binary => SqlBase::Binary,
            SqlTypeMeaning::Text if symbol.name == "varchar" => SqlBase::Varchar,
            SqlTypeMeaning::Text => SqlBase::Text,
            SqlTypeMeaning::Numeric => SqlBase::Numeric,
            SqlTypeMeaning::Timestamp => SqlBase::Timestamp,
            SqlTypeMeaning::Date => SqlBase::Date,
            SqlTypeMeaning::Interval => SqlBase::Interval,
            SqlTypeMeaning::Geometry => SqlBase::Geometry(index),
            SqlTypeMeaning::Geography => SqlBase::Geography(index),
            SqlTypeMeaning::Unsupported => SqlBase::Unknown,
        }
    }
    pub(super) fn presentation(&self, data: &DataType) -> SqlPresentation {
        let base = match data {
            DataType::Boolean => SqlBase::Boolean,
            DataType::Int32 => SqlBase::Int32,
            DataType::Int64 => SqlBase::Int64,
            DataType::Float64 => SqlBase::Float64,
            DataType::Binary => SqlBase::Binary,
            DataType::Text { .. } => SqlBase::Text,
            DataType::Decimal { .. } | DataType::Numeric => SqlBase::Numeric,
            DataType::Timestamp { .. } => SqlBase::Timestamp,
            DataType::Date => SqlBase::Date,
            DataType::Duration { .. } => SqlBase::Interval,
            DataType::Geometry(_) => self
                .catalog
                .types
                .iter()
                .position(|symbol| symbol.meaning == SqlTypeMeaning::Geometry)
                .map_or(SqlBase::Unadmitted, SqlBase::Geometry),
            DataType::Geography(_) => self
                .catalog
                .types
                .iter()
                .position(|symbol| symbol.meaning == SqlTypeMeaning::Geography)
                .map_or(SqlBase::Unadmitted, SqlBase::Geography),
            _ => SqlBase::Unadmitted,
        };
        SqlPresentation::new(base)
    }
    pub(super) fn peek_base(&self, node: &pg::Node, scope: &Scope) -> Option<SqlBase> {
        let base = self.peek_presentation(node, scope).base;
        (base != SqlBase::Unknown).then_some(base)
    }
    pub(super) fn peek_presentation(&self, node: &pg::Node, scope: &Scope) -> SqlPresentation {
        let unknown = || SqlPresentation::new(SqlBase::Unknown);
        match node.node.as_ref() {
            Some(N::ColumnRef(column)) => names(&column.fields)
                .ok()
                .and_then(|names| scope.column(&names, column.location).ok())
                .and_then(|column| self.field_presentation.get(&column.id))
                .cloned()
                .unwrap_or_else(unknown),
            Some(N::ParamRef(parameter)) => self
                .parameter_presentation
                .get(&parameter.number.to_string())
                .cloned()
                .unwrap_or_else(unknown),
            Some(N::SubLink(_)) => scope
                .scalar_subqueries
                .get(&scalar_subquery_key(node))
                .and_then(|column| self.field_presentation.get(&column.id))
                .cloned()
                .unwrap_or_else(unknown),
            Some(N::AConst(value))
                if value.isnull || matches!(value.val, Some(pg::a_const::Val::Sval(_))) =>
            {
                unknown()
            }
            Some(N::AConst(value)) if matches!(value.val, Some(pg::a_const::Val::Fval(_))) => {
                SqlPresentation::new(
                    self.peek(node, scope)
                        .map_or(SqlBase::Numeric, |data| self.presentation(&data).base),
                )
            }
            Some(N::TypeCast(cast)) => self
                .cast_target(cast)
                .map(|(_, modifier, base, _)| SqlPresentation {
                    base,
                    modifier: modifier.map(|value| value.typmod()),
                })
                .unwrap_or_else(|_| unknown()),
            Some(N::CoalesceExpr(call)) => self.common_presentation(call.args.iter(), scope),
            Some(N::MinMaxExpr(call)) => self.common_presentation(call.args.iter(), scope),
            Some(N::CaseExpr(case)) => self.common_presentation(
                case.defresult
                    .as_deref()
                    .into_iter()
                    .chain(case.args.iter().filter_map(|arm| match arm.node.as_ref() {
                        Some(N::CaseWhen(when)) => when.result.as_deref(),
                        _ => None,
                    })),
                scope,
            ),
            Some(N::AExpr(expr)) if expr.lexpr.is_none() => expr
                .rexpr
                .as_deref()
                .map(|node| self.peek_presentation(node, scope))
                .unwrap_or_else(unknown),
            Some(N::AExpr(expr))
                if pg::AExprKind::try_from(expr.kind).ok() == Some(pg::AExprKind::AexprNullif) =>
            {
                let left = expr
                    .lexpr
                    .as_deref()
                    .map(|node| self.peek_presentation(node, scope))
                    .unwrap_or_else(unknown);
                let right = expr
                    .rexpr
                    .as_deref()
                    .map(|node| self.peek_presentation(node, scope))
                    .unwrap_or_else(unknown);
                let base = self.nullif_base(left.base, right.base);
                if base == left.base {
                    left
                } else {
                    SqlPresentation::new(base)
                }
            }
            Some(N::FuncCall(call))
                if self.function(call).ok().is_some_and(|meaning| {
                    matches!(
                        meaning,
                        SqlMeaning::Lag
                            | SqlMeaning::Lead
                            | SqlMeaning::FirstValue
                            | SqlMeaning::LastValue
                    )
                }) =>
            {
                let base = if call.args.len() == 3 {
                    self.common_base([&call.args[0], &call.args[2]].into_iter(), scope)
                } else {
                    call.args
                        .first()
                        .and_then(|node| self.peek_base(node, scope))
                };
                SqlPresentation::new(base.unwrap_or(SqlBase::Unknown))
            }
            _ => self
                .peek(node, scope)
                .map(|data| self.presentation(&data))
                .unwrap_or_else(unknown),
        }
    }
    fn common_presentation<'a>(
        &self,
        nodes: impl Iterator<Item = &'a pg::Node>,
        scope: &Scope,
    ) -> SqlPresentation {
        let values: Vec<_> = nodes
            .map(|node| self.peek_presentation(node, scope))
            .collect();
        let mut result = SqlPresentation::new(
            SqlBase::common(values.iter().map(|value| value.base)).unwrap_or(SqlBase::Text),
        );
        if let Some(first) = values.first() {
            if values
                .iter()
                .all(|value| value.base == result.base && value.modifier == first.modifier)
            {
                result.modifier = first.modifier.clone();
            }
        }
        result
    }
    pub(super) fn nullif_base(&self, left: SqlBase, right: SqlBase) -> SqlBase {
        if matches!(left, SqlBase::Text | SqlBase::Varchar)
            || left == SqlBase::Unknown
                && matches!(right, SqlBase::Text | SqlBase::Varchar | SqlBase::Unknown)
        {
            return SqlBase::Text;
        }
        if left == SqlBase::Unknown {
            return right;
        }
        if matches!(left, SqlBase::Int32 | SqlBase::Int64)
            && matches!(right, SqlBase::Int32 | SqlBase::Int64)
        {
            return left;
        }
        if matches!(
            left,
            SqlBase::Int32 | SqlBase::Int64 | SqlBase::Numeric | SqlBase::Float64
        ) && matches!(
            right,
            SqlBase::Int32 | SqlBase::Int64 | SqlBase::Numeric | SqlBase::Float64
        ) {
            return SqlBase::common([left, right].into_iter()).unwrap_or(left);
        }
        left
    }
    pub(super) fn common_base<'a>(
        &self,
        nodes: impl Iterator<Item = &'a pg::Node>,
        scope: &Scope,
    ) -> Option<SqlBase> {
        SqlBase::common(nodes.filter_map(|node| self.peek_base(node, scope)))
    }
    pub(super) fn common_hint<'a>(
        &self,
        nodes: impl Iterator<Item = &'a pg::Node>,
        scope: &Scope,
    ) -> Option<DataType> {
        let nodes: Vec<_> = nodes.collect();
        let hint = super::conditional::peek_common(nodes.iter().map(|node| self.peek(node, scope)));
        hint.or_else(|| match self.common_base(nodes.into_iter(), scope) {
            Some(SqlBase::Numeric) => Some(DataType::Numeric),
            None => Some(ValueType::text(false).data),
            _ => None,
        })
    }
    pub(super) fn infer_context(
        &mut self,
        node: &pg::Node,
        scope: &Scope,
        expected: Option<DataType>,
        base: Option<SqlBase>,
        depth: usize,
    ) -> Result<()> {
        let fresh = match node.node.as_ref() {
            Some(N::ParamRef(parameter))
                if !self
                    .schema
                    .parameters
                    .contains_key(&parameter.number.to_string()) =>
            {
                Some(parameter.number.to_string())
            }
            _ => None,
        };
        self.infer(node, scope, expected, depth)?;
        if let (Some(name), Some(base)) = (fresh, base) {
            if let Some(value) = self.parameter_presentation.get_mut(&name) {
                value.base = base;
            }
        }
        Ok(())
    }
}
