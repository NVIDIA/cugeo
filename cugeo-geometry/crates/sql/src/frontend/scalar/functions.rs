// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Owns: the SQL binding of geometry functions (ST_Centroid, ST_Envelope,
//! ST_Buffer with canonical literal style classification, ST_DistanceSphere,
//! ST_NPoints,
//! GeometryType/ST_GeometryType, ST_AsText/ST_AsEWKT, ST_XMin..ST_YMax, ST_SRID, and ST_AsBinary
//! and ST_AsEWKB with a literal byte order), the overlays
//! ST_Difference, ST_Union(a, b) and
//! ST_SymDifference, ST_MakeValid with canonical literal parameter
//! classification, floor, replace, and EXTRACT/date_part with PostgreSQL's field
//! resolution. Overloads and result types come from
//! `cugeo_geometry_plan::functions`, so they are the binder's.
//!
//! Does not own: ST_Touches and ST_Equals (the two-geometry predicate path in
//! `scalar.rs`),
//! type inference of other calls (`typing`) or date_trunc units (`constants`).

use super::*;
use cugeo_geometry_plan::functions::signature;

/// The Julian day number of 1970-01-01.
const UNIX_EPOCH_JULIAN_DAY: i64 = 2_440_588;

/// Whether this module binds `meaning`.
pub(super) fn is_function(meaning: SqlMeaning) -> bool {
    matches!(
        meaning,
        SqlMeaning::UnaryUnion
            | SqlMeaning::CollectionExtract
            | SqlMeaning::Centroid
            | SqlMeaning::Envelope
            | SqlMeaning::Boundary
            | SqlMeaning::Buffer
            | SqlMeaning::DistanceSphere
            | SqlMeaning::NPoints
            | SqlMeaning::GeometryType
            | SqlMeaning::StGeometryType
            | SqlMeaning::AsText
            | SqlMeaning::AsEwkt
            | SqlMeaning::XMin
            | SqlMeaning::YMin
            | SqlMeaning::XMax
            | SqlMeaning::YMax
            | SqlMeaning::Srid
            | SqlMeaning::AsBinary
            | SqlMeaning::AsEwkb
            | SqlMeaning::Difference
            | SqlMeaning::Union
            | SqlMeaning::SymDifference
            | SqlMeaning::MakeValid
            | SqlMeaning::Floor
            | SqlMeaning::Replace
            | SqlMeaning::Extract
            | SqlMeaning::DatePart
    )
}

/// The context type of operand `index` of a function this module binds.
pub(super) fn operand_hint(meaning: SqlMeaning, index: usize) -> Option<DataType> {
    match (meaning, index) {
        (SqlMeaning::CollectionExtract, 1) => Some(DataType::Int32),
        (SqlMeaning::Buffer, 1) => Some(DataType::Float64),
        (SqlMeaning::Buffer, 2) => Some(ValueType::text(false).data),
        (SqlMeaning::DistanceSphere, 1) => Some(generic_geometry().data),
        (SqlMeaning::DistanceSphere, 2) => Some(DataType::Float64),
        (SqlMeaning::AsText | SqlMeaning::AsEwkt, 1) => Some(DataType::Int32),
        (SqlMeaning::AsBinary | SqlMeaning::AsEwkb, 1) => Some(ValueType::text(false).data),
        (SqlMeaning::MakeValid, 1) => Some(ValueType::text(false).data),
        (SqlMeaning::Replace, _) => Some(ValueType::text(false).data),
        // floor(numeric) is its own overload: a numeric constant stays one.
        (SqlMeaning::Floor, _) => None,
        (SqlMeaning::Extract | SqlMeaning::DatePart, 0) => Some(ValueType::text(false).data),
        (SqlMeaning::Extract | SqlMeaning::DatePart, _) => None,
        (SqlMeaning::Difference | SqlMeaning::Union | SqlMeaning::SymDifference, 1) => {
            Some(generic_geometry().data)
        }
        (_, 0) => Some(generic_geometry().data),
        _ => None,
    }
}

/// The canonical field of a constant first operand of EXTRACT/date_part.
pub(super) fn field_literal(call: &pg::FuncCall) -> Option<&'static str> {
    let N::AConst(constant) = call.args.first()?.node.as_ref()? else {
        return None;
    };
    match &constant.val {
        Some(pg::a_const::Val::Sval(value)) if !constant.isnull => {
            postgres_extract_field(&value.sval)
        }
        _ => None,
    }
}

/// PostgreSQL's EXTRACT/date_part field resolution for timestamp without
/// time zone (`DecodeUnits`, then `DecodeSpecial`, over the lowercased first
/// ten bytes; src/backend/utils/adt/datetime.c). Returns the canonical
/// `core:extract` field, julian (`j`, `jd`, `julian`) included. The time-zone
/// fields are not resolved.
pub(crate) fn postgres_extract_field(spelling: &str) -> Option<&'static str> {
    if let Some(unit) = postgres_date_trunc_unit(spelling) {
        return Some(match unit {
            "microseconds" => "microsecond",
            "milliseconds" => "millisecond",
            unit => unit,
        });
    }
    let lowered = spelling.to_ascii_lowercase();
    Some(match &lowered.as_bytes()[..lowered.len().min(10)] {
        b"epoch" => "epoch",
        b"dow" => "dow",
        b"isodow" => "isodow",
        b"doy" => "doy",
        b"isoyear" => "isoyear",
        b"j" | b"jd" | b"julian" => "julian",
        _ => return None,
    })
}

impl Builder<'_> {
    /// Lower one call of a function this module binds.
    pub(super) fn function_call(
        &mut self,
        meaning: SqlMeaning,
        c: &pg::FuncCall,
        scope: &Scope,
        post: bool,
        depth: usize,
    ) -> Result<Scalar> {
        let loc = c.location;
        let operation = meaning.operation().expect("a catalog operation");
        let mut args = Vec::with_capacity(c.args.len());
        if matches!(meaning, SqlMeaning::Extract | SqlMeaning::DatePart) {
            let field = field_literal(c).ok_or_else(|| {
                D::new(
                    Code::Unsupported,
                    loc,
                    operation.id(),
                    "the field must be a non-null string literal naming a PostgreSQL timestamp field (the time-zone fields are not admitted)",
                )
            })?;
            let text = self.literal(Literal::Text(field.into()), ValueType::text(false), loc)?;
            let source = self.expr(&c.args[1], scope, None, post, depth + 1)?;
            if source.ty.data == DataType::Date {
                return self.date_field(meaning, field, text, source, loc);
            }
            args.push(text);
            args.push(source);
        } else {
            for (index, argument) in c.args.iter().enumerate() {
                let arg = self.expr(
                    argument,
                    scope,
                    operand_hint(meaning, index),
                    post,
                    depth + 1,
                )?;
                let float8 = operand_hint(meaning, index) == Some(DataType::Float64)
                    || (meaning == SqlMeaning::Floor
                        && matches!(arg.ty.data, DataType::Int32 | DataType::Int64));
                if meaning == SqlMeaning::Floor
                    && matches!(arg.ty.data, DataType::Numeric | DataType::Decimal { .. })
                {
                    return Err(D::new(
                        Code::Unsupported,
                        loc,
                        operation.id(),
                        "floor(numeric) returns numeric; only floor(double precision) is admitted",
                    ));
                }
                args.push(if float8 {
                    self.coerce_float64(arg, loc)?
                } else {
                    arg
                });
            }
        }
        if meaning == SqlMeaning::CollectionExtract
            && args[1].ty.data == DataType::Int32
            && !matches!(
                self.literal_value(&args[1]),
                Some(Literal::Int32(3) | Literal::Null)
            )
        {
            return Err(D::new(
                Code::Unsupported,
                loc,
                operation.id(),
                "CollectionExtract requires literal polygon selector 3",
            ));
        }
        if meaning == SqlMeaning::Buffer && args.len() == 3 {
            use cugeo_geometry_plan::functions::{classify_buffer_style, BufferStyle};
            let option = args.pop().expect("third Buffer operand");
            let style = match option.ty.data {
                DataType::Int32 | DataType::Text { .. } => match self.literal_value(&option) {
                    Some(Literal::Null) => {
                        args.push(option);
                        None
                    }
                    Some(Literal::Text(style)) => Some(classify_buffer_style(&style)),
                    Some(Literal::Int32(q)) => Some(BufferStyle::Round {
                        quadrant_segments: q,
                    }),
                    _ => {
                        return Err(D::new(
                            Code::Unsupported,
                            loc,
                            operation.id(),
                            "Buffer options require a Text or Int32 literal",
                        ))
                    }
                },
                _ => {
                    args.push(option);
                    None
                }
            };
            if let Some(style) = style {
                match style {
                    BufferStyle::Round { quadrant_segments: 8 } => {}
                    BufferStyle::Round { quadrant_segments: q } if (1..=65536).contains(&q) => {
                        args.push(self.literal(Literal::Int32(q), ValueType::int32(false), loc)?);
                    }
                    BufferStyle::Invalid => args.push(self.literal(
                        Literal::Text("invalid".into()), ValueType::text(false), loc,
                    )?),
                    _ if args.iter().any(|arg| self.is_null_literal(arg)) => {}
                    _ => return Err(D::new(Code::Unsupported, loc, operation.id(),
                        "the valid buffer style is outside round, both-sided quadrant segments 1..65536")),
                }
            }
        }
        if matches!(meaning, SqlMeaning::AsText | SqlMeaning::AsEwkt)
            && matches!(args[0].ty.data, DataType::Text { .. })
        {
            return Err(D::new(
                Code::Unsupported,
                loc,
                operation.id(),
                "the text overload parses its operand as geometry; only geometry operands are admitted",
            ));
        }
        if matches!(meaning, SqlMeaning::AsBinary | SqlMeaning::AsEwkb) && args.len() == 2 {
            let order = args.pop().expect("the byte order operand");
            let order = match (self.literal_value(&order), &order.ty.data) {
                (Some(Literal::Text(text)), _) => {
                    self.literal(Literal::Text(text), ValueType::text(false), loc)?
                }
                (Some(Literal::Null), DataType::Text { .. }) => order,
                _ => {
                    return Err(D::new(
                        Code::Unsupported,
                        loc,
                        operation.id(),
                        "the byte order must be a text literal",
                    ))
                }
            };
            args.push(order);
        }
        // Operand kinds outside (geometry [, text]) select no overload
        // (42883), whatever the dimensions or parameter string: the invalid
        // signature precedes every capability refusal.
        if meaning == SqlMeaning::MakeValid
            && !(matches!(&args[0].ty.data, DataType::Geometry(_))
                && args
                    .get(1)
                    .is_none_or(|parameters| matches!(&parameters.ty.data, DataType::Text { .. })))
        {
            return Err(D::new(
                Code::TypeMismatch,
                loc,
                operation.id(),
                "ST_MakeValid requires a Geometry and an optional Text parameter literal",
            ));
        }
        if meaning == SqlMeaning::MakeValid && args.len() == 2 {
            let parameters = args.pop().expect("second MakeValid operand");
            match self.literal_value(&parameters) {
                Some(Literal::Null) => args.push(parameters),
                Some(Literal::Text(text)) => {
                    if cugeo_geometry_plan::functions::make_valid_parameters_accepted(&text) {
                        return Err(D::new(
                            Code::UnadmittedForm,
                            loc,
                            operation.id(),
                            "ST_MakeValid with a parameter string is not admitted; the one-argument default linework form is",
                        ));
                    }
                    args.push(self.literal(
                        Literal::Text("invalid".into()),
                        ValueType::text(false),
                        loc,
                    )?);
                }
                _ => {
                    return Err(D::new(
                        Code::UnadmittedForm,
                        loc,
                        operation.id(),
                        "ST_MakeValid parameters require a Text literal",
                    ))
                }
            }
        }
        let field = match &self.expressions[args[0].id.0 as usize].kind {
            ExprKind::Literal {
                value: Literal::Text(text),
                ..
            } => Some(text.clone()),
            _ => None,
        };
        let types: Vec<_> = args.iter().map(|argument| &argument.ty).collect();
        if matches!(
            operation,
            Operation::Difference | Operation::Union | Operation::SymDifference
        ) && types
            .iter()
            .all(|value| matches!(&value.data, DataType::Geometry(_)))
            && types.iter().any(
                |value| matches!(&value.data, DataType::Geometry(g) if !g.axes.contains(&Axes::XY)),
            )
        {
            return Err(D::new(
                Code::Unsupported,
                loc,
                operation.id(),
                "geometry overlay requires an admitted XY profile",
            ));
        }
        if operation == Operation::MakeValid
            && matches!(&types[0].data, DataType::Geometry(g) if !g.axes.contains(&Axes::XY))
        {
            return Err(D::new(
                Code::UnadmittedForm,
                loc,
                operation.id(),
                "ST_MakeValid repairs an admitted XY profile only",
            ));
        }
        match signature(operation, &types, field.as_deref()) {
            Some(Ok((_, result))) => self.call(operation.id(), args, result, loc),
            Some(Err(reason)) => Err(D::new(Code::TypeMismatch, loc, operation.id(), reason)),
            None => unreachable!("every function this module binds has a signature"),
        }
    }

    /// EXTRACT/date_part of a date. date_part(text, date) is PostgreSQL's
    /// SQL function over the date's midnight timestamp. EXTRACT(field FROM
    /// date) is extract_date: the date fields equal the midnight timestamp's,
    /// whole numbers at display scale 0; epoch is the day count times 86400
    /// at scale 0 (the timestamp's epoch has scale 6) and julian the Julian
    /// day number at scale 0 (the timestamp's has scale 20, 24 or 28); the
    /// time-of-day fields raise `unit "..." not supported for type date` on
    /// every present row, so they are refused here.
    fn date_field(
        &mut self,
        meaning: SqlMeaning,
        field: &'static str,
        text: Scalar,
        date: Scalar,
        loc: i32,
    ) -> Result<Scalar> {
        let operation = meaning.operation().expect("a catalog operation");
        if meaning == SqlMeaning::Extract {
            if matches!(
                field,
                "hour" | "minute" | "second" | "millisecond" | "microsecond"
            ) {
                return Err(D::new(
                    Code::Unsupported,
                    loc,
                    operation.id(),
                    format!(
                        "unit \"{field}\" not supported for type date (PostgreSQL raises it for every present row)"
                    ),
                ));
            }
            if matches!(field, "epoch" | "julian") {
                let nullable = date.ty.nullable;
                let epoch = self.literal(Literal::Date(0), ValueType::date(false), loc)?;
                let days = self.call(
                    Operation::SubtractDate.id(),
                    vec![date, epoch],
                    ValueType::int32(nullable),
                    loc,
                )?;
                let days = self.call(
                    Operation::ToInt64.id(),
                    vec![days],
                    ValueType::int64(nullable),
                    loc,
                )?;
                let (combine, constant) = if field == "epoch" {
                    (Operation::Multiply, 86_400)
                } else {
                    (Operation::Add, UNIX_EPOCH_JULIAN_DAY)
                };
                let constant =
                    self.literal(Literal::Int64(constant), ValueType::int64(false), loc)?;
                let whole = self.call(
                    combine.id(),
                    vec![days, constant],
                    ValueType::int64(nullable),
                    loc,
                )?;
                return self.call(
                    Operation::ToNumeric.id(),
                    vec![whole],
                    ValueType::numeric(nullable),
                    loc,
                );
            }
        }
        let timestamp = self.date_to_timestamp(date, loc)?;
        let args = vec![text, timestamp];
        let types: Vec<_> = args.iter().map(|argument| &argument.ty).collect();
        match signature(operation, &types, Some(field)) {
            Some(Ok((_, result))) => self.call(operation.id(), args, result, loc),
            Some(Err(reason)) => Err(D::new(Code::TypeMismatch, loc, operation.id(), reason)),
            None => unreachable!("every function this module binds has a signature"),
        }
    }
}

/// The result domain of a function this module binds, before its operands
/// are bound (the bound result type comes from `cugeo_geometry_plan::functions`).
pub(super) fn peek_result(meaning: SqlMeaning) -> DataType {
    match meaning {
        SqlMeaning::NPoints | SqlMeaning::Srid => DataType::Int32,
        SqlMeaning::AsBinary | SqlMeaning::AsEwkb => DataType::Binary,
        SqlMeaning::GeometryType
        | SqlMeaning::StGeometryType
        | SqlMeaning::AsText
        | SqlMeaning::AsEwkt
        | SqlMeaning::Replace => ValueType::text(false).data,
        SqlMeaning::Extract => DataType::Numeric,
        SqlMeaning::XMin
        | SqlMeaning::YMin
        | SqlMeaning::XMax
        | SqlMeaning::YMax
        | SqlMeaning::Floor
        | SqlMeaning::DatePart
        | SqlMeaning::DistanceSphere => DataType::Float64,
        _ => generic_geometry().data,
    }
}
