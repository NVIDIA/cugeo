// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Constants and literals in scalar expressions: numeric/decimal/float literals,
//! constant folding of float operands, date_trunc units and geometry constructors
//! over literal arguments.
//!
//! Does not own: type inference (`typing`) or operand coercion (`operands`).

use super::*;
use literals::InputVerdict;

impl Builder<'_> {
    pub(super) fn constant_float(&self, id: ExprId) -> Option<f64> {
        match &self.expressions[id.0 as usize].kind {
            ExprKind::Literal { value, value_type } => {
                match cugeo_geometry_plan::arithmetic::literal_to_float64(value, value_type)
                    .ok()?
                    .value
                {
                    Literal::Float64(bits) => Some(f64::from_bits(bits)),
                    _ => None,
                }
            }
            ExprKind::Call {
                operation,
                arguments,
            } if operation == "core:to_float64" || operation == "core:to_int64" => {
                self.constant_float(arguments[0])
            }
            _ => None,
        }
    }

    pub(super) fn date_trunc_unit_literal(&self, call: &pg::FuncCall) -> Result<String> {
        let invalid = |reason: &str| D::new(Code::Unsupported, call.location, "date_trunc", reason);
        let literal = || {
            invalid(
                "the unit must be a non-null string literal naming a PostgreSQL date_trunc unit",
            )
        };
        let argument = call.args.first().ok_or_else(literal)?;
        let N::AConst(constant) = node(argument)? else {
            return Err(literal());
        };
        if constant.isnull {
            return Err(literal());
        }
        let Some(pg::a_const::Val::Sval(value)) = &constant.val else {
            return Err(literal());
        };
        postgres_date_trunc_unit(&value.sval)
            .map(str::to_owned)
            .ok_or_else(|| invalid("unit not recognized for type timestamp without time zone"))
    }

    /// Lower a geometry constructor to its catalog call. Normalize
    /// folds representable all-literal coordinate constructors and normalized-zero
    /// labeling of WKT to WKT. Strict all-literal NULL calls fold to typed NULL;
    /// other labeling calls remain. Transform uses the exact target int4;
    /// SetSRID normalizes labels. Coordinate constructors admit only 0 or NULL.
    pub(super) fn geometry_constructor(
        &mut self,
        call: &pg::FuncCall,
        scope: &Scope,
        post: bool,
        depth: usize,
    ) -> Result<Scalar> {
        let meaning = self.call_meaning(call, scope)?;
        let name = names(&call.funcname)?.pop().unwrap_or_default();
        let loc = call.location;
        let fail = |detail: &str| D::new(Code::Unsupported, loc, &name, detail);
        let (value, srid_index) = match meaning {
            SqlMeaning::GeomFromText => {
                let invalid = |detail: String| {
                    D::new(
                        Code::Unsupported,
                        loc,
                        "ST_GeomFromText",
                        format!(
                            "a valid nonempty XY POINT or POLYGON WKT string literal is required{detail}"
                        ),
                    )
                };
                let N::AConst(constant) = node(&call.args[0])? else {
                    return Err(invalid(String::new()));
                };
                let ty = if constant.isnull {
                    ValueType::geometry(Family::all(), true)
                } else {
                    let Some(pg::a_const::Val::Sval(value)) = &constant.val else {
                        return Err(invalid(String::new()));
                    };
                    geometry_wkt_literal_check(&value.sval)
                        .map_err(|reason| invalid(format!(": {reason}")))?
                };
                let text = self.expr(
                    &call.args[0],
                    scope,
                    Some(ValueType::text(false).data),
                    post,
                    depth + 1,
                )?;
                (
                    self.call(Operation::GeomFromText.id(), vec![text], ty, loc)?,
                    1,
                )
            }
            SqlMeaning::MakePoint | SqlMeaning::MakeEnvelope => {
                let (ordinates, family, operation) = if meaning == SqlMeaning::MakePoint {
                    (2, Family::Point, Operation::MakePoint)
                } else {
                    (4, Family::Polygon, Operation::MakeEnvelope)
                };
                if call.args.len() > ordinates
                    && meaning == SqlMeaning::MakePoint
                    && name != "st_point"
                {
                    return Err(fail(
                        "only the planar XY ST_MakePoint(x, y) overload is admitted",
                    ));
                }
                let mut arguments = Vec::with_capacity(ordinates);
                for argument in &call.args[..ordinates] {
                    let value =
                        self.expr(argument, scope, Some(DataType::Float64), post, depth + 1)?;
                    arguments.push(self.coerce_float64(value, loc)?);
                }
                let nullable = arguments.iter().any(|argument| argument.ty.nullable);
                let ty = ValueType::geometry([family], nullable);
                (self.call(operation.id(), arguments, ty, loc)?, ordinates)
            }
            SqlMeaning::SetSrid | SqlMeaning::Transform => {
                let geometry = self.expr(
                    &call.args[0],
                    scope,
                    Some(generic_geometry().data),
                    post,
                    depth + 1,
                )?;
                if !matches!(geometry.ty.data, DataType::Geometry(_)) {
                    return Err(D::new(
                        Code::TypeMismatch,
                        loc,
                        &name,
                        "a Geometry operand is required",
                    ));
                }
                (geometry, 1)
            }
            _ => return Err(fail("not a geometry constructor")),
        };
        let Some(argument) = call.args.get(srid_index) else {
            return Ok(value);
        };
        if meaning == SqlMeaning::Transform {
            let text = |argument: &pg::Node| {
                matches!(self.peek(argument, scope), Some(DataType::Text { .. }))
                    || matches!(argument.node.as_ref(), Some(N::AConst(c))
                        if c.isnull || matches!(c.val, Some(pg::a_const::Val::Sval(_))))
            };
            if call.args.len() == 3 {
                let third = &call.args[2];
                let valid_third = text(third) || self.peek(third, scope) == Some(DataType::Int32);
                let second = self.expr(
                    argument,
                    scope,
                    Some(ValueType::text(false).data),
                    post,
                    depth + 1,
                )?;
                let valid = matches!(second.ty.data, DataType::Text { .. }) && valid_third;
                return Err(D::new(
                    if valid {
                        Code::UnadmittedFunction
                    } else {
                        Code::TypeMismatch
                    },
                    loc,
                    &name,
                    "text projection overloads are not admitted",
                ));
            }
            if literal_srid(argument).is_none() && text(argument) {
                return Err(D::new(
                    Code::UnadmittedFunction,
                    loc,
                    &name,
                    "text projection overloads are not admitted",
                ));
            }
        }
        let srid = match literal_srid(argument) {
            Some(None) => self.literal(Literal::Null, ValueType::int32(true), loc)?,
            Some(Some(label))
                if matches!(meaning, SqlMeaning::SetSrid | SqlMeaning::Transform) || label == 0 =>
            {
                self.literal(Literal::Int32(label), ValueType::int32(false), loc)?
            }
            Some(Some(_)) => {
                return Err(fail(
                    "only SRID 0 is admitted for literal geometry constructors",
                ))
            }
            None => {
                // The SRID parameter is int4 in every overload but
                // ST_Transform's text ones, so constant text is int4 input.
                if let (false, Some(N::AConst(c))) =
                    (meaning == SqlMeaning::Transform, argument.node.as_ref())
                {
                    if let Some(pg::a_const::Val::Sval(text)) = &c.val {
                        integer_literal(&text.sval, 32, c.location)?;
                    }
                }
                if matches!(meaning, SqlMeaning::SetSrid | SqlMeaning::Transform) {
                    if matches!(node(argument)?, N::AConst(c) if matches!(&c.val,
                        Some(pg::a_const::Val::Fval(v)) if literals::integer_input(&v.fval, 64).is_ok()))
                    {
                        return Err(D::new(
                            Code::TypeMismatch,
                            loc,
                            &name,
                            "an int4 SRID is required",
                        ));
                    }
                    let label =
                        self.expr(argument, scope, Some(DataType::Int32), post, depth + 1)?;
                    if label.ty.data != DataType::Int32 {
                        return Err(D::new(
                            Code::TypeMismatch,
                            loc,
                            &name,
                            "an int4 SRID is required",
                        ));
                    }
                }
                return Err(fail("the SRID argument must be an integer literal"));
            }
        };
        let operation = if meaning == SqlMeaning::Transform {
            Operation::Transform
        } else {
            Operation::SetSrid
        };
        if !matches!(meaning, SqlMeaning::SetSrid | SqlMeaning::Transform) {
            let ty = self.literal_srid_type(operation, &value, &srid, &name, loc)?;
            return if literal_srid(argument) == Some(None) {
                self.literal(Literal::Null, ty, loc)
            } else {
                Ok(value)
            };
        }
        self.literal_srid_call(operation, value, srid, &name, loc)
    }

    /// The canonical `SetSrid` or `Transform` call of `geometry` with the
    /// literal Int32 or NULL label `srid`. A geometry without an explicit CRS
    /// property is MissingDeclaration; another operand is TypeMismatch.
    pub(super) fn literal_srid_call(
        &mut self,
        operation: Operation,
        geometry: Scalar,
        srid: Scalar,
        function: &str,
        loc: i32,
    ) -> Result<Scalar> {
        let ty = self.literal_srid_type(operation, &geometry, &srid, function, loc)?;
        self.call(operation.id(), vec![geometry, srid], ty, loc)
    }

    fn literal_srid_type(
        &self,
        operation: Operation,
        geometry: &Scalar,
        srid: &Scalar,
        function: &str,
        loc: i32,
    ) -> Result<ValueType> {
        let ExprKind::Literal { value: label, .. } = &self.expressions[srid.id.0 as usize].kind
        else {
            unreachable!("literal SRID")
        };
        let signature = if operation == Operation::Transform {
            cugeo_geometry_plan::functions::transform_signature
        } else {
            cugeo_geometry_plan::functions::set_srid_signature
        };
        signature(&[&geometry.ty, &srid.ty], label)
            .map(|(_, ty)| ty)
            .map_err(|code| {
                D::new(
                    if code == DiagnosticCode::MissingDeclaration {
                        Code::MissingDeclaration
                    } else {
                        Code::TypeMismatch
                    },
                    loc,
                    function,
                    "canonical literal SRID signature",
                )
            })
    }
    /// A numeric SQL constant (`text` is its signed spelling): exact numeric
    /// in a Decimal or numeric context, float8 in a float8 context unless it
    /// is an integer, int4/int8 when it is an integer, and numeric otherwise,
    /// as PostgreSQL types numeric constants.
    pub(super) fn numeric_constant(
        &mut self,
        text: &str,
        expected: Option<DataType>,
        loc: i32,
    ) -> Result<Scalar> {
        match (expected, text.parse::<i64>()) {
            (Some(DataType::Decimal { .. } | DataType::Numeric), _) => {
                self.decimal_literal(text, loc)
            }
            (Some(DataType::Float64), Err(_)) => self.float_literal(text, loc, false),
            (_, Ok(value)) => match i32::try_from(value) {
                Ok(value) => self.literal(Literal::Int32(value), ValueType::int32(false), loc),
                Err(_) => self.literal(Literal::Int64(value), ValueType::int64(false), loc),
            },
            (_, Err(_)) => self.decimal_literal(text, loc),
        }
    }
    pub(in crate::frontend) fn decimal_literal(&mut self, text: &str, loc: i32) -> Result<Scalar> {
        use cugeo_geometry_plan::arithmetic::{reify_exact_decimal, TypedLiteral};
        let constant = literals::decimal_constant(text).map_err(|error| {
            match (literals::numeric_verdict(text), error) {
                (InputVerdict::Invalid, _) => invalid_text(loc, "numeric literal", "numeric", text),
                (InputVerdict::OutOfRange, _) => {
                    out_of_range_text(loc, "numeric literal", "numeric", text)
                }
                (InputVerdict::Accepted, literals::DecimalInputError::Lexical(detail)) => {
                    D::new(Code::Unsupported, loc, "numeric literal", detail)
                }
                (InputVerdict::Accepted, literals::DecimalInputError::Construction(cause)) => {
                    D::decimal(cause, loc)
                }
            }
        })?;
        let exact = TypedLiteral {
            value: Literal::Decimal(constant.unscaled.clone()),
            value_type: ValueType::decimal(constant.precision, constant.scale, false),
        };
        let recipe = reify_exact_decimal(&constant).map_err(|error| D::decimal(error, loc))?;
        let mut result = self.emit_operand_recipe(None, recipe, loc)?;
        result.exact = Some(exact);
        Ok(result)
    }

    pub(in crate::frontend) fn emit_operand_recipe(
        &mut self,
        source: Option<Scalar>,
        recipe: cugeo_geometry_plan::arithmetic::OperandRecipe,
        loc: i32,
    ) -> Result<Scalar> {
        use cugeo_geometry_plan::arithmetic::OperandRecipe;
        match recipe {
            OperandRecipe::Identity => Ok(source.expect("identity has a source")),
            OperandRecipe::Replace(literal) => self.literal(literal.value, literal.value_type, loc),
            OperandRecipe::Call {
                operation,
                argument,
                result_type,
                exact,
            } => {
                let argument = match argument {
                    Some(literal) => self.literal(literal.value, literal.value_type, loc)?,
                    None => source.expect("conversion has a source"),
                };
                let mut result = self.call(operation.id(), vec![argument], result_type, loc)?;
                result.exact = exact;
                Ok(result)
            }
        }
    }

    pub(in crate::frontend) fn coerce_float64(
        &mut self,
        value: Scalar,
        loc: i32,
    ) -> Result<Scalar> {
        if value.ty.data == DataType::Float64 {
            return Ok(value);
        }
        if self.is_null_literal(&value) {
            return self.null_of(DataType::Float64, loc);
        }
        if !integers(&value.ty.data)
            && !matches!(value.ty.data, DataType::Numeric | DataType::Decimal { .. })
        {
            return Err(D::new(
                Code::TypeMismatch,
                loc,
                "float8 conversion",
                "float8, integer, Numeric, or Decimal value required",
            ));
        }
        if let Some(exact) = &value.exact {
            let literal = cugeo_geometry_plan::arithmetic::literal_to_float64(
                &exact.value,
                &exact.value_type,
            )
            .map_err(|error| coercion_diagnostic(error, "float8 conversion", loc))?;
            return self.literal(literal.value, literal.value_type, loc);
        }
        let ty = ValueType::float64(value.ty.nullable);
        self.call("core:to_float64", vec![value], ty, loc)
    }

    pub(in crate::frontend) fn float_literal(
        &mut self,
        text: &str,
        loc: i32,
        unknown_string: bool,
    ) -> Result<Scalar> {
        let value =
            float8_input(text, unknown_string).map_err(|error| error.diagnostic(text, loc))?;
        self.literal(
            Literal::Float64(value.to_bits()),
            ValueType::float64(false),
            loc,
        )
    }
}

/// Normalize the two admitted SQL collection spellings to one grouped
/// geometry argument. The canonical plan intentionally does not grow an array
/// scalar domain solely to carry `ARRAY_AGG` into `ST_Collect`.
pub(super) fn collect_geometry_argument<'a>(
    builder: &Builder<'_>,
    call: &'a pg::FuncCall,
) -> Result<&'a pg::Node> {
    let argument = call.args.first().ok_or_else(|| {
        D::new(
            Code::TypeMismatch,
            call.location,
            "st_collect",
            "one Geometry or ARRAY_AGG(Geometry) argument required",
        )
    })?;
    let N::FuncCall(inner) = node(argument)? else {
        return Ok(argument);
    };
    if builder.function(inner)? != SqlMeaning::ArrayAgg {
        return Ok(argument);
    }
    inner.args.first().ok_or_else(|| {
        D::new(
            Code::TypeMismatch,
            inner.location,
            "array_agg",
            "one Geometry argument required",
        )
    })
}

/// Why text has no admitted float8 value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::frontend) enum Float8InputError {
    /// An unknown-typed string `float8in` rejects as invalid syntax (22P02).
    Syntax,
    /// An unknown-typed string `float8in` rejects as out of range (22003).
    Range,
    /// Input outside the admitted literal subset, as `(subject, detail)`.
    Unadmitted(&'static str, &'static str),
}

impl Float8InputError {
    /// The refusal of `text` at `loc`.
    pub(in crate::frontend) fn diagnostic(self, text: &str, loc: i32) -> D {
        match self {
            Self::Syntax => invalid_text(loc, "float8 literal", "double precision", text),
            Self::Range => out_of_range_text(loc, "float8 literal", "double precision", text),
            Self::Unadmitted(subject, detail) => D::new(Code::Unsupported, loc, subject, detail),
        }
    }
}

/// PostgreSQL float8 input for a decimal numeric constant or an unknown-typed
/// string, within the admitted literal subset.
pub(in crate::frontend) fn float8_input(
    text: &str,
    unknown_string: bool,
) -> std::result::Result<f64, Float8InputError> {
    use Float8InputError::Unadmitted;
    let trimmed = sql_trim(text);
    // Decimal constants are PostgreSQL numeric before conversion. Bound
    // their lexical scale so extreme zero exponents cannot bypass numeric's
    // own range checks simply because Rust's float parser returns zero.
    if !unknown_string {
        let mantissa = trimmed.split(['e', 'E']).next().unwrap_or("");
        if mantissa.bytes().filter(u8::is_ascii_digit).count() > 1000 {
            return Err(Unadmitted(
                "numeric literal",
                "decimal mantissa outside admitted conversion range",
            ));
        }
        if let Some((_, exponent)) = trimmed.split_once(['e', 'E']) {
            if !exponent
                .parse::<i32>()
                .is_ok_and(|e| (-1000..=1000).contains(&e))
            {
                return Err(Unadmitted(
                    "numeric literal",
                    "decimal exponent outside admitted conversion range",
                ));
            }
        }
    }
    if unknown_string {
        match literals::float8_verdict(trimmed) {
            InputVerdict::Invalid => return Err(Float8InputError::Syntax),
            InputVerdict::OutOfRange => return Err(Float8InputError::Range),
            InputVerdict::Accepted => {}
        }
    }
    let lower = trimmed.to_ascii_lowercase();
    let special = matches!(
        lower.as_str(),
        "nan" | "+nan" | "-nan" | "infinity" | "+infinity" | "-infinity" | "inf" | "+inf" | "-inf"
    );
    let value = trimmed.parse::<f64>().map_err(|_| {
        Unadmitted(
            "float8 literal",
            "double precision input outside the admitted literal subset",
        )
    })?;
    let nonzero = trimmed
        .split(['e', 'E'])
        .next()
        .unwrap_or("")
        .bytes()
        .any(|b| matches!(b, b'1'..=b'9'));
    if (special && !unknown_string)
        || (!special && (!value.is_finite() || (value == 0.0 && nonzero)))
    {
        return Err(Unadmitted(
            "float8 literal",
            "double precision overflow/underflow outside admitted literal subset",
        ));
    }
    // A decimal SQL numeric literal has no signed zero; an unknown string
    // converted by float8in does. Preserve that observable distinction.
    Ok(if !unknown_string && value == 0.0 {
        0.0
    } else {
        value
    })
}

pub(super) fn is_geometry_constructor(meaning: SqlMeaning) -> bool {
    matches!(
        meaning,
        SqlMeaning::GeomFromText
            | SqlMeaning::MakeEnvelope
            | SqlMeaning::MakePoint
            | SqlMeaning::SetSrid
            | SqlMeaning::Transform
    )
}

/// An integer SRID literal; `Some(None)` is NULL and `None` is not a literal.
pub(super) fn literal_srid(argument: &pg::Node) -> Option<Option<i32>> {
    let N::AConst(constant) = argument.node.as_ref()? else {
        return None;
    };
    if constant.isnull {
        return Some(None);
    }
    match &constant.val {
        Some(pg::a_const::Val::Ival(value)) => Some(Some(value.ival)),
        Some(pg::a_const::Val::Fval(value)) => literals::integer_input(&value.fval, 32)
            .ok()
            .map(|value| Some(value as i32)),
        _ => None,
    }
}

/// A decimal constant whose exact value lies in the Decimal(15,5) domain:
/// at most ten integer digits and five fractional digits, no exponent.
pub(super) fn decimal_15_5_literal(text: &str) -> bool {
    let digits = text.strip_prefix('-').unwrap_or(text);
    let (integer, fraction) = digits.split_once('.').unwrap_or((digits, ""));
    !(integer.is_empty() && fraction.is_empty())
        && integer
            .bytes()
            .chain(fraction.bytes())
            .all(|b| b.is_ascii_digit())
        && integer.trim_start_matches('0').len() <= 10
        && fraction.trim_end_matches('0').len() <= 5
}

/// The string of a string-literal argument.
pub(super) fn wkt_string_literal(argument: &pg::Node) -> Option<String> {
    match argument.node.as_ref()? {
        N::AConst(constant) if !constant.isnull => match &constant.val {
            Some(pg::a_const::Val::Sval(value)) => Some(value.sval.clone()),
            _ => None,
        },
        _ => None,
    }
}

/// PostgreSQL's date_trunc unit resolution (`DecodeUnits` over `deltatktbl`,
/// src/backend/utils/adt/datetime.c): ASCII-lowercase the text, then match
/// its first ten bytes (`TOKMAXLEN`) exactly against the table, so the
/// ten-byte entries `microsecon` and `millisecon` also accept any longer
/// text they prefix. Returns the canonical `core:date_trunc` unit name.
/// The time-zone units are rejected, as PostgreSQL rejects them for
/// timestamp.
pub(crate) fn postgres_date_trunc_unit(spelling: &str) -> Option<&'static str> {
    let lowered = spelling.to_ascii_lowercase();
    let token = &lowered.as_bytes()[..lowered.len().min(10)];
    Some(match token {
        b"microsecon" | b"us" | b"usec" | b"usecond" | b"useconds" | b"usecs" => "microseconds",
        b"millisecon" | b"ms" | b"msec" | b"msecond" | b"mseconds" | b"msecs" => "milliseconds",
        b"s" | b"sec" | b"second" | b"seconds" | b"secs" => "second",
        b"m" | b"min" | b"mins" | b"minute" | b"minutes" => "minute",
        b"h" | b"hour" | b"hours" | b"hr" | b"hrs" => "hour",
        b"d" | b"day" | b"days" => "day",
        b"w" | b"week" | b"weeks" => "week",
        b"mon" | b"mons" | b"month" | b"months" => "month",
        b"qtr" | b"quarter" => "quarter",
        b"y" | b"year" | b"years" | b"yr" | b"yrs" => "year",
        b"dec" | b"decade" | b"decades" | b"decs" => "decade",
        b"c" | b"cent" | b"centuries" | b"century" => "century",
        b"mil" | b"millennia" | b"millennium" | b"mils" => "millennium",
        _ => return None,
    })
}
