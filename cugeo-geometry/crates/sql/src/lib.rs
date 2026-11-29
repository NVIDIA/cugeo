// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![warn(clippy::missing_errors_doc)]

//! PostgreSQL 17 SQL translation into cugeo-geometry-plan, using declarations only.
#![forbid(unsafe_code)]
#![doc = include_str!("../README.md")]

mod binder_codes;
mod catalog;
mod frontend;
mod limits;
#[cfg(feature = "reference")]
pub mod reference;
mod reference_catalog;
mod support;

pub use catalog::*;
#[cfg(test)]
use cugeo_geometry_plan::DiagnosticCode;
use cugeo_geometry_plan::{DiagnosticSubject, Location};
pub use frontend::{compile, CompileOutcome, CompileTimings, CompiledSql, SqlResultColumn};
pub use limits::SqlLimits;
use serde::{Deserialize, Serialize};
pub use support::support_matrix;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SqlCode {
    Syntax,
    Unsupported,
    /// Valid PostgreSQL over a value type the dialect cannot represent yet:
    /// a built-in type without an admitted value contract, an operator on an
    /// opaque source column whose operators the frontend cannot resolve, or a
    /// CASE, COALESCE or NULLIF selecting values of a type it cannot select.
    UnadmittedType,
    /// Valid PostgreSQL whose meaning the dialect knows in a form no cuGeo
    /// implementation executes: ST_MakeValid with a parameter string or
    /// over a declared non-XY operand.
    UnadmittedForm,
    MissingDeclaration,
    InvalidName,
    AmbiguousName,
    TypeMismatch,
    InvalidAggregate,
    Namespace,
    LimitExceeded,
    /// A constant whose numeric value is outside its type's range, such as
    /// arithmetic overflow or underflow (SQLSTATE 22003).
    NumericValueOutOfRange,
    /// A constant division by zero (SQLSTATE 22012).
    DivisionByZero,
    /// A date/time literal whose value or field is outside PostgreSQL's range
    /// (SQLSTATE 22008).
    DatetimeValueOutOfRange,
    /// A date/time literal whose time zone displacement is outside
    /// PostgreSQL's range (SQLSTATE 22009).
    InvalidTimeZoneDisplacementValue,
    /// Constant text that its type's input function rejects as invalid
    /// syntax: integer, float8, numeric or Boolean input PostgreSQL rejects
    /// with 22P02 (invalid_text_representation).
    InvalidTextRepresentation,
    InvalidBufferStyle,
    InvalidMakeValidParameters,
    NonFiniteDistance,
    Binder,
    /// A function, aggregate or operator the pinned reference defines for
    /// the argument types, which the dialect does not admit: a missing
    /// capability.
    UnadmittedFunction,
    /// No unique overload of a function or operator is the best match for the
    /// argument types, as PostgreSQL decides it.
    AmbiguousFunction,
    /// No overload of a function or operator accepts the argument types
    /// through PostgreSQL's implicit casts.
    UndefinedFunction,
}

impl SqlCode {
    /// The SQLSTATE, in PostgreSQL's code space, that every diagnostic of
    /// this code raises, or `None` where diagnostics of one code span
    /// SQLSTATEs (for example `TypeMismatch`, which covers 42883 and 42804).
    pub const fn sqlstate(self) -> Option<&'static str> {
        match self {
            Self::NumericValueOutOfRange => Some("22003"),
            Self::InvalidTextRepresentation => Some("22P02"),
            Self::DivisionByZero => Some("22012"),
            Self::DatetimeValueOutOfRange => Some("22008"),
            Self::InvalidTimeZoneDisplacementValue => Some("22009"),
            Self::InvalidBufferStyle
            | Self::InvalidMakeValidParameters
            | Self::NonFiniteDistance => Some("XX000"),
            Self::AmbiguousFunction => Some("42725"),
            Self::UndefinedFunction => Some("42883"),
            Self::Syntax
            | Self::Unsupported
            | Self::UnadmittedType
            | Self::UnadmittedForm
            | Self::MissingDeclaration
            | Self::InvalidName
            | Self::AmbiguousName
            | Self::TypeMismatch
            | Self::InvalidAggregate
            | Self::Namespace
            | Self::LimitExceeded
            | Self::Binder
            | Self::UnadmittedFunction => None,
        }
    }
}
/// What a diagnostic is about. `Display` is the rendered subject.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SqlSubject {
    /// A column reference `a` or `q.a`, by its identifier components. A quoted
    /// identifier that contains a dot is one component.
    Name(Vec<String>),
    /// The star `q.*`, by its non-empty qualifier components; empty for `*`.
    Star(Vec<String>),
    /// A type name, by its identifier components.
    TypeName(Vec<String>),
    /// A function or operator name, by its identifier components; rendered as
    /// the last component alone.
    Symbol(Vec<String>),
    /// What the binder named, as a relation, expression, field, occurrence,
    /// graph node or text.
    Binder(DiagnosticSubject),
    /// Any other subject: a clause, function, relation or rule name.
    Text(String),
}
impl std::fmt::Display for SqlSubject {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Name(parts) | Self::TypeName(parts) => f.write_str(&parts.join(".")),
            Self::Symbol(parts) => f.write_str(parts.last().map_or("", String::as_str)),
            Self::Star(_) => f.write_str("star"),
            Self::Binder(subject) => subject.fmt(f),
            Self::Text(text) => f.write_str(text),
        }
    }
}

/// A refusal of one SQL statement.
///
/// Serializes as `{code, offset, subject, detail}` with the subject and
/// [`SqlDiagnostic::rendered_detail`] as strings; there is no deserializer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SqlDiagnostic {
    pub code: SqlCode,
    /// Byte offset into the statement, or `None` where the refusal has none.
    pub offset: Option<usize>,
    pub subject: SqlSubject,
    pub detail: String,
    /// The complete deciding binder diagnostic, including subject and source;
    /// `None` for a failure raised by the SQL frontend.
    pub binder: Option<Box<cugeo_geometry_plan::Diagnostic>>,
    /// Actual plan-owned finite construction error, separate from SQL presentation.
    pub decimal: Option<cugeo_geometry_plan::arithmetic::DecimalConstructionError>,
    /// Actual plan-owned operand policy error, with all positions/types and reasons.
    pub coercion: Option<Box<cugeo_geometry_plan::arithmetic::OperandCoercionError>>,
}
impl SqlDiagnostic {
    pub(crate) fn new(
        code: SqlCode,
        offset: i32,
        subject: impl ToString,
        detail: impl ToString,
    ) -> Self {
        Self::about(code, offset, SqlSubject::Text(subject.to_string()), detail)
    }
    fn about(code: SqlCode, offset: i32, subject: SqlSubject, detail: impl ToString) -> Self {
        Self {
            code,
            offset: usize::try_from(offset).ok(),
            subject,
            detail: detail.to_string(),
            binder: None,
            decimal: None,
            coercion: None,
        }
    }
    pub(crate) fn decimal(
        error: cugeo_geometry_plan::arithmetic::DecimalConstructionError,
        loc: i32,
    ) -> Self {
        Self {
            decimal: Some(error),
            ..Self::new(SqlCode::of_decimal(error), loc, "numeric literal", match error {
            cugeo_geometry_plan::arithmetic::DecimalConstructionError::MalformedParts => "invalid numeric input",
            cugeo_geometry_plan::arithmetic::DecimalConstructionError::PrecisionOrScaleOutOfBounds => "numeric constant exceeds 38 digits of precision",
            cugeo_geometry_plan::arithmetic::DecimalConstructionError::ResourceLimit => "numeric construction allocation exhausted",
        })
        }
    }
    /// A refusal of the column reference `parts`.
    pub(crate) fn name(
        code: SqlCode,
        offset: i32,
        parts: &[String],
        detail: impl ToString,
    ) -> Self {
        Self::about(code, offset, SqlSubject::Name(parts.to_vec()), detail)
    }
    /// A refusal of the type name `parts`.
    pub(crate) fn type_name(
        code: SqlCode,
        offset: i32,
        parts: &[String],
        detail: impl ToString,
    ) -> Self {
        Self::about(code, offset, SqlSubject::TypeName(parts.to_vec()), detail)
    }
    /// A refusal of the function or operator `parts`.
    pub(crate) fn symbol(
        code: SqlCode,
        offset: i32,
        parts: &[String],
        detail: impl ToString,
    ) -> Self {
        Self::about(code, offset, SqlSubject::Symbol(parts.to_vec()), detail)
    }
    /// A refusal of the star qualified by `qualifier`.
    pub(crate) fn star(
        code: SqlCode,
        offset: i32,
        qualifier: &[String],
        detail: impl ToString,
    ) -> Self {
        Self::about(code, offset, SqlSubject::Star(qualifier.to_vec()), detail)
    }
    /// The refusal `diagnostic` of the binder, raised at the byte offset of
    /// its source.
    pub(crate) fn from_binder(code: SqlCode, diagnostic: &cugeo_geometry_plan::Diagnostic) -> Self {
        let offset = match diagnostic.source.as_ref().map(|source| &source.location) {
            Some(Location::Byte(offset)) => *offset,
            _ => -1,
        };
        Self {
            binder: Some(Box::new(diagnostic.clone())),
            ..Self::about(
                code,
                offset,
                SqlSubject::Binder(diagnostic.subject.clone()),
                &diagnostic.detail,
            )
        }
    }
    /// `detail` prefixed by the binder code and `": "` where the binder raised
    /// the refusal; `detail` itself otherwise.
    pub fn rendered_detail(&self) -> std::borrow::Cow<'_, str> {
        match &self.binder {
            Some(diagnostic) => format!("{}: {}", diagnostic.code, self.detail).into(),
            None => (&self.detail).into(),
        }
    }
}
impl Serialize for SqlDiagnostic {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let mut out = serializer.serialize_struct("SqlDiagnostic", 4)?;
        out.serialize_field("code", &self.code)?;
        out.serialize_field("offset", &self.offset)?;
        out.serialize_field("subject", &self.subject.to_string())?;
        out.serialize_field("detail", &self.rendered_detail())?;
        out.end()
    }
}
pub(crate) type Result<T> = std::result::Result<T, SqlDiagnostic>;

#[cfg(test)]
mod tests {
    use super::*;
    use cugeo_geometry_plan::{Diagnostic, Source};

    fn at(location: Location) -> Diagnostic {
        Diagnostic {
            code: DiagnosticCode::InvalidScope,
            subject: DiagnosticSubject::Text("s".into()),
            source: Some(Source {
                adapter: "a".into(),
                location,
            }),
            detail: "d".into(),
        }
    }

    #[test]
    fn a_binder_refusal_takes_its_offset_from_a_byte_location_only() {
        for (location, offset) in [
            (Location::Byte(9), Some(9)),
            (Location::Byte(0), Some(0)),
            (Location::Byte(-1), None),
            (Location::Other("byte:9".into()), None),
        ] {
            let diagnostic = SqlDiagnostic::from_binder(SqlCode::Binder, &at(location.clone()));
            assert_eq!(diagnostic.offset, offset);
            assert_eq!(diagnostic.binder.as_deref(), Some(&at(location.clone())));
            assert_eq!(
                diagnostic.binder.as_ref().map(|d| d.code),
                Some(DiagnosticCode::InvalidScope)
            );
        }
        let mut sourceless = at(Location::Byte(3));
        sourceless.source = None;
        assert_eq!(
            SqlDiagnostic::from_binder(SqlCode::Binder, &sourceless).offset,
            None
        );
    }
}
