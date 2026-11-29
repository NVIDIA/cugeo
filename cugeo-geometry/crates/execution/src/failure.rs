// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! SQL-free deciding causes, frontend export failures and their classification.
use crate::engine::EngineError;
use cugeo_geometry_plan::arithmetic::{DecimalConstructionError, OperandCoercionError};
use cugeo_geometry_plan::{diagnostic::Node, Diagnostic, DiagnosticSubject, Source};
use serde::Serialize;
use serde_json::{json, Value};
use std::fmt;
#[cfg(feature = "cudf-request")]
mod frontend_export;
#[cfg(feature = "cudf-request")]
pub use frontend_export::FrontendExportFailure;
mod refusal_classes;
use refusal_classes::*;
pub(crate) use refusal_classes::{binder_outcome, builder_outcome};

/// The class of a refusal, named by the layer that refused. A failure that
/// is not a refusal (invalid SQL, an I/O error, a broken contract) has no
/// class.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RefusalClass {
    /// The query's meaning is outside what cuGeo supports: an SQL construct
    /// the frontend refuses as unsupported.
    UnsupportedMeaning,
    /// The meaning is supported but no implementation can run it here: a
    /// Select or lowering refusal, an input or route the runtime has no
    /// native execution for, a local file format or reader option no reader
    /// supports, a GeoParquet write source crs the writer does not carry, an
    /// SQL type the frontend does not admit, or a native status
    /// of this class in
    /// `backends/cudf/contracts/status-classes.toml` (such as
    /// `CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE`).
    MissingCapability,
    /// A configured limit, the device's memory or host memory was
    /// exhausted: an SQL or physical planning limit, or a native status of
    /// this class in
    /// `backends/cudf/contracts/status-classes.toml`.
    ResourceLimit,
}

impl fmt::Display for RefusalClass {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// A common error has no refusal class; this does not prove invalid SQL.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    Error,
    Refusal(RefusalClass),
}
impl Outcome {
    pub const fn refusal_class(self) -> Option<RefusalClass> {
        match self {
            Self::Error => None,
            Self::Refusal(class) => Some(class),
        }
    }
}

/// The complete deciding diagnostic or construction error, without frontend identities.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Cause {
    Binder(Diagnostic),
    Builder(EngineError),
    Decimal(DecimalConstructionError),
    Coercion(OperandCoercionError),
}
impl From<Diagnostic> for Cause {
    fn from(diagnostic: Diagnostic) -> Self {
        Self::Binder(diagnostic)
    }
}
impl From<EngineError> for Cause {
    fn from(error: EngineError) -> Self {
        Self::Builder(error)
    }
}
impl From<DecimalConstructionError> for Cause {
    fn from(error: DecimalConstructionError) -> Self {
        Self::Decimal(error)
    }
}
impl From<OperandCoercionError> for Cause {
    fn from(error: OperandCoercionError) -> Self {
        Self::Coercion(error)
    }
}
impl Cause {
    pub const fn origin(&self) -> &'static str {
        match self {
            Self::Binder(_) => "binder",
            Self::Builder(_) => "builder",
            Self::Decimal(_) => "decimal",
            Self::Coercion(_) => "coercion",
        }
    }
    pub const fn outcome(&self) -> Outcome {
        match self {
            Self::Binder(d) => binder_outcome(d.code),
            Self::Builder(e) => builder_outcome(e),
            Self::Decimal(e) => decimal_outcome(*e),
            Self::Coercion(e) => coercion_outcome(e.code),
        }
    }
    pub const fn code(&self) -> &'static str {
        match self {
            Self::Binder(d) => binder_code(d.code),
            Self::Builder(e) => builder_code(e),
            Self::Decimal(e) => decimal_code(*e),
            Self::Coercion(e) => coercion_code(e.code),
        }
    }
    /// Exact code-owned SQLSTATE, without inferring one from an unclassed error.
    pub const fn sqlstate(&self) -> Option<&'static str> {
        match self {
            Self::Binder(d) => binder_sqlstate(d.code),
            Self::Builder(e) => builder_sqlstate(e),
            Self::Decimal(e) => decimal_sqlstate(*e),
            Self::Coercion(e) => coercion_sqlstate(e.code),
        }
    }
}

/// Additive failure transport fields; every absent component serializes as null.
#[derive(Default, Serialize)]
pub struct DecidingFields {
    pub deciding_origin: Option<&'static str>,
    pub deciding_code: Option<&'static str>,
    pub deciding_subject: Option<Value>,
    pub deciding_source: Option<Source>,
    pub deciding_payload: Option<Value>,
}
impl DecidingFields {
    pub fn of(cause: Option<&Cause>) -> Self {
        let Some(cause) = cause else {
            return Self::default();
        };
        let (subject, source, payload) = match cause {
            Cause::Decimal(_) => (None, None, json!({})),
            Cause::Coercion(e) => (
                None,
                None,
                json!({"mode": e.mode, "reason": e.reason, "index": e.index, "types": e.types, "construction": e.construction}),
            ),
            Cause::Binder(d) => (
                Some(subject(&d.subject)),
                d.source.clone(),
                json!({"detail": d.detail}),
            ),
            Cause::Builder(e) => (
                None,
                None,
                match e {
                    EngineError::MissingInput(input) | EngineError::AmbiguousInput(input) => {
                        json!({"input": input})
                    }
                    EngineError::LimitExceeded(limit) => json!({"limit": limit}),
                    EngineError::ForeignHandle
                    | EngineError::MissingField
                    | EngineError::AmbiguousField
                    | EngineError::NotRead => json!({}),
                },
            ),
        };
        Self {
            deciding_origin: Some(cause.origin()),
            deciding_code: Some(cause.code()),
            deciding_subject: subject,
            deciding_source: source,
            deciding_payload: Some(payload),
        }
    }
}
fn subject(subject: &DiagnosticSubject) -> Value {
    match subject {
        DiagnosticSubject::Node(node) => json!({"Node": match node {
            Node::Root => json!("Root"),
            Node::Relation(id) => json!({"Relation": id}),
            Node::Expression(id) => json!({"Expression": id}),
        }}),
        DiagnosticSubject::Relation(id) => json!({"Relation": id}),
        DiagnosticSubject::Expression(id) => json!({"Expression": id}),
        DiagnosticSubject::Field(id) => json!({"Field": id}),
        DiagnosticSubject::Occurrence(id) => json!({"Occurrence": id}),
        DiagnosticSubject::Text(text) => json!({"Text": text}),
    }
}
