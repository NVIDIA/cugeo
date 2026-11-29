// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::dto::{ExprId, FieldId, OccurrenceId, RelationId, Source};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, fmt};

/// Stable machine-facing codes. Messages and rendered explain text are not codes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum DiagnosticCode {
    InvalidWire,
    UnsupportedVersion,
    LimitExceeded,
    /// Constant evaluation computes a numeric value outside its type's range
    /// (SQLSTATE 22003).
    NumericValueOutOfRange,
    /// Constant evaluation divides by zero (SQLSTATE 22012).
    DivisionByZero,
    InvalidBufferStyle,
    InvalidMakeValidParameters,
    NonFiniteDistance,
    DuplicateId,
    DanglingReference,
    Cycle,
    InvalidScope,
    TypeMismatch,
    UnsupportedOperation,
    UnsupportedProfile,
    /// The plan's semantic profile does not admit the operation: the meaning
    /// is outside the profile's reference.
    OperationOutsideProfile,
    UnsupportedSemanticProperty,
    UnsupportedConstruct,
    UnsupportedPairingPolicy,
    InvalidProperty,
    InvalidResult,
    InvalidAggregate,
    MissingDeclaration,
    CachedPlanMismatch,
    DiagnosticsTruncated,
}

impl fmt::Display for DiagnosticCode {
    /// The variant name, as `Debug` and the serialized form spell it.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self, f)
    }
}

/// A node of the normalized graph that a diagnostic names.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Node {
    Root,
    Relation(RelationId),
    Expression(ExprId),
}
impl fmt::Display for Node {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Root => f.write_str("root"),
            Self::Relation(id) => write!(f, "relation:{id}"),
            Self::Expression(id) => write!(f, "expression:{id}"),
        }
    }
}

/// What a diagnostic is about. `Display` is the rendered subject: a graph
/// node as `relation:<id>`, `expression:<id>` or `root`, an id as its bare
/// number, and text as itself.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DiagnosticSubject {
    /// A node of the normalized graph.
    Node(Node),
    /// A relation, by its binding id.
    Relation(RelationId),
    /// An expression, by its binding id.
    Expression(ExprId),
    /// A field, by its binding id.
    Field(FieldId),
    /// An occurrence, by its binding id.
    Occurrence(OccurrenceId),
    /// Any other subject: a declaration, input, parameter or rule name.
    Text(String),
}
impl fmt::Display for DiagnosticSubject {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Node(node) => node.fmt(f),
            Self::Relation(id) => id.fmt(f),
            Self::Expression(id) => id.fmt(f),
            Self::Field(id) => id.fmt(f),
            Self::Occurrence(id) => id.fmt(f),
            Self::Text(text) => f.write_str(text),
        }
    }
}
impl From<Node> for DiagnosticSubject {
    fn from(node: Node) -> Self {
        Self::Node(node)
    }
}
impl From<RelationId> for DiagnosticSubject {
    fn from(id: RelationId) -> Self {
        Self::Relation(id)
    }
}
impl From<ExprId> for DiagnosticSubject {
    fn from(id: ExprId) -> Self {
        Self::Expression(id)
    }
}
impl From<FieldId> for DiagnosticSubject {
    fn from(id: FieldId) -> Self {
        Self::Field(id)
    }
}
impl From<OccurrenceId> for DiagnosticSubject {
    fn from(id: OccurrenceId) -> Self {
        Self::Occurrence(id)
    }
}
impl From<&str> for DiagnosticSubject {
    fn from(text: &str) -> Self {
        Self::Text(text.into())
    }
}
impl From<String> for DiagnosticSubject {
    fn from(text: String) -> Self {
        Self::Text(text)
    }
}
impl From<&String> for DiagnosticSubject {
    fn from(text: &String) -> Self {
        Self::Text(text.clone())
    }
}

/// A refusal of binding or restoring. Serializes as
/// `{code, subject, source, arguments: {detail}}` with the subject rendered;
/// there is no deserializer.
#[derive(Clone, PartialEq, Eq)]
pub struct Diagnostic {
    pub code: DiagnosticCode,
    pub subject: DiagnosticSubject,
    pub source: Option<Source>,
    pub detail: String,
}

impl Diagnostic {
    pub(crate) fn new(
        code: DiagnosticCode,
        subject: impl Into<DiagnosticSubject>,
        detail: impl ToString,
    ) -> Self {
        Self {
            code,
            subject: subject.into(),
            source: None,
            detail: detail.to_string(),
        }
    }
    pub(crate) fn at(mut self, source: &Option<Source>) -> Self {
        if self.source.is_none() {
            self.source = source.clone();
        }
        self
    }
    fn arguments(&self) -> BTreeMap<&'static str, &str> {
        BTreeMap::from([("detail", self.detail.as_str())])
    }
}

impl fmt::Debug for Diagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Diagnostic")
            .field("code", &self.code)
            .field("subject", &self.subject.to_string())
            .field("source", &self.source)
            .field("arguments", &self.arguments())
            .finish()
    }
}

impl Serialize for Diagnostic {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let mut out = serializer.serialize_struct("Diagnostic", 4)?;
        out.serialize_field("code", &self.code)?;
        out.serialize_field("subject", &self.subject.to_string())?;
        out.serialize_field("source", &self.source)?;
        out.serialize_field("arguments", &self.arguments())?;
        out.end()
    }
}
