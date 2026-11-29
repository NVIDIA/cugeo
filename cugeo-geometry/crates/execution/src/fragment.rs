// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Typed spatial fragments for embeddings that own relational execution.
//!
//! An embedding declares typed input fields and asks for an inner point-region
//! join ([`compile_join`]) or a row-preserving scalar call
//! ([`compile_scalar`]). Compilation validates the declarations, binds them
//! with the shared binder ([`crate::engine::EngineBuilder`]) and decides
//! executability in Select
//! ([`crate::planning::physical::select::select_join_fragment`],
//! [`crate::planning::physical::select::select_scalar_fragment`]). It returns
//! the verified canonical plan with the recipe the embedding executes, or a
//! [`Refusal`] whose class [`classify`] derives from the refusing layer's code.
//!
//! Metadata-only: compilation reads no data and touches no device. Geometry
//! fields are WKB decoded as planar XY Geometry with SRID 0: under the planar geometry
//! profile a record with Z or M, or with an EWKB SRID, contradicts the
//! declaration; under the Presto profile Z and M are dropped and an EWKB SRID
//! is ignored, as Velox decodes WKB. A request names its semantic
//! [`Profile`]; the binder refuses an operation, or operand types, the profile
//! does not admit as [`RefusalClass::UnsupportedMeaning`].
mod join;
mod refusal_classes;
mod scalar;

pub use crate::planning::physical::select::{
    fragment_extent, Assurance, ExtentExceeded, FieldKind, FRAGMENT_EXTENT_LIMIT,
};
/// The semantic profile a fragment binds under.
pub use cugeo_geometry_plan::catalog::Profile;
pub use join::{
    compile_join, CompiledJoin, JoinFragmentRequest, JoinInput, JoinRecipe, Projection,
};
pub use scalar::{compile_scalar, CompiledScalar, Radius, ScalarFragmentRequest, ScalarRecipe};

use crate::engine::EngineError;
use crate::planning::physical::select::NotExecutable;
use cugeo_geometry_plan::{
    BindingOutcome, CanonicalPlan, DiagnosticCode, Family, Field, FieldId, InputSchema, Shape,
};
use std::collections::BTreeSet;
use std::fmt;

/// Why a fragment does not compile, decided by the code of the refusing layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RefusalClass {
    /// The request has no valid meaning: inconsistent declarations, a bad
    /// channel or a binder type error. Retrying the same request fails again.
    UnsupportedMeaning,
    /// The meaning is valid but the binder or the fragment runtime does not
    /// implement it; another execution path may.
    MissingCapability,
    /// A size limit is exceeded: a declared list over Select's fragment
    /// extent or a binder bound. A fixed extent fails again for the same
    /// declarations; only splitting the request can succeed.
    ResourceLimit,
}

/// The layer that refused a fragment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RefusalLayer {
    /// Request validation in this module.
    Request,
    /// The engine builder or the shared binder.
    Binder,
    /// Select's fragment-runtime decision, including its extents.
    Select,
}

/// A refused fragment. `subject` names the refusing field, operation or rule.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Refusal {
    pub class: RefusalClass,
    pub layer: RefusalLayer,
    pub subject: String,
    pub reason: String,
    pub cause: Option<Box<crate::failure::Cause>>,
    pub missing: Vec<cugeo_geometry_plan::MissingBinding>,
}

impl fmt::Display for Refusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{:?} ({:?}) {}: {}",
            self.class, self.layer, self.subject, self.reason
        )
    }
}

impl std::error::Error for Refusal {}

/// The code a refusing layer reports; [`classify`] maps it to its class.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Cause {
    /// The declarations or channels contradict each other.
    Request,
    /// A declared list exceeds the fragment extent.
    Extent,
    Engine(EngineError),
    Binder(DiagnosticCode),
    /// The binder bound the plan but left parameters unbound.
    UnboundParameters,
    Select,
}

/// The refusal class of a cause. Every code has its own arm, so a new code
/// does not compile until it is classified.
pub(crate) fn classify(cause: &Cause) -> RefusalClass {
    use RefusalClass::*;
    match cause {
        Cause::Request | Cause::UnboundParameters => UnsupportedMeaning,
        Cause::Extent => ResourceLimit,
        Cause::Engine(error) => embedding(crate::failure::builder_outcome(error)),
        Cause::Binder(code) => embedding(crate::failure::binder_outcome(*code)),
        Cause::Select => RefusalClass::SELECT_REFUSAL,
    }
}

fn embedding(outcome: crate::failure::Outcome) -> RefusalClass {
    use crate::failure::{Outcome, RefusalClass as Common};
    match outcome {
        Outcome::Error | Outcome::Refusal(Common::UnsupportedMeaning) => {
            RefusalClass::UnsupportedMeaning
        }
        Outcome::Refusal(Common::MissingCapability) => RefusalClass::MissingCapability,
        Outcome::Refusal(Common::ResourceLimit) => RefusalClass::ResourceLimit,
    }
}

/// Orders the existing embedding classes for fragment diagnostic selection:
/// an embedded Error outranks a limit, which outranks a capability gap.
fn rank(class: RefusalClass) -> u8 {
    match class {
        RefusalClass::UnsupportedMeaning => 2,
        RefusalClass::ResourceLimit => 1,
        RefusalClass::MissingCapability => 0,
    }
}

impl Refusal {
    fn new(cause: Cause, subject: impl Into<String>, reason: impl Into<String>) -> Self {
        let layer = match cause {
            Cause::Request => RefusalLayer::Request,
            Cause::Engine(_) | Cause::Binder(_) | Cause::UnboundParameters => RefusalLayer::Binder,
            Cause::Extent | Cause::Select => RefusalLayer::Select,
        };
        Self {
            class: classify(&cause),
            layer,
            subject: subject.into(),
            reason: reason.into(),
            cause: match cause {
                Cause::Engine(error) => Some(Box::new(error.into())),
                _ => None,
            },
            missing: vec![],
        }
    }

    fn request(subject: impl Into<String>, reason: impl Into<String>) -> Self {
        Self::new(Cause::Request, subject, reason)
    }
}

impl From<NotExecutable> for Refusal {
    fn from(refusal: NotExecutable) -> Self {
        Self::new(Cause::Select, refusal.subject, refusal.reason)
    }
}

impl From<ExtentExceeded> for Refusal {
    fn from(exceeded: ExtentExceeded) -> Self {
        let reason = exceeded.to_string();
        Self::new(Cause::Extent, exceeded.subject, reason)
    }
}

impl From<EngineError> for Refusal {
    fn from(error: EngineError) -> Self {
        let reason = error.to_string();
        Self::new(Cause::Engine(error), "engine builder", reason)
    }
}

/// One declared input column. Geometry has a nonempty `families` set;
/// ordinary fields have an empty set and `Missing` assurance.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FieldDeclaration {
    /// Stable within its input; unique among the input's declarations.
    pub id: u32,
    pub kind: FieldKind,
    pub nullable: bool,
    pub families: BTreeSet<Family>,
    pub assurance: Assurance,
}

/// Validate one input's declarations into a relation schema named `name`
/// over row domain `domain`.
fn input_schema(
    name: &str,
    domain: &str,
    fields: &[FieldDeclaration],
    active_geometry: Option<usize>,
) -> Result<InputSchema, Refusal> {
    fragment_extent(format!("{name} fields"), fields.len())?;
    let mut ids = BTreeSet::new();
    let mut declared = Vec::with_capacity(fields.len());
    for (channel, field) in fields.iter().enumerate() {
        let subject = || format!("{name} field {channel}");
        if !ids.insert(field.id) {
            return Err(Refusal::request(subject(), "duplicate stable field ID"));
        }
        let geometry = field.kind == FieldKind::Geometry;
        if !geometry && (!field.families.is_empty() || field.assurance != Assurance::Missing) {
            return Err(Refusal::request(
                subject(),
                "an ordinary field carries geometry facts",
            ));
        }
        if geometry && field.families.is_empty() {
            return Err(Refusal::request(
                subject(),
                "a geometry field declares no family",
            ));
        }
        declared.push(Field {
            id: FieldId(field.id),
            name: format!("f{}", field.id),
            value_type: field
                .kind
                .value_type(field.nullable, field.families.iter().copied()),
        });
    }
    Ok(InputSchema {
        name: name.into(),
        fields: declared,
        shape: Shape::Relation,
        row_domain: domain.into(),
        active_geometry: active_geometry.map(|channel| FieldId(fields[channel].id)),
        host: None,
    })
}

/// The bound plan, or the binder's refusal: the first diagnostic of the
/// highest-ranked class.
fn bound(outcome: BindingOutcome) -> Result<CanonicalPlan, Refusal> {
    match outcome {
        BindingOutcome::Bound { plan, .. } => Ok(plan),
        BindingOutcome::NeedsBindings {
            missing,
            diagnostics,
        } => {
            let mut refusal = Refusal::new(
                Cause::UnboundParameters,
                "binder",
                format!("{} parameters are unbound", missing.len()),
            );
            refusal.missing = missing;
            refusal.cause = diagnostics.into_iter().next().map(|d| Box::new(d.into()));
            Err(refusal)
        }
        BindingOutcome::Invalid { diagnostics } => {
            let Some(first) = diagnostics
                .iter()
                .rev()
                .max_by_key(|diagnostic| rank(classify(&Cause::Binder(diagnostic.code))))
            else {
                return Err(Refusal::new(
                    Cause::Binder(DiagnosticCode::InvalidWire),
                    "binder",
                    "invalid without a diagnostic",
                ));
            };
            let mut refusal = Refusal::new(
                Cause::Binder(first.code),
                first.subject.to_string(),
                format!("{}: {}", first.code, first.detail),
            );
            refusal.cause = Some(Box::new(first.clone().into()));
            Err(refusal)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cugeo_geometry_plan::DiagnosticSubject;
    use DiagnosticCode as Code;

    #[test]
    fn classify_maps_every_cause_to_its_class() {
        use RefusalClass::*;
        let cases = [
            (Cause::Request, UnsupportedMeaning),
            (Cause::UnboundParameters, UnsupportedMeaning),
            (Cause::Extent, ResourceLimit),
            (
                Cause::Engine(EngineError::LimitExceeded("nodes")),
                ResourceLimit,
            ),
            (
                Cause::Engine(EngineError::ForeignHandle),
                UnsupportedMeaning,
            ),
            (
                Cause::Engine(EngineError::MissingInput("i".into())),
                UnsupportedMeaning,
            ),
            (
                Cause::Engine(EngineError::AmbiguousInput("i".into())),
                UnsupportedMeaning,
            ),
            (Cause::Engine(EngineError::MissingField), UnsupportedMeaning),
            (
                Cause::Engine(EngineError::AmbiguousField),
                UnsupportedMeaning,
            ),
            (Cause::Engine(EngineError::NotRead), UnsupportedMeaning),
            (Cause::Binder(Code::LimitExceeded), ResourceLimit),
            (Cause::Binder(Code::UnsupportedOperation), MissingCapability),
            (Cause::Binder(Code::UnsupportedProfile), MissingCapability),
            (
                Cause::Binder(Code::UnsupportedSemanticProperty),
                MissingCapability,
            ),
            (Cause::Binder(Code::UnsupportedConstruct), MissingCapability),
            (
                Cause::Binder(Code::UnsupportedPairingPolicy),
                MissingCapability,
            ),
            (Cause::Binder(Code::InvalidWire), UnsupportedMeaning),
            (Cause::Binder(Code::UnsupportedVersion), UnsupportedMeaning),
            (Cause::Binder(Code::DuplicateId), UnsupportedMeaning),
            (Cause::Binder(Code::DanglingReference), UnsupportedMeaning),
            (Cause::Binder(Code::Cycle), UnsupportedMeaning),
            (Cause::Binder(Code::InvalidScope), UnsupportedMeaning),
            (Cause::Binder(Code::TypeMismatch), UnsupportedMeaning),
            (
                Cause::Binder(Code::NumericValueOutOfRange),
                UnsupportedMeaning,
            ),
            (Cause::Binder(Code::DivisionByZero), UnsupportedMeaning),
            (Cause::Binder(Code::InvalidProperty), UnsupportedMeaning),
            (Cause::Binder(Code::InvalidResult), UnsupportedMeaning),
            (Cause::Binder(Code::InvalidAggregate), UnsupportedMeaning),
            (Cause::Binder(Code::MissingDeclaration), UnsupportedMeaning),
            (Cause::Binder(Code::CachedPlanMismatch), UnsupportedMeaning),
            (
                Cause::Binder(Code::DiagnosticsTruncated),
                UnsupportedMeaning,
            ),
            (Cause::Select, MissingCapability),
        ];
        assert_eq!(
            classify(&Cause::Binder(Code::OperationOutsideProfile)),
            UnsupportedMeaning
        );
        assert_eq!(
            crate::failure::binder_outcome(Code::OperationOutsideProfile),
            crate::failure::Outcome::Refusal(crate::failure::RefusalClass::UnsupportedMeaning)
        );
        for (cause, class) in cases {
            assert_eq!(classify(&cause), class, "{cause:?}");
            use crate::failure::{Cause as CommonCause, Outcome, RefusalClass as CommonClass};
            let common = match cause {
                Cause::Engine(error) => Some(CommonCause::Builder(error)),
                Cause::Binder(code) => Some(CommonCause::Binder(cugeo_geometry_plan::Diagnostic {
                    code,
                    subject: "test".into(),
                    source: None,
                    detail: String::new(),
                })),
                _ => None,
            };
            if let Some(common) = common {
                let expected = match class {
                    UnsupportedMeaning => Outcome::Error,
                    MissingCapability => Outcome::Refusal(CommonClass::MissingCapability),
                    ResourceLimit => Outcome::Refusal(CommonClass::ResourceLimit),
                };
                assert_eq!(common.outcome(), expected);
            }
        }
    }

    #[test]
    fn layers_follow_causes() {
        assert_eq!(Refusal::request("s", "r").layer, RefusalLayer::Request);
        let select: Refusal = NotExecutable {
            subject: "JOIN".into(),
            reason: "r".into(),
        }
        .into();
        assert_eq!(
            (select.class, select.layer),
            (RefusalClass::MissingCapability, RefusalLayer::Select)
        );
        let engine: Refusal = EngineError::LimitExceeded("nodes").into();
        assert_eq!(
            (engine.class, engine.layer),
            (RefusalClass::ResourceLimit, RefusalLayer::Binder)
        );
        let missing: Refusal = EngineError::MissingInput("i".into()).into();
        assert_eq!(
            missing.cause.as_deref(),
            Some(&crate::failure::Cause::Builder(EngineError::MissingInput(
                "i".into()
            )))
        );
        let extent: Refusal =
            crate::planning::physical::select::fragment_extent("input0 fields", 4097)
                .unwrap_err()
                .into();
        assert_eq!(
            (extent.class, extent.layer, extent.subject.as_str()),
            (
                RefusalClass::ResourceLimit,
                RefusalLayer::Select,
                "input0 fields"
            )
        );
        assert!(!extent.reason.contains("input0"), "{}", extent.reason);
    }

    #[test]
    fn invalid_meaning_outranks_other_binder_diagnostics() {
        let diagnostic = |code, subject: &str| cugeo_geometry_plan::Diagnostic {
            code,
            subject: DiagnosticSubject::Text(subject.into()),
            source: None,
            detail: String::new(),
        };
        let refused = |codes: &[(Code, &str)]| {
            bound(BindingOutcome::Invalid {
                diagnostics: codes.iter().map(|(c, s)| diagnostic(*c, s)).collect(),
            })
            .unwrap_err()
        };
        let mixed = refused(&[
            (Code::UnsupportedOperation, "op"),
            (Code::LimitExceeded, "limit"),
            (Code::TypeMismatch, "type"),
            (Code::InvalidScope, "scope"),
        ]);
        assert_eq!(
            (mixed.class, mixed.subject.as_str()),
            (RefusalClass::UnsupportedMeaning, "type")
        );
        let Some(crate::failure::Cause::Binder(diagnostic)) = mixed.cause.as_deref() else {
            panic!("missing deciding diagnostic")
        };
        assert_eq!(diagnostic.code, Code::TypeMismatch);
        assert_eq!(diagnostic.subject, DiagnosticSubject::Text("type".into()));
        let limited = refused(&[
            (Code::UnsupportedConstruct, "construct"),
            (Code::LimitExceeded, "limit"),
        ]);
        assert_eq!(
            (limited.class, limited.subject.as_str()),
            (RefusalClass::ResourceLimit, "limit")
        );
        let gaps = refused(&[
            (Code::UnsupportedProfile, "profile"),
            (Code::UnsupportedOperation, "op"),
        ]);
        assert_eq!(
            (gaps.class, gaps.subject.as_str()),
            (RefusalClass::MissingCapability, "profile")
        );
    }

    #[test]
    fn binder_refusal_reason_names_the_code_and_detail() {
        let refused = bound(BindingOutcome::Invalid {
            diagnostics: vec![cugeo_geometry_plan::Diagnostic {
                code: Code::InvalidScope,
                subject: DiagnosticSubject::Node(cugeo_geometry_plan::diagnostic::Node::Root),
                source: None,
                detail: "scope detail".into(),
            }],
        })
        .unwrap_err();
        assert_eq!(
            (refused.subject.as_str(), refused.reason.as_str()),
            ("root", "InvalidScope: scope detail")
        );
    }
}

#[cfg(test)]
mod common_transport_tests {
    use super::*;
    use crate::engine::EngineBuilder;
    use cugeo_geometry_plan::{CompilerLimits, SchemaSnapshot, SemanticEnvironment};

    #[test]
    fn missing_bindings_keep_their_typed_requirements_and_empty_failures_refuse() {
        let schema = SchemaSnapshot::default();
        let env = SemanticEnvironment::default();
        let limits = CompilerLimits::default();
        let mut builder = EngineBuilder::new(&schema, &env, &limits);
        let unit = builder.unit().unwrap();
        let parameter = builder.parameter("pending").unwrap();
        let root = builder.project(&unit, &[("pending", &parameter)]).unwrap();
        let outcome = builder.bind(&root).unwrap();
        let BindingOutcome::NeedsBindings { missing, .. } = &outcome else {
            panic!("must need bindings")
        };
        let expected = missing.clone();
        let refusal = bound(outcome).unwrap_err();
        assert_eq!(refusal.missing, expected);
        assert_eq!(refusal.missing[0].name, "pending");
        assert_eq!(refusal.class, RefusalClass::UnsupportedMeaning);
        let Some(crate::failure::Cause::Binder(diagnostic)) = refusal.cause.as_deref() else {
            panic!("missing declaration diagnostic")
        };
        assert_eq!(diagnostic.code, DiagnosticCode::MissingDeclaration);
        assert_eq!(
            refusal.cause.as_deref().unwrap().outcome(),
            crate::failure::Outcome::Error
        );
        let empty = bound(BindingOutcome::Invalid {
            diagnostics: vec![],
        })
        .unwrap_err();
        assert_eq!(empty.class, RefusalClass::UnsupportedMeaning);
        assert_eq!(empty.layer, RefusalLayer::Binder);
        assert!(empty.cause.is_none());
    }
}
