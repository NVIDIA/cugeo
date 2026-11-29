// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The class of a call to a name or signature the dialect does not admit,
//! decided by the pinned reference's inventory (`reference_catalog`).
//!
//! A call the reference resolves to one overload is a missing capability
//! (`UnadmittedFunction`), unless the resolved routine does not take the
//! call's form (`call_form`: an aggregate modifier or OVER on a plain
//! function, a window function without OVER); a call no overload accepts, or
//! to a name the reference does not define, is `UndefinedFunction` (42883); a
//! call without a unique best overload is `AmbiguousFunction` (42725). An
//! argument that is itself such a call is decided first, as PostgreSQL
//! analyzes arguments first, and the error the reference raises analyzing
//! the call takes precedence over the refusal (`reference_analysis`). A call whose argument types the
//! frontend cannot name keeps the by-name decision of `SqlCatalog::symbol`.

use super::*;
use crate::reference_catalog::{reference_catalog, Resolution, RoutineKind, UNKNOWN};

/// The reference's resolution of a call: its qualified name, its rendering
/// with the reference argument types, and the outcome.
pub(super) struct ReferenceCall {
    pub(super) parts: Vec<String>,
    pub(super) call: String,
    pub(super) resolution: Resolution<'static>,
}

impl Builder<'_> {
    /// Resolve `c` and its call form over the reference inventory before
    /// admitting its canonical meaning. Unknown argument types defer resolution
    /// until inference supplies them.
    pub(in crate::frontend) fn call_meaning(
        &self,
        c: &pg::FuncCall,
        scope: &Scope,
    ) -> Result<SqlMeaning> {
        let admission = self.function(c);
        if admission
            .as_ref()
            .is_err_and(|error| error.code == Code::Namespace)
        {
            return admission;
        }
        if let Some(error) = self.reference_call_error(c, scope) {
            return Err(error);
        }
        admission.map_err(|provisional| self.unadmitted_call(c, scope, provisional))
    }

    /// The reference's resolution of `c` over the reference types of its
    /// arguments; `None` when the inventory is unavailable or an argument
    /// has no reference type. `defined_only` also returns `None` for a name
    /// the reference does not define.
    pub(super) fn reference_call(
        &self,
        c: &pg::FuncCall,
        scope: &Scope,
        defined_only: bool,
    ) -> Option<ReferenceCall> {
        let parts = names(&c.funcname).ok()?;
        let catalog = reference_catalog().ok()?;
        let (path, name) = self.reference_routine(catalog, &parts)?;
        if defined_only && !catalog.defines_function(&path, name) {
            return None;
        }
        // PostgreSQL resolves `name(*)` as the call with no arguments.
        let mut inputs = if c.agg_star {
            Vec::new()
        } else {
            self.reference_inputs(c.args.iter(), scope)?
        };
        if c.agg_within_group {
            for ordering in &c.agg_order {
                let N::SortBy(sort) = ordering.node.as_ref()? else {
                    return None;
                };
                let argument = sort.node.as_deref()?;
                inputs.push(self.reference_type(argument, self.peek(argument, scope).as_ref())?);
            }
        }
        let call = format!("{}({})", parts.join("."), inputs.join(", "));
        let resolution = catalog.resolve_function(&path, name, &inputs);
        Some(ReferenceCall {
            parts,
            call,
            resolution,
        })
    }

    /// The refusal of the call `c`, whose meaning or signature lookup
    /// returned `provisional`.
    pub(in crate::frontend) fn unadmitted_call(
        &self,
        c: &pg::FuncCall,
        scope: &Scope,
        provisional: D,
    ) -> D {
        if !matches!(
            provisional.code,
            Code::UnadmittedFunction | Code::UndefinedFunction
        ) {
            return provisional;
        }
        for argument in &c.args {
            if let Some(N::FuncCall(inner)) = argument.node.as_ref() {
                if let Err(error) = self.function(inner) {
                    return self.unadmitted_call(inner, scope, error);
                }
            }
        }
        let Some(ReferenceCall {
            parts,
            call,
            resolution,
        }) = self.reference_call(c, scope, false)
        else {
            return provisional;
        };
        match resolution {
            Resolution::Unique(chosen) if call_form(c, chosen.kind).is_some() => {
                let (code, detail) = call_form(c, chosen.kind).expect("checked by the guard");
                D::symbol(code, c.location, &parts, format!("{call}: {detail}"))
            }
            Resolution::Unique(_) | Resolution::Coercion => D::symbol(
                Code::UnadmittedFunction,
                provisional
                    .offset
                    .map_or(c.location, |offset| offset as i32),
                &parts,
                format!("{call} is defined by the reference: {}", provisional.detail),
            ),
            Resolution::Ambiguous => ambiguous(c.location, &parts, &call),
            Resolution::Undefined => undefined(c.location, &parts, &call),
        }
    }

    /// The refusal of the admitted call `c` whose overload the frontend
    /// cannot select from its argument types (`provisional`): a missing
    /// capability where the reference resolves the call, the reference's
    /// 42725 or 42883 where it rejects it, `provisional` where the reference
    /// cannot type the arguments.
    pub(in crate::frontend) fn overload_refusal(
        &self,
        c: &pg::FuncCall,
        scope: &Scope,
        provisional: D,
    ) -> D {
        match self.reference_call(c, scope, true) {
            Some(ReferenceCall {
                parts,
                call,
                resolution: Resolution::Unique(_) | Resolution::Coercion,
            }) => D::symbol(
                Code::UnadmittedFunction,
                c.location,
                &parts,
                format!("{call} is defined by the reference: {}", provisional.detail),
            ),
            Some(ReferenceCall {
                parts,
                call,
                resolution: Resolution::Ambiguous,
            }) => ambiguous(c.location, &parts, &call),
            Some(ReferenceCall {
                parts,
                call,
                resolution: Resolution::Undefined,
            }) => undefined(c.location, &parts, &call),
            None => provisional,
        }
    }

    /// The refusal `error` of `rewritten`, the call `c` with its implicit
    /// geometry casts, at `c`: the refusal `overload_refusal` gives for `c`
    /// as written when `error` is an overload refusal, or a type mismatch
    /// over argument types the reference resolves for `c` and rejects for
    /// `rewritten`. Any other type mismatch is left to the caller's
    /// `reference_precedence` of `c`.
    pub(in crate::frontend) fn rewritten_refusal(
        &self,
        c: &pg::FuncCall,
        rewritten: &pg::FuncCall,
        scope: &Scope,
        error: D,
    ) -> D {
        if error.offset.map(|offset| offset as i32) != Some(c.location) {
            return error;
        }
        let resolves = |call: &pg::FuncCall| {
            matches!(
                self.reference_call(call, scope, true),
                Some(ReferenceCall {
                    resolution: Resolution::Unique(_) | Resolution::Coercion,
                    ..
                })
            )
        };
        match error.code {
            Code::AmbiguousFunction | Code::UndefinedFunction => {
                self.overload_refusal(c, scope, error)
            }
            Code::TypeMismatch if resolves(c) && !resolves(rewritten) => {
                self.overload_refusal(c, scope, error)
            }
            _ => error,
        }
    }

    /// A TypeMismatch, AmbiguousFunction, UndefinedFunction or Unsupported
    /// refusal at `a` becomes UnadmittedFunction when the reference resolves
    /// the binary operator. The new diagnostic has no typed cause; other
    /// refusals and those at another location remain unchanged.
    pub(in crate::frontend) fn rewritten_operator_refusal(
        &self,
        a: &pg::AExpr,
        scope: &Scope,
        error: D,
    ) -> D {
        if !refines_operator_refusal(&error, a.location) {
            return error;
        }
        match self.binary_operator(a, scope) {
            Some(ReferenceCall {
                parts,
                call,
                resolution: Resolution::Unique(_) | Resolution::Coercion,
            }) => resolved_operator(a.location, &parts, &call),
            _ => error,
        }
    }

    /// The refusal of a simple CASE's `subject = when` at `location`, as the
    /// reference resolves `=` over the subject's type (text for an untyped
    /// subject, which `transformCaseExpr` coerces to text) and the WHEN
    /// value's: UnadmittedFunction where it resolves, AmbiguousFunction
    /// (42725) where no operator is the best match. Other refusals, those at
    /// another location, and operands without a reference type keep
    /// `error`; a type mismatch is the frontend's 42883 for the operator.
    pub(in crate::frontend) fn simple_case_refusal(
        &self,
        subject: &pg::Node,
        when: &pg::Node,
        location: i32,
        scope: &Scope,
        error: D,
    ) -> D {
        if !refines_operator_refusal(&error, location) {
            return error;
        }
        let Some([subject, when]) = self
            .reference_inputs([subject, when].into_iter(), scope)
            .and_then(|inputs| <[&str; 2]>::try_from(inputs).ok())
        else {
            return error;
        };
        let subject = if subject == UNKNOWN { "text" } else { subject };
        match self.reference_operator(vec!["=".to_owned()], subject, when) {
            Some(ReferenceCall {
                parts,
                call,
                resolution: Resolution::Ambiguous,
            }) => operator_rejection(location, parts, &call, Resolution::Ambiguous)
                .expect("a rejection"),
            Some(ReferenceCall {
                parts,
                call,
                resolution: Resolution::Unique(_) | Resolution::Coercion,
            }) => resolved_operator(location, &parts, &call),
            _ => error,
        }
    }

    /// The reference's resolution of the binary operator `a` over the
    /// reference types of its operands; `None` when an operand has no
    /// reference type.
    fn binary_operator(&self, a: &pg::AExpr, scope: &Scope) -> Option<ReferenceCall> {
        let (left, right) = (a.lexpr.as_deref()?, a.rexpr.as_deref()?);
        let inputs = self.reference_inputs([left, right].into_iter(), scope)?;
        self.reference_operator(names(&a.name).ok()?, inputs[0], inputs[1])
    }

    /// The reference's resolution of the binary operator `parts` over the
    /// reference types `left` and `right`: its qualified name, its rendering
    /// with those types, and the outcome; `None` when the inventory is
    /// unavailable.
    fn reference_operator(
        &self,
        parts: Vec<String>,
        left: &str,
        right: &str,
    ) -> Option<ReferenceCall> {
        let catalog = reference_catalog().ok()?;
        let (path, name) = self.reference_routine(catalog, &parts)?;
        let call = format!("{left} {} {right}", parts.join("."));
        let resolution = catalog.resolve_operator(&path, name, left, right);
        Some(ReferenceCall {
            parts,
            call,
            resolution,
        })
    }

    /// The refusal of the binary operator `a`, whose meaning lookup returned
    /// `provisional`.
    pub(in crate::frontend) fn unadmitted_operator(
        &self,
        a: &pg::AExpr,
        scope: &Scope,
        provisional: D,
    ) -> D {
        if !matches!(
            provisional.code,
            Code::UnadmittedFunction | Code::UndefinedFunction
        ) {
            return provisional;
        }
        let Some(ReferenceCall {
            parts,
            call,
            resolution,
        }) = self.binary_operator(a, scope)
        else {
            return provisional;
        };
        match resolution {
            Resolution::Unique(_) | Resolution::Coercion => D::symbol(
                Code::UnadmittedFunction,
                a.location,
                &parts,
                format!(
                    "operator {call} is defined by the reference: {}",
                    provisional.detail
                ),
            ),
            Resolution::Ambiguous | Resolution::Undefined => {
                operator_rejection(a.location, parts, &call, resolution).expect("a rejection")
            }
        }
    }
}

/// Whether `error`, a refusal of an operator at `location`, is one the
/// reference's resolution of the operator decides.
fn refines_operator_refusal(error: &D, location: i32) -> bool {
    error.offset.map(|offset| offset as i32) == Some(location)
        && matches!(
            error.code,
            Code::TypeMismatch
                | Code::AmbiguousFunction
                | Code::UndefinedFunction
                | Code::Unsupported
        )
}

/// The missing capability of the binary operator `parts`, which the
/// reference resolves over the types `call` renders.
fn resolved_operator(location: i32, parts: &[String], call: &str) -> D {
    D::symbol(
        Code::UnadmittedFunction,
        location,
        parts,
        format!("operator {call} is defined by the reference but is not admitted"),
    )
}

/// PostgreSQL's 42725 or 42883, at `location`, for the binary operator
/// `parts` that `call` renders, when `resolution` rejects it.
pub(super) fn operator_rejection(
    location: i32,
    parts: Vec<String>,
    call: &str,
    resolution: Resolution<'_>,
) -> Option<D> {
    Some(match resolution {
        Resolution::Ambiguous => D::symbol(
            Code::AmbiguousFunction,
            location,
            &parts,
            format!("operator is not unique: {call}"),
        ),
        Resolution::Undefined => D::symbol(
            Code::UndefinedFunction,
            location,
            &parts,
            format!("operator does not exist: {call}"),
        ),
        Resolution::Unique(_) | Resolution::Coercion => return None,
    })
}

/// PostgreSQL's refusal of a call form the resolved routine `kind` does not
/// take, after resolution (`ParseFuncOrColumn`): 42809 (`InvalidAggregate`)
/// for an aggregate modifier or OVER on a plain function, for a window
/// function without OVER, for an ordered-set aggregate without WITHIN GROUP
/// and for a parameterless aggregate called without `*`; 0A000, which PostgreSQL does not implement (`Unsupported`), for
/// DISTINCT, ORDER BY or FILTER on a window function and for DISTINCT or
/// ORDER BY on an aggregate called with OVER.
pub(super) fn call_form(c: &pg::FuncCall, kind: RoutineKind) -> Option<(Code, &'static str)> {
    let ordered = !c.agg_order.is_empty();
    let filtered = c.agg_filter.is_some();
    let windowed = c.over.is_some();
    Some(match kind {
        RoutineKind::Function => (
            Code::InvalidAggregate,
            if c.agg_within_group {
                "WITHIN GROUP specified, but it is not an ordered-set aggregate"
            } else if c.agg_star {
                "* specified, but it is not an aggregate function"
            } else if c.agg_distinct {
                "DISTINCT specified, but it is not an aggregate function"
            } else if ordered {
                "ORDER BY specified, but it is not an aggregate function"
            } else if filtered {
                "FILTER specified, but it is not an aggregate function"
            } else if windowed {
                "OVER specified, but it is not a window function nor an aggregate function"
            } else {
                return None;
            },
        ),
        RoutineKind::Window | RoutineKind::Aggregate if c.agg_within_group => (
            Code::InvalidAggregate,
            "WITHIN GROUP specified, but it is not an ordered-set aggregate",
        ),
        RoutineKind::Window if !windowed => (
            Code::InvalidAggregate,
            "window function requires an OVER clause",
        ),
        RoutineKind::Window if c.agg_distinct => (
            Code::Unsupported,
            "DISTINCT is not implemented for window functions",
        ),
        RoutineKind::Window if ordered => (
            Code::Unsupported,
            "aggregate ORDER BY is not implemented for window functions",
        ),
        RoutineKind::Window if filtered => (
            Code::Unsupported,
            "FILTER is not implemented for non-aggregate window functions",
        ),
        RoutineKind::Aggregate if c.args.is_empty() && !c.agg_star => (
            Code::InvalidAggregate,
            "(*) must be used to call a parameterless aggregate function",
        ),
        RoutineKind::Aggregate if windowed && c.agg_distinct => (
            Code::Unsupported,
            "DISTINCT is not implemented for window functions",
        ),
        RoutineKind::Aggregate if windowed && ordered => (
            Code::Unsupported,
            "aggregate ORDER BY is not implemented for window functions",
        ),
        RoutineKind::OrderedSet { .. } if !c.agg_within_group => (
            Code::InvalidAggregate,
            "WITHIN GROUP is required for ordered-set aggregate",
        ),
        RoutineKind::OrderedSet { .. } if windowed => (
            Code::Unsupported,
            "OVER is not supported for ordered-set aggregates",
        ),
        RoutineKind::OrderedSet { .. }
            if !kind.accepts_direct_arguments(c.args.len(), c.agg_order.len()) =>
        {
            (
                Code::UndefinedFunction,
                "direct and ordering argument counts do not match the ordered-set aggregate",
            )
        }
        RoutineKind::Window | RoutineKind::Aggregate | RoutineKind::OrderedSet { .. } => {
            return None
        }
    })
}

pub(super) fn ambiguous(location: i32, parts: &[String], call: &str) -> D {
    D::symbol(
        Code::AmbiguousFunction,
        location,
        parts,
        format!("function {call} is not unique"),
    )
}

pub(super) fn undefined(location: i32, parts: &[String], call: &str) -> D {
    D::symbol(
        Code::UndefinedFunction,
        location,
        parts,
        format!("function {call} does not exist"),
    )
}
