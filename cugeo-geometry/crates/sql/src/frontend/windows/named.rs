// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Named windows: a SELECT's `WINDOW name AS (...)` clause and the OVER
//! clauses that reference it.
//!
//! Owns: resolving every window definition to the specification it means,
//! with PostgreSQL 17's rules (`transformWindowDefinitions`,
//! `transformWindowFuncCall`): `OVER w` is w itself, frame included;
//! `OVER (w ...)` and `WINDOW v AS (w ...)` copy w's PARTITION BY and ORDER
//! BY and may add an ORDER BY when w has none and a frame, but may not
//! override w's PARTITION BY or ORDER BY or copy a w that has a frame; a
//! definition may reference only an earlier one. Does not own: translating
//! the resolved specification (`windows`).
use super::*;

impl Builder<'_> {
    /// Resolves a SELECT's WINDOW clause, in order, into the specifications
    /// OVER clauses reference.
    pub(in crate::frontend) fn named_windows(&mut self, clause: &[pg::Node]) -> Result<()> {
        let mut named: Vec<(String, pg::WindowDef)> = Vec::with_capacity(clause.len());
        for item in clause {
            let N::WindowDef(definition) = node(item)? else {
                return Err(unsupported(item, "invalid WINDOW clause item"));
            };
            if named.iter().any(|(name, _)| *name == definition.name) {
                return Err(D::new(
                    Code::InvalidAggregate,
                    definition.location,
                    "WINDOW",
                    format!("window \"{}\" is already defined", definition.name),
                ));
            }
            let resolved = resolve(definition, &named, false)?;
            named.push((definition.name.clone(), resolved));
        }
        self.windows.named = named;
        Ok(())
    }

    /// The specification an OVER clause means.
    pub(super) fn over_clause(&self, over: &pg::WindowDef) -> Result<pg::WindowDef> {
        if over.name.is_empty() {
            return resolve(over, &self.windows.named, true);
        }
        // OVER name: the named window as it is, frame included.
        self.windows
            .named
            .iter()
            .find(|(name, _)| *name == over.name)
            .map(|(_, definition)| definition.clone())
            .ok_or_else(|| undefined(&over.name, over.location))
    }
}

fn undefined(name: &str, loc: i32) -> D {
    D::new(
        Code::InvalidName,
        loc,
        "window",
        format!("window \"{name}\" does not exist"),
    )
}

/// `definition` with its reference (if any) to an earlier named window
/// resolved; `over` when it is an OVER clause (for PostgreSQL's hint at a
/// bare `OVER (w)`).
fn resolve(
    definition: &pg::WindowDef,
    named: &[(String, pg::WindowDef)],
    over: bool,
) -> Result<pg::WindowDef> {
    let mut resolved = definition.clone();
    resolved.name = String::new();
    resolved.refname = String::new();
    if definition.refname.is_empty() {
        return Ok(resolved);
    }
    let loc = definition.location;
    let reference = &definition.refname;
    let (_, base) = named
        .iter()
        .find(|(name, _)| name == reference)
        .ok_or_else(|| undefined(reference, loc))?;
    let windowing = |detail: String| D::new(Code::InvalidAggregate, loc, "window", detail);
    if !definition.partition_clause.is_empty() {
        return Err(windowing(format!(
            "cannot override PARTITION BY clause of window \"{reference}\""
        )));
    }
    if !definition.order_clause.is_empty() && !base.order_clause.is_empty() {
        return Err(windowing(format!(
            "cannot override ORDER BY clause of window \"{reference}\""
        )));
    }
    if base.frame_options != frames::DEFAULTS {
        // PostgreSQL hints only at a bare OVER (w).
        let bare = over
            && definition.order_clause.is_empty()
            && definition.frame_options == frames::DEFAULTS;
        return Err(windowing(if bare {
            format!(
                "cannot copy window \"{reference}\" because it has a frame clause (omit the parentheses in this OVER clause)"
            )
        } else {
            format!("cannot copy window \"{reference}\" because it has a frame clause")
        }));
    }
    resolved.partition_clause = base.partition_clause.clone();
    if resolved.order_clause.is_empty() {
        resolved.order_clause = base.order_clause.clone();
    }
    Ok(resolved)
}
