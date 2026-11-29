// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Equality joins: the `EQUI_JOIN` of every INNER, LEFT, SEMI or ANTI
//! `RelationalJoin` over two per-row inputs that has no spatial driver, its
//! key pairs (conjuncts `a = b`, where a NULL never matches, or
//! `a IS NOT DISTINCT FROM b`, where two NULLs match, between a per-row
//! expression over each input whose types one equality key relates: see
//! [`key_family`]) and residual conjuncts, and the EQUI_JOIN parameters.
//! A join with no key pair pairs every row of one input with every row of
//! the other and keeps the pairs its residuals keep. The native stage split
//! (`backends/cudf/src/stage_plan/stage_region_shape.cpp`
//! equi_join_shape and equality_key) takes exactly the same key pairs.
//! It must not decide point×region joins (joins.rs) or assign stages.

use super::analysis::Analysis;
use super::joins::{side_path, JoinStatus};
use cugeo_geometry_plan::{catalog::Operation, DataType, JoinKind, OccurrenceId, RelationId};
use std::collections::BTreeMap;

/// The records of one claimed equality join.
#[derive(Clone, Debug)]
pub(super) struct EquiRoles {
    /// (left-input field, right-input field) of each key conjunct, in
    /// written order; empty for a join of every pair of rows.
    pub(super) keys: Vec<(OccurrenceId, OccurrenceId)>,
    /// Whether each key is NULL-safe (IS NOT DISTINCT FROM).
    pub(super) null_safe: Vec<bool>,
    /// INNER, LEFT (unmatched left rows null-extended), SEMI or ANTI (each
    /// left row some / no pair matched, once).
    pub(super) kind: JoinKind,
    /// The other conjuncts of the condition but TRUE, in written order.
    pub(super) residuals: Vec<OccurrenceId>,
    pub(super) left: RelationId,
    pub(super) right: RelationId,
}

impl Analysis<'_> {
    /// The status of a non-constant join over two per-row inputs that has
    /// no spatial driver: an EQUI_JOIN, with or without key pairs.
    pub(super) fn equi_status(
        &self,
        left: RelationId,
        right: RelationId,
        kind: JoinKind,
        condition: OccurrenceId,
    ) -> JoinStatus {
        let (mut keys, mut null_safe, mut residuals) = (Vec::new(), Vec::new(), Vec::new());
        for conjunct in self.conjuncts(condition) {
            match self.key_pair(conjunct, left, right) {
                Some((pair, safe)) => {
                    keys.push(pair);
                    null_safe.push(safe);
                }
                // TRUE is the identity of AND: a CROSS JOIN's whole
                // condition, or a written TRUE conjunct, is no residual (as
                // native equi_join_shape).
                None if self.true_literal(conjunct) => {}
                None => residuals.push(conjunct),
            }
        }
        if !matches!(
            kind,
            JoinKind::Inner | JoinKind::Left | JoinKind::Semi | JoinKind::Anti
        ) {
            return JoinStatus::NotExecutable(
                "EQUI_JOIN".to_owned(),
                format!("a {kind:?} equality join has no stage implementation"),
            );
        }
        // One input may be an upstream join's pages; the build side is then
        // the other, which must be resident (materialized when both would
        // page, materialize.rs).
        JoinStatus::Equi(EquiRoles {
            keys,
            null_safe,
            kind,
            residuals,
            left,
            right,
        })
    }

    /// Whether the join has an equality key pair.
    pub(super) fn keyed(
        &self,
        left: RelationId,
        right: RelationId,
        condition: OccurrenceId,
    ) -> bool {
        self.conjuncts(condition)
            .into_iter()
            .any(|conjunct| self.key_pair(conjunct, left, right).is_some())
    }

    /// `a = b` or `a IS NOT DISTINCT FROM b` between two expressions, each
    /// reading fields of one input only (one the left input, the other the
    /// right; a row-invariant field is still a per-row key value), whose
    /// types an equality key relates: ((left operand, right operand),
    /// NULL-safe).
    fn key_pair(
        &self,
        conjunct: OccurrenceId,
        left: RelationId,
        right: RelationId,
    ) -> Option<((OccurrenceId, OccurrenceId), bool)> {
        let (operation @ (Operation::Equal | Operation::NotDistinct), [a, b]) =
            self.call(conjunct)?
        else {
            return None;
        };
        let null_safe = operation == Operation::NotDistinct;
        let data = |occurrence: OccurrenceId| Some(&self.expression(occurrence)?.value_type.data);
        key_family(data(*a)?, data(*b)?)?;
        match (
            self.input_side(*a, left, right)?,
            self.input_side(*b, left, right)?,
        ) {
            (true, false) => Some(((*a, *b), null_safe)),
            (false, true) => Some(((*b, *a), null_safe)),
            _ => None,
        }
    }
}

/// The family of an equality key between values of types `a` and `b`, as
/// the native `equality_key` decides it: one of core:equal's overloads
/// (Boolean, Int32, Int64, Float64, Date, one Text contract, Timestamp or
/// Duration of any units, or exact numerics: Decimal of any precision and
/// scale and NUMERIC, mixed). Mixed integer widths and integer, numeric or
/// float8 operands never meet here: the frontend promotes them to their
/// common type (`to_int64`, `to_numeric`, float8 conversion) as PostgreSQL's
/// implicit casts do, so the promoted expressions are the keys.
pub(super) fn key_family(a: &DataType, b: &DataType) -> Option<&'static str> {
    Some(match (a, b) {
        (DataType::Boolean, DataType::Boolean) => "boolean",
        (DataType::Int32, DataType::Int32) => "int32",
        (DataType::Int64, DataType::Int64) => "int64",
        (DataType::Float64, DataType::Float64) => "float64",
        (DataType::Date, DataType::Date) => "date",
        (DataType::Text { .. }, DataType::Text { .. }) if a == b => "text",
        (DataType::Decimal { .. }, DataType::Decimal { .. }) => "decimal",
        (
            DataType::Decimal { .. } | DataType::Numeric,
            DataType::Decimal { .. } | DataType::Numeric,
        ) => "numeric",
        (DataType::Timestamp { .. }, DataType::Timestamp { .. }) => "timestamp",
        (DataType::Duration { .. }, DataType::Duration { .. }) => "duration",
        _ => return None,
    })
}

/// Descriptive EQUI_JOIN parameters (all from the join records).
pub(super) fn equi_parameters(
    analysis: &Analysis<'_>,
    roles: &EquiRoles,
) -> BTreeMap<&'static str, String> {
    let key_types = roles
        .keys
        .iter()
        .map(|(left, right)| {
            let data = |occurrence: &OccurrenceId| {
                analysis.expression(*occurrence).map(|e| &e.value_type.data)
            };
            data(left)
                .zip(data(right))
                .and_then(|(a, b)| key_family(a, b))
                .unwrap_or("unknown")
        })
        .collect::<Vec<_>>()
        .join(",");
    let key_types = if key_types.is_empty() {
        "none".to_owned()
    } else {
        key_types
    };
    let mut parameters = BTreeMap::from([
        ("join", super::joins::join_name(roles.kind).to_owned()),
        ("keys", key_types),
        ("residuals", roles.residuals.len().to_string()),
        ("left_side", side_path(analysis, roles.left)),
        ("right_side", side_path(analysis, roles.right)),
    ]);
    let null_safe = roles.null_safe.iter().filter(|safe| **safe).count();
    if null_safe != 0 {
        parameters.insert("null_safe_keys", null_safe.to_string());
    }
    parameters
}
