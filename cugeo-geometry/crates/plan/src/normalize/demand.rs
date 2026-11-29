// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Scalar demand for normalization. CASE requires its condition and only
//! the selected arm. Either AND operand can make the other irrelevant by
//! returning FALSE; either OR operand can do so by returning TRUE. A Filter
//! also rejects NULL. COALESCE requires its first operand; later operands
//! are read only where every earlier one is NULL. Other operations require
//! their operands.
//!
//! Substitution into a consumer must preserve the rows on which a computed
//! value is demanded, including guarded uses and shared producers.

use super::placement;
use crate::{catalog::Operation, dto::*};
use std::collections::{BTreeMap, BTreeSet};

/// The by-id fields the intent expression `id` reads on every row it is
/// evaluated on, including fields required by both Boolean operands.
pub(super) fn strict_fields(plan: &NormalizedPlan, id: ExprId) -> BTreeSet<FieldId> {
    reads(plan, id, false)
}

/// The by-id fields the Filter condition `id` reads on every row: those
/// every top-level conjunct reads strictly.
pub(super) fn qual_strict_fields(plan: &NormalizedPlan, id: ExprId) -> BTreeSet<FieldId> {
    let mut conjuncts = placement::conjuncts(plan, id).into_iter();
    let first = conjuncts
        .next()
        .map_or_else(BTreeSet::new, |c| strict_fields(plan, c));
    conjuncts.fold(first, |strict, conjunct| {
        strict
            .intersection(&strict_fields(plan, conjunct))
            .copied()
            .collect()
    })
}

/// The by-id fields some of `readers` read, but none reads on every row it
/// is evaluated on.
pub(super) fn conditional_fields(
    plan: &NormalizedPlan,
    readers: impl IntoIterator<Item = ExprId>,
) -> BTreeSet<FieldId> {
    let (mut read, mut strict) = (BTreeSet::new(), BTreeSet::new());
    for id in readers {
        read.extend(reads(plan, id, true));
        strict.extend(reads(plan, id, false));
    }
    read.difference(&strict).copied().collect()
}

/// The fields `id` reads at all, or requires independently of Boolean outcomes.
fn reads(plan: &NormalizedPlan, id: ExprId, conditional: bool) -> BTreeSet<FieldId> {
    let mut fields = BTreeMap::<ExprId, BTreeSet<FieldId>>::new();
    let mut pending = vec![(id, false)];
    while let Some((id, ready)) = pending.pop() {
        if fields.contains_key(&id) {
            continue;
        }
        let value = match plan
            .expressions
            .iter()
            .find(|e| e.id == id)
            .map(|e| &e.kind)
        {
            Some(ExprKind::Field {
                reference: FieldRef::Id { field },
            }) => BTreeSet::from([*field]),
            Some(ExprKind::Call {
                operation,
                arguments,
            }) => {
                let arguments = if !conditional
                    && (operation == Operation::CaseWhen.id()
                        || operation == Operation::Coalesce.id())
                {
                    &arguments[..arguments.len().min(1)]
                } else {
                    arguments.as_slice()
                };
                if !ready {
                    pending.push((id, true));
                    pending.extend(arguments.iter().map(|argument| (*argument, false)));
                    continue;
                }
                let mut children = arguments.iter().map(|argument| &fields[argument]);
                let first = children.next().cloned().unwrap_or_default();
                children.fold(first, |mut result, child| {
                    if !conditional
                        && (operation == Operation::And.id() || operation == Operation::Or.id())
                    {
                        result.retain(|field| child.contains(field));
                    } else {
                        result.extend(child);
                    }
                    result
                })
            }
            _ => BTreeSet::new(),
        };
        fields.insert(id, value);
    }
    fields.remove(&id).unwrap_or_default()
}
