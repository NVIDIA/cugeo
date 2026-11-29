// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Merged conjuncts retain inner-before-outer order; either conjunct may
//! reject a row and absorb the other's error.

use super::{placement, Fresh};
use crate::dto::*;
use std::collections::{BTreeMap, BTreeSet};

pub(super) fn merge_filters(plan: &mut NormalizedPlan) -> bool {
    let mut consumers: BTreeMap<RelationId, usize> = BTreeMap::new();
    let mut count = |relation: RelationId| *consumers.entry(relation).or_default() += 1;
    for relation in &plan.relations {
        relation.kind.inputs().into_iter().for_each(&mut count);
    }
    match &plan.root {
        Root::Relation { relation } => count(*relation),
        Root::Evaluate { left, right, .. } => {
            left.iter().chain(right.iter()).for_each(|r| count(*r));
        }
    }
    let filters: BTreeMap<RelationId, (RelationId, ExprId)> = plan
        .relations
        .iter()
        .filter_map(|relation| match relation.kind {
            RelationKind::Filter { input, condition } => Some((relation.id, (input, condition))),
            _ => None,
        })
        .collect();
    let mut fresh = Fresh::new(plan);
    // Filters merged this round (as either side) and the inner ones removed.
    let mut involved = BTreeSet::new();
    let mut removed = BTreeSet::new();
    for index in 0..plan.relations.len() {
        let id = plan.relations[index].id;
        let RelationKind::Filter { input, condition } = plan.relations[index].kind else {
            continue;
        };
        let Some(&(below, inner)) = filters.get(&input) else {
            continue;
        };
        if consumers.get(&input) != Some(&1) || involved.contains(&input) || involved.contains(&id)
        {
            continue;
        }
        let mut conjuncts = placement::conjuncts(plan, inner);
        conjuncts.extend(placement::conjuncts(plan, condition));
        let condition = placement::and_chain(plan, &mut fresh, &conjuncts);
        plan.relations[index].kind = RelationKind::Filter {
            input: below,
            condition,
        };
        involved.extend([id, input]);
        removed.insert(input);
    }
    plan.relations
        .retain(|relation| !removed.contains(&relation.id));
    !removed.is_empty()
}
