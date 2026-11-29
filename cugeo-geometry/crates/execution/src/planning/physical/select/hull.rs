// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Point hull-area compounds: an Aggregate collecting per-row geometry whose
//! every read is `Area(ConvexHull(·))` in its single-consumer HAVING Filters
//! and Project. A claimed compound's collected operands need XY only and
//! keep the Point family; its hull and area calls are no region-area
//! sources. Both forms run as the generic AGGREGATE.

use super::analysis::Analysis;
use super::solver::{Fam, Solver};
use crate::data::c_abi::CUGEO_GEOMETRY_CUDF_FAMILY_POINT as FAMILY_POINT;
use cugeo_geometry_plan::{
    catalog::Operation, BoundAggregateFunction, BoundExprKind, BoundRelationKind, FieldId,
    OccurrenceId, RelationId,
};
use std::collections::{BTreeMap, BTreeSet};

/// One claimed compound, keyed by its Aggregate relation.
#[derive(Clone, Debug)]
pub(super) struct HullRegion {
    /// The collected per-row geometry operands.
    pub(super) collected: Vec<OccurrenceId>,
}

#[derive(Clone, Debug)]
pub(super) enum HullStatus {
    Claimed(HullRegion),
    Declined,
}

/// What a claimed compound contributes to the analysis.
struct HullMatch {
    region: HullRegion,
    /// The `ConvexHull` and `Area` calls the compound evaluates.
    calls: Vec<OccurrenceId>,
}

impl Analysis<'_> {
    /// Classify every Aggregate that collects geometry.
    pub(super) fn classify_hulls(&mut self) {
        let graph = self.plan.graph();
        for relation in &graph.relations {
            let BoundRelationKind::Aggregate { aggregates, .. } = &relation.kind else {
                continue;
            };
            if !aggregates
                .iter()
                .any(|a| a.function == BoundAggregateFunction::CollectGeometry)
            {
                continue;
            }
            let status = match self.hull_match(relation.id) {
                Ok(matched) => {
                    self.hull_calls.extend(matched.calls);
                    HullStatus::Claimed(matched.region)
                }
                Err(_) => HullStatus::Declined,
            };
            self.hulls.insert(relation.id, status);
        }
    }

    /// Conflicting family evidence declines the Point hull strategy. A
    /// consumer demand does not establish the member family's input fact.
    pub(super) fn decline_non_point_hulls(&mut self, solver: &Solver) {
        let claimed: Vec<(RelationId, Vec<OccurrenceId>)> = self
            .hulls
            .iter()
            .filter_map(|(aggregate, status)| match status {
                HullStatus::Claimed(region) => Some((*aggregate, region.collected.clone())),
                _ => None,
            })
            .collect();
        for (aggregate, collected) in claimed {
            let refused = collected.iter().find_map(|operand| {
                let column = self.operand_read(*operand)?;
                let declared = self
                    .declared_mask(&column)
                    .is_some_and(|mask| mask != 0 && mask & FAMILY_POINT == 0);
                let family = solver.families.get(&column).copied();
                (declared || family == Some(Fam::Region))
                    .then(|| self.family_evidence(*operand, family))
            });
            if refused.is_some() {
                self.hulls.insert(aggregate, HullStatus::Declined);
                continue;
            }
        }
    }

    pub(super) fn hull_region(&self, aggregate: RelationId) -> Option<&HullRegion> {
        match self.hulls.get(&aggregate)? {
            HullStatus::Claimed(region) => Some(region),
            HullStatus::Declined => None,
        }
    }

    fn hull_match(&self, aggregate: RelationId) -> Result<HullMatch, String> {
        let Some(BoundRelationKind::Aggregate { aggregates, .. }) =
            self.relations.get(&aggregate).map(|r| &r.kind)
        else {
            return Err("an unbound aggregate".to_owned());
        };
        let mut collected = BTreeSet::new();
        let mut operands = Vec::new();
        for aggregate in aggregates {
            if aggregate.function != BoundAggregateFunction::CollectGeometry {
                continue;
            }
            let operand = aggregate
                .argument
                .filter(|argument| self.row_read(*argument).is_some())
                .ok_or_else(|| {
                    "a collected geometry that is not a decoded per-row source column".to_owned()
                })?;
            collected.insert(aggregate.output);
            operands.push(operand);
        }
        // The single-consumer chain: HAVING Filters, then one Project.
        let mut filters = Vec::new();
        let mut relation = aggregate;
        let project = loop {
            let consumer = match self.consumer_relations.get(&relation).map(Vec::as_slice) {
                Some([consumer]) if self.consumers.get(&relation) == Some(&1) => *consumer,
                _ => {
                    return Err(
                        "a collected geometry whose aggregate has no single Project consumer"
                            .to_owned(),
                    )
                }
            };
            match self.relations.get(&consumer).map(|r| &r.kind) {
                Some(BoundRelationKind::Filter { .. }) => filters.push(consumer),
                Some(BoundRelationKind::Project { .. }) => break consumer,
                _ => {
                    return Err(
                        "a collected geometry whose aggregate has no single Project consumer"
                            .to_owned(),
                    )
                }
            }
            relation = consumer;
        };
        let calls = self.hull_calls_of(&collected, &filters, project)?;
        Ok(HullMatch {
            region: HullRegion {
                collected: operands,
            },
            calls,
        })
    }

    /// Every read of a collected field must be `Area(ConvexHull(field))`,
    /// one of `project`'s items or inside a HAVING condition of `filters`,
    /// and `project` must read each collected field: (ConvexHull, Area) calls.
    fn hull_calls_of(
        &self,
        collected: &BTreeSet<FieldId>,
        filters: &[RelationId],
        project: RelationId,
    ) -> Result<Vec<OccurrenceId>, String> {
        let mut parent: BTreeMap<OccurrenceId, OccurrenceId> = BTreeMap::new();
        for expression in self.expressions.values() {
            if let BoundExprKind::Call { arguments, .. } = &expression.kind {
                for argument in arguments {
                    parent.insert(*argument, expression.id);
                }
            }
        }
        let Some(BoundRelationKind::Project { expressions, .. }) =
            self.relations.get(&project).map(|r| &r.kind)
        else {
            return Err("an unbound project".to_owned());
        };
        let mut conditions = Vec::new();
        for filter in filters {
            let Some(BoundRelationKind::Filter { condition, .. }) =
                self.relations.get(filter).map(|r| &r.kind)
            else {
                return Err("an unbound HAVING filter".to_owned());
            };
            conditions.push(*condition);
        }
        let projected = self.call_closure(expressions.clone());
        let having = self.call_closure(conditions);
        let only_as_hull_area = || {
            "a collected geometry is read other than as Area(ConvexHull(·)) by the Project \
             above or its HAVING"
                .to_owned()
        };
        let mut calls = Vec::new();
        let mut read_by_project = BTreeSet::new();
        for expression in self.expressions.values() {
            let BoundExprKind::Field { field } = expression.kind else {
                continue;
            };
            if !collected.contains(&field) {
                continue;
            }
            let hull = parent.get(&expression.id).copied();
            let area = hull.and_then(|hull| parent.get(&hull).copied());
            match (hull, area) {
                (Some(hull), Some(area))
                    if matches!(self.call(hull), Some((Operation::ConvexHull, [_])))
                        && matches!(self.call(area), Some((Operation::Area, [_])))
                        && (projected.contains(&area) || having.contains(&area)) =>
                {
                    if projected.contains(&area) {
                        read_by_project.insert(field);
                    }
                    calls.extend([hull, area]);
                }
                _ => return Err(only_as_hull_area()),
            }
        }
        if read_by_project != *collected {
            return Err(
                "a collected geometry's hull area is not read by the Project above".to_owned(),
            );
        }
        Ok(calls)
    }

    /// `roots` and every call argument below them.
    fn call_closure(&self, roots: Vec<OccurrenceId>) -> BTreeSet<OccurrenceId> {
        let mut reached = BTreeSet::new();
        let mut pending = roots;
        while let Some(occurrence) = pending.pop() {
            if reached.insert(occurrence) {
                if let Some((_, arguments)) = self.call(occurrence) {
                    pending.extend(arguments.iter().copied());
                }
            }
        }
        reached
    }
}
