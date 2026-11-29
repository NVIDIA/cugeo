// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A paged input must be materialized before a consumer revisits its rows.
//! An EQUI_JOIN materializes the right input only when both sides page; the
//! whole relation then occupies device memory. Unresolved families can require
//! both sides resident. Native `classify_stages` in
//! `backends/cudf/src/stage_plan/stage_roles.cpp` mirrors this decision.

use super::analysis::Analysis;
use super::joins::JoinStatus;
use super::knn::KnnStatus;
use super::solver::Fam;
use cugeo_geometry_plan::{BoundRelationKind, RelationId};
use std::collections::BTreeSet;

impl Analysis<'_> {
    /// The relations some join consumer needs resident that still carry
    /// PAIRS under the current materializations.
    pub(super) fn wanted_materializations(&self) -> BTreeSet<RelationId> {
        let mut wanted = BTreeSet::new();
        let paged = |relation: RelationId| self.carries_pairs(relation);
        for (join, status) in &self.joins {
            match status {
                JoinStatus::Computed {
                    region_input: Some(region_input),
                    ..
                } => {
                    if paged(*region_input) {
                        wanted.insert(*region_input);
                    }
                }
                JoinStatus::Computed {
                    region_input: None, ..
                } => {
                    if let Some(BoundRelationKind::Join { left, right, .. }) =
                        self.relations.get(join).map(|relation| &relation.kind)
                    {
                        if paged(*left) && paged(*right) {
                            wanted.insert(*right);
                        }
                    }
                }
                JoinStatus::Spatial(roles) => {
                    if paged(roles.region_input) {
                        wanted.insert(roles.region_input);
                    }
                }
                JoinStatus::Observed(observed) => {
                    let [left, right] = observed.inputs;
                    let family = |input: RelationId, under: bool| {
                        (0..2)
                            .find(|operand| {
                                self.reads_under(input, observed.reads[*operand]) == under
                            })
                            .and_then(|operand| self.families.get(&observed.columns[operand]))
                    };
                    // Whether `input` may move against the other side
                    // resident: the stage pairs a moving Point side, or
                    // moving region rows probing a resident region index,
                    // but not moving regions against resident Points.
                    let may_move = |input: RelationId| {
                        observed.family.is_some()
                            || family(input, true) == Some(&Fam::Point)
                            || family(input, false) == Some(&Fam::Region)
                    };
                    match (paged(left), paged(right)) {
                        (true, true) if may_move(left) => {
                            wanted.insert(right);
                        }
                        (true, true) if may_move(right) => {
                            wanted.insert(left);
                        }
                        (true, true) => wanted.extend([left, right]),
                        (true, false) | (false, true) => {
                            let input = if paged(left) { left } else { right };
                            if !may_move(input) {
                                wanted.insert(input);
                            }
                        }
                        (false, false) => {}
                    }
                }
                JoinStatus::Equi(roles) => {
                    if paged(roles.left) && paged(roles.right) {
                        wanted.insert(roles.right);
                    }
                }
                JoinStatus::Constant => {
                    if let Some((_, broadcast)) = self
                        .constant_join_sides(*join)
                        .filter(|(_, side)| paged(*side))
                    {
                        wanted.insert(broadcast);
                    }
                }
                JoinStatus::NotExecutable(..) => {}
            }
        }
        for status in self.knn.values() {
            if let KnnStatus::Claimed(roles) = status {
                if paged(roles.target_input) {
                    wanted.insert(roles.target_input);
                }
            }
        }
        wanted
    }
}
