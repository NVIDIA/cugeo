// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The linear-time canonical dependency index shared by lowering and
//! verification.

use super::contract::RequiredSubject;
use cugeo_geometry_plan::{
    evidence::Subject, BoundExprKind, BoundRelationKind, BoundRoot, CanonicalPlan,
    EvaluationDomain, Guard, OccurrenceId, RelationId,
};
use std::collections::{BTreeMap, BTreeSet};

/// Linear-time canonical dependency index shared by lowering and verification.
/// Building it once avoids rescanning canonical vectors for every stage.
pub(in crate::planning::physical) struct CanonicalDependencyIndex {
    dependencies: BTreeMap<RequiredSubject, BTreeSet<RequiredSubject>>,
}

impl CanonicalDependencyIndex {
    pub(in crate::planning::physical) fn new(plan: &CanonicalPlan) -> Self {
        let graph = plan.graph();
        let mut indexed = BTreeMap::new();
        let add_domain =
            |domain: &EvaluationDomain, values: &mut BTreeSet<RequiredSubject>| match domain {
                EvaluationDomain::Scalar => {}
                EvaluationDomain::Rows { relation } => {
                    values.insert(RequiredSubject::Relation(*relation));
                }
                EvaluationDomain::JoinPairs { left, right, .. } => {
                    values.insert(RequiredSubject::Relation(*left));
                    values.insert(RequiredSubject::Relation(*right));
                }
                EvaluationDomain::Pair { left, right, .. } => {
                    values.extend(
                        left.iter()
                            .chain(right.iter())
                            .copied()
                            .map(RequiredSubject::Relation),
                    );
                }
            };

        let mut relation_requirements: BTreeMap<RelationId, BTreeSet<RequiredSubject>> =
            BTreeMap::new();
        let mut occurrence_requirements: BTreeMap<OccurrenceId, BTreeSet<RequiredSubject>> =
            BTreeMap::new();
        let fused_sorts = graph
            .relations
            .iter()
            .filter_map(|relation| match relation.kind {
                BoundRelationKind::Limit { input, .. } => graph
                    .relations
                    .iter()
                    .find(|candidate| candidate.id == input)
                    .filter(|candidate| matches!(candidate.kind, BoundRelationKind::Sort { .. }))
                    .map(|_| input),
                _ => None,
            })
            .collect::<BTreeSet<_>>();
        for requirement in &graph.requirements {
            let subject = RequiredSubject::Requirement(requirement.id);
            let mut dependencies = BTreeSet::new();
            add_domain(&requirement.domain, &mut dependencies);
            if let Guard::OperandsNonNull { operands } = &requirement.guard {
                dependencies.extend(operands.iter().copied().map(RequiredSubject::Occurrence));
            }
            if let Some(occurrence) = requirement.occurrence {
                occurrence_requirements
                    .entry(occurrence)
                    .or_default()
                    .insert(subject);
            } else if let Subject::Relation { relation } = &requirement.subject {
                relation_requirements
                    .entry(*relation)
                    .or_default()
                    .insert(subject);
                dependencies.remove(&RequiredSubject::Relation(*relation));
            }
            dependencies.remove(&subject);
            indexed.insert(subject, dependencies);
        }

        for relation in &graph.relations {
            let subject = RequiredSubject::Relation(relation.id);
            let mut dependencies = BTreeSet::new();
            match &relation.kind {
                BoundRelationKind::Unit | BoundRelationKind::Read { .. } => {}
                BoundRelationKind::Window { .. } => {
                    dependencies.extend(
                        relation
                            .kind
                            .inputs()
                            .into_iter()
                            .map(RequiredSubject::Relation),
                    );
                    dependencies.extend(
                        relation
                            .kind
                            .occurrences()
                            .into_iter()
                            .map(RequiredSubject::Occurrence),
                    );
                }
                BoundRelationKind::Project { input, expressions } => {
                    dependencies.insert(RequiredSubject::Relation(*input));
                    dependencies
                        .extend(expressions.iter().copied().map(RequiredSubject::Occurrence));
                }
                BoundRelationKind::Filter { input, condition } => {
                    dependencies.insert(RequiredSubject::Relation(*input));
                    dependencies.insert(RequiredSubject::Occurrence(*condition));
                }
                BoundRelationKind::Join {
                    left,
                    right,
                    condition,
                    ..
                } => {
                    dependencies.insert(RequiredSubject::Relation(*left));
                    dependencies.insert(RequiredSubject::Relation(*right));
                    dependencies.insert(RequiredSubject::Occurrence(*condition));
                }
                BoundRelationKind::KnnJoin {
                    left,
                    right,
                    query,
                    target,
                    ..
                } => {
                    dependencies.insert(RequiredSubject::Relation(*left));
                    dependencies.insert(RequiredSubject::Relation(*right));
                    dependencies.insert(RequiredSubject::Occurrence(*query));
                    dependencies.insert(RequiredSubject::Occurrence(*target));
                }
                BoundRelationKind::Aggregate {
                    input,
                    keys,
                    aggregates,
                } => {
                    dependencies.insert(RequiredSubject::Relation(*input));
                    dependencies.extend(keys.iter().copied().map(RequiredSubject::Occurrence));
                    dependencies.extend(
                        aggregates
                            .iter()
                            .filter_map(|aggregate| aggregate.argument)
                            .map(RequiredSubject::Occurrence),
                    );
                }
                BoundRelationKind::Sort { input, keys } => {
                    if fused_sorts.contains(&relation.id) {
                        continue;
                    }
                    dependencies.insert(RequiredSubject::Relation(*input));
                    dependencies.extend(
                        keys.iter()
                            .map(|key| RequiredSubject::Occurrence(key.expression)),
                    );
                }
                BoundRelationKind::Limit {
                    input: limit_input, ..
                } => {
                    let input_relation = graph
                        .relations
                        .iter()
                        .find(|candidate| candidate.id == *limit_input)
                        .expect("canonical Sort input was validated");
                    if let BoundRelationKind::Sort { input, keys } = &input_relation.kind {
                        dependencies.insert(RequiredSubject::Relation(*input));
                        dependencies.extend(
                            keys.iter()
                                .map(|key| RequiredSubject::Occurrence(key.expression)),
                        );
                    } else {
                        dependencies.insert(RequiredSubject::Relation(*limit_input));
                    }
                }
                BoundRelationKind::Scalarize { input } => {
                    dependencies.insert(RequiredSubject::Relation(*input));
                }
            }
            if let Some(requirements) = relation_requirements.get(&relation.id) {
                dependencies.extend(requirements);
            }
            dependencies.remove(&subject);
            indexed.insert(subject, dependencies);
        }

        for expression in &graph.expressions {
            let subject = RequiredSubject::Occurrence(expression.id);
            let mut dependencies = BTreeSet::new();
            add_domain(&expression.domain, &mut dependencies);
            if let BoundExprKind::Call { arguments, .. } = &expression.kind {
                dependencies.extend(arguments.iter().copied().map(RequiredSubject::Occurrence));
            }
            if let Some(requirements) = occurrence_requirements.get(&expression.id) {
                dependencies.extend(requirements);
            }
            dependencies.remove(&subject);
            indexed.insert(subject, dependencies);
        }

        let mut result_dependencies = BTreeSet::new();
        match &graph.root {
            BoundRoot::Relation { relation } => {
                result_dependencies.insert(RequiredSubject::Relation(*relation));
            }
            BoundRoot::Evaluate { expression, .. } => {
                result_dependencies.insert(RequiredSubject::Occurrence(*expression));
            }
        }
        result_dependencies.extend(
            graph
                .requirements
                .iter()
                .map(|requirement| RequiredSubject::Requirement(requirement.id)),
        );
        indexed.insert(RequiredSubject::Result, result_dependencies);

        Self {
            dependencies: indexed,
        }
    }

    pub(in crate::planning::physical) fn dependencies(
        &self,
        subject: RequiredSubject,
    ) -> &BTreeSet<RequiredSubject> {
        self.dependencies
            .get(&subject)
            .expect("validated canonical subject has a dependency entry")
    }
}
