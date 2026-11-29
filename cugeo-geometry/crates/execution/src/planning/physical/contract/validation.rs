// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

pub(super) fn validate_internal_requirement_profiles<'a>(
    requirements: impl IntoIterator<Item = &'a Requirement>,
) -> Result<(), ContractError> {
    let mut expected: Option<(&str, cugeo_geometry_plan::ContentDigest)> = None;
    for requirement in requirements {
        if let Some((profile, profile_digest)) = expected {
            if requirement.profile != profile || requirement.profile_digest != profile_digest {
                return Err(ContractError::internal(
                    ContractErrorCode::InvalidRequirement,
                    requirement.id.to_string(),
                    "all graph requirements must use one profile and content identity",
                ));
            }
        } else {
            expected = Some((&requirement.profile, requirement.profile_digest));
        }
    }
    Ok(())
}

pub(super) fn validate_authoritative_requirement_profiles(
    requirements: &[Requirement],
    profile: &str,
    profile_digest: cugeo_geometry_plan::ContentDigest,
) -> Result<(), ContractError> {
    if let Some(requirement) = requirements.iter().find(|requirement| {
        requirement.profile != profile || requirement.profile_digest != profile_digest
    }) {
        return Err(ContractError::internal(
            ContractErrorCode::InvalidRequirement,
            requirement.id.to_string(),
            "requirement profile and content identity do not match canonical plan authority",
        ));
    }
    Ok(())
}

pub(super) fn validate_domain(
    domain: &EvaluationDomain,
    index: &GraphIndex<'_>,
) -> Result<(), ContractError> {
    match domain {
        EvaluationDomain::Scalar => Ok(()),
        EvaluationDomain::Rows { relation } => index.require_relation(*relation).map(|_| ()),
        EvaluationDomain::JoinPairs { join, left, right } => {
            let join_relation = index.require_relation(*join)?;
            index.require_relation(*left)?;
            index.require_relation(*right)?;
            match join_relation.kind {
                BoundRelationKind::Join {
                    left: actual_left,
                    right: actual_right,
                    ..
                }
                | BoundRelationKind::KnnJoin {
                    left: actual_left,
                    right: actual_right,
                    ..
                } if actual_left == *left && actual_right == *right => Ok(()),
                _ => Err(ContractError::internal(
                    ContractErrorCode::InvalidDomain,
                    join.to_string(),
                    "JoinPairs domain does not match the canonical join relation",
                )),
            }
        }
        EvaluationDomain::Pair {
            left,
            right,
            policy,
        } => {
            if let Some(left) = left {
                index.require_relation(*left)?;
            }
            if let Some(right) = right {
                index.require_relation(*right)?;
            }
            if let cugeo_geometry_plan::PairPolicy::External { pairing } = policy {
                if index
                    .pairing
                    .is_none_or(|declaration| declaration.name != *pairing)
                {
                    return Err(ContractError::internal(
                        ContractErrorCode::InvalidDomain,
                        "pair domain",
                        "external pair policy does not match the graph pairing declaration",
                    ));
                }
            }
            Ok(())
        }
    }
}

pub(super) fn validate_row_identity(
    relation: &BoundRelation,
    index: &GraphIndex<'_>,
) -> Result<(), ContractError> {
    let valid = match (&relation.kind, &relation.row_identity) {
        (BoundRelationKind::Unit, RowIdentity::Unit { occurrence }) => *occurrence == relation.id,
        (
            BoundRelationKind::Read { input, .. },
            RowIdentity::Source {
                input: row_input,
                occurrence,
                ..
            },
        ) => input == row_input && *occurrence == relation.id,
        (
            BoundRelationKind::Project { input, .. }
            | BoundRelationKind::Filter { input, .. }
            | BoundRelationKind::Sort { input, .. }
            | BoundRelationKind::Window { input, .. }
            | BoundRelationKind::Limit { input, .. },
            RowIdentity::Preserve { input: row_input },
        ) => input == row_input,
        (
            BoundRelationKind::Join {
                left, right, join, ..
            },
            RowIdentity::Join {
                left: row_left,
                right: row_right,
                null_extended,
            },
        ) => {
            left == row_left
                && right == row_right
                && *null_extended
                    == matches!(join, JoinKind::Left | JoinKind::Right | JoinKind::Full)
        }
        (
            BoundRelationKind::KnnJoin { left, right, .. },
            RowIdentity::Join {
                left: row_left,
                right: row_right,
                null_extended,
            },
        ) => left == row_left && right == row_right && !null_extended,
        (
            BoundRelationKind::Aggregate { input, keys, .. },
            RowIdentity::Group {
                input: row_input,
                keys: row_keys,
            },
        ) => input == row_input && keys == row_keys,
        (BoundRelationKind::Scalarize { input }, RowIdentity::Scalarize { input: row_input }) => {
            input == row_input
        }
        _ => false,
    };
    if !valid {
        return Err(ContractError::internal(
            ContractErrorCode::InvalidRowIdentity,
            relation.id.to_string(),
            "row identity does not match the canonical relation operation",
        ));
    }
    match &relation.row_identity {
        RowIdentity::Preserve { input }
        | RowIdentity::Group { input, .. }
        | RowIdentity::Scalarize { input } => {
            index.require_relation(*input)?;
        }
        RowIdentity::Join { left, right, .. } => {
            index.require_relation(*left)?;
            index.require_relation(*right)?;
        }
        RowIdentity::Unit { .. } | RowIdentity::Source { .. } => {}
    }
    Ok(())
}

pub(super) fn add_edges(
    current: usize,
    additional: usize,
    limits: PhysicalLimits,
) -> Result<usize, ContractError> {
    let total = current
        .checked_add(additional)
        .ok_or_else(|| ContractError::limit("canonical graph", "edge count overflow"))?;
    if total > limits.edges() {
        return Err(ContractError::limit(
            "canonical graph",
            "edge count exceeds physical limit",
        ));
    }
    Ok(total)
}

pub(super) fn validate_acyclic<I: Copy + Ord + fmt::Display>(
    graph: &BTreeMap<I, Vec<I>>,
    subject: &str,
) -> Result<(), ContractError> {
    let mut indegree: BTreeMap<I, usize> = graph.keys().map(|id| (*id, 0)).collect();
    let mut dependants: BTreeMap<I, Vec<I>> = BTreeMap::new();
    for (node, dependencies) in graph {
        indegree.insert(*node, dependencies.len());
        for dependency in dependencies {
            dependants.entry(*dependency).or_default().push(*node);
        }
    }
    let mut ready: BTreeSet<_> = indegree
        .iter()
        .filter_map(|(id, degree)| (*degree == 0).then_some(*id))
        .collect();
    let mut visited = 0usize;
    while let Some(id) = ready.pop_first() {
        visited += 1;
        for dependant in dependants.get(&id).into_iter().flatten() {
            let degree = indegree
                .get_mut(dependant)
                .expect("validated dependency belongs to graph");
            *degree -= 1;
            if *degree == 0 {
                ready.insert(*dependant);
            }
        }
    }
    if visited != graph.len() {
        let first = indegree
            .into_iter()
            .find_map(|(id, degree)| (degree != 0).then_some(id))
            .expect("unvisited graph has a cycle");
        return Err(ContractError::internal(
            ContractErrorCode::Cycle,
            format!("{subject}:{first}"),
            "canonical dependency cycle",
        ));
    }
    Ok(())
}

pub(super) fn json_text_bytes(value: &impl serde::Serialize) -> Result<usize, ContractError> {
    let mut bytes = 0;
    value
        .serialize(&mut serde_json::Serializer::with_formatter(
            std::io::sink(),
            TextBytes(&mut bytes),
        ))
        .map_err(|error| {
            ContractError::internal(
                ContractErrorCode::Serialization,
                "contract inventory",
                error.to_string(),
            )
        })?;
    Ok(bytes)
}

struct TextBytes<'a>(&'a mut usize);
impl serde_json::ser::Formatter for TextBytes<'_> {
    fn write_string_fragment<W: ?Sized + std::io::Write>(
        &mut self,
        _: &mut W,
        value: &str,
    ) -> std::io::Result<()> {
        *self.0 += value.len();
        Ok(())
    }
    fn write_char_escape<W: ?Sized + std::io::Write>(
        &mut self,
        _: &mut W,
        _: serde_json::ser::CharEscape,
    ) -> std::io::Result<()> {
        *self.0 += 1;
        Ok(())
    }
}
