// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Data-binder interchange only. Evidence is never serialized inside a plan.
use crate::{dto::*, plan::EvaluationDomain};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(tag = "kind", deny_unknown_fields)]
pub enum Dependency {
    Input { name: String },
    Field { field: FieldId },
    Interpretation { field: FieldId, property: String },
    Pairing { name: String },
    Parameter { name: String },
    Host { token: String },
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", deny_unknown_fields)]
pub enum Subject {
    Field { field: FieldId },
    Expression { occurrence: OccurrenceId },
    Relation { relation: RelationId },
    Pairing { name: String },
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VersionDependency {
    pub dependency: Dependency,
    pub version: String,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BindingEvidence {
    pub subject: Subject,
    pub fact: String,
    pub contract: String,
    pub contract_version: u32,
    pub domain: EvaluationDomain,
    pub provenance: String,
    pub dependencies: Vec<VersionDependency>,
}
impl BindingEvidence {
    /// A contract helper, not a resource cache or validation of the asserted fact.
    pub fn versions_match(&self, current: &BTreeMap<Dependency, String>) -> bool {
        !self.dependencies.is_empty()
            && self
                .dependencies
                .iter()
                .all(|d| current.get(&d.dependency) == Some(&d.version))
    }
}
