// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::Candidate;
use crate::proj::crs::preparation::{exhausted, heap_fields, json_struct, HeapStorage, JsonSchema};
use serde::{Deserialize, Serialize};
use std::fmt;

json_struct! {
/// An enumerated candidate, identified by its name, pipeline, and grids.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CandidatePin {
    pub name: String,
    pub definition: String,
    pub grids: Vec<String>,
}
}

impl From<&Candidate> for CandidatePin {
    fn from(candidate: &Candidate) -> Self {
        Self {
            name: candidate.name.clone(),
            definition: candidate.definition.clone(),
            grids: candidate
                .grids
                .iter()
                .map(|grid| grid.name.clone())
                .collect(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "pin", rename_all = "snake_case")]
pub enum OperationPin {
    Candidate(CandidatePin),
    /// An operation authority code such as `EPSG:1173`. It matches only a
    /// candidate that carries exactly that identifier.
    Authority {
        code: String,
    },
}

impl JsonSchema for OperationPin {
    const BUFFERED: bool = true;
    fn error_context() -> crate::Result<usize> {
        CandidatePin::error_context()?
            .checked_add(
                concat!(
                    "internally tagged enum OperationPin ",
                    "`pin`, `candidate`, `authority`, `code`, "
                )
                .len(),
            )
            .ok_or_else(exhausted)
    }
}

heap_fields!(CandidatePin => name, definition, grids);
impl HeapStorage for OperationPin {
    fn heap_bytes(&self) -> crate::Result<usize> {
        match self {
            Self::Candidate(pin) => pin.heap_bytes(),
            Self::Authority { code } => code.heap_bytes(),
        }
    }
    fn clone_bytes(&self) -> crate::Result<usize> {
        match self {
            Self::Candidate(pin) => pin.clone_bytes(),
            Self::Authority { code } => code.clone_bytes(),
        }
    }
}

impl OperationPin {
    pub(super) fn matches(&self, candidate: &Candidate) -> bool {
        match self {
            Self::Candidate(pin) => {
                pin.name == candidate.name
                    && pin.definition == candidate.definition
                    && pin
                        .grids
                        .iter()
                        .map(String::as_str)
                        .eq(candidate.grids.iter().map(|grid| grid.name.as_str()))
            }
            Self::Authority { code } => candidate.identifier.as_deref() == Some(code.as_str()),
        }
    }
}

impl fmt::Display for OperationPin {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Candidate(pin) => write!(f, "candidate \"{}\"", pin.name),
            Self::Authority { code } => write!(f, "operation {code}"),
        }
    }
}
