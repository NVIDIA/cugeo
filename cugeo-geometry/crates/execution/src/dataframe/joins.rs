// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::{DataFrameError as E, Result};
use crate::engine::EngineJoin;
use cugeo_geometry_plan::catalog::Operation;

/// Spatial join options. Parsing is CUDA-free; recognized unsupported options
/// are capability refusals, while unknown values and malformed suffixes are invalid.
#[derive(Clone, Debug)]
pub struct JoinOptions {
    pub(super) how: EngineJoin,
    pub(super) predicate: Operation,
    pub(super) lsuffix: String,
    pub(super) rsuffix: String,
}
impl JoinOptions {
    /// # Errors
    /// Returns `InvalidOption` for invalid join/predicate/suffix values, a missing
    /// capability error for recognized unsupported options, or a payload-limit error.
    pub fn new(how: &str, predicate: &str, lsuffix: &str, rsuffix: &str) -> Result<Self> {
        for (option, value) in [("lsuffix", lsuffix), ("rsuffix", rsuffix)] {
            if value.is_empty() || value.contains('\0') {
                return Err(E::InvalidOption {
                    option,
                    value: value.into(),
                });
            }
        }
        if lsuffix
            .len()
            .checked_add(rsuffix.len())
            .is_none_or(|bytes| {
                bytes > cugeo_geometry_plan::CompilerLimits::default().payload_bytes
            })
        {
            return Err(E::LimitExceeded("payload"));
        }
        let invalid = |option, value: &str| E::InvalidOption {
            option,
            value: value.into(),
        };
        let missing = |option, value: &str| E::MissingCapability {
            option,
            value: value.into(),
        };
        let how_kind = match how {
            "inner" => Some(EngineJoin::Inner),
            "left" => Some(EngineJoin::Left),
            "right" | "full" => None,
            _ => return Err(invalid("how", how)),
        };
        let predicate_operation = match predicate {
            "intersects" => Some(Operation::Intersects),
            "contains" => Some(Operation::Contains),
            "within" => Some(Operation::Within),
            "covers" => Some(Operation::Covers),
            "covered_by" => Some(Operation::CoveredBy),
            "touches" => Some(Operation::Touches),
            "dwithin" => None,
            _ => return Err(invalid("predicate", predicate)),
        };
        Ok(Self {
            how: how_kind.ok_or_else(|| missing("how", how))?,
            predicate: predicate_operation.ok_or_else(|| missing("predicate", predicate))?,
            lsuffix: lsuffix.into(),
            rsuffix: rsuffix.into(),
        })
    }
}
