// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::{
    grouped_request::GroupedRequestLimits,
    planning::physical::{
        capability::CapabilityLimits,
        ir::PhysicalLimits,
        select::{GeometryHints, ObservedFamilies, SelectOptions, UniqueKeys},
    },
};
use cugeo_geometry_plan::{CanonicalPlan, SchemaSnapshot, SemanticEnvironment};

use super::ResultGeometryEncoding;

/// Owned canonical meaning, its matching declarations/environment and neutral
/// execution options. Preparation verifies the identity before admission.
/// Sources remain borrowed from the caller's catalog through every attempt.
#[derive(Clone)]
pub struct BoundQuery {
    pub plan: CanonicalPlan,
    pub declarations: SchemaSnapshot,
    pub semantics: SemanticEnvironment,
    pub options: BoundQueryOptions,
    /// Values for this execution, excluded from canonical meaning and program identity.
    pub parameters: Vec<ParameterBinding>,
}

/// One execution's named, typed value. The canonical type includes nullability;
/// `None` supplies SQL NULL. Names and text are owned through admission.
#[derive(Clone, Debug)]
pub struct ParameterBinding {
    pub name: String,
    pub value_type: cugeo_geometry_plan::ValueType,
    pub value: Option<ParameterValue>,
}

#[derive(Clone, Debug)]
pub enum ParameterValue {
    Boolean(bool),
    Int32(i32),
    Int64(i64),
    /// IEEE binary64 bits, preserving NaNs and signed zero.
    Float64(u64),
    Text(String),
}

/// Physical limits and source facts used by preparation and recovery.
/// Observations may widen between attempts; declarations and meaning stay fixed.
#[derive(Clone, Debug, Default)]
pub struct BoundQueryOptions {
    pub physical_limits: PhysicalLimits,
    pub capability_limits: CapabilityLimits,
    pub request_limits: GroupedRequestLimits,
    pub select: SelectOptions,
    pub geometry_hints: GeometryHints,
    pub observed_families: ObservedFamilies,
    pub unique_keys: UniqueKeys,
    pub result_geometry_encoding: ResultGeometryEncoding,
}
