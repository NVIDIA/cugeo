// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Operation meaning: binding, Normalize, canonical plans and their contracts.

#[path = "../common/mod.rs"]
mod common;

mod acceptance;
mod artifacts;
mod boundary_regressions;
mod breadth;
mod case_geometry;
mod coalesce;
mod constant_casts;
mod diagnostics;
mod geography;
mod gis_contracts;
mod input_requirements;
mod normalize;
mod profiles;
mod projection_consumers;
mod projection_demand;
mod reference;
mod semi_anti_joins;
mod sql_contracts;

mod srid_label;

mod payload_budget;
mod scalar_policy;
mod transform;

mod buffer;
mod union_aggregate;
