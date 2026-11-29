// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Unit tests of the loaded-image runtime: chunk cursors, execution topology, host result export, type discovery, decode diagnostics and projected imports.
//!
//! The streamed family-replan regression needs decoder and diagnostic hooks
//! compiled only into unit tests. Other live GPU tests live under
//! `crates/execution/tests/`; prepared lifetime tests live in
//! `prepared::release_tests`.

#[allow(dead_code)]
#[path = "../../../tests/support/caller_device_pool.rs"]
pub(super) mod caller_device_pool;

mod decode_diagnostics;
mod host_export;
mod host_table;
mod projected_import;
pub(super) mod streamed_family_replan;
mod streamed_read_ahead;
mod streaming_and_budgets;
mod type_discovery;

use super::*;
use crate::data::c_abi::{
    CUGEO_GEOMETRY_CUDF_MAX_ROWS, CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64,
    CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY,
};
use crate::planning::physical::{
    capability::{CapabilityLimits, CountLowering, ImplementationIdentity},
    contract::ContractTarget,
    ir::PhysicalLimits,
    lower_with_options,
};
use crate::planning::GeometrySourceEncoding;
use cugeo_geometry_plan::{DataType, Family, Field, InputSchema, Shape, ValueType};
use cugeo_geometry_sql::{CompileOutcome, SqlCatalog, SqlLimits, SqlTable};
use std::collections::BTreeMap;
