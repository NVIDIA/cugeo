// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[cfg(feature = "cudf-request")]
use cugeo_geometry_execution::native_projection_request::projection_implementation_identity;
use cugeo_geometry_execution::{
    data::{
        c_abi::*, BoundColumn, BoundInput, BoundTable, CugeoGeometryCudfOwnedInputDesc,
        HostColumnValues, HostValidity, InputId, RowDomain,
    },
    engine::{EngineBuilder, EngineCount, EngineJoin},
    planning::physical::{
        capability::{CapabilityLimits, ImplementationIdentity},
        contract::ContractTarget,
        ir::PhysicalLimits,
        lower_with_options,
    },
};
use cugeo_geometry_plan::{
    catalog::Operation, BindingOutcome, CompilerLimits, Family, Field, FieldId, InputSchema,
    Literal, NullConversion, PairPolicy, SchemaSnapshot, SemanticEnvironment, Shape, TimeUnit,
    ValueType,
};
#[cfg(feature = "cudf-request")]
use cugeo_geometry_sql::{SqlCatalog, SqlTable};
use libloading::Library;
use serde::Serialize;
use sha2::{Digest, Sha256};
#[cfg(feature = "cudf-request")]
use std::collections::BTreeSet;
use std::{
    collections::BTreeMap,
    env,
    ffi::{c_char, c_void, CStr},
    mem::size_of,
    panic::{self, AssertUnwindSafe},
    path::PathBuf,
    ptr,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc, Barrier,
    },
};

#[cfg_attr(not(feature = "cudf-request"), allow(dead_code))]
mod phase4_exploration_common;

#[path = "../support/context_allocator.rs"]
mod context_allocator;
#[path = "../support/stage_programs.rs"]
mod stage_programs;

#[path = "../support/cuda_driver.rs"]
mod cuda_driver;
#[path = "../support/cugeo_geometry_cudf_abi.rs"]
mod cugeo_geometry_cudf_abi;
#[path = "../support/native_api.rs"]
mod native_api;
#[path = "../support/parity_fixtures.rs"]
mod parity_fixtures;
#[path = "../support/parity_support.rs"]
mod parity_support;

use cuda_driver::*;
use cugeo_geometry_cudf_abi::*;
use native_api::*;
use parity_fixtures::*;
use parity_support::*;
// The glob of `data::c_abi` also names a `CugeoGeometryCudaContext`; the tests use this mirror's.
use cugeo_geometry_cudf_abi::CugeoGeometryCudaContext;
use stage_programs::{assert_normalized_record_digest, one_operation_stages};

#[cfg(feature = "cudf-request")]
mod flatgeobuf_public;

include!("cugeo_geometry_cudf_parity_contracts.inc");
include!("cugeo_geometry_cudf_parity_admission.inc");
include!("cugeo_geometry_cudf_transform_live.inc");
include!("cugeo_geometry_cudf_projection_live.inc");
include!("cugeo_geometry_cudf_direct_projection_live.inc");
#[cfg(feature = "cudf-request")]
include!("cugeo_geometry_cudf_grouped_live.inc");
#[cfg(feature = "cudf-request")]
include!("cugeo_geometry_cudf_grouped_run_live.inc");
include!("cugeo_geometry_cudf_geometry_is_null_live.inc");
#[cfg(feature = "cudf-request")]
include!("cugeo_geometry_cudf_equality_live.inc");
#[cfg(feature = "cudf-request")]
include!("cugeo_geometry_cudf_equality_run_live.inc");
#[cfg(feature = "cudf-request")]
include!("cugeo_geometry_cudf_logic_live.inc");
#[cfg(feature = "cudf-request")]
include!("cugeo_geometry_cudf_to_int64_live.inc");
