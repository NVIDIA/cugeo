// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Metadata-only mirrors and validators for the cugeo-geometry-cudf C ABI.
//!
//! These values are descriptive. Identities and digests do not grant execution
//! authority, and these validators never dereference pointers carried by C
//! descriptors. Phase 3 owns live pointer, CUDA, and handle validation.

mod api;
#[cfg(test)]
mod capability_contract_tests;
mod codes;
mod contract_semantics;
mod data_structs;
mod host_export;
mod operation_semantics;
mod process_identity;
mod program;
#[cfg(test)]
mod q7_call_contract_tests;
mod read_binding;
#[cfg(test)]
mod read_record_tests;
mod semantics;
mod status_classes;
mod structs;
mod validate_calls;
mod validate_context;
mod validate_exact;
mod validate_execute;
#[cfg(feature = "cudf-request")]
pub(crate) use validate_execute::parameter_descriptors;
#[cfg(feature = "cudf-request")]
pub(crate) use validate_execute::validate_parameter_bindings;
mod validate_operations;
mod validate_primitives;
mod validate_program;
mod validate_records;
mod validate_tables;
mod validate_window;
mod window_semantics;

use super::{ContextIdentity, DataVersion, OwnerIdentity, SynchronizationToken};
use crate::planning::physical::{
    ir::{
        BoundaryDomain, ColumnarLayout, OrderingContract, PhysicalAggregateKind, PhysicalOperation,
        Residency,
    },
    PhysicalProgram,
};
use cugeo_geometry_plan::{
    BoundExprKind, BoundRelation, BoundRelationKind, BoundRoot, CanonicalPlan, DataType, Family,
    FieldLineage, Literal, PropertyState, ResultContract, Shape, ValueType,
};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    ffi::c_void,
    fmt,
    mem::size_of,
    ptr,
    sync::OnceLock,
    time::{SystemTime, UNIX_EPOCH},
};

pub use api::*;
pub use codes::*;
use contract_semantics::*;
pub use data_structs::*;
pub use host_export::*;
use operation_semantics::*;
pub use process_identity::*;
pub use program::*;
pub(crate) use semantics::*;
pub use status_classes::*;
pub use structs::*;
use validate_calls::*;
pub use validate_context::*;
use validate_exact::*;
pub use validate_execute::*;
use validate_operations::*;
pub use validate_primitives::decimal_value_bytes;
use validate_primitives::*;
pub use validate_program::*;
pub use validate_records::*;
pub use validate_tables::*;
use validate_window::*;
use window_semantics::*;
