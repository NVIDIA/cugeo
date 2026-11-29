// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Backend-neutral identities and residency descriptions.
//!
//! These types describe immutable data without loading a native backend.
//! Opaque identities deliberately have no wire decoder: serialized descriptions
//! cannot manufacture ownership or freshness authority.

#[cfg(feature = "arrow-c-data")]
pub mod arrow;
pub mod c_abi;
mod column;
mod cugeo_geometry_cudf_table;
mod geometry;
mod identity;
mod input;
mod residency;
mod snapshot;
mod table;
mod validity;

pub use column::{BoundColumn, HostColumnValues};
pub use cugeo_geometry_cudf_table::CugeoGeometryCudfOwnedInputDesc;
pub use geometry::{
    BoundGeometryColumn, GeometryBindingCode, GeometryBindingError, GeometrySourceKind,
    GeometrySourceVersion, GeometryValues,
};
pub use identity::{
    DataVersion, IdentityError, IdentityErrorCode, OwnerIdentity, RowDomain, RowDomainOwner,
    MAX_CANONICAL_TOKEN_BYTES,
};
pub use input::{BoundInput, BoundInputCode, BoundInputColumn, BoundInputError};
pub use residency::{
    ContextIdentity, DataResidency, DeviceIdentity, ProducerSynchronization, SynchronizationState,
    SynchronizationToken,
};
pub use snapshot::{BindingSnapshot, BindingSnapshotCode, BindingSnapshotError, TableSnapshot};
pub use table::{BoundTable, InputId, TableBindingCode, TableBindingError};
pub use validity::HostValidity;
