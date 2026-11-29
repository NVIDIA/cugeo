// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! External atmospheric tables and caller-owned CUDA radiometry.
//! Raster fields require disjoint writable samples and forbidden input/output
//! overlap, including pending work, as caller preconditions without alias checks.

#[cfg(feature = "cuda")]
mod device;
mod lut;
#[cfg(feature = "cuda")]
pub use device::{
    encode_l2a_cuda, l1b_to_reflectance_cuda, normalize_terms_cuda, sample_lut_cuda,
    toa_to_surface_cuda, upload_lut_cuda,
};
pub use lut::{Sen2CorLut, LATTICE_FLOATS, VISIBILITY_KM};

mod visibility;
#[cfg(feature = "cuda")]
pub use visibility::retrieve_visibility_cuda;
pub use visibility::{visibility_workspace_bytes, VisibilityStatistics};

mod correction;
#[cfg(feature = "cuda")]
pub use correction::{
    correct_surface_cuda, quality_validity_cuda, terrain_coefficients_cuda,
    terrain_illumination_cuda,
};
pub use correction::{correction_workspace_bytes, SurfaceCorrection};

mod geometry;
pub use geometry::{
    MeanViewingAngle, NodalViewingAngle, SolarAngleGrid, SurfaceAngleMetadata, SurfaceGeometryGrid,
    SurfaceGeometryPlan, SurfaceViewing, ViewingAngleGrid,
};
mod geometry_terrain;
pub(crate) use geometry_terrain::DemIdentity;
pub use geometry_terrain::{SurfaceDem, SurfaceDemInterpolation, SurfaceHeightDatum};
#[cfg(feature = "cuda")]
mod geometry_cuda;
#[cfg(feature = "cuda")]
pub(crate) use geometry_cuda::SurfaceDemUpload;
#[cfg(feature = "cuda")]
pub use geometry_cuda::{compose_surface_geometry_cuda, SurfaceGeometryPrepared};

mod source;
#[cfg(feature = "cuda")]
pub use source::source_illumination_cuda;
pub use source::{source_field_workspace_bytes, source_illumination_workspace_bytes};

#[cfg(feature = "cuda")]
mod source_fields;
#[cfg(feature = "cuda")]
pub use source_fields::SurfaceFieldSampler;

mod atmospheric_lut;
pub use atmospheric_lut::AtmosphericLut;
#[cfg(feature = "cuda")]
mod atmospheric_lut_cuda;
#[cfg(feature = "cuda")]
pub use atmospheric_lut_cuda::AtmosphericLutPrepared;

#[cfg(feature = "cuda")]
mod native_math;
#[cfg(feature = "cuda")]
pub use native_math::toa_to_surface_native_cuda;
