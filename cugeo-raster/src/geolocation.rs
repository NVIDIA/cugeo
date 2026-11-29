// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Borrowed ground-coordinate lattices; admission reads metadata only.
//! Coordinates retain their native values in the declared CRS units and chart.
//! No longitude normalization, inverse certification, or CUDA probing occurs.

use crate::memory::Residency;
use crate::raster::validate_element_layout;
use crate::{Crs, Error, Result};
use std::marker::PhantomData;
use std::mem::size_of_val;

mod cell;
#[cfg(feature = "cuda")]
mod cuda_native;
#[cfg(feature = "cuda")]
pub(crate) use cuda_native::order_producers;
mod cuda_plan;
mod file;
#[cfg(feature = "cuda")]
mod file_cuda;
pub use file::FileWarp;
#[cfg(feature = "cuda")]
pub(crate) mod planning_budget;
#[cfg(feature = "cuda")]
pub(crate) mod planning_cuda;
pub use cuda_plan::{CudaExecution, CudaIo, CudaMemory, CudaPlan, CudaPrepared, CudaReceipt};
#[cfg(not(feature = "cuda"))]
mod cuda_unavailable;
#[cfg(all(test, feature = "cuda"))]
include!("geolocation/cuda/mod.rs");
mod inverse;
#[cfg(test)]
mod inverse_analytic_tests;
mod native;
mod numeric;

pub use native::{HostInverseWorkspace, InversePlan};

/// Native-endian storage for ground coordinates, independent of imagery dtype.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CoordinateType {
    F32,
    F64,
}

impl CoordinateType {
    pub const fn size(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F64 => 8,
        }
    }
}

mod sealed {
    pub trait Sealed {}
    impl Sealed for f32 {}
    impl Sealed for f64 {}
}

/// A native coordinate sample: only Float32 and Float64 implement this trait.
pub trait CoordinateSample: sealed::Sealed {
    const COORDINATE_TYPE: CoordinateType;
}

impl CoordinateSample for f32 {
    const COORDINATE_TYPE: CoordinateType = CoordinateType::F32;
}
impl CoordinateSample for f64 {
    const COORDINATE_TYPE: CoordinateType = CoordinateType::F64;
}

/// Read-only `(row, column)` coordinates with positive, sample-aligned strides.
/// Samples may alias. No constructor reads nodes, including nonfinite nodes.
#[derive(Clone, Copy, Debug)]
pub struct CoordinateView<'a> {
    data: *const u8,
    extent_bytes: usize,
    shape: [usize; 2],
    strides_bytes: [usize; 2],
    dtype: CoordinateType,
    residency: Residency,
    owner: PhantomData<&'a [u8]>,
}

impl<'a> CoordinateView<'a> {
    /// Borrows host samples without copying; strides and extent are in bytes.
    /// The view cannot outlive or permit mutation of its slice.
    ///
    /// ```compile_fail
    /// use cugeo_raster::geolocation::CoordinateView;
    /// let view;
    /// {
    ///     let nodes = [1.0_f64];
    ///     view = CoordinateView::from_slice(&nodes, 1, 1, 8, 8).unwrap();
    /// }
    /// assert_eq!(view.shape(), [1, 1]);
    /// ```
    /// ```compile_fail
    /// use cugeo_raster::geolocation::CoordinateView;
    /// CoordinateView::from_slice(&[1_u16], 1, 1, 2, 2).unwrap();
    /// ```
    /// ```compile_fail
    /// use cugeo_raster::geolocation::CoordinateView;
    /// let mut nodes = [1.0_f32];
    /// let view = CoordinateView::from_slice(&nodes, 1, 1, 4, 4).unwrap();
    /// nodes[0] = 2.0;
    /// assert_eq!(view.shape(), [1, 1]);
    /// ```
    pub fn from_slice<T: CoordinateSample>(
        data: &'a [T],
        width: usize,
        height: usize,
        row_stride_bytes: usize,
        column_stride_bytes: usize,
    ) -> Result<Self> {
        // SAFETY: the typed shared slice proves alignment, extent and lifetime.
        unsafe {
            Self::from_raw(
                data.as_ptr().cast(),
                size_of_val(data),
                width,
                height,
                row_stride_bytes,
                column_stride_bytes,
                T::COORDINATE_TYPE,
                Residency::Host,
            )
        }
    }

    /// Borrows a logical-origin pointer and its accessible forward byte extent.
    /// Validation checks metadata only, without a CUDA allocation/context probe.
    ///
    /// # Safety
    /// The addressed native samples must be readable in `residency` for `'a`
    /// and unchanged while retained. Retain the allocation and any foreign owner
    /// through every consuming execution's completion. Device addresses must
    /// never be host-dereferenced; preparation/execution must check allocation,
    /// context and producer-stream compatibility before use. PinnedHost requires
    /// page-locked host memory. Admission establishes none of these runtime facts.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn from_raw(
        data: *const u8,
        extent_bytes: usize,
        width: usize,
        height: usize,
        row_stride_bytes: usize,
        column_stride_bytes: usize,
        dtype: CoordinateType,
        residency: Residency,
    ) -> Result<Self> {
        Self::validate_descriptor(
            data,
            extent_bytes,
            width,
            height,
            row_stride_bytes,
            column_stride_bytes,
            dtype,
        )?;
        Ok(Self {
            data,
            extent_bytes,
            shape: [height, width],
            strides_bytes: [row_stride_bytes, column_stride_bytes],
            dtype,
            residency,
            owner: PhantomData,
        })
    }

    /// Checks shape, alignment, positive strides and forward address range.
    /// Accepts host or device address metadata without accessing memory or
    /// establishing allocation, residency, context, stream or lifetime facts.
    #[allow(clippy::too_many_arguments)]
    pub fn validate_descriptor(
        data: *const u8,
        extent_bytes: usize,
        width: usize,
        height: usize,
        row_stride_bytes: usize,
        column_stride_bytes: usize,
        dtype: CoordinateType,
    ) -> Result<()> {
        validate_element_layout(
            data as usize,
            extent_bytes,
            width,
            height,
            1,
            row_stride_bytes,
            column_stride_bytes,
            dtype.size(),
            dtype.size(),
        )
    }

    pub const fn as_ptr(&self) -> *const u8 {
        self.data
    }
    pub const fn extent_bytes(&self) -> usize {
        self.extent_bytes
    }
    pub const fn shape(&self) -> [usize; 2] {
        self.shape
    }
    pub const fn strides_bytes(&self) -> [usize; 2] {
        self.strides_bytes
    }
    pub const fn dtype(&self) -> CoordinateType {
        self.dtype
    }
    pub const fn residency(&self) -> Residency {
        self.residency
    }
}

/// Explicit coordinate forms; separable axes are not expanded or copied.
/// X is easting/longitude and Y is northing/latitude in traditional GIS axis
/// order, independently of the CRS's native axis order.
/// GDAL 1xN X/Y imports use SeparableAxes; native one-row Dense is a paired scanline.
#[derive(Clone, Copy, Debug)]
pub enum Coordinates<'a> {
    /// X and Y have the same nonzero `(height, width)` shape.
    Dense {
        x: CoordinateView<'a>,
        y: CoordinateView<'a>,
    },
    /// X has shape `(1, Nx)` and Y `(1, Ny)`, defining an `Ny` by `Nx` lattice.
    SeparableAxes {
        x: CoordinateView<'a>,
        y: CoordinateView<'a>,
    },
}

/// Registration of nodes in source pixel-corner coordinates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegistrationConvention {
    PixelCorner,
    PixelCenter,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Registration {
    offsets: [f64; 2],
    steps: [f64; 2],
    convention: RegistrationConvention,
}

impl Registration {
    /// Offsets are finite source pixel/line values; independent steps must be
    /// finite and nonzero. Negative steps describe reversed axes.
    pub fn new(
        offsets: [f64; 2],
        steps: [f64; 2],
        convention: RegistrationConvention,
    ) -> Result<Self> {
        if offsets.iter().any(|v| !v.is_finite())
            || steps.iter().any(|v| !v.is_finite() || *v == 0.0)
        {
            return Err(Error::InvalidArgument(
                "geolocation offsets must be finite and steps finite and nonzero".into(),
            ));
        }
        Ok(Self {
            offsets,
            steps,
            convention,
        })
    }

    pub const fn offsets(&self) -> [f64; 2] {
        self.offsets
    }
    pub const fn steps(&self) -> [f64; 2] {
        self.steps
    }
    pub const fn convention(&self) -> RegistrationConvention {
        self.convention
    }

    /// Source `(pixel, line)` of a node: `OFFSET + STEP * (index + shift)`.
    /// The GDAL center shift is half a lattice step, independently per axis.
    /// This equation does not check bounds or promise a finite computed result.
    pub fn source_position(&self, column: usize, row: usize) -> [f64; 2] {
        let shift = match self.convention {
            RegistrationConvention::PixelCorner => 0.0,
            RegistrationConvention::PixelCenter => 0.5,
        };
        [
            self.offsets[0] + self.steps[0] * (column as f64 + shift),
            self.offsets[1] + self.steps[1] * (row as f64 + shift),
        ]
    }
}

/// Admitted borrowed geometry, independent of source imagery validity.
/// X is easting/longitude and Y is northing/latitude, matching GDAL geolocation
/// and the cugeo-proj always_xy boundary, independently of native CRS axis order.
/// CRS metadata and coordinate units/chart are preserved literally. No CRS
/// operation or node validity scan occurs. Nonfinite nodes cannot yield finite
/// inverses; admission does not certify invertibility, coverage or cell validity.
#[derive(Clone, Copy, Debug)]
pub struct GeolocationGrid<'a> {
    coordinates: Coordinates<'a>,
    source_shape: [usize; 2],
    node_shape: [usize; 2],
    crs: &'a Crs,
    registration: Registration,
    x_nodata: Option<f64>,
}

impl<'a> GeolocationGrid<'a> {
    /// Source dimensions and node dimensions are nonzero and need not match.
    /// One-node axes are admitted without promising an inverse. Shape errors
    /// return InvalidArgument; span/stride/address errors return Buffer;
    /// node-count overflow returns ResourceLimit.
    /// `x_nodata` retains GDAL's X-only exact-equality declaration unchanged,
    /// including NaN (which does not compare equal). There is no Y nodata rule
    /// or additional node bitmap. Each view retains its own dtype/residency.
    pub fn new(
        coordinates: Coordinates<'a>,
        source_width: usize,
        source_height: usize,
        crs: &'a Crs,
        registration: Registration,
        x_nodata: Option<f64>,
    ) -> Result<Self> {
        if source_width == 0 || source_height == 0 {
            return Err(Error::InvalidArgument(
                "source raster dimensions must be nonzero".into(),
            ));
        }
        let node_shape = match coordinates {
            Coordinates::Dense { x, y } if x.shape == y.shape => x.shape,
            Coordinates::SeparableAxes { x, y } if x.shape[0] == 1 && y.shape[0] == 1 => {
                [y.shape[1], x.shape[1]]
            }
            _ => {
                return Err(Error::InvalidArgument(
                    "geolocation coordinate shapes do not match their declared form".into(),
                ))
            }
        };
        node_shape[0].checked_mul(node_shape[1]).ok_or_else(|| {
            Error::ResourceLimit("geolocation node count overflows size_t".into())
        })?;
        Ok(Self {
            coordinates,
            source_shape: [source_height, source_width],
            node_shape,
            crs,
            registration,
            x_nodata,
        })
    }

    /// Rasterio array-pair registration: equal HW shapes, zero offsets,
    /// source-dimension/array-dimension steps and corner convention. A pair
    /// with one row supplies separable X/Y axes; explicit Dense retains its
    /// one-row meaning. Fields retain independent storage, dtype and residency.
    pub fn from_pair(
        x: CoordinateView<'a>,
        y: CoordinateView<'a>,
        source_width: usize,
        source_height: usize,
        crs: &'a Crs,
    ) -> Result<Self> {
        if x.shape() != y.shape() {
            return Err(Error::InvalidArgument(
                "geolocation pair shapes differ".into(),
            ));
        }
        let [height, width] = x.shape();
        let registration = Registration::new(
            [0.; 2],
            [
                source_width as f64 / width as f64,
                source_height as f64 / height as f64,
            ],
            RegistrationConvention::PixelCorner,
        )?;
        let coordinates = if height == 1 {
            Coordinates::SeparableAxes { x, y }
        } else {
            Coordinates::Dense { x, y }
        };
        Self::new(
            coordinates,
            source_width,
            source_height,
            crs,
            registration,
            None,
        )
    }

    pub const fn coordinates(&self) -> Coordinates<'a> {
        self.coordinates
    }
    pub const fn source_shape(&self) -> [usize; 2] {
        self.source_shape
    }
    pub const fn node_shape(&self) -> [usize; 2] {
        self.node_shape
    }
    pub const fn crs(&self) -> &'a Crs {
        self.crs
    }
    pub const fn registration(&self) -> Registration {
        self.registration
    }
    pub const fn x_nodata(&self) -> Option<f64> {
        self.x_nodata
    }
    /// Geometry-only suggested output, independent of pixel eligibility. Geometry
    /// fields are uploaded or read on the caller's CUDA context and resolved
    /// stream; every supplied nonnull producer event is waited on. Completes
    /// synchronously and returns the grid plus actual preparation/query facts.
    /// The budget bounds transient planning buffers and arithmetic, excluding
    /// explicit coordinate uploads and driver-managed kernel local backing.
    /// Borrowed fields remain immutable after declared production through return.
    /// Unsupported numerical/domain cases fail before publishing a grid.
    pub fn suggested_output(
        &self,
        destination_crs: &str,
        request: crate::raster_grid::GridOverride,
        context: usize,
        stream: usize,
        workspace_budget_bytes: usize,
        producer_events: &[usize],
    ) -> Result<(crate::GeoGrid, serde_json::Value)> {
        #[cfg(feature = "cuda")]
        {
            let mut planning = planning_cuda::Planning::new(
                *self,
                context,
                workspace_budget_bytes,
                stream,
                producer_events,
            )?;
            planning.prepare_inverse()?;
            let grid = planning.suggested_output(destination_crs, request)?;
            Ok((grid, planning.memory()?))
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (
                destination_crs,
                request,
                context,
                stream,
                workspace_budget_bytes,
                producer_events,
            );
            Err(Error::Unsupported(
                "missing capability: geolocation CUDA feature is not built".into(),
            ))
        }
    }

    /// Geometry-only suggestion with workspace chosen from current free device
    /// memory and the native work/occupancy limits. Optional seed storage falls
    /// back to reconstruction; actual inability to hold a minimum wave fails.
    /// Ownership, producer events and completion match `suggested_output`.
    pub fn suggested_output_auto(
        &self,
        destination_crs: &str,
        request: crate::raster_grid::GridOverride,
        context: usize,
        stream: usize,
        producer_events: &[usize],
    ) -> Result<(crate::GeoGrid, serde_json::Value)> {
        #[cfg(feature = "cuda")]
        {
            let mut planning =
                planning_cuda::Planning::new_auto(*self, context, stream, producer_events)?;
            planning.prepare_inverse()?;
            let grid = planning.suggested_output(destination_crs, request)?;
            Ok((grid, planning.memory()?))
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (destination_crs, request, context, stream, producer_events);
            Err(Error::Unsupported(
                "missing capability: geolocation CUDA feature is not built".into(),
            ))
        }
    }

    /// Minimum transient planning payload for one arithmetic worker and one
    /// coordinate row. Reads private layout metadata without accessing nodes or
    /// requiring a CUDA context. A feature-off build returns Unsupported.
    pub fn minimum_planning_workspace_bytes() -> Result<usize> {
        #[cfg(feature = "cuda")]
        {
            planning_cuda::Planning::minimum_workspace_bytes()
        }
        #[cfg(not(feature = "cuda"))]
        {
            Err(Error::Unsupported(
                "missing capability: geolocation CUDA feature is not built".into(),
            ))
        }
    }
}
