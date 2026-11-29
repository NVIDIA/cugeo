// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::device::{device, upload_buffer, validate, Field};
use super::geometry::{SurfaceGeometryPlan, SurfaceViewing};
use super::geometry_terrain::SurfaceDemInterpolation;
use crate::cugeo_proj::coordinates::{CoordinateExecution, CoordinateStage};
use crate::geolocation::{CoordinateType, CoordinateView};
use crate::layout_cuda::CudaBipAllocation;
use crate::memory::Residency;
use crate::memory::{RasterView, RasterViewMut};
use crate::{cuda, proj_abi};
use crate::{DataType, Error, Result};
use std::ffi::{c_int, c_void};
use std::mem::size_of;
use std::sync::{Arc, Mutex};

/// Immutable orthometric device nodes plus their host snapshot and producer event.
/// Executions retain an Arc lease and complete before releasing it. Bytes count
/// the CUDA allocation extent; driver allocator backing is excluded.
pub(crate) struct SurfaceDemUpload {
    ready: Mutex<cuda::CudaEvent>,
    allocation: CudaBipAllocation,
    bytes: usize,
    dem: Arc<super::geometry_terrain::SurfaceDem>,
}
// Events are used only under the mutex in their recorded current context;
// destruction activates that context. The node allocation is immutable.
unsafe impl Send for SurfaceDemUpload {}
unsafe impl Sync for SurfaceDemUpload {}
impl SurfaceDemUpload {
    pub(crate) fn new(
        dem: Arc<super::geometry_terrain::SurfaceDem>,
        context: usize,
        stream: usize,
    ) -> Result<Arc<Self>> {
        cuda::require_stream(context, stream)?;
        let allocation = upload_buffer(
            dem.values.as_ptr().cast(),
            dem.values.len() * 8,
            DataType::U8,
            context,
            stream,
        )?;
        let mut base = 0;
        let mut bytes = 0;
        cuda::check(
            unsafe { cuMemGetAddressRange_v2(&mut base, &mut bytes, allocation.as_ptr() as u64) },
            "query DEM allocation extent",
        )?;
        if base != allocation.as_ptr() as u64 || bytes < allocation.plan().requested_bytes() {
            return Err(Error::Internal("invalid DEM allocation extent".into()));
        }
        let mut ready = cuda::CudaEvent::create(context, "create DEM producer event")?;
        ready.record(stream, "record DEM producer readiness")?;
        Ok(Arc::new(Self {
            ready: Mutex::new(ready),
            allocation,
            bytes,
            dem,
        }))
    }
    pub(crate) fn nbytes(&self) -> usize {
        self.bytes
    }
    fn wait(&self, stream: usize) -> Result<()> {
        self.ready
            .lock()
            .map_err(|_| Error::Internal("DEM event owner poisoned".into()))?
            .wait_on_stream(stream, "wait for orthometric DEM upload")
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ViewingGrid {
    nodes: *const f32,
    width: usize,
    height: usize,
    registration: [f64; 4],
}
#[repr(C)]
struct Parameters {
    outputs: [Field; 6],
    longitude: Field,
    latitude: Field,
    solar_zenith: *const f32,
    solar_azimuth: *const f32,
    terrain: *const f64,
    x: *mut f64,
    y: *mut f64,
    lon: *mut f64,
    lat: *mut f64,
    dem_x: *mut f64,
    dem_y: *mut f64,
    convergence: *mut f64,
    coordinate_status: *mut u8,
    solar_status: *mut u8,
    dem_status: *mut u8,
    width: usize,
    height: usize,
    origin_x: usize,
    origin_y: usize,
    solar_width: usize,
    solar_height: usize,
    dem_width: usize,
    dem_height: usize,
    destination: [f64; 6],
    solar: [f64; 4],
    dem: [f64; 6],
    view_azimuth: f64,
    irradiance_factor: f64,
    source_registration: [f64; 4],
    cubic: u32,
    source_coordinates: u32,
    relative_only: u32,
    dem_direct: u32,
    viewing: [ViewingGrid; 2],
    view_zenith: f64,
    viewing_nodal: u32,
}
const _: [(); 808] = [(); std::mem::size_of::<Parameters>()];

extern "C" {
    fn cuMemGetAddressRange_v2(base: *mut u64, size: *mut usize, pointer: u64) -> c_int;
    fn cugeo_surface_geometry_coordinates(p: *const Parameters, stream: usize) -> c_int;
    fn cugeo_surface_geometry_sample(p: *const Parameters, stream: usize) -> c_int;
    fn cudaMemcpyAsync(
        dst: *mut c_void,
        src: *const c_void,
        count: usize,
        kind: c_int,
        stream: *mut c_void,
    ) -> c_int;
}

/// Context-bound uploaded solar, viewing and DEM resources. Executions borrow this object
/// exclusively, use caller scratch, and complete on the selected CUDA stream,
/// including defaults.
/// The prepared maximum is a resource bound, not a restriction on the scene size.
pub struct SurfaceGeometryPrepared {
    completion: cuda::CudaEvent,
    plan: SurfaceGeometryPlan,
    solar: CudaBipAllocation,
    terrain: Arc<SurfaceDemUpload>,
    viewing: [Option<[CudaBipAllocation; 2]>; 13],
    context: usize,
    maximum_rows: usize,
    to_geographic: Option<CoordinateStage>,
    to_solar: Option<CoordinateStage>,
    source_to_solar: Option<CoordinateStage>,
    to_dem: Option<CoordinateStage>,
}
impl SurfaceGeometryPlan {
    /// Upload bounded angle/terrain buffers and prepare coordinate stages.
    /// Requires the explicit context current; waits only on `stream` for staging.
    /// `maximum_rows` bounds each destination window or source-coordinate query.
    pub fn prepare_cuda(
        &self,
        context: usize,
        maximum_rows: usize,
        stream: usize,
    ) -> Result<SurfaceGeometryPrepared> {
        cuda::require_stream(context, stream)?;
        if maximum_rows == 0 {
            return Err(Error::InvalidArgument(
                "geometry preparation needs nonzero maximum rows".into(),
            ));
        }
        let terrain = SurfaceDemUpload::new(self.dem.clone(), context, stream)?;
        self.prepare_cuda_with_dem(context, maximum_rows, stream, terrain)
    }
    /// Share an immutable DEM upload; coordinate stages and solar storage stay
    /// execution-owned. The supplied upload must refer to this plan's snapshot.
    pub(crate) fn prepare_cuda_with_dem(
        &self,
        context: usize,
        maximum_rows: usize,
        stream: usize,
        terrain: Arc<SurfaceDemUpload>,
    ) -> Result<SurfaceGeometryPrepared> {
        cuda::require_stream(context, stream)?;
        if maximum_rows == 0 {
            return Err(Error::InvalidArgument(
                "geometry preparation needs nonzero maximum rows".into(),
            ));
        }
        if !Arc::ptr_eq(&self.dem.values, &terrain.dem.values)
            || self.dem.identity != terrain.dem.identity
            || terrain.allocation.plan().context() != context
        {
            return Err(Error::InvalidArgument(
                "DEM upload snapshot or context mismatch".into(),
            ));
        }
        terrain.wait(stream)?;
        let mut completion = cuda::CudaEvent::create(context, "create geometry use event")?;
        completion.record(stream, "record initial geometry readiness")?;
        self.staging_bytes()?;
        let mut viewing = std::array::from_fn(|_| None);
        for (index, pair) in self.angles.nodal_viewing.iter().enumerate() {
            if let Some(pair) = pair {
                viewing[index] = Some([
                    upload_buffer(
                        pair.zenith.values.as_ptr().cast(),
                        pair.zenith.values.len(),
                        DataType::F32,
                        context,
                        stream,
                    )?,
                    upload_buffer(
                        pair.azimuth.values.as_ptr().cast(),
                        pair.azimuth.values.len(),
                        DataType::F32,
                        context,
                        stream,
                    )?,
                ]);
            }
        }
        let mut angles = self.angles.solar.zenith.clone();
        angles.extend_from_slice(&self.angles.solar.azimuth);
        let solar = upload_buffer(
            angles.as_ptr().cast(),
            angles.len(),
            DataType::F32,
            context,
            stream,
        )?;
        Ok(SurfaceGeometryPrepared {
            completion,
            plan: self.clone(),
            solar,
            terrain,
            viewing,
            context,
            maximum_rows,
            to_geographic: CoordinateStage::between(
                &format!("EPSG:{}", self.grid.epsg),
                "EPSG:4326",
                context,
                maximum_rows,
            )?,
            to_solar: CoordinateStage::between(
                &format!("EPSG:{}", self.grid.epsg),
                &format!("EPSG:{}", self.angles.epsg),
                context,
                maximum_rows,
            )?,
            source_to_solar: CoordinateStage::between(
                "EPSG:4326",
                &format!("EPSG:{}", self.angles.epsg),
                context,
                maximum_rows,
            )?,
            to_dem: if self.dem.epsg == self.grid.epsg {
                None
            } else {
                CoordinateStage::between(
                    "EPSG:4326",
                    &format!("EPSG:{}", self.dem.epsg),
                    context,
                    maximum_rows,
                )?
            },
        })
    }
}
impl SurfaceGeometryPrepared {
    pub fn staging_bytes(&self) -> Result<usize> {
        self.plan.staging_bytes()
    }
    /// Write SZA, backscatter relative azimuth, grid solar azimuth, orthometric
    /// metres, kilometres and U*cos(SZA), respectively. Outputs are Float32 with
    /// positive strides. Window indices address the plan's destination grid;
    /// all views and packed UInt8 scratch are disjoint and live through the call.
    /// Invalid metadata/terrain samples write NaN. Waits only on `stream`.
    ///
    /// # Safety
    /// Borrowed CUDA buffers belong to the bound context and are ready on stream.
    pub unsafe fn execute_cuda(
        &mut self,
        origin: (usize, usize),
        outputs: [RasterViewMut<'_>; 6],
        workspace: RasterViewMut<'_>,
        band_id: usize,
        stream: usize,
    ) -> Result<()> {
        unsafe {
            self.execute(
                origin,
                None,
                None,
                outputs.each_ref().map(|v| v.as_view()),
                workspace,
                band_id,
                stream,
                false,
                false,
                false,
            )
        }
    }
    /// Solar-only sampling at WGS84 degree-valued Float64 coordinate fields.
    /// Longitude/latitude have matching shapes and positive strides. Elevation
    /// outputs are NaN; azimuth convergence uses the matching L1C UTM grid.
    ///
    /// # Safety
    /// As for `execute_cuda`; input coordinates remain readable through the call.
    pub unsafe fn sample_solar_cuda(
        &mut self,
        longitude: CoordinateView<'_>,
        latitude: CoordinateView<'_>,
        outputs: [RasterViewMut<'_>; 6],
        workspace: RasterViewMut<'_>,
        band_id: usize,
        stream: usize,
    ) -> Result<()> {
        unsafe {
            self.execute(
                (0, 0),
                Some([longitude, latitude]),
                None,
                outputs.each_ref().map(|v| v.as_view()),
                workspace,
                band_id,
                stream,
                false,
                false,
                false,
            )
        }
    }
    /// Interpolate a registered WGS84 coordinate lattice at source pixel centers
    /// before sampling solar metadata. Registration gives the first node's
    /// source pixel-corner X/Y followed by signed nonzero X/Y steps in pixels.
    /// Missing/nonfinite nodes invalidate contributing samples. Window origin is
    /// in source pixels. Heights are NaN; other buffer rules match solar queries.
    ///
    /// # Safety
    /// As for `sample_solar_cuda`; all coordinate nodes remain readable.
    pub unsafe fn sample_registered_solar_cuda(
        &mut self,
        coordinates: [CoordinateView<'_>; 2],
        registration: [f64; 4],
        origin: (usize, usize),
        outputs: [RasterViewMut<'_>; 6],
        workspace: RasterViewMut<'_>,
        band_id: usize,
        stream: usize,
    ) -> Result<()> {
        unsafe {
            self.execute(
                origin,
                Some(coordinates),
                Some(registration),
                outputs.each_ref().map(|v| v.as_view()),
                workspace,
                band_id,
                stream,
                false,
                false,
                false,
            )
        }
    }
    /// Write only U*cos(SZA) from a registered WGS84 Float64 lattice. Registration
    /// and NaN rules match `sample_registered_solar_cuda`. Output is positive-stride
    /// Float32; disjoint packed UInt8 scratch uses `illumination_workspace_bytes`.
    /// No viewing, terrain, azimuth or convergence is evaluated. The source window
    /// may exceed the destination grid but must fit the prepared row capacity.
    /// Waits only on the selected CUDA stream, including on submission errors.
    ///
    /// # Safety
    /// Buffers belong to the bound current context, are ready on stream and live
    /// through return. Coordinate inputs overlap neither output nor scratch.
    pub unsafe fn sample_registered_illumination_cuda(
        &mut self,
        coordinates: [CoordinateView<'_>; 2],
        registration: [f64; 4],
        origin: (usize, usize),
        output: RasterViewMut<'_>,
        workspace: RasterViewMut<'_>,
        stream: usize,
    ) -> Result<()> {
        let view = output.as_view();
        unsafe {
            self.execute(
                origin,
                Some(coordinates),
                Some(registration),
                [view; 6],
                workspace,
                0,
                stream,
                false,
                true,
                false,
            )
        }
    }
    /// Derive one band's relative azimuth without resampling terrain or rewriting
    /// shared fields. Positive-stride Float32 output and scratch follow execute.
    ///
    /// # Safety
    /// As for `execute_cuda`.
    pub unsafe fn relative_azimuth_cuda(
        &mut self,
        origin: (usize, usize),
        output: RasterViewMut<'_>,
        workspace: RasterViewMut<'_>,
        band_id: usize,
        stream: usize,
    ) -> Result<()> {
        let view = output.as_view();
        unsafe {
            self.execute(
                origin, None, None, [view; 6], workspace, band_id, stream, true, false, false,
            )
        }
    }
    /// Write paired viewing zenith and backscatter relative azimuth in degrees.
    /// Selected-detector gaps invalidate both outputs; solar gaps invalidate relative
    /// azimuth. Positive-stride fields and disjoint scratch follow `execute_cuda`.
    ///
    /// # Safety
    /// Borrowed CUDA buffers are current-context owned, ready and live on stream.
    pub unsafe fn viewing_cuda(
        &mut self,
        origin: (usize, usize),
        outputs: [RasterViewMut<'_>; 2],
        workspace: RasterViewMut<'_>,
        band_id: usize,
        stream: usize,
    ) -> Result<()> {
        let mut views = [outputs[0].as_view(); 6];
        views[1] = outputs[1].as_view();
        self.execute(
            origin, None, None, views, workspace, band_id, stream, false, false, true,
        )
    }
    unsafe fn execute(
        &mut self,
        origin: (usize, usize),
        coordinates: Option<[CoordinateView<'_>; 2]>,
        registration: Option<[f64; 4]>,
        outputs: [RasterView<'_>; 6],
        mut workspace: RasterViewMut<'_>,
        band_id: usize,
        stream: usize,
        relative_only: bool,
        illumination_only: bool,
        viewing_only: bool,
    ) -> Result<()> {
        cuda::require_stream(self.context, stream)?;
        self.terrain.wait(stream)?;
        let active_outputs = if viewing_only {
            &outputs[0..2]
        } else if illumination_only {
            &outputs[0..1]
        } else if relative_only {
            &outputs[1..2]
        } else {
            &outputs[..]
        };
        let width = outputs[0].width();
        let height = outputs[0].height();
        let bytes = if illumination_only {
            SurfaceGeometryPlan::illumination_workspace_bytes(width, height)?
        } else {
            SurfaceGeometryPlan::workspace_bytes(width, height)?
        };
        let count = width * height;
        if count > self.maximum_rows {
            return Err(Error::ResourceLimit(
                "surface geometry exceeds prepared row capacity".into(),
            ));
        }
        let view_azimuth = if illumination_only {
            0.0
        } else {
            self.plan
                .angles
                .viewing
                .get(band_id)
                .copied()
                .flatten()
                .ok_or_else(|| {
                    Error::InvalidArgument("missing geometry band mean viewing angle".into())
                })?
                .azimuth
        };
        validate(&[], active_outputs, (width, height), DataType::F32)?;
        let scratch = workspace.as_view();
        device(scratch, DataType::U8)?;
        if scratch.height() != 1
            || scratch.pixel_stride_bytes() != 1
            || scratch.width() < bytes
            || scratch.as_ptr() as usize % 8 != 0
        {
            return Err(Error::Buffer(
                "surface geometry scratch needs packed aligned UInt8 capacity".into(),
            ));
        }

        if let Some(r) = registration {
            if r.iter().any(|v| !v.is_finite())
                || r[2] == 0.0
                || r[3] == 0.0
                || origin.0.checked_add(width).is_none()
                || origin.1.checked_add(height).is_none()
            {
                return Err(Error::InvalidArgument(
                    "invalid source solar registration".into(),
                ));
            }
        }
        if let Some(inputs) = coordinates {
            for input in inputs {
                if input.dtype() != CoordinateType::F64
                    || input.residency() != Residency::CudaDevice
                {
                    return Err(Error::InvalidArgument(
                        "solar queries require CUDA Float64 coordinates".into(),
                    ));
                }
                if (registration.is_none() && input.shape() != [height, width])
                    || input.shape() != inputs[0].shape()
                {
                    return Err(Error::InvalidArgument(
                        "solar coordinate shape mismatch".into(),
                    ));
                }
            }
        } else if origin
            .0
            .checked_add(width)
            .is_none_or(|n| n > self.plan.grid.width)
            || origin
                .1
                .checked_add(height)
                .is_none_or(|n| n > self.plan.grid.height)
        {
            return Err(Error::InvalidArgument(
                "surface geometry window outside destination".into(),
            ));
        }
        let base = workspace.as_mut_ptr();
        let plane = |index: usize| {
            if illumination_only && index > 1 {
                std::ptr::null_mut()
            } else {
                unsafe { base.add(index * count * 8).cast::<f64>() }
            }
        };
        let status = |index: usize| {
            if illumination_only {
                if index == 1 {
                    unsafe { base.add(16 * count) }
                } else {
                    std::ptr::null_mut()
                }
            } else {
                unsafe { base.add(56 * count + index * count) }
            }
        };
        let empty = Field::from(outputs[0]);
        let mut viewing = [ViewingGrid {
            nodes: std::ptr::null(),
            width: 0,
            height: 0,
            registration: [0.0; 4],
        }; 2];
        if !illumination_only {
            if let (Some(pair), Some(allocations)) = (
                self.plan
                    .angles
                    .nodal_viewing
                    .get(band_id)
                    .and_then(Option::as_ref),
                self.viewing.get(band_id).and_then(Option::as_ref),
            ) {
                for (i, grid) in [&pair.zenith, &pair.azimuth].iter().enumerate() {
                    viewing[i] = ViewingGrid {
                        nodes: allocations[i].as_view().as_ptr().cast(),
                        width: grid.width,
                        height: grid.height,
                        registration: grid.registration,
                    };
                }
            }
        }
        let mut p = Parameters {
            outputs: outputs.map(Field::from),
            longitude: coordinates.map(|v| Field::from(v[0])).unwrap_or(empty),
            latitude: coordinates.map(|v| Field::from(v[1])).unwrap_or(empty),
            solar_zenith: self.solar.as_view().as_ptr().cast(),
            solar_azimuth: unsafe {
                self.solar
                    .as_view()
                    .as_ptr()
                    .cast::<f32>()
                    .add(self.plan.angles.solar.zenith.len())
            },
            terrain: self.terrain.allocation.as_view().as_ptr().cast(),
            x: plane(0),
            y: plane(1),
            lon: plane(2),
            lat: plane(3),
            dem_x: plane(4),
            dem_y: plane(5),
            convergence: plane(6),
            coordinate_status: status(0),
            solar_status: status(1),
            dem_status: status(2),
            width,
            height,
            origin_x: origin.0,
            origin_y: origin.1,
            solar_width: self.plan.angles.solar.width,
            solar_height: self.plan.angles.solar.height,
            dem_width: self.plan.dem.width,
            dem_height: self.plan.dem.height,
            destination: self.plan.grid.transform,
            solar: self.plan.angles.solar.registration,
            dem: self.plan.dem.transform,
            view_azimuth,
            irradiance_factor: self.plan.angles.solar_irradiance_factor,
            relative_only: if illumination_only {
                2
            } else if viewing_only {
                3
            } else {
                u32::from(relative_only)
            },
            dem_direct: u32::from(self.plan.dem.epsg == self.plan.grid.epsg),
            source_registration: registration.unwrap_or([0.0; 4]),
            cubic: u32::from(self.plan.interpolation == SurfaceDemInterpolation::CubicBspline),
            source_coordinates: if registration.is_some() {
                2
            } else {
                u32::from(coordinates.is_some())
            },
            viewing,
            view_zenith: if illumination_only {
                0.0
            } else {
                self.plan.angles.viewing[band_id].unwrap().zenith
            },
            viewing_nodal: u32::from(matches!(
                self.plan.angles.viewing_strategy,
                SurfaceViewing::Nodal(_)
            )),
        };
        let mut executions: Vec<CoordinateExecution> = Vec::new();
        let result = (|| -> Result<()> {
            cuda::check(
                unsafe { cugeo_surface_geometry_coordinates(&p, stream) },
                "generate surface coordinates",
            )?;
            let solar_stage = if coordinates.is_some() {
                &self.source_to_solar
            } else {
                &self.to_solar
            };
            if let Some(stage) = solar_stage {
                executions.push(stage.enqueue(
                    p.x,
                    p.y,
                    count * 8,
                    p.solar_status,
                    count,
                    stream,
                    "spatial solar",
                )?);
            }
            if coordinates.is_none() && !relative_only && !viewing_only {
                if let Some(stage) = &self.to_geographic {
                    executions.push(stage.enqueue(
                        p.lon,
                        p.lat,
                        count * 8,
                        p.coordinate_status,
                        count,
                        stream,
                        "surface geographic",
                    )?);
                }
            }
            if coordinates.is_none()
                && !relative_only
                && !viewing_only
                && self.plan.dem.epsg != self.plan.grid.epsg
            {
                cuda::check(
                    unsafe {
                        cudaMemcpyAsync(
                            p.dem_x.cast(),
                            p.lon.cast(),
                            count * 8,
                            3,
                            stream as *mut c_void,
                        )
                    },
                    "copy DEM longitude",
                )?;
                cuda::check(
                    unsafe {
                        cudaMemcpyAsync(
                            p.dem_y.cast(),
                            p.lat.cast(),
                            count * 8,
                            3,
                            stream as *mut c_void,
                        )
                    },
                    "copy DEM latitude",
                )?;
                if let Some(stage) = &self.to_dem {
                    executions.push(stage.enqueue(
                        p.dem_x,
                        p.dem_y,
                        count * 8,
                        p.dem_status,
                        count,
                        stream,
                        "surface DEM",
                    )?);
                }
            }
            if !relative_only && !illumination_only && !viewing_only {
                let buffer = |data: *mut f64| proj_abi::ProjBuffer {
                    abi_size: size_of::<proj_abi::ProjBuffer>() as u32,
                    reserved: 0,
                    data: data.cast(),
                    extent_bytes: count * 8,
                    offset_bytes: 0,
                    stride_bytes: 8,
                    count,
                };
                let io = proj_abi::ConvergenceIo {
                    abi_size: size_of::<proj_abi::ConvergenceIo>() as u32,
                    reserved: 0,
                    longitude: buffer(p.lon),
                    latitude: buffer(p.lat),
                    convergence: buffer(p.convergence),
                    status: proj_abi::StatusBuffer {
                        abi_size: size_of::<proj_abi::StatusBuffer>() as u32,
                        reserved: 0,
                        // Solar-only calibration does not depend on convergence;
                        // its unused DEM status can carry convergence failures.
                        data: if coordinates.is_some() {
                            p.dem_status
                        } else {
                            p.coordinate_status
                        },
                        extent_bytes: count,
                        offset_bytes: 0,
                        stride_bytes: 1,
                        count,
                    },
                };
                let stage = if coordinates.is_some() {
                    &self.source_to_solar
                } else {
                    &self.to_geographic
                };
                stage
                    .as_ref()
                    .ok_or_else(|| Error::Internal("WGS84 UTM convergence stage is absent".into()))?
                    .convergence(&io, stream)?;
            }
            cuda::check(
                unsafe { cugeo_surface_geometry_sample(&mut p, stream) },
                "sample surface geometry",
            )
        })();
        let recorded = self.completion.record(stream, "record geometry last use");
        // Drain even partial submissions before caller-owned scratch may be reused.
        let completed = cuda::check(
            unsafe { cuda::synchronize(stream as *mut c_void) },
            "complete surface geometry",
        );
        if completed.is_err() {
            // A synchronous return permits the caller to release its buffers.
            if recorded.is_err() || self.completion.wait("drain geometry last use").is_err() {
                std::process::abort();
            }
        }
        let mut drain_error = None;
        for execution in &mut executions {
            if let Err(error) = execution.finish(true) {
                drain_error.get_or_insert(error);
            }
        }
        result?;
        recorded?;
        completed?;
        drain_error.map_or(Ok(()), Err)
    }
}

/// Ordered complete-tuple composition, or two-field copying by a proven selection.
/// Mode 0 accepts one illumination or seven geometry fields; mode 1 copies two
/// band-dependent fields using Int32 product indexes. Calls start at index zero, initializing
/// outputs to NaN and, in mode 0, selection to -1. Inputs broadcast; positive
/// stride outputs/selection share a nonempty shape. Enqueues on the supplied
/// stream; reports validation/launch errors here and execution errors at the
/// caller's stream completion boundary. No completion wait or allocation.
///
/// # Safety
/// CUDA fields are current-context owned and ready on the stream. The caller
/// retains all backing allocations and the stream until completion, including
/// draining after an error that may follow submission. Writable fields and
/// selection overlap neither each other nor any input.
pub unsafe fn compose_surface_geometry_cuda(
    inputs: &[RasterView<'_>],
    outputs: &[RasterViewMut<'_>],
    selection: Option<crate::NativeDeviceRasterMut<'_>>,
    product_index: i32,
    mode: u32,
    stream: usize,
) -> Result<()> {
    use super::device::ready;
    if product_index < 0
        || inputs.len() != outputs.len()
        || !matches!((mode, inputs.len()), (0, 1 | 7) | (1, 2))
        || (inputs.len() != 1 && selection.is_none())
    {
        return Err(Error::InvalidArgument(
            "invalid geometry composition mode/fields/index".into(),
        ));
    }
    let views: Vec<_> = outputs.iter().map(|v| v.as_view()).collect();
    let shape = (views[0].width(), views[0].height());
    validate(inputs, &views, shape, DataType::F32)?;
    let selected = selection.as_ref().map(|v| v.as_view());
    if let Some(selected) = selected {
        if selected.sample_type() != crate::NativeSampleType::I32 || selected.bands() != 1 {
            return Err(Error::InvalidArgument(
                "selection requires single-band CUDA Int32".into(),
            ));
        }
        if (selected.width(), selected.height()) != shape {
            return Err(Error::InvalidArgument(
                "geometry selection shape mismatch".into(),
            ));
        }
    }
    ready(stream)?;
    let empty = Field::from(views[0]);
    let mut candidates = [empty; 7];
    let mut destinations = [empty; 7];
    for i in 0..inputs.len() {
        candidates[i] = Field::from(inputs[i]);
        destinations[i] = Field::from(views[i]);
    }
    extern "C" {
        fn cugeo_surface_geometry_compose(
            input: *const Field,
            output: *const Field,
            selected: *const Field,
            count: u32,
            index: i32,
            mode: u32,
            stream: usize,
        ) -> c_int;
    }
    let selected = selected.map(Field::from);
    cuda::check(
        cugeo_surface_geometry_compose(
            candidates.as_ptr(),
            destinations.as_ptr(),
            selected
                .as_ref()
                .map_or(std::ptr::null(), |v| v as *const Field),
            inputs.len() as u32,
            product_index,
            mode,
            stream,
        ),
        "compose surface geometry",
    )
}
