// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Terrain vertical-datum conversion through a resolved cugeo-proj 3D operation.

use crate::diagnostics::json_escape;
use crate::proj_abi::{
    self, cugeo_proj_host_transform_3d, cugeo_proj_host_transform_create,
    cugeo_proj_host_transform_release, cugeo_proj_resolution_create,
    cugeo_proj_resolution_dimensions, cugeo_proj_resolution_explain, cugeo_proj_resolution_release,
    ProjBuffer, ProjError, StatusBuffer, TransformIo3d,
};
use crate::{Error, Result};
use std::ffi::{c_char, c_void, CString};
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::Mutex;

/// Geographic 3D CRS consumed by RPC ground-to-image evaluation.
#[cfg(any(test, feature = "orthorect"))]
pub const RPC_GROUND_CRS: &str = "EPSG:9754";

/// Declared vertical datum of orthometric terrain heights.
///
/// `source_crs` is the complete compound source definition, for example
/// `EPSG:6318+5703` for NAD83(2011) + NAVD88. Grids are
/// read only from `grid_directory`. `epoch` is the decimal-year coordinate
/// epoch and is required when the selected operation is time-dependent.
#[derive(Clone, Debug, PartialEq)]
pub struct TerrainVerticalDatum {
    pub source_crs: String,
    pub grid_directory: PathBuf,
    pub epoch: Option<f64>,
}

impl TerrainVerticalDatum {
    pub fn new(source_crs: &str, grid_directory: impl AsRef<Path>, epoch: Option<f64>) -> Self {
        Self {
            source_crs: source_crs.to_owned(),
            grid_directory: grid_directory.as_ref().to_path_buf(),
            epoch,
        }
    }

    fn validate(&self) -> Result<()> {
        crate::crs::NativeCrs::new(&self.source_crs)?;
        if !self.grid_directory.is_dir() {
            return Err(Error::InvalidArgument(format!(
                "terrain grid directory {} is not a directory",
                self.grid_directory.display()
            )));
        }
        if self.epoch.is_some_and(|epoch| !epoch.is_finite()) {
            return Err(Error::InvalidArgument(
                "terrain coordinate epoch must be finite".into(),
            ));
        }
        Ok(())
    }

    #[cfg(feature = "orthorect")]
    pub(crate) fn horizontal_for(&self, terrain_crs: &str) -> Result<crate::crs::NativeCrs> {
        let source = crate::crs::NativeCrs::new(&self.source_crs)?;
        let info = source.info()?;
        if info["kind"].as_i64() != Some(16) || info["component_count"].as_u64() != Some(2) {
            return Err(Error::Unsupported(
                "orthometric terrain requires a complete horizontal-plus-vertical compound CRS"
                    .into(),
            ));
        }
        let horizontal = source
            .component(0)?
            .ok_or_else(|| Error::Unsupported("terrain CRS has no horizontal component".into()))?;
        let vertical = source
            .component(1)?
            .ok_or_else(|| Error::Unsupported("terrain CRS has no vertical component".into()))?;
        let horizontal_info = horizontal.info()?;
        let vertical_info = vertical.info()?;
        if horizontal_info["kind"].as_i64() != Some(crate::crs::GEOGRAPHIC_2D_CRS)
            || vertical_info["kind"].as_i64() != Some(14)
            || vertical_info["axis_info"].as_array().map(Vec::len) != Some(1)
            || vertical_info["axis_info"][0]["unit_conversion_factor"].as_f64() != Some(1.0)
        {
            return Err(Error::Unsupported("orthometric terrain requires a geographic horizontal component and metre vertical units".into()));
        }
        horizontal.require_horizontal()?;
        if horizontal_info["axis_info"].as_array().is_none_or(|axes| {
            axes.iter().any(|axis| {
                axis["unit_conversion_factor"].as_f64() != Some(std::f64::consts::PI / 180.0)
            })
        }) || horizontal_info["prime_meridian_longitude_radians"].as_f64() != Some(0.0)
        {
            return Err(Error::Unsupported(
                "orthometric terrain requires degree angular units and the Greenwich prime meridian".into(),
            ));
        }
        let terrain = crate::crs::NativeCrs::new(terrain_crs)?;
        if !terrain.equivalent(&source, true)? && !terrain.equivalent(&horizontal, true)? {
            return Err(Error::InvalidArgument(
                "terrain CRS differs from its declared compound vertical source".into(),
            ));
        }
        Ok(horizontal)
    }
}

const AXIS_ORDER_ALWAYS_XY: u32 = 0;

/// In-place IO over three contiguous binary64 arrays and one status byte per row.
pub(crate) fn in_place_io(
    x: *mut f64,
    y: *mut f64,
    z: *mut f64,
    status: *mut u8,
    count: usize,
) -> Result<TransformIo3d> {
    let bytes = count
        .checked_mul(std::mem::size_of::<f64>())
        .ok_or_else(|| Error::ResourceLimit("vertical datum rows overflow size_t".into()))?;
    let buffer = |data: *mut f64| ProjBuffer {
        abi_size: std::mem::size_of::<ProjBuffer>() as u32,
        reserved: 0,
        data: data.cast(),
        extent_bytes: bytes,
        offset_bytes: 0,
        stride_bytes: std::mem::size_of::<f64>(),
        count,
    };
    Ok(TransformIo3d {
        abi_size: std::mem::size_of::<TransformIo3d>() as u32,
        reserved: 0,
        x: buffer(x),
        y: buffer(y),
        z: buffer(z),
        out_x: buffer(x),
        out_y: buffer(y),
        out_z: buffer(z),
        input_validity: ptr::null(),
        output_validity: ptr::null_mut(),
        status: StatusBuffer {
            abi_size: std::mem::size_of::<StatusBuffer>() as u32,
            reserved: 0,
            data: status,
            extent_bytes: count,
            offset_bytes: 0,
            stride_bytes: 1,
            count,
        },
        failure_causes: ptr::null_mut(),
    })
}

struct HostTransform(*mut c_void);

// SAFETY: a cugeo-proj host transform serves one call at a time; the owning
// Mutex serializes every call.
unsafe impl Send for HostTransform {}

/// A resolved terrain-to-RPC 3D operation with its host executor.
pub(crate) struct VerticalRoute {
    datum: TerrainVerticalDatum,
    source_crs: String,
    target_crs: String,
    resolution: *mut c_void,
    host: Mutex<HostTransform>,
    explanation: String,
}

// SAFETY: the resolution is immutable after creation and cugeo-proj permits
// concurrent reads of it; host execution is serialized by `host`.
unsafe impl Send for VerticalRoute {}
unsafe impl Sync for VerticalRoute {}

impl VerticalRoute {
    /// Resolve the complete compound source to [`RPC_GROUND_CRS`] over
    /// `area_of_interest` (west, south, east, north degrees).
    #[cfg(any(test, feature = "orthorect"))]
    pub(crate) fn resolve(
        datum: &TerrainVerticalDatum,
        area_of_interest: [f64; 4],
    ) -> Result<Self> {
        Self::resolve_to(datum, area_of_interest, RPC_GROUND_CRS)
    }

    pub(crate) fn resolve_to(
        datum: &TerrainVerticalDatum,
        area_of_interest: [f64; 4],
        target_crs: &str,
    ) -> Result<Self> {
        datum.validate()?;
        proj_abi::check_abi()?;
        let source_crs = datum.source_crs.clone();
        let directory = datum.grid_directory.to_str().ok_or_else(|| {
            Error::InvalidArgument("terrain grid directory must be valid UTF-8".into())
        })?;
        let [west, south, east, north] = area_of_interest;
        let mut request = format!(
            "{{\"source\":\"{}\",\"target\":\"{}\",\
             \"area_of_interest\":[{west},{south},{east},{north}],\
             \"resource_directory\":\"{}\"",
            json_escape(&source_crs),
            json_escape(target_crs),
            json_escape(directory)
        );
        if let Some(epoch) = datum.epoch {
            request.push_str(&format!(
                ",\"epoch\":{{\"choice\":\"supplied\",\"decimal_year\":\"{epoch}\"}}"
            ));
        }
        request.push('}');
        let request = CString::new(request)
            .map_err(|_| Error::InvalidArgument("terrain grid directory contains NUL".into()))?;

        let mut resolution = ptr::null_mut();
        let mut error = proj_abi::error_record();
        let code = unsafe {
            cugeo_proj_resolution_create(
                request.as_ptr(),
                0,
                0,
                std::ptr::null_mut(),
                &mut resolution,
                &mut error,
            )
        };
        let mut route = Self {
            datum: datum.clone(),
            source_crs,
            target_crs: target_crs.to_owned(),
            resolution,
            host: Mutex::new(HostTransform(ptr::null_mut())),
            explanation: String::new(),
        };
        let operation = format!("resolve {} to {}", route.source_crs, route.target_crs);
        proj_abi::check(code, &error, &operation)?;
        if route.resolution.is_null() {
            return Err(Error::Internal(format!(
                "{operation} returned no resolution"
            )));
        }

        let mut dimensions = 0;
        error = proj_abi::error_record();
        proj_abi::check(
            unsafe {
                cugeo_proj_resolution_dimensions(route.resolution, &mut dimensions, &mut error)
            },
            &error,
            &operation,
        )?;
        if dimensions != 3 {
            return Err(Error::Unsupported(format!(
                "{} does not describe three-dimensional terrain coordinates",
                route.source_crs
            )));
        }
        route.explanation = route.explain()?;

        let mut host = ptr::null_mut();
        error = proj_abi::error_record();
        let code = unsafe {
            cugeo_proj_host_transform_create(
                route.resolution,
                AXIS_ORDER_ALWAYS_XY,
                0,
                0,
                std::ptr::null_mut(),
                &mut host,
                &mut error,
            )
        };
        route.host = Mutex::new(HostTransform(host));
        proj_abi::check(code, &error, "prepare host vertical datum transform")?;
        Ok(route)
    }

    fn explain(&self) -> Result<String> {
        explain_with(|buffer, capacity, required, error| unsafe {
            cugeo_proj_resolution_explain(self.resolution, buffer, capacity, required, error)
        })
    }

    #[cfg(feature = "orthorect")]
    pub(crate) fn datum(&self) -> &TerrainVerticalDatum {
        &self.datum
    }

    /// Source and target CRS, epoch, grid directory, and cugeo-proj's description
    /// of the selected operation.
    pub(crate) fn explain_json(&self) -> String {
        let epoch = self
            .datum
            .epoch
            .map_or_else(|| "null".into(), |epoch| format!("{epoch}"));
        format!(
            "{{\"source_crs\":\"{}\",\"target_crs\":\"{}\",\"epoch\":{epoch},\
             \"grid_directory\":\"{}\",\"operation\":{}}}",
            json_escape(&self.source_crs),
            json_escape(&self.target_crs),
            json_escape(&self.datum.grid_directory.to_string_lossy()),
            if self.explanation.is_empty() {
                "null"
            } else {
                &self.explanation
            },
        )
    }

    /// Transform terrain X/Y/height to RPC lon/lat/ellipsoidal height in place.
    /// Each row's cugeo-proj status is written to `status`; nonzero means failure.
    pub(crate) fn transform_host(
        &self,
        x: &mut [f64],
        y: &mut [f64],
        z: &mut [f64],
        status: &mut [u8],
    ) -> Result<()> {
        let count = x.len();
        if y.len() != count || z.len() != count || status.len() != count {
            return Err(Error::Internal(
                "vertical datum array and status lengths do not match".into(),
            ));
        }
        let io = in_place_io(
            x.as_mut_ptr(),
            y.as_mut_ptr(),
            z.as_mut_ptr(),
            status.as_mut_ptr(),
            count,
        )?;
        let host = self
            .host
            .lock()
            .map_err(|_| Error::Internal("vertical datum host transform lock poisoned".into()))?;
        let mut error = proj_abi::error_record();
        proj_abi::check(
            unsafe {
                cugeo_proj_host_transform_3d(host.0, &io, 0, 0, std::ptr::null_mut(), &mut error)
            },
            &error,
            "transform terrain heights on the host",
        )
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn prepare_cuda(
        &self,
        context: usize,
        maximum_rows: usize,
    ) -> Result<VerticalStage> {
        self.prepare_cuda_resource(context, maximum_rows, None)
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn prepare_cuda_resource(
        &self,
        context: usize,
        maximum_rows: usize,
        resource: Option<(&crate::MemoryResource, usize)>,
    ) -> Result<VerticalStage> {
        let coordinates = match resource {
            Some((resource, stream)) => {
                crate::cugeo_proj::coordinates::CoordinateStage::selected_resource(
                    ptr::null_mut(),
                    self.resolution,
                    context,
                    maximum_rows,
                    resource,
                    stream,
                )?
            }
            None => crate::cugeo_proj::coordinates::CoordinateStage::selected(
                ptr::null_mut(),
                self.resolution,
                context,
                maximum_rows,
            )?,
        };
        let (workspace, preparation) = coordinates.memory()?;
        let memory = &preparation["device_memory"];
        let mut device_bytes = workspace;
        for name in [
            "grid_sample_bytes",
            "grid_table_bytes",
            "step_table_bytes",
            "choice_table_bytes",
        ] {
            let bytes = memory[name]
                .as_u64()
                .and_then(|v| usize::try_from(v).ok())
                .ok_or_else(|| Error::Internal(format!("missing route {name}")))?;
            device_bytes = device_bytes.checked_add(bytes).ok_or_else(|| {
                Error::ResourceLimit("vertical datum device bytes overflow size_t".into())
            })?;
        }
        Ok(VerticalStage {
            coordinates,
            device_bytes,
        })
    }
}

impl Drop for VerticalRoute {
    fn drop(&mut self) {
        if let Ok(host) = self.host.get_mut() {
            if !host.0.is_null() {
                unsafe { cugeo_proj_host_transform_release(host.0) };
                host.0 = ptr::null_mut();
            }
        }
        if !self.resolution.is_null() {
            unsafe { cugeo_proj_resolution_release(self.resolution) };
            self.resolution = ptr::null_mut();
        }
    }
}

/// A prepared CUDA route and its bounded workspace in one context.
#[cfg(feature = "cuda")]
pub(crate) struct VerticalStage {
    coordinates: crate::cugeo_proj::coordinates::CoordinateStage,
    device_bytes: usize,
}

#[cfg(feature = "cuda")]
impl VerticalStage {
    /// Enqueue an in-place transform of `count` device rows on `stream`.
    /// A non-null returned execution must be finished or released even when an
    /// error is also returned.
    pub(crate) fn enqueue(
        &self,
        x: *mut f64,
        y: *mut f64,
        z: *mut f64,
        status: *mut u8,
        count: usize,
        stream: usize,
    ) -> (*mut c_void, Result<()>) {
        let io = match in_place_io(x, y, z, status, count) {
            Ok(io) => io,
            Err(error) => return (ptr::null_mut(), Err(error)),
        };
        self.coordinates.enqueue_route_3d(&io, stream)
    }

    /// Device bytes for the uploaded model grids, step tables, and workspace.
    pub(crate) const fn device_bytes(&self) -> usize {
        self.device_bytes
    }

    pub(crate) fn requested_memory(&self) -> Result<crate::mapped_file::WorkingMemory> {
        self.coordinates.requested_memory()
    }

    pub(crate) fn preparation_counters(&self) -> Result<(usize, usize)> {
        self.coordinates.preparation_counters()
    }
}

fn explain_with(
    call: impl Fn(*mut c_char, usize, *mut usize, *mut ProjError) -> u32,
) -> Result<String> {
    let mut required = 0;
    let mut error = proj_abi::error_record();
    let code = call(ptr::null_mut(), 0, &mut required, &mut error);
    if code != 0 && required == 0 {
        proj_abi::check(code, &error, "explain cugeo-proj vertical datum operation")?;
    }
    let mut buffer = vec![0u8; required.max(1)];
    error = proj_abi::error_record();
    proj_abi::check(
        call(
            buffer.as_mut_ptr().cast(),
            buffer.len(),
            &mut required,
            &mut error,
        ),
        &error,
        "explain cugeo-proj vertical datum operation",
    )?;
    let length = buffer
        .iter()
        .position(|value| *value == 0)
        .unwrap_or(buffer.len());
    buffer.truncate(length);
    String::from_utf8(buffer)
        .map_err(|_| Error::Internal("cugeo-proj explanation is not UTF-8".into()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_geoid_grid_absent_from_the_grid_directory_is_unsupported() {
        let empty = std::env::temp_dir().join(format!(
            "cugeo-raster-empty-grid-directory-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&empty).unwrap();
        let datum = TerrainVerticalDatum::new("EPSG:6318+5703", &empty, None);
        let result = VerticalRoute::resolve(&datum, [-100.0, 35.0, -99.0, 36.0]);
        std::fs::remove_dir(&empty).unwrap();
        match result {
            Err(Error::Unsupported(message)) => {
                assert!(message.contains("cugeo-proj code 10"), "{message}")
            }
            other => panic!("{:?}", other.err()),
        }
    }
}
