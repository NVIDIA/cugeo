// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Optional native preparation and CUDA direct-location grids. Horizontal
//! coordinates are Float64 longitude/latitude degrees; heights are ellipsoidal
//! metres. The computational frame assigns no absolute realization or epoch.

#[cfg(feature = "cuda")]
mod device;
mod interface;
mod loader;
mod storage;
#[cfg(not(feature = "cuda"))]
mod unavailable;

use crate::terrain::ray::RayTerrain;
use crate::tiff::writer_session::{GuardedString, WriterVec};
use crate::{Error, Result};
use serde_json::Value;
use std::path::Path;
use std::sync::Arc;

/// Context-bound CUDA output. Enqueue submits once with no explicit first-party
/// allocation/upload/synchronization; opaque driver local-memory growth is
/// unobserved. Drain releases preparation inputs. Returned field owners retain
/// output and CRS independently; the context must remain alive through release.
pub struct DirectGrid {
    #[cfg(feature = "cuda")]
    owner: Arc<device::DeviceOwner>,
}

/// Shared immutable metadata, calibration, state, frame and terrain snapshots.
/// Explicit host preparation loads the optional artifact without CUDA. Native
/// device preparation retains these resources through completion and failure.
pub struct PhysicalModel {
    resources: Arc<Resources>,
}
struct Resources {
    _native: loader::Native,
    _terrain: RayTerrain,
    info: GuardedString,
    _crs: Arc<GridCrs>,
    #[cfg(feature = "cuda")]
    storage: Arc<storage::Storage>,
    #[cfg(feature = "cuda")]
    native_bytes: usize,
    _info_leases: WriterVec<crate::MemoryAdmissionLease>,
    _info_admission: crate::io::host_memory::HostAdmission,
    _charge: storage::Charge,
}
struct GridCrs {
    _value: crate::Crs,
    _leases: WriterVec<crate::MemoryAdmissionLease>,
    _admission: crate::io::host_memory::HostAdmission,
    _charge: storage::Charge,
}

fn json_extent(value: &Value) -> Result<usize> {
    struct Size(usize);
    impl std::io::Write for Size {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0 = self
                .0
                .checked_add(bytes.len())
                .ok_or_else(|| std::io::Error::other("JSON extent"))?;
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let mut size = Size(0);
    serde_json::to_writer(&mut size, value)
        .map_err(|_| Error::ResourceLimit("physical inspection extent".into()))?;
    Ok(size.0)
}

/// Dense per-band/per-granule lattice. Shape is HW; offsets and signed steps
/// use source pixels and center registration. Band is zero-based spectral
/// order B01..B08,B8A,B09..B12; granule indexes the prepared inventory.
#[derive(Clone, Copy)]
pub struct GridSpec {
    pub band: u32,
    pub granule: usize,
    pub shape: [usize; 2],
    pub offsets: [f64; 2],
    pub steps: [f64; 2],
}
impl GridSpec {
    #[cfg(feature = "cuda")]
    fn request(self) -> Result<interface::GridRequest> {
        crate::geolocation::Registration::new(
            self.offsets,
            self.steps,
            crate::geolocation::RegistrationConvention::PixelCenter,
        )?;
        if self.shape.contains(&0) {
            return Err(Error::InvalidArgument(
                "physical grid extent is empty".into(),
            ));
        }
        self.shape[0]
            .checked_mul(self.shape[1])
            .filter(|&n| n <= isize::MAX as usize / 25)
            .ok_or_else(|| Error::ResourceLimit("physical grid extent overflows".into()))?;
        Ok(interface::GridRequest {
            band: self.band,
            granule: self.granule,
            width: self.shape[1],
            height: self.shape[0],
            offsets: self.offsets,
            steps: self.steps,
            external_bytes: 0,
        })
    }
}
impl PhysicalModel {
    /// Own the explicit product, optional datastrip, extracted calibration,
    /// EGM96 HGT DEM and matched EGM96 geoid paths in UTF-8 JSON settings.
    /// Positive memory_budget_bytes caps known preparation/device payloads;
    /// opaque parser/provider/driver backing is unobserved. Nothing is fetched
    /// or built. Missing artifact returns Unsupported before resource access.
    pub fn prepare(configuration: &str) -> Result<Self> {
        let artifact = loader::Native::load()?;
        let value: Value = serde_json::from_str(configuration)
            .map_err(|e| Error::InvalidArgument(e.to_string()))?;
        let budget = value
            .get("memory_budget_bytes")
            .and_then(Value::as_u64)
            .and_then(|v| usize::try_from(v).ok())
            .filter(|n| *n != 0)
            .ok_or_else(|| {
                Error::InvalidArgument("positive physical memory budget required".into())
            })?;
        let native = artifact.prepare(configuration, budget)?;
        let native_memory = native.memory()?;
        let available = budget
            .checked_sub(native_memory.retained_bytes)
            .ok_or_else(|| {
                Error::ResourceLimit("physical retained native storage exceeds cap".into())
            })?;
        let report = native.inspect(available)?;
        let inspection_peak = native_memory.retained_bytes + 2 * (report.len() + 1);
        let mut info: Value =
            serde_json::from_str(&report).map_err(|e| Error::Internal(e.to_string()))?;
        drop(report);
        let path = |key| {
            value
                .get(key)
                .and_then(Value::as_str)
                .map(Path::new)
                .ok_or_else(|| Error::InvalidArgument(format!("physical path required: {key}")))
        };
        let terrain = RayTerrain::prepare(path("dem")?, path("geoid")?, available)?;
        let (terrain_retained, terrain_peak) = terrain.known_memory();
        let fixed = std::mem::size_of::<GridCrs>()
            + std::mem::size_of::<storage::Storage>()
            + 4 * std::mem::size_of::<usize>();
        let ((crs, leases, storage), coordinate) = crate::io::host_memory::HostAdmission::prepare(
            budget,
            native_memory.retained_bytes + terrain_retained,
            0,
            fixed,
            |lease, _| {
                let mut leases = crate::tiff::writer_session::writer_vec(0)?;
                if let Some(lease) = lease {
                    leases.push(lease)?;
                }
                let storage = storage::Storage::new(budget);
                let crs = crate::Crs::scoped_from_definition("EPSG:4326", &mut leases)?;
                Ok((crs, leases, storage))
            },
        )?;
        let coordinate_memory = coordinate.info()?;
        let crs = Arc::new(GridCrs {
            _value: crs,
            _leases: leases,
            _admission: coordinate,
            _charge: storage.reserve(coordinate_memory.retained_bytes)?,
        });
        let foreign = crate::io::host_memory::add(
            native_memory.retained_bytes,
            crate::io::host_memory::add(terrain_retained, coordinate_memory.retained_bytes)?,
        )?;
        info["memory"] = serde_json::json!({"scope":"model_preparation","limit_bytes":budget,
            "known_retained_bytes":usize::MAX,"known_preparation_peak_bytes":usize::MAX,
            "inspection_capacity_bytes":usize::MAX,
            "native_retained_bytes":native_memory.retained_bytes,"terrain_retained_bytes":terrain_retained,
            "coordinate_creation":coordinate_memory,
            "opaque_resources_bytes":Value::Null,"caller_configuration_bytes":configuration.len()});
        info["device_producer"] = Value::Bool(cfg!(feature = "cuda") && native.has_device());
        info["qualified"] = Value::Bool(false);
        info["terrain"] = terrain.inspect();
        // Maximum-width counters bound the serialized snapshot without a
        // retained JSON graph or a size/count fixed-point iteration.
        let planned = json_extent(&info)?;
        let fixed = std::mem::size_of::<Resources>() + 2 * std::mem::size_of::<usize>();
        let ((info, info_leases), info_admission) = crate::io::host_memory::HostAdmission::prepare(
            budget,
            foreign,
            0,
            fixed,
            |lease, admission| {
                use crate::tiff::writer_session::{writer_json_into, writer_vec};
                let mut leases = writer_vec(1)?;
                if let Some(lease) = lease {
                    leases.push(lease)?;
                }
                let mut bytes = writer_vec(planned)?;
                let known = crate::io::host_memory::add(
                    admission.control_bytes()?,
                    admission.info()?.current_bytes,
                )?;
                let peak = native_memory
                    .peak_bytes
                    .max(inspection_peak)
                    .max(native_memory.retained_bytes + terrain_peak)
                    .max(coordinate_memory.known_peak_bytes)
                    .max(known);
                info["memory"]["known_retained_bytes"] = known.into();
                info["memory"]["known_preparation_peak_bytes"] = peak.into();
                info["memory"]["inspection_capacity_bytes"] = planned.into();
                writer_json_into(&mut bytes, &info)?;
                if bytes.len() > planned {
                    return Err(Error::Internal("physical inspection bound changed".into()));
                }
                Ok((GuardedString::from_bytes(bytes)?, leases))
            },
        )?;
        let model_known = crate::io::host_memory::add(
            native_memory.retained_bytes,
            crate::io::host_memory::add(terrain_retained, info_admission.info()?.retained_bytes)?,
        )?;
        let charge = storage.reserve(model_known)?;
        Ok(Self {
            resources: Arc::new(Resources {
                _native: native,
                _terrain: terrain,
                info,
                _crs: crs,
                #[cfg(feature = "cuda")]
                storage,
                #[cfg(feature = "cuda")]
                native_bytes: native_memory.retained_bytes,
                _info_leases: info_leases,
                _info_admission: info_admission,
                _charge: charge,
            }),
        })
    }
    pub fn inspect(&self) -> &str {
        &self.resources.info
    }

    /// Allocate/upload a CUDA grid's immutable row states, detector directions,
    /// terrain and owned Float64 output on the selected stream. Preparation may
    /// wait for its uploads. Requires context current and alive through close.
    /// Live grid inputs may share terrain by context lifetime identity; the
    /// host model retains only weak references after those inputs drain.
    /// There is no CPU grid fallback. Enqueue performs only device submission.
    pub fn prepare_grid_cuda(
        &self,
        spec: GridSpec,
        context: usize,
        stream: usize,
    ) -> Result<DirectGrid> {
        #[cfg(feature = "cuda")]
        {
            DirectGrid::prepare(self.resources.clone(), spec, context, stream)
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (spec, context, stream);
            Err(Error::Unsupported(
                "missing-capability: physical CUDA producer is omitted".into(),
            ))
        }
    }
}
