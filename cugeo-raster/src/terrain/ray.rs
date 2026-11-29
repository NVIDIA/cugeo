// SPDX-FileCopyrightText: Copyright 2013-2022 CS GROUP
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::{
    TerrainDataType, TerrainGrid, TerrainOptions, TerrainPlan, TerrainVerticalReference,
    TerrainView,
};
use crate::{Error, FileIdentity, HgtIndex, RasterSource, Result};
use std::path::Path;

#[cfg(feature = "cuda")]
pub(crate) const DEVICE_INTERFACE: usize = 1;

pub(crate) struct RayTerrain {
    heights: Vec<f64>,
    tree: Vec<f64>,
    metadata: Vec<f64>,
    identities: Vec<FileIdentity>,
    _lease: crate::MemoryAdmissionLease,
    paths: Vec<std::path::PathBuf>,
    known_peak: usize,
    #[cfg(feature = "cuda")]
    devices: std::sync::Mutex<std::collections::BTreeMap<(u32, u64), CachedDeviceRayTerrain>>,
}

#[cfg(feature = "cuda")]
struct CachedDeviceRayTerrain {
    snapshot: std::sync::Weak<DeviceRayTerrain>,
    _owner: std::sync::Arc<dyn Send + Sync>,
}

#[cfg(feature = "cuda")]
pub(crate) struct DeviceRayTerrain {
    pub(crate) fields: [crate::CudaBipAllocation; 3],
    pub(crate) tiles: i32,
    _owner: std::sync::Arc<dyn Send + Sync>,
    _cache_owner: std::sync::Arc<dyn Send + Sync>,
}

fn reserve(values: &mut Vec<f64>, count: usize) -> Result<()> {
    values
        .try_reserve_exact(count)
        .map_err(|_| Error::ResourceLimit("terrain host allocation".into()))
}

fn tree_shape(size: usize) -> Vec<(usize, usize)> {
    let (mut rows, mut cols) = (size, size);
    let mut shapes = Vec::new();
    while rows.min(cols) > 1 {
        if shapes.len() % 2 == 0 {
            cols = cols.div_ceil(2);
        } else {
            rows = rows.div_ceil(2);
        }
        shapes.push((rows, cols));
    }
    shapes
}

impl RayTerrain {
    pub(crate) fn prepare(dem: &Path, geoid: &Path, budget: usize) -> Result<Self> {
        let index = HgtIndex::scan(dem)?;
        if index.cells.is_empty() || index.cells.len() > i32::MAX as usize {
            return Err(Error::InvalidArgument(
                "nonempty bounded HGT inventory required".into(),
            ));
        }
        let geoid_identity = FileIdentity::capture(geoid)?;
        let source = RasterSource::open(geoid)?;
        let info = source.info();
        let image = info
            .images
            .first()
            .ok_or_else(|| Error::InvalidArgument("geoid image".into()))?;
        if !matches!(info.epsg, Some(4326 | 4979)) || image.bands != 1 {
            return Err(Error::Unsupported(
                "EGM96 geoid needs one WGS84 longitude/latitude band".into(),
            ));
        }
        let transform = info
            .transform
            .ok_or_else(|| Error::InvalidArgument("geoid transform".into()))?;
        let geoid_count = image
            .width
            .checked_mul(image.height)
            .ok_or_else(|| Error::ResourceLimit("geoid extent".into()))?;
        let mut heights_count = 0usize;
        let mut tree_count = 0usize;
        let mut transient = geoid_count
            .checked_mul(16)
            .ok_or_else(|| Error::ResourceLimit("geoid decode extent".into()))?;
        for tile in index.cells.values() {
            let nodes = tile.size * tile.size;
            heights_count = heights_count
                .checked_add(nodes)
                .ok_or_else(|| Error::ResourceLimit("HGT extent".into()))?;
            tree_count = tree_count
                .checked_add(
                    tree_shape(tile.size)
                        .iter()
                        .map(|(r, c)| r * c)
                        .sum::<usize>(),
                )
                .ok_or_else(|| Error::ResourceLimit("terrain tree extent".into()))?;
            transient = transient.max(geoid_count * 8 + nodes * 10);
        }
        let retained = heights_count
            .checked_add(tree_count)
            .and_then(|n| n.checked_add(index.cells.len() * 64))
            .and_then(|n| n.checked_mul(8))
            .filter(|n| *n <= isize::MAX as usize)
            .ok_or_else(|| Error::ResourceLimit("terrain storage extent".into()))?;
        let admission = crate::MemoryAdmission::try_new(budget, 2)?;
        let admit = |bytes| match admission.try_admit(bytes, 8)? {
            crate::MemoryAdmissionResult::Acquired(lease) => Ok(lease),
            crate::MemoryAdmissionResult::WouldBlock => Err(Error::ResourceLimit(
                "prepared terrain exceeds memory budget".into(),
            )),
        };
        let lease = admit(retained)?;
        let _transient = admit(transient)?;
        let geoid_nodes = source.read_terrain_nodes(1.0, TerrainVerticalReference::Orthometric)?;
        let plan = TerrainPlan::raster(
            TerrainGrid::new(image.width, image.height, transform, "EPSG:4326")?,
            TerrainOptions {
                dtype: TerrainDataType::F64,
                ..TerrainOptions::default()
            },
        )?;
        let view = unsafe {
            TerrainView::from_raw(
                geoid_nodes.as_ptr().cast(),
                geoid_nodes.len() * 8,
                image.width,
                image.height,
                image.width * 8,
                8,
                TerrainDataType::F64,
                None,
            )?
        };
        let paths = std::iter::once(geoid.to_path_buf())
            .chain(index.cells.values().map(|tile| tile.path.clone()))
            .collect();
        let mut result = Self {
            heights: Vec::new(),
            tree: Vec::new(),
            metadata: Vec::new(),
            identities: vec![geoid_identity],
            _lease: lease,
            paths,
            known_peak: retained + transient,
            #[cfg(feature = "cuda")]
            devices: std::sync::Mutex::new(std::collections::BTreeMap::new()),
        };
        reserve(&mut result.heights, heights_count)?;
        reserve(&mut result.tree, tree_count)?;
        reserve(&mut result.metadata, index.cells.len() * 64)?;
        for tile in index.cells.values() {
            let identity = FileIdentity::capture(&tile.path)?;
            let raw = tile.read_nodes()?;
            let start = result.heights.len();
            let n = tile.size;
            for row in 0..n {
                let lat = tile.south as f64 + row as f64 / (n - 1) as f64;
                for col in 0..n {
                    let lon = tile.west as f64 + col as f64 / (n - 1) as f64;
                    let undulation = plan.sample(&view, lon, lat).map_err(|_| {
                        Error::InvalidArgument("geoid does not cover demanded terrain nodes".into())
                    })?;
                    result
                        .heights
                        .push(raw[(n - 1 - row) * n + col] + undulation);
                }
            }
            identity.unchanged()?;
            result.identities.push(identity);
            let mut meta = [0.0; 64];
            meta[0] = n as f64;
            meta[1] = n as f64;
            meta[2] = (tile.south as f64).to_radians();
            meta[3] = (tile.west as f64).to_radians();
            meta[4] = (1.0 / (n - 1) as f64).to_radians();
            meta[5] = meta[4];
            meta[6] = f64::INFINITY;
            meta[7] = f64::NEG_INFINITY;
            for &v in &result.heights[start..] {
                if v.is_finite() {
                    meta[6] = meta[6].min(v);
                    meta[7] = meta[7].max(v);
                }
            }
            if !meta[6].is_finite() {
                return Err(Error::InvalidArgument("terrain has no finite nodes".into()));
            }
            meta[8] = start as f64;
            meta[9] = result.tree.len() as f64;
            meta[11] = tile.west as f64;
            meta[12] = tile.south as f64;
            let shapes = tree_shape(n);
            let mut offsets = vec![0; shapes.len()];
            let mut count = 0;
            for i in (0..shapes.len()).rev() {
                offsets[i] = count;
                count += shapes[i].0 * shapes[i].1;
            }
            reserve(&mut result.tree, count)?;
            let base = result.tree.len();
            result.tree.resize(base + count, f64::INFINITY);
            for (level, &(rows, cols)) in shapes.iter().enumerate() {
                for row in 0..rows {
                    for col in 0..cols {
                        let value = if level == 0 {
                            let (r, c) = (row, 2 * col);
                            let mut value = f64::NEG_INFINITY;
                            for dr in 0..=1 {
                                for dc in 0..=2 {
                                    let h = result.heights
                                        [start + (r + dr).min(n - 1) * n + (c + dc).min(n - 1)];
                                    value = if h.is_finite() {
                                        value.max(h)
                                    } else {
                                        f64::INFINITY
                                    };
                                }
                            }
                            value
                        } else {
                            let (pr, pc) = shapes[level - 1];
                            let (ar, ac, br, bc) = if level % 2 == 1 {
                                (2 * row, col, (2 * row + 1).min(pr - 1), col)
                            } else {
                                (row, 2 * col, row, (2 * col + 1).min(pc - 1))
                            };
                            result.tree[base + offsets[level - 1] + ar * pc + ac]
                                .max(result.tree[base + offsets[level - 1] + br * pc + bc])
                        };
                        result.tree[base + offsets[level] + row * cols + col] = value;
                    }
                }
            }
            meta[10] = shapes.len() as f64;
            for (i, &offset) in offsets.iter().rev().enumerate() {
                meta[13 + i] = offset as f64;
            }
            result.metadata.extend_from_slice(&meta);
        }
        result.identities[0].unchanged()?;
        Ok(result)
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn payload(&self) -> [&[f64]; 3] {
        [&self.heights, &self.tree, &self.metadata]
    }
    pub(crate) fn known_memory(&self) -> (usize, usize) {
        (
            (self.heights.capacity() + self.tree.capacity() + self.metadata.capacity()) * 8,
            self.known_peak,
        )
    }
    #[cfg(feature = "cuda")]
    pub(crate) fn cached_device(
        &self,
        identity: crate::cuda::ContextIdentity,
    ) -> Result<Option<std::sync::Arc<DeviceRayTerrain>>> {
        identity.validate()?;
        let mut cache = self
            .devices
            .lock()
            .map_err(|_| Error::Internal("terrain device cache poisoned".into()))?;
        cache.retain(|_, entry| entry.snapshot.strong_count() != 0);
        Ok(cache
            .get(&identity.key())
            .and_then(|entry| entry.snapshot.upgrade()))
    }
    #[cfg(feature = "cuda")]
    pub(crate) fn device_bytes(&self) -> Result<usize> {
        let payload = self.payload().iter().try_fold(0usize, |n, values| {
            crate::io::host_memory::add(n, crate::cuda::buffer::capacity(values.len() * 8)?)
        })?;
        crate::io::host_memory::add(payload, crate::MemoryAdmission::required_control_bytes(3)?)
    }
    #[cfg(feature = "cuda")]
    pub(crate) fn device_cache_bytes() -> usize {
        // Weak entries retain the Arc backing after the device fields retire.
        std::mem::size_of::<DeviceRayTerrain>()
            + 2 * std::mem::size_of::<usize>()
            + std::mem::size_of::<((u32, u64), CachedDeviceRayTerrain)>()
    }
    #[cfg(feature = "cuda")]
    pub(crate) fn prepare_device(
        &self,
        identity: crate::cuda::ContextIdentity,
        binding: &crate::cuda::StreamBinding,
        owner: std::sync::Arc<dyn Send + Sync>,
        cache_owner: std::sync::Arc<dyn Send + Sync>,
    ) -> Result<std::sync::Arc<DeviceRayTerrain>> {
        identity.validate()?;
        if identity.context() != binding.context {
            return Err(Error::InvalidArgument(
                "terrain preparation context differs from stream".into(),
            ));
        }
        let mut cache = self
            .devices
            .lock()
            .map_err(|_| Error::Internal("terrain device cache poisoned".into()))?;
        cache.retain(|_, entry| entry.snapshot.strong_count() != 0);
        if let Some(found) = cache
            .get(&identity.key())
            .and_then(|entry| entry.snapshot.upgrade())
        {
            return Ok(found);
        }
        let payload = self.payload().iter().try_fold(0usize, |n, values| {
            crate::io::host_memory::add(n, crate::cuda::buffer::capacity(values.len() * 8)?)
        })?;
        let admission = crate::MemoryAdmission::try_new(payload, 3)?;
        let upload = |values: &[f64]| unsafe {
            crate::cuda::buffer::upload(
                values.as_ptr().cast(),
                values.len() * 8,
                binding,
                &admission,
            )
        };
        let fields = [
            upload(&self.heights)?,
            upload(&self.tree)?,
            upload(&self.metadata)?,
        ];
        let result = std::sync::Arc::new(DeviceRayTerrain {
            fields,
            tiles: (self.metadata.len() / 64) as i32,
            _owner: owner,
            _cache_owner: cache_owner.clone(),
        });
        cache.insert(
            identity.key(),
            CachedDeviceRayTerrain {
                snapshot: std::sync::Arc::downgrade(&result),
                _owner: cache_owner,
            },
        );
        Ok(result)
    }
    pub(crate) fn inspect(&self) -> serde_json::Value {
        serde_json::json!({"resources":self.paths,"tile_count":self.metadata.len()/64,
            "terrain_height_reference":"EGM96 orthometric", "prepared_height_reference":"WGS84 ellipsoid",
            "geoid_applications":1,"known_retained_host_bytes":(self.heights.len()+self.tree.len()+self.metadata.len())*8})
    }
}
