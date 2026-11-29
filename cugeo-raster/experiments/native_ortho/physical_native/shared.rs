// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Caller-scoped immutable host preparation. Entry limits bound retention only;
//! outstanding Arc leases and construction storage belong to caller admission.

use super::{calibration, inputs, math, metadata, terrain, Error, Result};
use std::{
    collections::VecDeque,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};

pub use cugeo_raster::FileIdentity;

pub struct Cache<K, T> {
    limit: usize,
    entries: Mutex<VecDeque<(K, Arc<T>)>>,
}
impl<K: PartialEq + Send, T: Send + Sync> Cache<K, T> {
    pub fn new(limit: usize) -> Self {
        Self {
            limit,
            entries: Mutex::new(VecDeque::new()),
        }
    }
    pub fn get(&self, key: K, build: impl FnOnce() -> Result<T>) -> Result<Arc<T>> {
        if self.limit == 0 {
            return build().map(Arc::new);
        }
        // Holding the owner lock through publication prevents failed builders
        // from detaching a replacement and serializes concurrent misses.
        let mut entries = self
            .entries
            .lock()
            .map_err(|_| Error::new(5, "resource owner poisoned"))?;
        if let Some(index) = entries.iter().position(|(k, _)| *k == key) {
            let entry = entries.remove(index).unwrap();
            let value = entry.1.clone();
            entries.push_back(entry);
            return Ok(value);
        }
        let value = Arc::new(build()?);
        if entries.len() == self.limit {
            entries.pop_front();
        }
        entries.push_back((key, value.clone()));
        Ok(value)
    }
}

#[derive(PartialEq)]
struct CalibrationKey {
    datastrip: FileIdentity,
    files: Vec<(PathBuf, FileIdentity)>,
    bands: Vec<String>,
    auto: bool,
}
#[derive(PartialEq)]
struct HgtKey {
    file: FileIdentity,
    size: usize,
    west: i32,
    south: i32,
}

pub struct Resources {
    pub(super) device_tiles: Mutex<Option<Arc<terrain::TileResources>>>,
    documents: Cache<FileIdentity, metadata::Document>,
    calibration: Cache<CalibrationKey, (math::Gipp, Vec<PathBuf>)>,
    geoids: Cache<FileIdentity, terrain::Geoid>,
    hgt: Cache<HgtKey, Vec<f64>>,
}
impl Resources {
    /// Each limit counts retained entries of one typed representation. Zero
    /// disables retention. Eviction/owner destruction never invalidates a lease.
    pub fn new(metadata: usize, calibration: usize, geoids: usize, hgt: usize) -> Self {
        Self {
            device_tiles: Mutex::new(None),
            documents: Cache::new(metadata),
            calibration: Cache::new(calibration),
            geoids: Cache::new(geoids),
            hgt: Cache::new(hgt),
        }
    }
    pub fn datastrip(&self, path: &Path) -> Result<Arc<metadata::Document>> {
        let key = FileIdentity::capture(path)?;
        self.documents.get(key.clone(), || {
            let value = inputs::read(path, 1)?;
            key.unchanged()?;
            Ok(value)
        })
    }
    pub fn calibration(
        &self,
        folder: &Path,
        datastrip: &FileIdentity,
        root: metadata::Field<'_>,
        bands: &[math::Band],
        auto: bool,
    ) -> Result<Arc<(math::Gipp, Vec<PathBuf>)>> {
        let key = CalibrationKey {
            datastrip: datastrip.clone(),
            files: calibration::inventory(folder)?
                .iter()
                .map(|p| Ok((p.clone(), FileIdentity::capture(p)?)))
                .collect::<Result<_>>()?,
            bands: bands.iter().map(|b| b.name.clone()).collect(),
            auto,
        };
        let files = key.files.clone();
        datastrip.unchanged()?;
        self.calibration.get(key, || {
            let value = calibration::load(folder, root, bands, auto)?;
            datastrip.unchanged()?;
            let after = calibration::inventory(folder)?
                .iter()
                .map(|p| Ok((p.clone(), FileIdentity::capture(p)?)))
                .collect::<Result<Vec<_>>>()?;
            if after != files {
                return Err(Error::invalid("GIPP inventory changed during preparation"));
            }
            Ok(value)
        })
    }
    pub fn geoid(&self, path: &Path) -> Result<Arc<terrain::Geoid>> {
        let key = FileIdentity::capture(path)?;
        self.geoids.get(key.clone(), || {
            let value = terrain::Geoid::read(path).map_err(super::terrain_error)?;
            key.unchanged()?;
            Ok(value)
        })
    }
    pub fn hgt(&self, tile: &cugeo_raster::HgtTile) -> Result<Arc<Vec<f64>>> {
        tile.validate_descriptor()
            .map_err(|e| Error::invalid(e.to_string()))?;
        let key = HgtKey {
            file: FileIdentity::capture(&tile.path)?,
            size: tile.size,
            west: tile.west,
            south: tile.south,
        };
        let file = key.file.clone();
        self.hgt.get(key, || {
            let value = tile
                .read_nodes()
                .map_err(|e| Error::invalid(e.to_string()))?;
            file.unchanged()?;
            Ok(value)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn concurrent_reuse_eviction_and_owner_close_preserve_leases() {
        let cache = Arc::new(Cache::new(1));
        let start = Arc::new(std::sync::Barrier::new(8));
        let handles: Vec<_> = (0..8)
            .map(|_| {
                let (cache, start) = (cache.clone(), start.clone());
                std::thread::spawn(move || {
                    start.wait();
                    cache.get(1, || Ok(vec![7; 8])).unwrap()
                })
            })
            .collect();
        let values: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        assert!(values.iter().all(|v| Arc::ptr_eq(v, &values[0])));
        cache.get(2, || Ok(vec![9; 8])).unwrap();
        drop(cache);
        assert!(values.iter().all(|v| **v == vec![7; 8]));
    }
    #[test]
    fn failure_is_retryable_and_hits_refresh_eviction_order() {
        let cache = Cache::new(2);
        assert!(cache
            .get(1, || Err::<u32, _>(Error::new(3, "failure")))
            .is_err());
        let first = cache.get(1, || Ok(1)).unwrap();
        let second = cache.get(2, || Ok(2)).unwrap();
        assert!(Arc::ptr_eq(
            &first,
            &cache.get(1, || panic!("hit rebuilt")).unwrap()
        ));
        cache.get(3, || Ok(3)).unwrap();
        assert!(Arc::ptr_eq(
            &first,
            &cache.get(1, || panic!("LRU hit evicted")).unwrap()
        ));
        assert!(!Arc::ptr_eq(&second, &cache.get(2, || Ok(2)).unwrap()));
    }
    #[test]
    fn invalid_hgt_precedes_file_lookup() {
        let resources = Resources::new(1, 1, 1, 1);
        for (size, west, south) in [(0, 0, 0), (1201, 180, 0), (1201, 0, 90)] {
            let error = resources
                .hgt(&cugeo_raster::HgtTile {
                    path: "missing.hgt".into(),
                    size,
                    west,
                    south,
                })
                .unwrap_err();
            assert_eq!(error.kind, 1);
        }
    }
    #[test]
    fn versioned_hgt_reuses_orthometric_nodes_and_rebuilds_replacements() {
        let folder = std::env::temp_dir().join(format!("cugeo-resources-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let path = folder.join("N00E000.hgt");
        let mut bytes = vec![0_u8; 1201 * 1201 * 2];
        bytes[..2].copy_from_slice(&(-123_i16).to_be_bytes());
        bytes[2..4].copy_from_slice(&i16::MIN.to_be_bytes());
        std::fs::write(&path, &bytes).unwrap();
        let tile = cugeo_raster::HgtTile {
            path: path.clone(),
            size: 1201,
            west: 0,
            south: 0,
        };
        let resources = Resources::new(1, 1, 1, 1);
        let first = resources.hgt(&tile).unwrap();
        assert!(Arc::ptr_eq(&first, &resources.hgt(&tile).unwrap()));
        assert_eq!(first[0], -123.0);
        assert!(first[1].is_nan());
        assert!(first[2..].iter().all(|v| *v == 0.0));
        let replacement = folder.join("replacement.hgt");
        bytes[..2].copy_from_slice(&456_i16.to_be_bytes());
        std::fs::write(&replacement, bytes).unwrap();
        std::fs::rename(replacement, &path).unwrap();
        let second = resources.hgt(&tile).unwrap();
        assert!(!Arc::ptr_eq(&first, &second));
        assert_eq!(second[0], 456.0);
        assert_eq!(first[0], -123.0);
        let weak = Arc::downgrade(&second);
        drop(resources);
        assert_eq!(second[0], 456.0);
        drop(second);
        assert!(weak.upgrade().is_none());
        std::fs::remove_dir_all(folder).unwrap();
    }
}
