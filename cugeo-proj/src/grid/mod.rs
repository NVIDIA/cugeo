// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Geodetic correction grids: bounded GeoTIFF interpretation, content
//! verification, and a store that shares decoded grids by content digest.

#[cfg(feature = "cuda")]
mod device;
mod geodetic;
mod host_memory;
mod tiff;

#[cfg(feature = "cuda")]
pub(crate) use device::{device_grid, DeviceGrid};

pub use geodetic::{GeodeticGrid, GridKind, Registration, Subgrid};

use crate::proj::crs::preparation::{arc_control_bytes, exhausted, HeapStorage, Preparation};
use crate::{Error, Result};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::io::Read;
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock, Weak};

const MINIMUM_LIBTIFF: (u32, u32, u32) = (4, 5, 1);

type Store = Mutex<HashMap<String, Weak<GeodeticGrid>>>;

fn store() -> &'static Store {
    static STORE: OnceLock<Store> = OnceLock::new();
    STORE.get_or_init(Default::default)
}

fn check_libtiff(budget: &Preparation) -> Result<()> {
    budget.scoped(|| {
        let version = tiff::libtiff_version(budget)?;
        let mut parts = version
            .split('.')
            .filter_map(|part| part.parse::<u32>().ok());
        let found = (
            parts.next().unwrap_or(0),
            parts.next().unwrap_or(0),
            parts.next().unwrap_or(0),
        );
        if found < MINIMUM_LIBTIFF {
            return Err(budget.error(
                Error::Unsupported,
                format_args!("libtiff {version} is older than the required 4.5.1"),
            ));
        }
        Ok(())
    })
}

/// The error for a grid file that cannot be read: `Error::MissingResource`
/// when the file is absent, and `Error::Io` otherwise.
pub(crate) fn grid_file_error(path: &Path, error: std::io::Error, budget: &Preparation) -> Error {
    let kind: fn(String) -> Error = if error.kind() == std::io::ErrorKind::NotFound {
        Error::MissingResource
    } else {
        Error::Io
    };
    budget.error(kind, format_args!("grid {}: {error}", path.display()))
}

/// One grid that an operation binds, by the name the operation uses.
#[derive(Debug, Clone, Serialize)]
pub struct PreparedGrid {
    pub name: String,
    #[serde(serialize_with = "serialize_grid")]
    pub grid: Arc<GeodeticGrid>,
    pub sample_bytes: usize,
}

impl HeapStorage for PreparedGrid {
    fn heap_bytes(&self) -> Result<usize> {
        self.name
            .heap_bytes()?
            .checked_add(self.grid.heap_bytes()?)
            .ok_or_else(exhausted)
    }
    fn clone_bytes(&self) -> Result<usize> {
        self.name.clone_bytes()
    }
}

fn store_storage(capacity: usize) -> Result<usize> {
    crate::proj::crs::preparation::hashmap_storage::<String, Weak<GeodeticGrid>>(capacity)
}

fn serialize_grid<S: serde::Serializer>(
    grid: &Arc<GeodeticGrid>,
    serializer: S,
) -> std::result::Result<S::Ok, S::Error> {
    grid.as_ref().serialize(serializer)
}

/// Read, verify, and decode a grid inside `directory`.
///
/// The file is read once. Its SHA-256 digest is computed over those bytes and
/// compared with `expected_sha256` when given. The same bytes are decoded.
pub(crate) fn prepare_grid(
    name: &str,
    path: &Path,
    directory: &Path,
    expected_sha256: Option<&str>,
    budget: &Preparation,
) -> Result<PreparedGrid> {
    let output_storage = std::cell::Cell::new(0);
    budget.scoped_with(
        || {
            check_libtiff(budget)?;
            let io = |error| grid_file_error(path, error, budget);
            let canonical = crate::resolution::canonical_path(path, budget, io)?;
            let directory = crate::resolution::canonical_path(directory, budget, |error| {
                budget.error(
                    Error::Io,
                    format_args!("resource directory {}: {error}", directory.display()),
                )
            })?;
            if !canonical.starts_with(&directory) {
                return Err(budget.error(
                    Error::Unsupported,
                    format_args!(
                        "grid {} resolves outside the resource directory",
                        path.display()
                    ),
                ));
            }
            budget.check(
                canonical
                    .as_os_str()
                    .len()
                    .checked_add(1)
                    .ok_or_else(exhausted)?,
            )?;
            let mut file = std::fs::File::open(&canonical).map_err(io)?;
            let length =
                usize::try_from(file.metadata().map_err(io)?.len()).map_err(|_| exhausted())?;
            let mut bytes = budget.vector(length)?;
            let mut chunk = [0u8; 8192];
            loop {
                let count = match file.read(&mut chunk) {
                    Ok(count) => count,
                    Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(error) => return Err(io(error)),
                };
                if count == 0 {
                    break;
                }
                budget.extend_slice(&mut bytes, &chunk[..count])?;
            }
            let sha256 = budget.format(format_args!("{:x}", Sha256::digest(&bytes)))?;
            if let Some(expected) = expected_sha256 {
                if expected != sha256 {
                    return Err(budget.error(
                        Error::Unsupported,
                        format_args!(
                            "grid {name} has SHA-256 {sha256}; the record requires {expected}"
                        ),
                    ));
                }
            }
            let lock = || budget.error(Error::Io, format_args!("grid store lock poisoned"));
            let cached = store()
                .lock()
                .map_err(|_| lock())?
                .get(&sha256)
                .and_then(Weak::upgrade);
            let mut created_grid = false;
            let grid = match cached {
                Some(grid) => {
                    budget.external(grid.heap_bytes()?)?;
                    grid
                }
                None => {
                    let decoded = geodetic::decode(&bytes, name, budget.cloned(&sha256)?, budget)?;
                    let grid = budget.arc(decoded)?;
                    let mut entries = store().lock().map_err(|_| lock())?;
                    entries.retain(|_, entry| entry.strong_count() > 0);
                    match entries.get(&sha256).and_then(Weak::upgrade) {
                        Some(existing) => {
                            budget.external(existing.heap_bytes()?)?;
                            existing
                        }
                        None => {
                            if entries.len() == entries.capacity() {
                                let controls = store_storage(
                                    entries.len().checked_add(1).ok_or_else(exhausted)?,
                                )?;
                                budget.retain(controls)?;
                                entries.try_reserve(1).map_err(|_| exhausted())?;
                                budget.persist(controls)?;
                            }
                            let controls = sha256
                                .capacity()
                                .checked_add(arc_control_bytes::<GeodeticGrid>()?)
                                .ok_or_else(exhausted)?;
                            entries.insert(sha256, Arc::downgrade(&grid));
                            budget.persist(controls)?;
                            created_grid = true;
                            grid
                        }
                    }
                }
            };
            let name = budget.string(name)?;
            output_storage.set(
                name.capacity()
                    .checked_add(if created_grid {
                        grid.as_ref().heap_bytes()?
                    } else {
                        0
                    })
                    .ok_or_else(exhausted)?,
            );
            Ok(PreparedGrid {
                name,
                sample_bytes: grid.sample_bytes(),
                grid,
            })
        },
        |_| Ok(output_storage.get()),
    )
}

#[cfg(test)]
mod tests;
