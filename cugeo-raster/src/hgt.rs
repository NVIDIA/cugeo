// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Raw signed big-endian HGT nodes; heights are EGM96 orthometric metres.

use crate::{Error, Result};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
pub struct HgtTile {
    pub path: PathBuf,
    pub size: usize,
    pub west: i32,
    pub south: i32,
}

impl HgtTile {
    /// Validate node extent and degree-cell coordinates without accessing the file.
    pub fn validate_descriptor(&self) -> Result<()> {
        if !matches!(self.size, 1201 | 3601)
            || !(-180..180).contains(&self.west)
            || !(-90..90).contains(&self.south)
        {
            return Err(Error::InvalidArgument(
                "unsupported HGT node extent or degree cell".into(),
            ));
        }
        Ok(())
    }

    /// Decode raw nodes as metres; HGT void -32768 becomes NaN. No geoid is added.
    pub fn read_nodes(&self) -> Result<Vec<f64>> {
        self.validate_descriptor()?;
        let expected = self.size * self.size * 2;
        let file = File::open(&self.path).map_err(|e| Error::Io(e.to_string()))?;
        if file.metadata().map_err(|e| Error::Io(e.to_string()))?.len() != expected as u64 {
            return Err(Error::InvalidArgument(
                "HGT extent changed after inventory".into(),
            ));
        }
        let mut bytes = Vec::with_capacity(expected);
        file.take(expected as u64 + 1)
            .read_to_end(&mut bytes)
            .map_err(|e| Error::Io(e.to_string()))?;
        if bytes.len() != expected {
            return Err(Error::InvalidArgument(
                "HGT extent changed after inventory".into(),
            ));
        }
        Ok(bytes
            .chunks_exact(2)
            .map(|b| {
                let value = i16::from_be_bytes([b[0], b[1]]);
                if value == i16::MIN {
                    f64::NAN
                } else {
                    f64::from(value)
                }
            })
            .collect())
    }
}

pub struct HgtIndex {
    pub cells: BTreeMap<(i32, i32), HgtTile>,
}
impl HgtIndex {
    /// Inventory original 1201/3601-node degree cells in coordinate order.
    /// Duplicate coordinates are invalid, including cells of different resolution.
    pub fn scan(folder: &Path) -> Result<Self> {
        Self::inventory(folder, None)
    }

    /// Inventory only declared cells. Unrelated malformed names, extents and
    /// duplicates are ignored; ambiguous or malformed declared cells are invalid.
    pub fn scan_declared(folder: &Path, cells: &[(i32, i32)]) -> Result<Self> {
        if cells.is_empty()
            || cells
                .iter()
                .any(|&(w, s)| !(-180..180).contains(&w) || !(-90..90).contains(&s))
        {
            return Err(Error::InvalidArgument(
                "declare valid HGT degree cells".into(),
            ));
        }
        Self::inventory(folder, Some(cells))
    }

    fn inventory(folder: &Path, declared: Option<&[(i32, i32)]>) -> Result<Self> {
        if !folder.is_dir() {
            return Err(Error::InvalidArgument(format!(
                "missing HGT directory: {}",
                folder.display()
            )));
        }
        fn walk(folder: &Path, paths: &mut Vec<PathBuf>) -> Result<()> {
            for entry in fs::read_dir(folder).map_err(|e| Error::Io(e.to_string()))? {
                let entry = entry.map_err(|e| Error::Io(e.to_string()))?;
                let path = entry.path();
                if entry
                    .file_type()
                    .map_err(|e| Error::Io(e.to_string()))?
                    .is_dir()
                {
                    walk(&path, paths)?;
                } else if path.extension().is_some_and(|e| e == "hgt") {
                    paths.push(path);
                }
            }
            Ok(())
        }
        let mut paths = Vec::new();
        walk(folder, &mut paths)?;
        paths.sort();
        let mut cells = BTreeMap::new();
        for path in paths {
            let name = path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .as_bytes();
            let coordinate = (|| {
                if name.len() < 7
                    || !matches!(name[0], b'N' | b'n' | b'S' | b's')
                    || !matches!(name[3], b'E' | b'e' | b'W' | b'w')
                    || !name[1..3].iter().chain(&name[4..7]).all(u8::is_ascii_digit)
                {
                    return None;
                }
                let lat = std::str::from_utf8(&name[1..3]).ok()?.parse::<i32>().ok()?;
                let lon = std::str::from_utf8(&name[4..7]).ok()?.parse::<i32>().ok()?;
                Some((
                    if matches!(name[3], b'W' | b'w') {
                        -lon
                    } else {
                        lon
                    },
                    if matches!(name[0], b'S' | b's') {
                        -lat
                    } else {
                        lat
                    },
                ))
            })();
            if declared.is_some_and(|cells| !coordinate.is_some_and(|c| cells.contains(&c))) {
                continue;
            }
            let (west, south) = coordinate.filter(|_| name.len() == 11).ok_or_else(|| {
                Error::InvalidArgument(format!("invalid HGT coordinate name: {}", path.display()))
            })?;
            let bytes = fs::metadata(&path)
                .map_err(|e| Error::Io(e.to_string()))?
                .len();
            let size = ((bytes / 2) as f64).sqrt() as u64;
            if !matches!(size, 1201 | 3601)
                || bytes != size * size * 2
                || !(-90..90).contains(&south)
                || !(-180..180).contains(&west)
            {
                return Err(Error::InvalidArgument(format!(
                    "invalid HGT extent: {}",
                    path.display()
                )));
            }
            if cells
                .insert(
                    (west, south),
                    HgtTile {
                        path,
                        size: size as usize,
                        west,
                        south,
                    },
                )
                .is_some()
            {
                return Err(Error::InvalidArgument(format!(
                    "duplicate HGT degree cell ({west}, {south})"
                )));
            }
        }
        if let Some(declared) = declared {
            for cell in declared {
                if !cells.contains_key(cell) {
                    return Err(Error::InvalidArgument(format!(
                        "missing declared HGT cell {cell:?}"
                    )));
                }
            }
        }
        if cells.is_empty() {
            return Err(Error::InvalidArgument("no supported HGT inputs".into()));
        }
        Ok(Self { cells })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    struct Directory(PathBuf);

    impl Directory {
        fn new() -> Self {
            use std::sync::atomic::{AtomicU64, Ordering};
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let path = std::env::temp_dir().join(format!(
                "cugeo-hgt-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for Directory {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn declared_inventory_and_signed_nodes_preserve_hgt_meaning() {
        let temporary = Directory::new();
        let directory = &temporary.0;
        let path = directory.join("N00E000.hgt");
        let mut file = File::create(&path).unwrap();
        file.set_len(1201 * 1201 * 2).unwrap();
        file.write_all(&[0xff, 0xff, 0, 1, 0x80, 0]).unwrap();
        drop(file);
        let index = HgtIndex::scan(directory).unwrap();
        assert_eq!(index.cells.len(), 1);
        let tile = &index.cells[&(0, 0)];
        assert_eq!((tile.size, tile.west, tile.south), (1201, 0, 0));
        let nodes = tile.read_nodes().unwrap();
        assert_eq!((nodes[0], nodes[1]), (-1.0, 1.0));
        assert!(nodes[2].is_nan());
        assert!(nodes[3..].iter().all(|&value| value == 0.0));
        fs::write(directory.join("broken.hgt"), []).unwrap();
        assert!(matches!(
            HgtIndex::scan(directory),
            Err(Error::InvalidArgument(_))
        ));
        assert_eq!(
            HgtIndex::scan_declared(directory, &[(0, 0)])
                .unwrap()
                .cells
                .len(),
            1
        );
        assert!(matches!(
            HgtIndex::scan_declared(directory, &[(1, 0)]),
            Err(Error::InvalidArgument(_))
        ));
        fs::copy(&path, directory.join("n00e000.hgt")).unwrap();
        assert!(matches!(
            HgtIndex::scan_declared(directory, &[(0, 0)]),
            Err(Error::InvalidArgument(_))
        ));
    }

    #[test]
    fn malformed_tile_descriptors_fail_before_reading() {
        for (size, west, south) in [(0, 0, 0), (1201, i32::MAX, 0), (1201, 0, i32::MAX)] {
            let tile = HgtTile {
                path: PathBuf::from("unused.hgt"),
                size,
                west,
                south,
            };
            assert!(matches!(tile.read_nodes(), Err(Error::InvalidArgument(_))));
        }
    }
    #[test]
    fn invalid_descriptor_precedes_filesystem_access() {
        for (size, west, south) in [(0, 0, 0), (1201, 180, 0), (1201, 0, 90)] {
            let tile = HgtTile {
                path: PathBuf::from("missing.hgt"),
                size,
                west,
                south,
            };
            assert!(matches!(tile.read_nodes(), Err(Error::InvalidArgument(_))));
        }
    }
}
