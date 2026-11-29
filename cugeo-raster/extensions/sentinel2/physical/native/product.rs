// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::{inputs, metadata::Field, Error, Result};
use crate::memory::Map as BTreeMap;
use crate::memory::{Buffer as Vec, PathBuf, Text as String};
use std::path::Path;

#[derive(Clone)]
pub struct Granule {
    pub datastrip_id: String,
    pub metadata_path: PathBuf,
    pub name: String,
    pub detector: String,
    pub position: i64,
    pub pixel_origin: i64,
    pub sizes: BTreeMap<i64, (i64, i64)>,
}
impl Granule {
    pub fn first_line(&self, res: i64) -> Result<i64> {
        let p = self
            .position
            .checked_sub(self.pixel_origin)
            .ok_or_else(|| Error::invalid("granule placement overflow"))?;
        Ok(p.div_euclid(if res == 10 {
            1
        } else if res == 20 {
            2
        } else {
            6
        }))
    }
    pub fn size(&self, res: i64) -> Result<(i64, i64)> {
        self.sizes
            .get(&res)
            .copied()
            .ok_or_else(|| Error::invalid(format!("{} lacks {res}m dimensions", self.name)))
    }
}
pub struct Product {
    pub datastrip: PathBuf,
    pub granules: Vec<Granule>,
}
pub fn sorted(path: &Path) -> Result<Vec<PathBuf>> {
    let mut paths = std::fs::read_dir(path)
        .map_err(|e| Error::new(4, format!("{}: {e}", path.display())))?
        .map(|e| e.map(|e| e.path().into()))
        .collect::<std::io::Result<Vec<_>>>()
        .map_err(|e| Error::new(4, e.to_string()))?;
    paths.sort();
    Ok(paths)
}
fn read_granule(path: &Path) -> Result<Granule> {
    let files = sorted(path)?;
    let metadata: Vec<_> = files
        .iter()
        .filter(|p| {
            let n = p.file_name().unwrap().to_string_lossy();
            p.is_file() && n.contains("_MTD_L1") && n.contains("_GR_") && n.ends_with(".xml")
        })
        .collect();
    if metadata.len() != 1 {
        return Err(Error::invalid(format!(
            "granule metadata selection {}",
            path.display()
        )));
    }
    let doc = inputs::read(metadata[0], 2)?;
    let f = doc.root();
    let mut sizes = BTreeMap::new();
    for s in f.get("sizes")?.list()? {
        sizes.insert(
            s.get("resolution")?.integer()?,
            (s.get("rows")?.integer()?, s.get("columns")?.integer()?),
        );
    }
    Ok(Granule {
        datastrip_id: f.get("datastrip_id")?.text()?.into(),
        metadata_path: metadata[0].clone(),
        name: f.get("granule_id")?.text()?.into(),
        detector: f.get("detector")?.text()?.trim_start_matches('D').into(),
        position: f.get("position")?.integer()?,
        pixel_origin: f.get("pixel_origin")?.integer()?,
        sizes,
    })
}
impl Product {
    pub fn open(root: &Path, datastrip: Option<&Path>) -> Result<Self> {
        if let Some(ds) = datastrip {
            if !ds.is_file() {
                return Err(Error::new(4, "missing datastrip metadata"));
            }
            return Ok(Self {
                datastrip: ds.into(),
                granules: vec![read_granule(root)?],
            });
        }
        let directories: Vec<_> = sorted(&root.join("DATASTRIP"))?
            .into_iter()
            .filter(|p| p.is_dir())
            .collect();
        if directories.len() != 1 {
            return Err(Error::invalid("one datastrip directory required"));
        }
        let dir = &directories[0];
        let name = dir.file_name().unwrap().to_string_lossy();
        let name = name.split("_N").next().unwrap().replace("MSI", "MTD");
        let ds = dir.join(format!("{name}.xml"));
        if !ds.is_file() {
            return Err(Error::new(4, "missing datastrip metadata"));
        }
        let mut granules = Vec::new();
        let gr = root.join("GRANULE");
        if gr.is_dir() {
            for path in sorted(&gr)?.into_iter().filter(|p| p.is_dir()) {
                granules.push(read_granule(&path)?);
            }
        }
        Ok(Self {
            datastrip: ds.into(),
            granules,
        })
    }
    pub fn selected(&self, detector: &str, root: Field<'_>) -> Result<Vec<Granule>> {
        let mut listed: BTreeMap<String, i64> = BTreeMap::new();
        for d in root.get("granule_positions")?.list()? {
            if d.get("detector")?.text()? == detector {
                for p in d.get("positions")?.list()? {
                    listed.insert(
                        p.get("granule")?.text()?.into(),
                        p.get("position")?.integer()?,
                    );
                }
            }
        }
        let mut selected: Vec<_> = self
            .granules
            .iter()
            .filter(|g| g.detector == detector)
            .cloned()
            .collect();
        if selected.is_empty()
            || selected.iter().any(|g| {
                listed.get(g.name.as_str()) != Some(&g.position)
                    || g.datastrip_id
                        != root
                            .get("datastrip_id")
                            .and_then(|v| v.text())
                            .unwrap_or("")
            })
        {
            return Err(Error::invalid(format!(
                "no listed granules or unlisted granules for D{detector}"
            )));
        }
        selected.sort_by_key(|g| g.position);
        Ok(selected)
    }
}
