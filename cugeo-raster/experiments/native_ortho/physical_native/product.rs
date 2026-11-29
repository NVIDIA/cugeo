// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::{inputs, metadata::Field, Error, Result};
use serde::Serialize;
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

#[derive(Clone, Serialize)]
pub struct Granule {
    pub metadata_path: PathBuf,
    pub path: PathBuf,
    pub name: String,
    pub detector: String,
    pub position: i64,
    pub pixel_origin: i64,
    pub sizes: BTreeMap<i64, (i64, i64)>,
    pub images: BTreeMap<String, PathBuf>,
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
#[derive(Serialize)]
pub struct Product {
    pub root: PathBuf,
    pub datastrip: PathBuf,
    pub granules: Vec<Granule>,
}
pub fn sorted(path: &Path) -> Result<Vec<PathBuf>> {
    let mut paths = std::fs::read_dir(path)
        .map_err(|e| Error::invalid(format!("{}: {e}", path.display())))?
        .map(|e| e.map(|e| e.path()))
        .collect::<std::io::Result<Vec<_>>>()
        .map_err(|e| Error::invalid(e.to_string()))?;
    paths.sort();
    Ok(paths)
}
fn read_granule(path: &Path, explicit: bool) -> Result<Granule> {
    let files = sorted(path)?;
    let metadata: Vec<_> = files
        .iter()
        .filter(|p| {
            let n = p.file_name().unwrap().to_string_lossy();
            p.is_file()
                && n.contains("_MTD_L1")
                && n.contains("_GR_")
                && (!explicit || n.ends_with(".xml"))
        })
        .collect();
    if metadata.is_empty() || (explicit && metadata.len() != 1) {
        return Err(Error::invalid(format!(
            "granule metadata selection {}",
            path.display()
        )));
    }
    let doc = inputs::read(metadata[metadata.len() - 1], 2)?;
    let f = doc.root();
    let mut sizes = BTreeMap::new();
    for s in f.get("sizes")?.list()? {
        sizes.insert(
            s.get("resolution")?.integer()?,
            (s.get("rows")?.integer()?, s.get("columns")?.integer()?),
        );
    }
    let mut images = BTreeMap::new();
    let folder = path.join("IMG_DATA");
    if folder.is_dir() {
        for image in sorted(&folder)? {
            if image.is_file()
                && image.extension().is_some()
                && (!explicit || image.extension().unwrap() == "jp2")
            {
                let token = image
                    .file_stem()
                    .unwrap()
                    .to_string_lossy()
                    .rsplit('_')
                    .next()
                    .unwrap()
                    .to_owned();
                images.insert(token, image);
            }
        }
    }
    if explicit && images.is_empty() {
        return Err(Error::invalid("no full granule image assets"));
    }
    Ok(Granule {
        metadata_path: metadata[metadata.len() - 1].clone(),
        path: path.into(),
        name: path
            .file_name()
            .ok_or_else(|| Error::invalid("granule path name"))?
            .to_string_lossy()
            .into_owned(),
        detector: f.get("detector")?.text()?.trim_start_matches('D').into(),
        position: f.get("position")?.integer()?,
        pixel_origin: f.get("pixel_origin")?.integer()?,
        sizes,
        images,
    })
}
impl Product {
    pub fn open(root: &Path, datastrip: Option<&Path>) -> Result<Self> {
        if let Some(ds) = datastrip {
            if !ds.is_file() {
                return Err(Error::invalid("missing datastrip metadata"));
            }
            return Ok(Self {
                root: root.into(),
                datastrip: ds.into(),
                granules: vec![read_granule(root, true)?],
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
            return Err(Error::invalid("missing datastrip metadata"));
        }
        let mut granules = Vec::new();
        let gr = root.join("GRANULE");
        if gr.is_dir() {
            for path in sorted(&gr)?.into_iter().filter(|p| p.is_dir()) {
                granules.push(read_granule(&path, false)?);
            }
        }
        Ok(Self {
            root: root.into(),
            datastrip: ds,
            granules,
        })
    }
    pub fn selected(&self, detector: &str, root: Field<'_>) -> Result<Vec<Granule>> {
        let mut listed = BTreeMap::new();
        for d in root.get("granule_positions")?.list()? {
            if d.get("detector")?.text()? == detector {
                for p in d.get("positions")?.list()? {
                    listed.insert(
                        p.get("granule")?.text()?.to_owned(),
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
        if selected.is_empty() || selected.iter().any(|g| !listed.contains_key(&g.name)) {
            return Err(Error::invalid(format!(
                "no listed granules or unlisted granules for D{detector}"
            )));
        }
        selected.sort_by_key(|g| g.position);
        Ok(selected)
    }
    pub fn vrt(&self, detector: &str, band: &str) -> PathBuf {
        let name = self
            .datastrip
            .file_name()
            .unwrap()
            .to_string_lossy()
            .replace(".xml", &format!("_D{detector}_{band}.vrt"))
            .replace("_MTD_", "_GEO_");
        self.datastrip.parent().unwrap().join("GEO_DATA").join(name)
    }
}
