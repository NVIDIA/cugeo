// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::{
    inputs,
    math::{Band, Gipp},
    metadata::Field,
    Error, Result,
};
use crate::memory::{Buffer as Vec, PathBuf};
use std::path::Path;

fn inventory(root: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    for entry in
        std::fs::read_dir(root).map_err(|e| Error::new(4, format!("{}: {e}", root.display())))?
    {
        let entry = entry.map_err(|e| Error::new(4, e.to_string()))?;
        let kind = entry
            .file_type()
            .map_err(|e| Error::new(4, e.to_string()))?;
        if kind.is_dir() {
            inventory(&entry.path(), out)?;
        } else if kind.is_file()
            && entry
                .path()
                .extension()
                .is_some_and(|s| s == "DBL" || s == "xml" || s == "XML")
        {
            out.push(entry.path().into());
        }
    }
    Ok(())
}

pub fn load(folder: &Path, root: Field<'_>, bands: &[Band]) -> Result<(Gipp, Vec<PathBuf>)> {
    let mut files = Vec::new();
    inventory(folder, &mut files)?;
    files.sort();
    let mut resources = Vec::new();
    let mut spacecraft = None;
    let mut viewing = crate::memory::Map::new();
    for reference in root.get("gipp_list")?.list()? {
        let kind = reference.get("type")?.text()?;
        if !matches!(kind, "GIP_SPAMOD" | "GIP_VIEDIR" | "GIP_BLINDP") {
            continue;
        }
        let name = reference.get("name")?.text()?;
        let selected: Vec<_> = files
            .iter()
            .filter(|p| p.file_stem().and_then(|s| s.to_str()) == Some(name))
            .collect();
        if selected.is_empty() {
            return Err(Error::new(
                4,
                format!("missing extracted calibration payload: {name}"),
            ));
        }
        if selected.len() != 1 {
            return Err(Error::invalid(format!(
                "one extracted calibration payload required: {name}"
            )));
        }
        let path = selected[0];
        let doc = inputs::read(
            path,
            match kind {
                "GIP_SPAMOD" => 4,
                "GIP_VIEDIR" => 3,
                _ => 5,
            },
        )?;
        if doc.root().get("version")?.text()? != reference.get("version")?.text()? {
            return Err(Error::invalid(format!(
                "calibration version mismatch: {}",
                path.display()
            )));
        }
        if kind == "GIP_SPAMOD" {
            if spacecraft.is_some() {
                return Err(Error::invalid("ambiguous spacecraft calibration"));
            }
            spacecraft = Some(inputs::spacecraft(doc.root())?);
        } else if kind == "GIP_VIEDIR" {
            let index = doc.root().get("band_index")?.integer()?;
            if let Some(band) = bands.iter().find(|b| b.index == index) {
                if viewing
                    .insert(band.name.clone(), inputs::viewing(doc.root(), band)?)
                    .is_some()
                {
                    return Err(Error::invalid("ambiguous viewing calibration"));
                }
            }
        }
        resources.push(path.clone());
    }
    let mut gipp = spacecraft.ok_or_else(|| Error::invalid("missing spacecraft calibration"))?;
    if viewing.len() != bands.len() {
        return Err(Error::invalid("missing viewing calibration"));
    }
    gipp.viewing = viewing;
    Ok((gipp, resources))
}
