// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::{Error, HgtIndex, HgtTile, RasterSource, Result, TerrainVerticalReference};
use std::path::{Path, PathBuf};
use std::sync::Arc;

fn admit_hgt<'a>(index: &'a HgtIndex, cells: &[(i32, i32)]) -> Result<Vec<&'a HgtTile>> {
    if cells.is_empty() {
        return Err(Error::InvalidArgument(
            "surface DEM needs declared HGT cells".into(),
        ));
    }
    let mut cells = cells.to_vec();
    cells.sort_unstable();
    cells.dedup();
    let mut tiles = Vec::new();
    for cell in cells {
        let tile = index
            .cells
            .get(&cell)
            .ok_or_else(|| Error::InvalidArgument(format!("missing declared HGT cell {cell:?}")))?;
        tile.validate_descriptor()?;
        if (tile.west, tile.south) != cell {
            return Err(Error::InvalidArgument(
                "HGT inventory coordinate mismatch".into(),
            ));
        }
        tiles.push(tile);
    }
    if tiles.iter().any(|t| t.size != tiles[0].size) {
        return Err(Error::Unsupported("mixed-resolution HGT mosaic".into()));
    }
    Ok(tiles)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum DemIdentity {
    Hgt(Vec<(i32, i32, usize, crate::FileIdentity)>),
    GeoTiff(Vec<crate::FileIdentity>, u64),
}
impl DemIdentity {
    fn unchanged(&self) -> Result<()> {
        match self {
            Self::Hgt(tiles) => tiles.iter().try_for_each(|t| t.3.unchanged()),
            Self::GeoTiff(files, _) => files.iter().try_for_each(|f| f.unchanged()),
        }
    }
    pub(crate) fn hgt(index: &HgtIndex, cells: &[(i32, i32)]) -> Result<Self> {
        let tiles = admit_hgt(index, cells)?;
        Self::from_hgt_tiles(&tiles)
    }
    fn from_hgt_tiles(tiles: &[&HgtTile]) -> Result<Self> {
        Ok(Self::Hgt(
            tiles
                .iter()
                .map(|t| {
                    Ok((
                        t.west,
                        t.south,
                        t.size,
                        crate::FileIdentity::capture(&t.path)?,
                    ))
                })
                .collect::<Result<_>>()?,
        ))
    }
    pub(crate) fn geotiffs(paths: &[PathBuf], metres: f64) -> Result<Self> {
        if paths.is_empty() || !metres.is_finite() || metres <= 0.0 {
            return Err(Error::InvalidArgument(
                "declare DEM paths and positive height units".into(),
            ));
        }
        Ok(Self::GeoTiff(
            paths
                .iter()
                .map(|p| crate::FileIdentity::capture(p))
                .collect::<Result<_>>()?,
            metres.to_bits(),
        ))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum SurfaceDemInterpolation {
    Bilinear = 0,
    CubicBspline = 1,
}
impl TryFrom<u32> for SurfaceDemInterpolation {
    type Error = Error;
    fn try_from(value: u32) -> Result<Self> {
        match value {
            0 => Ok(Self::Bilinear),
            1 => Ok(Self::CubicBspline),
            _ => Err(Error::InvalidArgument(
                "unknown surface DEM interpolation".into(),
            )),
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum SurfaceHeightDatum {
    Egm96 = 0,
}
#[derive(Clone, Debug)]
pub struct SurfaceDem {
    pub(crate) values: Arc<Vec<f64>>,
    pub(crate) identity: DemIdentity,
    pub(crate) width: usize,
    pub(crate) height: usize,
    pub(crate) epsg: u32,
    /// Nodal affine, in GDAL order; the translation addresses the first sample.
    pub(crate) transform: [f64; 6],
    pub(crate) resources: Vec<PathBuf>,
    metres_per_unit: f64,
}
impl SurfaceDem {
    /// Assemble native GeoTIFF DEMs on one common nodal lattice before sampling.
    /// CRS and spacing must match and origins must be integral node offsets.
    /// Holes remain NaN; earlier declared rasters own overlapping nodes.
    pub fn from_geotiffs(
        paths: &[PathBuf],
        metres_per_unit: f64,
        datum: SurfaceHeightDatum,
    ) -> Result<Self> {
        if paths.is_empty() {
            return Err(Error::InvalidArgument(
                "declare GeoTIFF DEM resources".into(),
            ));
        }
        if let [path] = paths {
            return Self::from_geotiff(path, metres_per_unit, datum);
        }
        let identity = DemIdentity::geotiffs(paths, metres_per_unit)?;
        let tiles = paths
            .iter()
            .map(|p| Self::from_geotiff(p, metres_per_unit, datum))
            .collect::<Result<Vec<_>>>()?;
        let reference = &tiles[0];
        let dx = reference.transform[1];
        let dy = reference.transform[5];
        let mut left = reference.transform[0];
        let mut top = reference.transform[3];
        let mut right = left + (reference.width - 1) as f64 * dx;
        let mut bottom = top + (reference.height - 1) as f64 * dy;
        for tile in &tiles {
            if tile.epsg != reference.epsg || tile.transform[1] != dx || tile.transform[5] != dy {
                return Err(Error::Unsupported(
                    "surface GeoTIFF mosaic needs common CRS and spacing".into(),
                ));
            }
            left = left.min(tile.transform[0]);
            top = top.max(tile.transform[3]);
            right = right.max(tile.transform[0] + (tile.width - 1) as f64 * dx);
            bottom = bottom.min(tile.transform[3] + (tile.height - 1) as f64 * dy);
        }
        let index = |v: f64| -> Result<usize> {
            let rounded = v.round();
            if !v.is_finite()
                || rounded < 0.0
                || rounded >= isize::MAX as f64
                || (v - rounded).abs() > 1e-7
            {
                return Err(Error::Unsupported(
                    "surface GeoTIFF resources do not share an integral nodal lattice".into(),
                ));
            }
            Ok(rounded as usize)
        };
        let width = index((right - left) / dx)?
            .checked_add(1)
            .ok_or_else(|| Error::ResourceLimit("DEM mosaic width overflow".into()))?;
        let height = index((bottom - top) / dy)?
            .checked_add(1)
            .ok_or_else(|| Error::ResourceLimit("DEM mosaic height overflow".into()))?;
        let count = width
            .checked_mul(height)
            .filter(|&n| n <= isize::MAX as usize / 8)
            .ok_or_else(|| Error::ResourceLimit("DEM mosaic extent overflow".into()))?;
        let mut values = Vec::new();
        values
            .try_reserve_exact(count)
            .map_err(|_| Error::ResourceLimit("DEM mosaic exhausted host memory".into()))?;
        values.resize(count, f64::NAN);
        let mut resources = Vec::new();
        for tile in tiles.iter().rev() {
            let x = index((tile.transform[0] - left) / dx)?;
            let y = index((tile.transform[3] - top) / dy)?;
            if x.checked_add(tile.width).is_none_or(|v| v > width)
                || y.checked_add(tile.height).is_none_or(|v| v > height)
            {
                return Err(Error::InvalidArgument(
                    "DEM mosaic tile exceeds admitted nodal extent".into(),
                ));
            }
            for row in 0..tile.height {
                values[(y + row) * width + x..(y + row) * width + x + tile.width]
                    .copy_from_slice(&tile.values[row * tile.width..(row + 1) * tile.width]);
            }
        }
        for tile in &tiles {
            resources.extend(tile.resources.iter().cloned());
        }
        identity.unchanged()?;
        Ok(Self {
            values: values.into(),
            identity,
            width,
            height,
            epsg: reference.epsg,
            transform: [left, dx, 0.0, top, 0.0, dy],
            resources,
            metres_per_unit,
        })
    }
    /// Assemble the declared HGT cells before interpolation. Inventory may contain
    /// holes, which remain NaN. All cells use the same node spacing. EGM96 metres
    /// are retained; no geoid is added. Shared nodes use coordinate-sorted ownership.
    pub fn from_hgt(index: &HgtIndex, cells: &[(i32, i32)]) -> Result<Self> {
        let tiles = admit_hgt(index, cells)?;
        let identity = DemIdentity::from_hgt_tiles(&tiles)?;
        let n = tiles[0].size;
        let west = tiles.iter().map(|t| t.west).min().unwrap();
        let east = tiles.iter().map(|t| t.west + 1).max().unwrap();
        let south = tiles.iter().map(|t| t.south).min().unwrap();
        let north = tiles.iter().map(|t| t.south + 1).max().unwrap();
        let width = (east - west) as usize * (n - 1) + 1;
        let height = (north - south) as usize * (n - 1) + 1;
        let count = width
            .checked_mul(height)
            .filter(|&n| n <= isize::MAX as usize / 8)
            .ok_or_else(|| Error::ResourceLimit("surface HGT mosaic extent overflow".into()))?;
        let mut values = Vec::new();
        values.try_reserve_exact(count).map_err(|_| {
            Error::ResourceLimit("surface HGT mosaic allocation exhausted host memory".into())
        })?;
        values.resize(count, f64::NAN);
        let mut resources = Vec::new();
        for tile in tiles.iter().rev() {
            let nodes = tile.read_nodes()?;
            let x = (tile.west - west) as usize * (n - 1);
            let y = (north - tile.south - 1) as usize * (n - 1);
            for row in 0..n {
                values[(y + row) * width + x..(y + row) * width + x + n]
                    .copy_from_slice(&nodes[row * n..row * n + n]);
            }
            resources.push(
                tile.path
                    .canonicalize()
                    .map_err(|e| Error::Io(e.to_string()))?,
            );
        }
        resources.sort();
        identity.unchanged()?;
        Ok(Self {
            values: values.into(),
            identity,
            width,
            height,
            epsg: 4326,
            transform: [
                west as f64,
                1.0 / (n - 1) as f64,
                0.0,
                north as f64,
                0.0,
                -1.0 / (n - 1) as f64,
            ],
            resources,
            metres_per_unit: 1.0,
        })
    }
    /// Read one native supported GeoTIFF DEM. `metres_per_unit` converts source
    /// samples to orthometric EGM96 metres. PixelIsPoint normalization comes from
    /// the native source georeference; raster pixel centers become DEM nodes.
    pub fn from_geotiff(
        path: &Path,
        metres_per_unit: f64,
        _datum: SurfaceHeightDatum,
    ) -> Result<Self> {
        if !metres_per_unit.is_finite() || metres_per_unit <= 0.0 {
            return Err(Error::InvalidArgument(
                "DEM needs positive explicit height units".into(),
            ));
        }
        let identity = DemIdentity::geotiffs(&[path.to_owned()], metres_per_unit)?;
        let source = RasterSource::open(path)?;
        let info = source.info();
        let image = info
            .images
            .first()
            .ok_or_else(|| Error::InvalidArgument("DEM has no image".into()))?;
        let epsg = info
            .epsg
            .ok_or_else(|| Error::InvalidArgument("DEM has no EPSG CRS".into()))?;
        let mut transform = info
            .transform
            .ok_or_else(|| Error::InvalidArgument("DEM has no affine".into()))?;
        if image.bands != 1
            || image.width < 2
            || image.height < 2
            || transform.iter().any(|v| !v.is_finite())
            || transform[1] <= 0.0
            || transform[5] >= 0.0
            || transform[2] != 0.0
            || transform[4] != 0.0
        {
            return Err(Error::Unsupported(
                "surface DEM requires a north-up single-band raster".into(),
            ));
        }
        for key in info
            .geo_key_directory
            .get(4..)
            .unwrap_or(&[])
            .chunks_exact(4)
        {
            if key[0] == 4096 && (key[1] != 0 || key[2] != 1 || key[3] != 5773) {
                return Err(Error::Unsupported(
                    "surface DEM vertical CRS is not EGM96".into(),
                ));
            }
        }
        let values =
            source.read_terrain_nodes(metres_per_unit, TerrainVerticalReference::Orthometric)?;
        transform[0] += 0.5 * transform[1];
        transform[3] += 0.5 * transform[5];
        identity.unchanged()?;
        Ok(Self {
            values: values.into(),
            identity,
            width: image.width,
            height: image.height,
            epsg: epsg.into(),
            transform,
            resources: vec![path.canonicalize().map_err(|e| Error::Io(e.to_string()))?],
            metres_per_unit,
        })
    }
    pub fn resources(&self) -> &[PathBuf] {
        &self.resources
    }
    pub fn staging_bytes(&self) -> usize {
        self.values.len() * 8
    }
    pub fn shape(&self) -> [usize; 2] {
        [self.height, self.width]
    }
    pub fn epsg(&self) -> u32 {
        self.epsg
    }
    pub fn nodal_transform(&self) -> [f64; 6] {
        self.transform
    }
    pub fn metres_per_unit(&self) -> f64 {
        self.metres_per_unit
    }
}

#[cfg(test)]
mod hgt_tests {
    use super::*;
    use crate::HgtTile;
    use std::collections::BTreeMap;
    use std::path::PathBuf;
    #[test]
    fn malformed_inventory_fails_before_mosaic_allocation() {
        for (size, west, south) in [
            (0, 0, 0),
            (1201, i32::MAX, 0),
            (1201, 0, i32::MAX),
            (1201, 1, 0),
        ] {
            let cells = BTreeMap::from([(
                (0, 0),
                HgtTile {
                    path: PathBuf::from("unused.hgt"),
                    size,
                    west,
                    south,
                },
            )]);
            assert!(matches!(
                SurfaceDem::from_hgt(&HgtIndex { cells }, &[(0, 0)]),
                Err(Error::InvalidArgument(_))
            ));
        }
    }
}
