// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::{Error, ErrorKind, Region, Result};
use cugeo_raster::{RasterSource, TerrainVerticalReference};
use std::{collections::BTreeMap, path::Path};

fn input(detail: impl Into<String>) -> Error {
    Error::new(ErrorKind::InvalidInput, detail)
}
fn io(error: cugeo_raster::Error) -> Error {
    let kind = match &error {
        cugeo_raster::Error::Unsupported(_) => ErrorKind::UnsupportedMeaning,
        cugeo_raster::Error::ResourceLimit(_) => ErrorKind::ResourceLimit,
        _ => ErrorKind::InvalidInput,
    };
    Error::new(kind, error.to_string())
}
pub(super) fn shared_error(error: super::super::Error) -> Error {
    Error::new(
        match error.kind {
            1 => ErrorKind::InvalidInput,
            2 => ErrorKind::UnsupportedMeaning,
            3 => ErrorKind::ResourceLimit,
            4 => ErrorKind::Cuda,
            _ => ErrorKind::Internal,
        },
        error.detail,
    )
}

pub struct Geoid {
    pub(super) identity: Option<cugeo_raster::FileIdentity>,
    pub values: Vec<f64>,
    pub width: usize,
    pub height: usize,
    pub lat0: f64,
    pub lon0: f64,
    pub dlat: f64,
    pub dlon: f64,
    pub global_longitudes: bool,
}
impl Geoid {
    pub fn read(path: &Path) -> Result<Self> {
        let identity = cugeo_raster::FileIdentity::capture(path).map_err(io)?;
        let source = RasterSource::open(path).map_err(io)?;
        let info = source.info();
        let image = info
            .images
            .first()
            .ok_or_else(|| input("geoid has no image"))?;
        if image.bands != 1 || info.epsg != Some(4326) || image.width < 2 || image.height < 2 {
            return Err(input(
                "geoid requires one geographic WGS84 band with at least two nodes per axis",
            ));
        }
        let transform = info
            .transform
            .ok_or_else(|| input("geoid has no transform"))?;
        if transform.iter().any(|x| !x.is_finite())
            || transform[1] <= 0.0
            || transform[2] != 0.0
            || transform[4] != 0.0
            || transform[5] >= 0.0
        {
            return Err(input("geoid must be a north-up latitude/longitude grid"));
        }
        let width = image.width;
        let height = image.height;
        let values = source
            .read_terrain_nodes(1.0, TerrainVerticalReference::Orthometric)
            .map_err(io)?;
        if values.iter().any(|v| !v.is_finite()) {
            return Err(input("geoid contains missing or invalid nodes"));
        }
        let dlon = transform[1];
        let dlat = -transform[5];
        let span = width as f64 * dlon;
        identity.unchanged().map_err(io)?;
        Ok(Self {
            identity: Some(identity),
            values,
            width,
            height,
            lat0: transform[3] - 0.5 * dlat,
            lon0: transform[0] + 0.5 * dlon,
            dlat,
            dlon,
            global_longitudes: (span - 360.0).abs() <= 1e-9 * span.abs().max(360.0),
        })
    }
    fn indices(&self, lat: f64, lon: f64) -> Result<(i64, f64, i64, f64)> {
        let row = (self.lat0 - lat) / self.dlat;
        let col = (lon - self.lon0) / self.dlon;
        let r = row.floor();
        let c = col.floor();
        if !r.is_finite() || r < 0.0 || r + 1.0 >= self.height as f64 {
            return Err(input("region exceeds the geoid latitude coverage"));
        }
        if !c.is_finite()
            || c < i64::MIN as f64
            || c >= i64::MAX as f64
            || (!self.global_longitudes && (c < 0.0 || c + 1.0 >= self.width as f64))
        {
            return Err(input("region exceeds the geoid longitude coverage"));
        }
        Ok((r as i64, row - r, c as i64, col - c))
    }
}
pub use cugeo_raster::HgtTile as DemTile;
pub struct DemIndex {
    pub cells: BTreeMap<(i32, i32), DemTile>,
}
impl DemIndex {
    pub fn scan(folder: &Path) -> Result<Self> {
        Ok(Self {
            cells: cugeo_raster::HgtIndex::scan(folder).map_err(io)?.cells,
        })
    }
    pub fn check_region(&self, geoid: &Geoid, region: Region) -> Result<()> {
        let mut spacing = None;
        for key in region.cells()? {
            let tile = self
                .cells
                .get(&key)
                .ok_or_else(|| input(format!("missing physical terrain cell {key:?}")))?;
            if spacing.is_some_and(|s| s != tile.size) {
                return Err(Error::new(
                    ErrorKind::UnsupportedMeaning,
                    "terrain region requires mixed HGT node spacing",
                ));
            }
            spacing = Some(tile.size);
            geoid.indices(tile.south as f64, tile.west as f64)?;
            geoid.indices((tile.south + 1) as f64, (tile.west + 1) as f64)?;
        }
        Ok(())
    }
    #[cfg(test)]
    pub(super) fn prepare(&self, geoid: &Geoid, region: Region) -> Result<Vec<PreparedTile>> {
        self.prepare_shared(geoid, region, None)
    }
    pub(super) fn prepare_shared(
        &self,
        geoid: &Geoid,
        region: Region,
        shared: Option<&super::super::shared::Resources>,
    ) -> Result<Vec<PreparedTile>> {
        self.check_region(geoid, region)?;
        let mut result = Vec::new();
        for key in region.cells()? {
            let tile = &self.cells[&key];
            tile.validate_descriptor().map_err(io)?;
            let version = cugeo_raster::FileIdentity::capture(&tile.path).map_err(io)?;
            let raw = if let Some(shared) = shared {
                shared.hgt(tile).map_err(shared_error)?
            } else {
                std::sync::Arc::new(tile.read_nodes().map_err(io)?)
            };
            if raw.iter().any(|value| !value.is_finite()) {
                return Err(input(format!(
                    "HGT void elevations: {}",
                    tile.path.display()
                )));
            }
            let n = (tile.size - 1) as i64;
            let mut rows = Vec::new();
            let mut cols = Vec::new();
            let mut wr = Vec::new();
            let mut wc = Vec::new();
            for i in 0..tile.size {
                let lat = ((tile.south as i64 + 1) * n - i as i64) as f64 / n as f64;
                let lon = (tile.west as i64 * n + i as i64) as f64 / n as f64;
                let (r, rw, c, cw) = geoid.indices(lat, lon)?;
                rows.push(r);
                wr.push(rw);
                cols.push(c);
                wc.push(cw);
            }
            let rlo = *rows.iter().min().unwrap();
            let rhi = rows.iter().max().unwrap() + 1;
            let clo = *cols.iter().min().unwrap();
            let chi = cols.iter().max().unwrap() + 1;
            let window_width = (chi - clo + 1) as usize;
            let window_height = (rhi - rlo + 1) as usize;
            let mut window = Vec::with_capacity(window_width * window_height);
            for r in rlo..=rhi {
                for c in clo..=chi {
                    let column = if geoid.global_longitudes {
                        c.rem_euclid(geoid.width as i64)
                    } else {
                        c
                    };
                    window.push(geoid.values[r as usize * geoid.width + column as usize]);
                }
            }
            for r in &mut rows {
                *r -= rlo;
            }
            for c in &mut cols {
                *c -= clo;
            }
            version.unchanged().map_err(io)?;
            result.push(PreparedTile {
                identity: geoid.identity.clone().map(|geoid| super::TileIdentity {
                    hgt: version,
                    geoid,
                    west: tile.west,
                    south: tile.south,
                    size: tile.size,
                }),
                raw,
                geoid: window,
                rows,
                cols,
                wr,
                wc,
                size: tile.size,
                geoid_height: window_height,
                geoid_width: window_width,
                west: tile.west,
                south: tile.south,
            });
        }
        Ok(result)
    }
}
pub(super) struct PreparedTile {
    pub identity: Option<super::TileIdentity>,
    pub raw: std::sync::Arc<Vec<f64>>,
    pub geoid: Vec<f64>,
    pub rows: Vec<i64>,
    pub cols: Vec<i64>,
    pub wr: Vec<f64>,
    pub wc: Vec<f64>,
    pub size: usize,
    pub geoid_height: usize,
    pub geoid_width: usize,
    pub west: i32,
    pub south: i32,
}
