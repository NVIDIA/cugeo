// SPDX-FileCopyrightText: Copyright (c) 2003, Frank Warmerdam <warmerdam@pobox.com>
// SPDX-FileCopyrightText: Copyright (c) 2009-2013, Even Rouault <even dot rouault at spatialys.com>
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 AND MIT
// RPC initialization, iteration and DEM sampling adapt GDAL v3.8.4
// alg/gdal_rpc.cpp; see THIRD_PARTY_NOTICES.md.

use super::{Evaluation, RpcPointStatus};

#[derive(Clone, Copy)]
enum SampleFailure {
    Missing,
    Nonfinite,
}

#[derive(Default)]
pub(super) struct DemCache {
    nodes: [Option<DemNodes>; 2],
    next: usize,
}

impl DemCache {
    pub(super) fn clear(&mut self) {
        *self = Self::default();
    }
    fn bytes(&self) -> usize {
        self.nodes
            .iter()
            .flatten()
            .map(|nodes| nodes.nodes.len() * 8)
            .sum()
    }

    fn find(&self, window: crate::window::PixelWindow) -> Option<&DemNodes> {
        self.nodes.iter().flatten().find(|nodes| {
            let stored = nodes.window;
            stored.x <= window.x
                && stored.y <= window.y
                && stored.x + stored.width >= window.x + window.width
                && stored.y + stored.height >= window.y + window.height
        })
    }
}
use crate::crs::{CoordinatePlan, NativeCrs};
use crate::ortho_vertical::{TerrainVerticalDatum, VerticalRoute};
use crate::{Error, Result};

enum DemStorage {
    Bounded(crate::RasterSource),
    Snapshot(DemNodes),
}

pub(super) struct RpcDem {
    storage: DemStorage,
    pub(super) width: usize,
    pub(super) height: usize,
    pub(super) transform: [f64; 6],
    pub(super) inverse: [f64; 6],
    pub(super) interpolation: u8,
    pub(super) nodata: Option<f64>,
    pub(super) missing: Option<f64>,
    pub(super) horizontal: Option<CoordinatePlan>,
    #[cfg(feature = "cuda")]
    pub(super) horizontal_crs: String,
    pub(super) vertical: Option<VerticalRoute>,
}

impl RpcDem {
    pub(super) fn prepare(
        options: &[(&str, &str)],
        preparation: super::RpcPreparation,
    ) -> Result<Option<Self>> {
        let value = |key: &str| {
            options
                .iter()
                .rev()
                .find(|(k, _)| k.eq_ignore_ascii_case(key))
                .map(|(_, v)| *v)
        };
        let Some(path) = value("RPC_DEM") else {
            if options
                .iter()
                .any(|(k, _)| k.to_ascii_lowercase().starts_with("terrain_"))
            {
                return Err(Error::InvalidArgument(
                    "terrain extensions require an RPC DEM".into(),
                ));
            }
            return Ok(None);
        };
        let source = crate::RasterSource::open(path)?;
        let metadata = source.dataset_info();
        let georef = metadata.georeference();
        let transform = georef
            .transform()
            .ok_or_else(|| Error::Unsupported("missing capability: RPC DEM affine".into()))?;
        let inverse = crate::warp::invert_affine_transform(transform, "RPC DEM affine")?;
        let stored = georef.crs().map(|crs| crs.definition()).transpose()?;
        let definition = value("RPC_DEM_SRS")
            .or(stored.as_deref())
            .unwrap_or("EPSG:4326");
        let declaration = value("terrain_vertical_reference");
        let directory = value("terrain_grid_directory");
        let epoch = value("terrain_coordinate_epoch")
            .map(str::parse::<f64>)
            .transpose()
            .map_err(|_| {
                Error::InvalidArgument("terrain epoch must be a finite decimal year".into())
            })?;
        if epoch.is_some_and(|v| !v.is_finite()) {
            return Err(Error::InvalidArgument(
                "terrain epoch must be finite".into(),
            ));
        }
        let effective = declaration
            .filter(|v| *v != "wgs84_ellipsoid")
            .unwrap_or(definition);
        let crs = NativeCrs::new(effective)?;
        if declaration.is_some_and(|v| v != "wgs84_ellipsoid")
            && value("RPC_DEM_SRS").is_some()
            && !crs.equivalent(&NativeCrs::new(definition)?, true)?
        {
            return Err(Error::InvalidArgument(
                "conflicting RPC DEM SRS and terrain declaration".into(),
            ));
        }
        let info = crs.info()?;
        let compound = info["kind"].as_i64() == Some(16);
        if (directory.is_some() || epoch.is_some())
            && (!compound || declaration == Some("wgs84_ellipsoid"))
        {
            return Err(Error::InvalidArgument(
                "terrain resources and epoch require a compound declaration".into(),
            ));
        }
        if declaration.is_some_and(|v| v != "wgs84_ellipsoid") && (!compound || directory.is_none())
        {
            return Err(Error::InvalidArgument(
                "explicit terrain override requires a compound CRS and grid directory".into(),
            ));
        }
        let apply = !value("RPC_DEM_APPLY_VDATUM_SHIFT").is_some_and(|v| {
            ["NO", "FALSE", "OFF", "0"]
                .iter()
                .any(|f| v.eq_ignore_ascii_case(f))
        });
        if value("RPC_DEM_APPLY_VDATUM_SHIFT").is_some()
            && declaration.is_some()
            && ((declaration == Some("wgs84_ellipsoid") && compound && apply)
                || (declaration != Some("wgs84_ellipsoid") && !apply))
        {
            return Err(Error::InvalidArgument(
                "conflicting vertical datum declarations".into(),
            ));
        }
        let horizontal_crs = if compound {
            crs.component(0)?
                .ok_or_else(|| {
                    Error::Unsupported("missing capability: RPC DEM horizontal CRS".into())
                })?
                .wkt()?
                .to_string()
        } else {
            crs.wkt()?.to_string()
        };
        let horizontal = CoordinatePlan::between("EPSG:4326", &horizontal_crs, "RPC DEM")?;
        let vertical = if compound && apply && declaration != Some("wgs84_ellipsoid") {
            let directory = directory.map(std::path::PathBuf::from).ok_or_else(|| {
                Error::Unsupported("missing capability: RPC DEM vertical grid directory".into())
            })?;
            if !directory.is_dir() {
                return Err(Error::Unsupported(
                    "missing capability: RPC DEM vertical grid directory".into(),
                ));
            }
            let image = &source.info().images[0];
            let corners = [
                (0., 0.),
                (image.width as f64, 0.),
                (0., image.height as f64),
                (image.width as f64, image.height as f64),
            ];
            let mut x = [0.; 4];
            let mut y = [0.; 4];
            let mut status = [0; 4];
            for (i, (column, row)) in corners.into_iter().enumerate() {
                (x[i], y[i]) = apply_transform(transform, column, row);
            }
            if let Some(route) =
                CoordinatePlan::between(&horizontal_crs, "EPSG:4326", "RPC DEM extent")?
            {
                route.transform_in_place(&mut x, &mut y, &mut status)?;
            }
            if status.iter().any(|s| *s != 0) {
                return Err(Error::Unsupported(
                    "missing capability: RPC DEM coordinate domain".into(),
                ));
            }
            let area = [
                x.into_iter().fold(f64::INFINITY, f64::min),
                y.into_iter().fold(f64::INFINITY, f64::min),
                x.into_iter().fold(f64::NEG_INFINITY, f64::max),
                y.into_iter().fold(f64::NEG_INFINITY, f64::max),
            ];
            let datum = TerrainVerticalDatum::new(effective, directory, epoch);
            Some(VerticalRoute::resolve_to(&datum, area, "EPSG:4979")?)
        } else {
            None
        };
        let image = &source.info().images[0];
        let (width, height) = (image.width, image.height);
        let admission = source.plan_read_default(0, crate::io::Window::new(0, 0, 1, 1)?)?;
        if let Some(reason) = admission.unsupported_reason() {
            return Err(Error::Unsupported(reason.to_owned()));
        }
        let missing = value("RPC_DEM_MISSING_VALUE").map(crate::rpc_metadata::atof_dot);
        if missing.is_some_and(|v| !v.is_finite()) {
            return Err(Error::Unsupported(
                "unsupported meaning: nonfinite RPC DEM missing value".into(),
            ));
        }
        let nodata = image.nodata;
        let mut dem = Self {
            storage: DemStorage::Bounded(source),
            width,
            height,
            transform,
            inverse,
            interpolation: match value("RPC_DEMINTERPOLATION") {
                Some(v) if v.eq_ignore_ascii_case("near") => 0,
                Some(v) if v.eq_ignore_ascii_case("cubic") => 2,
                _ => 1,
            },
            nodata,
            missing,
            horizontal,
            vertical,
            #[cfg(feature = "cuda")]
            horizontal_crs,
        };
        if preparation == super::RpcPreparation::PointSnapshot {
            dem.storage = DemStorage::Snapshot(
                dem.read_window(crate::PixelWindow::new(0, 0, width, height)?, usize::MAX)?,
            );
        }
        Ok(Some(dem))
    }

    pub(super) fn snapshot(&self) -> Option<&DemNodes> {
        match &self.storage {
            DemStorage::Snapshot(nodes) => Some(nodes),
            DemStorage::Bounded(_) => None,
        }
    }

    fn source(&self) -> &crate::RasterSource {
        match &self.storage {
            DemStorage::Bounded(source) => source,
            DemStorage::Snapshot(_) => unreachable!("snapshot sampling borrows immutable nodes"),
        }
    }

    pub(super) fn explain_json(&self) -> String {
        self.vertical
            .as_ref()
            .map_or_else(|| "null".into(), |route| route.explain_json())
    }

    fn coordinate(&self, lon: f64, lat: f64) -> Evaluation<(f64, f64)> {
        let (mut x, mut y, mut status) = ([lon], [lat], [0]);
        if let Some(plan) = &self.horizontal {
            plan.transform_in_place(&mut x, &mut y, &mut status)?;
        }
        if status[0] != 0 {
            return Err(RpcPointStatus::Coordinate.into());
        }
        Ok(apply_transform(self.inverse, x[0], y[0]))
    }

    fn vertical(&self, column: f64, row: f64, raw: f64) -> Evaluation<f64> {
        let Some(route) = &self.vertical else {
            return Ok(0.);
        };
        let coordinate = apply_transform(self.transform, column, row);
        let (mut x, mut y, mut z, mut status) = ([coordinate.0], [coordinate.1], [raw], [0]);
        route.transform_host(&mut x, &mut y, &mut z, &mut status)?;
        if status[0] != 0 {
            return Err(RpcPointStatus::Coordinate.into());
        }
        Ok(z[0] - raw)
    }

    pub(super) fn height_bounded(
        &self,
        lon: f64,
        lat: f64,
        scale: f64,
        budget: usize,
        memory: &mut crate::mapped_file::WorkingMemory,
        cache: &mut DemCache,
    ) -> Evaluation<(f64, f64)> {
        let (mut column, mut row) = self.coordinate(lon, lat)?;
        let mut raw = self.sample_bounded(column, row, budget, memory, cache)?;
        if matches!(raw, Err(SampleFailure::Missing))
            && self.horizontal.is_none()
            && (lon >= 180. || lon <= -180.)
            && (self.transform[0] + 180.).abs() < 0.1
            && (self.transform[0] + self.width as f64 * self.transform[1] - 180.).abs() < 0.1
        {
            (column, row) = apply_transform(
                self.inverse,
                lon + if lon >= 180. { -360. } else { 360. },
                lat,
            );
            raw = self.sample_bounded(column, row, budget, memory, cache)?;
        }
        let raw = match raw {
            Ok(raw) => raw,
            Err(SampleFailure::Missing) => self.missing.ok_or(RpcPointStatus::Terrain)?,
            Err(SampleFailure::Nonfinite) => return Err(RpcPointStatus::Numerical.into()),
        };
        Ok((raw, self.vertical(column, row, scale * raw)?))
    }

    pub(super) fn snapped_height(
        &self,
        lon: f64,
        lat: f64,
        scale: f64,
        budget: usize,
        memory: &mut crate::mapped_file::WorkingMemory,
        cache: &mut DemCache,
    ) -> Evaluation<(f64, f64)> {
        let (column, row) = self.coordinate(lon, lat)?;
        let snap = |v: f64, size: usize| {
            if v < 0. {
                0.5
            } else if v >= size as f64 {
                size as f64 - 0.5
            } else {
                v
            }
        };
        let (column, row) = (snap(column, self.width), snap(row, self.height));
        let raw = self
            .sample_bounded(column, row, budget, memory, cache)?
            .map_err(|failure| match failure {
                SampleFailure::Missing => RpcPointStatus::Terrain,
                SampleFailure::Nonfinite => RpcPointStatus::Numerical,
            })?;
        Ok((raw, self.vertical(column, row, scale * raw)?))
    }

    fn node(&self, nodes: &DemNodes, x: isize, y: isize) -> Option<f64> {
        if x < 0 || y < 0 || x as usize >= self.width || y as usize >= self.height {
            return None;
        }
        let v = nodes.value(x as usize, y as usize)?;
        if self
            .nodata
            .is_some_and(|n| n == v || (n - v).abs() < (f32::EPSILON as f64) * (n + v).abs() * 2.)
        {
            None
        } else {
            Some(v)
        }
    }

    fn sample_bounded(
        &self,
        column: f64,
        row: f64,
        budget: usize,
        memory: &mut crate::mapped_file::WorkingMemory,
        cache: &mut DemCache,
    ) -> Result<std::result::Result<f64, SampleFailure>> {
        if let Some(nodes) = self.snapshot() {
            let bytes = nodes.nodes.capacity() * 8;
            if bytes > budget {
                return Err(Error::ResourceLimit(
                    "retained RPC DEM snapshot exceeds capacity".into(),
                ));
            }
            memory.record(bytes, 0, 0)?;
            return Ok(match self.sample_raw(nodes, column, row) {
                Some(value) if value.is_finite() => Ok(value),
                Some(_) => Err(SampleFailure::Nonfinite),
                None => Err(SampleFailure::Missing),
            });
        }
        let Some(window) = self.sample_window(column, row) else {
            return Ok(Err(SampleFailure::Missing));
        };
        if cache.find(window).is_none() && !self.cache_window(window, budget, memory, cache)? {
            let nodes = self.read_window(window, budget - cache.bytes())?;
            memory.record(
                cache.bytes() + nodes.peak_bytes,
                nodes.allocation_count,
                nodes.allocated_bytes,
            )?;
            return Ok(match self.sample_raw(&nodes, column, row) {
                Some(value) if value.is_finite() => Ok(value),
                Some(_) => Err(SampleFailure::Nonfinite),
                None => Err(SampleFailure::Missing),
            });
        }
        memory.record(cache.bytes(), 0, 0)?;
        Ok(
            match cache
                .find(window)
                .and_then(|nodes| self.sample_raw(nodes, column, row))
            {
                Some(v) if v.is_finite() => Ok(v),
                Some(_) => Err(SampleFailure::Nonfinite),
                None => Err(SampleFailure::Missing),
            },
        )
    }

    fn cache_window(
        &self,
        window: crate::window::PixelWindow,
        budget: usize,
        memory: &mut crate::mapped_file::WorkingMemory,
        cache: &mut DemCache,
    ) -> Result<bool> {
        if cache.find(window).is_some() {
            return Ok(true);
        }
        let expanded = self.block_window(window)?;
        if expanded != window && self.cache_exact(expanded, budget, memory, cache)? {
            return Ok(true);
        }
        self.cache_exact(window, budget, memory, cache)
    }

    fn block_window(&self, window: crate::PixelWindow) -> Result<crate::PixelWindow> {
        let image = &self.source().info().images[0];
        let block_width = image.tile_width.unwrap_or(self.width);
        let block_height = image
            .tile_height
            .or(image.rows_per_strip)
            .unwrap_or(self.height);
        let x = window.x / block_width * block_width;
        let y = window.y / block_height * block_height;
        let right = (window.x + window.width)
            .div_ceil(block_width)
            .saturating_mul(block_width)
            .min(self.width);
        let bottom = (window.y + window.height)
            .div_ceil(block_height)
            .saturating_mul(block_height)
            .min(self.height);
        crate::window::PixelWindow::new(x, y, right - x, bottom - y)
    }

    fn cache_exact(
        &self,
        window: crate::window::PixelWindow,
        budget: usize,
        memory: &mut crate::mapped_file::WorkingMemory,
        cache: &mut DemCache,
    ) -> Result<bool> {
        let capacity = budget.min(crate::io::ReadPolicy::default().memory_budget_bytes());
        let Some(bytes) = window
            .width
            .checked_mul(window.height)
            .and_then(|n| n.checked_mul(8))
        else {
            return Ok(false);
        };
        if bytes > capacity {
            return Ok(false);
        }
        let slot = cache.next;
        cache.nodes[slot] = None;
        if cache.bytes() > capacity - bytes {
            cache.nodes[1 - slot] = None;
        }
        let retained = cache.bytes();
        match self.read_window(window, budget - retained) {
            Ok(nodes) => {
                memory.record(
                    retained + nodes.peak_bytes,
                    nodes.allocation_count,
                    nodes.allocated_bytes,
                )?;
                cache.nodes[slot] = Some(nodes);
                cache.next = 1 - slot;
                Ok(true)
            }
            Err(Error::ResourceLimit(_)) => Ok(false),
            Err(error) => Err(error),
        }
    }

    pub(super) fn demand(&self, lon: f64, lat: f64) -> Result<((usize, usize), usize)> {
        let (mut column, mut row) = match self.coordinate(lon, lat) {
            Ok(value) => value,
            Err(super::RpcFailure::Point(_)) => return Ok(((usize::MAX, usize::MAX), 0)),
            Err(super::RpcFailure::Global(error)) => return Err(error),
        };
        if self.sample_window(column, row).is_none()
            && self.horizontal.is_none()
            && (lon >= 180. || lon <= -180.)
            && (self.transform[0] + 180.).abs() < 0.1
            && (self.transform[0] + self.width as f64 * self.transform[1] - 180.).abs() < 0.1
        {
            (column, row) = apply_transform(
                self.inverse,
                lon + if lon >= 180. { -360. } else { 360. },
                lat,
            );
        }
        let Some(window) = self.sample_window(column, row) else {
            return Ok(((usize::MAX, usize::MAX), 0));
        };
        let window = self.block_window(window)?;
        let image = &self.source().info().images[0];
        let plan = match self.source().plan_read_default(
            0,
            crate::io::Window::new(window.x, window.y, window.width, window.height)?,
        ) {
            Ok(plan) => plan,
            Err(Error::ResourceLimit(_)) => return Ok(((window.y, window.x), usize::MAX)),
            Err(error) => return Err(error),
        };
        let reserve = window
            .width
            .checked_mul(window.height)
            .and_then(|pixels| {
                let raw = pixels
                    .checked_mul(image.sample_type?.size())?
                    .checked_add(7)?
                    & !7;
                pixels
                    .checked_mul(2 * std::mem::size_of::<f64>())?
                    .checked_add(raw)?
                    .checked_add(plan.working_memory_high_water_bytes())
            })
            .unwrap_or(usize::MAX);
        Ok(((window.y, window.x), reserve))
    }

    fn sample_window(&self, column: f64, row: f64) -> Option<crate::window::PixelWindow> {
        if !column.is_finite()
            || !row.is_finite()
            || column <= -1.
            || row <= -1.
            || column >= self.width as f64
            || row >= self.height as f64
        {
            return None;
        }
        let x = (column - 0.5).trunc();
        let y = (row - 0.5).trunc();
        let (x, y, width, height) = if self.interpolation == 2
            && x >= 1.
            && y >= 1.
            && x + 2. < self.width as f64
            && y + 2. < self.height as f64
        {
            ((x - 1.) as usize, (y - 1.) as usize, 4, 4)
        } else if self.interpolation != 0
            && x >= 0.
            && y >= 0.
            && x + 1. < self.width as f64
            && y + 1. < self.height as f64
        {
            (x as usize, y as usize, 2, 2)
        } else {
            (
                column.trunc().max(0.) as usize,
                row.trunc().max(0.) as usize,
                1,
                1,
            )
        };
        Some(crate::window::PixelWindow {
            x,
            y,
            width,
            height,
        })
    }

    pub(super) fn read_window(
        &self,
        window: crate::window::PixelWindow,
        budget: usize,
    ) -> Result<DemNodes> {
        let node_bytes = window
            .width
            .checked_mul(window.height)
            .and_then(|n| n.checked_mul(8))
            .ok_or_else(|| Error::ResourceLimit("RPC DEM window bytes overflow".into()))?;
        let raw = crate::mapped_file::NativeWindow::read_selected(
            self.source(),
            0,
            window,
            &[1],
            budget,
        )?;
        if raw
            .allocation_bytes()
            .checked_add(node_bytes)
            .is_none_or(|n| n > budget)
        {
            return Err(Error::ResourceLimit(
                "RPC DEM conversion exceeds capacity".into(),
            ));
        }
        let nodes = raw.first_band()?;
        Ok(DemNodes {
            nodes,
            window,
            peak_bytes: raw.allocation_bytes() + raw.working_bytes.max(node_bytes),
            allocation_count: raw.allocation_count + 1,
            allocated_bytes: raw.allocated_bytes + node_bytes,
        })
    }

    fn sample_raw(&self, nodes: &DemNodes, column: f64, row: f64) -> Option<f64> {
        if !column.is_finite()
            || !row.is_finite()
            || column <= -1.
            || row <= -1.
            || column >= self.width as f64
            || row >= self.height as f64
        {
            return None;
        }
        let (x, y) = (
            (column - 0.5).trunc() as isize,
            (row - 0.5).trunc() as isize,
        );
        let (dx, dy) = (column - 0.5 - x as f64, row - 0.5 - y as f64);
        if self.interpolation == 2
            && x >= 1
            && y >= 1
            && x + 2 < self.width as isize
            && y + 2 < self.height as isize
        {
            let (mut sum, mut weight) = (0., 0.);
            for j in -1..=2 {
                for i in -1..=2 {
                    if let Some(value) = self.node(nodes, x + i, y + j) {
                        let w = spline(i as f64 - dx) * spline(j as f64 - dy);
                        sum += value * w;
                        weight += w;
                    }
                }
            }
            return (weight != 0.).then_some(sum / weight);
        }
        if self.interpolation != 0
            && x >= 0
            && y >= 0
            && x + 1 < self.width as isize
            && y + 1 < self.height as isize
        {
            let top = self.node(nodes, x, y)? * (1. - dx) + self.node(nodes, x + 1, y)? * dx;
            let bottom =
                self.node(nodes, x, y + 1)? * (1. - dx) + self.node(nodes, x + 1, y + 1)? * dx;
            return Some(top * (1. - dy) + bottom * dy);
        }
        self.node(nodes, column.trunc() as isize, row.trunc() as isize)
    }
}

fn apply_transform(g: [f64; 6], x: f64, y: f64) -> (f64, f64) {
    (g[0] + g[1] * x + g[2] * y, g[3] + g[4] * x + g[5] * y)
}
fn spline(v: f64) -> f64 {
    let positive = |v: f64| v.max(0.).powi(3);
    (positive(v + 2.) - 4. * positive(v + 1.) + 6. * positive(v) - 4. * positive(v - 1.)) / 6.
}

pub(super) struct DemNodes {
    pub(super) nodes: Vec<f64>,
    pub(super) window: crate::window::PixelWindow,
    pub(super) peak_bytes: usize,
    pub(super) allocation_count: usize,
    pub(super) allocated_bytes: usize,
}

impl DemNodes {
    fn value(&self, x: usize, y: usize) -> Option<f64> {
        let x = x.checked_sub(self.window.x)?;
        let y = y.checked_sub(self.window.y)?;
        if x >= self.window.width || y >= self.window.height {
            return None;
        }
        Some(self.nodes[y * self.window.width + x])
    }
}
