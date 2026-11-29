// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Local physical model: host-only ingestion/planning and explicit-stream CUDA
//! intersection into caller-owned Float64 longitude/latitude/ellipsoidal height.

mod api;
mod calibration;
mod inputs;
mod labels;
pub mod math;
mod metadata;
mod nvtx;
mod product;
pub mod shared;
pub mod terrain;

use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, path::PathBuf};

#[derive(Debug)]
pub struct Error {
    pub kind: i32,
    pub detail: String,
}
impl Error {
    pub fn new(kind: i32, detail: impl Into<String>) -> Self {
        Self {
            kind,
            detail: detail.into(),
        }
    }
    pub fn invalid(detail: impl Into<String>) -> Self {
        Self::new(1, detail)
    }
}
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.kind, self.detail)
    }
}
impl std::error::Error for Error {}
impl From<cugeo_raster::Error> for Error {
    fn from(error: cugeo_raster::Error) -> Self {
        let kind = match &error {
            cugeo_raster::Error::Unsupported(_) => 2,
            cugeo_raster::Error::ResourceLimit(_) => 3,
            cugeo_raster::Error::Cuda(_) | cugeo_raster::Error::CudaUnavailable(_) => 4,
            cugeo_raster::Error::Internal(_) => 5,
            _ => 1,
        };
        Self::new(kind, error.to_string())
    }
}
pub type Result<T> = std::result::Result<T, Error>;
impl From<math::MathError> for Error {
    fn from(e: math::MathError) -> Self {
        Self::new(
            if e.kind == math::ErrorKind::UnsupportedMeaning {
                2
            } else {
                1
            },
            e.detail,
        )
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Configuration {
    pub product: PathBuf,
    pub datastrip: Option<PathBuf>,
    pub gipp: PathBuf,
    pub dem: PathBuf,
    pub geoid: PathBuf,
    pub steps: [f64; 3],
    pub auto_gipp_selection: bool,
    pub use_refining: bool,
    pub deactivate_ins_raw_shift: bool,
    pub max_samples_per_chunk: usize,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Parameters {
    pub bands: Vec<String>,
    pub detectors: Vec<String>,
}
#[derive(Clone, Serialize)]
pub struct Window {
    pub granule_id: String,
    pub granule_path: PathBuf,
    pub image_path: PathBuf,
    pub first_line: i64,
    pub line_count: i64,
    pub rows: [usize; 2],
    pub line_offset: f64,
    pub origin_line: f64,
}
#[derive(Clone, Serialize)]
pub struct Descriptor {
    pub band: String,
    pub detector: String,
    pub step: f64,
    pub shape: [usize; 2],
    pub first_row: usize,
    pub last_row: usize,
    pub pixel_offset: f64,
    pub line_offset: f64,
    /// Sensor::date timing: [reference seconds from model epoch, one-based
    /// reference line, seconds/line]; seconds = origin + (line-reference)*period.
    pub solar_line_timing: [f64; 3],
    pub granules: Vec<Window>,
    pub vrt_path: PathBuf,
}
struct SensorPlan {
    descriptor: Descriptor,
    rows: Vec<[f64; 12]>,
    raw: Vec<[f64; 3]>,
    sensor: math::Sensor,
    pixels: Vec<f64>,
    lines: Vec<f64>,
    lattice: labels::Labels,
}
pub struct Model {
    config: Configuration,
    product: product::Product,
    datastrip: std::sync::Arc<metadata::Document>,
    datastrip_identity: shared::FileIdentity,
    shared: std::sync::Arc<shared::Resources>,
    host: math::HostModel,
    terrain: terrain::TerrainSource,
    plans: Vec<SensorPlan>,
    regions: BTreeMap<String, terrain::Region>,
    atlas: Option<(String, terrain::Terrain)>,
    executions: Vec<Option<terrain::Execution>>,
    binding: Option<(usize, usize)>,
    nodes: u64,
    resources: std::collections::BTreeSet<PathBuf>,
    tangents: BTreeMap<String, f64>,
}
impl Model {
    pub fn open(config: Configuration) -> Result<Self> {
        Self::open_shared(
            config,
            std::sync::Arc::new(shared::Resources::new(0, 0, 0, 0)),
        )
    }
    pub fn open_shared(
        config: Configuration,
        shared: std::sync::Arc<shared::Resources>,
    ) -> Result<Self> {
        let _range = nvtx::Range::new(c"physical.open");
        if config.steps.iter().any(|s| !s.is_finite() || *s <= 0.)
            || config.max_samples_per_chunk == 0
        {
            return Err(Error::invalid(
                "finite positive steps and nonzero chunk size required",
            ));
        }
        let product = product::Product::open(&config.product, config.datastrip.as_deref())?;
        let datastrip_identity = shared::FileIdentity::capture(&product.datastrip)?;
        let datastrip = shared.datastrip(&product.datastrip)?;
        datastrip_identity.unchanged()?;
        if datastrip.root().get("datatake_type")?.text()? == "INS-RAW"
            && !config.deactivate_ins_raw_shift
        {
            return Err(Error::new(
                2,
                "INS-RAW line shifts require GIP_PRDLOC capability",
            ));
        }
        let host = {
            let _range = nvtx::Range::new(c"physical.trajectory");
            math::HostModel::build(inputs::datastrip(datastrip.root())?, config.use_refining)?
        };
        let terrain = {
            let _range = nvtx::Range::new(c"physical.terrain.sources");
            terrain::TerrainSource::open_shared(&config.dem, &config.geoid, shared.clone())
                .map_err(terrain_error)?
        };
        let resources = std::iter::once(product.datastrip.clone())
            .chain(std::iter::once(config.geoid.clone()))
            .chain(product.granules.iter().map(|g| g.metadata_path.clone()))
            .collect();
        Ok(Self {
            config,
            product,
            datastrip,
            datastrip_identity,
            shared,
            host,
            terrain,
            plans: Vec::new(),
            regions: BTreeMap::new(),
            atlas: None,
            executions: Vec::new(),
            binding: None,
            nodes: 0,
            resources,
            tangents: BTreeMap::new(),
        })
    }
    pub fn plan(&mut self, parameters: Parameters) -> Result<()> {
        let _range = nvtx::Range::new(c"physical.plan");
        self.clear_plan()?;
        if parameters.bands.is_empty() || parameters.detectors.is_empty() {
            return Err(Error::invalid("nonempty bands and detectors required"));
        }
        for items in [&parameters.bands, &parameters.detectors] {
            let distinct: std::collections::BTreeSet<_> = items.iter().collect();
            if distinct.len() != items.len() {
                return Err(Error::invalid("distinct bands and detectors required"));
            }
        }
        for d in &parameters.detectors {
            if !matches!(d.parse::<u8>(), Ok(1..=12)) || d.len() != 2 {
                return Err(Error::invalid("unknown detector"));
            }
        }
        let bands = parameters
            .bands
            .iter()
            .map(|n| inputs::band(n))
            .collect::<Result<Vec<_>>>()?;
        self.datastrip_identity.unchanged()?;
        let calibration = self.shared.calibration(
            &self.config.gipp,
            &self.datastrip_identity,
            self.datastrip.root(),
            &bands,
            self.config.auto_gipp_selection,
        )?;
        let (gipp, resources) = calibration.as_ref();
        self.resources.extend(resources.iter().cloned());
        let mut plans = Vec::new();
        let mut regions = BTreeMap::<String, terrain::Region>::new();
        let mut tangents = BTreeMap::<String, f64>::new();
        for detector in parameters.detectors {
            let granules = self.product.selected(&detector, self.datastrip.root())?;
            for band in &bands {
                let res = band.resolution as i64;
                let step = self.config.steps[if res == 10 {
                    0
                } else if res == 20 {
                    1
                } else {
                    2
                }];
                let start = granules[0].first_line(res)?;
                let last = granules.last().unwrap();
                let (rows, columns) = last.size(res)?;
                let end = last
                    .first_line(res)?
                    .checked_add(rows)
                    .ok_or_else(|| Error::invalid("granule extent overflow"))?;
                let lattice = labels::Labels::build(
                    step,
                    start,
                    end.checked_sub(start)
                        .ok_or_else(|| Error::invalid("granule extent overflow"))?,
                    columns,
                )?;
                let mut windows = Vec::new();
                let mut first_row = usize::MAX;
                let mut last_row = 0;
                for granule in &granules {
                    let image = granule.images.get(&band.name).ok_or_else(|| {
                        Error::invalid(format!("{} lacks {} image", granule.name, band.name))
                    })?;
                    let line = granule.first_line(res)?;
                    let count = granule.size(res)?.0;
                    let (mut first, last) = lattice.rows(line, count)?;
                    let mut offset = lattice.lines[lattice.row(line)] - line as f64;
                    if offset > 0. {
                        first = first.checked_sub(1).ok_or_else(|| {
                            Error::invalid("coverage needs negative datastrip row")
                        })?;
                        offset -= step;
                    }
                    first_row = first_row.min(first);
                    last_row = last_row.max(last);
                    windows.push(Window {
                        granule_id: granule.name.clone(),
                        granule_path: granule.path.clone(),
                        image_path: image.clone(),
                        first_line: line,
                        line_count: count,
                        rows: [first, last + 1],
                        line_offset: offset,
                        origin_line: line as f64 + offset,
                    });
                }
                for w in &mut windows {
                    w.rows[0] -= first_row;
                    w.rows[1] -= first_row;
                }
                let sensor = self.host.sensor(gipp, band, &detector)?;
                let lines = lattice.sensor_lines(first_row, last_row);
                self.host
                    .check_lines(&sensor, &[lines[0], *lines.last().unwrap()])?;
                let rows = {
                    let _range = nvtx::Range::new(c"physical.row_geometry");
                    self.host.rows(&sensor, &lines)?
                };
                let pixels = lattice.pixels();
                let raw = sensor.raw().to_vec();
                let footprint = {
                    let _range = nvtx::Range::new(c"physical.footprint");
                    math::footprint(&raw, &pixels, &rows)?
                };
                let r = footprint.region;
                let tangent = tangents.entry(detector.clone()).or_default();
                *tangent = tangent.max(footprint.tan_max);
                let union = regions.entry(detector.clone()).or_insert(terrain::Region {
                    west: r.west,
                    south: r.south,
                    east: r.east,
                    north: r.north,
                });
                union.west = union.west.min(r.west);
                union.south = union.south.min(r.south);
                union.east = union.east.max(r.east);
                union.north = union.north.max(r.north);
                let descriptor = Descriptor {
                    band: band.name.clone(),
                    detector: detector.clone(),
                    step,
                    shape: [rows.len(), pixels.len()],
                    first_row,
                    last_row,
                    pixel_offset: lattice.columns[lattice.row(0)],
                    line_offset: lattice.lines[0],
                    solar_line_timing: self.host.line_timing(&sensor),
                    granules: windows,
                    vrt_path: self.product.vrt(&detector, &band.name),
                };
                plans.push(SensorPlan {
                    descriptor,
                    rows,
                    raw,
                    sensor,
                    pixels,
                    lines,
                    lattice,
                });
            }
        }
        for region in regions.values() {
            if region.east - region.west > 180. {
                return Err(Error::new(2, "footprint crosses antimeridian"));
            }
            self.terrain.check_region(*region).map_err(terrain_error)?;
        }
        for r in regions.values() {
            for key in r.cells().map_err(terrain_error)? {
                self.resources
                    .insert(self.terrain.dem.cells[&key].path.clone());
            }
        }
        self.plans = plans;
        self.regions = regions;
        self.tangents = tangents;
        Ok(())
    }
    pub fn sun_vectors(&self, band: &str, detector: &str, lines: Option<&[f64]>) -> Result<Vec<[f64; 3]>> {
        let plan = self
            .plans
            .iter()
            .find(|p| p.descriptor.band == band && p.descriptor.detector == detector)
            .ok_or_else(|| Error::invalid("sensor has no prepared row timing"))?;
        Ok(self.host.sun_vectors(&plan.sensor, lines.unwrap_or(&plan.lines))?)
    }
    pub fn sun_state(&self, band: &str, detector: &str, line: f64) -> Result<[[f64; 3]; 2]> {
        let plan = self.plans.iter()
            .find(|p| p.descriptor.band == band && p.descriptor.detector == detector)
            .ok_or_else(|| Error::invalid("sensor has no prepared row timing"))?;
        Ok(self.host.sun_state(&plan.sensor, line)?)
    }
    pub fn describe(&self) -> Result<Vec<u8>> {
        serde_json::to_vec(&serde_json::json!({"product":self.product,"plans":self.plans.iter().map(|p|&p.descriptor).collect::<Vec<_>>(),"nodes":self.nodes,"resources":self.resources})).map_err(|e|Error::new(5,e.to_string()))
    }
    /// Queues one planned sensor into caller-owned device arrays.
    ///
    /// # Safety
    /// Caller retains contiguous Float64 [3, rows, columns] and u64 scalar storage
    /// until wait/close completes. Context and explicit nondefault stream must
    /// match every previous submission on this model. Returns execution index.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn compute(
        &mut self,
        band: &str,
        detector: &str,
        context: usize,
        stream: usize,
        output: u64,
        output_bytes: usize,
        unresolved: u64,
    ) -> Result<usize> {
        let _range = nvtx::Range::new(c"physical.compute");
        if context == 0
            || stream == 0
            || output == 0
            || unresolved == 0
            || output % 8 != 0
            || unresolved % 8 != 0
        {
            return Err(Error::invalid(
                "explicit context/stream and aligned output pointers required",
            ));
        }
        if let Some(binding) = self.binding {
            if binding != (context, stream) {
                return Err(Error::invalid("model CUDA context/stream drift"));
            }
        }
        let p = self
            .plans
            .iter()
            .find(|p| p.descriptor.band == band && p.descriptor.detector == detector)
            .ok_or_else(|| Error::invalid("band/detector was not planned"))?;
        let bytes = p
            .rows
            .len()
            .checked_mul(p.pixels.len())
            .and_then(|n| n.checked_mul(24))
            .ok_or_else(|| Error::invalid("output extent overflow"))?;
        if output_bytes < bytes
            || output.checked_add(bytes as u64).is_none()
            || unresolved.checked_add(8).is_none()
        {
            return Err(Error::invalid("output extent"));
        }
        if output < unresolved + 8 && unresolved < output + bytes as u64 {
            return Err(Error::invalid("output planes and unresolved scalar alias"));
        }
        if self.atlas.as_ref().map(|a| a.0.as_str()) != Some(detector) {
            self.release_atlas()?;
            let region = *self
                .regions
                .get(detector)
                .ok_or_else(|| Error::invalid("missing detector region"))?;
            self.atlas = Some((
                detector.into(),
                self.terrain
                    .prepare(region, context, stream)
                    .map_err(terrain_error)?,
            ));
        }
        self.binding = Some((context, stream));
        let p = self
            .plans
            .iter()
            .find(|p| p.descriptor.band == band && p.descriptor.detector == detector)
            .unwrap();
        let execution = unsafe {
            self.atlas.as_ref().unwrap().1.compute(
                &p.rows,
                &p.raw,
                &p.pixels,
                self.config.max_samples_per_chunk,
                stream,
                output,
                unresolved,
            )
        }
        .map_err(terrain_error)?;
        self.nodes = self
            .nodes
            .checked_add((bytes / 24) as u64)
            .ok_or_else(|| Error::new(3, "node counter overflow"))?;
        let index = self.executions.len();
        self.executions.push(Some(execution));
        Ok(index)
    }
    pub fn wait_all(&mut self) -> Result<()> {
        for index in 0..self.executions.len() {
            self.wait(index)?;
        }
        Ok(())
    }
    pub fn wait(&mut self, index: usize) -> Result<()> {
        let slot = self
            .executions
            .get_mut(index)
            .ok_or_else(|| Error::invalid("execution index"))?;
        if let Some(e) = slot {
            e.wait().map_err(terrain_error)?;
            e.close().map_err(terrain_error)?;
            *slot = None;
        }
        Ok(())
    }
    pub fn query(&mut self, index: usize) -> Result<bool> {
        match self
            .executions
            .get_mut(index)
            .ok_or_else(|| Error::invalid("execution index"))?
        {
            Some(e) => e.query().map_err(terrain_error),
            None => Ok(true),
        }
    }
    fn release_atlas(&mut self) -> Result<()> {
        self.wait_all()?;
        if let Some((_, atlas)) = &mut self.atlas {
            atlas.close().map_err(terrain_error)?;
        }
        self.atlas = None;
        Ok(())
    }
    fn clear_plan(&mut self) -> Result<()> {
        self.release_atlas()?;
        self.plans.clear();
        self.regions.clear();
        self.tangents.clear();
        Ok(())
    }
    pub fn close(&mut self) -> Result<()> {
        self.release_atlas()
    }
}
fn terrain_error(e: terrain::Error) -> Error {
    use terrain::ErrorKind::*;
    Error::new(
        match e.kind {
            InvalidInput => 1,
            UnsupportedMeaning => 2,
            ResourceLimit => 3,
            Cuda => 4,
            Internal => 5,
        },
        e.detail,
    )
}
