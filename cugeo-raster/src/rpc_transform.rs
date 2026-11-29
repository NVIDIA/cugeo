// SPDX-FileCopyrightText: Copyright (c) 2003, Frank Warmerdam <warmerdam@pobox.com>
// SPDX-FileCopyrightText: Copyright (c) 2009-2013, Even Rouault <even dot rouault at spatialys.com>
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 AND MIT
// RPC initialization, iteration and DEM sampling adapt GDAL v3.8.4
// alg/gdal_rpc.cpp; see THIRD_PARTY_NOTICES.md.

use crate::{Error, Result, RpcImageCorrection, RpcMetadata, RpcModel};

mod batch;
mod dem;
pub(crate) use batch::HostPoints;
#[cfg(feature = "cuda")]
pub(crate) mod rpc_transform_cuda;
use dem::RpcDem;

/// Native RPC point outcome, independent of ordinary Python error presentation.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RpcPointStatus {
    Success = 0,
    Numerical = 1,
    Nonconvergence = 2,
    Terrain = 3,
    Coordinate = 4,
    Footprint = 5,
}

impl RpcPointStatus {
    pub(crate) fn name(self) -> &'static [u8] {
        match self {
            Self::Success => b"success\0",
            Self::Numerical => b"numerical\0",
            Self::Nonconvergence => b"nonconvergence\0",
            Self::Terrain => b"terrain\0",
            Self::Coordinate => b"coordinate\0",
            Self::Footprint => b"footprint\0",
        }
    }
}

/// Per-point coordinates or a point failure; native call-level errors are separate.
pub type RpcPointResult = std::result::Result<(f64, f64), RpcPointStatus>;

#[derive(Debug)]
enum RpcFailure {
    Point(RpcPointStatus),
    Global(Error),
}
impl From<RpcPointStatus> for RpcFailure {
    fn from(value: RpcPointStatus) -> Self {
        Self::Point(value)
    }
}
impl From<Error> for RpcFailure {
    fn from(value: Error) -> Self {
        Self::Global(value)
    }
}
type Evaluation<T> = std::result::Result<T, RpcFailure>;
fn point_result(value: Evaluation<(f64, f64)>) -> Result<RpcPointResult> {
    match value {
        Ok(v) => Ok(Ok(v)),
        Err(RpcFailure::Point(s)) => Ok(Err(s)),
        Err(RpcFailure::Global(e)) => Err(e),
    }
}

fn pixel_residual(observed: (f64, f64), target: (f64, f64)) -> Option<f64> {
    let dx = observed.0 - target.0;
    let dy = observed.1 - target.1;
    (dx.is_finite() && dy.is_finite()).then_some(dx.abs().max(dy.abs()))
}

/// Inverse policy: ordinary reference iteration or the sampled-envelope Newton policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RpcInversePolicy {
    Reference,
    Grid,
}

/// DEM storage independent of inverse policy. Bounded preparation reads only
/// demanded codec windows; point snapshots decode and retain immutable nodes
/// during construction without a CUDA context.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RpcPreparation {
    Bounded = 0,
    PointSnapshot = 1,
}

/// Immutable native RPC model, height resources and inverse initialization.
/// Coordinates are WGS84 degrees, metres and image pixel corners; host calls
/// complete synchronously and return a status for every point.
pub struct RpcTransformer {
    model: RpcModel,
    correction: RpcImageCorrection,
    height: f64,
    height_scale: f64,
    threshold: f64,
    iterations: usize,
    dem: Option<RpcDem>,
    inverse: [f64; 6],
    reference_height: f64,
    reference_ready: bool,
    #[cfg(feature = "cuda")]
    gate: std::sync::Arc<crate::cuda::OneInFlight>,
}

pub(crate) struct RpcHostContext {
    budget: usize,
    pub(crate) memory: crate::mapped_file::WorkingMemory,
    cache: dem::DemCache,
}

impl RpcHostContext {
    pub(crate) fn new(budget: usize) -> Self {
        Self {
            budget,
            memory: Default::default(),
            cache: Default::default(),
        }
    }
}

impl RpcTransformer {
    /// Specialist corrected geometry sharing ordinary height resources and
    /// inverse iteration. Forward admission does not require an inverse seed.
    /// The correction remains separate from the detached metadata snapshot.
    pub fn from_gdal_corrected(
        metadata: &[(&str, &str)],
        options: &[(&str, &str)],
        correction: RpcImageCorrection,
        preparation: RpcPreparation,
    ) -> Result<Self> {
        let mut owner =
            Self::from_gdal_policy(metadata, options, RpcInversePolicy::Grid, preparation)?;
        owner.correction = correction;
        Ok(owner)
    }

    pub const fn correction(&self) -> RpcImageCorrection {
        self.correction
    }

    pub(crate) fn validate_inverse(&self) -> Result<()> {
        self.correction.inverse_linear().map(|_| ())
    }
    /// Snapshot a full GDAL RPC mapping and case-insensitive transformer options.
    /// Preparation selects bounded reads or a complete immutable DEM snapshot;
    /// neither requires a CUDA context. Unsupported options return capability
    /// code 2; DEM preparation fails before execution. Mapping bounds affect
    /// initialization, not validity.
    pub fn from_gdal(
        metadata: &[(&str, &str)],
        options: &[(&str, &str)],
        preparation: RpcPreparation,
    ) -> Result<Self> {
        Self::from_gdal_policy(metadata, options, RpcInversePolicy::Reference, preparation)
    }

    /// Select reference or sampled-envelope inverse admission. Grid admission
    /// permits a singular reference affine; its bounded Newton solver decides
    /// each point independently. Options and height resources are shared.
    pub fn from_gdal_policy(
        metadata: &[(&str, &str)],
        options: &[(&str, &str)],
        policy: RpcInversePolicy,
        preparation: RpcPreparation,
    ) -> Result<Self> {
        let model = RpcMetadata::from_gdal(metadata)?.model()?;
        let value = |key: &str| {
            options
                .iter()
                .rev()
                .find(|(k, _)| k.eq_ignore_ascii_case(key))
                .map(|(_, v)| *v)
        };
        for (key, _) in options {
            if ![
                "RPC_HEIGHT",
                "RPC_HEIGHT_SCALE",
                "RPC_PIXEL_ERROR_THRESHOLD",
                "RPC_MAX_ITERATIONS",
                "RPC_DEM",
                "RPC_DEMINTERPOLATION",
                "RPC_DEM_MISSING_VALUE",
                "RPC_DEM_SRS",
                "RPC_DEM_APPLY_VDATUM_SHIFT",
                "terrain_vertical_reference",
                "terrain_grid_directory",
                "terrain_coordinate_epoch",
            ]
            .iter()
            .any(|k| key.eq_ignore_ascii_case(k))
            {
                return Err(Error::Unsupported(format!(
                    "unsupported meaning: RPC transformer option {key}"
                )));
            }
        }
        let number = |key: &str, default: f64| -> Result<f64> {
            let n = value(key)
                .map(crate::rpc_metadata::atof_dot)
                .unwrap_or(default);
            let requires_finite = key != "RPC_PIXEL_ERROR_THRESHOLD"
                && (key != "RPC_HEIGHT_SCALE" || value("RPC_DEM").is_some());
            if requires_finite && !n.is_finite() {
                return Err(Error::Unsupported(format!(
                    "unsupported meaning: nonfinite {key}"
                )));
            }
            Ok(n)
        };
        let dem = RpcDem::prepare(options, preparation)?;
        let max_iter = value("RPC_MAX_ITERATIONS")
            .map(atoi)
            .transpose()?
            .unwrap_or(0);
        let mut owner = Self {
            model,
            correction: RpcImageCorrection::IDENTITY,
            height: number("RPC_HEIGHT", 0.)?,
            height_scale: number("RPC_HEIGHT_SCALE", 1.)?,
            threshold: number("RPC_PIXEL_ERROR_THRESHOLD", 0.1)?,
            iterations: if max_iter > 0 {
                max_iter as usize
            } else if dem.is_some() {
                20
            } else {
                10
            },
            dem,
            inverse: [0.; 6],
            reference_height: 0.,
            reference_ready: false,
            #[cfg(feature = "cuda")]
            gate: std::sync::Arc::new(crate::cuda::OneInFlight::new()),
        };
        let field = |key: &str, default| {
            metadata
                .iter()
                .find(|(k, _)| k.eq_ignore_ascii_case(key))
                .map(|(_, v)| crate::rpc_metadata::atof(v))
                .unwrap_or(default)
        };
        let bounds = [
            field("MIN_LONG", -180.),
            field("MIN_LAT", -90.),
            field("MAX_LONG", 180.),
            field("MAX_LAT", 90.),
        ];
        let initialization = owner.initialize(bounds);
        if policy == RpcInversePolicy::Reference {
            initialization?;
        }

        Ok(owner)
    }

    fn initialize(&mut self, bounds: [f64; 4]) -> Result<()> {
        let v = self.model.geotiff_tag();
        let offsets = (v[5], v[4]);
        let mut reference = if bounds[0] != -180. || bounds[2] != 180. {
            ((bounds[0] + bounds[2]) * 0.5, (bounds[1] + bounds[3]) * 0.5)
        } else {
            offsets
        };
        let evaluate = |location: (f64, f64)| -> Result<Option<(f64, f64)>> {
            Ok(
                point_result(self.forward_point(location.0, location.1, 0.))?
                    .ok()
                    .or_else(|| self.model.ground_to_pixel(location.0, location.1, 0.)),
            )
        };
        let mut pixel = evaluate(reference)?;
        if pixel.is_none_or(|(x, y)| x < 0. || y < 0. || x > 100000. || y > 100000.) {
            reference = offsets;
            pixel = evaluate(reference)?;
        }
        let pixel = pixel.ok_or_else(|| {
            Error::Unsupported("unsupported meaning: RPC reference point is not finite".into())
        })?;
        self.reference_height = match self.ground_height(reference.0, reference.1) {
            Ok(h) => h,
            Err(RpcFailure::Point(_)) => 0.,
            Err(RpcFailure::Global(e)) => return Err(e),
        };
        let east =
            self.model
                .ground_to_pixel(reference.0 + 0.0001, reference.1, self.reference_height);
        let north =
            self.model
                .ground_to_pixel(reference.0, reference.1 + 0.0001, self.reference_height);
        let (east, north) = east.zip(north).ok_or_else(|| {
            Error::Unsupported("unsupported meaning: RPC inverse initialization".into())
        })?;
        let a = (east.0 - pixel.0) / 0.0001;
        let b = (north.0 - pixel.0) / 0.0001;
        let c = (east.1 - pixel.1) / 0.0001;
        let d = (north.1 - pixel.1) / 0.0001;
        let transform = [
            pixel.0 - a * reference.0 - b * reference.1,
            a,
            b,
            pixel.1 - c * reference.0 - d * reference.1,
            c,
            d,
        ];
        self.inverse =
            crate::warp::invert_affine_transform(transform, "RPC inverse initialization")
                .map_err(|e| Error::Unsupported(format!("unsupported meaning: {e}")))?;
        self.reference_ready = true;
        Ok(())
    }

    /// JSON for the retained vertical operation, or null when none is applied.
    pub fn vertical_datum_json(&self) -> String {
        self.dem
            .as_ref()
            .map_or_else(|| "null".into(), |dem| dem.explain_json())
    }

    /// Borrow the uncorrected polynomial and explicit footprint. An attached
    /// nonidentity correction cannot be represented by this metadata (code 2).
    pub fn model(&self) -> Result<&RpcModel> {
        if !self.correction.is_identity() {
            return Err(Error::Unsupported(
                "missing capability: corrected sensor has no plain RPC00B serialization".into(),
            ));
        }
        Ok(&self.model)
    }

    fn ground_height(&self, lon: f64, lat: f64) -> Evaluation<f64> {
        self.ground_height_bounded(lon, lat, &mut RpcHostContext::new(usize::MAX))
    }

    fn ground_height_bounded(
        &self,
        lon: f64,
        lat: f64,
        context: &mut RpcHostContext,
    ) -> Evaluation<f64> {
        let Some(dem) = &self.dem else {
            return Ok(self.height);
        };
        let (dem, vertical) = dem.height_bounded(
            lon,
            lat,
            self.height_scale,
            context.budget,
            &mut context.memory,
            &mut context.cache,
        )?;
        let h = self.height + self.height_scale * dem + vertical;
        if h.is_finite() {
            Ok(h)
        } else {
            Err(RpcPointStatus::Numerical.into())
        }
    }

    fn evaluate_corrected(
        &self,
        lon: f64,
        lat: f64,
        height: f64,
        correction: RpcImageCorrection,
    ) -> Evaluation<crate::rpc::RpcPixels> {
        if !self.model.footprint_contains(lon, lat) {
            return Err(RpcPointStatus::Footprint.into());
        }
        self.model
            .evaluate_pixels(lon, lat, height, correction)
            .ok_or_else(|| RpcPointStatus::Numerical.into())
    }

    /// Ground lon/lat/Z to continuous column/row; Z is added to the prepared
    /// constant, scaled DEM and separately applicable vertical correction.
    pub fn forward(&self, lon: f64, lat: f64, z: f64) -> Result<RpcPointResult> {
        self.forward_bounded(lon, lat, z, &mut RpcHostContext::new(usize::MAX))
    }

    pub(crate) fn forward_bounded(
        &self,
        lon: f64,
        lat: f64,
        z: f64,
        context: &mut RpcHostContext,
    ) -> Result<RpcPointResult> {
        point_result(
            self.forward_corrected(lon, lat, z, self.correction, context)
                .map(|pixels| pixels.corrected),
        )
    }

    fn forward_point(&self, lon: f64, lat: f64, z: f64) -> Evaluation<(f64, f64)> {
        self.forward_corrected(
            lon,
            lat,
            z,
            RpcImageCorrection::IDENTITY,
            &mut RpcHostContext::new(usize::MAX),
        )
        .map(|pixels| pixels.raw)
    }

    fn forward_corrected(
        &self,
        lon: f64,
        lat: f64,
        z: f64,
        correction: RpcImageCorrection,
        context: &mut RpcHostContext,
    ) -> Evaluation<crate::rpc::RpcPixels> {
        if !lon.is_finite() || !lat.is_finite() || !z.is_finite() {
            return Err(RpcPointStatus::Numerical.into());
        }
        self.evaluate_corrected(
            lon,
            lat,
            z + self.ground_height_bounded(lon, lat, context)?,
            correction,
        )
    }

    /// Pixel-corner column/row/Z to lon/lat with the selected inverse policy.
    pub fn inverse(
        &self,
        column: f64,
        row: f64,
        z: f64,
        policy: RpcInversePolicy,
    ) -> Result<RpcPointResult> {
        self.inverse_bounded(column, row, z, policy, &mut RpcHostContext::new(usize::MAX))
    }

    pub(crate) fn inverse_bounded(
        &self,
        column: f64,
        row: f64,
        z: f64,
        policy: RpcInversePolicy,
        context: &mut RpcHostContext,
    ) -> Result<RpcPointResult> {
        let target = (column, row);
        let Some((column, row)) = self.correction.undo(column, row)? else {
            return Ok(Err(RpcPointStatus::Numerical));
        };
        point_result(self.inverse_point(column, row, z, policy, target, context))
    }

    fn inverse_point(
        &self,
        column: f64,
        row: f64,
        z: f64,
        policy: RpcInversePolicy,
        target: (f64, f64),
        context: &mut RpcHostContext,
    ) -> Evaluation<(f64, f64)> {
        if !column.is_finite() || !row.is_finite() || !z.is_finite() {
            return Err(RpcPointStatus::Numerical.into());
        }
        if policy == RpcInversePolicy::Grid {
            return self.grid_inverse(column, row, z, target, context);
        }
        if !self.reference_ready {
            return Err(RpcPointStatus::Nonconvergence.into());
        }
        let g = self.inverse;
        let mut lon = g[0] + g[1] * column + g[2] * row;
        let mut lat = g[3] + g[4] * column + g[5] * row;
        let mut last: Option<(f64, f64, f64, f64)> = None;
        let mut below_two = 0;
        for iteration in 0..self.iterations {
            let (height, provisional) = match self.ground_height_bounded(lon, lat, context) {
                Ok(h) => (h, false),
                Err(RpcFailure::Point(RpcPointStatus::Terrain)) if iteration == 0 => {
                    (self.seed_height_bounded(lon, lat, context)?, true)
                }
                Err(cause) => return Err(cause),
            };
            let pixels = self.evaluate_corrected(lon, lat, z + height, self.correction)?;
            let (x, y) = pixels.raw;
            let dx = x - column;
            let dy = y - row;
            let residual = dx.abs().max(dy.abs());
            let corrected_residual =
                pixel_residual(pixels.corrected, target).ok_or(RpcPointStatus::Numerical)?;
            if corrected_residual < self.threshold && !provisional {
                return Ok((lon, lat));
            }
            if self.dem.is_some() {
                if let Some((last_lon, last_lat, last_dx, last_dy)) = last {
                    if dx * last_dx < 0. && dy * last_dy < 0. {
                        lon = (dx.abs() * last_lon + last_dx.abs() * lon)
                            / (dx.abs() + last_dx.abs());
                        lat = (dy.abs() * last_lat + last_dy.abs() * lat)
                            / (dy.abs() + last_dy.abs());
                        last = None;
                        below_two = 0;
                        continue;
                    }
                }
            }
            let boost = if self.dem.is_some() && below_two >= 5 && residual < 2. {
                10.
            } else {
                1.
            };
            below_two = if residual < 2. { below_two + 1 } else { 0 };
            last = Some((lon, lat, dx, dy));
            lon = lon - dx * g[1] * boost - dy * g[2] * boost;
            lat = lat - dx * g[4] * boost - dy * g[5] * boost;
        }
        Err(RpcPointStatus::Nonconvergence.into())
    }

    #[cfg(test)]
    fn seed_height(&self, lon: f64, lat: f64) -> Evaluation<f64> {
        self.seed_height_bounded(lon, lat, &mut RpcHostContext::new(usize::MAX))
    }

    fn seed_height_bounded(
        &self,
        lon: f64,
        lat: f64,
        context: &mut RpcHostContext,
    ) -> Evaluation<f64> {
        match self.dem.as_ref().map(|dem| {
            dem.snapped_height(
                lon,
                lat,
                self.height_scale,
                context.budget,
                &mut context.memory,
                &mut context.cache,
            )
        }) {
            Some(Ok((d, v))) => Ok(self.height + self.height_scale * d + v),
            Some(Err(RpcFailure::Point(RpcPointStatus::Terrain))) | None => {
                Ok(self.reference_height)
            }
            Some(Err(failure)) => Err(failure),
        }
    }

    fn grid_inverse(
        &self,
        column: f64,
        row: f64,
        z: f64,
        target: (f64, f64),
        context: &mut RpcHostContext,
    ) -> Evaluation<(f64, f64)> {
        let v = self.model.geotiff_tag();
        let (mut lon, mut lat) = (v[5], v[4]);
        let dl = (v[10].abs() * 1e-5).max(1e-8);
        let dp = (v[9].abs() * 1e-5).max(1e-8);
        for _ in 0..30 {
            let pixels = self.forward_corrected(lon, lat, z, self.correction, context)?;
            let center = pixels.raw;
            let dx = center.0 - column;
            let dy = center.1 - row;
            let corrected_residual =
                pixel_residual(pixels.corrected, target).ok_or(RpcPointStatus::Numerical)?;
            if corrected_residual < 1e-5 {
                return Ok((lon, lat));
            }
            let east = self
                .forward_corrected(lon + dl, lat, z, RpcImageCorrection::IDENTITY, context)?
                .raw;
            let north = self
                .forward_corrected(lon, lat + dp, z, RpcImageCorrection::IDENTITY, context)?
                .raw;
            let (a, b, c, d) = (
                (east.0 - center.0) / dl,
                (north.0 - center.0) / dp,
                (east.1 - center.1) / dl,
                (north.1 - center.1) / dp,
            );
            let det = a * d - b * c;
            if !det.is_finite() || det.abs() < 1e-20 {
                break;
            }
            let sl = (d * dx - b * dy) / det;
            let sp = (-c * dx + a * dy) / det;
            let scale = 1f64
                .max(sl.abs() / v[10].abs().max(1e-8))
                .max(sp.abs() / v[9].abs().max(1e-8));
            lon -= sl / scale;
            lat -= sp / scale;
            if !lon.is_finite() || !lat.is_finite() || lat.abs() > 90. {
                break;
            }
        }
        Err(RpcPointStatus::Nonconvergence.into())
    }
}

fn atoi(text: &str) -> Result<i32> {
    let text = text.trim_start_matches([' ', '\t', '\r', '\n', '\u{000b}', '\u{000c}']);
    let sign = usize::from(text.starts_with(['+', '-']));
    let end = text
        .char_indices()
        .skip(sign)
        .find(|(_, c)| !c.is_ascii_digit())
        .map(|(i, _)| i)
        .unwrap_or(text.len());
    if end <= sign {
        return Ok(0);
    }
    text[..end].parse().map_err(|_| {
        Error::Unsupported(
            "unsupported meaning: RPC_MAX_ITERATIONS outside native integer range".into(),
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn provisional_dem_seeds_use_effective_height_and_each_clamp() {
        let data: serde_json::Value =
            serde_json::from_str(include_str!("../tests/data/rpc_transforms.json")).unwrap();
        let data = &data["payload"];
        let hex = data["dem"].as_str().unwrap();
        let bytes: Vec<u8> = (0..hex.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
            .collect();
        let path = std::env::temp_dir().join(format!("rpc-seeds-{}.tif", std::process::id()));
        std::fs::write(&path, bytes).unwrap();
        let metadata: Vec<_> = data["metadata"]
            .as_object()
            .unwrap()
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_str().unwrap()))
            .collect();
        let mut owner = RpcTransformer::from_gdal(
            &metadata,
            &[
                ("RPC_DEM", path.to_str().unwrap()),
                ("RPC_HEIGHT", "17"),
                ("RPC_HEIGHT_SCALE", "1.8"),
            ],
            RpcPreparation::Bounded,
        )
        .unwrap();
        for (lon, lat, raw) in [
            (9.85, 20.105, 100.),
            (9.915, 20.16, 100.),
            (10.3, 20.105, 135.),
            (9.915, 19.8, 82.),
            (9.945, 20.105, 105.),
        ] {
            assert!((owner.seed_height(lon, lat).unwrap() - (17. + 1.8 * raw)).abs() < 1e-9);
        }
        owner.reference_height = 123.4;
        assert!((owner.seed_height(10.005, 20.015).unwrap() - 123.4).abs() < 1e-12);
        assert!(owner.forward(100., 100., 0.).unwrap().is_err());
        std::fs::remove_file(path).unwrap();
    }
    #[test]
    fn grid_inverse_retains_normalized_steps_and_iteration_envelope() {
        let corpus: serde_json::Value =
            serde_json::from_str(include_str!("../tests/data/rpc_transforms.json")).unwrap();
        let mut metadata = corpus["payload"]["metadata"].as_object().unwrap().clone();
        for (name, index) in [
            ("LINE_NUM_COEFF", 2),
            ("LINE_DEN_COEFF", 0),
            ("SAMP_NUM_COEFF", 1),
            ("SAMP_DEN_COEFF", 0),
        ] {
            let text = (0..20)
                .map(|i| if i == index { "1" } else { "0" })
                .collect::<Vec<_>>()
                .join(" ");
            metadata.insert(name.into(), text.into());
        }
        let pairs: Vec<_> = metadata
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_str().unwrap()))
            .collect();
        let owner = RpcTransformer::from_gdal_policy(
            &pairs,
            &[],
            RpcInversePolicy::Grid,
            RpcPreparation::Bounded,
        )
        .unwrap();
        let result = owner
            .inverse(2900., 40.5, 0., RpcInversePolicy::Grid)
            .unwrap()
            .unwrap();
        assert!((result.0 - 12.8495).abs() < 1e-10 && (result.1 - 20.).abs() < 1e-10);
        assert_eq!(
            owner
                .inverse(3500., 40.5, 0., RpcInversePolicy::Grid)
                .unwrap(),
            Err(RpcPointStatus::Nonconvergence)
        );
        for name in ["LINE_OFF", "SAMP_OFF", "LAT_OFF", "LONG_OFF", "HEIGHT_OFF"] {
            metadata.insert(name.into(), "0".into());
        }
        for name in [
            "LINE_SCALE",
            "SAMP_SCALE",
            "LAT_SCALE",
            "LONG_SCALE",
            "HEIGHT_SCALE",
        ] {
            metadata.insert(name.into(), "1".into());
        }
        metadata.insert(
            "SAMP_NUM_COEFF".into(),
            "0 1 0 0 0 0 0 0.5 0 0 0 0 0 0 0 0 0 0 0 0".into(),
        );
        let pairs: Vec<_> = metadata
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_str().unwrap()))
            .collect();
        let owner = RpcTransformer::from_gdal_policy(
            &pairs,
            &[],
            RpcInversePolicy::Grid,
            RpcPreparation::Bounded,
        )
        .unwrap();
        let point = owner
            .inverse(0.605, 0.7, 0., RpcInversePolicy::Grid)
            .unwrap()
            .unwrap();
        assert!((point.0 - 0.1).abs() < 1e-8 && (point.1 - 0.2).abs() < 1e-10);
        assert!((point.0 + 0.5 * point.0 * point.0 + 0.5 - 0.605).abs() < 1e-5);
    }

    #[test]
    fn snapped_vertical_heights_and_inverse_keep_the_horizontal_guess() {
        let data: serde_json::Value =
            serde_json::from_str(include_str!("../tests/data/rpc_transforms.json")).unwrap();
        let data = &data["payload"];
        let root = std::env::temp_dir().join(format!(
            "rpc-height-seeds-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir(&root).unwrap();
        let decode = |hex: &str| {
            (0..hex.len())
                .step_by(2)
                .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
                .collect::<Vec<_>>()
        };
        let dem = root.join("dem.tif");
        std::fs::write(
            &dem,
            decode(data["resources"]["dem_vertical"].as_str().unwrap()),
        )
        .unwrap();
        std::fs::write(
            root.join("us_nga_egm96_15.tif"),
            decode(data["resources"]["geoid"].as_str().unwrap()),
        )
        .unwrap();
        let metadata: Vec<_> = data["metadata"]
            .as_object()
            .unwrap()
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_str().unwrap()))
            .collect();
        let options = [
            ("RPC_DEM", dem.to_str().unwrap()),
            ("terrain_vertical_reference", "EPSG:4326+5773"),
            ("terrain_grid_directory", root.to_str().unwrap()),
            ("RPC_HEIGHT", "17"),
            ("RPC_HEIGHT_SCALE", "1.8"),
            ("RPC_PIXEL_ERROR_THRESHOLD", "0.0000000001"),
        ];
        let mut owner =
            RpcTransformer::from_gdal(&metadata, &options, RpcPreparation::Bounded).unwrap();
        assert!((owner.reference_height - 330.).abs() < 1e-9);
        for (lon, lat, snapped_lon, snapped_lat) in [
            (9.2, 20., 9.85, 20.),
            (10., 21., 10., 20.15),
            (9.2, 21., 9.85, 20.15),
            (12., 20., 10.35, 20.),
            (10., 18., 10., 19.65),
        ] {
            let expected =
                17. + 1.8 * 160. + 25. + 2. * (snapped_lon - 10.) - 3. * (snapped_lat - 20.);
            assert!((owner.seed_height(lon, lat).unwrap() - expected).abs() < 1e-9);
        }
        for (a, b) in [(0.001, 0.), (0., 0.001), (0.001, 0.001)] {
            let mut values = [0.; 92];
            values[2..7].copy_from_slice(&[40., 50., 20., 10., 0.]);
            values[7..12].fill(1.);
            values[14] = 1.;
            values[15] = b;
            values[32] = 1.;
            values[53] = 1.;
            values[55] = a;
            values[72] = 1.;
            owner.model = RpcModel::from_geotiff_tag(&values).unwrap();
            owner.initialize([-180., -90., 180., 90.]).unwrap();
            let (lon, lat) = owner
                .inverse(
                    50.5 + a * 1330.,
                    40.5 + b * 1330.,
                    1000.,
                    RpcInversePolicy::Reference,
                )
                .unwrap()
                .unwrap_or_else(|error| {
                    panic!(
                        "a={a} b={b} inverse={:?} reference={} error={error:?}",
                        owner.inverse, owner.reference_height
                    )
                });
            assert!((lon - 10.).abs() < 1e-9 && (lat - 20.).abs() < 1e-9);
        }
        std::fs::remove_dir_all(root).unwrap();
    }
}
