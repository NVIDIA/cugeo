// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! SAFE solar and selected-detector viewing geometry in tile CRS metres/degrees.

use crate::sentinel2::{parse_document, read_contained_xml};
use crate::{Error, Result};
use crate::{Sentinel2Level, Sentinel2Product};
use roxmltree::{Document, Node};
use std::path::Path;
use std::path::PathBuf;

#[derive(Clone, Debug)]
pub struct SolarAngleGrid {
    pub width: usize,
    pub height: usize,
    /// Nodal upper-left easting/northing followed by positive column/row spacing, metres.
    pub registration: [f64; 4],
    pub zenith: Vec<f32>,
    pub azimuth: Vec<f32>,
}

#[derive(Clone, Copy, Debug)]
pub struct MeanViewingAngle {
    pub zenith: f64,
    pub azimuth: f64,
}

/// Explicit viewing strategy; detector IDs are physical SAFE IDs, 1 through 12.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SurfaceViewing {
    Mean,
    Nodal(u32),
}

impl SurfaceViewing {
    pub fn from_ids(strategy: u32, detector: u32) -> Result<Self> {
        match (strategy, detector) {
            (0, 0) => Ok(Self::Mean),
            (1, 1..=12) => Ok(Self::Nodal(detector)),
            _ => Err(invalid(
                "viewing strategy requires mean/0 or nodal/detector 1..12",
            )),
        }
    }
}

/// One registered component in tile CRS metres; NaN nodes denote missing coverage.
#[derive(Clone, Debug)]
pub struct ViewingAngleGrid {
    pub width: usize,
    pub height: usize,
    pub registration: [f64; 4],
    pub values: Vec<f32>,
}

#[derive(Clone, Debug)]
pub struct NodalViewingAngle {
    pub zenith: ViewingAngleGrid,
    pub azimuth: ViewingAngleGrid,
}

#[derive(Clone, Debug)]
pub struct SurfaceAngleMetadata {
    pub epsg: u32,
    pub solar: SolarAngleGrid,
    pub viewing: [Option<MeanViewingAngle>; 13],
    pub viewing_strategy: SurfaceViewing,
    pub nodal_viewing: [Option<NodalViewingAngle>; 13],
    /// Earth–Sun distance correction U in reflectance = radiance*pi/(E0*U*cos(SZA)).
    pub solar_irradiance_factor: f64,
    /// Canonical product and selected tile XML paths consumed by parsing.
    pub resources: Vec<PathBuf>,
}

fn invalid(message: &str) -> Error {
    Error::InvalidArgument(format!("SAFE surface geometry: {message}"))
}
fn child<'a, 'i>(node: Node<'a, 'i>, name: &str) -> Result<Node<'a, 'i>> {
    let mut found = node.children().filter(|n| n.has_tag_name(name));
    let result = found
        .next()
        .ok_or_else(|| invalid(&format!("missing {name}")))?;
    if found.next().is_some() {
        return Err(invalid(&format!("duplicate {name}")));
    }
    Ok(result)
}
fn number(node: Node<'_, '_>) -> Result<f64> {
    node.text()
        .ok_or_else(|| invalid("empty numeric element"))?
        .trim()
        .parse::<f64>()
        .map_err(|_| invalid("invalid numeric element"))
}
fn unique<'a, 'i>(doc: &'a Document<'i>, name: &str) -> Result<Node<'a, 'i>> {
    let mut nodes = doc.descendants().filter(|n| n.has_tag_name(name));
    let node = nodes
        .next()
        .ok_or_else(|| invalid(&format!("missing {name}")))?;
    if nodes.next().is_some() {
        return Err(invalid(&format!("duplicate {name}")));
    }
    Ok(node)
}
fn angle_grid(node: Node<'_, '_>, maximum: f64) -> Result<(usize, usize, [f64; 2], Vec<f32>)> {
    for name in ["COL_STEP", "ROW_STEP"] {
        if child(node, name)?
            .attribute("unit")
            .is_some_and(|unit| unit != "m")
        {
            return Err(invalid("angle spacing must be metres"));
        }
    }
    let dx = number(child(node, "COL_STEP")?)?;
    let dy = number(child(node, "ROW_STEP")?)?;
    if !dx.is_finite() || !dy.is_finite() || dx <= 0.0 || dy <= 0.0 {
        return Err(invalid("nonpositive angle-grid spacing"));
    }
    let list = child(node, "Values_List")?;
    let mut values = Vec::new();
    let mut width = 0;
    let mut height = 0;
    for row in list.children().filter(|n| n.has_tag_name("VALUES")) {
        let mut count = 0;
        for text in row.text().unwrap_or("").split_whitespace() {
            let value = text
                .parse::<f64>()
                .map_err(|_| invalid("invalid angle-grid sample"))?;
            if value.is_infinite() || (value.is_finite() && !(0.0..=maximum).contains(&value)) {
                return Err(invalid("angle-grid sample out of range"));
            }
            values.push(value as f32);
            count += 1;
        }
        if height == 0 {
            width = count;
        }
        if count != width || count < 2 {
            return Err(invalid("ragged or empty angle-grid row"));
        }
        height += 1;
    }
    if height < 2 {
        return Err(invalid("angle grid needs at least two rows"));
    }
    Ok((width, height, [dx, dy], values))
}
fn detector_viewing(
    doc: &Document<'_>,
    origin: [f64; 2],
    strategy: SurfaceViewing,
) -> Result<[Option<NodalViewingAngle>; 13]> {
    let mut nodal_viewing = std::array::from_fn(|_| None);
    if let SurfaceViewing::Nodal(detector) = strategy {
        for node in doc
            .descendants()
            .filter(|n| n.has_tag_name("Viewing_Incidence_Angles_Grids"))
        {
            let id = node
                .attribute("detectorId")
                .and_then(|v| v.parse::<u32>().ok())
                .filter(|v| (1..=12).contains(v))
                .ok_or_else(|| invalid("invalid viewing detectorId"))?;
            if id != detector {
                continue;
            }
            let band = node
                .attribute("bandId")
                .and_then(|v| v.parse::<usize>().ok())
                .filter(|&v| v < 13)
                .ok_or_else(|| invalid("invalid nodal viewing bandId"))?;
            if nodal_viewing[band].is_some() {
                return Err(invalid("duplicate detector/band viewing grid"));
            }
            let component = |name, maximum| -> Result<ViewingAngleGrid> {
                let (width, height, spacing, values) = angle_grid(child(node, name)?, maximum)?;
                Ok(ViewingAngleGrid {
                    width,
                    height,
                    registration: [origin[0], origin[1], spacing[0], spacing[1]],
                    values,
                })
            };
            nodal_viewing[band] = Some(NodalViewingAngle {
                zenith: component("Zenith", 90.0)?,
                azimuth: component("Azimuth", 360.0)?,
            });
        }
    }
    Ok(nodal_viewing)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn component(name: &str, step: &str, rows: &str) -> String {
        format!("<{name}><COL_STEP unit=\"m\">{step}</COL_STEP><ROW_STEP>{step}</ROW_STEP><Values_List>{rows}</Values_List></{name}>")
    }
    fn entry(band: usize, detector: u32, value: &str) -> String {
        let z = component(
            "Zenith",
            "30",
            &format!("<VALUES>{value} 2</VALUES><VALUES>3 nan</VALUES>"),
        );
        let a = component(
            "Azimuth",
            "50",
            "<VALUES>359 1 2</VALUES><VALUES>10 20 30</VALUES><VALUES>40 50 60</VALUES>",
        );
        format!("<Viewing_Incidence_Angles_Grids bandId=\"{band}\" detectorId=\"{detector}\">{z}{a}</Viewing_Incidence_Angles_Grids>")
    }
    fn parse(xml: &str, mode: SurfaceViewing) -> Result<[Option<NodalViewingAngle>; 13]> {
        let doc = Document::parse(xml).unwrap();
        detector_viewing(&doc, [300080., 4700040.], mode)
    }
    #[test]
    fn selected_detector_band_and_component_registration() {
        for reverse in [false, true] {
            let mut entries: Vec<_> = (0..13)
                .flat_map(|b| [entry(b, 7, "80"), entry(b, 8, &(b + 1).to_string())])
                .collect();
            if reverse {
                entries.reverse();
            }
            let xml = format!("<root>{}</root>", entries.join(""));
            let grids = parse(&xml, SurfaceViewing::Nodal(8)).unwrap();
            for (band, grid) in grids.iter().enumerate() {
                let grid = grid.as_ref().unwrap();
                assert_eq!(grid.zenith.values[0], (band + 1) as f32);
                assert!(grid.zenith.values[3].is_nan());
                assert_eq!(grid.zenith.registration, [300080., 4700040., 30., 30.]);
                assert_eq!(grid.azimuth.registration, [300080., 4700040., 50., 50.]);
                assert_eq!((grid.azimuth.width, grid.azimuth.height), (3, 3));
            }
            assert!(grids.iter().all(Option::is_some));
            assert!(parse(&xml, SurfaceViewing::Nodal(9))
                .unwrap()
                .iter()
                .all(Option::is_none));
        }
    }
    #[test]
    fn missing_coverage_is_distinct_from_malformed_selected_metadata() {
        assert!(parse("<root/>", SurfaceViewing::Nodal(8))
            .unwrap()
            .iter()
            .all(Option::is_none));
        let valid = entry(8, 8, "1");
        let invalid = [
            valid.repeat(2),
            entry(13, 8, "1"),
            entry(8, 0, "1"),
            entry(8, 8, "91"),
            entry(8, 8, "inf"),
            valid.replace("30</COL_STEP>", "0</COL_STEP>"),
            valid.replace("3 nan</VALUES>", "3</VALUES>"),
            valid.replace("unit=\"m\"", "unit=\"deg\""),
            valid.replace("detectorId=\"8\"", ""),
            valid.replace("bandId=\"8\"", ""),
        ];
        for entry in invalid {
            let xml = format!("<root>{entry}</root>");
            assert!(matches!(
                parse(&xml, SurfaceViewing::Nodal(8)),
                Err(Error::InvalidArgument(_))
            ));
            assert!(parse(&xml, SurfaceViewing::Mean)
                .unwrap()
                .iter()
                .all(Option::is_none));
        }
        assert!(parse(
            &format!("<root>{}</root>", entry(8, 7, "broken")),
            SurfaceViewing::Nodal(8)
        )
        .unwrap()
        .iter()
        .all(Option::is_none));
    }
    #[test]
    fn explicit_strategy_identity_is_required() {
        assert_eq!(
            SurfaceViewing::from_ids(0, 0).unwrap(),
            SurfaceViewing::Mean
        );
        for detector in 1..=12 {
            assert_eq!(
                SurfaceViewing::from_ids(1, detector).unwrap(),
                SurfaceViewing::Nodal(detector)
            );
        }
        for (mode, detector) in [(0, 1), (1, 0), (1, 13), (2, 8)] {
            assert!(matches!(
                SurfaceViewing::from_ids(mode, detector),
                Err(Error::InvalidArgument(_))
            ));
        }
    }
}

impl SurfaceAngleMetadata {
    /// Read the selected L1C tile's native solar grid and mean viewing angles.
    /// Missing/malformed geometry is an error; NaN angle nodes remain invalid.
    pub fn from_product(product: &Sentinel2Product) -> Result<Self> {
        Self::from_product_with_viewing(product, SurfaceViewing::Mean)
    }

    /// Read solar/mean metadata and only the explicitly selected detector's grids.
    /// Missing band grids give no coverage; malformed selected grids are invalid.
    /// Mean mode ignores all detector grids. Components retain independent steps.
    pub fn from_product_with_viewing(
        product: &Sentinel2Product,
        strategy: SurfaceViewing,
    ) -> Result<Self> {
        if let SurfaceViewing::Nodal(id) = strategy {
            SurfaceViewing::from_ids(1, id)?;
        }
        if product.level() != Sentinel2Level::L1C {
            return Err(invalid("requires matching L1C metadata"));
        }
        let epsg = product.epsg().ok_or_else(|| invalid("missing tile CRS"))?;
        if !(32601..=32660).contains(&epsg) && !(32701..=32760).contains(&epsg) {
            return Err(Error::Unsupported(
                "surface geometry requires WGS84 UTM tile CRS".into(),
            ));
        }
        let tile_path = Path::new("GRANULE")
            .join(product.granule())
            .join("MTD_TL.xml");
        let xml = read_contained_xml(product.root(), &tile_path)?
            .ok_or_else(|| invalid("missing tile XML"))?;
        let doc = parse_document(&xml)?;
        let solar = unique(&doc, "Sun_Angles_Grid")?;
        let (width, height, spacing, zenith) = angle_grid(child(solar, "Zenith")?, 90.0)?;
        let (aw, ah, aspace, azimuth) = angle_grid(child(solar, "Azimuth")?, 360.0)?;
        if (width, height, spacing) != (aw, ah, aspace) {
            return Err(invalid("inconsistent solar grids"));
        }
        let mut origins = doc.descendants().filter(|n| n.has_tag_name("Geoposition"));
        let first = origins
            .next()
            .ok_or_else(|| invalid("missing tile origin"))?;
        let origin = [number(child(first, "ULX")?)?, number(child(first, "ULY")?)?];
        if origin.iter().any(|v| !v.is_finite()) {
            return Err(invalid("nonfinite tile origin"));
        }
        for node in origins {
            if [number(child(node, "ULX")?)?, number(child(node, "ULY")?)?] != origin {
                return Err(invalid("inconsistent tile origins"));
            }
        }
        let mut viewing = [None; 13];
        for node in doc
            .descendants()
            .filter(|n| n.has_tag_name("Mean_Viewing_Incidence_Angle"))
        {
            let band = node
                .attribute("bandId")
                .and_then(|s| s.parse::<usize>().ok())
                .filter(|&b| b < 13)
                .ok_or_else(|| invalid("invalid viewing bandId"))?;
            let z = number(child(node, "ZENITH_ANGLE")?)?;
            let a = number(child(node, "AZIMUTH_ANGLE")?)?;
            if viewing[band].is_some() || !(0.0..=90.0).contains(&z) || !(0.0..=360.0).contains(&a)
            {
                return Err(invalid("duplicate or invalid mean viewing angle"));
            }
            viewing[band] = Some(MeanViewingAngle {
                zenith: z,
                azimuth: a,
            });
        }
        if viewing.iter().any(Option::is_none) {
            return Err(invalid("missing per-band mean viewing angle"));
        }
        let nodal_viewing = detector_viewing(&doc, origin, strategy)?;
        let xml = read_contained_xml(product.root(), Path::new("MTD_MSIL1C.xml"))?
            .ok_or_else(|| invalid("missing product XML"))?;
        let doc = parse_document(&xml)?;
        let u = number(unique(&doc, "U")?)?;
        if !u.is_finite() || u <= 0.0 {
            return Err(invalid("invalid Earth–Sun correction U"));
        }
        Ok(Self {
            epsg,
            solar: SolarAngleGrid {
                width,
                height,
                registration: [origin[0], origin[1], spacing[0], spacing[1]],
                zenith,
                azimuth,
            },
            viewing,
            viewing_strategy: strategy,
            nodal_viewing,
            solar_irradiance_factor: u,
            resources: vec![
                product.root().join("MTD_MSIL1C.xml"),
                product.root().join(tile_path),
            ],
        })
    }
}

#[derive(Clone, Copy, Debug)]
pub struct SurfaceGeometryGrid {
    pub epsg: u32,
    pub width: usize,
    pub height: usize,
    /// Destination pixel-corner affine in metres, GDAL order.
    pub transform: [f64; 6],
}

/// Reusable spatial solar and EGM96 terrain preparation for one selected tile.
/// Preparation reads declared resources; execution uses caller-owned CUDA fields.
#[derive(Clone, Debug)]
pub struct SurfaceGeometryPlan {
    pub(crate) angles: std::sync::Arc<SurfaceAngleMetadata>,
    pub(crate) dem: std::sync::Arc<super::geometry_terrain::SurfaceDem>,
    pub(crate) grid: SurfaceGeometryGrid,
    pub(crate) interpolation: super::geometry_terrain::SurfaceDemInterpolation,
    mean_solar: Option<[f64; 2]>,
}
impl SurfaceGeometryGrid {
    pub(crate) fn validate(&self) -> Result<()> {
        let t = self.transform;
        if self.width == 0
            || self.height == 0
            || self.width.checked_mul(self.height).is_none()
            || t.iter().any(|v| !v.is_finite())
            || t[1] <= 0.0
            || t[5] != -t[1]
            || t[2] != 0.0
            || t[4] != 0.0
            || (!(32601..=32660).contains(&self.epsg) && !(32701..=32760).contains(&self.epsg))
        {
            return Err(invalid(
                "destination needs a nonempty north-up square-pixel WGS84 UTM grid",
            ));
        }
        Ok(())
    }
}
impl SurfaceGeometryPlan {
    pub fn new(
        angles: SurfaceAngleMetadata,
        grid: SurfaceGeometryGrid,
        dem: super::geometry_terrain::SurfaceDem,
        interpolation: super::geometry_terrain::SurfaceDemInterpolation,
    ) -> Result<Self> {
        let solar = &angles.solar;
        let nodes = solar.width.checked_mul(solar.height);
        if solar.width < 2
            || solar.height < 2
            || nodes != Some(solar.zenith.len())
            || nodes != Some(solar.azimuth.len())
            || solar.registration.iter().any(|v| !v.is_finite())
            || solar.registration[2] <= 0.0
            || solar.registration[3] <= 0.0
            || solar
                .zenith
                .iter()
                .any(|&v| v.is_infinite() || (v.is_finite() && !(0.0..=90.0).contains(&v)))
            || solar
                .azimuth
                .iter()
                .any(|&v| v.is_infinite() || (v.is_finite() && !(0.0..=360.0).contains(&v)))
            || angles.viewing.iter().any(|v| {
                v.is_none_or(|v| {
                    !(0.0..=90.0).contains(&v.zenith) || !(0.0..=360.0).contains(&v.azimuth)
                })
            })
            || !angles.solar_irradiance_factor.is_finite()
            || angles.solar_irradiance_factor <= 0.0
            || (!(32601..=32660).contains(&angles.epsg) && !(32701..=32760).contains(&angles.epsg))
        {
            return Err(invalid("invalid solar metadata descriptors"));
        }
        grid.validate()?;
        for pair in angles.nodal_viewing.iter().flatten() {
            for (component, maximum) in [(&pair.zenith, 90.0), (&pair.azimuth, 360.0)] {
                let count = component
                    .width
                    .checked_mul(component.height)
                    .filter(|&n| n <= isize::MAX as usize / 4)
                    .ok_or_else(|| Error::ResourceLimit("viewing extent overflow".into()))?;
                if component.width < 2
                    || component.height < 2
                    || count != component.values.len()
                    || component.registration.iter().any(|v| !v.is_finite())
                    || component.registration[2] <= 0.0
                    || component.registration[3] <= 0.0
                    || component.values.iter().any(|&v| {
                        v.is_infinite() || (v.is_finite() && !(0.0..=maximum).contains(&v))
                    })
                {
                    return Err(invalid("invalid viewing grid descriptor"));
                }
            }
        }
        if let SurfaceViewing::Nodal(id) = angles.viewing_strategy {
            SurfaceViewing::from_ids(1, id)?;
        }
        if angles.viewing_strategy == SurfaceViewing::Mean
            && angles.nodal_viewing.iter().any(Option::is_some)
        {
            return Err(invalid("mean strategy cannot contain nodal descriptors"));
        }
        Ok(Self {
            angles: std::sync::Arc::new(angles),
            dem: std::sync::Arc::new(dem),
            grid,
            interpolation,
            mean_solar: None,
        })
    }
    /// Explicit comparison control: replace finite/NaN solar nodes with constant
    /// degree-valued angles. Structural metadata and native registration remain
    /// required; convergence still varies spatially. Never used as a fallback.
    pub fn with_mean_solar(mut self, zenith: f64, azimuth: f64) -> Result<Self> {
        if !(0.0..=90.0).contains(&zenith) || !(0.0..=360.0).contains(&azimuth) {
            return Err(invalid("mean solar angles outside supported degree ranges"));
        }
        let angles = std::sync::Arc::make_mut(&mut self.angles);
        angles.solar.zenith.fill(zenith as f32);
        angles.solar.azimuth.fill(azimuth as f32);
        self.mean_solar = Some([zenith, azimuth]);
        Ok(self)
    }
    pub fn mean_solar_angles(&self) -> Option<[f64; 2]> {
        self.mean_solar
    }
    pub fn grid(&self) -> SurfaceGeometryGrid {
        self.grid
    }
    pub fn angles(&self) -> &SurfaceAngleMetadata {
        &self.angles
    }
    pub fn dem(&self) -> &super::geometry_terrain::SurfaceDem {
        &self.dem
    }
    pub fn interpolation(&self) -> super::geometry_terrain::SurfaceDemInterpolation {
        self.interpolation
    }
    pub fn resources(&self) -> impl Iterator<Item = &PathBuf> {
        self.angles
            .resources
            .iter()
            .chain(self.dem.resources.iter())
    }
    /// Total uploaded resource bytes; checked before preparation or info reporting.
    pub fn staging_bytes(&self) -> Result<usize> {
        let mut bytes = self
            .dem
            .staging_bytes()
            .checked_add(
                self.angles
                    .solar
                    .zenith
                    .len()
                    .checked_mul(8)
                    .ok_or_else(|| Error::ResourceLimit("solar staging overflow".into()))?,
            )
            .ok_or_else(|| Error::ResourceLimit("geometry staging overflow".into()))?;
        for grid in self
            .angles
            .nodal_viewing
            .iter()
            .flatten()
            .flat_map(|v| [&v.zenith, &v.azimuth])
        {
            bytes = bytes
                .checked_add(
                    grid.values
                        .len()
                        .checked_mul(4)
                        .ok_or_else(|| Error::ResourceLimit("viewing staging overflow".into()))?,
                )
                .ok_or_else(|| Error::ResourceLimit("geometry staging overflow".into()))?;
        }
        Ok(bytes)
    }
    /// Scratch for registered illumination: two FP64 coordinate planes and one
    /// byte projection-status plane, rounded to eight bytes. Extents are nonzero.
    pub fn illumination_workspace_bytes(width: usize, height: usize) -> Result<usize> {
        Self::scratch_bytes(width, height, 17)
    }
    /// Scratch for seven FP64 coordinate planes and three byte status planes,
    /// rounded to eight bytes. Nonempty sample extents are required.
    pub fn workspace_bytes(width: usize, height: usize) -> Result<usize> {
        Self::scratch_bytes(width, height, 59)
    }
    fn scratch_bytes(width: usize, height: usize, bytes_per_pixel: usize) -> Result<usize> {
        if width == 0 || height == 0 {
            return Err(Error::InvalidArgument(
                "surface geometry needs a nonempty grid".into(),
            ));
        }
        width
            .checked_mul(height)
            .and_then(|n| n.checked_mul(bytes_per_pixel))
            .and_then(|n| n.checked_add(7))
            .map(|n| n & !7)
            .filter(|&n| n <= isize::MAX as usize)
            .ok_or_else(|| {
                Error::ResourceLimit("surface geometry workspace extent overflow".into())
            })
    }
}
