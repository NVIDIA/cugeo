// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A bounded interpretation of PROJ geodetic TIFF grids.
//!
//! The supported subset is the encoding of the selected vertical grids:
//! geographic degree registration, one directory, float32 samples, and a
//! vertical offset grid type. Anything else is rejected with its reason.

use super::tiff::*;
use crate::proj::crs::preparation::{heap_fields, Preparation};
use crate::{Error, Result};
use serde::Serialize;

const MODEL_GEOGRAPHIC: u16 = 2;
const RASTER_PIXEL_IS_AREA: u16 = 1;
const RASTER_PIXEL_IS_POINT: u16 = 2;
const ANGULAR_DEGREE: u16 = 9102;
const SAMPLE_FORMAT_IEEE_FLOAT: u16 = 3;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum GridKind {
    VerticalOffsetGeographicToVertical,
    VerticalOffsetVerticalToVertical,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Registration {
    PixelIsPoint,
    PixelIsArea,
}

/// Nodes on a regular geographic lattice. Node `(column, row)` lies at
/// `west + column * step_east`, `north - row * step_south` degrees.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Subgrid {
    pub west_degrees: f64,
    pub north_degrees: f64,
    pub step_east_degrees: f64,
    pub step_south_degrees: f64,
    pub columns: u32,
    pub rows: u32,
    pub registration: Registration,
    pub nodata: Option<f32>,
    #[serde(skip)]
    pub samples: Vec<f32>,
}

/// A decoded grid with float32 samples kept at file precision.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct GeodeticGrid {
    pub sha256: String,
    /// The declared grid type. PROJ reads a grid without one as the type
    /// that its operation requires.
    pub kind: Option<GridKind>,
    pub unit: String,
    pub description: Option<String>,
    pub geographic_crs: Option<u16>,
    pub sample_type: &'static str,
    pub subgrids: Vec<Subgrid>,
}

heap_fields!(Subgrid => samples);
heap_fields!(GeodeticGrid => sha256, unit, description, subgrids);

impl GeodeticGrid {
    pub fn sample_bytes(&self) -> usize {
        self.subgrids
            .iter()
            .map(|subgrid| subgrid.samples.len() * std::mem::size_of::<f32>())
            .sum()
    }
}

struct Metadata {
    kind: Option<String>,
    unit: Option<String>,
    description: Option<String>,
    offset: Option<String>,
    scale: Option<String>,
    unsupported: Vec<String>,
}

heap_fields!(Metadata => kind, unit, description, offset, scale, unsupported);

fn unescape(value: &str, budget: &Preparation) -> Result<String> {
    budget.scoped(|| {
        let mut decoded = budget.string(value)?;
        for (from, to) in [
            ("&lt;", "<"),
            ("&gt;", ">"),
            ("&quot;", "\""),
            ("&apos;", "'"),
            ("&amp;", "&"),
        ] {
            let next = budget.replaced(&decoded, from, to)?;
            budget.replace(&mut decoded, next)?;
        }
        Ok(decoded)
    })
}

fn attribute(tag: &str, name: &str, budget: &Preparation) -> Result<Option<String>> {
    let prefix = budget.format(format_args!("{name}=\""))?;
    let Some(start) = tag.find(&prefix).map(|start| start + name.len() + 2) else {
        budget.discard(prefix)?;
        return Ok(None);
    };
    budget.discard(prefix)?;
    let Some(end) = tag[start..].find('"').map(|end| start + end) else {
        return Ok(None);
    };
    unescape(&tag[start..end], budget).map(Some)
}

/// Read the `Item` elements of GDAL's metadata XML.
fn gdal_metadata(xml: &str, budget: &Preparation) -> Result<Metadata> {
    budget.scoped(|| {
        let mut metadata = Metadata {
            kind: None,
            unit: None,
            description: None,
            offset: None,
            scale: None,
            unsupported: Vec::new(),
        };
        for item in xml.split("<Item").skip(1) {
            let Some(tag_end) = item.find('>') else {
                continue;
            };
            let tag = &item[..tag_end];
            let Some(value_end) = item.find("</Item>") else {
                continue;
            };
            metadata = budget.consuming(metadata, |mut metadata| {
                let value = unescape(item[tag_end + 1..value_end].trim(), budget)?;
                let name = attribute(tag, "name", budget)?.unwrap_or_default();
                let role = attribute(tag, "role", budget)?;
                let sample = attribute(tag, "sample", budget)?;
                match (name.as_str(), role.as_deref(), sample.as_deref()) {
                    ("TYPE", None, None) => budget.replace(&mut metadata.kind, Some(value))?,
                    (_, Some("unittype"), Some("0")) => {
                        budget.replace(&mut metadata.unit, Some(value))?
                    }
                    (_, Some("description"), Some("0")) => {
                        budget.replace(&mut metadata.description, Some(value))?
                    }
                    (_, Some("offset"), Some("0")) => {
                        budget.replace(&mut metadata.offset, Some(value))?
                    }
                    (_, Some("scale"), Some("0")) => {
                        budget.replace(&mut metadata.scale, Some(value))?
                    }
                    ("grid_name" | "parent_grid_name" | "interpolation_method", _, _) => {
                        budget.push(&mut metadata.unsupported, name)?
                    }
                    _ => {}
                }
                Ok(metadata)
            })?;
        }
        Ok(metadata)
    })
}

fn unsupported(name: &str, reason: impl std::fmt::Display, budget: &Preparation) -> Error {
    budget.error(Error::Unsupported, format_args!("grid {name}: {reason}"))
}

/// Interpret and decode a grid file that has already been read and hashed.
pub(super) fn decode(
    bytes: &[u8],
    name: &str,
    sha256: String,
    budget: &Preparation,
) -> Result<GeodeticGrid> {
    budget.consuming(sha256, |sha256| {
        let mut file = TiffFile::open(bytes, name, budget)?;
        let directories = file.directory_count()?;
        if directories != 1 {
            return Err(unsupported(
                name,
                format_args!(
                    "{directories} TIFF directories; subgrids and overviews are not supported"
                ),
                budget,
            ));
        }
        file.set_directory(0)?;
        if file.u32_field(SUBFILE_TYPE)?.unwrap_or(0) != 0 {
            return Err(unsupported(
                name,
                "the only directory is not a full-resolution image",
                budget,
            ));
        }
        let columns = file.u32_field(IMAGE_WIDTH)?.unwrap_or(0);
        let rows = file.u32_field(IMAGE_LENGTH)?.unwrap_or(0);
        if columns < 2 || rows < 2 {
            return Err(unsupported(
                name,
                "a grid needs at least two columns and two rows",
                budget,
            ));
        }
        let bands = file.u16_field(SAMPLES_PER_PIXEL)?.unwrap_or(0);
        if bands != 1 {
            return Err(unsupported(
                name,
                format_args!("{bands} bands; a vertical offset grid has one"),
                budget,
            ));
        }
        let bits = file.u16_field(BITS_PER_SAMPLE)?.unwrap_or(0);
        let format = file.u16_field(SAMPLE_FORMAT)?.unwrap_or(0);
        if bits != 32 || format != SAMPLE_FORMAT_IEEE_FLOAT {
            return Err(unsupported(
                name,
                format_args!("{bits}-bit samples of format {format}; only float32 is supported"),
                budget,
            ));
        }

        let xml = file.ascii(GDAL_METADATA)?.unwrap_or_default();
        let metadata = gdal_metadata(&xml, budget)?;
        budget.discard(xml)?;
        if let Some(item) = metadata.unsupported.first() {
            return Err(unsupported(
                name,
                format_args!("metadata item {item} is not supported"),
                budget,
            ));
        }
        let kind = match metadata.kind.as_deref() {
            Some("VERTICAL_OFFSET_GEOGRAPHIC_TO_VERTICAL") => {
                Some(GridKind::VerticalOffsetGeographicToVertical)
            }
            Some("VERTICAL_OFFSET_VERTICAL_TO_VERTICAL") => {
                Some(GridKind::VerticalOffsetVerticalToVertical)
            }
            Some(other) => {
                return Err(unsupported(
                    name,
                    format_args!("grid type {other} is not supported"),
                    budget,
                ))
            }
            None => None,
        };
        let unit = match metadata.unit {
            Some(unit) => unit,
            None => budget.string("metre")?,
        };
        if unit != "metre" {
            return Err(unsupported(
                name,
                format_args!("sample unit {unit} is not metre"),
                budget,
            ));
        }
        for (role, value, identity) in [
            ("offset", &metadata.offset, 0.0),
            ("scale", &metadata.scale, 1.0),
        ] {
            if let Some(value) = value {
                if value.parse::<f64>().ok() != Some(identity) {
                    return Err(unsupported(
                        name,
                        format_args!("band {role} {value} is not supported"),
                        budget,
                    ));
                }
            }
        }

        if file.doubles(MODEL_TRANSFORMATION)?.is_some() {
            return Err(unsupported(
                name,
                "a model transformation matrix is not supported",
                budget,
            ));
        }
        let scale = file
            .doubles(MODEL_PIXEL_SCALE)?
            .filter(|values| values.len() == 3)
            .ok_or_else(|| unsupported(name, "missing or malformed pixel scale", budget))?;
        let tie = file
            .doubles(MODEL_TIEPOINT)?
            .filter(|values| values.len() == 6)
            .ok_or_else(|| unsupported(name, "missing or multiple tie points", budget))?;
        if tie[0] != 0.0 || tie[1] != 0.0 {
            return Err(unsupported(
                name,
                "the tie point is not at pixel (0, 0)",
                budget,
            ));
        }
        let (step_east, step_south) = (scale[0], scale[1]);
        let valid = [step_east, step_south]
            .iter()
            .all(|step| step.is_finite() && *step > 0.0)
            && tie[3].is_finite()
            && tie[4].is_finite();
        if !valid {
            return Err(unsupported(name, "invalid georeferencing", budget));
        }

        let keys = file
            .shorts(GEO_KEY_DIRECTORY)?
            .ok_or_else(|| unsupported(name, "missing GeoTIFF keys", budget))?;
        let mut model = None;
        // PROJ reads a grid without a raster type as pixel-is-point, unlike the
        // GeoTIFF default.
        let mut raster = RASTER_PIXEL_IS_POINT;
        let mut angular = ANGULAR_DEGREE;
        let mut geographic_crs = None;
        for entry in keys.get(4..).unwrap_or_default().chunks_exact(4) {
            let (key, location, value) = (entry[0], entry[1], entry[3]);
            if location != 0 {
                continue;
            }
            match key {
                1024 => model = Some(value),
                1025 => raster = value,
                2048 => geographic_crs = Some(value),
                2054 => angular = value,
                _ => {}
            }
        }
        if model != Some(MODEL_GEOGRAPHIC) {
            return Err(unsupported(
                name,
                "the grid is not georeferenced to a geographic CRS",
                budget,
            ));
        }
        if angular != ANGULAR_DEGREE {
            return Err(unsupported(
                name,
                format_args!("angular unit {angular} is not degree"),
                budget,
            ));
        }
        let registration = match raster {
            RASTER_PIXEL_IS_POINT => Registration::PixelIsPoint,
            RASTER_PIXEL_IS_AREA => Registration::PixelIsArea,
            other => {
                return Err(unsupported(
                    name,
                    format_args!("raster type {other} is not supported"),
                    budget,
                ))
            }
        };
        let (west, north) = match registration {
            Registration::PixelIsPoint => (tie[3], tie[4]),
            Registration::PixelIsArea => (tie[3] + step_east / 2.0, tie[4] - step_south / 2.0),
        };
        let radians = |degrees: f64| degrees * (std::f64::consts::PI / 180.0);
        let east = west + step_east * f64::from(columns - 1);
        let south = north - step_south * f64::from(rows - 1);
        let consistent = [west, east]
            .iter()
            .all(|longitude| radians(*longitude).abs() <= 4.0 * std::f64::consts::PI)
            && [north, south]
                .iter()
                .all(|latitude| radians(*latitude).abs() <= std::f64::consts::PI + 1e-5)
            && radians(step_east) > 1e-10
            && radians(step_south) > 1e-10;
        if !consistent {
            return Err(unsupported(name, "inconsistent georeferencing", budget));
        }
        let nodata = match file.ascii(GDAL_NODATA)? {
            None => None,
            Some(text) => Some(text.trim().parse::<f32>().map_err(|_| {
                unsupported(
                    name,
                    format_args!("nodata value {text} is not a number"),
                    budget,
                )
            })?),
        };
        let mut decoded = file.float32_bands(columns, rows, bands)?;
        let samples = decoded.pop().expect("one band");
        budget.discard(decoded)?;
        file.check()?;
        Ok(GeodeticGrid {
            sha256,
            kind,
            unit,
            description: metadata.description,
            geographic_crs,
            sample_type: "float32",
            subgrids: budget.collect([Subgrid {
                west_degrees: west,
                north_degrees: north,
                step_east_degrees: step_east,
                step_south_degrees: step_south,
                columns,
                rows,
                registration,
                nodata,
                samples,
            }])?,
        })
    })
}
