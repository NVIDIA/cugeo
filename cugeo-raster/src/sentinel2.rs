// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{ErrorKind, Read};
use std::os::unix::fs::MetadataExt;
use std::path::{Component, Path, PathBuf};

use roxmltree::{Document, Node, ParsingOptions};

use crate::io::catalog::GuardedCatalog;
use crate::io::Georeference;
use crate::tiff::writer_session::{writer_format, writer_vec, GuardedString, WriterVec};
use crate::{DataType, Error, Jpeg2000Source, PixelInterpretation, Result};

mod assets;
mod subdatasets;
pub use assets::{Sentinel2AssetDescriptor, Sentinel2AssetKind, Sentinel2AssetView};
pub use subdatasets::{Sentinel2Subdataset, Sentinel2SubdatasetId, Sentinel2SubdatasetSelector};

const MAX_XML_BYTES: u64 = 16 << 20;
const MAX_XML_NODES: u32 = 2_000_000;
pub(crate) const BAND_NAMES: [&str; 13] = [
    "B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B10", "B11", "B12",
];
const RESOLUTIONS: [u32; 3] = [10, 20, 60];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Sentinel2Level {
    L1C = 1,
    L2A = 2,
    L1B = 3,
}

impl Sentinel2Level {
    pub const fn name(self) -> &'static str {
        match self {
            Self::L1C => "L1C",
            Self::L2A => "L2A",
            Self::L1B => "L1B",
        }
    }

    const fn metadata_file(self) -> &'static str {
        match self {
            Self::L1C => "MTD_MSIL1C.xml",
            Self::L2A => "MTD_MSIL2A.xml",
            Self::L1B => unreachable!(),
        }
    }

    const fn short(self) -> &'static str {
        match self {
            Self::L1C => "1C",
            Self::L2A => "2A",
            Self::L1B => "1B",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Sentinel2Grid {
    pub resolution_metres: u32,
    pub width: usize,
    pub height: usize,
    /// Pixel-corner affine in GDAL order, when supplied by the catalog.
    pub transform: Option<[f64; 6]>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sentinel2BandDescriptor {
    pub name: &'static str,
    pub band_id: u32,
    pub resolution_metres: u32,
    pub relative_path: PathBuf,
    pub present: bool,
}

/// Source offset in DN units; absence and the schema literal establish no conversion.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Sentinel2SourceOffset {
    Numeric(f64),
    NotApplicable,
    Absent,
}

/// Finite coefficients for ordinary samples: reflectance = DN * scale + offset.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sentinel2Conversion {
    pub scale: f64,
    pub offset: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Sentinel2BandMetadata {
    pub name: &'static str,
    /// PSD physical-band index, when the component is spectral.
    pub band_id: Option<u32>,
    pub resolution_metres: u32,
    /// Map CRS; absence does not imply an ungeoreferenced identity grid.
    pub epsg: Option<u32>,
    pub width: usize,
    pub height: usize,
    /// Pixel-corner affine in GDAL order, independent of CRS availability.
    pub transform: Option<[f64; 6]>,
    /// Finite positive source DN divisor, when supplied by the product.
    pub quantification: Option<f64>,
    pub source_offset: Sentinel2SourceOffset,
    pub conversion: Option<Sentinel2Conversion>,
    pub nodata: Option<f64>,
    pub saturated: Option<f64>,
    pub pixel_interpretation: PixelInterpretation,
}

pub struct Sentinel2BandView {
    source: Jpeg2000Source,
    metadata: Sentinel2BandMetadata,
}

impl Sentinel2BandView {
    pub fn source(&self) -> &Jpeg2000Source {
        &self.source
    }

    pub fn metadata(&self) -> &Sentinel2BandMetadata {
        &self.metadata
    }

    pub fn into_parts(self) -> (Jpeg2000Source, Sentinel2BandMetadata) {
        (self.source, self.metadata)
    }
}

struct CompositeSelection {
    sources: WriterVec<Sentinel2BandView>,
    channels: WriterVec<usize>,
}

/// Retained raw sources on one projected SAFE grid.
pub struct Sentinel2Reader(ReaderSelection);

enum ReaderSelection {
    Composite(CompositeSelection),
    Tci(Box<TciSelection>),
}

struct TciSelection {
    #[cfg_attr(not(feature = "nvjpeg2k"), allow(dead_code))]
    source: Sentinel2AssetView,
    bands: [Sentinel2BandMetadata; 3],
    indexes: WriterVec<u32>,
}

impl Sentinel2Reader {
    /// Band metadata in requested order, including repeated bands.
    pub fn bands(&self) -> impl ExactSizeIterator<Item = &Sentinel2BandMetadata> {
        let count = match &self.0 {
            ReaderSelection::Composite(selection) => selection.channels.len(),
            ReaderSelection::Tci(selection) => selection.indexes.len(),
        };
        (0..count).map(|position| match &self.0 {
            ReaderSelection::Composite(selection) => {
                selection.sources[selection.channels[position]].metadata()
            }
            ReaderSelection::Tci(selection) => {
                &selection.bands[selection.indexes[position] as usize - 1]
            }
        })
    }

    /// Read uniform windows to device storage synchronously.
    /// Batch padding is permitted. A missing session uses the context default.
    ///
    /// # Safety
    /// Keep the destination, context and stream live until return. Supply
    /// writable device storage disjoint from all other work on the destination.
    #[cfg(feature = "nvjpeg2k")]
    pub unsafe fn read_many(
        &self,
        windows: &[crate::Window],
        output: crate::cuda::Jpeg2000BatchOutputSpec,
        options: crate::cuda::Jpeg2000BatchOptions,
        session: Option<&crate::cuda::Jpeg2000Pool>,
    ) -> Result<crate::cuda::Jpeg2000BatchReceipt> {
        use crate::jpeg2000_batch::{BatchSelection, BatchSubmission};
        use crate::jpeg2000_pool::Pool;

        let selection = match &self.0 {
            ReaderSelection::Composite(selection) => selection,
            ReaderSelection::Tci(selection) => {
                if output.dtype != crate::NativeSampleType::U8
                    || (output.bands > 1 && output.layout != crate::cuda::Jpeg2000BatchLayout::Bsq)
                {
                    return Err(Error::Unsupported(
                        "SAFE TCI batches require packed UInt8 NCHW storage".into(),
                    ));
                }
                let pool = Pool::resolve(session, options.context)?;
                return pool.read_many(
                    selection.source.source(),
                    windows,
                    output,
                    options,
                    Some(&selection.indexes),
                );
            }
        };
        if output.dtype != crate::NativeSampleType::U16
            || (output.bands > 1 && output.layout != crate::cuda::Jpeg2000BatchLayout::Bsq)
        {
            return Err(Error::Unsupported(
                "SAFE batches require packed UInt16 NCHW storage".into(),
            ));
        }
        for source in selection.sources.iter() {
            source.source.require_process()?;
        }
        let sources: Vec<_> = selection
            .sources
            .iter()
            .map(Sentinel2BandView::source)
            .collect();
        let pool = Pool::resolve(session, options.context)?;
        let options = pool.config()?.inherit(options)?;
        loop {
            match pool.submit_bindings(
                &sources,
                BatchSelection::Composite(&selection.channels),
                windows,
                output,
                options,
            )? {
                BatchSubmission::Submitted(mut pending) => return pending.complete(),
                BatchSubmission::Busy(availability) => availability.wait()?,
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct Sentinel2Product {
    root: PathBuf,
    level: Sentinel2Level,
    baseline: String,
    baseline_version: (u32, u32),
    granule: String,
    epsg: Option<u32>,
    grids: Vec<Sentinel2Grid>,
    quantification: Option<f64>,
    add_offsets: [Sentinel2SourceOffset; 13],
    nodata: Option<f64>,
    saturated: Option<f64>,
    bands: Vec<Sentinel2BandDescriptor>,
    assets: Vec<Sentinel2AssetDescriptor>,
    asset_semantics: assets::AssetSemantics,
    source_metadata: BTreeMap<String, String>,
    group_baseline_tag: Option<String>,
    band_source_tags: [BTreeMap<String, String>; 13],
    pixel_interpretation: PixelInterpretation,
}

impl Sentinel2Product {
    /// Open a standalone PSD15 L1B granule or single-granule L1C/L2A product,
    /// from its directory or original metadata XML. Assets remain raw DN.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let (root, level, metadata) = locate(path.as_ref())?;
        let product_xml = read_contained_xml(&root, &metadata)?
            .ok_or_else(|| missing(&metadata.display().to_string()))?;
        if level == Sentinel2Level::L1B {
            return parse_l1b(root, &metadata, &product_xml);
        }
        let product = parse_product(&product_xml, level)?;
        let tile_path = Path::new("GRANULE")
            .join(&product.granule)
            .join("MTD_TL.xml");
        let tile_xml = read_contained_xml(&root, &tile_path)?
            .ok_or_else(|| missing(&tile_path.display().to_string()))?;
        let (epsg, grids, masks) = parse_tile(&tile_xml, level, &product.granule)?;
        let mut bands = Vec::with_capacity(product.images.len());
        for (name, resolution_metres, relative_path) in product.images {
            if !grids
                .iter()
                .any(|grid| grid.resolution_metres == resolution_metres)
            {
                return Err(Error::InvalidArgument(format!(
                    "Sentinel-2 tile metadata has no {resolution_metres} m grid for {name}"
                )));
            }
            let present = resolve_contained(&root, &relative_path)?.is_some();
            bands.push(Sentinel2BandDescriptor {
                name,
                band_id: band_id(name),
                resolution_metres,
                relative_path,
                present,
            });
        }
        bands.sort_by_key(|band| (band.band_id, band.resolution_metres));
        let mut references = product.assets;
        references.extend(masks);
        let assets = assets::catalog(&root, &grids, references)?;
        Ok(Self {
            root,
            level,
            baseline: product.baseline.clone(),
            baseline_version: product.baseline_version,
            granule: product.granule.clone(),
            epsg: Some(epsg),
            grids,
            quantification: Some(product.quantification),
            add_offsets: product.add_offsets,
            nodata: product.nodata,
            saturated: product.saturated,
            bands,
            assets,
            asset_semantics: product.asset_semantics,
            source_metadata: product.source_metadata,
            group_baseline_tag: product.group_baseline_tag,
            band_source_tags: product.band_source_tags,
            pixel_interpretation: PixelInterpretation::Area,
        })
    }

    /// Canonical catalog directory used for metadata and asset containment.
    /// A named metadata-XML symlink retains its containing directory.
    pub fn root(&self) -> &Path {
        &self.root
    }

    pub const fn level(&self) -> Sentinel2Level {
        self.level
    }

    pub fn processing_baseline(&self) -> &str {
        &self.baseline
    }

    pub const fn processing_baseline_version(&self) -> (u32, u32) {
        self.baseline_version
    }

    pub fn granule(&self) -> &str {
        &self.granule
    }

    /// Copied source text by field key; angle keys include their group prefix.
    /// Footprint and angles are descriptive metadata, not raster CRS, affine geometry or public GCPs.
    pub fn source_metadata(&self) -> &BTreeMap<String, String> {
        &self.source_metadata
    }

    /// Source text from the product semantic owner; no JP2 or PAM discovery.
    pub fn metadata(&self) -> Result<crate::io::MetadataCatalog> {
        self.metadata_catalog()?.into_unscoped()
    }

    pub(crate) fn metadata_catalog(&self) -> Result<GuardedCatalog> {
        let mut catalog = GuardedCatalog::new(0)?;
        for (key, value) in &self.source_metadata {
            self.set_source_tag(&mut catalog, None, key, value)?;
        }
        catalog.set_origins(|_| true, crate::io::MetadataOrigin::SafeProduct);
        catalog.set_discovery(crate::io::MetadataAvailability::Unavailable);
        Ok(catalog)
    }

    fn set_source_tag(
        &self,
        catalog: &mut GuardedCatalog,
        band_index: Option<usize>,
        key: &str,
        value: &str,
    ) -> Result<()> {
        match self.level {
            Sentinel2Level::L1C | Sentinel2Level::L2A => {
                catalog.set_key_value(band_index, "", key, value)
            }
            Sentinel2Level::L1B => catalog.set(band_index, "", key, value),
        }
    }

    /// Catalog map CRS, when supplied by the product.
    pub const fn epsg(&self) -> Option<u32> {
        self.epsg
    }

    pub fn grids(&self) -> &[Sentinel2Grid] {
        &self.grids
    }

    pub fn bands(&self) -> &[Sentinel2BandDescriptor] {
        &self.bands
    }

    pub fn missing_spectral_assets(&self) -> impl Iterator<Item = &Sentinel2BandDescriptor> {
        self.bands.iter().filter(|band| !band.present)
    }

    /// Open one referenced spectral band. `resolution_metres` may be omitted
    /// only when the product references that band at exactly one resolution.
    pub fn open_band(
        &self,
        name: &str,
        resolution_metres: Option<u32>,
    ) -> Result<Sentinel2BandView> {
        let selection = self.select_spectral_bands(&[name], resolution_metres, false)?;
        selection
            .sources
            .into_iter()
            .nth(selection.channels[0])
            .ok_or_else(|| Error::Internal("validated Sentinel-2 band disappeared".into()))
    }

    /// Open a host-validated ordered spectral selection on one projected grid.
    /// The reader owns its sources independently of the product catalog.
    pub fn open_bands(
        &self,
        names: &[&str],
        resolution_metres: Option<u32>,
    ) -> Result<Sentinel2Reader> {
        Ok(Sentinel2Reader(ReaderSelection::Composite(
            self.select_spectral_bands(names, resolution_metres, true)?,
        )))
    }

    fn select_spectral_bands(
        &self,
        names: &[&str],
        resolution_metres: Option<u32>,
        require_map_grid: bool,
    ) -> Result<CompositeSelection> {
        if names.is_empty() {
            return Err(Error::InvalidArgument(
                "Sentinel-2 spectral selection is empty".into(),
            ));
        }
        if require_map_grid && self.level == Sentinel2Level::L1B {
            return Err(Error::Unsupported(
                "Sentinel-2 L1B has no common projected grid".into(),
            ));
        }
        let max_distinct = names.len().min(self.bands.len());
        let mut descriptors = writer_vec::<&Sentinel2BandDescriptor>(max_distinct)?;
        let mut channels = writer_vec(names.len())?;
        let mut selected_grid: Option<&Sentinel2Grid> = None;
        for name in names {
            let descriptor = self.band_descriptor(name, resolution_metres)?;
            let grid = self.band_grid(descriptor)?;
            if let Some(expected) = selected_grid {
                if grid != expected {
                    return Err(Error::InvalidArgument(format!(
                        "Sentinel-2 band {name} at {} m does not share the {} m selection grid",
                        grid.resolution_metres, expected.resolution_metres,
                    )));
                }
            } else {
                selected_grid = Some(grid);
            }
            let index = match descriptors
                .iter()
                .position(|known| std::ptr::eq(*known, descriptor))
            {
                Some(index) => index,
                None => {
                    let index = descriptors.len();
                    descriptors.push(descriptor)?;
                    index
                }
            };
            channels.push(index)?;
        }
        let grid = selected_grid.ok_or_else(|| {
            Error::Internal("validated Sentinel-2 selection grid disappeared".into())
        })?;
        let mut sources = writer_vec(descriptors.len())?;
        for descriptor in descriptors {
            sources.push(self.open_selected_band(descriptor, grid)?)?;
        }
        Ok(CompositeSelection { sources, channels })
    }

    fn band_descriptor(
        &self,
        name: &str,
        resolution_metres: Option<u32>,
    ) -> Result<&Sentinel2BandDescriptor> {
        let candidates: Vec<_> = self.bands.iter().filter(|band| band.name == name).collect();
        if candidates.is_empty() {
            let available: Vec<_> = self.bands.iter().map(|band| band.name).collect();
            return Err(Error::InvalidArgument(format!(
                "Sentinel-2 product does not reference band {name:?}; referenced bands: {}",
                dedup(available).join(", ")
            )));
        }
        match resolution_metres {
            Some(resolution) => candidates
                .iter()
                .find(|band| band.resolution_metres == resolution)
                .copied()
                .ok_or_else(|| {
                    Error::InvalidArgument(format!(
                        "Sentinel-2 band {name} is not referenced at {resolution} m; referenced at {}",
                        resolutions(&candidates)
                    ))
                }),
            None if candidates.len() == 1 => Ok(candidates[0]),
            None => Err(Error::InvalidArgument(format!(
                    "Sentinel-2 band {name} is referenced at {}; select a resolution",
                    resolutions(&candidates)
                ))),
        }
    }

    fn band_grid(&self, descriptor: &Sentinel2BandDescriptor) -> Result<&Sentinel2Grid> {
        self.grids
            .iter()
            .find(|grid| grid.resolution_metres == descriptor.resolution_metres)
            .ok_or_else(|| Error::Internal("validated Sentinel-2 grid disappeared".into()))
    }

    fn open_selected_band(
        &self,
        descriptor: &Sentinel2BandDescriptor,
        grid: &Sentinel2Grid,
    ) -> Result<Sentinel2BandView> {
        let name = descriptor.name;
        if !descriptor.present {
            return Err(Error::Io(format!(
                "Sentinel-2 band {name} at {} m is not present at {}",
                descriptor.resolution_metres,
                descriptor.relative_path.display()
            )));
        }
        let source_offset = self.add_offsets[descriptor.band_id as usize];
        let conversion = match (self.quantification, source_offset) {
            (Some(quantification), Sentinel2SourceOffset::Numeric(value)) => {
                let scale = 1.0 / quantification;
                let offset = value / quantification;
                (scale.is_finite() && offset.is_finite())
                    .then_some(Sentinel2Conversion { scale, offset })
            }
            _ => None,
        };
        let mut source = open_referenced_source(&self.root, &descriptor.relative_path)?;
        if self.level == Sentinel2Level::L1B
            && (source.info().precision != 13
                || source.info().dtype != DataType::U16
                || source.info().components != 1)
        {
            return Err(Error::InvalidArgument(
                "Sentinel-2 L1B samples must be unsigned 13-bit DN".into(),
            ));
        }
        validate_band_source(&source, name, grid, self.epsg, self.pixel_interpretation)?;
        let metadata = Sentinel2BandMetadata {
            name: descriptor.name,
            band_id: Some(descriptor.band_id),
            resolution_metres: descriptor.resolution_metres,
            epsg: self.epsg,
            width: grid.width,
            height: grid.height,
            transform: grid.transform,
            quantification: self.quantification,
            source_offset,
            conversion,
            nodata: self.nodata,
            saturated: self.saturated,
            pixel_interpretation: self.pixel_interpretation,
        };
        let mut catalog = GuardedCatalog::copy(source.metadata())?;
        catalog.retain_domains(|domain| {
            !(domain.name.is_empty()
                && (domain.band_index.is_none() || domain.band_index == Some(0)))
        });
        for (key, value) in &self.source_metadata {
            self.set_source_tag(&mut catalog, None, key, value)?;
        }
        catalog.set(None, "", "PRODUCT_LEVEL", self.level.name())?;
        catalog.set(None, "", "PROCESSING_BASELINE", &self.baseline)?;
        catalog.set(Some(0), "", "BANDNAME", metadata.name)?;
        catalog.set(
            Some(0),
            "",
            "RESOLUTION_METRES",
            &GuardedString::from_bytes(writer_format(format_args!(
                "{}",
                metadata.resolution_metres
            ))?)?,
        )?;
        if let Some(value) = metadata.quantification {
            catalog.set(
                Some(0),
                "",
                "QUANTIFICATION_VALUE",
                &safe_metadata_number(value)?,
            )?;
        }
        let offset_name = match self.level {
            Sentinel2Level::L1C => Some("RADIO_ADD_OFFSET"),
            Sentinel2Level::L2A => Some("BOA_ADD_OFFSET"),
            Sentinel2Level::L1B => None,
        };
        if let Some(name) = offset_name {
            match metadata.source_offset {
                Sentinel2SourceOffset::Numeric(value) => {
                    catalog.set(Some(0), "", name, &safe_metadata_number(value)?)?;
                }
                Sentinel2SourceOffset::NotApplicable => {
                    catalog.set(Some(0), "", name, "Not applicable")?;
                }
                Sentinel2SourceOffset::Absent => {}
            }
        }
        if let Some(value) = metadata.nodata {
            catalog.set(
                Some(0),
                "",
                "SPECIAL_VALUE_NODATA",
                &GuardedString::from_bytes(writer_format(format_args!("{value:.0}"))?)?,
            )?;
        }
        if let Some(value) = metadata.saturated {
            catalog.set(
                Some(0),
                "",
                "SPECIAL_VALUE_SATURATED",
                &GuardedString::from_bytes(writer_format(format_args!("{value:.0}"))?)?,
            )?;
        }
        catalog.set_origins(
            |domain| {
                domain.name.is_empty()
                    && (domain.band_index.is_none() || domain.band_index == Some(0))
            },
            crate::io::MetadataOrigin::SafeProduct,
        );
        source.associate_metadata(catalog)?;
        source.associate_mask_nodata(metadata.nodata);
        Ok(Sentinel2BandView { source, metadata })
    }
}

fn safe_metadata_number(value: f64) -> Result<GuardedString> {
    let scientific = GuardedString::from_bytes(writer_format(format_args!("{value:.16e}"))?)?;
    let (mantissa, exponent) = scientific.split_once('e').unwrap();
    let exponent = exponent.parse::<i32>().unwrap();
    if !(-4..17).contains(&exponent) {
        GuardedString::from_bytes(writer_format(format_args!(
            "{}e{exponent:+03}",
            mantissa.trim_end_matches('0').trim_end_matches('.')
        ))?)
    } else {
        let fixed = GuardedString::from_bytes(writer_format(format_args!(
            "{value:.precision$}",
            precision = (16 - exponent) as usize
        ))?)?;
        if fixed.contains('.') {
            crate::tiff::writer_session::writer_text(
                fixed.trim_end_matches('0').trim_end_matches('.'),
            )
        } else {
            Ok(fixed)
        }
    }
}

fn dedup(mut names: Vec<&'static str>) -> Vec<&'static str> {
    names.dedup();
    names
}

fn resolutions(bands: &[&Sentinel2BandDescriptor]) -> String {
    bands
        .iter()
        .map(|band| format!("{} m", band.resolution_metres))
        .collect::<Vec<_>>()
        .join(", ")
}

fn band_id(name: &str) -> u32 {
    BAND_NAMES
        .iter()
        .position(|candidate| *candidate == name)
        .unwrap() as u32
}

fn missing(what: &str) -> Error {
    Error::Io(format!("Sentinel-2 product file is missing: {what}"))
}

fn io(path: &Path, error: std::io::Error) -> Error {
    Error::Io(format!("{}: {error}", path.display()))
}

fn file_identity(metadata: &fs::Metadata) -> (u64, u64) {
    (metadata.dev(), metadata.ino())
}

fn same_file(path: &Path, identity: (u64, u64)) -> bool {
    fs::metadata(path).is_ok_and(|metadata| file_identity(&metadata) == identity)
}

fn open_referenced_source(root: &Path, relative: &Path) -> Result<Jpeg2000Source> {
    let path = resolve_contained(root, relative)?
        .ok_or_else(|| missing(&relative.display().to_string()))?;
    let source = Jpeg2000Source::open(&path)?;
    let identity = source.file_identity()?;
    match resolve_contained(root, relative)? {
        Some(current) if same_file(&current, identity) => Ok(source),
        _ => Err(Error::Io(format!(
            "Sentinel-2 asset {} changed while it was opened",
            relative.display()
        ))),
    }
}

fn locate(path: &Path) -> Result<(PathBuf, Sentinel2Level, PathBuf)> {
    let canonical = fs::canonicalize(path).map_err(|error| io(path, error))?;
    if canonical.is_dir() {
        let mut found = Vec::new();
        for level in [Sentinel2Level::L1C, Sentinel2Level::L2A] {
            if canonical.join(level.metadata_file()).exists() {
                found.push((level, PathBuf::from(level.metadata_file())));
            }
        }
        for entry in fs::read_dir(&canonical).map_err(|error| io(path, error))? {
            let entry = entry.map_err(|error| io(path, error))?;
            if entry.file_name().to_str().is_some_and(l1b_metadata_name) {
                found.push((Sentinel2Level::L1B, PathBuf::from(entry.file_name())));
            }
        }
        return match found.as_slice() {
            [(level, metadata)] => Ok((canonical, *level, metadata.clone())),
            [] => Err(Error::Unsupported(format!(
                "{} contains neither MTD_MSIL1C.xml nor MTD_MSIL2A.xml nor PSD15 L1B granule metadata",
                path.display()
            ))),
            _ => Err(Error::InvalidArgument(format!(
                "{} contains ambiguous Sentinel-2 metadata",
                path.display()
            ))),
        };
    }
    let name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("");
    let level = [Sentinel2Level::L1C, Sentinel2Level::L2A]
        .into_iter()
        .find(|level| level.metadata_file() == name)
        .or_else(|| l1b_metadata_name(name).then_some(Sentinel2Level::L1B))
        .ok_or_else(|| {
            Error::Unsupported(format!(
                "{} is not a Sentinel-2 SAFE directory or product metadata file",
                path.display()
            ))
        })?;
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let root = fs::canonicalize(parent).map_err(|error| io(parent, error))?;
    Ok((root, level, PathBuf::from(name)))
}

fn l1b_metadata_name(name: &str) -> bool {
    name.starts_with("S2") && name.contains("_MTD_L1B_GR_") && name.ends_with(".xml")
}

fn l1b_identity(id: &str) -> Result<(&str, &str, &str)> {
    let invalid = || {
        Error::InvalidArgument(
            "Sentinel-2 L1B granule identifier violates PSD naming grammar".into(),
        )
    };
    let (stem, baseline) = id.rsplit_once("_N").ok_or_else(invalid)?;
    let bytes = stem.as_bytes();
    let timestamp = |s: &[u8]| {
        s.len() == 15
            && s[8] == b'T'
            && s.iter()
                .enumerate()
                .all(|(i, c)| i == 8 || c.is_ascii_digit())
    };
    if bytes.len() != 61
        || &bytes[..2] != b"S2"
        || !bytes[2].is_ascii_uppercase()
        || bytes[3] != b'_'
        || !bytes[4..8]
            .iter()
            .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit())
        || &bytes[8..19] != b"_MSI_L1B_GR"
        || bytes[19] != b'_'
        || !bytes[20..24]
            .iter()
            .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || *c == b'_')
        || bytes[24] != b'_'
        || !timestamp(&bytes[25..40])
        || &bytes[40..42] != b"_S"
        || !timestamp(&bytes[42..57])
        || &bytes[57..59] != b"_D"
        || !bytes[59..61].iter().all(u8::is_ascii_digit)
        || baseline.len() != 5
        || baseline.as_bytes()[2] != b'.'
        || !baseline
            .bytes()
            .enumerate()
            .all(|(i, c)| i == 2 || c.is_ascii_digit())
    {
        return Err(invalid());
    }
    let detector: u32 = stem[59..].parse().map_err(|_| invalid())?;
    if !(1..=12).contains(&detector) {
        return Err(invalid());
    }
    Ok((stem, baseline, &stem[59..]))
}

fn parse_l1b(root: PathBuf, metadata: &Path, xml: &str) -> Result<Sentinel2Product> {
    let document = parse_document(xml)?;
    require_root(&document, "Level-1B_Granule_ID")?;
    if document.root_element().tag_name().namespace()
        != Some("https://psd-15.sentinel2.eo.esa.int/PSD/S2_PDI_Level-1B_Granule_Metadata.xsd")
    {
        return Err(Error::Unsupported(
            "Sentinel-2 L1B requires PSD15 granule meaning".into(),
        ));
    }
    let general = element(document.root_element(), "General_Info")?;
    let granule = text(element(general, "GRANULE_ID")?)?;
    let (stem, baseline, detector) = l1b_identity(granule)?;
    let expected_xml = format!("{}.xml", stem.replacen("_MSI_", "_MTD_", 1));
    if metadata != Path::new(&expected_xml) || text(element(general, "DETECTOR_ID")?)? != detector {
        return Err(Error::InvalidArgument(
            "Sentinel-2 L1B metadata name or detector contradicts granule identity".into(),
        ));
    }
    let mut source_metadata = BTreeMap::new();
    for key in ["GRANULE_ID", "DETECTOR_ID", "DATASTRIP_ID", "SENSING_TIME"] {
        source_metadata.insert(key.into(), text(element(general, key)?)?.into());
    }
    source_metadata.insert("PROCESSING_BASELINE".into(), baseline.into());
    let geometric = element(document.root_element(), "Geometric_Info")?;
    let footprint = element(geometric, "Granule_Footprint")?;
    let raster_type = text(element(footprint, "RASTER_CS_TYPE")?)?;
    let origin: u32 = number(element(footprint, "PIXEL_ORIGIN")?)?;
    if raster_type != "POINT" || origin != 1 {
        return Err(Error::InvalidArgument(
            "Sentinel-2 L1B requires POINT and pixel origin 1".into(),
        ));
    }
    source_metadata.insert("RASTER_CS_TYPE".into(), raster_type.into());
    source_metadata.insert(
        "PIXEL_ORIGIN".into(),
        text(element(footprint, "PIXEL_ORIGIN")?)?.into(),
    );
    let positions = element_path(
        footprint,
        &["Granule_Footprint", "Footprint", "EXT_POS_LIST"],
    )?;
    let coordinates = text(positions)?;
    let values = coordinates
        .split_whitespace()
        .map(str::parse::<f64>)
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(|_| Error::InvalidArgument("Sentinel-2 L1B footprint is not numeric".into()))?;
    if values.len() != 15 || values.iter().any(|v| !v.is_finite()) || values[..3] != values[12..] {
        return Err(Error::InvalidArgument(
            "Sentinel-2 L1B footprint must contain five finite closed 3D positions".into(),
        ));
    }
    source_metadata.insert("EXT_POS_LIST".into(), coordinates.into());
    let header = element_path(geometric, &["Granule_Position", "Geometric_Header"])?;
    for kind in ["Incidence_Angles", "Solar_Angles"] {
        let angles = element(header, kind)?;
        for key in ["ZENITH_ANGLE", "AZIMUTH_ANGLE"] {
            let angle = element(angles, key)?;
            finite(angle)?;
            if attribute(angle, "unit")? != "deg" {
                return Err(Error::InvalidArgument(
                    "Sentinel-2 L1B angle units must be degrees".into(),
                ));
            }
            source_metadata.insert(
                format!("{}_{key}", kind.to_ascii_uppercase()),
                text(angle)?.into(),
            );
        }
    }
    let mut grids = Vec::new();
    for size in elements(element(geometric, "Granule_Dimensions")?, "Size") {
        let resolution_metres = grid_resolution(size)?;
        let width: usize = number(element(size, "NCOLS")?)?;
        let height: usize = number(element(size, "NROWS")?)?;
        if width == 0
            || height == 0
            || width > i32::MAX as usize
            || height > i32::MAX as usize
            || grids
                .iter()
                .any(|g: &Sentinel2Grid| g.resolution_metres == resolution_metres)
        {
            return Err(Error::InvalidArgument(
                "Sentinel-2 L1B dimensions are invalid or repeated".into(),
            ));
        }
        grids.push(Sentinel2Grid {
            resolution_metres,
            width,
            height,
            transform: None,
        });
    }
    if grids.len() != RESOLUTIONS.len() {
        return Err(Error::InvalidArgument(
            "Sentinel-2 L1B requires dimensions for all resolution classes".into(),
        ));
    }
    let manifest = read_contained_xml(&root, Path::new("manifest.safe"))?
        .ok_or_else(|| missing("manifest.safe"))?;
    let manifest = parse_document(&manifest)?;
    require_root(&manifest, "XFDU")?;
    let mut bands = Vec::new();
    for object in elements(
        element(manifest.root_element(), "dataObjectSection")?,
        "dataObject",
    ) {
        let location = element_path(object, &["byteStream", "fileLocation"])?;
        if attribute(location, "locatorType")? != "URL" {
            return Err(Error::Unsupported(
                "Sentinel-2 manifest locator is not URL".into(),
            ));
        }
        let href = attribute(location, "href")?;
        if href.contains(':') {
            return Err(Error::InvalidArgument(
                "Sentinel-2 manifest reference must be a local relative path".into(),
            ));
        }
        let relative = Path::new(href.strip_prefix("./").unwrap_or(href));
        validate_relative_reference(relative)?;
        if relative.parent() != Some(Path::new("IMG_DATA")) {
            continue;
        }
        let filename = relative.file_name().and_then(|v| v.to_str()).unwrap_or("");
        if !filename.contains("_MSI_L1B_GR_") || !filename.ends_with(".jp2") {
            continue;
        }
        let Some(suffix) = filename
            .strip_prefix(&format!("{stem}_"))
            .and_then(|v| v.strip_suffix(".jp2"))
        else {
            return Err(Error::InvalidArgument(
                "Sentinel-2 L1B spectral reference contradicts granule naming".into(),
            ));
        };
        let Some(&name) = BAND_NAMES.iter().find(|&&name| name == suffix) else {
            continue;
        };
        let present = resolve_contained(&root, relative)?.is_some();
        if bands
            .iter()
            .any(|b: &Sentinel2BandDescriptor| b.name == name)
        {
            return Err(Error::InvalidArgument(
                "Sentinel-2 L1B spectral reference is repeated".into(),
            ));
        }
        let resolution_metres = match name {
            "B02" | "B03" | "B04" | "B08" => 10,
            "B01" | "B09" | "B10" => 60,
            _ => 20,
        };
        bands.push(Sentinel2BandDescriptor {
            name,
            band_id: band_id(name),
            resolution_metres,
            relative_path: relative.into(),
            present,
        });
    }
    if bands.is_empty() {
        return Err(Error::InvalidArgument(
            "Sentinel-2 L1B manifest references no spectral assets".into(),
        ));
    }
    bands.sort_by_key(|b| b.band_id);
    Ok(Sentinel2Product {
        root,
        level: Sentinel2Level::L1B,
        baseline: baseline.into(),
        baseline_version: parse_baseline(baseline)?,
        granule: granule.into(),
        epsg: None,
        grids,
        quantification: None,
        add_offsets: [Sentinel2SourceOffset::Absent; 13],
        nodata: None,
        saturated: None,
        bands,
        assets: Vec::new(),
        asset_semantics: assets::AssetSemantics::default(),
        source_metadata,
        group_baseline_tag: None,
        band_source_tags: std::array::from_fn(|_| BTreeMap::new()),
        pixel_interpretation: PixelInterpretation::Point,
    })
}

fn validate_relative_reference(relative: &Path) -> Result<()> {
    if relative.as_os_str().is_empty()
        || !relative
            .components()
            .all(|component| matches!(component, Component::Normal(_)))
    {
        return Err(Error::InvalidArgument(format!(
            "Sentinel-2 product reference {} is not a plain relative path",
            relative.display()
        )));
    }
    Ok(())
}

fn resolve_contained(root: &Path, relative: &Path) -> Result<Option<PathBuf>> {
    validate_relative_reference(relative)?;
    let canonical = match fs::canonicalize(root.join(relative)) {
        Ok(canonical) => canonical,
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(io(relative, error)),
    };
    if !canonical.starts_with(root) {
        return Err(Error::InvalidArgument(format!(
            "Sentinel-2 product reference {} resolves outside the product",
            relative.display()
        )));
    }
    Ok(Some(canonical))
}

pub(crate) fn read_contained_xml(root: &Path, relative: &Path) -> Result<Option<String>> {
    let Some(path) = resolve_contained(root, relative)? else {
        return Ok(None);
    };
    let file = File::open(&path).map_err(|error| io(&path, error))?;
    let opened = file.metadata().map_err(|error| io(&path, error))?;
    match resolve_contained(root, relative)? {
        Some(current) if same_file(&current, file_identity(&opened)) => {}
        _ => {
            return Err(Error::Io(format!(
                "Sentinel-2 metadata {} changed while it was opened",
                relative.display()
            )))
        }
    }
    if opened.len() > MAX_XML_BYTES {
        return Err(Error::Unsupported(format!(
            "Sentinel-2 metadata {} exceeds {MAX_XML_BYTES} bytes",
            relative.display()
        )));
    }
    let mut text = String::new();
    file.take(MAX_XML_BYTES + 1)
        .read_to_string(&mut text)
        .map_err(|error| Error::InvalidArgument(format!("{}: {error}", relative.display())))?;
    if text.len() as u64 > MAX_XML_BYTES {
        return Err(Error::Unsupported(format!(
            "Sentinel-2 metadata {} exceeds {MAX_XML_BYTES} bytes",
            relative.display()
        )));
    }
    Ok(Some(text))
}

pub(crate) fn parse_document(text: &str) -> Result<Document<'_>> {
    use crate::io::gdal_metadata::{
        preflight_xml, XmlPreflight, MAX_XML_ATTRIBUTES, MAX_XML_DEPTH, MAX_XML_NAMESPACES,
    };
    preflight_xml(text, Some(MAX_XML_NAMESPACES)).map_err(|refusal| {
        Error::InvalidArgument(match refusal {
            XmlPreflight::Depth => {
                format!(
                    "Sentinel-2 metadata XML is invalid: nesting exceeds {MAX_XML_DEPTH} elements"
                )
            }
            XmlPreflight::Attributes => format!(
                "Sentinel-2 metadata XML is invalid: an element has more than {MAX_XML_ATTRIBUTES} attributes"
            ),
            XmlPreflight::Namespaces => format!(
                "Sentinel-2 metadata XML is invalid: more than {MAX_XML_NAMESPACES} namespace declarations"
            ),
            XmlPreflight::Declaration => {
                "Sentinel-2 metadata XML is invalid: declarations and DTDs are not admitted".into()
            }
        })
    })?;
    Document::parse_with_options(
        text,
        ParsingOptions {
            allow_dtd: false,
            nodes_limit: MAX_XML_NODES,
            ..ParsingOptions::default()
        },
    )
    .map_err(|error| Error::InvalidArgument(format!("Sentinel-2 metadata XML is invalid: {error}")))
}

fn elements<'a, 'input: 'a>(
    node: Node<'a, 'input>,
    name: &'a str,
) -> impl Iterator<Item = Node<'a, 'input>> + 'a {
    node.children()
        .filter(move |child| child.is_element() && child.tag_name().name() == name)
}

fn optional_element<'a, 'input>(
    node: Node<'a, 'input>,
    name: &str,
) -> Result<Option<Node<'a, 'input>>> {
    let mut first = None;
    for child in node.children() {
        if child.is_element() && child.tag_name().name() == name && first.replace(child).is_some() {
            return Err(Error::InvalidArgument(format!(
                "Sentinel-2 metadata has more than one {name} in {}",
                node.tag_name().name()
            )));
        }
    }
    Ok(first)
}

fn element<'a, 'input>(node: Node<'a, 'input>, name: &str) -> Result<Node<'a, 'input>> {
    optional_element(node, name)?.ok_or_else(|| {
        Error::InvalidArgument(format!(
            "Sentinel-2 metadata has no {name} in {}",
            node.tag_name().name()
        ))
    })
}

fn element_path<'a, 'input>(
    mut node: Node<'a, 'input>,
    names: &[&str],
) -> Result<Node<'a, 'input>> {
    for name in names {
        node = element(node, name)?;
    }
    Ok(node)
}

fn text<'a>(node: Node<'a, '_>) -> Result<&'a str> {
    let value = node.text().map(str::trim).unwrap_or("");
    if value.is_empty() {
        return Err(Error::InvalidArgument(format!(
            "Sentinel-2 metadata {} is empty",
            node.tag_name().name()
        )));
    }
    Ok(value)
}

fn number<T: std::str::FromStr>(node: Node<'_, '_>) -> Result<T> {
    let value = text(node)?;
    value.parse().map_err(|_| {
        Error::InvalidArgument(format!(
            "Sentinel-2 metadata {} value {value:?} is not a number",
            node.tag_name().name()
        ))
    })
}

fn finite(node: Node<'_, '_>) -> Result<f64> {
    let value: f64 = number(node)?;
    if !value.is_finite() {
        return Err(Error::InvalidArgument(format!(
            "Sentinel-2 metadata {} is not finite",
            node.tag_name().name()
        )));
    }
    Ok(value)
}

fn special_value_index(node: Node<'_, '_>) -> Result<f64> {
    let mut content = String::new();
    for child in node.children() {
        if child.is_element() {
            return Err(Error::InvalidArgument(
                "Sentinel-2 metadata SPECIAL_VALUE_INDEX contains an element".into(),
            ));
        }
        if child.is_text() {
            content.push_str(child.text().unwrap_or(""));
        }
    }
    let value = content.trim_matches([' ', '\t', '\r', '\n']);
    value.parse::<i32>().map(f64::from).map_err(|_| {
        Error::InvalidArgument(format!(
            "Sentinel-2 metadata SPECIAL_VALUE_INDEX value {value:?} is not an xs:int"
        ))
    })
}

fn attribute<'a>(node: Node<'a, '_>, name: &str) -> Result<&'a str> {
    node.attribute(name).ok_or_else(|| {
        Error::InvalidArgument(format!(
            "Sentinel-2 metadata {} has no {name} attribute",
            node.tag_name().name()
        ))
    })
}

fn require_root(document: &Document<'_>, expected: &str) -> Result<()> {
    let actual = document.root_element().tag_name().name();
    if actual != expected {
        return Err(Error::InvalidArgument(format!(
            "Sentinel-2 metadata root is {actual}, expected {expected}"
        )));
    }
    Ok(())
}

struct ProductMetadata {
    baseline: String,
    baseline_version: (u32, u32),
    granule: String,
    quantification: f64,
    add_offsets: [Sentinel2SourceOffset; 13],
    nodata: Option<f64>,
    saturated: Option<f64>,
    images: Vec<(&'static str, u32, PathBuf)>,
    assets: Vec<assets::AssetReference>,
    asset_semantics: assets::AssetSemantics,
    source_metadata: BTreeMap<String, String>,
    group_baseline_tag: Option<String>,
    band_source_tags: [BTreeMap<String, String>; 13],
}

fn parse_product(xml: &str, level: Sentinel2Level) -> Result<ProductMetadata> {
    let document = parse_document(xml)?;
    require_root(&document, &format!("Level-{}_User_Product", level.short()))?;
    let general = element(document.root_element(), "General_Info")?;
    let info = element(general, "Product_Info")?;
    let product_type = text(element(info, "PRODUCT_TYPE")?)?;
    let processing_level = text(element(info, "PROCESSING_LEVEL")?)?;
    if product_type != format!("S2MSI{}", level.short())
        || processing_level != format!("Level-{}", level.short())
    {
        return Err(Error::Unsupported(format!(
            "Sentinel-2 product type {product_type} / {processing_level} is not a compact {} product",
            level.name()
        )));
    }
    let baseline = text(element(info, "PROCESSING_BASELINE")?)?.to_owned();
    let baseline_version = parse_baseline(&baseline)?;
    if baseline_version < (4, 0) {
        return Err(Error::Unsupported(format!(
            "Sentinel-2 processing baseline {baseline} predates 04.00 radiometric offsets"
        )));
    }

    let granule_list = element(element(info, "Product_Organisation")?, "Granule_List")?;
    let granule = element(granule_list, "Granule")?;
    if granule.attribute("imageFormat") != Some("JPEG2000") {
        return Err(Error::Unsupported(
            "Sentinel-2 granule image format is not JPEG2000".into(),
        ));
    }
    let mut granule_directory: Option<String> = None;
    let mut images = Vec::new();
    let mut assets = Vec::new();
    for image in elements(granule, "IMAGE_FILE") {
        let reference = text(image)?;
        let parts: Vec<_> = reference.split('/').collect();
        if parts.len() < 4 || parts[0] != "GRANULE" || parts[2] != "IMG_DATA" {
            return Err(Error::InvalidArgument(format!(
                "Sentinel-2 image reference {reference} is not under GRANULE/<granule>/IMG_DATA"
            )));
        }
        match &granule_directory {
            Some(directory) if directory != parts[1] => {
                return Err(Error::Unsupported(
                    "Sentinel-2 product references more than one granule".into(),
                ))
            }
            Some(_) => {}
            None => granule_directory = Some(parts[1].to_owned()),
        }
        let Some((name, suffix_resolution)) = spectral_band(parts[parts.len() - 1], level) else {
            if let Some((kind, resolution)) = assets::image_reference(&parts, level)? {
                assets.push((kind, resolution, PathBuf::from(format!("{reference}.jp2"))));
            }
            continue;
        };
        let relative = PathBuf::from(format!("{reference}.jp2"));
        images.push((name, suffix_resolution, relative));
    }
    let granule = granule_directory
        .ok_or_else(|| Error::InvalidArgument("Sentinel-2 granule lists no image files".into()))?;

    let characteristics = element(general, "Product_Image_Characteristics")?;
    let native_resolutions = spectral_resolutions(characteristics)?;
    for image in &mut images {
        let native = native_resolutions[band_id(image.0) as usize];
        if image.1 == 0 {
            image.1 = native;
        }
    }
    let mut seen = std::collections::HashSet::new();
    for (name, resolution, _) in &images {
        if !seen.insert((*name, *resolution)) {
            return Err(Error::InvalidArgument(format!(
                "Sentinel-2 product references {name} at {resolution} m more than once"
            )));
        }
    }

    let (quantification, offsets) = match level {
        Sentinel2Level::L1C => (
            element(characteristics, "QUANTIFICATION_VALUE")?,
            ("Radiometric_Offset_List", "RADIO_ADD_OFFSET"),
        ),
        Sentinel2Level::L2A => (
            element(
                element(characteristics, "QUANTIFICATION_VALUES_LIST")?,
                "BOA_QUANTIFICATION_VALUE",
            )?,
            ("BOA_ADD_OFFSET_VALUES_LIST", "BOA_ADD_OFFSET"),
        ),
        Sentinel2Level::L1B => unreachable!(),
    };
    let quantification = finite(quantification)?;
    if quantification <= 0.0 {
        return Err(Error::InvalidArgument(
            "Sentinel-2 quantification value must be positive".into(),
        ));
    }
    let mut add_offsets = [Sentinel2SourceOffset::Absent; 13];
    if let Some(list) = optional_element(characteristics, offsets.0)? {
        for offset in elements(list, offsets.1) {
            let id: usize = attribute(offset, "band_id")?.parse().map_err(|_| {
                Error::InvalidArgument("Sentinel-2 offset band_id is not an integer".into())
            })?;
            let slot = add_offsets.get_mut(id).ok_or_else(|| {
                Error::InvalidArgument(format!("Sentinel-2 offset band_id {id} is out of range"))
            })?;
            if *slot != Sentinel2SourceOffset::Absent {
                return Err(Error::InvalidArgument(format!(
                    "Sentinel-2 offset for band_id {id} is repeated"
                )));
            }
            let mut content = String::new();
            for child in offset.children() {
                if child.is_element() {
                    return Err(Error::InvalidArgument(
                        "Sentinel-2 source offset contains an element".into(),
                    ));
                }
                if child.is_text() {
                    content.push_str(child.text().unwrap_or(""));
                }
            }
            let value = content.trim_matches([' ', '\t', '\r', '\n']);
            *slot = if value == "Not applicable" {
                Sentinel2SourceOffset::NotApplicable
            } else {
                let numeric: f64 = value.parse().map_err(|_| {
                    Error::InvalidArgument(
                        "Sentinel-2 source offset is not a number or Not applicable".into(),
                    )
                })?;
                if !numeric.is_finite() {
                    return Err(Error::InvalidArgument(
                        "Sentinel-2 source offset is not finite".into(),
                    ));
                }
                Sentinel2SourceOffset::Numeric(numeric)
            };
        }
    }

    let (mut nodata, mut saturated) = (None, None);
    for special in elements(characteristics, "Special_Values") {
        let label = text(element(special, "SPECIAL_VALUE_TEXT")?)?;
        let value = special_value_index(element(special, "SPECIAL_VALUE_INDEX")?)?;
        let slot = match label {
            "NODATA" => &mut nodata,
            "SATURATED" => &mut saturated,
            other => {
                return Err(Error::Unsupported(format!(
                    "Sentinel-2 special value {other} has no supported meaning"
                )))
            }
        };
        if slot.replace(value).is_some() {
            return Err(Error::InvalidArgument(format!(
                "Sentinel-2 special value {label} is repeated"
            )));
        }
    }

    let mut source_metadata =
        subdatasets::product_tags(document.root_element(), info, characteristics, level);
    let group_baseline_tag = source_metadata
        .get_mut("PROCESSING_BASELINE")
        .map(|tag| std::mem::replace(tag, baseline.clone()));
    Ok(ProductMetadata {
        baseline,
        baseline_version,
        granule,
        quantification,
        add_offsets,
        nodata,
        saturated,
        images,
        assets,
        asset_semantics: assets::AssetSemantics::parse(characteristics, level)?,
        band_source_tags: subdatasets::band_source_tags(characteristics, offsets),
        source_metadata,
        group_baseline_tag,
    })
}

fn parse_baseline(baseline: &str) -> Result<(u32, u32)> {
    let invalid = || {
        Error::InvalidArgument(format!(
            "Sentinel-2 processing baseline {baseline:?} is invalid"
        ))
    };
    let (major, minor) = baseline.split_once('.').ok_or_else(invalid)?;
    Ok((
        major.parse().map_err(|_| invalid())?,
        minor.parse().map_err(|_| invalid())?,
    ))
}

/// Returns the band and, for L2A, the resolution encoded in the file name.
/// L1C resolutions come from the spectral information list and are filled
/// in by the caller.
fn spectral_band(stem: &str, level: Sentinel2Level) -> Option<(&'static str, u32)> {
    let (rest, resolution) = match level {
        Sentinel2Level::L1C | Sentinel2Level::L1B => (stem, 0),
        Sentinel2Level::L2A => {
            let (rest, suffix) = stem.rsplit_once('_')?;
            let resolution = suffix.strip_suffix('m')?.parse().ok()?;
            RESOLUTIONS.contains(&resolution).then_some(())?;
            (rest, resolution)
        }
    };
    let (_, band) = rest.rsplit_once('_')?;
    let name = BAND_NAMES.iter().find(|name| **name == band)?;
    Some((name, resolution))
}

fn spectral_resolutions(characteristics: Node<'_, '_>) -> Result<[u32; 13]> {
    let list = element(characteristics, "Spectral_Information_List")?;
    let mut resolutions = [0; 13];
    for information in elements(list, "Spectral_Information") {
        let id: usize = attribute(information, "bandId")?.parse().map_err(|_| {
            Error::InvalidArgument("Sentinel-2 spectral bandId is not an integer".into())
        })?;
        let physical = attribute(information, "physicalBand")?;
        let expected = BAND_NAMES.get(id).ok_or_else(|| {
            Error::InvalidArgument(format!("Sentinel-2 spectral bandId {id} is out of range"))
        })?;
        let normalized = match physical.strip_prefix('B') {
            Some(digits) if digits.len() == 1 => format!("B0{digits}"),
            _ => physical.to_owned(),
        };
        if normalized != *expected {
            return Err(Error::InvalidArgument(format!(
                "Sentinel-2 bandId {id} is {physical}, expected {expected}"
            )));
        }
        let resolution: u32 = number(element(information, "RESOLUTION")?)?;
        if !RESOLUTIONS.contains(&resolution) || resolutions[id] != 0 {
            return Err(Error::InvalidArgument(format!(
                "Sentinel-2 spectral information for {expected} is invalid or repeated"
            )));
        }
        resolutions[id] = resolution;
    }
    if resolutions.contains(&0) {
        return Err(Error::InvalidArgument(
            "Sentinel-2 spectral information does not list all 13 bands".into(),
        ));
    }
    Ok(resolutions)
}

fn parse_tile(
    xml: &str,
    level: Sentinel2Level,
    granule: &str,
) -> Result<(u32, Vec<Sentinel2Grid>, Vec<assets::AssetReference>)> {
    let document = parse_document(xml)?;
    require_root(&document, &format!("Level-{}_Tile_ID", level.short()))?;
    let geocoding = element_path(
        document.root_element(),
        &["Geometric_Info", "Tile_Geocoding"],
    )?;
    let code = text(element(geocoding, "HORIZONTAL_CS_CODE")?)?;
    let epsg = code
        .strip_prefix("EPSG:")
        .and_then(|value| value.parse::<u32>().ok())
        .ok_or_else(|| {
            Error::Unsupported(format!("Sentinel-2 tile CRS {code} is not an EPSG code"))
        })?;
    let mut dimensions = BTreeMap::new();
    for size in elements(geocoding, "Size") {
        let resolution = grid_resolution(size)?;
        let width: usize = number(element(size, "NCOLS")?)?;
        let height: usize = number(element(size, "NROWS")?)?;
        if width == 0 || height == 0 {
            return Err(Error::InvalidArgument(format!(
                "Sentinel-2 {resolution} m grid has size {width}x{height}"
            )));
        }
        dimensions.insert(resolution, (width, height));
    }
    let mut positions = BTreeMap::new();
    for position in elements(geocoding, "Geoposition") {
        let resolution = grid_resolution(position)?;
        let x_size = finite(element(position, "XDIM")?)?;
        let y_size = finite(element(position, "YDIM")?)?;
        if x_size != f64::from(resolution) || y_size != -f64::from(resolution) {
            return Err(Error::InvalidArgument(format!(
                "Sentinel-2 {resolution} m grid has pixel {x_size}x{y_size}"
            )));
        }
        positions.insert(
            resolution,
            [
                finite(element(position, "ULX")?)?,
                x_size,
                0.0,
                finite(element(position, "ULY")?)?,
                0.0,
                y_size,
            ],
        );
    }
    let mut grids = Vec::with_capacity(dimensions.len());
    for (resolution, (width, height)) in dimensions {
        let transform = positions.get(&resolution).ok_or_else(|| {
            Error::InvalidArgument(format!(
                "Sentinel-2 tile has no geoposition for the {resolution} m grid"
            ))
        })?;
        grids.push(Sentinel2Grid {
            resolution_metres: resolution,
            width,
            height,
            transform: Some(*transform),
        });
    }
    let masks = assets::mask_references(document.root_element(), granule, level)?;
    Ok((epsg, grids, masks))
}

fn grid_resolution(node: Node<'_, '_>) -> Result<u32> {
    let resolution = attribute(node, "resolution")?
        .trim_matches(|c| matches!(c, ' ' | '\t' | '\r' | '\n'))
        .parse()
        .map_err(|_| {
            Error::InvalidArgument("Sentinel-2 grid resolution is not an integer".into())
        })?;
    if !RESOLUTIONS.contains(&resolution) {
        return Err(Error::InvalidArgument(format!(
            "Sentinel-2 grid resolution {resolution} is not 10, 20 or 60 m"
        )));
    }
    Ok(resolution)
}

fn close(left: f64, right: f64) -> bool {
    (left - right).abs() <= 1e-9 * left.abs().max(right.abs()).max(1.0)
}

fn validate_band_source(
    source: &Jpeg2000Source,
    name: &str,
    grid: &Sentinel2Grid,
    epsg: Option<u32>,
    interpretation: PixelInterpretation,
) -> Result<()> {
    let info = source.info();
    if info.components != 1 || info.dtype != DataType::U16 || info.precision > 16 {
        return Err(Error::Unsupported(format!(
            "Sentinel-2 band {name} has {} components of {:?} with {} bits; expected one UInt16 component",
            info.components, info.dtype, info.precision
        )));
    }
    validate_source_grid(source, name, grid, epsg, interpretation)
}

fn validate_source_grid(
    source: &Jpeg2000Source,
    name: &str,
    grid: &Sentinel2Grid,
    epsg: Option<u32>,
    interpretation: PixelInterpretation,
) -> Result<()> {
    let info = source.info();
    if info.width != grid.width || info.height != grid.height {
        return Err(Error::InvalidArgument(format!(
            "Sentinel-2 band {name} is {}x{} but the {} m grid is {}x{}",
            info.width, info.height, grid.resolution_metres, grid.width, grid.height
        )));
    }
    if let Some(embedded) = source.georeference() {
        check_georeference(embedded, name, grid, epsg, interpretation)?;
    }
    Ok(())
}

fn check_georeference(
    embedded: &Georeference,
    name: &str,
    grid: &Sentinel2Grid,
    epsg: Option<u32>,
    interpretation: PixelInterpretation,
) -> Result<()> {
    let embedded_epsg = embedded.crs().and_then(|crs| crs.epsg());
    if let Some(epsg) = epsg {
        if embedded_epsg != Some(epsg) {
            return Err(Error::InvalidArgument(format!(
                "Sentinel-2 band {name} embeds CRS {embedded_epsg:?} but the tile declares EPSG:{epsg}"
            )));
        }
    }
    if embedded.pixel_interpretation() != interpretation {
        return Err(Error::InvalidArgument(format!(
            "Sentinel-2 band {name} embeds a contradictory pixel interpretation"
        )));
    }
    if let Some(expected) = grid.transform {
        let transform = embedded.transform().ok_or_else(|| {
            Error::InvalidArgument(format!(
                "Sentinel-2 band {name} embeds a CRS without a transform"
            ))
        })?;
        if !transform
            .iter()
            .zip(expected)
            .all(|(left, right)| close(*left, right))
        {
            return Err(Error::InvalidArgument(format!(
                "Sentinel-2 band {name} embeds transform {transform:?} but the tile declares {expected:?}"
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/sentinel2_safe");

    #[test]
    fn l1b_native_catalog_and_retained_raw_source() {
        let root = Path::new(FIXTURES).join("L1B_SYNTHETIC");
        let xml = fs::read_dir(&root)
            .unwrap()
            .map(|e| e.unwrap().path())
            .find(|p| p.extension().is_some_and(|v| v == "xml"))
            .unwrap();
        for entry in [&root, &xml] {
            let product = Sentinel2Product::open(entry).unwrap();
            assert_eq!(product.level(), Sentinel2Level::L1B);
            assert_eq!(product.root(), fs::canonicalize(&root).unwrap());
            assert_eq!(product.processing_baseline(), "02.01");
            assert_eq!(
                product.bands().iter().map(|b| b.name).collect::<Vec<_>>(),
                BAND_NAMES
            );
            let expected = include_str!("../tests/data/sentinel2_safe/L1B_SOURCE_METADATA.tsv")
                .lines()
                .map(|line| {
                    let (key, value) = line.split_once('\t').unwrap();
                    (key.to_owned(), value.to_owned())
                })
                .collect::<BTreeMap<_, _>>();
            assert_eq!(product.source_metadata(), &expected);
            let view = product.open_band("B10", None).unwrap();
            drop(product);
            let metadata = view.metadata();
            assert_eq!((metadata.width, metadata.height), (261, 8));
            assert_eq!(
                (metadata.epsg, metadata.transform, metadata.quantification),
                (None, None, None)
            );
            assert_eq!(metadata.source_offset, Sentinel2SourceOffset::Absent);
            assert_eq!(metadata.conversion, None);
            assert_eq!((metadata.nodata, metadata.saturated), (None, None));
            assert_eq!(metadata.pixel_interpretation, PixelInterpretation::Point);
            assert_eq!(view.source().info().precision, 13);
            assert_eq!(view.source().info().resolution_levels, 3);
        }
    }

    struct Safe {
        root: PathBuf,
        level: Sentinel2Level,
        baseline: &'static str,
        images: Vec<(String, &'static str)>,
        extra_characteristics: String,
        offsets: bool,
        epsg: u32,
        ulx: f64,
        ncols_10: usize,
        prolog: &'static str,
        second_granule: bool,
    }

    impl Safe {
        fn new(label: &str, level: Sentinel2Level) -> Self {
            let root = std::env::temp_dir().join(format!(
                "cugeo-raster-sentinel2-{label}-{}-{:?}.SAFE",
                std::process::id(),
                std::thread::current().id()
            ));
            let _ = fs::remove_dir_all(&root);
            fs::create_dir_all(root.join("GRANULE/G/IMG_DATA")).unwrap();
            let images = match level {
                Sentinel2Level::L1C => vec![
                    ("T_B01".into(), "band_60m.jp2"),
                    ("T_B02".into(), "band_10m.jp2"),
                    ("T_B03".into(), ""),
                    ("T_B05".into(), "band_20m.jp2"),
                    ("T_TCI".into(), ""),
                ],
                Sentinel2Level::L2A => vec![
                    ("R10m/T_B02_10m".into(), "band_10m.jp2"),
                    ("R20m/T_B02_20m".into(), "band_20m.jp2"),
                    ("R60m/T_B02_60m".into(), "band_60m.jp2"),
                    ("R20m/T_B05_20m".into(), "band_20m.jp2"),
                    ("R20m/T_SCL_20m".into(), ""),
                ],
                Sentinel2Level::L1B => unreachable!(),
            };
            Self {
                root,
                level,
                baseline: "05.12",
                images,
                extra_characteristics: String::new(),
                offsets: true,
                epsg: 32619,
                ulx: 300000.0,
                ncols_10: 12,
                prolog: "",
                second_granule: false,
            }
        }

        #[allow(clippy::format_collect)]
        fn write(&self) -> &Path {
            let image_root = self.root.join("GRANULE/G/IMG_DATA");
            let mut references = String::new();
            for (stem, fixture) in &self.images {
                let granule = if self.second_granule && stem.contains("B05") {
                    "H"
                } else {
                    "G"
                };
                references.push_str(&format!(
                    "<IMAGE_FILE>GRANULE/{granule}/IMG_DATA/{stem}</IMAGE_FILE>"
                ));
                if !fixture.is_empty() {
                    let target = image_root.join(format!("{stem}.jp2"));
                    fs::create_dir_all(target.parent().unwrap()).unwrap();
                    fs::copy(Path::new(FIXTURES).join(fixture), target).unwrap();
                }
            }
            let short = self.level.short();
            let (quantification, offsets) = match self.level {
                Sentinel2Level::L1C => (
                    "<QUANTIFICATION_VALUE unit=\"none\">10000</QUANTIFICATION_VALUE>".to_owned(),
                    ("Radiometric_Offset_List", "RADIO_ADD_OFFSET"),
                ),
                Sentinel2Level::L2A => (
                    "<QUANTIFICATION_VALUES_LIST><BOA_QUANTIFICATION_VALUE unit=\"none\">10000</BOA_QUANTIFICATION_VALUE>\
                     <AOT_QUANTIFICATION_VALUE unit=\"none\">1000.0</AOT_QUANTIFICATION_VALUE></QUANTIFICATION_VALUES_LIST>"
                        .to_owned(),
                    ("BOA_ADD_OFFSET_VALUES_LIST", "BOA_ADD_OFFSET"),
                ),
                Sentinel2Level::L1B => unreachable!(),
            };
            let offsets = if self.offsets {
                let values: String = (0..13)
                    .map(|id| format!("<{} band_id=\"{id}\">-1000</{}>", offsets.1, offsets.1))
                    .collect();
                format!("<{}>{values}</{}>", offsets.0, offsets.0)
            } else {
                String::new()
            };
            let spectral: String = BAND_NAMES
                .iter()
                .enumerate()
                .map(|(id, name)| {
                    let physical = name.replace("B0", "B");
                    let resolution = match *name {
                        "B02" | "B03" | "B04" | "B08" => 10,
                        "B01" | "B09" | "B10" => 60,
                        _ => 20,
                    };
                    format!(
                        "<Spectral_Information bandId=\"{id}\" physicalBand=\"{physical}\">\
                         <RESOLUTION>{resolution}</RESOLUTION></Spectral_Information>"
                    )
                })
                .collect();
            let product = format!(
                "<?xml version=\"1.0\" encoding=\"UTF-8\"?>{prolog}\
                 <n1:Level-{short}_User_Product xmlns:n1=\"https://example.invalid/psd\">\
                 <n1:General_Info><Product_Info><PRODUCT_TYPE>S2MSI{short}</PRODUCT_TYPE>\
                 <PROCESSING_LEVEL>Level-{short}</PROCESSING_LEVEL>\
                 <PROCESSING_BASELINE>{baseline}</PROCESSING_BASELINE>\
                 <Product_Organisation><Granule_List><Granule granuleIdentifier=\"S2_TL\" imageFormat=\"JPEG2000\">\
                 {references}</Granule></Granule_List></Product_Organisation></Product_Info>\
                 <Product_Image_Characteristics>\
                 <Special_Values><SPECIAL_VALUE_TEXT>NODATA</SPECIAL_VALUE_TEXT><SPECIAL_VALUE_INDEX>0</SPECIAL_VALUE_INDEX></Special_Values>\
                 <Special_Values><SPECIAL_VALUE_TEXT>SATURATED</SPECIAL_VALUE_TEXT><SPECIAL_VALUE_INDEX>65535</SPECIAL_VALUE_INDEX></Special_Values>\
                 {extra}{quantification}{offsets}\
                 <Spectral_Information_List>{spectral}</Spectral_Information_List>\
                 </Product_Image_Characteristics></n1:General_Info></n1:Level-{short}_User_Product>",
                prolog = self.prolog,
                baseline = self.baseline,
                extra = self.extra_characteristics,
            );
            fs::write(self.root.join(self.level.metadata_file()), product).unwrap();
            let grids: String = [(10, self.ncols_10, 6), (20, 6, 3), (60, 2, 1)]
                .iter()
                .map(|(resolution, columns, rows)| {
                    format!(
                        "<Size resolution=\"{resolution}\"><NROWS>{rows}</NROWS><NCOLS>{columns}</NCOLS></Size>"
                    )
                })
                .chain([10, 20, 60].iter().map(|resolution| {
                    format!(
                        "<Geoposition resolution=\"{resolution}\"><ULX>{ulx}</ULX><ULY>4700040</ULY>\
                         <XDIM>{resolution}</XDIM><YDIM>-{resolution}</YDIM></Geoposition>",
                        ulx = self.ulx
                    )
                }))
                .collect();
            let tile = format!(
                "<?xml version=\"1.0\"?><n1:Level-{short}_Tile_ID xmlns:n1=\"https://example.invalid/tile\">\
                 <n1:Geometric_Info><Tile_Geocoding><HORIZONTAL_CS_CODE>EPSG:{epsg}</HORIZONTAL_CS_CODE>\
                 {grids}</Tile_Geocoding></n1:Geometric_Info></n1:Level-{short}_Tile_ID>",
                epsg = self.epsg
            );
            fs::write(self.root.join("GRANULE/G/MTD_TL.xml"), tile).unwrap();
            &self.root
        }
    }

    impl Drop for Safe {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.root);
        }
    }

    fn message(result: Result<impl Sized>) -> String {
        match result {
            Ok(_) => panic!("expected an error"),
            Err(error) => error.to_string(),
        }
    }

    #[test]
    fn numeric_grid_keys_share_one_canonical_grid() {
        for level in [Sentinel2Level::L1C, Sentinel2Level::L2A] {
            let safe = Safe::new("numeric-grids", level);
            safe.write();
            let tile = safe.root.join("GRANULE/G/MTD_TL.xml");
            let xml = fs::read_to_string(&tile).unwrap();
            let records = "<Geoposition resolution=\" +010 \"><ULX>300120</ULX>\
                           <ULY>4700100</ULY><XDIM>10</XDIM><YDIM>-10</YDIM></Geoposition>\
                           <Size resolution=\"010\"><NROWS>3</NROWS><NCOLS>6</NCOLS></Size>";
            fs::write(
                &tile,
                xml.replace("</Tile_Geocoding>", &format!("{records}</Tile_Geocoding>")),
            )
            .unwrap();
            let product = Sentinel2Product::open(&safe.root).unwrap();
            let grids = product.grids();
            assert_eq!(
                grids
                    .iter()
                    .map(|grid| grid.resolution_metres)
                    .collect::<Vec<_>>(),
                [10, 20, 60]
            );
            assert_eq!((grids[0].width, grids[0].height), (6, 3));
            assert_eq!(
                grids[0].transform,
                Some([300120.0, 10.0, 0.0, 4700100.0, 0.0, -10.0])
            );
        }
    }

    #[test]
    fn l1c_catalog_describes_referenced_spectral_assets_and_radiometry() {
        let safe = Safe::new("l1c", Sentinel2Level::L1C);
        let product = Sentinel2Product::open(safe.write()).unwrap();
        assert_eq!(product.level(), Sentinel2Level::L1C);
        assert_eq!(product.processing_baseline(), "05.12");
        assert_eq!((product.granule(), product.epsg()), ("G", Some(32619)));
        let bands: Vec<_> = product
            .bands()
            .iter()
            .map(|band| (band.name, band.resolution_metres, band.present))
            .collect();
        assert_eq!(
            bands,
            [
                ("B01", 60, true),
                ("B02", 10, true),
                ("B03", 10, false),
                ("B05", 20, true)
            ]
        );
        let missing: Vec<_> = product
            .missing_spectral_assets()
            .map(|band| band.name)
            .collect();
        assert_eq!(missing, ["B03"]);

        let view = product.open_band("B02", None).unwrap();
        drop(product);
        let metadata = view.metadata();
        assert_eq!((metadata.width, metadata.height), (12, 6));
        assert_eq!(
            metadata.transform,
            Some([300000.0, 10.0, 0.0, 4700040.0, 0.0, -10.0])
        );
        assert_eq!(
            metadata.conversion,
            Some(Sentinel2Conversion {
                scale: 1e-4,
                offset: -0.1
            })
        );
        assert_eq!(
            (metadata.nodata, metadata.saturated),
            (Some(0.0), Some(65535.0))
        );
        assert_eq!(view.source().info().width, 12);

        let by_file = Sentinel2Product::open(safe.root.join("MTD_MSIL1C.xml")).unwrap();
        assert_eq!(by_file.open_band("B01", None).unwrap().metadata().width, 2);
        assert!(message(by_file.open_band("B03", None)).contains("not present"));
        assert!(message(by_file.open_band("B04", None)).contains("does not reference band"));
        assert!(message(by_file.open_band("B02", Some(20))).contains("not referenced at 20 m"));
    }

    #[test]
    fn source_states_and_finite_conversion_pairs_survive_catalog_release() {
        for level in [Sentinel2Level::L1C, Sentinel2Level::L2A] {
            let safe = Safe::new("radiometry", level);
            safe.write();
            let path = safe.root.join(level.metadata_file());
            let original = fs::read_to_string(&path).unwrap();
            let key = if level == Sentinel2Level::L1C {
                "RADIO_ADD_OFFSET"
            } else {
                "BOA_ADD_OFFSET"
            };
            let qkey = if level == Sentinel2Level::L1C {
                "QUANTIFICATION_VALUE"
            } else {
                "BOA_QUANTIFICATION_VALUE"
            };
            let entry = format!("<{key} band_id=\"1\">-1000</{key}>");
            for (lexical, q, state, conversion) in [
                (
                    Some("-1000"),
                    "10000",
                    Sentinel2SourceOffset::Numeric(-1000.0),
                    Some(Sentinel2Conversion {
                        scale: 0.0001,
                        offset: -0.1,
                    }),
                ),
                (
                    Some("0"),
                    "10000",
                    Sentinel2SourceOffset::Numeric(0.0),
                    Some(Sentinel2Conversion {
                        scale: 0.0001,
                        offset: 0.0,
                    }),
                ),
                (None, "10000", Sentinel2SourceOffset::Absent, None),
                (
                    Some("Not applicable"),
                    "10000",
                    Sentinel2SourceOffset::NotApplicable,
                    None,
                ),
                (
                    Some("1e308"),
                    "0.1",
                    Sentinel2SourceOffset::Numeric(1e308),
                    None,
                ),
                (
                    Some("0"),
                    "1e-309",
                    Sentinel2SourceOffset::Numeric(0.0),
                    None,
                ),
            ] {
                let replacement = lexical
                    .map(|value| format!("<{key} band_id=\"1\">{value}</{key}>"))
                    .unwrap_or_default();
                let xml = original.replace(&entry, &replacement).replace(
                    &format!("<{qkey} unit=\"none\">10000<"),
                    &format!("<{qkey} unit=\"none\">{q}<"),
                );
                fs::write(&path, xml).unwrap();
                let product = Sentinel2Product::open(&safe.root).unwrap();
                assert_eq!(
                    product
                        .open_band("B05", None)
                        .unwrap()
                        .metadata()
                        .source_offset,
                    Sentinel2SourceOffset::Numeric(-1000.0)
                );
                let view = product.open_band("B02", Some(10)).unwrap();
                drop(product);
                assert_eq!(view.metadata().source_offset, state);
                assert_eq!(
                    view.metadata().quantification,
                    Some(q.parse::<f64>().unwrap())
                );
                assert_eq!(view.metadata().conversion, conversion);
                assert_eq!(view.source().info().width, 12);
            }
            for lexical in ["NaN", "inf", "1e309", "bad", "Not Applicable", "", "1<x/>"] {
                let replacement = format!("<{key} band_id=\"1\">{lexical}</{key}>");
                fs::write(&path, original.replace(&entry, &replacement)).unwrap();
                assert!(matches!(
                    Sentinel2Product::open(&safe.root),
                    Err(Error::InvalidArgument(_))
                ));
            }
            let duplicate = format!("<{key} band_id=\"1\">Not applicable</{key}>").repeat(2);
            fs::write(&path, original.replace(&entry, &duplicate)).unwrap();
            assert!(matches!(
                Sentinel2Product::open(&safe.root),
                Err(Error::InvalidArgument(_))
            ));
        }
    }

    #[test]
    fn l2a_requires_a_resolution_when_a_band_has_several() {
        let safe = Safe::new("l2a", Sentinel2Level::L2A);
        let product = Sentinel2Product::open(safe.write()).unwrap();
        assert!(message(product.open_band("B02", None)).contains("10 m, 20 m, 60 m"));
        let view = product.open_band("B02", Some(20)).unwrap();
        assert_eq!((view.metadata().width, view.metadata().height), (6, 3));
        assert_eq!(view.metadata().conversion.unwrap().offset, -0.1);
        assert_eq!(
            product
                .open_band("B05", None)
                .unwrap()
                .metadata()
                .resolution_metres,
            20
        );
    }

    #[test]
    fn spectral_selection_retains_order_and_shared_sources_after_catalog_close() {
        let safe = Safe::new("selected-spectral-grid", Sentinel2Level::L2A);
        let product = Sentinel2Product::open(safe.write()).unwrap();
        let selection = product
            .select_spectral_bands(&["B05", "B02", "B05", "B02"], Some(20), true)
            .unwrap();
        drop(product);

        let channels: Vec<_> = selection
            .channels
            .iter()
            .map(|&index| {
                let band = &selection.sources[index];
                let metadata = band.metadata();
                let file = band.source().path().file_name().unwrap().to_str().unwrap();
                (
                    metadata.name,
                    file,
                    metadata.resolution_metres,
                    metadata.epsg,
                    metadata.width,
                    metadata.height,
                    metadata.transform,
                )
            })
            .collect();
        let grid = Some([300000.0, 20.0, 0.0, 4700040.0, 0.0, -20.0]);
        assert_eq!(
            channels,
            [
                ("B05", "T_B05_20m.jp2", 20, Some(32619), 6, 3, grid),
                ("B02", "T_B02_20m.jp2", 20, Some(32619), 6, 3, grid),
                ("B05", "T_B05_20m.jp2", 20, Some(32619), 6, 3, grid),
                ("B02", "T_B02_20m.jp2", 20, Some(32619), 6, 3, grid),
            ]
        );
        assert_eq!(selection.sources.len(), 2);
    }

    #[test]
    fn spectral_selection_rejects_invalid_requests_and_only_opens_selected_files() {
        let safe = Safe::new("bad-spectral-selection", Sentinel2Level::L1C);
        let product = Sentinel2Product::open(safe.write()).unwrap();
        for (names, resolution) in [
            (&[][..], None),
            (&["B02", "B04"], None),
            (&["B02", "B05"], None),
            (&["B03", "B05"], None),
            (&["B02"], Some(20)),
        ] {
            assert!(matches!(
                product.select_spectral_bands(names, resolution, true),
                Err(Error::InvalidArgument(_))
            ));
        }
        assert!(matches!(
            product.select_spectral_bands(&["B02", "B03"], None, true),
            Err(Error::Io(_))
        ));
        let selected = product
            .select_spectral_bands(&["B02", "B02"], None, true)
            .unwrap();
        let names: Vec<_> = selected
            .channels
            .iter()
            .map(|&i| selected.sources[i].metadata().name)
            .collect();
        assert_eq!(names, ["B02", "B02"]);

        let l2a = Safe::new("ambiguous-spectral-selection", Sentinel2Level::L2A);
        let product = Sentinel2Product::open(l2a.write()).unwrap();
        assert!(matches!(
            product.select_spectral_bands(&["B05", "B02"], None, true),
            Err(Error::InvalidArgument(_))
        ));
    }

    #[test]
    fn spectral_selection_rejects_equal_size_grids_with_different_spacing() {
        let mut safe = Safe::new("different-spectral-spacing", Sentinel2Level::L1C);
        for (name, fixture) in &mut safe.images {
            if matches!(name.as_str(), "T_B02" | "T_B05") {
                *fixture = "band_10m_plain.jp2";
            }
        }
        safe.write();
        let tile = safe.root.join("GRANULE/G/MTD_TL.xml");
        let xml = fs::read_to_string(&tile).unwrap();
        let small = "<Size resolution=\"20\"><NROWS>3</NROWS><NCOLS>6</NCOLS></Size>";
        let same_size = "<Size resolution=\"20\"><NROWS>6</NROWS><NCOLS>12</NCOLS></Size>";
        assert!(xml.contains(small));
        fs::write(tile, xml.replace(small, same_size)).unwrap();

        let product = Sentinel2Product::open(&safe.root).unwrap();
        for (name, resolution) in [("B02", 10), ("B05", 20)] {
            let view = product.open_band(name, None).unwrap();
            assert_eq!((view.metadata().width, view.metadata().height), (12, 6));
            assert_eq!(view.metadata().resolution_metres, resolution);
        }
        assert!(matches!(
            product.select_spectral_bands(&["B02", "B05"], None, true),
            Err(Error::InvalidArgument(_))
        ));
    }

    #[test]
    fn l1b_is_unsupported_for_projected_spectral_selection() {
        let root = Path::new(FIXTURES).join("L1B_SYNTHETIC");
        let product = Sentinel2Product::open(root).unwrap();
        assert!(matches!(
            product.select_spectral_bands(&["B02"], None, true),
            Err(Error::Unsupported(_))
        ));
    }

    #[test]
    fn special_values_obey_xsd_int_and_independent_presence() {
        for level in [Sentinel2Level::L1C, Sentinel2Level::L2A] {
            let safe = Safe::new("special-values", level);
            safe.write();
            let path = safe.root.join(level.metadata_file());
            let original = fs::read_to_string(&path).unwrap();
            let start = original.find("<Special_Values>").unwrap();
            let end = original.rfind("</Special_Values>").unwrap() + "</Special_Values>".len();
            // PSD EUP dimap.xsd A_SPECIAL_VALUES declares xs:int for the index.
            for (lexical, expected) in [
                ("0", 0.0),
                ("+00017", 17.0),
                ("-0000", 0.0),
                (" \t-23\n", -23.0),
                ("65535", 65535.0),
                ("12<!--c-->3", 123.0),
                ("1<?pi?>7", 17.0),
                ("<!--c-->17", 17.0),
                ("17<!--c-->", 17.0),
                ("<![CDATA[1]]>7", 17.0),
                ("&#13;-23&#13;", -23.0),
                ("-2147483648", -2147483648.0),
                ("2147483647", 2147483647.0),
            ] {
                for (has_nodata, has_saturated) in
                    [(false, false), (true, false), (false, true), (true, true)]
                {
                    let mut records = String::new();
                    for (label, present) in [("NODATA", has_nodata), ("SATURATED", has_saturated)] {
                        if present {
                            records.push_str(&format!("<Special_Values><SPECIAL_VALUE_TEXT>{label}</SPECIAL_VALUE_TEXT><SPECIAL_VALUE_INDEX>{lexical}</SPECIAL_VALUE_INDEX></Special_Values>"));
                        }
                    }
                    let mut xml = original.clone();
                    xml.replace_range(start..end, &records);
                    fs::write(&path, xml).unwrap();
                    let product = Sentinel2Product::open(&safe.root).unwrap();
                    let view = product.open_band("B02", Some(10)).unwrap();
                    assert_eq!(view.metadata().nodata, has_nodata.then_some(expected));
                    assert_eq!(view.metadata().saturated, has_saturated.then_some(expected));
                }
            }
            for label in ["NODATA", "SATURATED"] {
                for lexical in [
                    "0.5",
                    "0<!--c-->.5",
                    "0<?pi?>.5",
                    "214748364<!--c-->8",
                    "-214748364<?pi?>9",
                    "17<x/>",
                    "<x>17</x>",
                    "1.0",
                    "1e2",
                    "NaN",
                    "INF",
                    "-inf",
                    "",
                    " ",
                    "1 2",
                    "+",
                    "--1",
                    "1_0",
                    "0x10",
                    "１２",
                    "\u{a0}1\u{a0}",
                    "2147483648",
                    "-2147483649",
                ] {
                    let records = format!("<Special_Values><SPECIAL_VALUE_TEXT>{label}</SPECIAL_VALUE_TEXT><SPECIAL_VALUE_INDEX>{lexical}</SPECIAL_VALUE_INDEX></Special_Values>");
                    let mut xml = original.clone();
                    xml.replace_range(start..end, &records);
                    fs::write(&path, xml).unwrap();
                    assert!(
                        matches!(
                            Sentinel2Product::open(&safe.root),
                            Err(Error::InvalidArgument(_))
                        ),
                        "{level:?} {label} {lexical:?}"
                    );
                }
                for second in ["0", "1"] {
                    let mut records = String::new();
                    for value in ["0", second] {
                        records.push_str(&format!("<Special_Values><SPECIAL_VALUE_TEXT>{label}</SPECIAL_VALUE_TEXT><SPECIAL_VALUE_INDEX>{value}</SPECIAL_VALUE_INDEX></Special_Values>"));
                    }
                    let mut xml = original.clone();
                    xml.replace_range(start..end, &records);
                    fs::write(&path, xml).unwrap();
                    assert!(matches!(
                        Sentinel2Product::open(&safe.root),
                        Err(Error::InvalidArgument(_))
                    ));
                }
            }
        }
    }

    #[test]
    fn optional_catalog_facts_preserve_dimensions_and_source_state() {
        for level in [Sentinel2Level::L1C, Sentinel2Level::L2A] {
            let mut safe = Safe::new("optional-facts", level);
            let index = if level == Sentinel2Level::L1C { 1 } else { 0 };
            safe.images[index].1 = "band_10m_plain.jp2";
            safe.write();
            // No admitted product omits these facts; exercise the record states
            // on a real source without widening product admission.
            for bits in 0..8 {
                let mut product = Sentinel2Product::open(&safe.root).unwrap();
                let epsg = (bits & 1 != 0).then_some(32619);
                let transform =
                    (bits & 2 != 0).then_some([300000.0, 10.0, 0.0, 4700040.0, 0.0, -10.0]);
                let quantification = (bits & 4 != 0).then_some(10000.0);
                product.epsg = epsg;
                product.grids[0].transform = transform;
                product.quantification = quantification;
                let ffi_source =
                    crate::ffi::assert_optional_metadata(&product, epsg, transform, quantification);
                let view = product.open_band("B02", Some(10)).unwrap();
                assert_eq!(product.epsg(), epsg);
                drop(product);
                let metadata = view.metadata();
                assert_eq!((metadata.width, metadata.height), (12, 6));
                assert_eq!(metadata.epsg, epsg);
                assert_eq!(metadata.transform, transform);
                assert_eq!(metadata.quantification, quantification);
                assert_eq!(
                    metadata.source_offset,
                    Sentinel2SourceOffset::Numeric(-1000.0)
                );
                assert_eq!(
                    metadata.conversion,
                    quantification.map(|_| Sentinel2Conversion {
                        scale: 0.0001,
                        offset: -0.1,
                    })
                );
                assert_eq!(view.source().info().width, 12);
                assert_eq!(ffi_source.info().width, 12);
                assert!(view.source().georeference().is_none());
            }
        }
    }

    #[test]
    fn embedded_georeference_compares_only_available_catalog_facts() {
        for level in [Sentinel2Level::L1C, Sentinel2Level::L2A] {
            let safe = Safe::new("optional-embedded", level);
            safe.write();
            let expected = [300000.0, 10.0, 0.0, 4700040.0, 0.0, -10.0];
            for bits in 0..4 {
                let mut product = Sentinel2Product::open(&safe.root).unwrap();
                product.epsg = (bits & 1 != 0).then_some(32619);
                product.grids[0].transform = (bits & 2 != 0).then_some(expected);
                let view = product.open_band("B02", Some(10)).unwrap();
                assert_eq!(view.metadata().epsg, (bits & 1 != 0).then_some(32619));
                assert_eq!(
                    view.metadata().transform,
                    (bits & 2 != 0).then_some(expected)
                );
                if bits & 1 != 0 {
                    product.epsg = Some(32620);
                    assert!(matches!(
                        product.open_band("B02", Some(10)),
                        Err(Error::InvalidArgument(_))
                    ));
                    product.epsg = Some(32619);
                }
                if bits & 2 != 0 {
                    product.grids[0].transform.as_mut().unwrap()[0] += 10.0;
                    assert!(matches!(
                        product.open_band("B02", Some(10)),
                        Err(Error::InvalidArgument(_))
                    ));
                }
                drop(product);
                let embedded = view.source().georeference().unwrap();
                assert_eq!(embedded.crs().unwrap().epsg(), Some(32619));
                assert_eq!(embedded.transform(), Some(expected));
                assert_eq!(embedded.pixel_interpretation(), PixelInterpretation::Area);
            }
        }
    }

    #[test]
    fn embedded_georeference_must_agree_with_the_tile() {
        for (label, mutate, expected) in [
            (
                "origin",
                (|safe: &mut Safe| safe.ulx = 300010.0) as fn(&mut Safe),
                "embeds transform",
            ),
            ("crs", |safe: &mut Safe| safe.epsg = 32620, "embeds CRS"),
            ("size", |safe: &mut Safe| safe.ncols_10 = 13, "is 12x6"),
        ] {
            let mut safe = Safe::new(label, Sentinel2Level::L1C);
            mutate(&mut safe);
            let product = Sentinel2Product::open(safe.write()).unwrap();
            assert!(
                message(product.open_band("B02", None)).contains(expected),
                "{label}"
            );
        }
        let mut safe = Safe::new("plain", Sentinel2Level::L1C);
        safe.images[1].1 = "band_10m_plain.jp2";
        let product = Sentinel2Product::open(safe.write()).unwrap();
        let view = product.open_band("B02", None).unwrap();
        assert!(view.source().georeference().is_none());
        assert_eq!(view.metadata().transform.unwrap()[0], 300000.0);
    }

    #[test]
    fn unsupported_products_and_bands_are_rejected() {
        type Case = (&'static str, fn(&mut Safe), &'static str);
        let cases: [Case; 6] = [
            ("baseline", |safe| safe.baseline = "03.01", "predates 04.00"),
            (
                "dtd",
                |safe| safe.prolog = "<!DOCTYPE x [<!ENTITY e \"v\">]>",
                "XML is invalid",
            ),
            (
                "special",
                |safe| {
                    safe.extra_characteristics =
                        "<Special_Values><SPECIAL_VALUE_TEXT>CLOUD</SPECIAL_VALUE_TEXT>\
                        <SPECIAL_VALUE_INDEX>1</SPECIAL_VALUE_INDEX></Special_Values>"
                            .into()
                },
                "special value CLOUD",
            ),
            (
                "duplicate",
                |safe| safe.images.push(("T_B02".into(), "")),
                "more than once",
            ),
            (
                "granules",
                |safe| safe.second_granule = true,
                "more than one granule",
            ),
            (
                "parent",
                |safe| safe.images.push(("../../../outside_B04".into(), "")),
                "not a plain relative path",
            ),
        ];
        for (label, mutate, expected) in cases {
            let mut safe = Safe::new(label, Sentinel2Level::L1C);
            mutate(&mut safe);
            let error = message(Sentinel2Product::open(safe.write()));
            assert!(error.contains(expected), "{label}: {error}");
        }

        let mut safe = Safe::new("offsets", Sentinel2Level::L1C);
        safe.offsets = false;
        let product = Sentinel2Product::open(safe.write()).unwrap();
        assert_eq!(
            product
                .open_band("B02", None)
                .unwrap()
                .metadata()
                .conversion,
            None
        );

        let mut safe = Safe::new("dtype", Sentinel2Level::L1C);
        safe.write();
        fs::copy(
            concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/tests/data/jpeg2000/geojp2_u8_c1.jp2"
            ),
            safe.root.join("GRANULE/G/IMG_DATA/T_B02.jp2"),
        )
        .unwrap();
        safe.images.clear();
        let product = Sentinel2Product::open(&safe.root).unwrap();
        assert!(message(product.open_band("B02", None)).contains("expected one UInt16 component"));
    }

    #[test]
    fn canonical_root_retains_non_utf8_filesystem_bytes() {
        use std::ffi::OsString;
        use std::os::unix::ffi::OsStringExt;

        for level in [Sentinel2Level::L1C, Sentinel2Level::L2A] {
            let safe = Safe::new("non-utf8-root", level);
            safe.write();
            let raw = safe
                .root
                .join(OsString::from_vec(b"raw-\xff.SAFE".to_vec()));
            fs::create_dir(&raw).unwrap();
            for name in [level.metadata_file(), "GRANULE"] {
                fs::rename(safe.root.join(name), raw.join(name)).unwrap();
            }
            let alias = safe.root.join("alias.SAFE");
            std::os::unix::fs::symlink(&raw, &alias).unwrap();
            for entry in [&alias, &alias.join(level.metadata_file())] {
                let product = Sentinel2Product::open(entry).unwrap();
                assert_eq!(product.root(), fs::canonicalize(&raw).unwrap());
                assert!(product.root().to_str().is_none());
                let view = product.open_band("B02", Some(10)).unwrap();
                drop(product);
                assert_eq!((view.metadata().width, view.metadata().height), (12, 6));
                assert_eq!(view.source().info().width, 12);
            }
        }
    }

    #[test]
    fn metadata_symlinks_retain_the_canonical_safe_root() {
        for level in [Sentinel2Level::L1C, Sentinel2Level::L2A] {
            for absolute in [false, true] {
                let safe = Safe::new("metadata-symlink", level);
                safe.write();
                let xml = safe.root.join(level.metadata_file());
                let target = safe.root.join("metadata/product.xml");
                fs::create_dir_all(target.parent().unwrap()).unwrap();
                fs::rename(&xml, &target).unwrap();
                let link = if absolute {
                    target.clone()
                } else {
                    PathBuf::from("metadata/product.xml")
                };
                std::os::unix::fs::symlink(link, &xml).unwrap();
                for entry in [&safe.root, &xml] {
                    let product = Sentinel2Product::open(entry).unwrap();
                    assert_eq!(product.root(), fs::canonicalize(&safe.root).unwrap());
                    let view = product.open_band("B02", Some(10)).unwrap();
                    drop(product);
                    assert_eq!((view.metadata().width, view.metadata().height), (12, 6));
                    assert_eq!(view.source().info().width, 12);
                }
            }
        }
    }

    #[test]
    fn bare_metadata_filenames_open_from_the_product_directory() {
        const CHILD_ROOT: &str = "CUGEO_RASTER_SENTINEL2_BARE_ROOT";
        const CHILD_LEVEL: &str = "CUGEO_RASTER_SENTINEL2_BARE_LEVEL";
        const NAME: &str =
            "sentinel2::tests::bare_metadata_filenames_open_from_the_product_directory";
        if let Some(expected_root) = std::env::var_os(CHILD_ROOT) {
            let (level, other) = match std::env::var(CHILD_LEVEL).unwrap().as_str() {
                "L1C" => (Sentinel2Level::L1C, Sentinel2Level::L2A),
                _ => (Sentinel2Level::L2A, Sentinel2Level::L1C),
            };
            let name = level.metadata_file();
            let products = [name.to_owned(), format!("./{name}"), ".".to_owned()]
                .map(|entry| Sentinel2Product::open(entry).unwrap());
            for product in &products {
                assert_eq!(product.root(), Path::new(&expected_root));
                assert_eq!(product.level(), level);
                assert_eq!(product.bands(), products[2].bands());
                assert_eq!(product.grids(), products[2].grids());
                let view = product.open_band("B02", Some(10)).unwrap();
                let reference = products[2].open_band("B02", Some(10)).unwrap();
                assert_eq!(view.metadata(), reference.metadata());
                assert_eq!((view.metadata().width, view.metadata().height), (12, 6));
            }
            let missing = Sentinel2Product::open(other.metadata_file()).err();
            assert!(matches!(missing, Some(Error::Io(_))), "{missing:?}");

            let outside = std::env::temp_dir().join(format!(
                "cugeo-raster-sentinel2-bare-outside-{}.xml",
                std::process::id()
            ));
            fs::rename(name, &outside).unwrap();
            std::os::unix::fs::symlink(&outside, name).unwrap();
            let escaped = Sentinel2Product::open(name).err();
            let _ = fs::remove_file(&outside);
            assert!(
                matches!(&escaped, Some(Error::InvalidArgument(message))
                    if message.contains("resolves outside the product")),
                "{escaped:?}"
            );
            return;
        }
        for level in [Sentinel2Level::L1C, Sentinel2Level::L2A] {
            let safe = Safe::new("bare-filename", level);
            safe.write();
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", NAME, "--test-threads=1"])
                .current_dir(&safe.root)
                .env(CHILD_ROOT, fs::canonicalize(&safe.root).unwrap())
                .env(CHILD_LEVEL, level.name())
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(
                output.status.success() && stdout.contains("test result: ok. 1 passed"),
                "{stdout}{}",
                String::from_utf8_lossy(&output.stderr)
            );
        }
    }

    #[test]
    fn symlinks_must_stay_inside_the_product() {
        let safe = Safe::new("symlink", Sentinel2Level::L1C);
        safe.write();
        let images = safe.root.join("GRANULE/G/IMG_DATA");
        let inside = images.join("T_B03.jp2");
        std::os::unix::fs::symlink(images.join("T_B02.jp2"), &inside).unwrap();
        let product = Sentinel2Product::open(&safe.root).unwrap();
        assert!(product.open_band("B03", None).is_ok());

        fs::remove_file(&inside).unwrap();
        let outside = std::env::temp_dir().join(format!(
            "cugeo-raster-sentinel2-outside-{}.jp2",
            std::process::id()
        ));
        fs::copy(Path::new(FIXTURES).join("band_10m.jp2"), &outside).unwrap();
        std::os::unix::fs::symlink(&outside, &inside).unwrap();
        let error = message(Sentinel2Product::open(&safe.root));
        let _ = fs::remove_file(&outside);
        assert!(error.contains("resolves outside the product"), "{error}");
    }

    #[test]
    fn spectral_band_names_follow_level_conventions() {
        assert_eq!(
            spectral_band("T19TCG_20260912T153711_B8A", Sentinel2Level::L1C),
            Some(("B8A", 0))
        );
        assert_eq!(
            spectral_band("T19TCG_20260912T153711_TCI", Sentinel2Level::L1C),
            None
        );
        assert_eq!(
            spectral_band("T31UDQ_20200624T104629_B02_20m", Sentinel2Level::L2A),
            Some(("B02", 20))
        );
        assert_eq!(
            spectral_band("T31UDQ_20200624T104629_SCL_20m", Sentinel2Level::L2A),
            None
        );
        assert_eq!(
            spectral_band("T31UDQ_20200624T104629_B02_30m", Sentinel2Level::L2A),
            None
        );
        assert_eq!(
            spectral_band("T31UDQ_20200624T104629_B02", Sentinel2Level::L2A),
            None
        );
    }

    #[test]
    fn baselines_parse_numerically() {
        assert_eq!(parse_baseline("05.12").unwrap(), (5, 12));
        assert!(parse_baseline("03.01").unwrap() < (4, 0));
        assert!(parse_baseline("5").is_err());
    }

    #[test]
    fn documents_with_a_dtd_are_rejected() {
        let xml = "<?xml version=\"1.0\"?><!DOCTYPE a [<!ENTITY x \"y\">]><a>&x;</a>";
        assert!(parse_document(xml).is_err());
    }

    #[test]
    fn metadata_nesting_is_admitted_to_the_shared_xml_depth_limit() {
        use crate::io::gdal_metadata::MAX_XML_DEPTH;
        for leaf in ["<a></a>", "<a/>"] {
            let nested = |depth: usize| {
                format!(
                    "{}{leaf}{}",
                    "<a>".repeat(depth - 1),
                    "</a>".repeat(depth - 1)
                )
            };
            let admitted = nested(MAX_XML_DEPTH);
            let document = parse_document(&admitted).unwrap();
            let deepest = document
                .descendants()
                .filter(|node| node.is_element())
                .map(|node| node.ancestors().filter(|node| node.is_element()).count())
                .max();
            assert_eq!(deepest, Some(MAX_XML_DEPTH), "{leaf}");
            for depth in [MAX_XML_DEPTH + 1, 1 << 20] {
                assert!(
                    matches!(
                        parse_document(&nested(depth)),
                        Err(Error::InvalidArgument(_))
                    ),
                    "{leaf} at {depth}"
                );
            }
        }
    }

    #[test]
    fn metadata_attributes_are_admitted_to_the_shared_xml_attribute_limit() {
        use crate::io::gdal_metadata::MAX_XML_ATTRIBUTES;
        let element = |attributes: usize| {
            let names: String = (0..attributes)
                .map(|index| format!(" n{index}='v'"))
                .collect::<Vec<String>>()
                .concat();
            format!("<a{names}><b{names}/></a>")
        };
        let admitted = element(MAX_XML_ATTRIBUTES);
        let document = parse_document(&admitted).unwrap();
        assert!(document
            .descendants()
            .filter(|node| node.is_element())
            .all(|node| node.attributes().count() == MAX_XML_ATTRIBUTES));
        for attributes in [MAX_XML_ATTRIBUTES + 1, 499_000] {
            assert!(
                matches!(
                    parse_document(&element(attributes)),
                    Err(Error::InvalidArgument(_))
                ),
                "{attributes}"
            );
        }
    }

    #[test]
    fn metadata_namespace_declarations_are_admitted_to_the_shared_xml_limit() {
        use crate::io::gdal_metadata::MAX_XML_NAMESPACES;
        let declarations = |count: usize| {
            let names: String = (0..count)
                .map(|index| format!("<b xmlns:n{index}='u{index}'/>"))
                .collect::<Vec<String>>()
                .concat();
            format!("<a>{names}</a>")
        };
        let admitted = declarations(MAX_XML_NAMESPACES);
        assert!(parse_document(&admitted).is_ok());
        for count in [MAX_XML_NAMESPACES + 1, 100_000] {
            assert!(
                matches!(
                    parse_document(&declarations(count)),
                    Err(Error::InvalidArgument(_))
                ),
                "{count}"
            );
        }
    }

    #[cfg(feature = "nvjpeg2k")]
    #[test]
    #[ignore = "requires CUDA and the grouped SAFE oracle"]
    fn common_grid_device_batch_matches_distinct_gdal_sources_and_repeated_planes() {
        use crate::jpeg2000_batch::{
            Jpeg2000BatchLayout, Jpeg2000BatchOptions, Jpeg2000BatchOutputSpec,
        };
        use crate::jpeg2000_pool::Pool;
        use crate::jpeg2000_prepared::Jpeg2000ScratchLimit;
        use crate::tiff::NativeSampleType;
        use std::ffi::{c_int, c_void};
        use std::ptr;

        extern "C" {
            fn cudaSetDevice(device: c_int) -> c_int;
            fn cudaStreamCreateWithFlags(stream: *mut *mut c_void, flags: u32) -> c_int;
            fn cudaStreamDestroy(stream: *mut c_void) -> c_int;
            fn cuCtxGetCurrent(context: *mut *mut c_void) -> c_int;
            fn cudaMalloc(output: *mut *mut c_void, bytes: usize) -> c_int;
            fn cudaFree(pointer: *mut c_void) -> c_int;
            fn cudaMemsetAsync(
                pointer: *mut c_void,
                byte: c_int,
                bytes: usize,
                stream: *mut c_void,
            ) -> c_int;
            fn cudaMemcpy(dst: *mut c_void, src: *const c_void, bytes: usize, kind: c_int)
                -> c_int;
        }

        let fixture =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/sentinel2_safe/SUBDATASETS");
        let packet: serde_json::Value =
            serde_json::from_slice(&std::fs::read(fixture.join("ORACLE.json")).unwrap()).unwrap();
        let expected = packet["products"]
            .as_array()
            .unwrap()
            .iter()
            .find(|level| level["level"] == "1C")
            .unwrap()["groups"]
            .as_array()
            .unwrap()
            .iter()
            .find(|group| group["selector"] == "20m")
            .unwrap();
        let dataset_width = expected["size"][0].as_u64().unwrap() as usize;
        let dataset_height = expected["size"][1].as_u64().unwrap() as usize;
        let band_tags = expected["band_tags"].as_array().unwrap();
        let pixels =
            std::fs::read(fixture.join(expected["samples"]["full"]["path"].as_str().unwrap()))
                .unwrap();
        let sample = |source, row, column| {
            let offset =
                2 * (source * dataset_width * dataset_height + row * dataset_width + column);
            u16::from_le_bytes(pixels[offset..offset + 2].try_into().unwrap())
        };
        let bands = ["B12", "B05", "B07", "B8A", "B06", "B11", "B12"];
        let expected_indexes: Vec<_> = bands
            .iter()
            .map(|name| {
                let tag = name.replace("B0", "B");
                band_tags
                    .iter()
                    .position(|band| band["BANDNAME"] == tag)
                    .unwrap()
            })
            .collect();
        let windows = [
            crate::Window::new(14, 2, 4, 3).unwrap(),
            crate::Window::new(20, 5, 4, 3).unwrap(),
        ];
        let window_samples = 12;
        let request_samples = window_samples * bands.len();
        let stride = request_samples + 9;
        let bytes = windows.len() * stride * 2;
        unsafe {
            assert_eq!(cudaSetDevice(0), 0);
            let mut context = ptr::null_mut();
            let mut stream = ptr::null_mut();
            let mut destination = ptr::null_mut();
            assert_eq!(cuCtxGetCurrent(&mut context), 0);
            assert_eq!(cudaStreamCreateWithFlags(&mut stream, 1), 0);
            assert_eq!(cudaMalloc(&mut destination, bytes), 0);
            assert_eq!(cudaMemsetAsync(destination, 0xa5, bytes, stream), 0);
            let options = Jpeg2000BatchOptions {
                context: context as usize,
                stream: stream as usize,
                max_compressed_bytes: 1 << 20,
                device_scratch: Jpeg2000ScratchLimit::Unknown,
                pinned_scratch: Jpeg2000ScratchLimit::Unknown,
                decoder_lanes: 0,
                arena_capacity_bytes: 0,
                native_capacity_bytes: 0,
            };
            let pool = Pool::try_resolve(None, options.context)
                .unwrap()
                .ok()
                .unwrap();
            let options = pool.config().unwrap().inherit(options).unwrap();
            let spec = Jpeg2000BatchOutputSpec::new(
                destination.cast(),
                windows.len(),
                4,
                3,
                bands.len(),
                NativeSampleType::U16,
                stride * 2,
                8,
                2,
                window_samples * 2,
                bytes,
                Jpeg2000BatchLayout::Bsq,
            )
            .unwrap();
            let mut pending = {
                let product = Sentinel2Product::open(fixture.join("L1C.SAFE")).unwrap();
                let group = product
                    .select_spectral_bands(&bands, Some(20), true)
                    .unwrap();
                let sources: Vec<_> = group
                    .sources
                    .iter()
                    .map(Sentinel2BandView::source)
                    .collect();
                crate::jpeg2000_batch::fail_gather_after(1, false);
                assert!(matches!(
                    pool.submit_bindings(
                        &sources,
                        crate::jpeg2000_batch::BatchSelection::Composite(&group.channels),
                        &windows,
                        spec,
                        options
                    ),
                    Err(Error::Cuda(_)),
                ));
                assert_eq!(pool.info().unwrap().pending_banks, 0);
                assert_eq!(pool.info().unwrap().leased_states, 0);
                let mut first_sample = 0u16;
                assert_eq!(
                    cudaMemcpy(
                        (&mut first_sample as *mut u16).cast(),
                        destination.cast_const(),
                        2,
                        2
                    ),
                    0
                );
                assert_eq!(
                    first_sample,
                    sample(expected_indexes[0], windows[0].y(), windows[0].x())
                );
                crate::jpeg2000_batch::fail_gather_after(1, true);
                let pending = pool
                    .submit_bindings(
                        &sources,
                        crate::jpeg2000_batch::BatchSelection::Composite(&group.channels),
                        &windows,
                        spec,
                        options,
                    )
                    .unwrap()
                    .pending()
                    .unwrap();
                assert_eq!(pool.info().unwrap().pending_banks, 1);
                pending
            };
            let receipt = pending.complete().unwrap();
            // B06 and B11 share one 32x16 tile per source; the other four
            // sources have 16x16 tiles and the first window crosses a tile edge.
            // The resource refusal restarts the operation after B12's first gather.
            let roi_decodes = 8 + 4 * windows.len();
            let tile_decodes = 2;
            assert_eq!(
                receipt.route,
                crate::jpeg2000_batch::Jpeg2000BatchRoute::Mixed
            );
            assert_eq!(receipt.decode_count, roi_decodes + tile_decodes);
            assert_eq!(receipt.requested_bytes, windows.len() * request_samples * 2);
            assert_eq!(receipt.output_bytes, receipt.requested_bytes);
            assert_eq!(
                receipt.device_to_device_bytes,
                receipt.output_bytes + windows.len() * window_samples * 2,
            );
            assert_eq!(
                receipt.host_to_device_bytes,
                windows.len() * (bands.len() + 1) * 16
            );
            assert_eq!(
                receipt.decoded_bytes,
                Some((roi_decodes * window_samples + tile_decodes * 32 * 16) * 2)
            );
            assert_eq!(receipt.reused_request_count, None);
            let mut actual = vec![0u16; bytes / 2];
            assert_eq!(
                cudaMemcpy(
                    actual.as_mut_ptr().cast(),
                    destination.cast_const(),
                    bytes,
                    2
                ),
                0
            );
            let mut reference = vec![0xa5a5u16; actual.len()];
            for (request, window) in windows.iter().enumerate() {
                for (channel, source) in expected_indexes.iter().enumerate() {
                    for row in 0..window.height() {
                        for column in 0..window.width() {
                            let value = sample(*source, window.y() + row, window.x() + column);
                            reference[request * stride
                                + channel * window_samples
                                + row * window.width()
                                + column] = value;
                        }
                    }
                }
            }
            assert_eq!(actual, reference);
            drop(pending);
            assert_eq!(cudaFree(destination), 0);
            assert_eq!(cudaStreamDestroy(stream), 0);
        }
    }

    #[test]
    fn affine_agreement_is_relative() {
        assert!(close(4_700_040.0, 4_700_040.000_000_001));
        assert!(!close(4_700_040.0, 4_700_040.01));
        assert!(close(0.0, 1e-10));
    }
}
