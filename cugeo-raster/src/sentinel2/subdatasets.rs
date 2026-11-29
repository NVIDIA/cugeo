// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::{
    band_id, CompositeSelection, ReaderSelection, Sentinel2AssetKind, Sentinel2BandMetadata,
    Sentinel2BandView, Sentinel2Grid, Sentinel2Level, Sentinel2Product, Sentinel2Reader,
    Sentinel2SourceOffset, TciSelection,
};
use crate::io::gdal_metadata::{text_pieces, TextPiece};
use crate::{Error, NativeSampleType, Result};
use roxmltree::Node;
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fmt;
use std::path::Path;
use std::str::FromStr;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Sentinel2SubdatasetSelector {
    Metres10 = 1,
    Metres20 = 2,
    Metres60 = 3,
    Tci = 4,
}

impl Sentinel2SubdatasetSelector {
    const NUMERIC: [Self; 3] = [Self::Metres10, Self::Metres20, Self::Metres60];

    fn name(self) -> &'static str {
        match self {
            Self::Metres10 => "10m",
            Self::Metres20 => "20m",
            Self::Metres60 => "60m",
            Self::Tci => "TCI",
        }
    }

    fn group(self, level: Sentinel2Level) -> (u32, &'static [&'static str]) {
        match (self, level) {
            (Self::Metres10, _) => (10, &["B04", "B03", "B02", "B08"]),
            (Self::Metres20, Sentinel2Level::L2A) => (
                20,
                &[
                    "B05", "B06", "B07", "B8A", "B11", "B12", "AOT", "CLD", "SCL", "SNW", "WVP",
                ],
            ),
            (Self::Metres20, _) => (20, &["B05", "B06", "B07", "B8A", "B11", "B12"]),
            (Self::Metres60, Sentinel2Level::L2A) => {
                (60, &["B01", "B09", "AOT", "CLD", "SCL", "SNW", "WVP"])
            }
            (Self::Metres60, _) => (60, &["B01", "B09", "B10"]),
            (Self::Tci, _) => (10, &TCI_BANDS),
        }
    }
}

impl FromStr for Sentinel2SubdatasetSelector {
    type Err = Error;

    fn from_str(name: &str) -> Result<Self> {
        match name {
            "10m" => Ok(Self::Metres10),
            "20m" => Ok(Self::Metres20),
            "60m" => Ok(Self::Metres60),
            "TCI" => Ok(Self::Tci),
            _ => Err(Error::Unsupported(
                "SAFE subdataset selector is unsupported".into(),
            )),
        }
    }
}

/// Typed SAFE selection. The owned path names the product XML in UTF-8.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sentinel2SubdatasetId {
    xml_path: String,
    level: Sentinel2Level,
    selector: Sentinel2SubdatasetSelector,
    epsg: u32,
}

impl Sentinel2SubdatasetId {
    /// Relative XML paths resolve at open time. Discovery returns absolute paths.
    pub fn new(
        xml_path: String,
        level: Sentinel2Level,
        selector: Sentinel2SubdatasetSelector,
        epsg: u32,
    ) -> Result<Self> {
        if xml_path.is_empty() || xml_path.contains('\0') {
            return Err(Error::InvalidArgument(
                "SAFE subdataset XML path must be nonempty without NUL".into(),
            ));
        }
        if xml_path.starts_with("/vsi")
            || ["https://", "http://", "s3://", "zip://", "file://"]
                .iter()
                .any(|prefix| xml_path.starts_with(prefix))
        {
            return Err(Error::Unsupported(
                "SAFE subdataset transport is unsupported".into(),
            ));
        }
        if level == Sentinel2Level::L1B || epsg == 0 {
            return Err(Error::Unsupported(
                "SAFE subdataset level or EPSG is unsupported".into(),
            ));
        }
        Ok(Self {
            xml_path,
            level,
            selector,
            epsg,
        })
    }

    pub fn xml_path(&self) -> &str {
        &self.xml_path
    }
    pub fn level(&self) -> Sentinel2Level {
        self.level
    }
    pub fn selector(&self) -> Sentinel2SubdatasetSelector {
        self.selector
    }
    pub fn epsg(&self) -> u32 {
        self.epsg
    }
}

impl FromStr for Sentinel2SubdatasetId {
    type Err = Error;

    fn from_str(name: &str) -> Result<Self> {
        let malformed = || Error::InvalidArgument("malformed SAFE subdataset identifier".into());
        let (level, remainder) = name.split_once(':').ok_or_else(malformed)?;
        let (path_and_selector, epsg) = remainder.rsplit_once(':').ok_or_else(malformed)?;
        let (path, selector) = path_and_selector.rsplit_once(':').ok_or_else(malformed)?;
        if path.is_empty() || name.contains('\0') {
            return Err(malformed());
        }
        let level = match level {
            "SENTINEL2_L1C" => Sentinel2Level::L1C,
            "SENTINEL2_L2A" => Sentinel2Level::L2A,
            _ => {
                return Err(Error::Unsupported(
                    "SAFE subdataset level is unsupported".into(),
                ))
            }
        };
        let epsg = epsg
            .strip_prefix("EPSG_")
            .filter(|value| {
                !value.starts_with('0') && value.bytes().all(|byte| byte.is_ascii_digit())
            })
            .and_then(|value| value.parse().ok())
            .ok_or_else(|| Error::Unsupported("SAFE subdataset EPSG is unsupported".into()))?;
        Self::new(path.into(), level, selector.parse()?, epsg)
    }
}

impl fmt::Display for Sentinel2SubdatasetId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let prefix = match self.level {
            Sentinel2Level::L1C => "SENTINEL2_L1C",
            Sentinel2Level::L2A => "SENTINEL2_L2A",
            Sentinel2Level::L1B => unreachable!("validated SAFE identifier"),
        };
        write!(
            f,
            "{prefix}:{}:{}:EPSG_{}",
            self.xml_path,
            self.selector.name(),
            self.epsg
        )
    }
}

fn source_tag_text<'a>(node: Node<'a, '_>, single: bool) -> Option<Cow<'a, str>> {
    let token = node.first_child().filter(Node::is_text)?;
    let xml_space = [' ', '\t', '\r', '\n'];
    let mut pieces = text_pieces(token);
    let (value, cdata) = match pieces.next()?.ok()? {
        TextPiece::Cdata(value) => (value, true),
        TextPiece::Data(text) => match text.trim_start_matches(xml_space) {
            "" => match pieces.next() {
                Some(Ok(TextPiece::Cdata(value))) => (value, true),
                _ => return None,
            },
            value => (value, false),
        },
    };
    if single
        && (token.next_sibling().is_some()
            || pieces.any(|piece| {
                !matches!(piece, Ok(TextPiece::Data(text))
                    if text.trim_start_matches(xml_space).is_empty())
            }))
    {
        return None;
    }
    if cdata || !value.contains('&') {
        return Some(Cow::Borrowed(value));
    }
    // Unescape references without losing literal carriage returns to XML newline normalization.
    let fragment = format!("<value>{}</value>", value.replace('\r', "&#13;"));
    roxmltree::Document::parse(&fragment)
        .ok()?
        .root_element()
        .text()
        .map(|value| Cow::Owned(value.to_owned()))
}

fn single_tag_text<'a>(node: Node<'a, '_>) -> Option<Cow<'a, str>> {
    source_tag_text(node, true)
}

fn simple<'a>(node: Node<'a, '_>) -> Option<&'a str> {
    (!node.children().any(|item| item.is_element()))
        .then(|| node.text())
        .flatten()
        .map(str::trim)
        .filter(|value| !value.is_empty())
}

pub(super) fn product_tags(
    root: Node<'_, '_>,
    info: Node<'_, '_>,
    characteristics: Node<'_, '_>,
    level: Sentinel2Level,
) -> BTreeMap<String, String> {
    fn child<'a, 'input>(parent: Node<'a, 'input>, name: &str) -> Option<Node<'a, 'input>> {
        parent.children().find(|item| item.has_tag_name(name))
    }
    fn fields(tags: &mut BTreeMap<String, String>, node: Node<'_, '_>, prefix: &str) {
        for field in node
            .children()
            .filter(|item| item.is_element() && item.attributes().len() == 0)
        {
            if let Some(value) = source_tag_text(field, false) {
                tags.insert(
                    format!("{prefix}{}", field.tag_name().name()),
                    value.into_owned(),
                );
            }
        }
    }

    let mut tags = BTreeMap::new();
    fields(&mut tags, info, "");
    for (index, datatake) in info
        .children()
        .filter(|item| item.has_tag_name("Datatake"))
        .enumerate()
    {
        let prefix = format!("DATATAKE_{}_", index + 1);
        if let Some(id) = datatake.attribute("datatakeIdentifier") {
            tags.insert(format!("{prefix}ID"), id.to_owned());
        }
        fields(&mut tags, datatake, &prefix);
    }
    for special in characteristics
        .children()
        .filter(|item| item.has_tag_name("Special_Values"))
    {
        if let (Some(label), Some(value)) = (
            child(special, "SPECIAL_VALUE_TEXT").and_then(single_tag_text),
            child(special, "SPECIAL_VALUE_INDEX").and_then(single_tag_text),
        ) {
            tags.insert(format!("SPECIAL_VALUE_{label}"), value.into_owned());
        }
    }
    if let Some(value) = child(characteristics, "QUANTIFICATION_VALUE").and_then(single_tag_text) {
        tags.insert("QUANTIFICATION_VALUE".into(), value.into_owned());
    }
    if let Some(value) = child(characteristics, "Reflectance_Conversion")
        .and_then(|record| child(record, "U"))
        .and_then(single_tag_text)
    {
        tags.insert("REFLECTANCE_CONVERSION_U".into(), value.into_owned());
    }
    if level == Sentinel2Level::L2A {
        if let Some(records) = child(characteristics, "QUANTIFICATION_VALUES_LIST") {
            for name in [
                "BOA_QUANTIFICATION_VALUE",
                "AOT_QUANTIFICATION_VALUE",
                "WVP_QUANTIFICATION_VALUE",
            ] {
                if let Some(record) = child(records, name) {
                    if let Some(value) = single_tag_text(record) {
                        tags.insert(name.to_owned(), value.into_owned());
                    }
                    if let Some(unit) = record.attribute("unit") {
                        tags.insert(format!("{name}_UNIT"), unit.to_owned());
                    }
                }
            }
        }
    }
    if let Some(band) = child(characteristics, "REFERENCE_BAND")
        .and_then(simple)
        .and_then(|text| text.parse::<usize>().ok())
        .and_then(|index| SPECTRAL_METADATA.get(index))
    {
        tags.insert("REFERENCE_BAND".into(), band.0.into());
    }
    if let Some(quality) = child(root, "Quality_Indicators_Info") {
        if let Some(value) = child(quality, "Cloud_Coverage_Assessment").and_then(single_tag_text) {
            tags.insert("CLOUD_COVERAGE_ASSESSMENT".into(), value.into_owned());
        }
        if let Some(record) = child(quality, "Technical_Quality_Assessment") {
            for name in [
                "DEGRADED_ANC_DATA_PERCENTAGE",
                "DEGRADED_MSI_DATA_PERCENTAGE",
            ] {
                if let Some(value) = child(record, name).and_then(single_tag_text) {
                    tags.insert(name.into(), value.into_owned());
                }
            }
        }
        if let Some(inspections) = child(quality, "Quality_Control_Checks")
            .and_then(|checks| child(checks, "Quality_Inspections"))
        {
            for check in inspections.children().filter(|item| item.is_element()) {
                if check.attributes().len() > 1 {
                    continue;
                }
                if let Some(value) = source_tag_text(check, false) {
                    let key = check
                        .attributes()
                        .next()
                        .map_or(check.tag_name().name(), |attr| attr.value());
                    tags.insert(key.into(), value.into_owned());
                }
            }
        }
        if let Some(content) = child(quality, "Image_Content_QI") {
            fields(&mut tags, content, "");
        }
    }
    tags
}

pub(super) fn band_source_tags(
    characteristics: Node<'_, '_>,
    offsets: (&str, &str),
) -> [BTreeMap<String, String>; 13] {
    fn index(node: Node<'_, '_>, attribute: &str) -> Option<usize> {
        node.attribute(attribute)?
            .parse::<usize>()
            .ok()
            .filter(|&value| value < 13)
    }

    let mut tags = std::array::from_fn(|_| BTreeMap::new());
    let reflectance = characteristics
        .children()
        .find(|item| item.has_tag_name("Reflectance_Conversion"));
    if let Some(list) = reflectance.and_then(|record| {
        record
            .children()
            .find(|item| item.has_tag_name("Solar_Irradiance_List"))
    }) {
        for value in list
            .children()
            .filter(|item| item.has_tag_name("SOLAR_IRRADIANCE"))
        {
            if let (Some(index), Some(irradiance), Some(unit)) = (
                index(value, "bandId"),
                single_tag_text(value),
                value.attribute("unit"),
            ) {
                tags[index].insert("SOLAR_IRRADIANCE".into(), irradiance.into_owned());
                tags[index].insert(
                    "SOLAR_IRRADIANCE_UNIT".into(),
                    unit.replace('²', "2").replace('µ', "u"),
                );
            }
        }
    }
    if let Some(list) = characteristics
        .children()
        .find(|item| item.has_tag_name(offsets.0))
    {
        for value in list.children().filter(|item| item.has_tag_name(offsets.1)) {
            if let (Some(index), Some(text)) = (index(value, "band_id"), single_tag_text(value)) {
                tags[index].insert(offsets.1.into(), text.into_owned());
            }
        }
    }
    tags
}

const SPECTRAL_METADATA: [(&str, &str, &str); 13] = [
    ("B1", "443", "20"),
    ("B2", "490", "65"),
    ("B3", "560", "35"),
    ("B4", "665", "30"),
    ("B5", "705", "15"),
    ("B6", "740", "15"),
    ("B7", "783", "20"),
    ("B8", "842", "115"),
    ("B8A", "865", "20"),
    ("B9", "945", "20"),
    ("B10", "1375", "30"),
    ("B11", "1610", "90"),
    ("B12", "2190", "180"),
];

const TCI_BANDS: [&str; 3] = ["B04", "B03", "B02"];

fn auxiliary_band(name: &str) -> Option<(Sentinel2AssetKind, &'static str)> {
    use Sentinel2AssetKind::*;
    match name {
        "AOT" => Some((Aot, "AOT, Aerosol Optical Thickness map (at 550nm)")),
        "CLD" => Some((CloudProbability, "CLD, Raster mask values range from 0 for high confidence clear sky to 100 for high confidence cloudy")),
        "SCL" => Some((Scl, "SCL, Scene Classification")),
        "SNW" => Some((SnowProbability, "SNW, Raster mask values range from 0 for high confidence NO snow/ice to 100 for high confidence snow/ice")),
        "WVP" => Some((Wvp, "WVP, Scene-average Water Vapour map")),
        _ => None,
    }
}

pub struct Sentinel2Subdataset {
    product: Sentinel2Product,
    grid: Sentinel2Grid,
    bands: &'static [&'static str],
    selector: Sentinel2SubdatasetSelector,
}

impl Sentinel2Subdataset {
    /// Open group metadata without opening any referenced JP2.
    pub fn open(id: &Sentinel2SubdatasetId) -> Result<Self> {
        let path = Path::new(id.xml_path());
        if ![Sentinel2Level::L1C, Sentinel2Level::L2A]
            .iter()
            .any(|level| {
                path.file_name()
                    .is_some_and(|name| name == level.metadata_file())
            })
        {
            return Err(Error::Unsupported(
                "SAFE subdataset requires product XML".into(),
            ));
        }
        let product = Sentinel2Product::open(path)?;
        if product.level() != id.level() || product.epsg() != Some(id.epsg()) {
            return Err(Error::InvalidArgument(
                "SAFE subdataset level or EPSG disagrees with the product".into(),
            ));
        }
        let selector = id.selector();
        let (resolution, bands) = selector.group(product.level());
        if !product.group_referenced(selector, resolution, bands) {
            return Err(Error::InvalidArgument(
                "SAFE product does not reference all required subdataset components".into(),
            ));
        }
        let grid = product
            .grids()
            .iter()
            .find(|grid| grid.resolution_metres == resolution)
            .cloned()
            .ok_or_else(|| Error::InvalidArgument("SAFE subdataset grid is absent".into()))?;
        Ok(Self {
            product,
            grid,
            bands,
            selector,
        })
    }

    /// Retain the selected one-based indexes in their requested order.
    /// Opening a subset binds only the sources needed by that subset.
    pub fn open_bands(&self, indexes: &[usize]) -> Result<Sentinel2Reader> {
        if self.selector == Sentinel2SubdatasetSelector::Tci {
            if indexes.is_empty() || indexes.iter().any(|i| !(1..=TCI_BANDS.len()).contains(i)) {
                return Err(Error::InvalidArgument(
                    "SAFE TCI indexes are empty or out of range".into(),
                ));
            }
            let mut channels = crate::tiff::writer_session::writer_vec(indexes.len())?;
            for &index in indexes {
                channels.push(index as u32)?;
            }
            let source = self.product.open_asset(Sentinel2AssetKind::Tci, Some(10))?;
            let bands = TCI_BANDS.map(|name| Sentinel2BandMetadata {
                name,
                band_id: Some(band_id(name)),
                resolution_metres: 10,
                epsg: self.product.epsg(),
                width: self.grid.width,
                height: self.grid.height,
                transform: self.grid.transform,
                quantification: None,
                source_offset: Sentinel2SourceOffset::Absent,
                conversion: None,
                nodata: None,
                saturated: None,
                pixel_interpretation: self.product.pixel_interpretation,
            });
            return Ok(Sentinel2Reader(ReaderSelection::Tci(crate::ffi::try_box(
                TciSelection {
                    source,
                    bands,
                    indexes: channels,
                },
            )?)));
        }
        let mut names = crate::tiff::writer_session::writer_vec(indexes.len())?;
        for &index in indexes {
            let name = index
                .checked_sub(1)
                .and_then(|offset| self.bands.get(offset))
                .ok_or_else(|| Error::InvalidArgument("SAFE band index is out of range".into()))?;
            names.push(*name)?;
        }
        if names.is_empty() {
            return Err(Error::InvalidArgument(
                "SAFE band selection is empty".into(),
            ));
        }
        let mut sources: crate::tiff::writer_session::WriterVec<Sentinel2BandView> =
            crate::tiff::writer_session::writer_vec(self.bands.len().min(names.len()))?;
        let mut channels = crate::tiff::writer_session::writer_vec(names.len())?;
        for name in names {
            let channel = match sources
                .iter()
                .position(|source| source.metadata().name == name)
            {
                Some(index) => index,
                None => {
                    let index = sources.len();
                    let resolution = self.grid.resolution_metres;
                    let source = if let Some((kind, _)) = auxiliary_band(name) {
                        let asset = self.product.open_auxiliary(kind, Some(resolution), false)?;
                        let metadata = Sentinel2BandMetadata {
                            name,
                            band_id: None,
                            resolution_metres: resolution,
                            epsg: Some(asset.epsg()),
                            width: self.grid.width,
                            height: self.grid.height,
                            transform: self.grid.transform,
                            quantification: asset.quantification(),
                            source_offset: Sentinel2SourceOffset::NotApplicable,
                            conversion: None,
                            nodata: asset.nodata().map(f64::from),
                            saturated: None,
                            pixel_interpretation: self.product.pixel_interpretation,
                        };
                        Sentinel2BandView {
                            source: asset.into_source(),
                            metadata,
                        }
                    } else {
                        let descriptor = self.product.band_descriptor(name, Some(resolution))?;
                        self.product.open_selected_band(descriptor, &self.grid)?
                    };
                    sources.push(source)?;
                    index
                }
            };
            channels.push(channel)?;
        }
        Ok(Sentinel2Reader(ReaderSelection::Composite(
            CompositeSelection { sources, channels },
        )))
    }

    pub fn epsg(&self) -> u32 {
        self.product.epsg().unwrap()
    }

    pub fn level(&self) -> Sentinel2Level {
        self.product.level()
    }

    /// Validated processing baseline from the group's product metadata.
    pub fn processing_baseline(&self) -> &str {
        self.product.processing_baseline()
    }

    /// Copy the group's dataset and band metadata into an owned catalog.
    pub fn metadata(&self) -> Result<crate::io::MetadataCatalog> {
        self.metadata_catalog()?.into_unscoped()
    }

    pub(crate) fn metadata_catalog(&self) -> Result<crate::io::catalog::GuardedCatalog> {
        use crate::io::{
            catalog::GuardedCatalog, MetadataAvailability, MetadataOrigin, MetadataValue,
        };
        use crate::tiff::writer_session::{writer_format, GuardedString};
        let mut catalog = GuardedCatalog::new(self.bands.len())?;
        for (key, value) in self.product.source_metadata() {
            let value = if key == "PROCESSING_BASELINE" {
                self.product.group_baseline_tag.as_ref().unwrap_or(value)
            } else {
                value
            };
            self.product
                .set_source_tag(&mut catalog, None, key, value)?;
        }
        for (index, &name) in self.bands.iter().enumerate() {
            if let Some((_, description)) = auxiliary_band(name) {
                catalog.band_text(
                    index,
                    false,
                    MetadataValue::Present(GuardedString::from_bytes(writer_format(
                        format_args!("{description}"),
                    )?)?),
                )?;
                catalog.set(Some(index), "", "BANDNAME", name)?;
                continue;
            }
            let physical_index = band_id(name) as usize;
            let spectrum = &SPECTRAL_METADATA[physical_index];
            let description = GuardedString::from_bytes(writer_format(format_args!(
                "{}, central wavelength {} nm",
                spectrum.0, spectrum.1,
            ))?)?;
            catalog.band_text(index, false, MetadataValue::Present(description))?;
            for (key, value) in [
                ("BANDNAME", spectrum.0),
                ("BANDWIDTH", spectrum.2),
                ("BANDWIDTH_UNIT", "nm"),
                ("WAVELENGTH", spectrum.1),
                ("WAVELENGTH_UNIT", "nm"),
            ] {
                catalog.set(Some(index), "", key, value)?;
            }
            for (key, value) in &self.product.band_source_tags[physical_index] {
                self.product
                    .set_source_tag(&mut catalog, Some(index), key, value)?;
            }
        }
        catalog.set_origins(|_| true, MetadataOrigin::SafeProduct);
        catalog.set_discovery(MetadataAvailability::Unavailable);
        Ok(catalog)
    }

    pub fn grid(&self) -> &Sentinel2Grid {
        &self.grid
    }
    pub fn bands(&self) -> &[&str] {
        self.bands
    }

    pub fn sample_type(&self) -> NativeSampleType {
        if self.selector == Sentinel2SubdatasetSelector::Tci {
            NativeSampleType::U8
        } else {
            NativeSampleType::U16
        }
    }
}

impl Sentinel2Product {
    /// Discover supported numeric groups in resolution order, then true color.
    pub fn subdatasets(&self) -> Result<Vec<Sentinel2SubdatasetId>> {
        let Some(epsg) = self.epsg() else {
            return Ok(Vec::new());
        };
        let path = self.root().join(self.level().metadata_file());
        let path = path
            .to_str()
            .ok_or_else(|| Error::InvalidArgument("SAFE product XML path is not UTF-8".into()))?;
        let selectors = Sentinel2SubdatasetSelector::NUMERIC
            .into_iter()
            .chain([Sentinel2SubdatasetSelector::Tci]);
        let mut identifiers = Vec::with_capacity(4);
        for selector in selectors {
            let (resolution, names) = selector.group(self.level());
            if self
                .grids()
                .iter()
                .any(|grid| grid.resolution_metres == resolution)
                && self.group_referenced(selector, resolution, names)
            {
                identifiers.push(Sentinel2SubdatasetId::new(
                    path.into(),
                    self.level(),
                    selector,
                    epsg,
                )?);
            }
        }
        Ok(identifiers)
    }

    fn group_referenced(
        &self,
        selector: Sentinel2SubdatasetSelector,
        resolution: u32,
        names: &[&str],
    ) -> bool {
        let has_asset = |kind| {
            self.assets()
                .iter()
                .any(|asset| asset.kind == kind && asset.resolution_metres == resolution)
        };
        if selector == Sentinel2SubdatasetSelector::Tci {
            return has_asset(Sentinel2AssetKind::Tci);
        }
        self.level() == Sentinel2Level::L1C
            || names.iter().all(|name| {
                if let Some((kind, _)) = auxiliary_band(name) {
                    has_asset(kind)
                } else {
                    self.bands()
                        .iter()
                        .any(|band| band.name == *name && band.resolution_metres == resolution)
                }
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "nvjpeg2k")]
    #[test]
    #[ignore = "requires CUDA/nvJPEG2000; tools/test-jpeg2000-direct.sh"]
    fn l2a_typed_group_reads_repeated_classification_after_close() {
        use crate::codec_test_support::{cuda_ok, DeviceAllocation, TestStream};
        use crate::cuda::{Jpeg2000BatchLayout, Jpeg2000BatchOptions, Jpeg2000BatchOutputSpec};
        use crate::{Jpeg2000ScratchLimit, NativeSampleType, Window};
        use std::ffi::{c_int, c_void};

        extern "C" {
            fn cudaMemsetAsync(
                output: *mut c_void,
                value: c_int,
                bytes: usize,
                stream: *mut c_void,
            ) -> c_int;
        }

        let fixture = Path::new("tests/data/sentinel2_safe/SUBDATASETS");
        let product = Sentinel2Product::open(fixture.join("L2A.SAFE")).unwrap();
        let ids = product.subdatasets().unwrap();
        let id = ids
            .iter()
            .find(|id| id.selector() == Sentinel2SubdatasetSelector::Metres20)
            .unwrap();
        drop(product);
        let group = Sentinel2Subdataset::open(id).unwrap();
        let indexes = [9, 1, 7, 9, 11];
        let reader = group.open_bands(&indexes).unwrap();
        assert_eq!(reader.bands().next().unwrap().name, "SCL");
        assert_eq!(reader.bands().nth(2).unwrap().quantification, Some(1000.0));
        drop(group);

        let pixels = std::fs::read(fixture.join("PIXELS/L2A/20m/full.raw")).unwrap();
        let (image_width, image_height) = (192, 96);
        assert_eq!(pixels.len(), image_width * image_height * 11 * 2);
        let window = Window::new(9, 5, 7, 3).unwrap();
        let plane_bytes = window.width() * window.height() * 2;
        let requested = indexes.len() * plane_bytes;
        let stream = TestStream::non_blocking();
        let context = crate::cuda::current_context().unwrap();
        let storage = DeviceAllocation::new(requested + 16);
        cuda_ok(
            unsafe { cudaMemsetAsync(storage.pointer, 0xa5, storage.bytes, stream.0) },
            "initialize SAFE output",
        );
        let output = Jpeg2000BatchOutputSpec::new(
            storage.pointer.cast(),
            1,
            window.width(),
            window.height(),
            indexes.len(),
            NativeSampleType::U16,
            storage.bytes,
            window.width() * 2,
            2,
            plane_bytes,
            storage.bytes,
            Jpeg2000BatchLayout::Bsq,
        )
        .unwrap();
        let options = Jpeg2000BatchOptions {
            context,
            stream: stream.raw(),
            max_compressed_bytes: 1 << 20,
            device_scratch: Jpeg2000ScratchLimit::Unknown,
            pinned_scratch: Jpeg2000ScratchLimit::Unknown,
            decoder_lanes: 0,
            arena_capacity_bytes: 0,
            native_capacity_bytes: 0,
        };
        let receipt = unsafe { reader.read_many(&[window], output, options, None) }.unwrap();
        drop(reader);
        assert_eq!(receipt.requested_bytes, requested);
        let mut actual = vec![0; storage.bytes];
        storage.copy_to(&mut actual);
        for (channel, &index) in indexes.iter().enumerate() {
            for row in 0..window.height() {
                let source =
                    ((index - 1) * image_height + window.y() + row) * image_width + window.x();
                let destination = channel * plane_bytes + row * window.width() * 2;
                assert_eq!(
                    &actual[destination..destination + window.width() * 2],
                    &pixels[source * 2..(source + window.width()) * 2],
                    "group band {index}, row {row}"
                );
            }
        }
        assert_eq!(&actual[requested..], &[0xa5; 16]);
    }

    #[test]
    fn right_split_preserves_literal_colons_spaces_quotes_and_percent() {
        let expected = r#"SENTINEL2_L1C:/abs/a: b%20"/MTD_MSIL1C.xml:20m:EPSG_32631"#;
        let id: Sentinel2SubdatasetId = expected.parse().unwrap();
        assert_eq!(id.xml_path(), r#"/abs/a: b%20"/MTD_MSIL1C.xml"#);
        assert_eq!(id.level(), Sentinel2Level::L1C);
        assert_eq!(id.selector(), Sentinel2SubdatasetSelector::Metres20);
        assert_eq!(id.epsg(), 32631);
        assert_eq!(id.to_string(), expected);
    }

    #[test]
    fn canonical_identifier_errors_distinguish_invalid_structure_and_unsupported_meaning() {
        for name in [
            "SENTINEL2_L1C:file:20m",
            "SENTINEL2_L1C::20m:EPSG_32631",
            "SENTINEL2_L1C:fi\0le:20m:EPSG_32631",
        ] {
            assert!(matches!(
                name.parse::<Sentinel2SubdatasetId>(),
                Err(Error::InvalidArgument(_))
            ));
        }
        for name in [
            "sentinel2_l1c:file:20m:EPSG_32631",
            "SENTINEL2_L1C:file:20metres:EPSG_32631",
            "SENTINEL2_L1C:file:20:EPSG_32631",
            "SENTINEL2_L1C:file:20m:EPSG_032631",
            "SENTINEL2_L1C:file:20m:EPSG_+32631",
            "SENTINEL2_L1C:file:20m:EPSG_4294967296",
            "SENTINEL2_L1C:/vsizip/n.zip/file:20m:EPSG_32631",
        ] {
            assert!(matches!(
                name.parse::<Sentinel2SubdatasetId>(),
                Err(Error::Unsupported(_))
            ));
        }
    }

    #[test]
    fn discovery_and_typed_reopen_preserve_gdal_groups() {
        let fixture =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/sentinel2_safe/SUBDATASETS");
        let path = fixture.join("L1C.SAFE");
        let xml = path.join("MTD_MSIL1C.xml");
        let directory = Sentinel2Product::open(&path)
            .unwrap()
            .subdatasets()
            .unwrap();
        assert_eq!(
            directory,
            Sentinel2Product::open(&xml).unwrap().subdatasets().unwrap()
        );
        let value: serde_json::Value =
            serde_json::from_slice(&std::fs::read(fixture.join("ORACLE.json")).unwrap()).unwrap();
        let l1c = value["products"]
            .as_array()
            .unwrap()
            .iter()
            .find(|product| product["level"] == "1C")
            .unwrap();
        let groups = l1c["groups"].as_array().unwrap();
        assert_eq!(directory.len(), groups.len());
        for (id, expected) in directory.iter().zip(groups) {
            assert_eq!(Path::new(id.xml_path()), xml);
            assert_eq!(id.selector().name(), expected["selector"]);
            let selected = Sentinel2Subdataset::open(id).unwrap();
            let band_tags = expected["band_tags"].as_array().unwrap();
            assert_eq!(selected.bands().len(), band_tags.len());
            for (name, tags) in selected.bands().iter().zip(band_tags) {
                assert_eq!(name.replace("B0", "B"), tags["BANDNAME"]);
            }
            assert_eq!(selected.grid().width as u64, expected["size"][0]);
            assert_eq!(selected.grid().height as u64, expected["size"][1]);
        }
        let mut wrong = directory[0].clone();
        wrong.epsg += 1;
        assert!(matches!(
            Sentinel2Subdataset::open(&wrong),
            Err(Error::InvalidArgument(_))
        ));
    }
}
