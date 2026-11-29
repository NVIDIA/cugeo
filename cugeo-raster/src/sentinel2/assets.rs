// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::{
    element, elements, finite, missing, number, open_referenced_source, optional_element,
    resolve_contained, text, validate_relative_reference, validate_source_grid, Sentinel2Grid,
    Sentinel2Level, Sentinel2Product,
};
use crate::{DataType, Error, Jpeg2000Source, Result};
use roxmltree::Node;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

pub(super) type AssetReference = (Sentinel2AssetKind, u32, PathBuf);

/// Non-spectral imagery identified by the compact SAFE metadata.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u32)]
pub enum Sentinel2AssetKind {
    Tci = 1,
    Scl = 2,
    CloudProbability = 3,
    SnowProbability = 4,
    Aot = 5,
    Wvp = 6,
}

impl Sentinel2AssetKind {
    fn resolutions(self, level: Sentinel2Level) -> &'static [u32] {
        match (self, level) {
            (Self::Tci, Sentinel2Level::L1C) => &[10],
            (Self::Tci, Sentinel2Level::L2A) => &[10, 20, 60],
            (_, Sentinel2Level::L2A) => &[20, 60],
            _ => &[],
        }
    }
    fn sample_profile(self) -> (usize, DataType) {
        match self {
            Self::Tci => (3, DataType::U8),
            Self::Aot | Self::Wvp => (1, DataType::U16),
            _ => (1, DataType::U8),
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Tci => "TCI",
            Self::Scl => "SCL",
            Self::CloudProbability => "CLD",
            Self::SnowProbability => "SNW",
            Self::Aot => "AOT",
            Self::Wvp => "WVP",
        }
    }
}

/// A stored auxiliary image identity. Presence records the catalog-open observation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sentinel2AssetDescriptor {
    pub kind: Sentinel2AssetKind,
    pub resolution_metres: u32,
    pub relative_path: PathBuf,
    pub present: bool,
}

/// One retained auxiliary source and its product-declared native grid.
pub struct Sentinel2AssetView {
    source: Jpeg2000Source,
    kind: Sentinel2AssetKind,
    grid: Sentinel2Grid,
    epsg: u32,
    nodata: Option<u8>,
    units: Option<String>,
    quantification: Option<f64>,
    classes: BTreeMap<u8, String>,
}

impl Sentinel2AssetView {
    pub const fn kind(&self) -> Sentinel2AssetKind {
        self.kind
    }

    pub const fn grid(&self) -> &Sentinel2Grid {
        &self.grid
    }

    pub const fn epsg(&self) -> u32 {
        self.epsg
    }

    pub const fn nodata(&self) -> Option<u8> {
        self.nodata
    }

    pub fn units(&self) -> Option<&str> {
        self.units.as_deref()
    }

    pub const fn quantification(&self) -> Option<f64> {
        self.quantification
    }

    pub fn classes(&self) -> &BTreeMap<u8, String> {
        &self.classes
    }

    pub(crate) fn into_source(self) -> Jpeg2000Source {
        self.source
    }

    pub fn source(&self) -> &Jpeg2000Source {
        &self.source
    }
}

impl Sentinel2Product {
    pub fn assets(&self) -> &[Sentinel2AssetDescriptor] {
        &self.assets
    }

    /// Open the requested auxiliary kind on a stored grid. An omitted
    /// resolution requires exactly one referenced grid for the kind.
    pub fn open_asset(
        &self,
        kind: Sentinel2AssetKind,
        resolution_metres: Option<u32>,
    ) -> Result<Sentinel2AssetView> {
        self.open_auxiliary(kind, resolution_metres, true)
    }

    pub(super) fn open_auxiliary(
        &self,
        kind: Sentinel2AssetKind,
        resolution_metres: Option<u32>,
        require_scene_classes: bool,
    ) -> Result<Sentinel2AssetView> {
        let allowed = kind.resolutions(self.level);
        if allowed.is_empty() || resolution_metres.is_some_and(|value| !allowed.contains(&value)) {
            return Err(Error::Unsupported(
                "Sentinel-2 auxiliary asset or resolution is unsupported".into(),
            ));
        }
        let mut matches = self.assets.iter().filter(|asset| {
            asset.kind == kind && resolution_metres.is_none_or(|v| asset.resolution_metres == v)
        });
        let asset = matches.next().ok_or_else(|| {
            Error::InvalidArgument(
                "Sentinel-2 product does not reference this auxiliary asset".into(),
            )
        })?;
        if matches.next().is_some() {
            return Err(Error::InvalidArgument(
                "Sentinel-2 auxiliary asset has several stored grids; select a resolution".into(),
            ));
        }
        if !asset.present {
            return Err(missing(&asset.relative_path.display().to_string()));
        }
        let grid = self
            .grids
            .iter()
            .find(|g| g.resolution_metres == asset.resolution_metres)
            .ok_or_else(|| {
                Error::Internal("validated Sentinel-2 auxiliary grid disappeared".into())
            })?;
        let classes = if kind == Sentinel2AssetKind::Scl {
            self.asset_semantics.scl.clone()
        } else {
            BTreeMap::new()
        };
        let nodata = classes
            .iter()
            .find_map(|(&index, label)| (label == "SC_NODATA").then_some(index));
        if require_scene_classes && kind == Sentinel2AssetKind::Scl && nodata.is_none() {
            return Err(Error::InvalidArgument(
                "SAFE scene classification metadata is absent".into(),
            ));
        }
        let calibration = match kind {
            Sentinel2AssetKind::Aot => self.asset_semantics.aot.as_ref(),
            Sentinel2AssetKind::Wvp => self.asset_semantics.wvp.as_ref(),
            _ => None,
        };
        let (quantification, units) = if matches!(
            kind,
            Sentinel2AssetKind::CloudProbability | Sentinel2AssetKind::SnowProbability
        ) {
            (None, Some("%".to_owned()))
        } else {
            (
                calibration.map(|(value, _)| *value),
                calibration.and_then(|(_, units)| units.clone()),
            )
        };
        let mut source = open_referenced_source(&self.root, &asset.relative_path)?;
        let info = source.info();
        let (components, dtype) = kind.sample_profile();
        if (info.components, info.dtype) != (components, dtype)
            || (kind == Sentinel2AssetKind::Tci && info.precision != 8)
        {
            return Err(Error::Unsupported(format!(
                "SAFE {} JPEG2000 components or sample precision are unsupported",
                kind.name(),
            )));
        }
        validate_source_grid(
            &source,
            kind.name(),
            grid,
            self.epsg,
            self.pixel_interpretation,
        )?;
        source.native_grid_only = true;
        let epsg = self
            .epsg
            .ok_or_else(|| Error::Internal("validated SAFE asset CRS disappeared".into()))?;
        Ok(Sentinel2AssetView {
            source,
            kind,
            grid: grid.clone(),
            epsg,
            nodata,
            units,
            quantification,
            classes,
        })
    }
}

pub(super) fn image_reference(
    parts: &[&str],
    level: Sentinel2Level,
) -> Result<Option<(Sentinel2AssetKind, u32)>> {
    let stem = parts[parts.len() - 1];
    if level == Sentinel2Level::L1C && stem.ends_with("_TCI") {
        if parts.len() != 4 {
            return Err(Error::InvalidArgument(
                "Sentinel-2 L1C TCI reference has a subdirectory".into(),
            ));
        }
        validate_relative_reference(&parts.iter().collect::<PathBuf>())?;
        return Ok(Some((Sentinel2AssetKind::Tci, 10)));
    }
    if level != Sentinel2Level::L2A {
        return Ok(None);
    }
    let Some((asset, spacing)) = stem.rsplit_once('_') else {
        return Ok(None);
    };
    let kind = [
        Sentinel2AssetKind::Tci,
        Sentinel2AssetKind::Scl,
        Sentinel2AssetKind::Aot,
        Sentinel2AssetKind::Wvp,
    ]
    .into_iter()
    .find(|kind| {
        asset
            .rsplit_once('_')
            .is_some_and(|(_, suffix)| suffix == kind.name())
    });
    let Some(kind) = kind else {
        return Ok(None);
    };
    let resolution = parse_resolution(spacing)?;
    if parts.len() != 5 || parts[3].strip_prefix('R') != Some(spacing) {
        return Err(Error::InvalidArgument(
            "Sentinel-2 auxiliary directory and filename resolutions disagree".into(),
        ));
    }
    validate_relative_reference(&parts.iter().collect::<PathBuf>())?;
    Ok(kind
        .resolutions(level)
        .contains(&resolution)
        .then_some((kind, resolution)))
}

fn parse_resolution(value: &str) -> Result<u32> {
    value
        .strip_suffix('m')
        .and_then(|value| value.parse().ok())
        .ok_or_else(|| Error::InvalidArgument("Sentinel-2 auxiliary resolution is invalid".into()))
}

pub(super) fn mask_references(
    root: Node<'_, '_>,
    granule: &str,
    level: Sentinel2Level,
) -> Result<Vec<AssetReference>> {
    let mut references = Vec::new();
    if level != Sentinel2Level::L2A {
        return Ok(references);
    }
    let Some(quality) = optional_element(root, "Quality_Indicators_Info")? else {
        return Ok(references);
    };
    let Some(pixels) = optional_element(quality, "Pixel_Level_QI")? else {
        return Ok(references);
    };
    for mask in elements(pixels, "MASK_FILENAME") {
        let (prefix, kind) = match mask.attribute("type") {
            Some("MSK_CLDPRB") => ("MSK_CLDPRB_", Sentinel2AssetKind::CloudProbability),
            Some("MSK_SNWPRB") => ("MSK_SNWPRB_", Sentinel2AssetKind::SnowProbability),
            _ => continue,
        };
        let reference = text(mask)?;
        let path = PathBuf::from(reference);
        validate_relative_reference(&path)?;
        let parts: Vec<_> = reference.split('/').collect();
        let ["GRANULE", tile, "QI_DATA", name] = parts.as_slice() else {
            return Err(Error::InvalidArgument(
                "SAFE probability mask is outside QI_DATA".into(),
            ));
        };
        if *tile != granule {
            return Err(Error::InvalidArgument(
                "SAFE probability mask references a different tile".into(),
            ));
        }
        let spacing = name
            .strip_prefix(prefix)
            .and_then(|name| name.strip_suffix(".jp2"))
            .ok_or_else(|| {
                Error::InvalidArgument(
                    "SAFE probability mask filename disagrees with its type".into(),
                )
            })?;
        let resolution = parse_resolution(spacing)?;
        if kind.resolutions(level).contains(&resolution) {
            references.push((kind, resolution, path));
        }
    }
    Ok(references)
}

#[derive(Clone, Debug, Default)]
pub(super) struct AssetSemantics {
    pub scl: BTreeMap<u8, String>,
    pub aot: Option<(f64, Option<String>)>,
    pub wvp: Option<(f64, Option<String>)>,
}

impl AssetSemantics {
    pub(super) fn parse(characteristics: Node<'_, '_>, level: Sentinel2Level) -> Result<Self> {
        let mut semantics = Self::default();
        if level != Sentinel2Level::L2A {
            return Ok(semantics);
        }
        let quantification = element(characteristics, "QUANTIFICATION_VALUES_LIST")?;
        semantics.aot = parse_quantification(quantification, "AOT_QUANTIFICATION_VALUE")?;
        semantics.wvp = parse_quantification(quantification, "WVP_QUANTIFICATION_VALUE")?;
        if let Some(list) = optional_element(characteristics, "Scene_Classification_List")? {
            for record in elements(list, "Scene_Classification_ID") {
                let index: u8 = number(element(record, "SCENE_CLASSIFICATION_INDEX")?)?;
                let label = text(element(record, "SCENE_CLASSIFICATION_TEXT")?)?;
                if label.is_empty()
                    || semantics.scl.values().any(|existing| existing == label)
                    || semantics.scl.insert(index, label.into()).is_some()
                {
                    return Err(Error::InvalidArgument(
                        "SAFE scene class labels and codes must be unique".into(),
                    ));
                }
            }
            if !semantics.scl.values().any(|label| label == "SC_NODATA") {
                return Err(Error::InvalidArgument(
                    "SAFE scene classification list has no nodata class".into(),
                ));
            }
        }
        Ok(semantics)
    }
}

fn parse_quantification(list: Node<'_, '_>, tag: &str) -> Result<Option<(f64, Option<String>)>> {
    optional_element(list, tag)?
        .map(|node| {
            let value = finite(node)?;
            if value <= 0.0 {
                return Err(Error::InvalidArgument(format!(
                    "SAFE {tag} must be positive"
                )));
            }
            Ok((value, node.attribute("unit").map(ToOwned::to_owned)))
        })
        .transpose()
}

pub(super) fn catalog(
    root: &Path,
    grids: &[Sentinel2Grid],
    mut references: Vec<AssetReference>,
) -> Result<Vec<Sentinel2AssetDescriptor>> {
    references.sort_unstable_by_key(|(kind, resolution, _)| (*kind, *resolution));
    if references
        .windows(2)
        .any(|pair| pair[0].0 == pair[1].0 && pair[0].1 == pair[1].1)
    {
        return Err(Error::InvalidArgument(
            "Sentinel-2 product repeats an auxiliary kind and resolution".into(),
        ));
    }
    references
        .into_iter()
        .map(|(kind, resolution_metres, relative_path)| {
            if !grids
                .iter()
                .any(|grid| grid.resolution_metres == resolution_metres)
            {
                return Err(Error::InvalidArgument(
                    "Sentinel-2 auxiliary asset has no corresponding tile grid".into(),
                ));
            }
            let present = resolve_contained(root, &relative_path)?.is_some();
            Ok(Sentinel2AssetDescriptor {
                kind,
                resolution_metres,
                relative_path,
                present,
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tci_uses_referenced_uint8_rgb_and_keeps_its_tile_grid() {
        let fixtures =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/sentinel2_safe/SUBDATASETS");
        for level in ["L1C", "L2A"] {
            let product = Sentinel2Product::open(fixtures.join(format!("{level}.SAFE"))).unwrap();
            let mut assets = product
                .assets()
                .iter()
                .filter(|asset| asset.kind == Sentinel2AssetKind::Tci);
            let asset = assets.next().expect("explicitly referenced TCI asset");
            assert!(assets.next().is_none());
            assert_eq!(asset.kind, Sentinel2AssetKind::Tci);
            assert_eq!(asset.resolution_metres, 10);
            assert!(asset.present);
            let opened = product.open_asset(asset.kind, None).unwrap();
            let grid = opened.grid();
            let info = opened.source().info();
            assert_eq!(
                (info.width, info.height, info.components, info.dtype),
                (384, 192, 3, DataType::U8)
            );
            assert_eq!((grid.width, grid.height, opened.epsg()), (384, 192, 32619));
            assert!(opened.source().native_grid_only);
        }
    }

    #[test]
    fn l2a_catalog_uses_auxiliary_grid_and_independent_native_sample_facts() {
        let fixtures =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/sentinel2_safe/SUBDATASETS");
        let value: serde_json::Value =
            serde_json::from_slice(&std::fs::read(fixtures.join("ORACLE.json")).unwrap()).unwrap();
        let reference = value["products"]
            .as_array()
            .unwrap()
            .iter()
            .find(|product| product["level"] == "2A")
            .unwrap();
        let product = Sentinel2Product::open(fixtures.join("L2A.SAFE")).unwrap();
        assert_eq!(product.assets().len(), 11);
        for descriptor in product.assets() {
            let path = Path::new("L2A.SAFE").join(&descriptor.relative_path);
            let expected = &reference["source_assets"][path.to_str().unwrap()];
            let view = product
                .open_asset(descriptor.kind, Some(descriptor.resolution_metres))
                .unwrap();
            let info = view.source().info();
            assert!(descriptor.present);
            assert_eq!(view.grid().resolution_metres, descriptor.resolution_metres);
            let dtype = match info.dtype {
                DataType::U8 => "uint8",
                DataType::U16 => "uint16",
                _ => panic!("unexpected auxiliary sample type"),
            };
            assert_eq!(dtype, expected["dtype"]);
            assert_eq!(info.components as u64, expected["shape"][0]);
            assert_eq!(info.height as u64, expected["shape"][1]);
            assert_eq!(info.width as u64, expected["shape"][2]);
        }
        let scl = product
            .open_asset(Sentinel2AssetKind::Scl, Some(20))
            .unwrap();
        assert_eq!(scl.nodata(), Some(0));
        assert_eq!(scl.classes().get(&6).map(String::as_str), Some("SC_WATER"));
        let wvp = product
            .open_asset(Sentinel2AssetKind::Wvp, Some(60))
            .unwrap();
        assert_eq!(wvp.quantification(), Some(1000.0));
        assert_eq!(wvp.units(), Some("cm"));
        assert!(matches!(
            product.open_asset(Sentinel2AssetKind::Aot, Some(10)),
            Err(Error::Unsupported(_))
        ));
        assert!(matches!(
            product.open_asset(Sentinel2AssetKind::Aot, None),
            Err(Error::InvalidArgument(_))
        ));
    }

    #[test]
    fn tci_catalog_rejects_conflicting_storage_grid_and_duplicate_identity() {
        let conflicting = ["GRANULE", "TILE", "IMG_DATA", "R10m", "TILE_TCI_20m"];
        assert!(matches!(
            image_reference(&conflicting, Sentinel2Level::L2A),
            Err(Error::InvalidArgument(_))
        ));
        let reference = (
            Sentinel2AssetKind::Tci,
            10,
            PathBuf::from("GRANULE/TILE/IMG_DATA/TILE_TCI.jp2"),
        );
        assert!(matches!(
            catalog(Path::new("."), &[], vec![reference.clone(), reference]),
            Err(Error::InvalidArgument(_))
        ));
    }
}
