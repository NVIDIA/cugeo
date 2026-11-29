// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::validate_output_transform;
use super::writer_session;
use super::writer_session::{writer_vec, WriterVec};
use crate::{
    ColorInterpretation, Crs, Error, NativeSampleType, OverviewResampling, PixelInterpretation,
    RasterWriteCompression, RasterWriteDriver, RasterWritePlan, RasterWriteProfile, Result,
    RpcMetadata, TiffWriteBlockLayout, TiffWriteVariant, WriteBandMetadata,
};

/// Primitive creation values. Sequence order is significant; `None` preserves
/// absence. Text is borrowed only while the immutable profile is constructed.
#[derive(Clone, Copy, Debug)]
pub enum RasterWriteValue<'a> {
    None,
    Boolean(bool),
    Integer(i64),
    Number(f64),
    Text(&'a str),
}

/// One creation key and its scalar or sequence values. Key matching folds only
/// ASCII case; duplicate spellings and aliases are rejected before admission.
#[derive(Clone, Copy, Debug)]
pub struct RasterWriteOption<'a> {
    pub key: &'a str,
    pub values: &'a [RasterWriteValue<'a>],
}

struct Creation<'a> {
    options: &'a [RasterWriteOption<'a>],
}

impl<'a> Creation<'a> {
    fn new(options: &'a [RasterWriteOption<'a>]) -> Result<Self> {
        const KEYS: &[&str] = &[
            "driver",
            "width",
            "height",
            "count",
            "dtype",
            "transform",
            "crs",
            "nodata",
            "tiled",
            "blockxsize",
            "blockysize",
            "compress",
            "interleave",
            "photometric",
            "bigtiff",
            "pixel_interpretation",
            "colorinterp",
            "extra_samples",
            "scales",
            "offsets",
            "descriptions",
            "units",
            "metadata",
            "rpcs",
            "overview_factors",
            "overview_resampling",
            "block_shape",
            "rows_per_strip",
            "compression",
        ];
        for (index, option) in options.iter().enumerate() {
            if !KEYS.iter().any(|key| key.eq_ignore_ascii_case(option.key)) {
                return Err(Error::InvalidArgument(format!(
                    "unknown creation key {:?}",
                    option.key
                )));
            }
            if options[..index]
                .iter()
                .any(|other| other.key.eq_ignore_ascii_case(option.key))
            {
                return Err(Error::InvalidArgument(format!(
                    "duplicate creation key {:?}",
                    option.key
                )));
            }
        }
        let result = Self { options };
        for (first, second) in [
            ("compression", "compress"),
            ("rows_per_strip", "blockysize"),
            ("block_shape", "tiled"),
            ("block_shape", "blockxsize"),
            ("block_shape", "blockysize"),
        ] {
            if result.get(first).is_some() && result.get(second).is_some() {
                return Err(Error::InvalidArgument(format!(
                    "conflicting creation keys {first} and {second}"
                )));
            }
        }
        Ok(result)
    }

    fn get(&self, name: &str) -> Option<&'a [RasterWriteValue<'a>]> {
        self.options
            .iter()
            .find(|option| option.key.eq_ignore_ascii_case(name))
            .map(|option| option.values)
    }

    fn scalar(&self, name: &str) -> Result<Option<RasterWriteValue<'a>>> {
        self.get(name)
            .map(|values| match values {
                [value] => Ok(*value),
                _ => Err(Error::InvalidArgument(format!(
                    "creation {name} requires one scalar"
                ))),
            })
            .transpose()
    }

    fn text(&self, name: &str) -> Result<Option<&'a str>> {
        match self.scalar(name)? {
            None | Some(RasterWriteValue::None) => Ok(None),
            Some(RasterWriteValue::Text(value)) => Ok(Some(value)),
            _ => Err(Error::InvalidArgument(format!(
                "creation {name} requires text"
            ))),
        }
    }

    fn integer(&self, name: &str) -> Result<Option<usize>> {
        match self.scalar(name)? {
            None => Ok(None),
            Some(value) => positive_integer(value, name).map(Some),
        }
    }

    fn boolean(&self, name: &str) -> Result<Option<bool>> {
        match self.scalar(name)? {
            None => Ok(None),
            Some(RasterWriteValue::Boolean(value)) => Ok(Some(value)),
            _ => Err(Error::InvalidArgument(format!(
                "creation {name} requires a Boolean"
            ))),
        }
    }

    fn band_numbers(&self, name: &str, count: usize) -> Result<WriterVec<Option<f64>>> {
        let values = self.get(name);
        if values.is_some_and(|values| values.len() != count) {
            return Err(Error::InvalidArgument(format!(
                "creation {name} count differs from bands"
            )));
        }
        let mut result = writer_vec(count)?;
        for index in 0..count {
            result.push(match values.map(|values| values[index]) {
                None | Some(RasterWriteValue::None) => None,
                Some(value) => Some(number(value, name)?),
            })?;
        }
        Ok(result)
    }
}

fn positive_integer(value: RasterWriteValue<'_>, name: &str) -> Result<usize> {
    match value {
        RasterWriteValue::Integer(value) if value > 0 => usize::try_from(value)
            .map_err(|_| Error::ResourceLimit(format!("creation {name} exceeds size_t"))),
        _ => Err(Error::InvalidArgument(format!(
            "creation {name} requires a positive integer"
        ))),
    }
}

fn number(value: RasterWriteValue<'_>, name: &str) -> Result<f64> {
    match value {
        RasterWriteValue::Integer(value) => Ok(value as f64),
        RasterWriteValue::Number(value) => Ok(value),
        _ => Err(Error::InvalidArgument(format!(
            "creation {name} requires a number"
        ))),
    }
}

fn folded_text(value: &str) -> Result<writer_session::GuardedString> {
    let mut text = writer_session::writer_text(value)?;
    text.make_ascii_lowercase();
    Ok(text)
}

fn named_color(value: &str) -> Result<ColorInterpretation> {
    match folded_text(value)?.as_str() {
        "undefined" => Ok(ColorInterpretation::Undefined),
        "gray" | "grey" => Ok(ColorInterpretation::Gray),
        "red" => Ok(ColorInterpretation::Red),
        "green" => Ok(ColorInterpretation::Green),
        "blue" => Ok(ColorInterpretation::Blue),
        "alpha" => Ok(ColorInterpretation::Alpha),
        "palette" | "hue" | "saturation" | "lightness" | "cyan" | "magenta" | "yellow"
        | "black" | "y" | "cb" | "cr" | "pan" | "coastal" | "rededge" | "nir" | "swir" | "mwir"
        | "lwir" | "tir" | "other_ir" | "sar_ka" | "sar_k" | "sar_ku" | "sar_x" | "sar_c"
        | "sar_s" | "sar_l" | "sar_p" => Err(Error::Unsupported(
            "unsupported meaning: output band color".into(),
        )),
        _ => Err(Error::InvalidArgument("unknown output band color".into())),
    }
}

impl RasterWriteDriver {
    pub(crate) fn from_name(name: Option<&str>) -> Result<Self> {
        match name {
            Some(value) if value.eq_ignore_ascii_case("GTiff") => Ok(Self::GeoTiff),
            Some(value) if value.eq_ignore_ascii_case("COG") => Ok(Self::Cog),
            Some(value) if value.eq_ignore_ascii_case("nvJPEG2000") => Ok(Self::Jp2),
            _ => Err(Error::Unsupported(
                "unsupported meaning: canonical output driver is required".into(),
            )),
        }
    }
}

impl RasterWriteProfile {
    /// Copies a plain creation mapping into the native immutable specification.
    /// Grid interpretation and encoder capability admission use the same owners
    /// as typed profile construction. No destination or sample storage is opened.
    /// `descriptions`/`units` are source-order text/None sequences. `metadata`
    /// contains flattened (scope, domain, key, value) rows: scope None selects
    /// the dataset, integer scopes select zero-based bands, and key None carries
    /// one raw XML document in an `xml:` domain.
    pub fn from_options(options: &[RasterWriteOption<'_>]) -> Result<Self> {
        let mut retained = WriterVec::empty();
        let profile = Self::parse_options(options, &mut retained, &mut WriterVec::empty())?;
        if !retained.is_empty() {
            return Err(Error::Buffer(
                "scoped creation profile requires a retained allocation owner".into(),
            ));
        }
        Ok(profile)
    }

    pub(crate) fn with_creation_grid(
        self,
        transform: Option<[f64; 6]>,
        crs: Option<Crs>,
        pixel: Option<PixelInterpretation>,
    ) -> Result<Self> {
        if let Some(transform) = transform {
            validate_output_transform(transform)?;
        }
        match (transform, crs) {
            (Some(transform), Some(crs)) => {
                self.with_georeference(transform, crs, pixel.unwrap_or(PixelInterpretation::Area))
            }
            (None, Some(_)) => Err(Error::Unsupported(
                "unsupported meaning: CRS requires an explicit transform".into(),
            )),
            (Some(transform), None) if transform != [0., 1., 0., 0., 0., 1.] => Err(
                Error::Unsupported("unsupported meaning: nonidentity transform without CRS".into()),
            ),
            _ if pixel.is_some_and(|pixel| pixel != PixelInterpretation::Absent) => {
                Err(Error::Unsupported(
                    "unsupported meaning: pixel interpretation without a stored grid".into(),
                ))
            }
            _ => Ok(self),
        }
    }

    pub(crate) fn parse_options(
        options: &[RasterWriteOption<'_>],
        retained: &mut WriterVec<crate::MemoryAdmissionLease>,
        crs_retained: &mut WriterVec<crate::MemoryAdmissionLease>,
    ) -> Result<Self> {
        let creation = Creation::new(options)?;
        let driver = RasterWriteDriver::from_name(creation.text("driver")?)?;
        let required = |name| {
            creation
                .integer(name)?
                .ok_or_else(|| Error::InvalidArgument(format!("creation {name} is required")))
        };
        let width = required("width")?;
        let height = required("height")?;
        let count = required("count")?;
        let sample_type = match creation
            .text("dtype")?
            .ok_or_else(|| Error::InvalidArgument("creation dtype is required".into()))?
        {
            "uint8" => NativeSampleType::U8,
            "uint16" => NativeSampleType::U16,
            "int16" => NativeSampleType::I16,
            "int32" => NativeSampleType::I32,
            "float32" => NativeSampleType::F32,
            "float64" => NativeSampleType::F64,
            _ => {
                return Err(Error::Unsupported(
                    "unsupported meaning: output sample type".into(),
                ))
            }
        };
        let explicit_colors = creation.get("colorinterp");
        if explicit_colors.is_some_and(|values| values.len() != count) {
            return Err(Error::InvalidArgument(
                "creation colorinterp count differs from bands".into(),
            ));
        }
        let photometric = creation.text("photometric")?;
        let rgb = match photometric {
            Some(value) if value.eq_ignore_ascii_case("rgb") => true,
            Some(value)
                if value.eq_ignore_ascii_case("minisblack")
                    || value.eq_ignore_ascii_case("gray") =>
            {
                false
            }
            Some(_) => {
                return Err(Error::Unsupported(
                    "unsupported meaning: output photometric".into(),
                ))
            }
            None => {
                count == 3
                    && (sample_type == NativeSampleType::U8 || driver == RasterWriteDriver::Jp2)
                    || count == 4 && sample_type == NativeSampleType::U8
            }
        };
        let scales = creation.band_numbers("scales", count)?;
        let offsets = creation.band_numbers("offsets", count)?;
        let descriptions = creation.get("descriptions");
        let units = creation.get("units");
        if [descriptions, units]
            .into_iter()
            .flatten()
            .any(|values| values.len() != count)
        {
            return Err(Error::InvalidArgument(
                "creation band text count differs from bands".into(),
            ));
        }
        let extras = creation.get("extra_samples");
        if extras.is_some_and(|values| values.len() != count) {
            return Err(Error::InvalidArgument(
                "creation extra_samples count differs from bands".into(),
            ));
        }
        let mut bands = writer_vec(count)?;
        for index in 0..count {
            let default_color = if rgb {
                match index {
                    0 => ColorInterpretation::Red,
                    1 => ColorInterpretation::Green,
                    2 => ColorInterpretation::Blue,
                    3 => ColorInterpretation::Alpha,
                    _ => ColorInterpretation::Undefined,
                }
            } else if index == 0 {
                ColorInterpretation::Gray
            } else {
                ColorInterpretation::Undefined
            };
            let color = match explicit_colors.map(|values| values[index]) {
                None => default_color,
                Some(RasterWriteValue::Text(value)) => named_color(value)?,
                _ => {
                    return Err(Error::InvalidArgument(
                        "creation colorinterp requires names".into(),
                    ))
                }
            };
            if photometric.is_some() && index < if rgb { 3 } else { 1 } && color != default_color {
                return Err(Error::InvalidArgument(
                    "conflicting photometric and band colors".into(),
                ));
            }
            let default_extra = match color {
                ColorInterpretation::Alpha => Some(2),
                ColorInterpretation::Undefined if index > 0 => Some(0),
                _ => None,
            };
            let extra = match extras.map(|values| values[index]) {
                None => default_extra,
                Some(RasterWriteValue::None) => None,
                Some(RasterWriteValue::Integer(value)) => {
                    Some(u16::try_from(value).map_err(|_| {
                        Error::InvalidArgument(
                            "creation extra_samples requires uint16 values or None".into(),
                        )
                    })?)
                }
                _ => {
                    return Err(Error::InvalidArgument(
                        "creation extra_samples requires integer values or None".into(),
                    ))
                }
            };
            let mut band = WriteBandMetadata::new(color);
            if let Some(value) = extra {
                band = band.with_extra_sample(value);
            }
            if let Some(value) = scales[index] {
                band = band.with_scale(value)?;
            }
            if let Some(value) = offsets[index] {
                band = band.with_offset(value)?;
            }
            for (destination, values) in [
                (&mut band.description, descriptions),
                (&mut band.unit, units),
            ] {
                *destination = match values.map(|values| values[index]) {
                    None | Some(RasterWriteValue::None) | Some(RasterWriteValue::Text("")) => None,
                    Some(RasterWriteValue::Text(value)) => {
                        Some(writer_session::writer_text(value)?.into_retained(retained)?)
                    }
                    _ => {
                        return Err(Error::InvalidArgument(
                            "creation band text requires text or None".into(),
                        ))
                    }
                };
            }
            bands.push(band)?;
        }
        let mut profile = Self::new(
            driver,
            width,
            height,
            sample_type,
            bands.into_retained(retained)?,
        )?;
        if let Some(values) = creation.get("metadata") {
            profile.metadata = Some(super::creation_metadata_rows(values, count, retained)?);
        }
        let transform = match creation.get("transform") {
            None | Some([RasterWriteValue::None]) => None,
            Some(values) => {
                if values.len() != 6 {
                    return Err(Error::InvalidArgument(
                        "creation transform requires six coefficients".into(),
                    ));
                }
                let mut affine = [0.; 6];
                for (destination, value) in affine.iter_mut().zip(values) {
                    *destination = number(*value, "transform")?;
                }
                Some(affine)
            }
        };
        let crs = creation
            .text("crs")?
            .map(|definition| Crs::scoped_from_definition(definition, crs_retained))
            .transpose()?;
        let pixel = match creation.text("pixel_interpretation")? {
            None => None,
            Some(value) if value.eq_ignore_ascii_case("area") => Some(PixelInterpretation::Area),
            Some(value) if value.eq_ignore_ascii_case("point") => Some(PixelInterpretation::Point),
            _ => {
                return Err(Error::InvalidArgument(
                    "unknown output pixel interpretation".into(),
                ))
            }
        };
        let metadata_pixel = super::creation_area_or_point(profile.metadata.as_ref())?;
        if pixel.zip(metadata_pixel).is_some_and(|(a, b)| a != b) {
            return Err(Error::InvalidArgument(
                "AREA_OR_POINT conflicts with pixel interpretation".into(),
            ));
        }
        let pixel = pixel.or(metadata_pixel.filter(|_| transform.is_some() && crs.is_some()));
        profile = profile.with_creation_grid(transform, crs, pixel)?;
        if let Some(value) = creation.scalar("nodata")? {
            if !matches!(value, RasterWriteValue::None) {
                profile = profile.with_nodata(number(value, "nodata")?)?;
            }
        }
        if let Some(value) = creation.text("interleave")? {
            if value.eq_ignore_ascii_case("band") {
                if count != 1 {
                    return Err(Error::Unsupported(
                        "unsupported meaning: multiband band interleave".into(),
                    ));
                }
            } else if !value.eq_ignore_ascii_case("pixel") {
                return Err(Error::InvalidArgument("unknown output interleave".into()));
            }
        }
        let compression = creation.text("compress")?.or(creation.text("compression")?);
        if let Some(value) = compression {
            profile.compression = match folded_text(value)?.as_str() {
                "auto" => profile.compression,
                "none" => RasterWriteCompression::None,
                "lzw" => RasterWriteCompression::Lzw,
                "deflate" => RasterWriteCompression::Deflate,
                "jpeg2000" | "jpeg2000-lossless" => RasterWriteCompression::Jpeg2000Lossless,
                _ => {
                    return Err(Error::Unsupported(
                        "unsupported meaning: output compression".into(),
                    ))
                }
            };
        }
        let tiled = creation.boolean("tiled")?.unwrap_or(false);
        let block_shape = creation.get("block_shape");
        let rows = creation.integer("rows_per_strip")?;
        if rows.is_some() && (tiled || block_shape.is_some()) {
            return Err(Error::InvalidArgument(
                "rows_per_strip conflicts with tiled or block_shape storage".into(),
            ));
        }
        if driver == RasterWriteDriver::Jp2
            && [
                "tiled",
                "block_shape",
                "blockxsize",
                "blockysize",
                "rows_per_strip",
                "bigtiff",
            ]
            .iter()
            .any(|key| creation.get(key).is_some())
        {
            return Err(Error::Unsupported(
                "unsupported meaning: TIFF creation options for nvJPEG2000".into(),
            ));
        }
        profile.block_layout = if let Some(values) = block_shape {
            if values.len() != 2 {
                return Err(Error::InvalidArgument(
                    "block_shape requires height and width".into(),
                ));
            }
            TiffWriteBlockLayout::Tiles {
                height: positive_integer(values[0], "block_shape")?,
                width: positive_integer(values[1], "block_shape")?,
            }
        } else if tiled {
            TiffWriteBlockLayout::Tiles {
                width: required("blockxsize")?,
                height: required("blockysize")?,
            }
        } else {
            if creation
                .integer("blockxsize")?
                .is_some_and(|value| value != width)
            {
                return Err(Error::Unsupported(
                    "unsupported meaning: partial-width strips".into(),
                ));
            }
            TiffWriteBlockLayout::Strips {
                rows_per_strip: rows
                    .or(creation.integer("blockysize")?)
                    .unwrap_or(height.min(256))
                    .min(height),
            }
        };
        if let Some(value) = creation.text("bigtiff")? {
            profile.tiff_variant = match folded_text(value)?.as_str() {
                "auto" => TiffWriteVariant::Auto,
                "yes" => TiffWriteVariant::Big,
                "no" => TiffWriteVariant::Classic,
                _ => {
                    return Err(Error::InvalidArgument(
                        "unknown output bigtiff policy".into(),
                    ))
                }
            };
        }
        if let Some(values) = creation.get("overview_factors") {
            let mut factors = writer_vec(values.len())?;
            for value in values {
                factors.push(positive_integer(*value, "overview_factors")?)?;
            }
            profile.overview_factors = factors.into_retained(retained)?;
        }
        if let Some(value) = creation.text("overview_resampling")? {
            if !value.eq_ignore_ascii_case("nearest") {
                return Err(Error::Unsupported(
                    "unsupported meaning: output overview resampling".into(),
                ));
            }
            profile.overview_resampling = Some(OverviewResampling::Nearest);
        }
        if let Some(values) = creation
            .get("rpcs")
            .filter(|values| !matches!(*values, [RasterWriteValue::None]))
        {
            if matches!(values.first(), Some(RasterWriteValue::Text(_))) {
                if values.len() % 2 != 0 {
                    return Err(Error::InvalidArgument(
                        "RPC mapping requires key/value pairs".into(),
                    ));
                }
                let mut items = writer_vec(values.len() / 2)?;
                for pair in values.chunks_exact(2) {
                    let (RasterWriteValue::Text(key), RasterWriteValue::Text(text)) =
                        (pair[0], pair[1])
                    else {
                        return Err(Error::InvalidArgument(
                            "RPC domain requires string keys and values".into(),
                        ));
                    };
                    items.push((key, text))?;
                }
                profile.rpc = Some(RpcMetadata::from_gdal(&items)?);
            } else {
                let mut coefficients = [0.; crate::GEOTIFF_RPC_VALUE_COUNT];
                if values.len() != coefficients.len() {
                    return Err(Error::InvalidArgument(
                        "RPC coefficient count differs".into(),
                    ));
                }
                for (destination, value) in coefficients.iter_mut().zip(values) {
                    *destination = number(*value, "rpcs")?;
                }
                profile.rpc = Some(RpcMetadata::from_geotiff_tag(&coefficients)?);
            }
        }
        let plan = RasterWritePlan::new_for_profile(profile)?;
        while crs_retained.pop().is_some() {}
        Ok(plan.profile)
    }
}
