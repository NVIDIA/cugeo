// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::io::catalog::{GuardedCatalog, OwnedCatalog};
use crate::tiff::writer_session::{writer_text, writer_vec, GuardedString, WriterVec};
use crate::{Error, Result, RpcModel, GEOTIFF_RPC_VALUE_COUNT};
use std::sync::Arc;

pub(crate) const SCALARS: [&str; 12] = [
    "ERR_BIAS",
    "ERR_RAND",
    "LINE_OFF",
    "SAMP_OFF",
    "LAT_OFF",
    "LONG_OFF",
    "HEIGHT_OFF",
    "LINE_SCALE",
    "SAMP_SCALE",
    "LAT_SCALE",
    "LONG_SCALE",
    "HEIGHT_SCALE",
];
pub(crate) const COEFFICIENTS: [&str; 4] = [
    "LINE_NUM_COEFF",
    "LINE_DEN_COEFF",
    "SAMP_NUM_COEFF",
    "SAMP_DEN_COEFF",
];

/// Detached RPC metadata: exact finite tag doubles or an embedded text domain.
/// Text conversion and executable model admission are deferred to consumers.
#[derive(Clone, Debug, PartialEq)]
pub struct RpcMetadata {
    values: Option<[f64; GEOTIFF_RPC_VALUE_COUNT]>,
    domain: Option<Arc<OwnedCatalog>>,
}

impl RpcMetadata {
    /// Copy exactly 92 finite tag doubles, including zero and unknown (-1)
    /// error estimates. This does not validate an executable sensor model.
    pub fn from_geotiff_tag(values: &[f64]) -> Result<Self> {
        let values: [f64; GEOTIFF_RPC_VALUE_COUNT] = values.try_into().map_err(|_| {
            Error::InvalidArgument(format!(
                "GeoTIFF RPC tag must contain exactly {GEOTIFF_RPC_VALUE_COUNT} doubles"
            ))
        })?;
        if let Some(index) = values.iter().position(|value| !value.is_finite()) {
            return Err(Error::InvalidArgument(format!(
                "GeoTIFF RPC value at index {index} must be finite"
            )));
        }
        Ok(Self {
            values: Some(values),
            domain: None,
        })
    }

    /// Stored tag transport, absent for text-only metadata. No text extraction occurs.
    pub fn geotiff_tag(&self) -> Option<&[f64; GEOTIFF_RPC_VALUE_COUNT]> {
        self.values.as_ref()
    }

    pub(crate) fn from_catalog(catalog: &crate::io::MetadataCatalog) -> Result<Option<Self>> {
        if !catalog.domains.iter().any(|domain| {
            domain.band_index.is_none()
                && domain.name.eq_ignore_ascii_case("RPC")
                && !domain.items.is_empty()
        }) {
            return Ok(None);
        }
        let mut copy = GuardedCatalog::copy(catalog)?;
        copy.retain_domains(|domain| {
            domain.band_index.is_none() && domain.name.eq_ignore_ascii_case("RPC")
        });
        Ok(Some(Self {
            values: None,
            domain: Some(Arc::new(copy.into_owned()?)),
        }))
    }

    pub(crate) fn text_domain(&self) -> Option<&crate::io::MetadataDomain> {
        self.domain
            .as_ref()
            .and_then(|catalog| catalog.domains.first())
    }

    pub(crate) fn serialized(&self) -> Result<Self> {
        if self.values.is_some() {
            return Ok(self.clone());
        }
        let domain = self.text_domain().expect("RPC representation");
        if domain.availability != crate::io::MetadataAvailability::Present {
            return Err(Error::Unsupported("RPC domain is unavailable".into()));
        }
        let mut items = writer_vec(domain.items.len())?;
        for item in &domain.items {
            if let Some(key) = &item.key {
                items.push((key.as_str(), item.value.as_str()))?;
            }
        }
        Self::from_gdal(&items)
    }

    /// Admit metadata for evaluation. A finite metadata value outside the
    /// executable model domain is a capability refusal, not malformed storage.
    pub fn model(&self) -> Result<RpcModel> {
        RpcModel::from_geotiff_tag(self.serialized()?.geotiff_tag().expect("serialized RPC"))
            .map_err(|error| {
                Error::Unsupported(format!(
                    "unsupported meaning: executable RPC metadata: {error}"
                ))
            })
    }

    /// Extract the tag portion of a GDAL RPC domain. Required coefficient
    /// keys follow GDALExtractRPCInfoV2; absent scalars use its defaults.
    pub fn from_gdal(items: &[(&str, &str)]) -> Result<Self> {
        let lookup = |key: &str| {
            items
                .iter()
                .find(|(name, _)| name.eq_ignore_ascii_case(key))
                .map(|(_, text)| *text)
        };
        let mut values = [0.; GEOTIFF_RPC_VALUE_COUNT];
        for (index, key) in SCALARS.iter().enumerate() {
            values[index] = lookup(key).map(atof).unwrap_or(if index < 2 {
                -1.
            } else if index >= 7 {
                1.
            } else {
                0.
            });
        }
        for (index, key) in COEFFICIENTS.iter().enumerate() {
            let text =
                lookup(key).ok_or_else(|| Error::InvalidArgument(format!("missing RPC {key}")))?;
            let tokens = text.split([' ', ',']).filter(|token| !token.is_empty());
            // GDAL initializes a wrong-length polynomial to zero, independently
            // of the detached converter's twenty-token truncation.
            if tokens.clone().count() == 20 {
                for (position, token) in tokens.enumerate() {
                    values[12 + index * 20 + position] = atof(token);
                }
            }
        }
        Self::from_geotiff_tag(&values)
    }

    pub(crate) fn catalog(&self, catalog: &mut GuardedCatalog) -> Result<()> {
        let Some(values) = self.values else {
            return Ok(());
        };
        catalog.retain_domains(|domain| {
            domain.band_index.is_some() || !domain.name.eq_ignore_ascii_case("RPC")
        });
        for (name, value) in SCALARS.iter().zip(values) {
            catalog.set(None, "RPC", name, &gdal_number(value)?)?;
        }
        for (index, name) in COEFFICIENTS.iter().enumerate() {
            let mut text = writer_text("")?;
            for (position, value) in values[12 + index * 20..32 + index * 20].iter().enumerate() {
                if position != 0 {
                    text.push_str(" ")?;
                }
                text.push_str(&gdal_number(*value)?)?;
            }
            catalog.set(None, "RPC", name, &text)?;
        }
        catalog
            .ensure_domain(None, "RPC", crate::io::MetadataDomainKind::KeyValue, true)?
            .origin = crate::io::MetadataOrigin::Rpc;
        Ok(())
    }
}

/// Rasterio's detached converter parses one scalar token or up to twenty
/// coefficient tokens. Missing fields are handled by the value binding.
pub(crate) fn parse_gdal_field(key: &str, text: &str) -> Result<WriterVec<f64>> {
    let count = if COEFFICIENTS.contains(&key) { 20 } else { 1 };
    let mut output = writer_vec(count)?;
    for token in text
        .split(crate::rpc_unicode::is_space)
        .filter(|token| !token.is_empty())
        .take(count)
    {
        let token: String = token.chars().map(crate::rpc_unicode::decimal).collect();
        let bytes = token.as_bytes();
        if bytes.iter().enumerate().any(|(index, byte)| {
            *byte == b'_'
                && (index == 0
                    || index + 1 == bytes.len()
                    || !bytes[index - 1].is_ascii_digit()
                    || !bytes[index + 1].is_ascii_digit())
        }) {
            return Err(Error::InvalidArgument(format!(
                "RPC {key} contains an invalid number"
            )));
        }
        let value = token
            .replace('_', "")
            .parse::<f64>()
            .map_err(|_| Error::InvalidArgument(format!("RPC {key} contains an invalid number")))?;
        output.push(value)?;
    }
    if count == 1 && output.is_empty() {
        return Err(Error::InvalidArgument(format!(
            "RPC {key} has no scalar token"
        )));
    }
    Ok(output)
}

fn gdal_number(value: f64) -> Result<GuardedString> {
    use std::ffi::{c_char, c_int};
    extern "C" {
        fn snprintf(buffer: *mut c_char, size: usize, format: *const c_char, ...) -> c_int;
    }
    let _locale = NumericLocale::new()?;
    let mut buffer = [0u8; 64];
    // GDAL's RPC domain is a decimal view with fifteen significant digits.
    let size = unsafe {
        snprintf(
            buffer.as_mut_ptr().cast(),
            buffer.len(),
            c"%.15g".as_ptr(),
            value,
        )
    };
    if size < 0 || size as usize >= buffer.len() {
        return Err(Error::Internal("RPC decimal formatting failed".into()));
    }
    writer_text(
        std::str::from_utf8(&buffer[..size as usize])
            .map_err(|_| Error::Internal("RPC decimal formatting is not UTF-8".into()))?,
    )
}

// POSIX locale objects affect only this thread and preserve its caller's locale.
struct NumericLocale {
    locale: *mut std::ffi::c_void,
    previous: *mut std::ffi::c_void,
}
extern "C" {
    fn newlocale(
        mask: i32,
        name: *const std::ffi::c_char,
        base: *mut std::ffi::c_void,
    ) -> *mut std::ffi::c_void;
    fn uselocale(locale: *mut std::ffi::c_void) -> *mut std::ffi::c_void;
    fn freelocale(locale: *mut std::ffi::c_void);
}
impl NumericLocale {
    fn new() -> Result<Self> {
        // LC_NUMERIC is 1 on the supported Linux targets; newlocale takes its bit mask.
        let locale = unsafe { newlocale(1 << 1, c"C".as_ptr(), std::ptr::null_mut()) };
        if locale.is_null() {
            return Err(Error::ResourceLimit(
                "RPC numeric locale allocation failed".into(),
            ));
        }
        let previous = unsafe { uselocale(locale) };
        if previous.is_null() {
            unsafe {
                freelocale(locale);
            }
            return Err(Error::Internal(
                "RPC numeric locale selection failed".into(),
            ));
        }
        Ok(Self { locale, previous })
    }
}
impl Drop for NumericLocale {
    fn drop(&mut self) {
        unsafe {
            uselocale(self.previous);
            freelocale(self.locale);
        }
    }
}

pub(crate) fn atof(text: &str) -> f64 {
    let text = text.split('\0').next().unwrap_or("");
    let delimiter = text
        .as_bytes()
        .iter()
        .take(50)
        .find(|&&c| c == b',' || c == b'.')
        .copied()
        .unwrap_or(b'.');
    atof_delimiter(text, delimiter)
}

pub(crate) fn atof_dot(text: &str) -> f64 {
    atof_delimiter(text, b'.')
}

fn atof_delimiter(text: &str, delimiter: u8) -> f64 {
    let text = text.trim_start_matches([' ', '\t', '\r', '\n']);
    for prefix in ["-1.#QNAN", "-1.#IND", "1.#QNAN", "1.#SNAN"] {
        if text.starts_with(prefix) {
            return f64::NAN;
        }
    }
    if text
        .get(..7)
        .is_some_and(|s| s.eq_ignore_ascii_case("-1.#INF"))
    {
        return f64::NEG_INFINITY;
    }
    if text
        .get(..6)
        .is_some_and(|s| s.eq_ignore_ascii_case("1.#INF"))
    {
        return f64::INFINITY;
    }
    let text = text.strip_prefix('+').unwrap_or(text);
    match text {
        "inf" | "Inf" | "INF" | "Infinity" => return f64::INFINITY,
        "-inf" | "-Inf" | "-INF" | "-Infinity" => return f64::NEG_INFINITY,
        "nan" | "NaN" => return f64::NAN,
        _ => {}
    }
    let bytes = text.as_bytes();
    let mut end = usize::from(bytes.first() == Some(&b'-'));
    let mut digits = 0;
    while end < bytes.len() && bytes[end].is_ascii_digit() {
        end += 1;
        digits += 1;
    }
    if bytes.get(end) == Some(&delimiter) {
        end += 1;
        while end < bytes.len() && bytes[end].is_ascii_digit() {
            end += 1;
            digits += 1;
        }
    }
    if digits == 0 {
        return 0.;
    }
    let mantissa = end;
    if matches!(bytes.get(end), Some(b'e' | b'E')) {
        end += 1;
        if matches!(bytes.get(end), Some(b'+' | b'-')) {
            end += 1;
        }
        let start = end;
        while end < bytes.len() && bytes[end].is_ascii_digit() {
            end += 1;
        }
        if end == start {
            end = mantissa;
        }
    }
    text[..end].replace(',', ".").parse().unwrap_or(0.)
}
