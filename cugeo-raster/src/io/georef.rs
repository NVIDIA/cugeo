// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::tiff::writer_session::{
    writer_format, writer_text, writer_vec, GuardedString, WriterVec,
};
use crate::{Error, MemoryAdmissionLease, Result, RpcMetadata};

use super::values::PixelInterpretation;

pub(super) const GEO_KEY_RASTER_TYPE: u16 = 1025;
pub(super) const GEO_KEY_GEOGRAPHIC_TYPE: u16 = 2048;
pub(super) const GEO_KEY_PROJECTED_CS_TYPE: u16 = 3072;
pub(super) const USER_DEFINED_GEO_KEY: u16 = 32767;
/// Kind of coordinate reference system metadata present in the GeoTIFF.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CrsKind {
    GeographicEpsg,
    ProjectedEpsg,
    UserDefined,
    Unsupported,
}

/// Owned coordinate reference system metadata.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Crs {
    pub(super) kind: CrsKind,
    pub(super) epsg: Option<u32>,
    pub(super) text: Option<String>,
    pub(super) definition: Option<String>,
}

impl Crs {
    /// Resolve a complete CRS definition through cugeo-proj without CUDA.
    pub fn from_definition(definition: &str) -> Result<Self> {
        Self::scoped_from_definition(definition, &mut writer_vec(0)?)
    }

    pub(crate) fn scoped_from_definition(
        definition: &str,
        leases: &mut WriterVec<MemoryAdmissionLease>,
    ) -> Result<Self> {
        let native = crate::crs::NativeCrs::new(definition)?;
        let info = native.summary()?;
        Ok(Self {
            kind: match info.kind {
                crate::crs::GEOGRAPHIC_2D_CRS => CrsKind::GeographicEpsg,
                crate::crs::PROJECTED_CRS => CrsKind::ProjectedEpsg,
                _ => CrsKind::Unsupported,
            },
            epsg: native.equivalent_epsg(false)?,
            text: None,
            definition: Some(native.wkt()?.into_retained(leases)?),
        })
    }

    /// Resolve an authority code without a caller-selected kind.
    pub fn from_epsg(epsg: u32) -> Result<Self> {
        Self::from_definition(&format!("EPSG:{epsg}"))
    }

    pub(crate) fn projected_epsg(epsg: u32) -> Self {
        Self {
            kind: CrsKind::ProjectedEpsg,
            epsg: Some(epsg),
            text: None,
            definition: None,
        }
    }

    /// Complete definition, or a typed refusal for unsupported stored metadata.
    pub fn definition(&self) -> Result<String> {
        Ok(self.scoped_definition()?.into_parts().0)
    }

    pub(crate) fn scoped_definition(&self) -> Result<GuardedString> {
        if let Some(value) = &self.definition {
            return writer_text(value);
        }
        if !matches!(self.kind, CrsKind::GeographicEpsg | CrsKind::ProjectedEpsg) {
            return Err(Error::Unsupported(
                "missing capability: stored metadata has no complete CRS definition".into(),
            ));
        }
        let epsg = self
            .epsg
            .ok_or_else(|| Error::InvalidArgument("stored CRS has no authority code".into()))?;
        crate::crs::NativeCrs::new(&GuardedString::from_bytes(writer_format(format_args!(
            "EPSG:{epsg}"
        ))?)?)
        .map_err(|error| match error {
            Error::InvalidArgument(message) => Error::Unsupported(format!(
                "missing capability: stored EPSG:{epsg} cannot be resolved: {message}"
            )),
            error => error,
        })?
        .wkt()
    }

    pub(crate) fn writer_crs(&self) -> Result<Self> {
        let native = crate::crs::NativeCrs::new(&self.scoped_definition()?)?;
        let info = native.summary()?;
        let kind = match (info.kind, info.axes) {
            (crate::crs::GEOGRAPHIC_2D_CRS, 2) => CrsKind::GeographicEpsg,
            (crate::crs::PROJECTED_CRS, 2) => CrsKind::ProjectedEpsg,
            _ => return Err(Error::Unsupported(
                "missing capability: writer requires a two-dimensional geographic or projected CRS"
                    .into(),
            )),
        };
        if let Some(code) = native.equivalent_epsg(kind == CrsKind::GeographicEpsg)? {
            if code != 0 && code <= u32::from(u16::MAX) && code != u32::from(USER_DEFINED_GEO_KEY) {
                return Ok(Self {
                    kind,
                    epsg: Some(code),
                    text: None,
                    definition: None,
                });
            }
        }
        Err(Error::Unsupported(
            "missing capability: full CRS cannot be represented by EPSG GeoTIFF keys".into(),
        ))
    }

    pub(crate) fn scoped_clone(
        &self,
        leases: &mut WriterVec<MemoryAdmissionLease>,
    ) -> Result<Self> {
        Ok(Self {
            kind: self.kind,
            epsg: self.epsg,
            text: self
                .text
                .as_deref()
                .map(|value| writer_text(value)?.into_retained(leases))
                .transpose()?,
            definition: self
                .definition
                .as_deref()
                .map(|value| writer_text(value)?.into_retained(leases))
                .transpose()?,
        })
    }

    pub(crate) fn owned_bytes(&self) -> Result<usize> {
        self.text
            .as_ref()
            .map_or(0, String::capacity)
            .checked_add(self.definition.as_ref().map_or(0, String::capacity))
            .ok_or_else(|| Error::ResourceLimit("CRS retained extent overflows".into()))
    }

    pub const fn kind(&self) -> CrsKind {
        self.kind
    }

    pub const fn epsg(&self) -> Option<u32> {
        self.epsg
    }

    /// Raw stored citation text, not a CRS definition; None when absent.
    pub fn text(&self) -> Option<&str> {
        self.text.as_deref()
    }
}

/// Owned grid, CRS, nodata, and RPC metadata for the base image.
#[derive(Clone, Debug, PartialEq)]
pub struct Georeference {
    pub(super) transform: Option<[f64; 6]>,
    pub(super) crs: Option<Crs>,
    pub(super) pixel_interpretation: PixelInterpretation,
    pub(super) nodata: Option<f64>,
    pub(super) rpc: Option<RpcMetadata>,
}

#[derive(Debug)]
pub(crate) struct GuardedGeoreference {
    value: Georeference,
    _leases: WriterVec<MemoryAdmissionLease>,
}

impl std::ops::Deref for GuardedGeoreference {
    type Target = Georeference;
    fn deref(&self) -> &Georeference {
        &self.value
    }
}

impl PartialEq for GuardedGeoreference {
    fn eq(&self, other: &Self) -> bool {
        self.value == other.value
    }
}

impl Georeference {
    pub(crate) fn replace_rpc(
        target: &mut Option<GuardedGeoreference>,
        rpc: Option<RpcMetadata>,
    ) -> Result<()> {
        if let Some(target) = target {
            target.value.rpc = rpc;
        } else if rpc.is_some() {
            *target = Some(
                Self {
                    transform: None,
                    crs: None,
                    pixel_interpretation: PixelInterpretation::Absent,
                    nodata: None,
                    rpc,
                }
                .scoped_clone()?,
            );
        }
        Ok(())
    }

    pub(crate) fn scoped_clone(&self) -> Result<GuardedGeoreference> {
        let mut leases = writer_vec(0)?;
        let value = Self {
            transform: self.transform,
            crs: self
                .crs
                .as_ref()
                .map(|crs| crs.scoped_clone(&mut leases))
                .transpose()?,
            pixel_interpretation: self.pixel_interpretation,
            nodata: self.nodata,
            rpc: self.rpc.clone(),
        };
        Ok(GuardedGeoreference {
            value,
            _leases: leases,
        })
    }

    pub(crate) fn projected_area(transform: [f64; 6], epsg: u32) -> Self {
        Self {
            transform: Some(transform),
            crs: Some(Crs::projected_epsg(epsg)),
            pixel_interpretation: PixelInterpretation::Area,
            nodata: None,
            rpc: None,
        }
    }

    pub const fn transform(&self) -> Option<[f64; 6]> {
        self.transform
    }

    pub fn crs(&self) -> Option<&Crs> {
        self.crs.as_ref()
    }

    pub const fn pixel_interpretation(&self) -> PixelInterpretation {
        self.pixel_interpretation
    }

    /// Returns the declared nodata value. A returned NaN is a present,
    /// canonical NaN nodata declaration, not absence.
    pub const fn nodata(&self) -> Option<f64> {
        self.nodata
    }

    pub fn rpc(&self) -> Option<&RpcMetadata> {
        self.rpc.as_ref()
    }

    pub const fn has_rpc(&self) -> bool {
        self.rpc.is_some()
    }

    pub fn rpc_coefficients(&self) -> Option<&[f64; crate::GEOTIFF_RPC_VALUE_COUNT]> {
        self.rpc.as_ref().and_then(RpcMetadata::geotiff_tag)
    }
}
