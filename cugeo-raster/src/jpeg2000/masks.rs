// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ChannelValidity {
    Color,
    Alpha,
    Unspecified,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct NativeMaskValidity {
    channels: ChannelValidity,
    metadata_inspected: bool,
}

fn inspected_mask_metadata(xml: &Jpeg2000XmlMetadata) -> bool {
    use crate::io::{MetadataAvailability, MetadataDomainKind};
    if xml.validity_inspected {
        return true;
    }
    let Some(catalog) = &xml.catalog else {
        return false;
    };
    catalog.discovery == MetadataAvailability::Present
        && catalog.domains.iter().all(|domain| {
            domain.availability == MetadataAvailability::Present
                && domain.kind == MetadataDomainKind::KeyValue
                && domain.items.iter().all(|item| {
                    item.key.as_ref().is_none_or(|key| {
                        !key.eq_ignore_ascii_case("NODATA_VALUES")
                            && !key.eq_ignore_ascii_case("ColorInterp")
                            && !key.starts_with("INTERNAL_MASK_FLAGS_")
                    })
                })
        })
}

fn inspected_gml_validity(document: &roxmltree::Document<'_>) -> bool {
    let root = document.root_element();
    if root.tag_name().name() != "FeatureCollection" {
        return false;
    }
    document
        .descendants()
        .filter(|node| node.is_element())
        .all(|node| {
            let (parent, attributes, children): (Option<&str>, &[&str], &[&str]) =
                match node.tag_name().name() {
                    "FeatureCollection" => (None, &[], &["RectifiedGrid"]),
                    "RectifiedGrid" => (
                        Some("FeatureCollection"),
                        &["dimension"],
                        &[
                            "limits",
                            "origin",
                            "offsetVector",
                            "offsetVector",
                            "sequenceRule",
                        ],
                    ),
                    "limits" => (Some("RectifiedGrid"), &[], &["GridEnvelope"]),
                    "GridEnvelope" => (Some("limits"), &[], &["low", "high"]),
                    "low" | "high" => (Some("GridEnvelope"), &[], &[]),
                    "origin" => (Some("RectifiedGrid"), &[], &["Point"]),
                    "Point" => (Some("origin"), &["srsName"], &["pos"]),
                    "pos" => (Some("Point"), &[], &[]),
                    "offsetVector" => (Some("RectifiedGrid"), &[], &[]),
                    "sequenceRule" => (Some("RectifiedGrid"), &["order"], &[]),
                    _ => return false,
                };
            node.tag_name().namespace() == Some("http://www.opengis.net/gml")
                && node.parent_element().map(|value| value.tag_name().name()) == parent
                && node.attributes().all(|attribute| {
                    attribute.namespace().is_none() && attributes.contains(&attribute.name())
                })
                && node
                    .children()
                    .filter(|child| child.is_element())
                    .map(|child| child.tag_name().name())
                    .eq(children.iter().copied())
                && (children.is_empty()
                    || node
                        .children()
                        .filter(|child| child.is_text())
                        .all(|child| child.text().is_some_and(|text| text.trim().is_empty())))
        })
}

fn discover_mask_validity(
    path: &Path,
    native: &NativeInfo,
) -> std::result::Result<Option<f64>, crate::io::masks::discovery::MaskDiscoveryFailure> {
    use crate::io::masks::discovery::{
        inspect_pam_validity, mask_sidecar_path, MaskDiscoveryFailure,
    };
    let absolute = std::path::absolute(path).map_err(|error| {
        MaskDiscoveryFailure::Io(format!("resolve {}: {error}", path.display()))
    })?;
    if let Some(sidecar) = mask_sidecar_path(&absolute) {
        sidecar?;
        return Err(MaskDiscoveryFailure::Unsupported(
            "unsupported meaning: external JPEG2000 mask validity".into(),
        ));
    }
    if inspect_pam_validity(&absolute)? {
        return Err(MaskDiscoveryFailure::Unsupported(
            "unsupported meaning: PAM JPEG2000 mask validity".into(),
        ));
    }
    if native.mask_validity.channels != ChannelValidity::Color
        || !native.mask_validity.metadata_inspected
        || native.metadata.discovery != crate::io::MetadataAvailability::Present
    {
        return Err(MaskDiscoveryFailure::Unsupported(
            "unsupported meaning: JPEG2000 validity metadata is not fully inspected".into(),
        ));
    }
    if let Some(metadata) = &native.write_metadata {
        if metadata.bands.iter().any(|band| {
            band.color_interpretation == ColorInterpretation::Alpha || band.extra_sample.is_some()
        }) {
            return Err(MaskDiscoveryFailure::Unsupported(
                "unsupported meaning: JPEG2000 extra-channel validity".into(),
            ));
        }
        return Ok(metadata.nodata);
    }
    // Embedded GeoTIFF pixel nodata is not a declaration on the JP2 codestream.
    Ok(None)
}

impl Jpeg2000Source {
    /// Inspect one zero-based band's frozen native mask source without decode
    /// or CUDA. Native nodata is normalized in the stored sample dtype. Sidecar
    /// and uninspected validity metadata refuse Unsupported; discovery I/O and
    /// resource errors retain their classes. The returned facts own no storage.
    pub fn mask_source(&self, band: usize) -> Result<crate::io::BandMaskInfo> {
        use crate::io::{BandMaskInfo, MaskSourceKind};
        self.require_process()?;
        if band >= self.info.components {
            return Err(Error::InvalidArgument(
                "mask band index out of range".into(),
            ));
        }
        let declaration = match &self.mask_discovery {
            Ok(value) => *value,
            Err(failure) => return Err(failure.error()),
        };
        let nodata = NativeSampleType::from(self.info.dtype)
            .normalize_nodata(declaration)
            .0;
        Ok(BandMaskInfo {
            kind: if nodata.is_some() {
                MaskSourceKind::Nodata
            } else {
                MaskSourceKind::AllValid
            },
            flags: if nodata.is_some() { 8 } else { 1 },
            storage_image: 0,
            storage_band: band,
            nodata,
        })
    }

    pub(crate) fn associate_mask_nodata(&mut self, nodata: Option<f64>) {
        if let Ok(declaration) = &mut self.mask_discovery {
            *declaration = nodata;
        }
    }
}

fn inspect_channel_definitions(
    reader: &dyn ReadAt,
    header: BoxHeader,
    components: usize,
) -> Result<(ChannelValidity, WriterVec<usize>)> {
    if header.payload_length < 2 {
        return Err(Error::Io(
            "JP2 channel-definition count is truncated".into(),
        ));
    }
    let mut count = [0; 2];
    reader.read_exact_at(header.payload_offset, &mut count)?;
    let count = u16::from_be_bytes(count) as u64;
    if count == 0 || header.payload_length != 2 + count * 6 {
        return Err(Error::Io(
            "JP2 channel-definition count disagrees with its payload".into(),
        ));
    }
    let mut validity = ChannelValidity::Color;
    let mut covered = writer_repeat(false, components)?;
    let mut associations = writer_repeat(65535, components)?;
    for index in 0..count {
        let mut entry = [0; 6];
        reader.read_exact_at(header.payload_offset + 2 + index * 6, &mut entry)?;
        let channel = u16::from_be_bytes(entry[..2].try_into().unwrap()) as usize;
        let kind = u16::from_be_bytes(entry[2..4].try_into().unwrap());
        let association = u16::from_be_bytes(entry[4..].try_into().unwrap()) as usize;
        if channel >= components || (association > components && association != 65535) {
            return Err(Error::Io(
                "JP2 channel definition references a nonexistent channel".into(),
            ));
        }
        associations[channel] = association;
        if std::mem::replace(&mut covered[channel], true) && validity != ChannelValidity::Alpha {
            validity = ChannelValidity::Unspecified;
        }
        match kind {
            1 | 2 => validity = ChannelValidity::Alpha,
            0 if association != 65535 => {}
            _ if validity != ChannelValidity::Alpha => validity = ChannelValidity::Unspecified,
            _ => {}
        }
    }
    if validity == ChannelValidity::Color && !covered.iter().all(|value| *value) {
        validity = ChannelValidity::Unspecified;
    }
    Ok((validity, associations))
}
