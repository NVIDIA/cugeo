// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

fn validate_metadata_text(text: &str) -> Result<()> {
    if text.chars().any(|c| {
        !matches!(c, '\t' | '\n' | '\r') && (c < ' ' || matches!(c, '\u{fffe}' | '\u{ffff}'))
    }) {
        return Err(Error::InvalidArgument(
            "creation metadata contains an invalid XML character".into(),
        ));
    }
    Ok(())
}

fn creation_area_or_point(
    catalog: Option<&crate::io::MetadataCatalog>,
) -> Result<Option<PixelInterpretation>> {
    let Some(catalog) = catalog else {
        return Ok(None);
    };
    let Some(domain) = catalog
        .domains
        .iter()
        .find(|domain| domain.band_index.is_none() && domain.name.is_empty())
    else {
        return Ok(None);
    };
    let Some(item) = domain.items.iter().find(|item| {
        item.key
            .as_deref()
            .is_some_and(|key| key.eq_ignore_ascii_case("AREA_OR_POINT"))
    }) else {
        return Ok(None);
    };
    match item.value.as_str() {
        "Area" => Ok(Some(PixelInterpretation::Area)),
        "Point" => Ok(Some(PixelInterpretation::Point)),
        "" => Ok(None),
        _ => Err(Error::InvalidArgument(
            "AREA_OR_POINT requires Area or Point".into(),
        )),
    }
}

fn validate_creation_metadata(profile: &RasterWriteProfile) -> Result<()> {
    use crate::io::{MetadataAvailability, MetadataDomainKind};
    for band in &profile.bands {
        for value in [band.description(), band.unit()].into_iter().flatten() {
            validate_metadata_text(value)?;
        }
        if profile.driver == RasterWriteDriver::Jp2
            && (band.description.is_some() || band.unit.is_some())
        {
            return Err(Error::Unsupported(
                "missing capability: standard JP2 band text persistence".into(),
            ));
        }
    }
    creation_area_or_point(profile.metadata.as_ref())?;
    let Some(catalog) = &profile.metadata else {
        return validate_creation_metadata_extent(profile);
    };
    if catalog.discovery != MetadataAvailability::Present
        || catalog.bands.len() != profile.bands.len()
    {
        return Err(Error::Unsupported(
            "unsupported meaning: incomplete creation metadata catalog".into(),
        ));
    }
    for (index, domain) in catalog.domains.iter().enumerate() {
        validate_metadata_text(&domain.name)?;
        if domain
            .band_index
            .is_some_and(|band| band >= profile.bands.len())
        {
            return Err(Error::InvalidArgument(
                "creation metadata band is out of range".into(),
            ));
        }
        if catalog.domains[..index].iter().any(|other| {
            other.band_index == domain.band_index && other.name.eq_ignore_ascii_case(&domain.name)
        }) {
            return Err(Error::InvalidArgument(
                "duplicate creation metadata domain".into(),
            ));
        }
        if domain.availability != MetadataAvailability::Present {
            return Err(Error::Unsupported(
                "unsupported meaning: unavailable creation metadata domain".into(),
            ));
        }
        if domain.name.eq_ignore_ascii_case("RPC") && profile.rpc.is_some() {
            return Err(Error::InvalidArgument(
                "typed and generic RPC metadata conflict".into(),
            ));
        }
        if [
            "IMAGE_STRUCTURE",
            "DERIVED_SUBDATASETS",
            "SUBDATASETS",
            "RPC",
            "GEOLOCATION",
        ]
        .iter()
        .any(|name| domain.name.eq_ignore_ascii_case(name))
        {
            return Err(Error::Unsupported(
                "unsupported meaning: creation domain has a typed or encoding authority".into(),
            ));
        }
        if profile.driver == RasterWriteDriver::Jp2 && domain.band_index.is_some() {
            return Err(Error::Unsupported(
                "missing capability: standard JP2 band domain persistence".into(),
            ));
        }
        let xml = domain
            .name
            .get(..4)
            .is_some_and(|name| name.eq_ignore_ascii_case("xml:"));
        if xml != (domain.kind == MetadataDomainKind::Xml) {
            return Err(Error::InvalidArgument(
                "XML creation domains require an xml: name and raw XML items".into(),
            ));
        }
        if xml && domain.items.len() != 1 {
            return Err(Error::Unsupported(
                "unsupported meaning: XML creation domain requires one document".into(),
            ));
        }
        for (position, item) in domain.items.iter().enumerate() {
            validate_metadata_text(&item.value)?;
            match (&item.key, domain.kind) {
                (None, MetadataDomainKind::Xml) => {
                    if !item.value.is_empty() {
                        crate::io::gdal_metadata::document(&item.value).map_err(
                            |error| match error {
                                Error::Io(message) => Error::InvalidArgument(message),
                                other => other,
                            },
                        )?;
                    }
                }
                (Some(key), MetadataDomainKind::KeyValue)
                    if !key.is_empty() && !key.contains('=') =>
                {
                    validate_metadata_text(key)?;
                    if domain.items[..position].iter().any(|other| {
                        other
                            .key
                            .as_ref()
                            .is_some_and(|other| other.eq_ignore_ascii_case(key))
                    }) {
                        return Err(Error::InvalidArgument(
                            "duplicate creation metadata key".into(),
                        ));
                    }
                    if domain.band_index.is_none()
                        && domain.name.is_empty()
                        && key.eq_ignore_ascii_case("NODATA_VALUES")
                    {
                        return Err(Error::Unsupported(
                            "unsupported meaning: NODATA_VALUES is a validity source".into(),
                        ));
                    }
                    if domain.name.is_empty()
                        && key.eq_ignore_ascii_case("AREA_OR_POINT")
                        && !item.value.is_empty()
                    {
                        if domain.band_index.is_some() {
                            return Err(Error::InvalidArgument(
                                "AREA_OR_POINT requires dataset scope".into(),
                            ));
                        }
                        let expected = match profile.pixel_interpretation {
                            PixelInterpretation::Area => "Area",
                            PixelInterpretation::Point => "Point",
                            PixelInterpretation::Absent => match item.value.as_str() {
                                "Area" | "Point" => item.value.as_str(),
                                _ => {
                                    return Err(Error::InvalidArgument(
                                        "AREA_OR_POINT requires Area or Point".into(),
                                    ))
                                }
                            },
                            _ => {
                                return Err(Error::Unsupported(
                                    "unsupported meaning: output pixel interpretation".into(),
                                ))
                            }
                        };
                        if domain.band_index.is_some() || item.value != expected {
                            return Err(Error::InvalidArgument(
                                "AREA_OR_POINT conflicts with pixel interpretation".into(),
                            ));
                        }
                    }
                }
                _ => {
                    return Err(Error::InvalidArgument(
                        "invalid creation metadata item kind or key".into(),
                    ))
                }
            }
        }
    }
    validate_creation_metadata_extent(profile)
}

fn validate_creation_metadata_extent(profile: &RasterWriteProfile) -> Result<()> {
    if profile.metadata.is_none()
        && profile
            .bands
            .iter()
            .all(|band| band.description.is_none() && band.unit.is_none())
    {
        return Ok(());
    }
    #[cfg(feature = "nvjpeg2k")]
    if profile.driver == RasterWriteDriver::Jp2 {
        if let Some(xml) = jp2_metadata_xml(profile)? {
            if xml.len() as u64 > crate::jpeg2000::MAX_GMLJP2_XML_BYTES {
                return Err(Error::Unsupported(
                    "resource limit: creation metadata exceeds JP2 XML parser extent".into(),
                ));
            }
        }
        return Ok(());
    }
    if let Some(xml) = gdal_metadata_xml(profile, true)? {
        // TIFF ASCII tag counts include their terminating NUL.
        if xml.len() >= MAX_METADATA_VALUE_BYTES {
            return Err(Error::Unsupported(
                "resource limit: creation metadata exceeds TIFF parser extent".into(),
            ));
        }
    }
    Ok(())
}

fn verify_creation_metadata(
    profile: &RasterWriteProfile,
    actual: &crate::io::MetadataCatalog,
) -> Result<()> {
    for (band, expected) in actual.bands.iter().zip(&profile.bands) {
        for (value, expected) in [
            (&band.description, expected.description()),
            (&band.unit, expected.unit()),
        ] {
            let value = match value {
                MetadataValue::Absent => None,
                MetadataValue::Present(value) => Some(value.as_str()),
                MetadataValue::Unsupported => {
                    return Err(Error::Io(
                        "reopened creation band text is unsupported".into(),
                    ))
                }
            };
            if value != expected {
                return Err(Error::Io(
                    "reopened creation band text differs from the write profile".into(),
                ));
            }
        }
    }
    if actual.bands.len() != profile.bands.len() {
        return Err(Error::Io(
            "reopened creation metadata band count differs".into(),
        ));
    }
    if let Some(expected) = &profile.metadata {
        for domain in &expected.domains {
            for item in &domain.items {
                if item.value.is_empty() {
                    continue;
                }
                let mut normalized = None;
                if profile.driver == RasterWriteDriver::Jp2 && item.key.is_none() {
                    let mut xml = writer_session::writer_text(
                        "<GDALMultiDomainMetadata><Metadata domain=\"xml:request\" format=\"xml\">",
                    )?;
                    let input = crate::io::gdal_metadata::document(&item.value)?;
                    xml.push_str(&item.value[input.root_element().range()])?;
                    xml.push_str("</Metadata></GDALMultiDomainMetadata>")?;
                    let document = crate::io::gdal_metadata::document(&xml)?;
                    let mut catalog = crate::io::catalog::GuardedCatalog::new(0)?;
                    crate::io::gdal_metadata::parse_multi_domain(&document, &xml, &mut catalog)?;
                    normalized = Some(catalog);
                }
                let expected_value = normalized
                    .as_ref()
                    .and_then(|catalog| {
                        catalog
                            .domains
                            .iter()
                            .find(|domain| domain.name == "xml:request")
                    })
                    .and_then(|domain| domain.items.first())
                    .map_or(item.value.as_str(), |value| value.value.as_str());
                let found = actual
                    .domain(domain.band_index, &domain.name)?
                    .filter(|value| value.availability == crate::io::MetadataAvailability::Present);
                let matches = found.is_some_and(|found| {
                    found.items.iter().any(|value| {
                        value
                            .key
                            .as_deref()
                            .zip(item.key.as_deref())
                            .is_some_and(|(a, b)| a.eq_ignore_ascii_case(b))
                            && value.value == item.value
                            || value.key.is_none()
                                && item.key.is_none()
                                && value.value == expected_value
                    })
                });
                if !matches {
                    return Err(Error::Io(
                        "reopened creation metadata item differs from the write profile".into(),
                    ));
                }
            }
        }
    }
    Ok(())
}

/// Primitive metadata rows are (scope, domain, key, value). None is dataset
/// scope; integer band scopes are zero-based. None keys carry raw XML.
pub(crate) fn creation_metadata_rows(
    values: &[RasterWriteValue<'_>],
    count: usize,
    retained: &mut WriterVec<crate::MemoryAdmissionLease>,
) -> Result<crate::io::MetadataCatalog> {
    use RasterWriteValue as V;
    if values.len() % 4 != 0 {
        return Err(Error::InvalidArgument(
            "creation metadata requires four values per item".into(),
        ));
    }
    let mut catalog = crate::io::catalog::GuardedCatalog::new(count)?;
    for row in values.chunks_exact(4) {
        let scope = match row[0] {
            V::None => None,
            V::Integer(band) => Some(
                usize::try_from(band)
                    .ok()
                    .filter(|band| *band < count)
                    .ok_or_else(|| {
                        Error::InvalidArgument("creation metadata band is out of range".into())
                    })?,
            ),
            _ => {
                return Err(Error::InvalidArgument(
                    "creation metadata scope requires a zero-based band or None".into(),
                ))
            }
        };
        let (V::Text(domain), V::Text(value)) = (row[1], row[3]) else {
            return Err(Error::InvalidArgument(
                "creation metadata domain and value require text".into(),
            ));
        };
        match row[2] {
            V::Text(key) => {
                if catalog.domain(scope, domain)?.is_some_and(|domain| {
                    domain.items.iter().any(|item| {
                        item.key
                            .as_deref()
                            .is_some_and(|other| other.eq_ignore_ascii_case(key))
                    })
                }) {
                    return Err(Error::InvalidArgument(
                        "duplicate creation metadata key".into(),
                    ));
                }
                catalog.append_item(scope, domain, key, value, !domain.is_empty())?;
            }
            V::None => {
                if catalog.domain(scope, domain)?.is_some() {
                    return Err(Error::InvalidArgument(
                        "duplicate XML creation domain".into(),
                    ));
                }
                catalog.replace_xml(scope, domain, writer_session::writer_text(value)?)?;
            }
            _ => {
                return Err(Error::InvalidArgument(
                    "creation metadata key requires text or None".into(),
                ))
            }
        }
    }
    catalog.finish(retained)
}

#[cfg(feature = "nvjpeg2k")]
fn jp2_metadata_xml(profile: &RasterWriteProfile) -> Result<Option<WriterVec<u8>>> {
    use crate::io::gdal_metadata::escape_xml;
    let Some(catalog) = &profile.metadata else {
        return Ok(None);
    };
    let mut xml = writer_copy(b"<GDALMultiDomainMetadata>")?;
    for domain in &catalog.domains {
        xml.extend_from_slice(b"<Metadata domain=\"")?;
        xml.extend_from_slice(escape_xml(&domain.name, true, true)?.as_bytes())?;
        if domain.kind == crate::io::MetadataDomainKind::Xml {
            xml.extend_from_slice(b"\" format=\"xml\">")?;
            for item in &domain.items {
                if !item.value.is_empty() {
                    let input = crate::io::gdal_metadata::document(&item.value)?;
                    xml.extend_from_slice(item.value[input.root_element().range()].as_bytes())?;
                }
            }
        } else {
            xml.extend_from_slice(b"\">")?;
            for item in &domain.items {
                if item.value.is_empty() {
                    continue;
                }
                xml.extend_from_slice(b"<MDI key=\"")?;
                xml.extend_from_slice(
                    escape_xml(item.key.as_deref().unwrap(), true, true)?.as_bytes(),
                )?;
                xml.extend_from_slice(b"\">")?;
                xml.extend_from_slice(escape_xml(&item.value, false, true)?.as_bytes())?;
                xml.extend_from_slice(b"</MDI>")?;
            }
        }
        xml.extend_from_slice(b"</Metadata>")?;
    }
    xml.extend_from_slice(b"</GDALMultiDomainMetadata>")?;
    Ok(Some(xml))
}

#[cfg(test)]
mod writer_metadata_tests {
    use super::*;

    /// Merge-tier reopen validation of omitted and changed requested metadata.
    #[test]
    fn reopened_metadata_mismatches_are_io_errors() {
        use crate::io::catalog::GuardedCatalog;
        let directory =
            std::env::temp_dir().join(format!("cugeo-metadata-verifier-{}", std::process::id()));
        std::fs::create_dir(&directory).unwrap();
        let build = |difference| {
            let mut catalog = GuardedCatalog::new(1).unwrap();
            if difference != 5 {
                catalog
                    .set(
                        None,
                        "custom",
                        "key",
                        if difference == 6 {
                            "changed"
                        } else {
                            "requested"
                        },
                    )
                    .unwrap();
            }
            if difference != 7 {
                catalog
                    .set(
                        Some(0),
                        "custom",
                        "band",
                        if difference == 8 {
                            "changed"
                        } else {
                            "requested-band"
                        },
                    )
                    .unwrap();
            }
            if difference != 9 {
                catalog
                    .replace_xml(
                        None,
                        "xml:doc",
                        writer_session::writer_text(if difference == 10 {
                            "<changed />"
                        } else {
                            "<requested />"
                        })
                        .unwrap(),
                    )
                    .unwrap();
            }
            let mut leases = WriterVec::empty();
            RasterWriteProfile::new(
                RasterWriteDriver::GeoTiff,
                7,
                5,
                NativeSampleType::U16,
                vec![WriteBandMetadata::new(ColorInterpretation::Gray)
                    .with_description(
                        if difference == 1 {
                            ""
                        } else if difference == 2 {
                            "changed"
                        } else {
                            "requested description"
                        }
                        .into(),
                    )
                    .with_unit(
                        if difference == 3 {
                            ""
                        } else if difference == 4 {
                            "changed"
                        } else {
                            "m/s"
                        }
                        .into(),
                    )],
            )
            .unwrap()
            .with_metadata(catalog.finish(&mut leases).unwrap())
            .unwrap()
        };
        let expected = build(0);
        for difference in 0..=10 {
            let path = directory.join(format!("{difference}.tif"));
            let gate = crate::MemoryAdmission::try_new(2 * 1024 * 1024, 2048).unwrap();
            let mut writer =
                RasterWriteSession::create(build(difference), path.clone(), gate.clone(), 64)
                    .unwrap();
            writer.close().unwrap();
            drop(writer);
            let reopened = crate::io::Dataset::open(&path).unwrap();
            let actual = reopened.info().image(0).unwrap().metadata();
            let verified = verify_creation_metadata(&expected, actual);
            if difference == 0 {
                verified.unwrap();
            } else {
                assert!(
                    matches!(verified, Err(Error::Io(_))),
                    "difference {difference}: {verified:?}"
                );
            }
            drop(reopened);
            assert_eq!(gate.info().unwrap().current_bytes, 0);
        }
        std::fs::remove_dir_all(directory).unwrap();
    }

    /// Merge-tier public creation admission; abort never runs an encoder.
    #[test]
    #[cfg(feature = "nvjpeg2k")]
    fn jp2_xml_extent_admission_preserves_destination_without_encoding() {
        use RasterWriteValue as V;
        let directory = std::env::temp_dir().join(format!(
            "cugeo-jp2-metadata-admission-{}",
            std::process::id()
        ));
        std::fs::create_dir(&directory).unwrap();
        let path = directory.join("output.jp2");
        std::fs::write(&path, b"old destination").unwrap();
        let large = "x".repeat(crate::jpeg2000::MAX_GMLJP2_XML_BYTES as usize);
        for (text, admitted) in [("λ & a=b", true), (large.as_str(), false)] {
            let metadata = [V::None, V::Text("custom"), V::Text("key"), V::Text(text)];
            let options = [
                RasterWriteOption {
                    key: "driver",
                    values: &[V::Text("nvJPEG2000")],
                },
                RasterWriteOption {
                    key: "width",
                    values: &[V::Integer(32)],
                },
                RasterWriteOption {
                    key: "height",
                    values: &[V::Integer(24)],
                },
                RasterWriteOption {
                    key: "count",
                    values: &[V::Integer(1)],
                },
                RasterWriteOption {
                    key: "dtype",
                    values: &[V::Text("uint16")],
                },
                RasterWriteOption {
                    key: "metadata",
                    values: &metadata,
                },
            ];
            let gate = crate::MemoryAdmission::try_new(128 * 1024 * 1024, 4096).unwrap();
            let result = RasterWriteSession::from_options(&options, &path, gate.clone(), 128);
            if admitted {
                let mut session = result.unwrap();
                assert!(session.is_open());
                assert!(session.receipt().is_none());
                assert_eq!(
                    session
                        .profile()
                        .metadata()
                        .unwrap()
                        .domain(None, "custom")
                        .unwrap()
                        .unwrap()
                        .items[0]
                        .value,
                    text
                );
                session.abort();
                drop(session);
            } else {
                assert!(matches!(result, Err(Error::Unsupported(_))));
            }
            assert_eq!(std::fs::read(&path).unwrap(), b"old destination");
            assert_eq!(std::fs::read_dir(&directory).unwrap().count(), 1);
            assert_eq!(gate.info().unwrap().current_bytes, 0);
        }
        std::fs::remove_dir_all(directory).unwrap();
    }
}
