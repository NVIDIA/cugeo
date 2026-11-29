// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

fn parse_gmljp2_box(
    reader: &dyn ReadAt,
    header: BoxHeader,
    depth: usize,
    metadata: &mut WriterVec<Jpeg2000XmlMetadata>,
    label: Option<&str>,
    xml_counter: &mut usize,
    gdal_metadata_seen: &mut bool,
) -> Result<Option<GmlJp2Metadata>> {
    if depth > 8 {
        return Err(Error::Unsupported(
            "GMLJP2 association nesting exceeds the supported depth".into(),
        ));
    }
    if header.kind == *b"xml " {
        if header.payload_length == 0 || header.payload_length > MAX_GMLJP2_XML_BYTES {
            return Err(Error::Unsupported(format!(
                "GMLJP2 XML payload has unsupported size {}",
                header.payload_length
            )));
        }
        let mut bytes = writer_zeroed(
            usize::try_from(header.payload_length)
                .map_err(|_| Error::Unsupported("GMLJP2 XML payload exceeds size_t".into()))?,
        )?;
        reader.read_exact_at(header.payload_offset, &mut bytes)?;
        let bytes = crate::io::gdal_metadata::c_string(&bytes);
        let structured = bytes.starts_with(b"<GDALMultiDomainMetadata>");
        if structured {
            if depth != 0 {
                return Ok(None);
            }
            if *gdal_metadata_seen {
                return Ok(None);
            }
            *gdal_metadata_seen = true;
        }
        let xml = std::str::from_utf8(bytes).ok();
        let mut catalog = None;
        if xml.is_none() && structured {
            let mut unavailable = crate::io::catalog::GuardedCatalog::new(0)?;
            unavailable.set_discovery(crate::io::MetadataAvailability::Unsupported);
            catalog = Some(unavailable);
        }
        let name = if structured {
            if let Some(xml) = xml {
                let document = crate::io::gdal_metadata::document(xml)?;
                let mut parsed = crate::io::catalog::GuardedCatalog::new(0)?;
                crate::io::gdal_metadata::parse_multi_domain(&document, xml, &mut parsed)?;
                catalog = Some(parsed);
            }
            writer_text("gdal.metadata")?
        } else if let Some(label) = label {
            GuardedString::from_bytes(writer_format(format_args!("xml:{label}"))?)?
        } else {
            let name = GuardedString::from_bytes(writer_format(format_args!(
                "xml:BOX_{}",
                *xml_counter
            ))?)?;
            *xml_counter += 1;
            name
        };
        let mut validity_inspected = false;
        let mut gml = None;
        if let Some(xml) = xml.filter(|_| !structured) {
            if is_gml_document(xml, label) {
                let document = crate::io::gdal_metadata::document(xml)?;
                if !xml.contains("<gml:FeatureCollection") {
                    return Err(Error::Unsupported(
                        "GMLJP2 XML is not a supported root FeatureCollection".into(),
                    ));
                }
                gml = Some(parse_gmljp2_rectified_grid(xml)?);
                validity_inspected = inspected_gml_validity(&document);
            }
        }
        metadata.push(Jpeg2000XmlMetadata {
            validity_inspected,
            xmp: false,
            name,
            value: xml.map(writer_text).transpose()?,
            catalog,
        })?;
        return Ok(gml);
    }
    if header.kind != *b"asoc" {
        return Ok(None);
    }

    let mut found = None;
    let mut association_label = None;
    let mut unavailable_label = false;
    let mut offset = header.payload_offset;
    while offset < header.end {
        let child = read_box_header(reader, offset, header.end, "GMLJP2 association child")?;
        if child.kind == *b"lbl " {
            if child.payload_length > MAX_GMLJP2_XML_BYTES {
                return Err(Error::Unsupported(
                    "JP2 association label exceeds metadata limit".into(),
                ));
            }
            let mut bytes = writer_zeroed(child.payload_length as usize)?;
            reader.read_exact_at(child.payload_offset, &mut bytes)?;
            association_label = std::str::from_utf8(crate::io::gdal_metadata::c_string(&bytes))
                .ok()
                .map(writer_text)
                .transpose()?;
            unavailable_label = association_label.is_none();
        }
        if matches!(&child.kind, b"xml " | b"asoc") {
            let mut nested = writer_vec(0)?;
            let value = parse_gmljp2_box(
                reader,
                child,
                depth + 1,
                &mut nested,
                association_label.as_deref(),
                xml_counter,
                gdal_metadata_seen,
            )?;
            if unavailable_label {
                let mut index = 0;
                while index < nested.len() {
                    if nested[index].catalog.is_some() {
                        index += 1;
                    } else {
                        nested.remove(index);
                    }
                }
                let mut unknown = crate::io::catalog::GuardedCatalog::new(0)?;
                unknown.set_discovery(crate::io::MetadataAvailability::Unavailable);
                nested.push(Jpeg2000XmlMetadata {
                    validity_inspected: false,
                    xmp: false,
                    name: writer_text("")?,
                    value: None,
                    catalog: Some(unknown),
                })?;
            }
            metadata.append(&mut nested)?;
            if let Some(value) = value {
                if found.is_some() {
                    return Err(Error::Unsupported(
                        "JP2 contains multiple GMLJP2 root instances".into(),
                    ));
                }
                found = Some(value);
            }
        }
        offset = child.end;
    }
    Ok(found)
}

fn is_gml_document(mut text: &str, label: Option<&str>) -> bool {
    if label == Some("gml.root-instance") {
        return true;
    }
    loop {
        text = text.trim_start();
        let delimiter = if text.starts_with("<?") {
            "?>"
        } else if text.starts_with("<!--") {
            "-->"
        } else {
            break;
        };
        let Some(end) = text.find(delimiter) else {
            return false;
        };
        text = &text[end + delimiter.len()..];
    }
    text.starts_with("<gml:")
}

fn parse_gmljp2_rectified_grid(xml: &str) -> Result<GmlJp2Metadata> {
    if !xml.contains("<gml:RectifiedGrid dimension=\"2\"")
        || !xml.contains("<gml:sequenceRule order=\"+x-y\">Linear</gml:sequenceRule>")
    {
        return Err(Error::Unsupported(
            "GMLJP2 is not the supported two-dimensional +x-y RectifiedGrid profile".into(),
        ));
    }
    let low = parse_pair(unique_tag_text(xml, "gml:low")?, "GMLJP2 grid low")?;
    let high = parse_pair(unique_tag_text(xml, "gml:high")?, "GMLJP2 grid high")?;
    for (low, high) in [(low.0, high.0), (low.1, high.1)] {
        if low.fract() != 0.0 || high.fract() != 0.0 || high < low {
            return Err(Error::Unsupported(
                "GMLJP2 GridEnvelope is not a finite increasing integer range".into(),
            ));
        }
    }
    let width = (high.0 - low.0 + 1.0) as usize;
    let height = (high.1 - low.1 + 1.0) as usize;
    if width == 0 || height == 0 {
        return Err(Error::Unsupported(
            "GMLJP2 GridEnvelope has empty dimensions".into(),
        ));
    }

    let point_start = xml
        .find("<gml:Point ")
        .ok_or_else(|| Error::Unsupported("GMLJP2 RectifiedGrid origin Point is missing".into()))?;
    let point_end = xml[point_start..]
        .find('>')
        .map(|value| point_start + value)
        .ok_or_else(|| Error::Unsupported("GMLJP2 origin Point is malformed".into()))?;
    let epsg = parse_gml_epsg(&xml[point_start..=point_end])?;
    if !(32601..=32660).contains(&epsg) && !(32701..=32760).contains(&epsg) {
        return Err(Error::Unsupported(format!(
            "GMLJP2 projected EPSG:{epsg} is outside the supported UTM profile"
        )));
    }
    let origin = parse_pair(unique_tag_text(xml, "gml:pos")?, "GMLJP2 origin")?;
    let vectors = tag_texts(xml, "gml:offsetVector")?;
    if vectors.len() != 2 {
        return Err(Error::Unsupported(format!(
            "GMLJP2 RectifiedGrid requires exactly two offset vectors, found {}",
            vectors.len()
        )));
    }
    let x = parse_pair(vectors[0], "GMLJP2 first offset vector")?;
    let y = parse_pair(vectors[1], "GMLJP2 second offset vector")?;
    let determinant = x.0 * y.1 - x.1 * y.0;
    if !determinant.is_finite() || determinant == 0.0 {
        return Err(Error::Unsupported(
            "GMLJP2 offset vectors do not define a finite invertible grid".into(),
        ));
    }
    let transform = [
        origin.0 - 0.5 * (x.0 + y.0),
        x.0,
        y.0,
        origin.1 - 0.5 * (x.1 + y.1),
        x.1,
        y.1,
    ];
    if !transform.iter().all(|value| value.is_finite()) {
        return Err(Error::Unsupported(
            "GMLJP2 affine transform contains a non-finite value".into(),
        ));
    }
    Ok(GmlJp2Metadata {
        georeference: Georeference::projected_area(transform, epsg).scoped_clone()?,
        width,
        height,
    })
}

fn unique_tag_text<'a>(xml: &'a str, tag: &str) -> Result<&'a str> {
    let values = tag_texts(xml, tag)?;
    if values.len() != 1 {
        return Err(Error::Unsupported(format!(
            "GMLJP2 requires exactly one {tag} element, found {}",
            values.len()
        )));
    }
    Ok(values[0])
}

fn tag_texts<'a>(xml: &'a str, tag: &str) -> Result<WriterVec<&'a str>> {
    let opening = GuardedString::from_bytes(writer_format(format_args!("<{tag}"))?)?;
    let closing = GuardedString::from_bytes(writer_format(format_args!("</{tag}>"))?)?;
    let mut values = writer_vec(0)?;
    let mut rest = xml;
    while let Some(start) = rest.find(&*opening) {
        let after_start = &rest[start + opening.len()..];
        let content_start = after_start
            .find('>')
            .ok_or_else(|| Error::Unsupported(format!("GMLJP2 {tag} element is malformed")))?
            + 1;
        let after_open = &after_start[content_start..];
        let content_end = after_open
            .find(&*closing)
            .ok_or_else(|| Error::Unsupported(format!("GMLJP2 {tag} element is unclosed")))?;
        values.push(after_open[..content_end].trim())?;
        rest = &after_open[content_end + closing.len()..];
    }
    Ok(values)
}

fn parse_pair(value: &str, label: &str) -> Result<(f64, f64)> {
    let mut values = writer_vec(0)?;
    for part in value.split_ascii_whitespace() {
        values.push(
            part.parse::<f64>()
                .map_err(|_| Error::Unsupported(format!("{label} is not numeric")))?,
        )?;
    }
    if values.len() != 2 || !values.iter().all(|value| value.is_finite()) {
        return Err(Error::Unsupported(format!(
            "{label} must contain exactly two finite numbers"
        )));
    }
    Ok((values[0], values[1]))
}

fn parse_gml_epsg(point: &str) -> Result<u32> {
    let marker = "srsName=\"urn:ogc:def:crs:EPSG::";
    let start = point
        .find(marker)
        .map(|value| value + marker.len())
        .ok_or_else(|| Error::Unsupported("GMLJP2 origin CRS is not an EPSG URN".into()))?;
    let end = point[start..]
        .find('"')
        .map(|value| start + value)
        .ok_or_else(|| Error::Unsupported("GMLJP2 origin CRS URN is malformed".into()))?;
    point[start..end]
        .parse::<u32>()
        .map_err(|_| Error::Unsupported("GMLJP2 origin EPSG code is invalid".into()))
}
