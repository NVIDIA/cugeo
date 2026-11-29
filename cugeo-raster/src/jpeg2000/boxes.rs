// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

fn inspect_native(reader: &dyn ReadAt) -> Result<NativeInfo> {
    if reader.length() < 2 {
        return Err(Error::Io("JPEG2000 signature is truncated".into()));
    }
    let mut prefix = [0u8; 12];
    let prefix_length = usize::try_from(reader.length().min(prefix.len() as u64)).unwrap();
    reader.read_exact_at(0, &mut prefix[..prefix_length])?;
    if prefix_length >= JP2_SIGNATURE.len() && prefix == JP2_SIGNATURE {
        inspect_jp2(reader)
    } else if prefix[0..2] == [0xff, 0x4f] {
        let codestream = parse_codestream(reader, 0, reader.length())?;
        let metadata = jpeg2000_catalog(&codestream)?.into_owned()?;
        Ok(NativeInfo {
            color_interpretations: writer_repeat(
                ColorInterpretation::Undefined,
                codestream.components,
            )?,
            mask_validity: NativeMaskValidity {
                channels: ChannelValidity::Color,
                metadata_inspected: true,
            },
            metadata,
            container: Jpeg2000ContainerKind::J2k,
            codestream,
            georeference: None,
            metadata_authority: Jpeg2000MetadataAuthority::None,
            write_metadata: None,
        })
    } else {
        Err(Error::Unsupported(
            "input is neither a JP2 signature box nor a raw J2K codestream".into(),
        ))
    }
}

fn jpeg2000_catalog(info: &CodestreamInfo) -> Result<crate::io::catalog::GuardedCatalog> {
    let mut catalog = crate::io::catalog::GuardedCatalog::new(info.components)?;
    if info.components > 1 {
        catalog.set(None, "IMAGE_STRUCTURE", "INTERLEAVE", "PIXEL")?;
    }
    for band in 0..info.components {
        catalog.set(Some(band), "IMAGE_STRUCTURE", "COMPRESSION", "JPEG2000")?;
        if info.precision % 8 != 0 {
            catalog.set(
                Some(band),
                "IMAGE_STRUCTURE",
                "NBITS",
                &crate::tiff::writer_session::GuardedString::from_bytes(
                    crate::tiff::writer_session::writer_format(format_args!("{}", info.precision))?,
                )?,
            )?;
        }
    }
    if let Some(value) = info.reversibility {
        catalog.append_item(
            None,
            "IMAGE_STRUCTURE",
            "COMPRESSION_REVERSIBILITY",
            value,
            info.components > 1,
        )?;
        catalog
            .ensure_domain(
                None,
                "IMAGE_STRUCTURE",
                crate::io::MetadataDomainKind::KeyValue,
                info.components > 1,
            )?
            .listed = info.components > 1;
    } else {
        catalog.unsupported(None, "IMAGE_STRUCTURE")?;
        catalog
            .ensure_domain(
                None,
                "IMAGE_STRUCTURE",
                crate::io::MetadataDomainKind::KeyValue,
                info.components > 1,
            )?
            .listed = info.components > 1;
    }
    catalog.set_origins(|_| true, crate::io::MetadataOrigin::Encoding);
    Ok(catalog)
}

fn inspect_jp2(reader: &dyn ReadAt) -> Result<NativeInfo> {
    let mut offset = 0u64;
    let mut signature_seen = false;
    let mut file_type_seen = false;
    let mut header_info = None;
    let mut codestream_range = None;
    let mut georeference = None;
    let mut metadata_authority = Jpeg2000MetadataAuthority::None;
    let mut gml_dimensions = None;
    let mut write_metadata = None;
    let mut xml_metadata = writer_vec(0)?;
    let mut xml_counter = 0;
    let mut gdal_metadata_seen = false;
    let mut uninspected_metadata = false;
    let mut unavailable_catalog = false;
    let mut embedded_validity_inspected = true;
    while offset < reader.length() {
        let header = read_box_header(reader, offset, reader.length(), "JP2 top-level box")?;
        match &header.kind {
            b"jP  " => {
                if signature_seen || offset != 0 || header.end != 12 {
                    return Err(Error::Io("duplicate or malformed JP2 signature box".into()));
                }
                let mut signature = [0u8; 4];
                reader.read_exact_at(header.payload_offset, &mut signature)?;
                if signature != [0x0d, 0x0a, 0x87, 0x0a] {
                    return Err(Error::Io("JP2 signature payload is invalid".into()));
                }
                signature_seen = true;
            }
            b"ftyp" => {
                if file_type_seen {
                    return Err(Error::Io("JP2 contains duplicate file-type boxes".into()));
                }
                validate_jp2_file_type(reader, header)?;
                file_type_seen = true;
            }
            b"jp2h" => {
                if header_info.is_some() {
                    return Err(Error::Io("JP2 contains duplicate header boxes".into()));
                }
                header_info = Some(parse_jp2_header(reader, header)?);
            }
            b"jp2c" => {
                if codestream_range.is_some() {
                    return Err(Error::Unsupported(
                        "JP2 contains multiple codestream boxes".into(),
                    ));
                }
                codestream_range = Some((header.payload_offset, header.payload_length));
            }
            b"uuid" => {
                if header.payload_length < GEOJP2_UUID.len() as u64 {
                    return Err(Error::Io("JP2 UUID box is truncated".into()));
                }
                let mut uuid = [0u8; 16];
                reader.read_exact_at(header.payload_offset, &mut uuid)?;
                if uuid == GEOJP2_UUID {
                    if georeference.is_some() {
                        return Err(Error::Io("JP2 contains duplicate GeoJP2 UUID boxes".into()));
                    }
                    let tiff_length = header.payload_length - 16;
                    if tiff_length == 0 || tiff_length > MAX_GEOJP2_BYTES {
                        return Err(Error::Unsupported(format!(
                            "GeoJP2 TIFF payload has unsupported size {tiff_length}"
                        )));
                    }
                    let mut bytes = writer_zeroed(usize::try_from(tiff_length).map_err(|_| {
                        Error::Unsupported("GeoJP2 TIFF payload exceeds size_t".into())
                    })?)?;
                    reader.read_exact_at(header.payload_offset + 16, &mut bytes)?;
                    let embedded = parse_embedded_geotiff(&bytes)?;
                    embedded_validity_inspected &= embedded.validity_inspected;
                    georeference = Some(embedded.georeference);
                    metadata_authority = Jpeg2000MetadataAuthority::GeoJp2;
                } else if uuid
                    == [
                        0xbe, 0x7a, 0xcf, 0xcb, 0x97, 0xa9, 0x42, 0xe8, 0x9c, 0x71, 0x99, 0x94,
                        0x91, 0xe3, 0xaf, 0xac,
                    ]
                {
                    let length = header.payload_length - 16;
                    if length > MAX_GMLJP2_XML_BYTES {
                        return Err(Error::Unsupported("JP2 XMP exceeds metadata limit".into()));
                    }
                    let mut bytes = writer_zeroed(length as usize)?;
                    reader.read_exact_at(header.payload_offset + 16, &mut bytes)?;
                    let text = std::str::from_utf8(crate::io::gdal_metadata::c_string(&bytes)).ok();
                    xml_metadata.push(Jpeg2000XmlMetadata {
                        validity_inspected: false,
                        xmp: true,
                        name: writer_text("xml:XMP")?,
                        value: text.map(writer_text).transpose()?,
                        catalog: None,
                    })?;
                } else if uuid == CUGEO_RASTER_JP2_METADATA_UUID {
                    if write_metadata.is_some() {
                        return Err(Error::Io(
                            "JP2 contains duplicate cugeo-raster metadata UUID boxes".into(),
                        ));
                    }
                    let payload_length = header.payload_length - 16;
                    if payload_length == 0 || payload_length > MAX_CUGEO_RASTER_JP2_METADATA_BYTES {
                        return Err(Error::Unsupported(format!(
                            "cugeo-raster JP2 metadata payload has unsupported size {payload_length}"
                        )));
                    }
                    let mut bytes =
                        writer_zeroed(usize::try_from(payload_length).map_err(|_| {
                            Error::Unsupported("cugeo-raster JP2 metadata exceeds size_t".into())
                        })?)?;
                    reader.read_exact_at(header.payload_offset + 16, &mut bytes)?;
                    write_metadata = Some(parse_cugeo_raster_jp2_metadata(&bytes)?);
                } else {
                    uninspected_metadata = true;
                    unavailable_catalog = true;
                }
            }
            b"xml " | b"asoc" => {
                if let Some(gml) = parse_gmljp2_box(
                    reader,
                    header,
                    0,
                    &mut xml_metadata,
                    None,
                    &mut xml_counter,
                    &mut gdal_metadata_seen,
                )? {
                    if georeference.is_some() {
                        return Err(Error::Unsupported(
                            "JP2 contains multiple georeferencing authorities".into(),
                        ));
                    }
                    georeference = Some(gml.georeference);
                    gml_dimensions = Some((gml.width, gml.height));
                    metadata_authority = Jpeg2000MetadataAuthority::GmlJp2;
                }
            }
            b"free" | b"skip" => {}
            b"rreq" | b"uinf" => uninspected_metadata = true,
            _ => {
                uninspected_metadata = true;
                unavailable_catalog = true;
            }
        }
        offset = header.end;
    }
    if !signature_seen {
        return Err(Error::Io("JP2 signature box is missing".into()));
    }
    if !file_type_seen {
        return Err(Error::Io("JP2 file-type box is missing".into()));
    }
    let (header_info, channels, color_interpretations) =
        header_info.ok_or_else(|| Error::Io("JP2 header box is missing".into()))?;
    let (codestream_offset, codestream_length) =
        codestream_range.ok_or_else(|| Error::Io("JP2 codestream box is missing".into()))?;
    let codestream = parse_codestream(reader, codestream_offset, codestream_length)?;
    if codestream.width != header_info.width
        || codestream.height != header_info.height
        || codestream.components != header_info.components
        || codestream.precision != header_info.precision
    {
        return Err(Error::Io(
            "JP2 header and codestream image descriptions disagree".into(),
        ));
    }
    if let Some((width, height)) = gml_dimensions {
        if width != codestream.width || height != codestream.height {
            return Err(Error::Unsupported(format!(
                "GMLJP2 grid dimensions {width}x{height} disagree with codestream {}x{}",
                codestream.width, codestream.height
            )));
        }
    }
    if let Some(metadata) = write_metadata.as_ref() {
        if metadata.bands.len() != codestream.components
            || metadata.sample_type.size() != dtype_for_precision(codestream.precision)?.size()
        {
            return Err(Error::Io(
                "cugeo-raster JP2 metadata disagrees with the codestream schema".into(),
            ));
        }
    }
    let mut metadata = jpeg2000_catalog(&codestream)?;
    if unavailable_catalog {
        metadata.set_discovery(crate::io::MetadataAvailability::Unavailable);
    }
    for xml in xml_metadata
        .iter()
        .filter(|xml| xml.xmp)
        .chain(xml_metadata.iter().filter(|xml| !xml.xmp))
    {
        if xml.catalog.is_none() {
            if let Some(value) = &xml.value {
                metadata.xml(&xml.name, value)?;
            } else {
                metadata.unsupported(None, &xml.name)?;
                metadata
                    .ensure_domain(None, &xml.name, crate::io::MetadataDomainKind::Xml, true)?
                    .kind = crate::io::MetadataDomainKind::Xml;
            }
        }
    }
    let metadata_inspected = !uninspected_metadata
        && embedded_validity_inspected
        && xml_metadata.iter().all(inspected_mask_metadata);
    for parsed in xml_metadata.into_iter().filter_map(|xml| xml.catalog) {
        if parsed.discovery != crate::io::MetadataAvailability::Present {
            metadata.set_discovery(parsed.discovery);
        }
        metadata.merge_domains(parsed)?;
    }
    let owned_rpc = write_metadata.as_ref().and_then(|value| value.rpc.as_ref());
    let geo_rpc = georeference
        .as_ref()
        .and_then(|value| value.rpc())
        .filter(|rpc| rpc.geotiff_tag().is_some());
    if owned_rpc
        .zip(geo_rpc)
        .is_some_and(|(left, right)| left != right)
    {
        return Err(Error::Io("JP2 RPC declarations disagree".into()));
    }
    let text_rpc = crate::RpcMetadata::from_catalog(&metadata)?;
    let selected_rpc = owned_rpc.cloned().or(text_rpc).or_else(|| geo_rpc.cloned());
    if let Some(rpc) = &selected_rpc {
        rpc.catalog(&mut metadata)?;
    }
    crate::io::Georeference::replace_rpc(&mut georeference, selected_rpc)?;
    Ok(NativeInfo {
        color_interpretations,
        mask_validity: NativeMaskValidity {
            channels,
            metadata_inspected,
        },
        metadata: metadata.into_owned()?,
        container: Jpeg2000ContainerKind::Jp2,
        codestream,
        georeference,
        metadata_authority,
        write_metadata,
    })
}
