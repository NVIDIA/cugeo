// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

struct WriteTag {
    id: u16,
    field_type: u16,
    count: u64,
    bytes: WriterVec<u8>,
}

impl WriteTag {
    fn payload(
        id: u16,
        field_type: u16,
        count: usize,
        element: usize,
        values: impl Iterator<Item = u8>,
    ) -> Result<Self> {
        let length = count
            .checked_mul(element)
            .ok_or_else(|| Error::ResourceLimit("TIFF tag payload overflows".into()))?;
        let mut bytes = writer_vec(length)?;
        for value in values {
            bytes.push(value)?;
        }
        Ok(Self {
            id,
            field_type,
            count: count as u64,
            bytes,
        })
    }
    fn short(id: u16, values: &[u16]) -> Result<Self> {
        Self::payload(
            id,
            3,
            values.len(),
            2,
            values.iter().flat_map(|v| v.to_le_bytes()),
        )
    }
    fn short_repeat(id: u16, value: u16, count: usize) -> Result<Self> {
        Self::payload(
            id,
            3,
            count,
            2,
            (0..count).flat_map(|_| value.to_le_bytes()),
        )
    }
    fn long(id: u16, values: &[u32]) -> Result<Self> {
        Self::payload(
            id,
            4,
            values.len(),
            4,
            values.iter().flat_map(|v| v.to_le_bytes()),
        )
    }
    fn long8(id: u16, values: &[u64]) -> Result<Self> {
        Self::payload(
            id,
            16,
            values.len(),
            8,
            values.iter().flat_map(|v| v.to_le_bytes()),
        )
    }
    fn double(id: u16, values: &[f64]) -> Result<Self> {
        Self::payload(
            id,
            12,
            values.len(),
            8,
            values.iter().flat_map(|v| v.to_bits().to_le_bytes()),
        )
    }
    fn ascii(id: u16, value: &[u8]) -> Result<Self> {
        let count = value
            .len()
            .checked_add(1)
            .ok_or_else(|| Error::ResourceLimit("TIFF ASCII tag extent overflows".into()))?;
        Self::payload(
            id,
            2,
            count,
            1,
            value.iter().copied().chain(std::iter::once(0)),
        )
    }
}

impl TiffWriteVariant {
    const fn count_size(self) -> usize {
        match self {
            Self::Classic => 2,
            Self::Big => 8,
            Self::Auto => unreachable!(),
        }
    }

    const fn entry_size(self) -> usize {
        match self {
            Self::Classic => 12,
            Self::Big => 20,
            Self::Auto => unreachable!(),
        }
    }

    const fn inline_size(self) -> usize {
        match self {
            Self::Classic => 4,
            Self::Big => 8,
            Self::Auto => unreachable!(),
        }
    }
}

fn append_georeference_tags(
    profile: &RasterWriteProfile,
    tags: &mut WriterVec<WriteTag>,
) -> Result<()> {
    let Some(mut transform) = profile.transform else {
        return Ok(());
    };
    let crs = profile
        .crs
        .as_ref()
        .ok_or_else(|| Error::Internal("validated georeference is missing its CRS".into()))?;
    if profile.pixel_interpretation == PixelInterpretation::Point {
        transform[0] += 0.5 * transform[1] + 0.5 * transform[2];
        transform[3] += 0.5 * transform[4] + 0.5 * transform[5];
    }
    let [c, a, b, f, d, e] = transform;
    if b == 0.0 && d == 0.0 && a > 0.0 && e < 0.0 {
        tags.push(WriteTag::double(TAG_MODEL_PIXEL_SCALE, &[a, -e, 0.0])?)?;
        tags.push(WriteTag::double(
            TAG_MODEL_TIEPOINT,
            &[0.0, 0.0, 0.0, c, f, 0.0],
        )?)?;
    } else {
        tags.push(WriteTag::double(
            TAG_MODEL_TRANSFORMATION,
            &[
                a, b, 0.0, c, d, e, 0.0, f, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0,
            ],
        )?)?;
    }
    let epsg = u16::try_from(
        crs.epsg()
            .ok_or_else(|| Error::Internal("validated EPSG CRS has no code".into()))?,
    )
    .map_err(|_| Error::Unsupported("GeoTIFF EPSG code exceeds uint16".into()))?;
    let raster_type = match profile.pixel_interpretation {
        PixelInterpretation::Area => 1,
        PixelInterpretation::Point => 2,
        _ => {
            return Err(Error::Internal(
                "validated georeference has no raster type".into(),
            ))
        }
    };
    let (model_type, crs_key) = match crs.kind() {
        CrsKind::ProjectedEpsg => (1, GEO_KEY_PROJECTED_CS_TYPE),
        CrsKind::GeographicEpsg => (2, GEO_KEY_GEOGRAPHIC_TYPE),
        _ => return Err(Error::Internal("validated CRS kind changed".into())),
    };
    let directory = [
        1,
        1,
        0,
        3,
        1024,
        0,
        1,
        model_type,
        GEO_KEY_RASTER_TYPE,
        0,
        1,
        raster_type,
        crs_key,
        0,
        1,
        epsg,
    ];
    tags.push(WriteTag::short(TAG_GEO_KEY_DIRECTORY, &directory)?)?;
    Ok(())
}

fn gdal_metadata_xml(
    profile: &RasterWriteProfile,
    user_metadata: bool,
) -> Result<Option<WriterVec<u8>>> {
    use crate::io::gdal_metadata::escape_xml;
    if (!user_metadata || profile.metadata.is_none())
        && profile.bands.iter().all(|band| {
            band.scale.is_none()
                && band.offset.is_none()
                && (!user_metadata || (band.description.is_none() && band.unit.is_none()))
        })
    {
        return Ok(None);
    }
    let mut xml = writer_copy(b"<GDALMetadata>")?;
    for (sample, band) in profile.bands.iter().enumerate() {
        if let Some(scale) = band.scale {
            xml.extend_from_slice(&writer_format(format_args!(
                "<Item name=\"SCALE\" sample=\"{sample}\" role=\"scale\">{scale}</Item>"
            ))?)?;
        }
        if let Some(offset) = band.offset {
            xml.extend_from_slice(&writer_format(format_args!(
                "<Item name=\"OFFSET\" sample=\"{sample}\" role=\"offset\">{offset}</Item>"
            ))?)?;
        }
        for (role, value) in [
            ("description", band.description()),
            ("unittype", band.unit()),
        ] {
            if let Some(value) = value.filter(|_| user_metadata) {
                xml.extend_from_slice(&writer_format(format_args!(
                    "<Item name=\"{role}\" sample=\"{sample}\" role=\"{role}\">"
                ))?)?;
                xml.extend_from_slice(
                    escape_xml(&escape_xml(value, false, true)?, false, true)?.as_bytes(),
                )?;
                xml.extend_from_slice(b"</Item>")?;
            }
        }
    }
    if let Some(catalog) = profile.metadata.as_ref().filter(|_| user_metadata) {
        for domain in &catalog.domains {
            for item in &domain.items {
                if item.value.is_empty() {
                    continue;
                }
                xml.extend_from_slice(b"<Item name=\"")?;
                xml.extend_from_slice(
                    escape_xml(item.key.as_deref().unwrap_or("doc"), true, true)?.as_bytes(),
                )?;
                xml.extend_from_slice(b"\" domain=\"")?;
                xml.extend_from_slice(escape_xml(&domain.name, true, true)?.as_bytes())?;
                xml.extend_from_slice(b"\"")?;
                if let Some(sample) = domain.band_index {
                    xml.extend_from_slice(&writer_format(format_args!(" sample=\"{sample}\""))?)?;
                }
                xml.extend_from_slice(b">")?;
                xml.extend_from_slice(
                    escape_xml(&escape_xml(&item.value, false, true)?, false, true)?.as_bytes(),
                )?;
                xml.extend_from_slice(b"</Item>")?;
            }
        }
    }
    xml.extend_from_slice(b"</GDALMetadata>")?;
    Ok(Some(xml))
}

fn offset_tag(variant: TiffWriteVariant, id: u16, values: &[u64]) -> Result<WriteTag> {
    match variant {
        TiffWriteVariant::Classic => {
            let count = values
                .len()
                .checked_mul(4)
                .ok_or_else(|| Error::ResourceLimit("TIFF offset payload overflows".into()))?;
            let mut bytes = writer_vec(count)?;
            for &value in values {
                let value = u32::try_from(value).map_err(|_| {
                    Error::Unsupported(format!("classic TIFF tag {id} exceeds uint32"))
                })?;
                bytes.extend_from_slice(&value.to_le_bytes())?;
            }
            Ok(WriteTag {
                id,
                field_type: 4,
                count: values.len() as u64,
                bytes,
            })
        }
        TiffWriteVariant::Big => WriteTag::long8(id, values),
        TiffWriteVariant::Auto => Err(Error::Internal(
            "automatic TIFF variant was not resolved during planning".into(),
        )),
    }
}

fn serialize_ifd(
    variant: TiffWriteVariant,
    ifd_offset: u64,
    mut tags: WriterVec<WriteTag>,
    next_ifd_offset: u64,
) -> Result<WriterVec<u8>> {
    tags.sort_unstable_by_key(|tag| tag.id);
    if tags.windows(2).any(|pair| pair[0].id == pair[1].id) {
        return Err(Error::Internal(
            "TIFF writer generated duplicate tags".into(),
        ));
    }
    if variant == TiffWriteVariant::Classic && tags.len() > u16::MAX as usize {
        return Err(Error::Unsupported(
            "classic TIFF image directory has too many entries".into(),
        ));
    }
    let structure_size = variant
        .count_size()
        .checked_add(
            tags.len()
                .checked_mul(variant.entry_size())
                .ok_or_else(|| {
                    Error::ResourceLimit("TIFF image directory entry bytes overflow".into())
                })?,
        )
        .and_then(|value| value.checked_add(variant.inline_size()))
        .ok_or_else(|| Error::ResourceLimit("TIFF image directory size overflows".into()))?;
    let mut external_cursor = structure_size;
    let mut external_offsets = writer_vec(tags.len())?;
    for tag in &tags {
        let expected = tag
            .count
            .checked_mul(field_type_size(tag.field_type).ok_or_else(|| {
                Error::Internal(format!("unsupported writer field type {}", tag.field_type))
            })? as u64)
            .ok_or_else(|| Error::ResourceLimit("TIFF tag byte count overflows".into()))?;
        if expected != tag.bytes.len() as u64 {
            return Err(Error::Internal(format!(
                "TIFF tag {} count does not match bytes",
                tag.id
            )));
        }
        if tag.bytes.len() <= variant.inline_size() {
            external_offsets.push(None)?;
        } else {
            external_cursor = align_up(external_cursor, 8, "TIFF alignment overflows size_t")?;
            let absolute = ifd_offset
                .checked_add(external_cursor as u64)
                .ok_or_else(|| Error::ResourceLimit("TIFF tag offset overflows".into()))?;
            check_variant_offset(variant, absolute, "TIFF tag value offset")?;
            external_offsets.push(Some(external_cursor))?;
            external_cursor = external_cursor
                .checked_add(tag.bytes.len())
                .ok_or_else(|| Error::ResourceLimit("TIFF tag storage size overflows".into()))?;
        }
    }
    let mut output = writer_zeroed(external_cursor)?;
    match variant {
        TiffWriteVariant::Classic => {
            output[..2].copy_from_slice(&(tags.len() as u16).to_le_bytes())
        }
        TiffWriteVariant::Big => output[..8].copy_from_slice(&(tags.len() as u64).to_le_bytes()),
        TiffWriteVariant::Auto => unreachable!(),
    }
    for (index, (tag, external)) in tags.iter().zip(&external_offsets).enumerate() {
        let start = variant.count_size() + index * variant.entry_size();
        output[start..start + 2].copy_from_slice(&tag.id.to_le_bytes());
        output[start + 2..start + 4].copy_from_slice(&tag.field_type.to_le_bytes());
        let value_start = match variant {
            TiffWriteVariant::Classic => {
                let count = u32::try_from(tag.count).map_err(|_| {
                    Error::Unsupported("classic TIFF tag count exceeds uint32".into())
                })?;
                output[start + 4..start + 8].copy_from_slice(&count.to_le_bytes());
                start + 8
            }
            TiffWriteVariant::Big => {
                output[start + 4..start + 12].copy_from_slice(&tag.count.to_le_bytes());
                start + 12
            }
            TiffWriteVariant::Auto => unreachable!(),
        };
        if let Some(relative) = external {
            let absolute = ifd_offset + *relative as u64;
            match variant {
                TiffWriteVariant::Classic => output[value_start..value_start + 4]
                    .copy_from_slice(&(absolute as u32).to_le_bytes()),
                TiffWriteVariant::Big => {
                    output[value_start..value_start + 8].copy_from_slice(&absolute.to_le_bytes())
                }
                TiffWriteVariant::Auto => unreachable!(),
            }
            output[*relative..*relative + tag.bytes.len()].copy_from_slice(&tag.bytes);
        } else {
            output[value_start..value_start + tag.bytes.len()].copy_from_slice(&tag.bytes);
        }
    }
    let next_start = variant.count_size() + tags.len() * variant.entry_size();
    match variant {
        TiffWriteVariant::Classic => output[next_start..next_start + 4].copy_from_slice(
            &u32::try_from(next_ifd_offset)
                .map_err(|_| Error::Unsupported("classic TIFF next IFD exceeds uint32".into()))?
                .to_le_bytes(),
        ),
        TiffWriteVariant::Big => {
            output[next_start..next_start + 8].copy_from_slice(&next_ifd_offset.to_le_bytes())
        }
        TiffWriteVariant::Auto => unreachable!(),
    }
    Ok(output)
}

fn write_tiff_header(file: &mut File, variant: TiffWriteVariant) -> Result<()> {
    let header: Vec<u8> = match variant {
        TiffWriteVariant::Classic => vec![b'I', b'I', 42, 0, 0, 0, 0, 0],
        TiffWriteVariant::Big => vec![b'I', b'I', 43, 0, 8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        TiffWriteVariant::Auto => {
            return Err(Error::Internal(
                "automatic TIFF variant was not resolved".into(),
            ))
        }
    };
    file.write_all(&header)
        .map_err(|error| Error::Io(format!("write TIFF header: {error}")))
}

fn patch_first_ifd(file: &mut File, variant: TiffWriteVariant, ifd_offset: u64) -> Result<()> {
    use std::io::{Seek, SeekFrom};
    let end = file
        .stream_position()
        .map_err(|error| Error::Io(format!("query TIFF final offset: {error}")))?;
    match variant {
        TiffWriteVariant::Classic => {
            file.seek(SeekFrom::Start(4))
                .map_err(|error| Error::Io(format!("seek TIFF header: {error}")))?;
            file.write_all(
                &u32::try_from(ifd_offset)
                    .map_err(|_| Error::Unsupported("classic TIFF IFD exceeds uint32".into()))?
                    .to_le_bytes(),
            )
            .map_err(|error| Error::Io(format!("patch TIFF first IFD: {error}")))?;
        }
        TiffWriteVariant::Big => {
            file.seek(SeekFrom::Start(8))
                .map_err(|error| Error::Io(format!("seek BigTIFF header: {error}")))?;
            file.write_all(&ifd_offset.to_le_bytes())
                .map_err(|error| Error::Io(format!("patch BigTIFF first IFD: {error}")))?;
        }
        TiffWriteVariant::Auto => unreachable!(),
    }
    file.seek(SeekFrom::Start(end))
        .map_err(|error| Error::Io(format!("restore TIFF output position: {error}")))?;
    Ok(())
}

fn align_file(file: &mut File, alignment: u64) -> Result<()> {
    let position = file
        .stream_position()
        .map_err(|error| Error::Io(format!("query TIFF alignment offset: {error}")))?;
    let padding = (alignment - position % alignment) % alignment;
    if padding != 0 {
        file.write_all(&writer_zeroed(padding as usize)?)
            .map_err(|error| Error::Io(format!("write TIFF alignment padding: {error}")))?;
    }
    Ok(())
}

fn check_variant_offset(variant: TiffWriteVariant, value: u64, label: &str) -> Result<()> {
    if variant == TiffWriteVariant::Classic && value > u32::MAX.into() {
        Err(Error::Unsupported(format!(
            "{label} {value} exceeds classic TIFF uint32"
        )))
    } else {
        Ok(())
    }
}

fn create_atomic_temp(
    target: &Path,
) -> Result<(PathBuf, File, Option<crate::MemoryAdmissionLease>)> {
    use std::os::unix::ffi::{OsStrExt, OsStringExt};
    target
        .file_name()
        .ok_or_else(|| Error::InvalidArgument("output path must name a file".into()))?;
    let parent = target
        .parent()
        .filter(|value| !value.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    for _ in 0..128 {
        let id = NEXT_WRITE_TEMP_ID.fetch_add(1, Ordering::Relaxed);
        let name = writer_format(format_args!(
            ".cugeo-raster-{}-{id}.tmp",
            std::process::id()
        ))?;
        let parent_bytes = parent.as_os_str().as_bytes();
        let length = parent_bytes
            .len()
            .checked_add(1)
            .and_then(|n| n.checked_add(name.len()))
            .ok_or_else(|| Error::ResourceLimit("temporary output path extent overflows".into()))?;
        let mut bytes = writer_vec(length)?;
        bytes.extend_from_slice(parent_bytes)?;
        bytes.push(b'/')?;
        bytes.extend_from_slice(&name)?;
        let (bytes, lease) = bytes.into_parts();
        let path = PathBuf::from(std::ffi::OsString::from_vec(bytes));
        match OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&path)
        {
            Ok(file) => return Ok((path, file, lease)),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(error) => {
                return Err(Error::Io(format!(
                    "create temporary output beside {}: {error}",
                    target.display()
                )))
            }
        }
    }
    Err(Error::Io(
        "could not allocate a unique temporary output name".into(),
    ))
}

fn sync_parent(target: &Path, directory: Option<&File>) -> Result<()> {
    let parent = target
        .parent()
        .filter(|value| !value.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    writer_session::open_writer_directory(directory, parent, 0)?
        .sync_all()
        .map_err(|error| {
            Error::Io(format!(
                "sync output directory {}: {error}",
                parent.display()
            ))
        })
}
