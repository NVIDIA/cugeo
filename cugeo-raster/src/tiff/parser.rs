// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

trait RandomAccessReader {
    fn read_at_exact(&self, destination: &mut [u8], offset: u64) -> std::io::Result<()>;
}

impl RandomAccessReader for File {
    fn read_at_exact(&self, destination: &mut [u8], offset: u64) -> std::io::Result<()> {
        FileExt::read_exact_at(self, destination, offset)
    }
}

struct SliceReader<'a>(&'a [u8]);

impl RandomAccessReader for SliceReader<'_> {
    fn read_at_exact(&self, destination: &mut [u8], offset: u64) -> std::io::Result<()> {
        let start = usize::try_from(offset).map_err(|_| std::io::ErrorKind::UnexpectedEof)?;
        let end = start
            .checked_add(destination.len())
            .ok_or(std::io::ErrorKind::UnexpectedEof)?;
        let source = self
            .0
            .get(start..end)
            .ok_or(std::io::ErrorKind::UnexpectedEof)?;
        destination.copy_from_slice(source);
        Ok(())
    }
}

/// Pageable bytes a TIFF source admits per byte of its extent, summed over
/// every allocation the parser makes across its directory graph, SubIFDs
/// included: directory records, value copies, widened and narrowed tables,
/// per-band tables and metadata catalogs. Copies of a value shared by several
/// directories or read more than once are charged each time.
const METADATA_BYTES_PER_SOURCE_BYTE: u64 = 64;

/// Admission added to every source's extent term: one directory's per-band
/// tables at the largest SamplesPerPixel a SHORT can declare, so one
/// directory may store one value for every sample. Per band the parser
/// expands BitsPerSample and SampleFormat and allocates scale, offset and
/// band text; typed dataset metadata copies those and adds a SampleFormat.
/// The floor is per source: directories that repeat the expansion exhaust it.
const METADATA_FLOOR_BYTES: u64 = u16::MAX as u64
    * (4 * std::mem::size_of::<u16>()
        + std::mem::size_of::<crate::io::SampleFormat>()
        + 4 * std::mem::size_of::<MetadataValue<f64>>()
        + 2 * std::mem::size_of::<crate::io::BandText>()) as u64;

struct Parser<'a> {
    reader: &'a dyn RandomAccessReader,
    length: u64,
    endian: Endian,
    format: Format,
    first_ifd: u64,
    retained: std::cell::RefCell<WriterVec<crate::MemoryAdmissionLease>>,
    metadata_budget: std::cell::Cell<u64>,
}

struct ParsedSourceInfo {
    info: SourceInfo,
    leases: WriterVec<crate::MemoryAdmissionLease>,
}
impl std::ops::Deref for ParsedSourceInfo {
    type Target = SourceInfo;
    fn deref(&self) -> &SourceInfo {
        &self.info
    }
}

impl<'a> Parser<'a> {
    fn new(reader: &'a dyn RandomAccessReader, length: u64) -> Result<Self> {
        let header_length = usize::try_from(length.min(16)).unwrap_or(16);
        let header = read_exact_from(reader, 0, header_length, length)?;
        if header.len() < 8 {
            return Err(Error::Io("TIFF header is truncated".into()));
        }
        let endian = match &header[0..2] {
            b"II" => Endian::Little,
            b"MM" => Endian::Big,
            _ => return Err(Error::Io("TIFF byte-order marker is invalid".into())),
        };
        let magic = endian.u16(&header[2..4]);
        let (format, first_ifd) = match magic {
            42 => (Format::Classic, endian.u32(&header[4..8]) as u64),
            43 => {
                if header.len() < 16
                    || endian.u16(&header[4..6]) != 8
                    || endian.u16(&header[6..8]) != 0
                {
                    return Err(Error::Io("BigTIFF header is invalid".into()));
                }
                (Format::Big, endian.u64(&header[8..16]))
            }
            _ => return Err(Error::Io(format!("unsupported TIFF magic {magic}"))),
        };
        if first_ifd == 0 {
            return Err(Error::Io("TIFF has no image directory".into()));
        }
        Ok(Self {
            reader,
            length,
            endian,
            format,
            first_ifd,
            retained: std::cell::RefCell::new(writer_vec(0)?),
            metadata_budget: std::cell::Cell::new(
                length
                    .saturating_mul(METADATA_BYTES_PER_SOURCE_BYTE)
                    .saturating_add(METADATA_FLOOR_BYTES),
            ),
        })
    }

    /// Parses the directory graph and builds its typed dataset metadata for
    /// `path` under one metadata charge scope holding the source's admission;
    /// the scope's remainder is left in `metadata_budget`.
    fn parse(
        &self,
        path: &Path,
    ) -> Result<(Endian, ParsedSourceInfo, crate::io::ParsedDatasetInfo)> {
        let scope = writer_session::MetadataChargeScope::enter(self.metadata_budget.get());
        let parsed = self.parse_graph().and_then(|(endian, source)| {
            let typed = DatasetInfo::from_source(path, self.length, &source)?;
            Ok((endian, source, typed))
        });
        self.metadata_budget.set(scope.remaining());
        parsed
    }

    fn parse_graph(&self) -> Result<(Endian, ParsedSourceInfo)> {
        let cog_layout = self.cog_layout()?;
        let mut queue = writer_vec(1)?;
        queue.push(self.first_ifd)?;
        let mut cursor = 0;
        let mut seen = writer_vec(0)?;
        let mut images = writer_vec(0)?;
        while cursor < queue.len() {
            let offset = queue[cursor];
            cursor += 1;
            if seen.contains(&offset) {
                return Err(Error::Io(format!(
                    "TIFF image-directory graph contains a cycle at offset {offset}"
                )));
            }
            seen.push(offset)?;
            if seen.len() > MAX_IFDS {
                return Err(Error::Unsupported(format!(
                    "TIFF contains more than {MAX_IFDS} image directories"
                )));
            }
            let (entries, next_ifd) = self.read_ifd(offset)?;
            let layout = if images.is_empty() {
                cog_layout
            } else {
                MetadataValue::Absent
            };
            let image = self.image_info(offset, next_ifd, &entries, layout)?;
            if next_ifd != 0 {
                queue.push(next_ifd)?;
            }
            for &offset in &image.sub_ifd_offsets {
                if offset != 0 {
                    queue.push(offset)?;
                }
            }
            images.push(image)?;
        }
        if images.is_empty() {
            return Err(Error::Io("TIFF has no images".into()));
        }

        let (base_entries, _) = self.read_ifd(self.first_ifd)?;
        let geo_key_directory = self.u16_values(&base_entries, TAG_GEO_KEY_DIRECTORY)?;
        validate_geo_key_directory(&geo_key_directory)?;
        let geo_double_params = self.f64_values(&base_entries, TAG_GEO_DOUBLE_PARAMS)?;
        let geo_ascii_params = match self.ascii(&base_entries, TAG_GEO_ASCII_PARAMS)? {
            MetadataValue::Present(text) => text.into_retained(&mut self.retained.borrow_mut())?,
            MetadataValue::Absent => String::new(),
            MetadataValue::Unsupported => {
                return Err(Error::Io(
                    "GeoTIFF ASCII parameters cannot be represented as UTF-8".into(),
                ))
            }
        };
        let area_or_point =
            geo_key_value(&geo_key_directory, GEO_KEY_RASTER_TYPE).and_then(|value| match value {
                1 => Some("Area"),
                2 => Some("Point"),
                _ => None,
            });
        let epsg = geo_key_value(&geo_key_directory, GEO_KEY_PROJECTED_CS_TYPE)
            .or_else(|| geo_key_value(&geo_key_directory, GEO_KEY_GEOGRAPHIC_TYPE))
            .filter(|value| *value != USER_DEFINED_GEO_KEY);
        let transform = self.transform(&base_entries, area_or_point)?;
        let nodata = self.gdal_nodata(&base_entries)?;
        let rpc = match self.rpc_model(&base_entries)? {
            Some(rpc) => Some(rpc),
            None => RpcMetadata::from_catalog(&images[0].metadata)?,
        };
        let info = SourceInfo {
            byte_order: match self.endian {
                Endian::Little => "little",
                Endian::Big => "big",
            },
            bigtiff: self.format == Format::Big,
            images: self.retain(images)?,
            transform,
            area_or_point,
            epsg,
            nodata,
            rpc,
            geo_key_directory: self.retain(geo_key_directory)?,
            geo_double_params: self.retain(geo_double_params)?,
            geo_ascii_params,
        };
        let leases = self.retained.replace(writer_vec(0)?);
        Ok((self.endian, ParsedSourceInfo { info, leases }))
    }

    fn retain<T>(&self, values: WriterVec<T>) -> Result<Vec<T>> {
        values.into_retained(&mut self.retained.borrow_mut())
    }

    fn read_ifd(&self, offset: u64) -> Result<(WriterVec<Entry>, u64)> {
        let count_size = if self.format == Format::Classic { 2 } else { 8 };
        let count_bytes = read_exact_from(self.reader, offset, count_size, self.length)?;
        let count = if self.format == Format::Classic {
            self.endian.u16(&count_bytes) as u64
        } else {
            self.endian.u64(&count_bytes)
        };
        let count_usize = usize::try_from(count)
            .map_err(|_| Error::Unsupported("TIFF IFD entry count exceeds size_t".into()))?;
        if count_usize > MAX_IFD_ENTRIES {
            return Err(Error::Unsupported(format!(
                "TIFF IFD has {count_usize} entries; limit is {MAX_IFD_ENTRIES}"
            )));
        }
        let entries_bytes = count_usize
            .checked_mul(self.format.entry_size())
            .ok_or_else(|| Error::Io("TIFF IFD byte size overflows".into()))?;
        let body_size = entries_bytes
            .checked_add(self.format.offset_size())
            .ok_or_else(|| Error::Io("TIFF IFD body size overflows".into()))?;
        let body_offset = offset
            .checked_add(count_size as u64)
            .ok_or_else(|| Error::Io("TIFF IFD offset overflows".into()))?;
        let body = read_exact_from(self.reader, body_offset, body_size, self.length)?;
        let mut entries = writer_vec(count_usize)?;
        for index in 0..count_usize {
            let start = index * self.format.entry_size();
            let bytes = &body[start..start + self.format.entry_size()];
            let mut inline = [0; 8];
            let (entry_count, value_offset, inline_start) = match self.format {
                Format::Classic => (
                    self.endian.u32(&bytes[4..8]) as u64,
                    self.endian.u32(&bytes[8..12]) as u64,
                    8,
                ),
                Format::Big => (
                    self.endian.u64(&bytes[4..12]),
                    self.endian.u64(&bytes[12..20]),
                    12,
                ),
            };
            inline[..self.format.offset_size()]
                .copy_from_slice(&bytes[inline_start..inline_start + self.format.offset_size()]);
            entries.push(Entry {
                tag: self.endian.u16(&bytes[0..2]),
                field_type: self.endian.u16(&bytes[2..4]),
                count: entry_count,
                value_offset,
                inline,
            })?;
        }
        let next = &body[entries_bytes..];
        let next_ifd = match self.format {
            Format::Classic => self.endian.u32(next) as u64,
            Format::Big => self.endian.u64(next),
        };
        Ok((entries, next_ifd))
    }

    fn cog_layout(&self) -> Result<MetadataValue<bool>> {
        const PREFIX: &[u8] = b"GDAL_STRUCTURAL_METADATA_SIZE=";
        let start = match self.format {
            Format::Classic => 8,
            Format::Big => 16,
        };
        if self.first_ifd <= start {
            return Ok(MetadataValue::Absent);
        }
        let header_size = PREFIX.len() + 13;
        let size = (self.first_ifd - start).min(header_size as u64) as usize;
        let header = read_exact_from(self.reader, start, size, self.length)?;
        if !header.starts_with(PREFIX) {
            return Ok(MetadataValue::Absent);
        }
        if header.len() != header_size || &header[PREFIX.len() + 6..] != b" bytes\n" {
            return Err(Error::Io(
                "GDAL structural metadata header is malformed".into(),
            ));
        }
        let size = std::str::from_utf8(&header[PREFIX.len()..PREFIX.len() + 6])
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .ok_or_else(|| Error::Io("GDAL structural metadata size is malformed".into()))?;
        if size > MAX_METADATA_VALUE_BYTES {
            return Err(Error::Unsupported(
                "GDAL structural metadata exceeds size limit".into(),
            ));
        }
        let offset = start + header_size as u64;
        if offset + size as u64 > self.first_ifd {
            return Err(Error::Io(
                "GDAL structural metadata overlaps the first IFD".into(),
            ));
        }
        let bytes = read_exact_from(self.reader, offset, size, self.length)?;
        let text = std::str::from_utf8(&bytes)
            .map_err(|_| Error::Io("GDAL structural metadata is not UTF-8".into()))?;
        let layout = text.lines().any(|line| line == "LAYOUT=IFDS_BEFORE_DATA");
        if text
            .lines()
            .any(|line| line == "KNOWN_INCOMPATIBLE_EDITION=YES")
        {
            return Ok(MetadataValue::Present(false));
        }
        if layout
            && text
                .lines()
                .any(|line| line == "KNOWN_INCOMPATIBLE_EDITION=NO")
        {
            return Ok(MetadataValue::Present(true));
        }
        Ok(MetadataValue::Unsupported)
    }

    fn image_info(
        &self,
        ifd_offset: u64,
        next_ifd_offset: u64,
        entries: &[Entry],
        layout: MetadataValue<bool>,
    ) -> Result<ImageInfo> {
        let width = self.required_usize(entries, TAG_IMAGE_WIDTH, "ImageWidth")?;
        let height = self.required_usize(entries, TAG_IMAGE_LENGTH, "ImageLength")?;
        if width == 0 || height == 0 {
            return Err(Error::Io("TIFF image dimensions must be nonzero".into()));
        }
        let bands = self
            .usize_value(entries, TAG_SAMPLES_PER_PIXEL)?
            .unwrap_or(1);
        if bands == 0 {
            return Err(Error::Io("TIFF SamplesPerPixel must be nonzero".into()));
        }
        let mut bits_per_sample = self.u16_values(entries, TAG_BITS_PER_SAMPLE)?;
        if bits_per_sample.is_empty() {
            bits_per_sample.push(1)?;
        }
        bits_per_sample = expand_per_sample(bits_per_sample, bands, "BitsPerSample")?;
        let mut sample_format = self.u16_values(entries, TAG_SAMPLE_FORMAT)?;
        if sample_format.is_empty() {
            sample_format.push(1)?;
        }
        sample_format = expand_per_sample(sample_format, bands, "SampleFormat")?;
        let sample_type = native_sample_type_from_samples(&bits_per_sample, &sample_format);
        let dtype = legacy_dtype_from_sample_type(sample_type);
        let nodata = self.gdal_nodata(entries)?;
        let mut metadata = self.gdal_metadata(entries, bands)?;
        metadata
            .catalog
            .retain_domains(|domain| !domain.name.eq_ignore_ascii_case("IMAGE_STRUCTURE"));
        let compression = self.u16_value(entries, TAG_COMPRESSION)?.unwrap_or(1);
        let planar_configuration = self
            .u16_value(entries, TAG_PLANAR_CONFIGURATION)?
            .unwrap_or(1);
        let predictor = self.u16_value(entries, TAG_PREDICTOR)?.unwrap_or(1);
        let photometric = self.u16_value(entries, TAG_PHOTOMETRIC)?.unwrap_or(1);
        metadata.catalog.set(
            None,
            "IMAGE_STRUCTURE",
            "INTERLEAVE",
            if bands > 1 && planar_configuration == 1 {
                "PIXEL"
            } else {
                "BAND"
            },
        )?;
        match layout {
            MetadataValue::Present(true) => {
                metadata
                    .catalog
                    .set(None, "IMAGE_STRUCTURE", "LAYOUT", "COG")?
            }
            MetadataValue::Unsupported => metadata.catalog.unsupported(None, "IMAGE_STRUCTURE")?,
            _ => {}
        }
        let compression_name = match compression {
            1 => None,
            5 => Some("LZW"),
            8 | 32946 => Some("DEFLATE"),
            34712 => Some("JPEG2000"),
            50000 => Some("ZSTD"),
            _ => {
                metadata.catalog.unsupported(None, "IMAGE_STRUCTURE")?;
                None
            }
        };
        if let Some(name) = compression_name {
            metadata
                .catalog
                .set(None, "IMAGE_STRUCTURE", "COMPRESSION", name)?;
        }
        if matches!(compression, 5 | 8 | 32946 | 50000 | 50001) && predictor > 1 {
            metadata.catalog.set(
                None,
                "IMAGE_STRUCTURE",
                "PREDICTOR",
                &writer_session::GuardedString::from_bytes(writer_format(format_args!(
                    "{predictor}"
                ))?)?,
            )?;
        }
        if !matches!(photometric, 0..=2)
            || !matches!(planar_configuration, 1 | 2)
            || sample_type.is_none()
        {
            metadata.catalog.unsupported(None, "IMAGE_STRUCTURE")?;
        }
        for (band, bits) in bits_per_sample.iter().enumerate() {
            if !matches!(bits, 8 | 16 | 32 | 64) {
                metadata
                    .catalog
                    .unsupported(Some(band), "IMAGE_STRUCTURE")?;
                metadata
                    .catalog
                    .ensure_domain(
                        Some(band),
                        "IMAGE_STRUCTURE",
                        crate::io::MetadataDomainKind::KeyValue,
                        true,
                    )?
                    .origin = crate::io::MetadataOrigin::Encoding;
            }
        }
        if entries
            .iter()
            .any(|entry| matches!(entry.tag, 34665 | 34853 | 34675 | 33723 | 34377))
        {
            metadata
                .catalog
                .set_discovery(crate::io::MetadataAvailability::Unavailable);
        }
        let structural = metadata
            .catalog
            .domains
            .iter()
            .position(|domain| {
                domain.name.eq_ignore_ascii_case("IMAGE_STRUCTURE") && domain.band_index.is_none()
            })
            .unwrap();
        metadata
            .catalog
            .ensure_domain(
                None,
                "IMAGE_STRUCTURE",
                crate::io::MetadataDomainKind::KeyValue,
                true,
            )?
            .origin = crate::io::MetadataOrigin::Encoding;
        metadata.catalog.domain_first(structural)?;
        for (tag, name) in [
            (269, "DOCUMENTNAME"),
            (270, "IMAGEDESCRIPTION"),
            (271, "MAKE"),
            (272, "MODEL"),
            (305, "SOFTWARE"),
            (306, "DATETIME"),
            (315, "ARTIST"),
            (316, "HOSTCOMPUTER"),
            (33432, "COPYRIGHT"),
        ] {
            match self.ascii(entries, tag)? {
                MetadataValue::Present(text) => metadata.catalog.set(
                    None,
                    "",
                    &writer_session::GuardedString::from_bytes(writer_format(format_args!(
                        "TIFFTAG_{name}"
                    ))?)?,
                    &text,
                )?,
                MetadataValue::Unsupported => metadata.catalog.unsupported(None, "")?,
                MetadataValue::Absent => {}
            }
        }
        let geo_keys = self.u16_values(entries, TAG_GEO_KEY_DIRECTORY)?;
        if let Some(value) = geo_key_value(&geo_keys, GEO_KEY_RASTER_TYPE) {
            match value {
                1 => metadata.catalog.set(None, "", "AREA_OR_POINT", "Area")?,
                2 => metadata.catalog.set(None, "", "AREA_OR_POINT", "Point")?,
                _ => metadata.catalog.unsupported(None, "")?,
            }
        }
        if let Some(rpc) = self.rpc_model(entries)? {
            rpc.catalog(&mut metadata.catalog)?;
        }
        if let Some(entry) = self.entry(entries, 700) {
            let bytes = self.value_bytes(entry)?;
            let text = crate::io::gdal_metadata::c_string(&bytes);
            match std::str::from_utf8(text) {
                Ok(text) => metadata.catalog.xml("xml:XMP", text)?,
                Err(_) => {
                    metadata.catalog.unsupported(None, "xml:XMP")?;
                    metadata
                        .catalog
                        .ensure_domain(None, "xml:XMP", crate::io::MetadataDomainKind::Xml, true)?
                        .kind = crate::io::MetadataDomainKind::Xml;
                }
            }
            let index = metadata
                .catalog
                .domains
                .iter()
                .position(|domain| {
                    domain.name.eq_ignore_ascii_case("xml:XMP") && domain.band_index.is_none()
                })
                .unwrap();
            metadata.catalog.domain_first(index)?;
        }
        let tile_width = self.usize_value(entries, TAG_TILE_WIDTH)?;
        let tile_height = self.usize_value(entries, TAG_TILE_LENGTH)?;
        if tile_width.is_some() != tile_height.is_some() {
            return Err(Error::Io(
                "TIFF must declare both TileWidth and TileLength".into(),
            ));
        }
        let (chunk_offsets, chunk_byte_counts, rows_per_strip) = if tile_width.is_some() {
            (
                self.u64_values(entries, TAG_TILE_OFFSETS)?,
                self.u64_values(entries, TAG_TILE_BYTE_COUNTS)?,
                None,
            )
        } else {
            (
                self.u64_values(entries, TAG_STRIP_OFFSETS)?,
                self.u64_values(entries, TAG_STRIP_BYTE_COUNTS)?,
                Some(
                    self.usize_value(entries, TAG_ROWS_PER_STRIP)?
                        .unwrap_or(height)
                        .min(height),
                ),
            )
        };
        if chunk_offsets.is_empty() || chunk_offsets.len() != chunk_byte_counts.len() {
            return Err(Error::Io(
                "TIFF chunk offsets and byte counts are missing or differ in length".into(),
            ));
        }
        for (&offset, &count) in chunk_offsets.iter().zip(&chunk_byte_counts) {
            checked_file_range(offset, count, self.length, "TIFF chunk")?;
        }
        Ok(ImageInfo {
            ifd_offset,
            width,
            height,
            bands,
            sample_type,
            dtype,
            bits_per_sample: self.retain(bits_per_sample)?,
            sample_format: self.retain(sample_format)?,
            compression,
            photometric,
            planar_configuration,
            orientation: self.u16_value(entries, TAG_ORIENTATION)?.unwrap_or(1),
            predictor,
            fill_order: self.u16_value(entries, TAG_FILL_ORDER)?.unwrap_or(1),
            new_subfile_type: self.u64_value(entries, TAG_NEW_SUBFILE_TYPE)?.unwrap_or(0) as u32,
            tile_width,
            tile_height,
            rows_per_strip,
            chunk_offsets: self.retain(chunk_offsets)?,
            chunk_byte_counts: self.retain(chunk_byte_counts)?,
            extra_samples: self.retain(self.u16_values(entries, TAG_EXTRA_SAMPLES)?)?,
            sub_ifd_offsets: self.retain(self.u64_values(entries, TAG_SUB_IFDS)?)?,
            next_ifd_offset,
            nodata,
            band_scales: self.retain(metadata.scales)?,
            band_offsets: self.retain(metadata.offsets)?,
            metadata: metadata.catalog.finish(&mut self.retained.borrow_mut())?,
            unqualified_validity: metadata.unqualified_validity,
        })
    }

    fn transform(
        &self,
        entries: &[Entry],
        area_or_point: Option<&str>,
    ) -> Result<Option<[f64; 6]>> {
        let matrix = self.f64_values(entries, TAG_MODEL_TRANSFORMATION)?;
        let mut transform = if matrix.len() >= 16 {
            Some([
                matrix[3], matrix[0], matrix[1], matrix[7], matrix[4], matrix[5],
            ])
        } else {
            let scale = self.f64_values(entries, TAG_MODEL_PIXEL_SCALE)?;
            let tiepoints = self.f64_values(entries, TAG_MODEL_TIEPOINT)?;
            if scale.len() >= 2 && tiepoints.len() >= 6 {
                Some([
                    tiepoints[3] - tiepoints[0] * scale[0],
                    scale[0],
                    0.0,
                    tiepoints[4] + tiepoints[1] * scale[1],
                    0.0,
                    -scale[1],
                ])
            } else {
                None
            }
        };
        if area_or_point == Some("Point") {
            if let Some(value) = transform.as_mut() {
                value[0] -= 0.5 * value[1] + 0.5 * value[2];
                value[3] -= 0.5 * value[4] + 0.5 * value[5];
            }
        }
        Ok(transform)
    }

    fn rpc_model(&self, entries: &[Entry]) -> Result<Option<RpcMetadata>> {
        let Some(entry) = self.entry(entries, TAG_RPC_COEFFICIENTS) else {
            return Ok(None);
        };
        if entry.field_type != 12 || entry.count != 92 {
            return Err(Error::Io(
                "GeoTIFF RPCCoefficientTag must contain exactly 92 DOUBLE values".into(),
            ));
        }
        let values = self.f64_values(entries, TAG_RPC_COEFFICIENTS)?;
        RpcMetadata::from_geotiff_tag(&values)
            .map(Some)
            .map_err(|error| Error::Io(format!("invalid GeoTIFF RPC tag: {error}")))
    }

    fn entry<'b>(&self, entries: &'b [Entry], tag: u16) -> Option<&'b Entry> {
        entries.iter().find(|entry| entry.tag == tag)
    }

    fn value_bytes(&self, entry: &Entry) -> Result<WriterVec<u8>> {
        let element_size = field_type_size(entry.field_type).ok_or_else(|| {
            Error::Unsupported(format!(
                "TIFF tag {} uses field type {}",
                entry.tag, entry.field_type
            ))
        })?;
        let byte_count = entry
            .count
            .checked_mul(element_size as u64)
            .ok_or_else(|| Error::Io(format!("TIFF tag {} byte count overflows", entry.tag)))?;
        let length = usize::try_from(byte_count)
            .map_err(|_| Error::Unsupported("TIFF metadata exceeds size_t".into()))?;
        if length > MAX_METADATA_VALUE_BYTES {
            return Err(Error::Unsupported(format!(
                "TIFF tag {} contains {length} metadata bytes; limit is {MAX_METADATA_VALUE_BYTES}",
                entry.tag
            )));
        }
        if length <= self.format.offset_size() {
            writer_copy(&entry.inline[..length])
        } else {
            read_exact_from(self.reader, entry.value_offset, length, self.length)
        }
    }

    fn u64_values(&self, entries: &[Entry], tag: u16) -> Result<WriterVec<u64>> {
        let Some(entry) = self.entry(entries, tag) else {
            return writer_vec(0);
        };
        let bytes = self.value_bytes(entry)?;
        numeric_values(entry.field_type, &bytes, self.endian)
    }

    fn u64_value(&self, entries: &[Entry], tag: u16) -> Result<Option<u64>> {
        Ok(self.u64_values(entries, tag)?.first().copied())
    }

    fn usize_value(&self, entries: &[Entry], tag: u16) -> Result<Option<usize>> {
        self.u64_value(entries, tag)?
            .map(|value| {
                usize::try_from(value)
                    .map_err(|_| Error::Unsupported(format!("TIFF tag {tag} exceeds size_t")))
            })
            .transpose()
    }

    fn required_usize(&self, entries: &[Entry], tag: u16, name: &str) -> Result<usize> {
        self.usize_value(entries, tag)?
            .ok_or_else(|| Error::Io(format!("TIFF is missing required {name}")))
    }

    fn u16_values(&self, entries: &[Entry], tag: u16) -> Result<WriterVec<u16>> {
        let source = self.u64_values(entries, tag)?;
        let mut values = writer_vec(source.len())?;
        for &value in &source {
            values.push(
                u16::try_from(value)
                    .map_err(|_| Error::Io(format!("TIFF tag {tag} value exceeds uint16")))?,
            )?;
        }
        Ok(values)
    }

    fn u16_value(&self, entries: &[Entry], tag: u16) -> Result<Option<u16>> {
        Ok(self.u16_values(entries, tag)?.first().copied())
    }

    fn f64_values(&self, entries: &[Entry], tag: u16) -> Result<WriterVec<f64>> {
        let Some(entry) = self.entry(entries, tag) else {
            return writer_vec(0);
        };
        let bytes = self.value_bytes(entry)?;
        let element = match entry.field_type {
            11 => 4,
            12 => 8,
            _ => {
                return Err(Error::Io(format!(
                    "TIFF tag {tag} must contain FLOAT or DOUBLE values"
                )))
            }
        };
        let mut values = writer_vec(bytes.len() / element)?;
        for value in bytes.chunks_exact(element) {
            values.push(if element == 4 {
                self.endian.f32(value) as f64
            } else {
                self.endian.f64(value)
            })?;
        }
        Ok(values)
    }

    fn ascii(
        &self,
        entries: &[Entry],
        tag: u16,
    ) -> Result<MetadataValue<writer_session::GuardedString>> {
        let Some(entry) = self.entry(entries, tag) else {
            return Ok(MetadataValue::Absent);
        };
        if entry.field_type != 2 {
            return Ok(MetadataValue::Unsupported);
        }
        let bytes = self.value_bytes(entry)?;
        Ok(
            match std::str::from_utf8(crate::io::gdal_metadata::c_string(&bytes)) {
                Ok(text) => MetadataValue::Present(writer_session::writer_text(text)?),
                Err(_) => MetadataValue::Unsupported,
            },
        )
    }

    fn gdal_metadata(
        &self,
        entries: &[Entry],
        bands: usize,
    ) -> Result<crate::io::gdal_metadata::ParsedMetadata> {
        let Some(entry) = self.entry(entries, TAG_GDAL_METADATA) else {
            return crate::io::gdal_metadata::ParsedMetadata::new(bands);
        };
        if entry.field_type != 2 {
            return Err(Error::Io(format!(
                "TIFF tag {TAG_GDAL_METADATA} (GDAL_METADATA) must contain ASCII"
            )));
        }
        let bytes = self.value_bytes(entry)?;
        let end = bytes
            .iter()
            .rposition(|value| *value != 0)
            .map_or(0, |index| index + 1);
        if bytes[..end].contains(&0) {
            return Err(Error::Io(
                "GDAL_METADATA contains an embedded NUL byte".into(),
            ));
        }
        let text = std::str::from_utf8(&bytes[..end])
            .map_err(|_| Error::Io("GDAL_METADATA is not valid UTF-8 ASCII text".into()))?;
        crate::io::gdal_metadata::parse_tiff_metadata(text, bands)
    }

    fn gdal_nodata(&self, entries: &[Entry]) -> Result<Option<f64>> {
        let Some(entry) = self.entry(entries, TAG_GDAL_NODATA) else {
            return Ok(None);
        };
        if entry.field_type != 2 {
            return Err(Error::Io(format!(
                "TIFF tag {TAG_GDAL_NODATA} (GDAL_NODATA) must contain ASCII"
            )));
        }
        let bytes = self.value_bytes(entry)?;
        let end = bytes
            .iter()
            .rposition(|value| *value != 0)
            .map_or(0, |index| index + 1);
        if bytes[..end].contains(&0) {
            return Err(Error::Io(
                "GDAL_NODATA contains multiple or embedded NUL-terminated values".into(),
            ));
        }
        let text = std::str::from_utf8(&bytes[..end])
            .map_err(|_| Error::Io("GDAL_NODATA is not valid UTF-8 ASCII text".into()))?
            .trim();
        if text.is_empty() {
            return Err(Error::Io("GDAL_NODATA is present but empty".into()));
        }
        if text.eq_ignore_ascii_case("nan") {
            return Ok(Some(f64::NAN));
        }
        if text.eq_ignore_ascii_case("inf") || text.eq_ignore_ascii_case("+inf") {
            return Ok(Some(f64::INFINITY));
        }
        if text.eq_ignore_ascii_case("-inf") {
            return Ok(Some(f64::NEG_INFINITY));
        }
        let value = text.parse::<f64>().map_err(|_| {
            Error::Io(format!(
                "GDAL_NODATA must contain one numeric value, nan, or signed inf; found {text:?}"
            ))
        })?;
        if !value.is_finite() {
            return Err(Error::Io(format!(
                "GDAL_NODATA numeric value overflows; use inf for explicit infinity; found {text:?}"
            )));
        }
        Ok(Some(value))
    }
}

fn checked_file_range(offset: u64, length: u64, file_length: u64, label: &str) -> Result<()> {
    let end = offset
        .checked_add(length)
        .ok_or_else(|| Error::Io(format!("{label} byte range overflows")))?;
    if end > file_length {
        Err(Error::Io(format!(
            "{label} range {offset}..{end} exceeds file length {file_length}"
        )))
    } else {
        Ok(())
    }
}

fn read_exact_at(file: &File, offset: u64, length: usize, file_length: u64) -> Result<Vec<u8>> {
    checked_file_range(offset, length as u64, file_length, "TIFF read")?;
    let mut bytes = vec![0; length];
    file.read_exact_at(&mut bytes, offset)
        .map_err(|error| Error::Io(format!("read TIFF at offset {offset}: {error}")))?;
    Ok(bytes)
}

fn read_exact_from(
    reader: &dyn RandomAccessReader,
    offset: u64,
    length: usize,
    source_length: u64,
) -> Result<WriterVec<u8>> {
    checked_file_range(offset, length as u64, source_length, "TIFF read")?;
    let mut bytes = writer_zeroed(length)?;
    reader
        .read_at_exact(&mut bytes, offset)
        .map_err(|error| Error::Io(format!("read TIFF at offset {offset}: {error}")))?;
    Ok(bytes)
}

fn field_type_size(field_type: u16) -> Option<usize> {
    match field_type {
        1 | 2 | 6 | 7 => Some(1),
        3 | 8 => Some(2),
        4 | 9 | 11 | 13 => Some(4),
        5 | 10 | 12 | 16 | 17 | 18 => Some(8),
        _ => None,
    }
}

fn numeric_values(field_type: u16, bytes: &[u8], endian: Endian) -> Result<WriterVec<u64>> {
    let element = match field_type {
        1 | 7 => 1,
        3 => 2,
        4 | 13 => 4,
        16 | 18 => 8,
        _ => {
            return Err(Error::Io(format!(
                "TIFF numeric metadata uses unsupported field type {field_type}"
            )))
        }
    };
    let mut values = writer_vec(bytes.len() / element)?;
    for value in bytes.chunks_exact(element) {
        values.push(match element {
            1 => u64::from(value[0]),
            2 => u64::from(endian.u16(value)),
            4 => u64::from(endian.u32(value)),
            _ => endian.u64(value),
        })?;
    }
    Ok(values)
}

fn expand_per_sample(values: WriterVec<u16>, bands: usize, name: &str) -> Result<WriterVec<u16>> {
    if values.len() == bands {
        Ok(values)
    } else if values.len() == 1 {
        let mut expanded = writer_vec(bands)?;
        for _ in 0..bands {
            expanded.push(values[0])?;
        }
        Ok(expanded)
    } else {
        Err(Error::Io(format!(
            "TIFF {name} count {} does not match SamplesPerPixel {bands}",
            values.len()
        )))
    }
}

fn native_sample_type_from_samples(bits: &[u16], formats: &[u16]) -> Option<NativeSampleType> {
    if bits.iter().all(|value| *value == 8) && formats.iter().all(|value| *value == 1) {
        Some(NativeSampleType::U8)
    } else if bits.iter().all(|value| *value == 16) && formats.iter().all(|value| *value == 1) {
        Some(NativeSampleType::U16)
    } else if bits.iter().all(|value| *value == 16) && formats.iter().all(|value| *value == 2) {
        Some(NativeSampleType::I16)
    } else if bits.iter().all(|value| *value == 32) && formats.iter().all(|value| *value == 2) {
        Some(NativeSampleType::I32)
    } else if bits.iter().all(|value| *value == 32) && formats.iter().all(|value| *value == 3) {
        Some(NativeSampleType::F32)
    } else if bits.iter().all(|value| *value == 64) && formats.iter().all(|value| *value == 3) {
        Some(NativeSampleType::F64)
    } else {
        None
    }
}

fn legacy_dtype_from_sample_type(sample_type: Option<NativeSampleType>) -> Option<DataType> {
    match sample_type {
        Some(NativeSampleType::U8) => Some(DataType::U8),
        Some(NativeSampleType::U16) => Some(DataType::U16),
        Some(NativeSampleType::F32) => Some(DataType::F32),
        Some(NativeSampleType::I16 | NativeSampleType::I32 | NativeSampleType::F64) | None => None,
    }
}

fn geo_key_value(directory: &[u16], key: u16) -> Option<u16> {
    if directory.len() < 4 {
        return None;
    }
    let declared = directory[3] as usize;
    directory[4..]
        .chunks_exact(4)
        .take(declared)
        .find(|entry| entry[0] == key && entry[1] == 0 && entry[2] == 1)
        .map(|entry| entry[3])
}

fn validate_geo_key_directory(directory: &[u16]) -> Result<()> {
    if directory.is_empty() {
        return Ok(());
    }
    if directory.len() < 4 {
        return Err(Error::Io("GeoTIFF key directory is truncated".into()));
    }
    if directory[0] != 1 {
        return Err(Error::Unsupported(format!(
            "GeoTIFF key-directory version {}",
            directory[0]
        )));
    }
    let required = 4usize
        .checked_add(
            (directory[3] as usize)
                .checked_mul(4)
                .ok_or_else(|| Error::Io("GeoTIFF key-directory entry count overflows".into()))?,
        )
        .ok_or_else(|| Error::Io("GeoTIFF key-directory length overflows".into()))?;
    if required > directory.len() {
        return Err(Error::Io(format!(
            "GeoTIFF key directory declares {} keys but contains only {} values",
            directory[3],
            directory.len()
        )));
    }
    Ok(())
}

#[cfg(test)]
mod metadata_admission_tests {
    use super::*;

    fn parse_with_budget(bytes: &[u8], budget: Option<u64>) -> (Result<usize>, u64) {
        let reader = SliceReader(bytes);
        let parser = match Parser::new(&reader, bytes.len() as u64) {
            Ok(parser) => parser,
            Err(error) => return (Err(error), 0),
        };
        let initial = budget.unwrap_or(parser.metadata_budget.get());
        parser.metadata_budget.set(initial);
        let outcome = parser
            .parse(Path::new("<test>"))
            .map(|(_, source, _)| source.images.len());
        (outcome, initial - parser.metadata_budget.get())
    }

    fn fixtures(directory: &Path, found: &mut Vec<PathBuf>) {
        for entry in std::fs::read_dir(directory).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                fixtures(&path, found);
            } else if path.extension().is_some_and(|extension| extension == "tif") {
                found.push(path);
            }
        }
    }

    #[test]
    fn source_admission_refuses_no_repository_tiff_the_unbounded_parser_accepts() {
        let mut paths = Vec::new();
        fixtures(
            &Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data"),
            &mut paths,
        );
        let mut parsed = 0;
        for path in paths {
            let bytes = std::fs::read(&path).unwrap();
            let (unbounded, _) = parse_with_budget(&bytes, Some(u64::MAX));
            let (admitted, _) = parse_with_budget(&bytes, None);
            match (unbounded, admitted) {
                (Ok(expected), Ok(images)) => {
                    assert_eq!(images, expected, "{}", path.display());
                    parsed += 1;
                }
                (Err(expected), Err(error)) => {
                    assert_eq!(
                        std::mem::discriminant(&error),
                        std::mem::discriminant(&expected),
                        "{}",
                        path.display()
                    )
                }
                (unbounded, admitted) => panic!(
                    "{}: unbounded {:?}, admitted {:?}",
                    path.display(),
                    unbounded.map(|_| ()),
                    admitted.map(|_| ())
                ),
            }
        }
        assert_ne!(parsed, 0);
    }

    #[test]
    fn source_admission_boundary_is_the_deterministic_metadata_charge() {
        for name in [
            "tests/data/portable_tiff/deflate_tile_big_p1.tif",
            "tests/data/f1/tiff-bigtiff-le-strip-u16-c3-lzw-p2-overview.tif",
        ] {
            let bytes = std::fs::read(Path::new(env!("CARGO_MANIFEST_DIR")).join(name)).unwrap();
            let (outcome, charged) = parse_with_budget(&bytes, Some(u64::MAX));
            let images = outcome.unwrap();
            assert_ne!(charged, 0);
            assert_eq!(
                parse_with_budget(&bytes, Some(charged)).1,
                charged,
                "{name}"
            );
            assert_eq!(
                parse_with_budget(&bytes, Some(charged)).0.unwrap(),
                images,
                "{name}"
            );
            assert!(
                matches!(
                    parse_with_budget(&bytes, Some(charged - 1)).0,
                    Err(Error::ResourceLimit(_))
                ),
                "{name}"
            );
        }
    }
}
