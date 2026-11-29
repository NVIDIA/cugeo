// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/// Container selected by a format-neutral raster write profile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RasterWriteDriver {
    GeoTiff,
    Cog,
    Jp2,
}

/// Concrete codec/container execution selected by the write plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RasterWriteBackend {
    PortableHost,
    NvTiff,
    NvJpeg2000,
}

/// Lossless codec selected by a raster write profile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RasterWriteCompression {
    None,
    Lzw,
    Deflate,
    Jpeg2000Lossless,
}

impl RasterWriteCompression {
    const fn tiff_value(self) -> u16 {
        match self {
            Self::None => 1,
            Self::Lzw => 5,
            Self::Deflate => 8,
            Self::Jpeg2000Lossless => unreachable!(),
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Lzw => "lzw",
            Self::Deflate => "deflate",
            Self::Jpeg2000Lossless => "jpeg2000-lossless",
        }
    }
}

/// TIFF offset-width policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TiffWriteVariant {
    Auto,
    Classic,
    Big,
}

/// Physical block organization for TIFF output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TiffWriteBlockLayout {
    Strips { rows_per_strip: usize },
    Tiles { width: usize, height: usize },
}

/// Pixel reduction used when cugeo-raster owns overview generation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OverviewResampling {
    Nearest,
}

/// Explicit metadata for one source-order output band.
#[derive(Clone, Debug, PartialEq)]
pub struct WriteBandMetadata {
    color_interpretation: ColorInterpretation,
    extra_sample: Option<u16>,
    scale: Option<f64>,
    offset: Option<f64>,
    description: Option<String>,
    unit: Option<String>,
}

impl WriteBandMetadata {
    pub const fn new(color_interpretation: ColorInterpretation) -> Self {
        Self {
            color_interpretation,
            extra_sample: None,
            scale: None,
            offset: None,
            description: None,
            unit: None,
        }
    }

    pub const fn with_extra_sample(mut self, extra_sample: u16) -> Self {
        self.extra_sample = Some(extra_sample);
        self
    }

    pub fn with_scale(mut self, scale: f64) -> Result<Self> {
        if !scale.is_finite() {
            return Err(Error::InvalidArgument(
                "output band scale must be finite".into(),
            ));
        }
        self.scale = Some(scale);
        Ok(self)
    }

    pub fn with_offset(mut self, offset: f64) -> Result<Self> {
        if !offset.is_finite() {
            return Err(Error::InvalidArgument(
                "output band offset must be finite".into(),
            ));
        }
        self.offset = Some(offset);
        Ok(self)
    }

    pub fn with_description(mut self, description: String) -> Self {
        self.description = (!description.is_empty()).then_some(description);
        self
    }

    pub fn with_unit(mut self, unit: String) -> Self {
        self.unit = (!unit.is_empty()).then_some(unit);
        self
    }

    pub fn description(&self) -> Option<&str> {
        self.description.as_deref()
    }

    pub fn unit(&self) -> Option<&str> {
        self.unit.as_deref()
    }

    pub const fn color_interpretation(&self) -> ColorInterpretation {
        self.color_interpretation
    }

    pub const fn extra_sample(&self) -> Option<u16> {
        self.extra_sample
    }

    pub const fn scale(&self) -> Option<f64> {
        self.scale
    }

    pub const fn offset(&self) -> Option<f64> {
        self.offset
    }
}

/// Immutable semantic and physical profile for one raster output.
#[derive(Clone, Debug, PartialEq)]
pub struct RasterWriteProfile {
    driver: RasterWriteDriver,
    width: usize,
    height: usize,
    sample_type: NativeSampleType,
    bands: Vec<WriteBandMetadata>,
    transform: Option<[f64; 6]>,
    crs: Option<Crs>,
    pixel_interpretation: PixelInterpretation,
    nodata: Option<f64>,
    rpc: Option<RpcMetadata>,
    metadata: Option<crate::io::MetadataCatalog>,
    compression: RasterWriteCompression,
    block_layout: TiffWriteBlockLayout,
    tiff_variant: TiffWriteVariant,
    overview_factors: Vec<usize>,
    overview_resampling: Option<OverviewResampling>,
}

impl RasterWriteProfile {
    pub fn new(
        driver: RasterWriteDriver,
        width: usize,
        height: usize,
        sample_type: NativeSampleType,
        bands: Vec<WriteBandMetadata>,
    ) -> Result<Self> {
        if width == 0 || height == 0 || bands.is_empty() {
            return Err(Error::InvalidArgument(
                "output width, height, and band count must be nonzero".into(),
            ));
        }
        Ok(Self {
            driver,
            width,
            height,
            sample_type,
            bands,
            transform: None,
            crs: None,
            pixel_interpretation: PixelInterpretation::Absent,
            nodata: None,
            rpc: None,
            metadata: None,
            compression: match driver {
                RasterWriteDriver::Jp2 => RasterWriteCompression::Jpeg2000Lossless,
                RasterWriteDriver::GeoTiff | RasterWriteDriver::Cog => RasterWriteCompression::None,
            },
            block_layout: TiffWriteBlockLayout::Strips {
                rows_per_strip: height.min(256),
            },
            tiff_variant: TiffWriteVariant::Auto,
            overview_factors: Vec::new(),
            overview_resampling: None,
        })
    }

    pub fn with_georeference(
        mut self,
        transform: [f64; 6],
        crs: Crs,
        pixel_interpretation: PixelInterpretation,
    ) -> Result<Self> {
        validate_output_transform(transform)?;
        if !matches!(
            pixel_interpretation,
            PixelInterpretation::Area | PixelInterpretation::Point
        ) {
            return Err(Error::InvalidArgument(
                "output georeference requires area or point pixel interpretation".into(),
            ));
        }
        let crs = crs.writer_crs()?;
        validate_output_crs(&crs)?;
        self.transform = Some(transform);
        self.crs = Some(crs);
        self.pixel_interpretation = pixel_interpretation;
        Ok(self)
    }

    pub fn with_nodata(mut self, nodata: f64) -> Result<Self> {
        if nodata.is_infinite() {
            return Err(Error::Unsupported(
                "unsupported meaning: infinite output nodata".into(),
            ));
        }
        self.nodata = Some(nodata);
        Ok(self)
    }

    pub fn with_rpc(mut self, rpc: RpcMetadata) -> Self {
        self.rpc = Some(rpc);
        self
    }

    /// Adopts explicit catalog domains and per-band text. Catalog band text
    /// moves into the corresponding band; conflicting explicit text is invalid.
    /// Encoding and RPC domains retain their typed authorities.
    pub fn with_metadata(mut self, mut metadata: crate::io::MetadataCatalog) -> Result<Self> {
        if metadata.bands.len() != self.bands.len() {
            return Err(Error::InvalidArgument(
                "creation catalog band count differs".into(),
            ));
        }
        for (band, text) in self.bands.iter_mut().zip(&mut metadata.bands) {
            for (destination, source) in [
                (&mut band.description, &mut text.description),
                (&mut band.unit, &mut text.unit),
            ] {
                match std::mem::replace(source, MetadataValue::Absent) {
                    MetadataValue::Absent => {}
                    MetadataValue::Present(value) if value.is_empty() => {}
                    MetadataValue::Present(value) if destination.is_none() => {
                        *destination = Some(value)
                    }
                    MetadataValue::Present(value) if destination.as_ref() == Some(&value) => {}
                    MetadataValue::Present(_) => {
                        return Err(Error::InvalidArgument(
                            "conflicting creation band text".into(),
                        ))
                    }
                    MetadataValue::Unsupported => {
                        return Err(Error::Unsupported(
                            "unsupported meaning: creation band text".into(),
                        ))
                    }
                }
            }
        }
        self.metadata = Some(metadata);
        Ok(self)
    }

    /// Explicit domain requests; descriptions and units reside on `bands()`.
    pub fn metadata(&self) -> Option<&crate::io::MetadataCatalog> {
        self.metadata.as_ref()
    }

    pub const fn with_compression(mut self, compression: RasterWriteCompression) -> Self {
        self.compression = compression;
        self
    }

    pub const fn with_block_layout(mut self, block_layout: TiffWriteBlockLayout) -> Self {
        self.block_layout = block_layout;
        self
    }

    pub const fn with_tiff_variant(mut self, tiff_variant: TiffWriteVariant) -> Self {
        self.tiff_variant = tiff_variant;
        self
    }

    pub fn with_overviews(
        mut self,
        factors: Vec<usize>,
        resampling: OverviewResampling,
    ) -> Result<Self> {
        validate_overview_factors(self.width, self.height, &factors)?;
        self.overview_factors = factors;
        self.overview_resampling = Some(resampling);
        Ok(self)
    }

    pub const fn driver(&self) -> RasterWriteDriver {
        self.driver
    }

    pub const fn width(&self) -> usize {
        self.width
    }

    pub const fn height(&self) -> usize {
        self.height
    }

    pub const fn sample_type(&self) -> NativeSampleType {
        self.sample_type
    }

    pub fn bands(&self) -> &[WriteBandMetadata] {
        &self.bands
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

    pub const fn nodata(&self) -> Option<f64> {
        self.nodata
    }

    pub fn rpc(&self) -> Option<&RpcMetadata> {
        self.rpc.as_ref()
    }

    pub const fn compression(&self) -> RasterWriteCompression {
        self.compression
    }

    pub const fn block_layout(&self) -> TiffWriteBlockLayout {
        self.block_layout
    }

    pub const fn tiff_variant(&self) -> TiffWriteVariant {
        self.tiff_variant
    }

    pub fn overview_factors(&self) -> &[usize] {
        &self.overview_factors
    }

    pub const fn overview_resampling(&self) -> Option<OverviewResampling> {
        self.overview_resampling
    }
}

/// Immutable host or CUDA write plan.
#[derive(Debug)]
pub struct RasterWritePlan {
    profile: RasterWriteProfile,
    source_sample_type: NativeSampleType,
    source_row_stride: usize,
    source_pixel_stride: usize,
    source_band_stride: usize,
    logical_bytes: usize,
    photometric: u16,
    extra_samples: Vec<u16>,
    selected_variant: TiffWriteVariant,
    source_residency: WriteSourceResidency,
    _allocation_leases: WriterVec<crate::MemoryAdmissionLease>,
}

impl Clone for RasterWritePlan {
    fn clone(&self) -> Self {
        Self {
            profile: self.profile.clone(),
            source_sample_type: self.source_sample_type,
            source_row_stride: self.source_row_stride,
            source_pixel_stride: self.source_pixel_stride,
            source_band_stride: self.source_band_stride,
            logical_bytes: self.logical_bytes,
            photometric: self.photometric,
            extra_samples: self.extra_samples.clone(),
            selected_variant: self.selected_variant,
            source_residency: self.source_residency,
            _allocation_leases: WriterVec::empty(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WriteSourceResidency {
    Host,
    CudaDevice,
}

/// Observable facts for one finalized write.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RasterWriteReceipt {
    path: PathBuf,
    driver: RasterWriteDriver,
    backend: RasterWriteBackend,
    variant: TiffWriteVariant,
    compression: RasterWriteCompression,
    block_layout: TiffWriteBlockLayout,
    logical_bytes: usize,
    encoded_payload_bytes: u64,
    metadata_bytes: u64,
    file_bytes: u64,
    chunk_count: usize,
    mask_payload_bytes: u64,
    mask_chunk_count: usize,
    mask_device_to_host_bytes: u64,
    mask_completion_host_waits: u64,
    mask_resource_host_waits: u64,
    peak_host_staging_bytes: usize,
    layout_conversion_bytes: usize,
    host_to_device_bytes: u64,
    device_to_host_bytes: u64,
    device_to_device_bytes: u64,
    overview_count: usize,
    overview_resampling: Option<OverviewResampling>,
    reopened: bool,
    atomically_published: bool,
    timings: RasterWriteTimings,
    budget: writer_session::RasterWriteBudget,
}

/// Host-monotonic stage timings for a complete raster write.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RasterWriteTimings {
    codec_setup_ns: u64,
    codec_encode_ns: u64,
    codec_finalize_ns: u64,
    encoded_write_ns: u64,
    codec_cleanup_ns: u64,
    staging_parse_ns: u64,
    container_assembly_ns: u64,
    file_sync_ns: u64,
    verification_ns: u64,
    publication_ns: u64,
}

impl RasterWriteReceipt {
    /// Encoded full-resolution internal mask bytes, zero when no explicit mask was written.
    pub const fn mask_payload_bytes(&self) -> u64 {
        self.mask_payload_bytes
    }
    pub const fn mask_chunk_count(&self) -> usize {
        self.mask_chunk_count
    }
    /// Packed validity D2H bytes accumulated over successful CUDA mutations.
    pub const fn mask_device_to_host_bytes(&self) -> u64 {
        self.mask_device_to_host_bytes
    }
    /// Explicit shared PACK completion waits, excluding allocator/SDK-private waits.
    pub const fn mask_completion_host_waits(&self) -> u64 {
        self.mask_completion_host_waits
    }
    /// Aggregate explicit resource waits through retirement, excluding SDK/private allocator waits.
    pub const fn mask_resource_host_waits(&self) -> u64 {
        self.mask_resource_host_waits
    }
    /// Shared admission and known private disk facts at finalization.
    pub const fn budget(&self) -> &writer_session::RasterWriteBudget {
        &self.budget
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub const fn driver(&self) -> RasterWriteDriver {
        self.driver
    }

    pub const fn backend(&self) -> RasterWriteBackend {
        self.backend
    }

    pub const fn variant(&self) -> TiffWriteVariant {
        self.variant
    }

    pub const fn compression(&self) -> RasterWriteCompression {
        self.compression
    }

    pub const fn block_layout(&self) -> TiffWriteBlockLayout {
        self.block_layout
    }

    pub const fn logical_bytes(&self) -> usize {
        self.logical_bytes
    }

    pub const fn encoded_payload_bytes(&self) -> u64 {
        self.encoded_payload_bytes
    }

    pub const fn metadata_bytes(&self) -> u64 {
        self.metadata_bytes
    }

    pub const fn file_bytes(&self) -> u64 {
        self.file_bytes
    }

    pub const fn chunk_count(&self) -> usize {
        self.chunk_count
    }

    pub const fn peak_host_staging_bytes(&self) -> usize {
        self.peak_host_staging_bytes
    }

    pub const fn layout_conversion_bytes(&self) -> usize {
        self.layout_conversion_bytes
    }

    pub const fn host_to_device_bytes(&self) -> u64 {
        self.host_to_device_bytes
    }

    pub const fn device_to_host_bytes(&self) -> u64 {
        self.device_to_host_bytes
    }

    pub const fn device_to_device_bytes(&self) -> u64 {
        self.device_to_device_bytes
    }

    pub const fn overview_count(&self) -> usize {
        self.overview_count
    }

    pub const fn overview_resampling(&self) -> Option<OverviewResampling> {
        self.overview_resampling
    }

    pub const fn reopened(&self) -> bool {
        self.reopened
    }

    pub const fn atomically_published(&self) -> bool {
        self.atomically_published
    }

    pub const fn timings(&self) -> &RasterWriteTimings {
        &self.timings
    }
}

impl RasterWriteTimings {
    pub const fn codec_setup_ns(&self) -> u64 {
        self.codec_setup_ns
    }

    pub const fn codec_encode_ns(&self) -> u64 {
        self.codec_encode_ns
    }

    pub const fn codec_finalize_ns(&self) -> u64 {
        self.codec_finalize_ns
    }

    pub const fn encoded_write_ns(&self) -> u64 {
        self.encoded_write_ns
    }

    pub const fn codec_cleanup_ns(&self) -> u64 {
        self.codec_cleanup_ns
    }

    pub const fn staging_parse_ns(&self) -> u64 {
        self.staging_parse_ns
    }

    pub const fn container_assembly_ns(&self) -> u64 {
        self.container_assembly_ns
    }

    pub const fn file_sync_ns(&self) -> u64 {
        self.file_sync_ns
    }

    pub const fn verification_ns(&self) -> u64 {
        self.verification_ns
    }

    pub const fn publication_ns(&self) -> u64 {
        self.publication_ns
    }
}
