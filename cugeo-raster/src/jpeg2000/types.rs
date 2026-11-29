// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Jpeg2000ContainerKind {
    Jp2 = 1,
    J2k = 2,
}

impl Jpeg2000ContainerKind {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Jp2 => "jp2",
            Self::J2k => "j2k",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Jpeg2000MetadataAuthority {
    None = 0,
    GeoJp2 = 1,
    GmlJp2 = 2,
}

impl Jpeg2000MetadataAuthority {
    pub const fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::GeoJp2 => "geojp2",
            Self::GmlJp2 => "gmljp2",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Jpeg2000Info {
    pub width: usize,
    pub height: usize,
    pub components: usize,
    pub precision: u8,
    pub dtype: DataType,
    pub codec: String,
    pub container: Jpeg2000ContainerKind,
    pub x_origin: usize,
    pub y_origin: usize,
    pub x_limit: usize,
    pub y_limit: usize,
    pub resolution_levels: u32,
    pub tile_width: usize,
    pub tile_height: usize,
    pub tile_x_origin: usize,
    pub tile_y_origin: usize,
    pub tiles_x: usize,
    pub tiles_y: usize,
}

#[cfg(feature = "nvjpeg2k")]
impl Jpeg2000Info {
    pub(crate) fn image_spec(&self) -> Result<crate::Jpeg2000ImageSpec> {
        crate::Jpeg2000ImageSpec::new(
            crate::Jpeg2000ReferenceGrid::new(
                self.x_origin,
                self.y_origin,
                self.x_limit,
                self.y_limit,
            )?,
            self.components,
            self.precision,
            self.resolution_levels,
        )
    }
}

pub struct Jpeg2000Source {
    path: PathBuf,
    #[cfg_attr(not(feature = "nvjpeg2k"), allow(dead_code))]
    file: File,
    #[cfg_attr(not(feature = "nvjpeg2k"), allow(dead_code))]
    file_length: u64,
    info: Jpeg2000Info,
    metadata_authority: Jpeg2000MetadataAuthority,
    #[cfg_attr(not(feature = "nvjpeg2k"), allow(dead_code))]
    native_identity: NativeInfo,
    associated_metadata: Option<crate::io::catalog::OwnedCatalog>,
    pub(crate) native_grid_only: bool,
    mask_discovery:
        std::result::Result<Option<f64>, crate::io::masks::discovery::MaskDiscoveryFailure>,
    #[cfg(feature = "nvjpeg2k")]
    retained_snapshot: Mutex<Option<Arc<Vec<u8>>>>,
    pub(crate) creator_pid: u32,
    #[cfg_attr(not(feature = "nvimagecodec"), allow(dead_code))]
    extension_path: Option<PathBuf>,
    _allocation_leases: [Option<crate::MemoryAdmissionLease>; 3],
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct CodestreamInfo {
    reversibility: Option<&'static str>,
    width: usize,
    height: usize,
    components: usize,
    precision: u8,
    x_origin: usize,
    y_origin: usize,
    x_limit: usize,
    y_limit: usize,
    resolution_levels: u32,
    tile_width: usize,
    tile_height: usize,
    tile_x_origin: usize,
    tile_y_origin: usize,
    tiles_x: usize,
    tiles_y: usize,
}

#[derive(Debug, PartialEq)]
struct NativeInfo {
    color_interpretations: WriterVec<ColorInterpretation>,
    mask_validity: NativeMaskValidity,
    metadata: crate::io::catalog::OwnedCatalog,
    container: Jpeg2000ContainerKind,
    codestream: CodestreamInfo,
    georeference: Option<crate::io::GuardedGeoreference>,
    metadata_authority: Jpeg2000MetadataAuthority,
    write_metadata: Option<ParsedWriteMetadata>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Jpeg2000BandMetadata {
    pub color_interpretation: ColorInterpretation,
    pub extra_sample: Option<u16>,
    pub scale: Option<f64>,
    pub offset: Option<f64>,
}

/// Metadata preserved in cugeo-raster's owned JP2 UUID box when JP2 has no
/// interoperable container field for the value.
#[derive(Clone, Debug, PartialEq)]
pub struct Jpeg2000WriteMetadata {
    pub sample_type: NativeSampleType,
    pub bands: Vec<Jpeg2000BandMetadata>,
    pub nodata: Option<f64>,
    pub rpc: Option<RpcMetadata>,
}

struct ParsedWriteMetadata {
    value: Jpeg2000WriteMetadata,
    _bands_lease: Option<crate::MemoryAdmissionLease>,
}

impl std::ops::Deref for ParsedWriteMetadata {
    type Target = Jpeg2000WriteMetadata;
    fn deref(&self) -> &Jpeg2000WriteMetadata {
        &self.value
    }
}

impl std::fmt::Debug for ParsedWriteMetadata {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.value.fmt(formatter)
    }
}

impl PartialEq for ParsedWriteMetadata {
    fn eq(&self, other: &Self) -> bool {
        self.value == other.value
    }
}

struct GmlJp2Metadata {
    georeference: crate::io::GuardedGeoreference,
    width: usize,
    height: usize,
}

trait ReadAt {
    fn length(&self) -> u64;
    fn read_exact_at(&self, offset: u64, destination: &mut [u8]) -> Result<()>;
}

struct FileReader<'a> {
    file: &'a File,
    length: u64,
}

impl ReadAt for FileReader<'_> {
    fn length(&self) -> u64 {
        self.length
    }

    fn read_exact_at(&self, offset: u64, destination: &mut [u8]) -> Result<()> {
        checked_range(
            offset,
            destination.len() as u64,
            self.length,
            "JPEG2000 read",
        )?;
        FileExt::read_exact_at(self.file, destination, offset)
            .map_err(|error| Error::Io(format!("read JPEG2000 at offset {offset}: {error}")))
    }
}

#[cfg_attr(not(feature = "nvjpeg2k"), allow(dead_code))]
struct SliceReader<'a>(&'a [u8]);

impl ReadAt for SliceReader<'_> {
    fn length(&self) -> u64 {
        self.0.len() as u64
    }

    fn read_exact_at(&self, offset: u64, destination: &mut [u8]) -> Result<()> {
        checked_range(
            offset,
            destination.len() as u64,
            self.length(),
            "JPEG2000 read",
        )?;
        let start = usize::try_from(offset)
            .map_err(|_| Error::Unsupported("JPEG2000 offset exceeds size_t".into()))?;
        destination.copy_from_slice(&self.0[start..start + destination.len()]);
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct BoxHeader {
    kind: [u8; 4],
    payload_offset: u64,
    payload_length: u64,
    end: u64,
}

struct Jpeg2000XmlMetadata {
    validity_inspected: bool,
    xmp: bool,
    name: GuardedString,
    value: Option<GuardedString>,
    catalog: Option<crate::io::catalog::GuardedCatalog>,
}
