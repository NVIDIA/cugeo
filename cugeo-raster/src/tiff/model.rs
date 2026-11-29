// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::diagnostics::{align_up, elapsed_ns, json_escape};
use crate::io::{
    Backend, BlockLayout, ColorInterpretation, Compression, Conversion, Crs, CrsKind, DatasetInfo,
    IoStrategy, MetadataValue, PixelInterpretation, PlanStatus, ReadPlan, SampleType, Window,
};
use crate::memory::{Layout, LayoutClass, RasterViewMut, Residency};
use crate::read_batch::{BatchMetric, BatchReadOperation, BatchRuntimeFailure};
use crate::RpcMetadata;
use crate::{DataType, Error, RasterMut, Result};
use std::collections::HashMap;
use std::ffi::c_void;
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::marker::PhantomData;
use std::ops::Range;
#[cfg(target_os = "linux")]
use std::os::fd::AsRawFd;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

const MAX_IFDS: usize = 256;
const MAX_IFD_ENTRIES: usize = 4096;
pub(crate) const MAX_METADATA_VALUE_BYTES: usize = 64 * 1024 * 1024;
const MAX_CHUNK_BYTES: usize = 512 * 1024 * 1024;
static NEXT_DATASET_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_WRITE_TEMP_ID: AtomicU64 = AtomicU64::new(1);

const TAG_NEW_SUBFILE_TYPE: u16 = 254;
const TAG_IMAGE_WIDTH: u16 = 256;
const TAG_IMAGE_LENGTH: u16 = 257;
const TAG_BITS_PER_SAMPLE: u16 = 258;
const TAG_COMPRESSION: u16 = 259;
const TAG_PHOTOMETRIC: u16 = 262;
const TAG_FILL_ORDER: u16 = 266;
const TAG_STRIP_OFFSETS: u16 = 273;
const TAG_ORIENTATION: u16 = 274;
const TAG_SAMPLES_PER_PIXEL: u16 = 277;
const TAG_ROWS_PER_STRIP: u16 = 278;
const TAG_STRIP_BYTE_COUNTS: u16 = 279;
const TAG_PLANAR_CONFIGURATION: u16 = 284;
const TAG_PREDICTOR: u16 = 317;
const TAG_TILE_WIDTH: u16 = 322;
const TAG_TILE_LENGTH: u16 = 323;
const TAG_TILE_OFFSETS: u16 = 324;
const TAG_TILE_BYTE_COUNTS: u16 = 325;
const TAG_SUB_IFDS: u16 = 330;
const TAG_EXTRA_SAMPLES: u16 = 338;
const TAG_SAMPLE_FORMAT: u16 = 339;
const TAG_MODEL_PIXEL_SCALE: u16 = 33550;
const TAG_MODEL_TIEPOINT: u16 = 33922;
const TAG_MODEL_TRANSFORMATION: u16 = 34264;
const TAG_GEO_KEY_DIRECTORY: u16 = 34735;
const TAG_GEO_DOUBLE_PARAMS: u16 = 34736;
const TAG_GEO_ASCII_PARAMS: u16 = 34737;
const TAG_RPC_COEFFICIENTS: u16 = 50844;
const TAG_GDAL_METADATA: u16 = 42112;
const TAG_GDAL_NODATA: u16 = 42113;

const GEO_KEY_RASTER_TYPE: u16 = 1025;
const GEO_KEY_GEOGRAPHIC_TYPE: u16 = 2048;
const GEO_KEY_PROJECTED_CS_TYPE: u16 = 3072;
const USER_DEFINED_GEO_KEY: u16 = 32767;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Endian {
    Little,
    Big,
}

/// Native scalar sample representations supported by cugeo-raster's TIFF host
/// reader. This is intentionally separate from [`DataType`], whose closed v1
/// contract describes imagery accepted by the warp C/CUDA ABI.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NativeSampleType {
    U8,
    U16,
    I16,
    I32,
    F32,
    F64,
}

/// A caller-owned, positive-stride immutable host raster for native samples.
///
/// The view performs no conversion. Writers that require a packed codec
/// layout gather one bounded block explicitly and report that conversion.
#[derive(Debug)]
pub struct NativeRaster<'a> {
    data: *const u8,
    extent: usize,
    width: usize,
    height: usize,
    bands: usize,
    row_stride: usize,
    pixel_stride: usize,
    band_stride: usize,
    sample_type: NativeSampleType,
    _owner: PhantomData<&'a [u8]>,
}

/// Caller-owned, positive-stride CUDA device raster used by exact device
/// writer lanes. Construction validates arithmetic only; execution validates
/// the selected backend and requires an explicit live CUDA stream.
#[derive(Debug)]
pub struct NativeDeviceRaster<'a> {
    data: *const u8,
    extent: usize,
    width: usize,
    height: usize,
    bands: usize,
    row_stride: usize,
    pixel_stride: usize,
    band_stride: usize,
    sample_type: NativeSampleType,
    _owner: PhantomData<&'a [u8]>,
}

/// Caller-owned writable CUDA raster with native sample types and positive
/// strides. Layout admission is shared with NativeDeviceRaster; no allocation
/// or transfer occurs. Device operations retain the mutable borrow through completion.
#[derive(Debug)]
pub struct NativeDeviceRasterMut<'a> {
    view: NativeDeviceRaster<'a>,
    _owner: PhantomData<&'a mut [u8]>,
}
impl NativeDeviceRasterMut<'_> {
    /// # Safety
    /// Every addressed sample is writable CUDA memory for the returned lifetime,
    /// belongs to the executing context, and has no overlapping mutable borrow.
    /// Writable samples are disjoint, and forbidden input/output or pending
    /// output overlap is a caller precondition without runtime alias validation.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn from_raw<'a>(
        data: *mut u8,
        extent: usize,
        width: usize,
        height: usize,
        bands: usize,
        row_stride: usize,
        pixel_stride: usize,
        band_stride: usize,
        sample_type: NativeSampleType,
    ) -> Result<NativeDeviceRasterMut<'a>> {
        Ok(NativeDeviceRasterMut {
            view: NativeDeviceRaster::from_raw(
                data,
                extent,
                width,
                height,
                bands,
                row_stride,
                pixel_stride,
                band_stride,
                sample_type,
            )?,
            _owner: PhantomData,
        })
    }
    pub fn as_view(&self) -> &NativeDeviceRaster<'_> {
        &self.view
    }
}

impl NativeDeviceRaster<'_> {
    /// # Safety
    /// `data` must remain a readable CUDA device allocation for the returned
    /// lifetime and every address selected by the positive strides must be in
    /// the declared allocation extent.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn from_raw<'a>(
        data: *const u8,
        extent: usize,
        width: usize,
        height: usize,
        bands: usize,
        row_stride: usize,
        pixel_stride: usize,
        band_stride: usize,
        sample_type: NativeSampleType,
    ) -> Result<NativeDeviceRaster<'a>> {
        validate_native_layout(
            data as usize,
            extent,
            width,
            height,
            bands,
            row_stride,
            pixel_stride,
            band_stride,
            sample_type,
        )?;
        Ok(NativeDeviceRaster {
            data,
            extent,
            width,
            height,
            bands,
            row_stride,
            pixel_stride,
            band_stride,
            sample_type,
            _owner: PhantomData,
        })
    }

    pub const fn as_ptr(&self) -> *const u8 {
        self.data
    }
    pub const fn extent_bytes(&self) -> usize {
        self.extent
    }
    pub const fn width(&self) -> usize {
        self.width
    }
    pub const fn height(&self) -> usize {
        self.height
    }
    pub const fn bands(&self) -> usize {
        self.bands
    }
    pub const fn row_stride(&self) -> usize {
        self.row_stride
    }
    pub const fn pixel_stride(&self) -> usize {
        self.pixel_stride
    }
    pub const fn band_stride(&self) -> usize {
        self.band_stride
    }
    pub const fn sample_type(&self) -> NativeSampleType {
        self.sample_type
    }
}

impl NativeRaster<'_> {
    /// Constructs a validated view over caller-owned host memory.
    ///
    /// # Safety
    /// `data..data + extent` must remain readable for the returned lifetime.
    /// Every address selected by the declared positive strides must refer to
    /// that allocation, and the allocation must not be mutated concurrently.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn from_raw<'a>(
        data: *const u8,
        extent: usize,
        width: usize,
        height: usize,
        bands: usize,
        row_stride: usize,
        pixel_stride: usize,
        band_stride: usize,
        sample_type: NativeSampleType,
    ) -> Result<NativeRaster<'a>> {
        validate_native_layout(
            data as usize,
            extent,
            width,
            height,
            bands,
            row_stride,
            pixel_stride,
            band_stride,
            sample_type,
        )?;
        Ok(NativeRaster {
            data,
            extent,
            width,
            height,
            bands,
            row_stride,
            pixel_stride,
            band_stride,
            sample_type,
            _owner: PhantomData,
        })
    }

    pub const fn as_ptr(&self) -> *const u8 {
        self.data
    }

    pub const fn extent_bytes(&self) -> usize {
        self.extent
    }

    pub const fn width(&self) -> usize {
        self.width
    }

    pub const fn height(&self) -> usize {
        self.height
    }

    pub const fn bands(&self) -> usize {
        self.bands
    }

    pub const fn row_stride(&self) -> usize {
        self.row_stride
    }

    pub const fn pixel_stride(&self) -> usize {
        self.pixel_stride
    }

    pub const fn band_stride(&self) -> usize {
        self.band_stride
    }

    pub const fn sample_type(&self) -> NativeSampleType {
        self.sample_type
    }
}

impl NativeSampleType {
    pub const fn size(self) -> usize {
        match self {
            Self::U8 => 1,
            Self::U16 | Self::I16 => 2,
            Self::I32 | Self::F32 => 4,
            Self::F64 => 8,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::U8 => "uint8",
            Self::U16 => "uint16",
            Self::I16 => "int16",
            Self::I32 => "int32",
            Self::F32 => "float32",
            Self::F64 => "float64",
        }
    }
}

impl From<DataType> for NativeSampleType {
    fn from(value: DataType) -> Self {
        match value {
            DataType::U8 => Self::U8,
            DataType::U16 => Self::U16,
            DataType::F32 => Self::F32,
        }
    }
}

/// A caller-owned, positive-stride mutable host raster for native TIFF
/// samples. The view performs no conversion: successful reads produce the
/// file's declared scalar type in host byte order.
#[derive(Debug)]
pub struct NativeRasterMut<'a> {
    data: *mut u8,
    extent: usize,
    width: usize,
    height: usize,
    bands: usize,
    row_stride: usize,
    pixel_stride: usize,
    band_stride: usize,
    sample_type: NativeSampleType,
    _owner: PhantomData<&'a mut [u8]>,
}

impl NativeRasterMut<'_> {
    /// Constructs a validated view over caller-owned memory.
    ///
    /// # Safety
    /// `data..data + extent` must remain writable and exclusively borrowed for
    /// the returned lifetime. Every address selected by the declared positive
    /// strides must refer to that allocation. Writable samples are disjoint
    /// and must not overlap operation inputs or other outputs, including pending
    /// work. Alias validation is not performed at runtime.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn from_raw<'a>(
        data: *mut u8,
        extent: usize,
        width: usize,
        height: usize,
        bands: usize,
        row_stride: usize,
        pixel_stride: usize,
        band_stride: usize,
        sample_type: NativeSampleType,
    ) -> Result<NativeRasterMut<'a>> {
        validate_native_layout(
            data as usize,
            extent,
            width,
            height,
            bands,
            row_stride,
            pixel_stride,
            band_stride,
            sample_type,
        )?;
        Ok(NativeRasterMut {
            data,
            extent,
            width,
            height,
            bands,
            row_stride,
            pixel_stride,
            band_stride,
            sample_type,
            _owner: PhantomData,
        })
    }

    pub const fn width(&self) -> usize {
        self.width
    }

    /// Returns the logical-origin pointer. The complete allocation remains
    /// exclusively borrowed for the lifetime of this view.
    pub const fn as_ptr(&self) -> *const u8 {
        self.data
    }

    /// Returns the logical-origin pointer for native execution.
    pub const fn as_mut_ptr(&mut self) -> *mut u8 {
        self.data
    }

    /// Returns the forward byte extent validated by the constructor.
    pub const fn extent_bytes(&self) -> usize {
        self.extent
    }

    pub const fn height(&self) -> usize {
        self.height
    }

    pub const fn bands(&self) -> usize {
        self.bands
    }

    pub const fn row_stride(&self) -> usize {
        self.row_stride
    }

    pub const fn pixel_stride(&self) -> usize {
        self.pixel_stride
    }

    pub const fn band_stride(&self) -> usize {
        self.band_stride
    }

    pub const fn sample_type(&self) -> NativeSampleType {
        self.sample_type
    }
}

impl Endian {
    fn u16(self, bytes: &[u8]) -> u16 {
        let value = [bytes[0], bytes[1]];
        match self {
            Self::Little => u16::from_le_bytes(value),
            Self::Big => u16::from_be_bytes(value),
        }
    }

    fn u32(self, bytes: &[u8]) -> u32 {
        let value = [bytes[0], bytes[1], bytes[2], bytes[3]];
        match self {
            Self::Little => u32::from_le_bytes(value),
            Self::Big => u32::from_be_bytes(value),
        }
    }

    fn u64(self, bytes: &[u8]) -> u64 {
        let value = [
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ];
        match self {
            Self::Little => u64::from_le_bytes(value),
            Self::Big => u64::from_be_bytes(value),
        }
    }

    fn f32(self, bytes: &[u8]) -> f32 {
        f32::from_bits(self.u32(bytes))
    }

    fn f64(self, bytes: &[u8]) -> f64 {
        f64::from_bits(self.u64(bytes))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Format {
    Classic,
    Big,
}

impl Format {
    const fn offset_size(self) -> usize {
        match self {
            Self::Classic => 4,
            Self::Big => 8,
        }
    }

    const fn entry_size(self) -> usize {
        match self {
            Self::Classic => 12,
            Self::Big => 20,
        }
    }
}

#[derive(Clone, Debug)]
struct Entry {
    tag: u16,
    field_type: u16,
    count: u64,
    value_offset: u64,
    inline: [u8; 8],
}

#[derive(Clone, Debug)]
pub struct ImageInfo {
    pub ifd_offset: u64,
    pub width: usize,
    pub height: usize,
    pub bands: usize,
    /// The exact homogeneous scalar representation declared by the TIFF, when
    /// it is supported by the native host reader.
    pub sample_type: Option<NativeSampleType>,
    /// Compatibility view for the v1 imagery warp ABI. Signed integers and
    /// Float64 deliberately remain absent here.
    pub dtype: Option<DataType>,
    pub bits_per_sample: Vec<u16>,
    pub sample_format: Vec<u16>,
    pub compression: u16,
    pub photometric: u16,
    pub planar_configuration: u16,
    pub orientation: u16,
    pub fill_order: u16,
    pub predictor: u16,
    pub new_subfile_type: u32,
    pub tile_width: Option<usize>,
    pub tile_height: Option<usize>,
    pub rows_per_strip: Option<usize>,
    pub chunk_offsets: Vec<u64>,
    pub chunk_byte_counts: Vec<u64>,
    pub extra_samples: Vec<u16>,
    pub sub_ifd_offsets: Vec<u64>,
    /// Offset of the next IFD in this directory's chain; zero ends the chain.
    pub next_ifd_offset: u64,
    /// GDAL_NODATA declared on this IFD only. It is never inherited by a
    /// mask, overview, or unrelated image directory.
    pub nodata: Option<f64>,
    pub band_scales: Vec<MetadataValue<f64>>,
    pub band_offsets: Vec<MetadataValue<f64>>,
    pub metadata: crate::io::MetadataCatalog,
    pub(crate) unqualified_validity: bool,
}

impl ImageInfo {
    pub fn is_tiled(&self) -> bool {
        self.tile_width.is_some()
    }

    pub fn is_reduced_resolution(&self) -> bool {
        self.new_subfile_type & 1 != 0
    }

    pub fn is_mask(&self) -> bool {
        self.new_subfile_type & 4 != 0
    }

    fn compression_name(&self) -> &'static str {
        match self.compression {
            1 => "none",
            5 => "lzw",
            7 => "jpeg",
            8 | 32946 => "deflate",
            34712 => "jpeg2000",
            50000 | 50001 => "zstd",
            _ => "unknown",
        }
    }
}

#[derive(Clone, Debug)]
pub struct SourceInfo {
    pub byte_order: &'static str,
    pub bigtiff: bool,
    pub images: Vec<ImageInfo>,
    pub transform: Option<[f64; 6]>,
    pub area_or_point: Option<&'static str>,
    pub epsg: Option<u16>,
    pub nodata: Option<f64>,
    pub rpc: Option<RpcMetadata>,
    pub geo_key_directory: Vec<u16>,
    pub geo_double_params: Vec<f64>,
    pub geo_ascii_params: String,
}

/// GeoTIFF fields reused by the GeoJP2 UUID-box parser. Pixel storage in the
/// embedded TIFF is not an image backend; only its bounded metadata payload is
/// authoritative for the enclosing JPEG2000 source.
#[derive(Debug, PartialEq)]
pub(crate) struct EmbeddedGeoTiffMetadata {
    pub(crate) georeference: crate::io::GuardedGeoreference,
    pub(crate) validity_inspected: bool,
}

pub(crate) fn parse_embedded_geotiff(bytes: &[u8]) -> Result<EmbeddedGeoTiffMetadata> {
    let length = u64::try_from(bytes.len())
        .map_err(|_| Error::Unsupported("embedded GeoJP2 TIFF exceeds u64".into()))?;
    let reader = SliceReader(bytes);
    let (_, source, typed) = Parser::new(&reader, length)?.parse(Path::new("<embedded-geojp2>"))?;
    let validity_inspected = !source.images.is_empty()
        && source.images.iter().all(|image| {
            image.metadata.discovery == crate::io::MetadataAvailability::Present
                && image
                    .metadata
                    .domains
                    .iter()
                    .filter(|domain| domain.origin != crate::io::MetadataOrigin::Encoding)
                    .all(|domain| {
                        domain.availability == crate::io::MetadataAvailability::Present
                            && domain.kind == crate::io::MetadataDomainKind::KeyValue
                    })
        });
    Ok(EmbeddedGeoTiffMetadata {
        georeference: typed.georeference().scoped_clone()?,
        validity_inspected,
    })
}

pub struct RasterSource {
    dataset_id: u64,
    path: PathBuf,
    absolute_path: PathBuf,
    file: File,
    #[cfg(all(feature = "gds", target_os = "linux"))]
    gds_transport: GdsTransport,
    file_length: u64,
    endian: Endian,
    info: SourceInfo,
    typed_info: DatasetInfo,
    chunk_cache: Mutex<ChunkCache>,
    mask_sidecar: Option<std::result::Result<Box<RasterSource>, MaskDiscoveryFailure>>,
    pam_validity: std::result::Result<bool, MaskDiscoveryFailure>,
    metadata_leases: WriterVec<crate::MemoryAdmissionLease>,
    metadata_admission: Option<crate::io::host_memory::HostAdmission>,
}

/// Cloneable positional-read owner retained by an immutable batch plan's
/// native worker team. Cloning the descriptor preserves the same underlying
/// file identity without borrowing the `RasterSource` across worker threads.
#[derive(Debug)]
pub(crate) struct BatchFileReader {
    file: File,
    file_length: u64,
}

impl BatchFileReader {
    pub(crate) fn read_exact_at(
        &self,
        offset: u64,
        destination: &mut [u8],
        system_calls: &mut u64,
    ) -> std::result::Result<(), BatchRuntimeFailure> {
        let length = destination.len() as u64;
        let end = offset
            .checked_add(length)
            .ok_or(BatchRuntimeFailure::ReadRangeOverflow { offset, length })?;
        if end > self.file_length {
            return Err(BatchRuntimeFailure::ReadRangeExceedsFile {
                offset,
                length,
                file_length: self.file_length,
            });
        }
        let mut consumed = 0usize;
        while consumed < destination.len() {
            *system_calls =
                system_calls
                    .checked_add(1)
                    .ok_or(BatchRuntimeFailure::MetricOverflow(
                        BatchMetric::SystemCalls,
                    ))?;
            let read_offset = offset.checked_add(consumed as u64).ok_or(
                BatchRuntimeFailure::ReadOffsetOverflow {
                    offset,
                    advance: consumed as u64,
                },
            )?;
            match self.file.read_at(&mut destination[consumed..], read_offset) {
                Ok(0) => {
                    return Err(BatchRuntimeFailure::UnexpectedEof {
                        operation: BatchReadOperation::Positional,
                        offset: read_offset,
                    })
                }
                Ok(count) => consumed += count,
                Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(error) => {
                    return Err(BatchRuntimeFailure::from_io_error(
                        BatchReadOperation::Positional,
                        read_offset,
                        &error,
                    ))
                }
            }
        }
        Ok(())
    }
}
