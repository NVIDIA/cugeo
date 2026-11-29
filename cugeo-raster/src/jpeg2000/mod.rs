// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Narrow JP2/J2K inspection and nvImageCodec GPU decode ownership.

#[cfg(feature = "nvimagecodec")]
use crate::io::Window;
use crate::io::{ColorInterpretation, Georeference};
#[cfg(feature = "nvimagecodec")]
use crate::memory::{Layout, RasterViewMut, Residency};
#[cfg(feature = "nvimagecodec")]
use crate::nvimagecodec::{NvImageCodecDecode, NvImageCodecInfo};
use crate::tiff::parse_embedded_geotiff;
use crate::tiff::writer_session::{
    writer_format, writer_repeat, writer_text, writer_vec, writer_zeroed, GuardedString, WriterVec,
};
use crate::{DataType, Error, NativeSampleType, Result, RpcMetadata};
#[cfg(feature = "nvimagecodec")]
use std::ffi::c_void;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
#[cfg(feature = "nvjpeg2k")]
use std::sync::{Arc, Mutex};

const JP2_SIGNATURE: [u8; 12] = [0, 0, 0, 12, b'j', b'P', b' ', b' ', 0x0d, 0x0a, 0x87, 0x0a];
pub(crate) const GEOJP2_UUID: [u8; 16] = [
    0xb1, 0x4b, 0xf8, 0xbd, 0x08, 0x3d, 0x4b, 0x43, 0xa5, 0xae, 0x8c, 0xd7, 0xd5, 0xa6, 0xce, 0x03,
];
pub(crate) const CUGEO_RASTER_JP2_METADATA_UUID: [u8; 16] = [
    0x63, 0x75, 0x52, 0x61, 0x73, 0x74, 0x65, 0x72, 0x9d, 0x7b, 0x47, 0x11, 0x8a, 0x5e, 0x21, 0x01,
];
pub(crate) const CUGEO_RASTER_JP2_METADATA_MAGIC: &[u8; 8] = b"CURASTR1";
const MAX_CUGEO_RASTER_JP2_METADATA_BYTES: u64 = 1024 * 1024;
const MAX_GEOJP2_BYTES: u64 = 64 * 1024 * 1024;
pub(crate) const MAX_GMLJP2_XML_BYTES: u64 = 4 * 1024 * 1024;
#[cfg(feature = "nvimagecodec")]
const NVIMGCODEC_UINT8: u32 = 0x0802;
#[cfg(feature = "nvimagecodec")]
const NVIMGCODEC_UINT16: u32 = 0x1004;

include!("types.rs");
include!("source.rs");
include!("masks.rs");
include!("boxes.rs");
include!("metadata_box.rs");
include!("gmljp2.rs");
include!("codestream.rs");
include!("validate.rs");

#[cfg(feature = "nvjpeg2k")]
pub(crate) mod mask_lanes;

#[cfg(all(test, feature = "nvjpeg2k"))]
mod mask_runtime_tests;

#[cfg(all(test, feature = "nvjpeg2k"))]
mod native_stream_tests;

#[cfg(test)]
mod tests {
    include!("tests.rs");
}

#[cfg(test)]
mod writer_allocation_tests;
