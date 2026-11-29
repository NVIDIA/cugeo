// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "nvimagecodec")]

use cugeo_raster::NvImageCodecInfo;
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

static NVIMAGECODEC: Mutex<()> = Mutex::new(());

#[test]
fn unified_codec_parses_the_vendored_tiff_without_decoding() {
    let _guard = NVIMAGECODEC.lock().unwrap();
    let info = NvImageCodecInfo::inspect_with_installed_extensions(
        "tests/data/sentinel2_bgr_10m_1001x1001.tif",
    )
    .unwrap();
    assert_eq!((info.width, info.height), (1001, 1001));
    assert_eq!(info.channels, 3);
    assert_eq!(info.codec, "tiff");
    assert_ne!(info.library_version, 0);
    assert_ne!(info.cudart_version, 0);

    let region = NvImageCodecInfo::inspect_region_with_installed_extensions(
        "tests/data/sentinel2_bgr_10m_1001x1001.tif",
        [10, 20, 3, 2],
    )
    .unwrap();
    assert_eq!((region.width, region.height), (3, 2));
    assert_eq!(region.channels, 3);
    assert_eq!(region.codec, "tiff");
}

#[test]
fn unified_codec_rejects_a_corrupt_codestream() {
    let _guard = NVIMAGECODEC.lock().unwrap();
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let path = std::env::temp_dir().join(format!(
        "cugeo-raster-nvimgcodec-corrupt-{}-{nonce}.tif",
        std::process::id()
    ));
    std::fs::write(&path, b"not a TIFF").unwrap();
    assert!(NvImageCodecInfo::inspect_region_with_installed_extensions(
        path.to_str().unwrap(),
        [0, 0, 1, 1]
    )
    .is_err());
    std::fs::remove_file(path).unwrap();
}

#[test]
fn unified_codec_preserves_default_extension_discovery() {
    let _guard = NVIMAGECODEC.lock().unwrap();
    let info =
        NvImageCodecInfo::inspect("tests/data/sentinel2_bgr_10m_1001x1001.tif", None).unwrap();
    assert_eq!((info.width, info.height, info.channels), (1001, 1001, 3));
    assert_eq!(info.codec, "tiff");
}
