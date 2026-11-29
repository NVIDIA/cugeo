// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Merge-tier portable writer qualification against GDAL 3.8.4. Source samples
//! and the factor-spaced nearest-overview model are computed independently by
//! the verifier; no cuGeo read route supplies expected values.

use cugeo_raster::{
    ColorInterpretation, NativeRaster, NativeSampleType, OverviewResampling,
    RasterWriteCompression, RasterWriteDriver, RasterWritePlan, RasterWriteProfile,
    TiffWriteBlockLayout, TiffWriteVariant, WriteBandMetadata,
};
use std::path::PathBuf;
use std::process::Command;

struct OutputDirectory(PathBuf);

impl Drop for OutputDirectory {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn sample(dtype: NativeSampleType, band: usize, row: usize, column: usize) -> Vec<u8> {
    let value = (band * 53 + row * 17 + column * 3) as i32 - 250;
    match dtype {
        NativeSampleType::U8 => vec![value.rem_euclid(251) as u8],
        NativeSampleType::U16 => ((value + 250) as u16 * 7).to_ne_bytes().to_vec(),
        NativeSampleType::I16 => (value as i16).to_ne_bytes().to_vec(),
        NativeSampleType::I32 => (value * 12345).to_ne_bytes().to_vec(),
        NativeSampleType::F32 => (value as f32 / 8.0).to_ne_bytes().to_vec(),
        NativeSampleType::F64 => (value as f64 / 8.0).to_ne_bytes().to_vec(),
    }
}

#[test]
fn native_gtiff_cog_pixels_and_overviews_reopen_with_pinned_gdal() {
    let root = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("writer-encoder-{}", std::process::id()));
    std::fs::create_dir(&root).unwrap();
    let root = OutputDirectory(root);
    let (width, height, bands) = (35_usize, 19_usize, 3_usize);
    for dtype in [
        NativeSampleType::U8,
        NativeSampleType::U16,
        NativeSampleType::I16,
        NativeSampleType::I32,
        NativeSampleType::F32,
        NativeSampleType::F64,
    ] {
        let element = dtype.size();
        for layout in ["padded_bip", "stepped_bsq"] {
            let (row, pixel, band) = match layout {
                "padded_bip" => (width * bands * 2 + 5, bands * 2, 1),
                _ => (width * 2 + 5, 2, (width * 2 + 5) * height + 7),
            };
            let extent =
                ((height - 1) * row + (width - 1) * pixel + (bands - 1) * band + 1) * element;
            let mut input = vec![0xa5a5_a5a5_a5a5_a5a5_u64; (extent + 16).div_ceil(8)];
            let raw = unsafe {
                std::slice::from_raw_parts_mut(input.as_mut_ptr().cast::<u8>(), input.len() * 8)
            };
            for c in 0..bands {
                for y in 0..height {
                    for x in 0..width {
                        let offset = 8 + (c * band + y * row + x * pixel) * element;
                        raw[offset..offset + element].copy_from_slice(&sample(dtype, c, y, x));
                    }
                }
            }
            let before = raw.to_vec();
            let source = unsafe {
                NativeRaster::from_raw(
                    raw.as_ptr().add(8),
                    extent,
                    width,
                    height,
                    bands,
                    row * element,
                    pixel * element,
                    band * element,
                    dtype,
                )
            }
            .unwrap();
            for (driver, name) in [
                (RasterWriteDriver::GeoTiff, "gtiff"),
                (RasterWriteDriver::Cog, "cog"),
            ] {
                for (compression, codec) in [
                    (RasterWriteCompression::None, "none"),
                    (RasterWriteCompression::Lzw, "lzw"),
                    (RasterWriteCompression::Deflate, "deflate"),
                ] {
                    let mut profile = RasterWriteProfile::new(
                        driver,
                        width,
                        height,
                        dtype,
                        [
                            ColorInterpretation::Red,
                            ColorInterpretation::Green,
                            ColorInterpretation::Blue,
                        ]
                        .into_iter()
                        .map(WriteBandMetadata::new)
                        .collect(),
                    )
                    .unwrap()
                    .with_compression(compression)
                    .with_block_layout(TiffWriteBlockLayout::Tiles {
                        width: 16,
                        height: 16,
                    });
                    if driver == RasterWriteDriver::Cog {
                        profile = profile
                            .with_overviews(vec![2, 4], OverviewResampling::Nearest)
                            .unwrap();
                    } else if layout == "stepped_bsq" {
                        profile = profile.with_tiff_variant(TiffWriteVariant::Big);
                    }
                    let path = root
                        .0
                        .join(format!("{name}-{}-{codec}-{layout}.tif", dtype.name()));
                    RasterWritePlan::new(profile, &source)
                        .unwrap()
                        .write(&path, &source, input.capacity() * 8)
                        .unwrap();
                }
            }
            assert_eq!(raw, before);
        }
    }
    let python = std::env::var_os("PYTHON").unwrap_or_else(|| "python3".into());
    let output = Command::new("uv")
        .args(["run", "--no-project", "--python"])
        .arg(python)
        .args(["python", "-c", GDAL_VERIFY])
        .arg(&root.0)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    eprint!("{}", String::from_utf8_lossy(&output.stdout));
}

const GDAL_VERIFY: &str = r#"
import itertools, pathlib, sys
import numpy as np
from osgeo import gdal
assert gdal.VersionInfo('RELEASE_NAME') == '3.8.4', gdal.VersionInfo()
gdal.UseExceptions()
root = pathlib.Path(sys.argv[1])
dtypes = ('uint8','uint16','int16','int32','float32','float64')
cases = list(itertools.product(('gtiff','cog'), dtypes, ('none','lzw','deflate'), ('padded_bip','stepped_bsq')))
expected_paths = {f'{driver}-{dtype}-{codec}-{layout}.tif' for driver,dtype,codec,layout in cases}
assert {p.name for p in root.glob('*.tif')} == expected_paths
band, row, col = np.indices((3,19,35), dtype=np.int64)
base = band * 53 + row * 17 + col * 3 - 250
values = 0
for driver,dtype,codec,layout in cases:
    if dtype == 'uint8': expected = base % 251
    elif dtype == 'uint16': expected = (base + 250) * 7
    elif dtype == 'int32': expected = base * 12345
    elif dtype.startswith('float'): expected = base / 8
    else: expected = base
    expected = expected.astype(dtype)
    ds = gdal.Open(str(root / f'{driver}-{dtype}-{codec}-{layout}.tif'))
    assert ds.RasterCount == 3
    for c in range(3):
        b = ds.GetRasterBand(c+1)
        actual = b.ReadAsArray()
        assert actual.dtype == expected.dtype
        np.testing.assert_array_equal(actual, expected[c])
        values += actual.size
        factors = (2,4) if driver == 'cog' else ()
        assert b.GetOverviewCount() == len(factors)
        for index,factor in enumerate(factors):
            actual = b.GetOverview(index).ReadAsArray()
            np.testing.assert_array_equal(actual, expected[c,::factor,::factor])
            values += actual.size
    ds = None
assert values > 0
print(f'GDAL {gdal.VersionInfo("RELEASE_NAME")}, Python {sys.version.split()[0]}, NumPy {np.__version__}: {len(cases)} files, {values} exact band samples')
"#;
