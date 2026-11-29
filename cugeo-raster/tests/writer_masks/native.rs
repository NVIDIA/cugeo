// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::super::*;
use super::*;
use crate::MemoryAdmission;
use std::os::unix::fs::FileExt;

struct Directory(PathBuf);
impl Directory {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "cugeo-mask-helper-{}-{}",
            std::process::id(),
            NEXT_WRITE_TEMP_ID.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&path).unwrap();
        Self(path)
    }
    fn private_file(&self) -> File {
        let (path, file, _path_lease) = create_atomic_temp(&self.0.join("mask.tif")).unwrap();
        std::fs::remove_file(path).unwrap();
        file
    }
}
impl Drop for Directory {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.0).unwrap();
    }
}

fn profile(width: usize, height: usize) -> RasterWriteProfile {
    RasterWriteProfile::new(
        RasterWriteDriver::GeoTiff,
        width,
        height,
        NativeSampleType::U8,
        vec![WriteBandMetadata::new(ColorInterpretation::Gray)],
    )
    .unwrap()
}

fn view(bytes: &[u8], width: usize, height: usize, row: usize, pixel: usize) -> NativeRaster<'_> {
    unsafe {
        NativeRaster::from_raw(
            bytes.as_ptr(),
            bytes.len(),
            width,
            height,
            1,
            row,
            pixel,
            1,
            NativeSampleType::U8,
        )
    }
    .unwrap()
}

fn read_all(staging: &mut writer_staging::WriterStaging, width: usize, height: usize) -> Vec<u8> {
    let mut output = vec![0; width * height];
    for (y, row) in output.chunks_exact_mut(width).enumerate() {
        staging.copy_sampled_row(y, 0, 1, width, row).unwrap();
    }
    output
}

#[test]
fn ordered_windows_preserve_unaddressed_validity_and_source_canaries() {
    // dataset-writer-contract.md: first partial explicit mutation leaves the
    // untouched region invalid; later full/window mutations replace in order.
    let dir = Directory::new();
    let (width, height) = (37, 19);
    for capacity in [8, 24, 64] {
        let admission = MemoryAdmission::try_new(4096, 2).unwrap();
        let mut staging = writer_staging::WriterStaging::new(
            dir.private_file(),
            &profile(width, height),
            &[0],
            capacity,
            &admission,
        )
        .unwrap();
        let charge = admission.info().unwrap().current_bytes;
        let mut model = vec![0; width * height];
        for (sequence, [x, y, w, h]) in [
            [3, 2, 31, 13],
            [8, 7, 15, 12],
            [0, 0, 37, 19],
            [36, 18, 1, 1],
            [0, 0, 17, 4],
        ]
        .into_iter()
        .enumerate()
        {
            let (stride, step) = (w * 3 + 7, 3);
            let mut input = vec![0xa5; stride * h + 16];
            for row in 0..h {
                for col in 0..w {
                    let value = [0, 1, 128, 255][(row * w + col + sequence) % 4];
                    input[8 + row * stride + col * step] = value;
                    model[(y + row) * width + x + col] = value;
                }
            }
            let original = input.clone();
            staging
                .copy_window(
                    Window::new(x, y, w, h).unwrap(),
                    &view(&input[8..], w, h, stride, step),
                )
                .unwrap();
            assert_eq!(input, original);
            drop(input);
            assert_eq!(read_all(&mut staging, width, height), model);
            assert_eq!(admission.info().unwrap().current_bytes, charge);
        }
        drop(staging);
        assert_eq!(admission.info().unwrap().current_bytes, 0);
    }
}

#[test]
fn packing_matches_per_pixel_binary_model_across_rows_and_block_edges() {
    let dir = Directory::new();
    for width in [1, 7, 8, 9, 15, 16, 17, 65, 257] {
        let height = 5;
        let input: Vec<_> = (0..width * height)
            .map(|i| [0, 1, 128, 255][(i * 7 + i / width) % 4])
            .collect();
        let admission = MemoryAdmission::try_new(4096, 2).unwrap();
        let mut staging = writer_staging::WriterStaging::new(
            dir.private_file(),
            &profile(width, height),
            &[0],
            8,
            &admission,
        )
        .unwrap();
        staging
            .copy_full(&view(&input, width, height, width, 1))
            .unwrap();
        for (x, y, w, h) in [(0, 0, width, height), (width / 2, 1, width - width / 2, 3)] {
            for padding in [0, 3, 16] {
                let stored_width = w + padding;
                let stored_height = h + 2;
                let row_bytes = stored_width.div_ceil(8);
                for scratch_bytes in [8, 9, 24, 67] {
                    let mut output = vec![0xcd; row_bytes * stored_height + 16];
                    let mut scratch = vec![0xa5; scratch_bytes + 16];
                    pack_block(
                        &mut staging,
                        Window::new(x, y, w, h).unwrap(),
                        [stored_height, stored_width],
                        &mut scratch[8..8 + scratch_bytes],
                        &mut output[8..8 + row_bytes * stored_height],
                    )
                    .unwrap();
                    for row in 0..stored_height {
                        for col in 0..row_bytes * 8 {
                            let actual =
                                (output[8 + row * row_bytes + col / 8] >> (7 - col % 8)) & 1;
                            let expected =
                                row < h && col < w && input[(y + row) * width + x + col] != 0;
                            assert_eq!(
                                actual != 0,
                                expected,
                                "width {width}, ({row},{col}), scratch {scratch_bytes}"
                            );
                        }
                    }
                    assert_eq!(&output[..8], &[0xcd; 8]);
                    assert_eq!(&output[output.len() - 8..], &[0xcd; 8]);
                    assert_eq!(&scratch[..8], &[0xa5; 8]);
                    assert_eq!(&scratch[scratch.len() - 8..], &[0xa5; 8]);
                }
            }
        }
    }
}

#[test]
fn all_boolean_octets_match_binary_integer_model() {
    for pattern in 0..=255_u8 {
        let input: Vec<_> = (0..8)
            .rev()
            .map(|bit| u8::from(pattern & (1 << bit) != 0))
            .collect();
        let mut output = [0_u8];
        pack_block(
            &view(&input, 8, 1, 8, 1),
            Window::new(0, 0, 8, 1).unwrap(),
            [1, 8],
            &mut [0; 8],
            &mut output,
        )
        .unwrap();
        assert_eq!(output, [pattern]);
    }
}

#[test]
fn invalid_windows_and_schema_leave_staged_bytes_unchanged() {
    let dir = Directory::new();
    let admission = MemoryAdmission::try_new(4096, 2).unwrap();
    let mut staging = writer_staging::WriterStaging::new(
        dir.private_file(),
        &profile(17, 3),
        &[128],
        8,
        &admission,
    )
    .unwrap();
    for [x, y, w, h] in [
        [17, 0, 1, 1],
        [0, 3, 1, 1],
        [16, 0, 2, 1],
        [0, 2, 1, 2],
        [usize::MAX - 1, 0, 1, 1],
    ] {
        let input = vec![255; w * h];
        assert!(matches!(
            staging.copy_window(Window::new(x, y, w, h).unwrap(), &view(&input, w, h, w, 1)),
            Err(Error::InvalidArgument(_))
        ));
        assert_eq!(read_all(&mut staging, 17, 3), vec![128; 51]);
    }
    assert!(matches!(
        staging.copy_window(Window::new(0, 0, 2, 1).unwrap(), &view(&[255], 1, 1, 1, 1)),
        Err(Error::InvalidArgument(_))
    ));
    assert_eq!(read_all(&mut staging, 17, 3), vec![128; 51]);
    let mut output = [0xcd; 4];
    assert!(matches!(
        pack_block(
            &mut staging,
            Window::new(0, 0, 17, 1).unwrap(),
            [1, 16],
            &mut [0; 8],
            &mut output
        ),
        Err(Error::InvalidArgument(_))
    ));
    assert_eq!(output, [0xcd; 4]);
    for scratch in [0, 7] {
        assert!(matches!(
            pack_block(
                &mut staging,
                Window::new(0, 0, 17, 1).unwrap(),
                [1, 17],
                &mut vec![0; scratch],
                &mut output[..3]
            ),
            Err(Error::Buffer(_))
        ));
        assert_eq!(output, [0xcd; 4]);
    }
    assert!(matches!(
        pack_block(
            &mut staging,
            Window::new(0, 0, 17, 1).unwrap(),
            [1, 17],
            &mut [0; 8],
            &mut output
        ),
        Err(Error::Buffer(_))
    ));
    assert_eq!(output, [0xcd; 4]);
}

#[test]
fn real_truncation_is_reported_and_releases_private_storage() {
    let dir = Directory::new();
    let file = dir.private_file();
    let fault = file.try_clone().unwrap();
    let admission = MemoryAdmission::try_new(4096, 2).unwrap();
    let mut staging =
        writer_staging::WriterStaging::new(file, &profile(33, 3), &[0], 8, &admission).unwrap();
    fault.set_len(0).unwrap();
    let mut output = [0; 15];
    assert!(matches!(
        pack_block(
            &mut staging,
            Window::new(0, 0, 33, 3).unwrap(),
            [3, 33],
            &mut [0; 8],
            &mut output
        ),
        Err(Error::Io(_))
    ));
    drop(staging);
    drop(fault);
    assert_eq!(admission.info().unwrap().current_bytes, 0);
}

#[test]
fn partial_window_io_failure_keeps_incomplete_image_unreadable() {
    if std::env::var_os("CUGEO_MASK_WINDOW_FILE_LIMIT_CHILD").is_none() {
        let result = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "tiff::writer_masks::tests::partial_window_io_failure_keeps_incomplete_image_unreadable", "--nocapture"])
            .env("CUGEO_MASK_WINDOW_FILE_LIMIT_CHILD","1").output().unwrap();
        assert!(
            result.status.success(),
            "{}\n{}",
            String::from_utf8_lossy(&result.stdout),
            String::from_utf8_lossy(&result.stderr)
        );
        return;
    }
    #[repr(C)]
    struct Rlimit {
        current: u64,
        maximum: u64,
    }
    extern "C" {
        fn setrlimit(resource: i32, limit: *const Rlimit) -> i32;
        fn signal(signal: i32, handler: usize) -> usize;
    }
    let dir = Directory::new();
    let admission = MemoryAdmission::try_new(4096, 2).unwrap();
    let file = dir.private_file();
    let observer = file.try_clone().unwrap();
    let mut staging =
        writer_staging::WriterStaging::new(file, &profile(32, 4), &[0], 8, &admission).unwrap();
    // Linux limits apply only in this child after initialization. A window
    // crosses the kernel's file-size limit after some successful writes.
    unsafe {
        assert_ne!(signal(25, 1), usize::MAX);
        assert_eq!(
            setrlimit(
                1,
                &Rlimit {
                    current: 48,
                    maximum: 48
                }
            ),
            0
        );
    }
    let input = [255; 32];
    assert!(matches!(
        staging.copy_window(
            Window::new(8, 1, 16, 2).unwrap(),
            &view(&input, 16, 2, 16, 1)
        ),
        Err(Error::Io(_))
    ));
    let mut actual = [0; 128];
    observer.read_exact_at(&mut actual, 0).unwrap();
    let mut model = [0; 128];
    model[40..48].fill(255);
    assert_eq!(actual, model);
    let mut row = [0xcd; 32];
    assert!(matches!(
        staging.copy_sampled_row(0, 0, 1, 32, &mut row),
        Err(Error::Io(_))
    ));
    assert_eq!(row, [0xcd; 32]);
    assert!(matches!(
        staging.copy_window(Window::new(0, 0, 1, 1).unwrap(), &view(&[1], 1, 1, 1, 1)),
        Err(Error::Io(_))
    ));
    observer.read_exact_at(&mut actual, 0).unwrap();
    assert_eq!(actual, model);
    drop(observer);
    drop(staging);
    assert_eq!(admission.info().unwrap().current_bytes, 0);
}

#[test]
fn mask_storage_uses_real_buffer_admission_and_disk_extent() {
    // dataset-writer-contract.md accounts resident capacity separately from
    // full raster disk staging and releases it on abort/drop.
    let dir = Directory::new();
    let bytes = 24 + std::mem::size_of::<writer_staging::WriterStaging>();
    let below = MemoryAdmission::try_new(bytes - 1, 1).unwrap();
    assert!(matches!(
        writer_staging::WriterStaging::new(dir.private_file(), &profile(37, 19), &[0], 24, &below),
        Err(Error::ResourceLimit(_))
    ));
    assert_eq!(below.info().unwrap().current_bytes, 0);
    let exact = MemoryAdmission::try_new(bytes, 1).unwrap();
    let mut staging =
        writer_staging::WriterStaging::new(dir.private_file(), &profile(37, 19), &[0], 24, &exact)
            .unwrap();
    let input = [128; 91];
    staging
        .copy_window(
            Window::new(5, 3, 13, 7).unwrap(),
            &view(&input, 13, 7, 13, 1),
        )
        .unwrap();
    let mut model = vec![0; 37 * 19];
    for y in 3..10 {
        for x in 5..18 {
            model[y * 37 + x] = 128;
        }
    }
    assert_eq!(read_all(&mut staging, 37, 19), model);
    assert_eq!(exact.info().unwrap().current_bytes, bytes);
    assert_eq!(staging.disk_usage().unwrap().logical_bytes, 37 * 19);
    drop(staging);
    assert_eq!(exact.info().unwrap().current_bytes, 0);
}

#[test]
fn bounded_windows_preserve_every_native_sample_bit_across_interleaved_and_planar_strides() {
    let dir = Directory::new();
    let (width, height, bands) = (19, 7, 3);
    let (w, h) = (13, 3);
    for dtype in [
        NativeSampleType::U8,
        NativeSampleType::U16,
        NativeSampleType::I16,
        NativeSampleType::I32,
        NativeSampleType::F32,
        NativeSampleType::F64,
    ] {
        let element = dtype.size();
        for planar in [false, true] {
            let pixel = if planar {
                2 * element
            } else {
                bands * element * 2
            };
            let row = w * pixel + 8 * element;
            let band = if planar {
                row * h + 16 * element
            } else {
                element
            };
            let mut backing = vec![0xcccc_cccc_cccc_cccc_u64; (h * row + bands * band).div_ceil(8)];
            let raw = unsafe {
                std::slice::from_raw_parts_mut(backing.as_mut_ptr().cast::<u8>(), backing.len() * 8)
            };
            let mut expected = vec![0; width * height * bands * element];
            for y in 0..h {
                for x in 0..w {
                    for c in 0..bands {
                        let bytes: Vec<_> = (0..element)
                            .map(|b| (y * 13 + x * 7 + c * 53 + b * 29) as u8)
                            .collect();
                        let offset = y * row + x * pixel + c * band;
                        raw[offset..offset + element].copy_from_slice(&bytes);
                        let target = (((y + 1) * width + x + 2) * bands + c) * element;
                        expected[target..target + element].copy_from_slice(&bytes);
                    }
                }
            }
            let original = raw.to_vec();
            let p = RasterWriteProfile::new(
                RasterWriteDriver::GeoTiff,
                width,
                height,
                dtype,
                vec![WriteBandMetadata::new(ColorInterpretation::Gray); bands],
            )
            .unwrap();
            for capacity in [8, 24] {
                let admission = MemoryAdmission::try_new(4096, 2).unwrap();
                let mut staging = writer_staging::WriterStaging::new(
                    dir.private_file(),
                    &p,
                    &vec![0; element],
                    capacity,
                    &admission,
                )
                .unwrap();
                let source = unsafe {
                    NativeRaster::from_raw(
                        raw.as_ptr(),
                        raw.len(),
                        w,
                        h,
                        bands,
                        row,
                        pixel,
                        band,
                        dtype,
                    )
                }
                .unwrap();
                staging
                    .copy_window(Window::new(2, 1, w, h).unwrap(), &source)
                    .unwrap();
                let mut actual = vec![0xcd; expected.len() + 16];
                for y in 0..height {
                    let count = width * bands * element;
                    staging
                        .copy_sampled_row(
                            y,
                            0,
                            1,
                            width,
                            &mut actual[8 + y * count..8 + (y + 1) * count],
                        )
                        .unwrap();
                }
                assert_eq!(&actual[8..8 + expected.len()], expected);
                assert_eq!(&actual[..8], &[0xcd; 8]);
                assert_eq!(&actual[8 + expected.len()..], &[0xcd; 8]);
                assert_eq!(raw, original);
            }
        }
    }
}

#[test]
fn mask_directory_rejects_inconsistent_payload_tables_and_unsupported_profiles() {
    let p = profile(17, 3).with_block_layout(TiffWriteBlockLayout::Strips { rows_per_strip: 2 });
    for (offsets, counts) in [
        (vec![], vec![]),
        (vec![8, 14], vec![6]),
        (vec![8, 14], vec![6, 6]),
    ] {
        assert!(matches!(
            mask_ifd(&p, TiffWriteVariant::Classic, 32, &offsets, &counts),
            Err(Error::InvalidArgument(_))
        ));
    }
    assert!(matches!(
        mask_ifd(&p, TiffWriteVariant::Auto, 32, &[8, 14], &[6, 3]),
        Err(Error::InvalidArgument(_))
    ));
    assert!(matches!(
        mask_ifd(
            &p,
            TiffWriteVariant::Classic,
            32,
            &[u32::MAX as u64, 14],
            &[6, 3]
        ),
        Err(Error::Unsupported(_))
    ));
    assert!(matches!(
        mask_ifd(&p, TiffWriteVariant::Big, 32, &[u64::MAX, 14], &[6, 3]),
        Err(Error::ResourceLimit(_))
    ));
    for driver in [RasterWriteDriver::Cog, RasterWriteDriver::Jp2] {
        let mut unsupported = p.clone();
        unsupported.driver = driver;
        assert!(matches!(
            mask_ifd(
                &unsupported,
                TiffWriteVariant::Classic,
                32,
                &[8, 14],
                &[6, 3]
            ),
            Err(Error::Unsupported(_))
        ));
    }
}

#[test]
fn helper_ifds_reopen_with_independent_gdal_and_rasterio_pixels_metadata_and_validity() {
    let dir = Directory::new();
    let (width, height) = (37, 19);
    for tiled in [false, true] {
        for variant in [TiffWriteVariant::Classic, TiffWriteVariant::Big] {
            for mask_case in 0..=3 {
                let explicit = mask_case != 0;
                let p = RasterWriteProfile::new(
                    RasterWriteDriver::GeoTiff,
                    width,
                    height,
                    NativeSampleType::U8,
                    vec![
                        WriteBandMetadata::new(ColorInterpretation::Gray)
                            .with_scale(0.25)
                            .unwrap()
                            .with_offset(-3.)
                            .unwrap(),
                        WriteBandMetadata::new(ColorInterpretation::Alpha).with_extra_sample(2),
                    ],
                )
                .unwrap()
                .with_georeference(
                    [100., 2., 0., 200., 0., -2.],
                    Crs::from_epsg(4326).unwrap(),
                    PixelInterpretation::Area,
                )
                .unwrap()
                .with_nodata(0.)
                .unwrap()
                .with_block_layout(if tiled {
                    TiffWriteBlockLayout::Tiles {
                        width: 16,
                        height: 16,
                    }
                } else {
                    TiffWriteBlockLayout::Strips { rows_per_strip: 4 }
                });
                let pixels: Vec<_> = (0..height)
                    .flat_map(|y| {
                        (0..width).flat_map(move |x| {
                            [(x * 3 + y * 7) as u8, [0, 1, 128, 255][(x + y) % 4]]
                        })
                    })
                    .collect();
                let source = unsafe {
                    NativeRaster::from_raw(
                        pixels.as_ptr(),
                        pixels.len(),
                        width,
                        height,
                        2,
                        width * 2,
                        2,
                        1,
                        NativeSampleType::U8,
                    )
                }
                .unwrap();
                let plan = RasterWritePlan::new(p.clone(), &source).unwrap();
                let blocks = block_grid(&p).unwrap();
                let name = format!(
                    "{}-{}-{}.tif",
                    u8::from(tiled),
                    if variant == TiffWriteVariant::Big {
                        "big"
                    } else {
                        "classic"
                    },
                    mask_case
                );
                let mut file = File::create(dir.0.join(name)).unwrap();
                write_tiff_header(&mut file, variant).unwrap();
                let mut pixel_offsets = Vec::new();
                let mut pixel_counts = Vec::new();
                for by in 0..blocks.down {
                    for bx in 0..blocks.across {
                        let packed = gather_block(&source, &p, blocks, bx, by).unwrap();
                        pixel_offsets.push(file.stream_position().unwrap());
                        pixel_counts.push(packed.bytes.len() as u64);
                        file.write_all(&packed.bytes).unwrap();
                    }
                }
                let mut mask_offsets = Vec::new();
                let mut mask_counts = Vec::new();
                if explicit {
                    let admission = MemoryAdmission::try_new(4096, 2).unwrap();
                    let mut mask = writer_staging::WriterStaging::new(
                        dir.private_file(),
                        &profile(width, height),
                        &[0],
                        8,
                        &admission,
                    )
                    .unwrap();
                    for [x, y, w, h] in [[3, 2, 31, 13], [8, 7, 15, 12]] {
                        let input: Vec<_> = (0..w * h).map(|i| [0, 1, 128, 255][i % 4]).collect();
                        mask.copy_window(
                            Window::new(x, y, w, h).unwrap(),
                            &view(&input, w, h, w, 1),
                        )
                        .unwrap();
                    }
                    if mask_case >= 2 {
                        let input: Vec<_> = (0..width * height)
                            .map(|i| {
                                let valid = (i * 3 + i / width) % 4;
                                if mask_case == 3 {
                                    u8::from(valid != 0)
                                } else {
                                    [0, 1, 128, 255][valid]
                                }
                            })
                            .collect();
                        mask.copy_full(&view(&input, width, height, width, 1))
                            .unwrap();
                    }
                    for by in 0..blocks.down {
                        for bx in 0..blocks.across {
                            let x = bx * blocks.width;
                            let y = by * blocks.height;
                            let w = blocks.width.min(width - x);
                            let h = blocks.height.min(height - y);
                            let stored_height = if tiled { blocks.height } else { h };
                            let mut packed = vec![0; blocks.width.div_ceil(8) * stored_height];
                            pack_block(
                                &mut mask,
                                Window::new(x, y, w, h).unwrap(),
                                [stored_height, blocks.width],
                                &mut [0; 24],
                                &mut packed,
                            )
                            .unwrap();
                            mask_offsets.push(file.stream_position().unwrap());
                            mask_counts.push(packed.len() as u64);
                            file.write_all(&packed).unwrap();
                        }
                    }
                    drop(mask);
                    assert_eq!(admission.info().unwrap().current_bytes, 0);
                }
                align_file(&mut file, 8).unwrap();
                let pixel_ifd_offset = file.stream_position().unwrap();
                let pixel_ifd = serialize_ifd(
                    variant,
                    pixel_ifd_offset,
                    plan.tags(variant, &pixel_offsets, &pixel_counts).unwrap(),
                    0,
                )
                .unwrap();
                let mask_ifd_offset = align_up(
                    pixel_ifd_offset as usize + pixel_ifd.len(),
                    8,
                    "test IFD extent",
                )
                .unwrap() as u64;
                let pixel_ifd = serialize_ifd(
                    variant,
                    pixel_ifd_offset,
                    plan.tags(variant, &pixel_offsets, &pixel_counts).unwrap(),
                    if explicit { mask_ifd_offset } else { 0 },
                )
                .unwrap();
                file.write_all(&pixel_ifd).unwrap();
                if explicit {
                    align_file(&mut file, 8).unwrap();
                    file.write_all(
                        &mask_ifd(&p, variant, mask_ifd_offset, &mask_offsets, &mask_counts)
                            .unwrap(),
                    )
                    .unwrap();
                }
                patch_first_ifd(&mut file, variant, pixel_ifd_offset).unwrap();
                drop(file);
                check_native_association(
                    &dir.0.join(format!(
                        "{}-{}-{}.tif",
                        u8::from(tiled),
                        if variant == TiffWriteVariant::Big {
                            "big"
                        } else {
                            "classic"
                        },
                        mask_case
                    )),
                    explicit,
                    &p,
                );
            }
        }
    }
    for (engine, variable) in [
        ("gdal", "PYTHON"),
        ("rasterio", "CUGEO_RASTER_RASTERIO_PYTHON"),
        ("native", "CUGEO_RASTER_NATIVE_PYTHON"),
    ] {
        let python = std::env::var_os(variable).unwrap_or_else(|| "python3".into());
        let result = std::process::Command::new("uv")
            .args(["run", "--no-project", "--python"])
            .arg(python)
            .args(["python"])
            .arg(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/writer_masks/reopen.py"))
            .arg(engine)
            .arg(&dir.0)
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{engine}: {}\n{}",
            String::from_utf8_lossy(&result.stdout),
            String::from_utf8_lossy(&result.stderr)
        );
    }
}

fn check_native_association(path: &Path, explicit: bool, profile: &RasterWriteProfile) {
    use crate::io::{Dataset, MaskSourceKind};
    let dataset = Dataset::open(path).unwrap();
    let sources = dataset.mask_sources(0).unwrap();
    assert_eq!(sources.len(), profile.bands.len());
    for source in sources {
        assert_eq!(source.flags, if explicit { 2 } else { 8 });
        assert_eq!(
            source.kind,
            if explicit {
                MaskSourceKind::Internal
            } else {
                MaskSourceKind::Nodata
            }
        );
        let storage = dataset.image_info(source.storage_image).unwrap();
        assert_eq!(storage.width(), profile.width);
        assert_eq!(storage.height(), profile.height);
        if explicit {
            assert_eq!(storage.bits_per_sample(), &[1]);
            assert_eq!(storage.new_subfile_type(), 4);
            assert_eq!(storage.raw_photometric(), 4);
            assert_eq!(storage.bands(), 1);
            assert_eq!(storage.raw_compression(), 1);
        }
    }
    let georeference = dataset.georeference();
    assert_eq!(georeference.transform(), profile.transform);
    assert_eq!(georeference.nodata(), profile.nodata);
    assert_eq!(georeference.crs().and_then(Crs::epsg), Some(4326));
}

#[test]
fn public_host_mask_full_backing_and_record_limits_refuse_before_storage_then_recover() {
    // dataset-writer-contract.md: complete retained backings and live records
    // are admitted before mutation; capacity refusals preserve an open writer.
    let dir = Directory::new();
    let path = dir.0.join("public-budget.tif");
    let admission = MemoryAdmission::try_new(1 << 20, 128).unwrap();
    let mut session =
        crate::RasterWriteSession::create(profile(37, 19), path.clone(), admission.clone(), 8)
            .unwrap();
    let mut backing = vec![93u8; 32768];
    for (i, value) in backing[..37 * 19].iter_mut().enumerate() {
        *value = [0, 1, 128, 255][i % 4];
    }
    let before = backing.clone();
    let source = view(&backing[..37 * 19], 37, 19, 37, 1);
    assert!(matches!(
        session.write_mask(&source, source.extent_bytes() - 1, None),
        Err(Error::Buffer(_))
    ));
    assert!(session.is_open());
    assert_eq!(session.budget().unwrap().mask_disk_bytes, 0);
    assert_eq!(backing, before);
    let base = admission.info().unwrap();
    let hold_bytes = match admission
        .try_admit(
            base.capacity_bytes - base.current_bytes - backing.len() + 1,
            1,
        )
        .unwrap()
    {
        crate::MemoryAdmissionResult::Acquired(lease) => lease,
        crate::MemoryAdmissionResult::WouldBlock => panic!("one-byte-below backing reservation"),
    };
    assert!(matches!(
        session.write_mask(&source, backing.len(), None),
        Err(Error::ResourceLimit(_))
    ));
    assert!(session.is_open());
    assert_eq!(session.budget().unwrap().mask_disk_bytes, 0);
    assert_eq!(backing, before);
    drop(hold_bytes);
    let hold_workspace = match admission
        .try_admit(base.capacity_bytes - base.current_bytes - backing.len(), 1)
        .unwrap()
    {
        crate::MemoryAdmissionResult::Acquired(lease) => lease,
        crate::MemoryAdmissionResult::WouldBlock => panic!("complete backing alone must fit"),
    };
    assert!(matches!(
        session.write_mask(&source, backing.len(), None),
        Err(Error::ResourceLimit(_))
    ));
    assert!(session.is_open());
    assert_eq!(session.budget().unwrap().mask_disk_bytes, 0);
    assert_eq!(
        session.budget().unwrap().borrowed_host_backing_peak_bytes,
        backing.len()
    );
    assert_eq!(backing, before);
    drop(hold_workspace);
    let mut holds = Vec::new();
    while let crate::MemoryAdmissionResult::Acquired(lease) = admission.try_admit(1, 1).unwrap() {
        holds.push(lease);
    }
    assert!(matches!(
        session.write_mask(&source, backing.len(), None),
        Err(Error::ResourceLimit(_))
    ));
    assert!(session.is_open());
    assert_eq!(session.budget().unwrap().mask_disk_bytes, 0);
    assert_eq!(backing, before);
    drop(holds);
    session.write_mask(&source, backing.len(), None).unwrap();
    assert!(session.budget().unwrap().mask_disk_bytes > 0);
    assert_eq!(
        session.budget().unwrap().borrowed_host_backing_peak_bytes,
        backing.len()
    );
    assert_eq!(backing, before);
    session.abort();
    assert!(!path.exists());
    drop(session);
    assert_eq!(admission.info().unwrap().current_bytes, 0);
    assert_eq!(admission.info().unwrap().live_leases, 0);
}

#[test]
fn public_native_per_band_masks_are_capability_refusals_without_storage() {
    let dir = Directory::new();
    let path = dir.0.join("per-band.tif");
    let admission = MemoryAdmission::try_new(1 << 20, 128).unwrap();
    let mut session =
        crate::RasterWriteSession::create(profile(37, 19), path.clone(), admission.clone(), 8)
            .unwrap();
    let bytes = [0u8; 37 * 19 * 2];
    let source = unsafe {
        NativeRaster::from_raw(
            bytes.as_ptr(),
            bytes.len(),
            37,
            19,
            2,
            37,
            1,
            37 * 19,
            NativeSampleType::U8,
        )
    }
    .unwrap();
    // dataset-mask-contract.md: per-band explicit mask writing is Unsupported2.
    assert!(matches!(
        session.write_mask(&source, bytes.len(), None),
        Err(Error::Unsupported(_))
    ));
    assert!(session.is_open());
    assert_eq!(session.budget().unwrap().mask_disk_bytes, 0);
    session
        .write_mask(&view(&bytes[..37 * 19], 37, 19, 37, 1), bytes.len(), None)
        .unwrap();
    session.abort();
    drop(session);
    assert!(!path.exists());
    assert_eq!(admission.info().unwrap().current_bytes, 0);
}

#[test]
fn public_mask_close_with_small_buffers_preserves_odd_window_bits() {
    for buffer in [8, 17, 4096] {
        let dir = Directory::new();
        let target = dir.0.join("small-buffer.tif");
        let p = profile(137, 31);
        let admission = MemoryAdmission::try_new(1 << 20, 128).unwrap();
        let mut session =
            crate::RasterWriteSession::create(p, target.clone(), admission.clone(), buffer)
                .unwrap();
        let source: Vec<u8> = (0..129 * 27).map(|i| [0, 1, 128, 255][i % 4]).collect();
        session
            .write_mask(
                &view(&source, 129, 27, 129, 1),
                source.len(),
                Some([3., 2., 129., 27.]),
            )
            .unwrap();
        session.close().unwrap();
        drop(session);
        assert_eq!(admission.info().unwrap().current_bytes, 0);
        let dataset = crate::io::Dataset::open(&target).unwrap();
        let mut actual = vec![93u8; 137 * 31 * 2];
        let mut output = unsafe {
            crate::NativeRasterMut::from_raw(
                actual.as_mut_ptr(),
                actual.len(),
                137,
                31,
                1,
                274,
                2,
                1,
                NativeSampleType::U8,
            )
        }
        .unwrap();
        dataset
            .read_masks_into(
                0,
                crate::ReadGeometryRequest {
                    window: [0., 0., 137., 31.],
                    image: crate::RasterExtent::new(137, 31).unwrap(),
                    output_shape: None,
                    boundless: false,
                    fill_value: None,
                },
                crate::Interpolation::Nearest,
                None,
                true,
                &mut output,
                1 << 20,
            )
            .unwrap();
        for y in 0..31 {
            for x in 0..137 {
                let expected = if (3..132).contains(&x)
                    && (2..29).contains(&y)
                    && source[(y - 2) * 129 + x - 3] != 0
                {
                    255
                } else {
                    0
                };
                assert_eq!(
                    actual[(y * 137 + x) * 2],
                    expected,
                    "buffer={buffer} ({x},{y})"
                );
                assert_eq!(actual[(y * 137 + x) * 2 + 1], 93);
            }
        }
    }
}
