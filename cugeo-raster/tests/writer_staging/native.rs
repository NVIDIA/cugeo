// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::WriterStaging;
use crate::{
    io::Window, ColorInterpretation, Error, MemoryAdmission, MemoryAdmissionResult, NativeRaster,
    NativeSampleType, RasterWriteDriver, RasterWriteProfile, WriteBandMetadata,
};
use std::fs::{File, OpenOptions};
use std::os::fd::AsRawFd;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_FILE: AtomicU64 = AtomicU64::new(0);

fn private_file(read: bool, write: bool) -> File {
    let path = TestFilePath::new();
    let file = OpenOptions::new()
        .read(read)
        .write(true)
        .create_new(true)
        .open(&path.0)
        .unwrap();
    let file = if write {
        file
    } else {
        File::open(&path.0).unwrap()
    };
    std::fs::remove_file(&path.0).unwrap();
    file
}

struct TestFilePath(std::path::PathBuf);

impl TestFilePath {
    fn new() -> Self {
        Self(std::env::temp_dir().join(format!(
            "writer-staging-{}-{}",
            std::process::id(),
            NEXT_FILE.fetch_add(1, Ordering::Relaxed)
        )))
    }
}

impl Drop for TestFilePath {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn profile(
    width: usize,
    height: usize,
    bands: usize,
    dtype: NativeSampleType,
) -> RasterWriteProfile {
    RasterWriteProfile::new(
        RasterWriteDriver::GeoTiff,
        width,
        height,
        dtype,
        (0..bands)
            .map(|_| WriteBandMetadata::new(ColorInterpretation::Gray))
            .collect(),
    )
    .unwrap()
}

fn bytes<'a>(view: &'a NativeRaster<'_>) -> &'a [u8] {
    // SAFETY: the returned staging view retains its aligned initialized buffer.
    unsafe { std::slice::from_raw_parts(view.as_ptr(), view.extent_bytes()) }
}

fn sample(dtype: NativeSampleType, band: usize, row: usize, column: usize) -> Vec<u8> {
    let value = (band * 53 + row * 17 + column * 3) as i32;
    match dtype {
        NativeSampleType::U8 => vec![value as u8],
        NativeSampleType::U16 => (value as u16).wrapping_mul(251).to_ne_bytes().to_vec(),
        NativeSampleType::I16 => (value as i16 - 250).to_ne_bytes().to_vec(),
        NativeSampleType::I32 => (value * 12345 - 800000).to_ne_bytes().to_vec(),
        NativeSampleType::F32 => {
            let bits = match value % 3 {
                0 => 0x8000_0000,
                1 => 0x7fc0_1234,
                _ => (value as f32 / 8.0).to_bits(),
            };
            bits.to_ne_bytes().to_vec()
        }
        NativeSampleType::F64 => {
            let bits = match value % 3 {
                0 => 0x8000_0000_0000_0000,
                1 => 0x7ff8_0000_0000_1234,
                _ => (value as f64 / 8.0).to_bits(),
            };
            bits.to_ne_bytes().to_vec()
        }
    }
}

#[test]
fn full_images_and_edge_blocks_preserve_exact_native_samples_after_input_release() {
    let width = 7;
    let height = 5;
    let bands = 3;
    for dtype in [
        NativeSampleType::U8,
        NativeSampleType::U16,
        NativeSampleType::I16,
        NativeSampleType::I32,
        NativeSampleType::F32,
        NativeSampleType::F64,
    ] {
        let element = dtype.size();
        let specs = [
            (width * bands, bands, 1),
            (width * bands, 1, width),
            (width, 1, width * height),
            (width * bands * 4 + 10, bands * 2, 1),
        ];
        for (row_step, pixel_step, band_step) in specs {
            let admission = MemoryAdmission::try_new(4096, 2).unwrap();
            let mut staging = WriterStaging::new(
                private_file(true, true),
                &profile(width, height, bands, dtype),
                &vec![0; element],
                1024,
                &admission,
            )
            .unwrap();
            let origin = 3 * element;
            let extent =
                ((height - 1) * row_step + (width - 1) * pixel_step + (bands - 1) * band_step + 1)
                    * element;
            let mut input = vec![0_u64; (origin + extent).div_ceil(8)];
            let raw = unsafe {
                std::slice::from_raw_parts_mut(input.as_mut_ptr().cast::<u8>(), input.len() * 8)
            };
            raw.fill(0xa5);
            for band in 0..bands {
                for row in 0..height {
                    for column in 0..width {
                        let offset = origin
                            + (band * band_step + row * row_step + column * pixel_step) * element;
                        raw[offset..offset + element]
                            .copy_from_slice(&sample(dtype, band, row, column));
                    }
                }
            }
            let input_snapshot = raw.to_vec();
            let source = unsafe {
                NativeRaster::from_raw(
                    raw.as_ptr().add(origin),
                    extent,
                    width,
                    height,
                    bands,
                    row_step * element,
                    pixel_step * element,
                    band_step * element,
                    dtype,
                )
            }
            .unwrap();
            staging.copy_full(&source).unwrap();
            assert_eq!(raw, input_snapshot);
            input.fill(u64::MAX);
            drop(input);
            for window in [
                Window::new(0, 0, width, height).unwrap(),
                Window::new(2, 1, 3, 2).unwrap(),
                Window::new(6, 4, 1, 1).unwrap(),
                Window::new(0, 0, 1, height).unwrap(),
            ] {
                let result = staging.read_block(window).unwrap();
                let mut expected = Vec::new();
                for row in window.y()..window.y() + window.height() {
                    for column in window.x()..window.x() + window.width() {
                        for band in 0..bands {
                            expected.extend(sample(dtype, band, row, column));
                        }
                    }
                }
                assert_eq!(
                    bytes(&result),
                    expected,
                    "{dtype:?}, strides={specs:?}, window={window:?}"
                );
            }
        }
    }
}

#[test]
fn initialization_repeats_only_the_supplied_converted_fill() {
    for (dtype, nodata, fill) in [
        (NativeSampleType::U8, 7.5, vec![8]),
        (NativeSampleType::U8, 7.6, vec![8]),
        (NativeSampleType::I16, -7.5, (-8_i16).to_ne_bytes().to_vec()),
        (NativeSampleType::I16, -7.6, (-8_i16).to_ne_bytes().to_vec()),
        (NativeSampleType::U16, 7.0, 7_u16.to_ne_bytes().to_vec()),
        (NativeSampleType::I32, -7.0, (-7_i32).to_ne_bytes().to_vec()),
        (
            NativeSampleType::F32,
            f64::NAN,
            f32::NAN.to_ne_bytes().to_vec(),
        ),
        (
            NativeSampleType::F64,
            f64::NAN,
            f64::NAN.to_ne_bytes().to_vec(),
        ),
    ] {
        let p = profile(11, 9, 3, dtype).with_nodata(nodata).unwrap();
        let admission = MemoryAdmission::try_new(4096, 1).unwrap();
        let mut staging =
            WriterStaging::new(private_file(true, true), &p, &fill, 512, &admission).unwrap();
        for row in 0..9 {
            let view = staging
                .read_block(Window::new(0, row, 11, 1).unwrap())
                .unwrap();
            assert_eq!(bytes(&view), fill.repeat(11 * 3));
        }
    }
    let admission = MemoryAdmission::try_new(4096, 1).unwrap();
    let mut zero = WriterStaging::new(
        private_file(true, true),
        &profile(5, 3, 2, NativeSampleType::U8),
        &[0],
        64,
        &admission,
    )
    .unwrap();
    assert_eq!(
        bytes(&zero.read_block(Window::new(0, 0, 5, 3).unwrap()).unwrap()),
        vec![0; 30]
    );
}

#[test]
fn resource_charge_is_constant_while_real_disk_storage_grows_and_drop_releases_both() {
    // docs/dataset-writer-contract.md requires separately accounted disk and
    // bounded resident high water, with private resources released on abort.
    let admission = MemoryAdmission::try_new(8192, 2).unwrap();
    let mut resident = None;
    for side in [32, 256, 1024] {
        let file = private_file(true, true);
        let fd = file.as_raw_fd();
        let private_target = std::fs::read_link(format!("/proc/self/fd/{fd}")).unwrap();
        let mut staging = WriterStaging::new(
            file,
            &profile(side, side, 3, NativeSampleType::U16),
            &7_u16.to_ne_bytes(),
            4096,
            &admission,
        )
        .unwrap();
        let usage = staging.disk_usage().unwrap();
        assert_eq!(usage.logical_bytes, (side * side * 6) as u64);
        let stat = std::process::Command::new("stat")
            .args(["-L", "-c", "%b %B"])
            .arg(format!("/proc/{}/fd/{fd}", std::process::id()))
            .output()
            .unwrap();
        assert!(stat.status.success());
        let units: Vec<u64> = std::str::from_utf8(&stat.stdout)
            .unwrap()
            .split_whitespace()
            .map(|n| n.parse().unwrap())
            .collect();
        assert_eq!(units.len(), 2);
        assert_eq!(usage.allocated_bytes, units[0] * units[1]);
        let charge = staging.resident_bytes();
        assert!(charge >= 4096);
        assert!(charge <= 8192);
        assert_eq!(admission.info().unwrap().current_bytes, charge);
        if let Some(previous) = resident {
            assert_eq!(charge, previous);
        }
        resident = Some(charge);
        for row in 0..side {
            for x in (0..side).step_by(32) {
                let view = staging
                    .read_block(Window::new(x, row, 32, 1).unwrap())
                    .unwrap();
                assert_eq!(bytes(&view), 7_u16.to_ne_bytes().repeat(32 * 3));
            }
        }
        eprintln!(
            "side={side} resident_charge={charge} disk_logical={} disk_allocated={}",
            usage.logical_bytes, usage.allocated_bytes
        );
        drop(staging);
        assert_eq!(admission.info().unwrap().current_bytes, 0);
        for entry in std::fs::read_dir("/proc/self/fd").unwrap() {
            let entry = entry.unwrap();
            assert_ne!(
                std::fs::read_link(entry.path()).ok().as_ref(),
                Some(&private_target)
            );
        }
    }
}

#[test]
fn invalid_shapes_extents_strides_and_budget_refusals_leave_samples_unchanged() {
    let admission = MemoryAdmission::try_new(4096, 2).unwrap();
    let p = profile(3, 2, 2, NativeSampleType::U16);
    let mut staging = WriterStaging::new(
        private_file(true, true),
        &p,
        &9_u16.to_ne_bytes(),
        64,
        &admission,
    )
    .unwrap();
    assert!(matches!(
        staging.read_block(Window::new(3, 0, 1, 1).unwrap()),
        Err(Error::InvalidArgument(_))
    ));
    assert!(matches!(
        staging.read_block(Window::new(0, 2, 1, 1).unwrap()),
        Err(Error::InvalidArgument(_))
    ));
    let data = [1_u16; 12];
    for (extent, row, pixel, band) in [
        (23, 12, 4, 2),
        (24, 12, 3, 2),
        (24, 12, 4, 0),
        (24, usize::MAX - 1, 4, 2),
    ] {
        assert!(matches!(
            unsafe {
                NativeRaster::from_raw(
                    data.as_ptr().cast(),
                    extent,
                    3,
                    2,
                    2,
                    row,
                    pixel,
                    band,
                    NativeSampleType::U16,
                )
            },
            Err(Error::Buffer(_))
        ));
    }
    let wrong_shape = unsafe {
        NativeRaster::from_raw(
            data.as_ptr().cast(),
            24,
            2,
            2,
            2,
            8,
            4,
            2,
            NativeSampleType::U16,
        )
    }
    .unwrap();
    assert!(matches!(
        staging.copy_full(&wrong_shape),
        Err(Error::InvalidArgument(_))
    ));
    assert_eq!(
        bytes(
            &staging
                .read_block(Window::new(0, 0, 3, 2).unwrap())
                .unwrap()
        ),
        9_u16.to_ne_bytes().repeat(12)
    );
    let tiny = MemoryAdmission::try_new(8, 1).unwrap();
    assert!(matches!(
        WriterStaging::new(private_file(true, true), &p, &[0, 0], 64, &tiny),
        Err(Error::ResourceLimit(_))
    ));
    assert_eq!(tiny.info().unwrap().current_bytes, 0);
    assert!(matches!(
        WriterStaging::new(private_file(true, true), &p, &[0], 64, &admission),
        Err(Error::InvalidArgument(_))
    ));
    let huge = profile(usize::MAX, 2, 1, NativeSampleType::U8);
    assert!(matches!(
        WriterStaging::new(private_file(true, true), &huge, &[0], 64, &admission),
        Err(Error::ResourceLimit(_))
    ));
    let mut small =
        WriterStaging::new(private_file(true, true), &p, &[0, 0], 8, &admission).unwrap();
    assert!(matches!(
        small.read_block(Window::new(0, 0, 3, 2).unwrap()),
        Err(Error::ResourceLimit(_))
    ));
}

#[test]
fn real_read_write_and_short_read_errors_release_private_resources() {
    let admission = MemoryAdmission::try_new(4096, 2).unwrap();
    let p = profile(5, 3, 1, NativeSampleType::U8);
    assert!(matches!(
        WriterStaging::new(private_file(true, false), &p, &[7], 64, &admission),
        Err(Error::Io(_))
    ));
    assert_eq!(admission.info().unwrap().current_bytes, 0);
    let mut unreadable =
        WriterStaging::new(private_file(false, true), &p, &[7], 64, &admission).unwrap();
    assert!(matches!(
        unreadable.read_block(Window::new(0, 0, 5, 3).unwrap()),
        Err(Error::Io(_))
    ));
    drop(unreadable);
    let file = private_file(true, true);
    let fault = file.try_clone().unwrap();
    let mut truncated = WriterStaging::new(file, &p, &[7], 64, &admission).unwrap();
    fault.set_len(14).unwrap();
    assert!(matches!(
        truncated.read_block(Window::new(0, 0, 5, 3).unwrap()),
        Err(Error::Io(_))
    ));
    assert_eq!(truncated.disk_usage().unwrap().logical_bytes, 14);
    drop(fault);
    drop(truncated);
    assert_eq!(admission.info().unwrap().current_bytes, 0);
}

#[test]
fn real_mid_copy_file_limit_failure_has_no_readable_partial_image() {
    if std::env::var_os("CUGEO_STAGING_FILE_LIMIT_CHILD").is_none() {
        let result = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "real_mid_copy_file_limit_failure_has_no_readable_partial_image",
                "--nocapture",
            ])
            .env("CUGEO_STAGING_FILE_LIMIT_CHILD", "1")
            .output()
            .unwrap();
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
    let admission = MemoryAdmission::try_new(4096, 1).unwrap();
    let file = private_file(true, true);
    let observer = file.try_clone().unwrap();
    let mut staging = WriterStaging::new(
        file,
        &profile(32, 4, 1, NativeSampleType::U8),
        &[7],
        32,
        &admission,
    )
    .unwrap();
    // Linux RLIMIT_FSIZE and SIGXFSZ apply only to this subprocess, after
    // initialization, so completed writes precede a real kernel write refusal.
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
    let source_bytes = [42_u8; 128];
    let source = unsafe {
        NativeRaster::from_raw(
            source_bytes.as_ptr(),
            128,
            32,
            4,
            1,
            32,
            1,
            1,
            NativeSampleType::U8,
        )
    }
    .unwrap();
    assert!(matches!(staging.copy_full(&source), Err(Error::Io(_))));
    assert!(matches!(
        staging.read_block(Window::new(0, 0, 32, 1).unwrap()),
        Err(Error::Io(_))
    ));
    let mut actual = [0_u8; 128];
    std::os::unix::fs::FileExt::read_exact_at(&observer, &mut actual, 0).unwrap();
    assert_eq!(&actual[..48], &[42; 48]);
    assert_eq!(&actual[48..], &[7; 80]);
    drop(observer);
    drop(staging);
    assert_eq!(admission.info().unwrap().current_bytes, 0);
}

#[test]
fn repeated_full_replacement_streams_read_only_aliases_beyond_buffer_capacity() {
    let (width, height, bands) = (257, 129, 3);
    let admission = MemoryAdmission::try_new(4096, 2).unwrap();
    let mut staging = WriterStaging::new(
        private_file(true, true),
        &profile(width, height, bands, NativeSampleType::U16),
        &0_u16.to_ne_bytes(),
        128,
        &admission,
    )
    .unwrap();
    let charge = staging.resident_bytes();
    for (pass, dtype) in [
        (37_u16, NativeSampleType::U16),
        (0x8385, NativeSampleType::I16),
    ] {
        let input: Vec<u16> = (0..width + height + bands - 2)
            .map(|n| n as u16 ^ pass)
            .collect();
        // docs/array-contract.md leaves whole-backing admission with the caller.
        let backing_lease = match admission.try_admit(input.capacity() * 2, 2).unwrap() {
            MemoryAdmissionResult::Acquired(lease) => lease,
            MemoryAdmissionResult::WouldBlock => panic!("fixture backing does not fit"),
        };
        let source = unsafe {
            NativeRaster::from_raw(
                input.as_ptr().cast(),
                input.len() * 2,
                width,
                height,
                bands,
                2,
                2,
                2,
                dtype,
            )
        }
        .unwrap();
        staging.copy_full(&source).unwrap();
        drop(input);
        drop(backing_lease);
        assert_eq!(admission.info().unwrap().current_bytes, charge);
        for row in 0..height {
            for column in (0..width).step_by(16) {
                let actual_width = 16.min(width - column);
                let block = staging
                    .read_block(Window::new(column, row, actual_width, 1).unwrap())
                    .unwrap();
                let expected: Vec<u8> = (column..column + actual_width)
                    .flat_map(|col| {
                        (0..bands)
                            .flat_map(move |band| ((row + col + band) as u16 ^ pass).to_ne_bytes())
                    })
                    .collect();
                assert_eq!(bytes(&block), expected);
            }
        }
    }
}

#[test]
fn nonempty_or_linked_storage_is_refused_without_modification() {
    let p = profile(2, 1, 1, NativeSampleType::U8);
    let admission = MemoryAdmission::try_new(4096, 1).unwrap();
    let file = private_file(true, true);
    std::os::unix::fs::FileExt::write_all_at(&file, b"keep", 0).unwrap();
    let observer = file.try_clone().unwrap();
    assert!(matches!(
        WriterStaging::new(file, &p, &[0], 64, &admission),
        Err(Error::InvalidArgument(_))
    ));
    let mut actual = [0; 4];
    std::os::unix::fs::FileExt::read_exact_at(&observer, &mut actual, 0).unwrap();
    assert_eq!(&actual, b"keep");
    let path = TestFilePath::new();
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(&path.0)
        .unwrap();
    assert!(matches!(
        WriterStaging::new(file, &p, &[0], 64, &admission),
        Err(Error::InvalidArgument(_))
    ));
    assert_eq!(std::fs::metadata(&path.0).unwrap().len(), 0);
    assert_eq!(admission.info().unwrap().current_bytes, 0);
}

#[test]
fn admission_fits_the_independent_buffer_and_record_boundary() {
    // docs/dataset-writer-contract.md requires the buffer's full capacity to
    // participate in resident admission, independently of the returned ledger.
    let buffer_bytes = 4096;
    let capacity = buffer_bytes + std::mem::size_of::<WriterStaging>();
    let p = profile(3, 2, 1, NativeSampleType::U8);
    let below = MemoryAdmission::try_new(capacity - 1, 1).unwrap();
    assert!(matches!(
        WriterStaging::new(private_file(true, true), &p, &[7], buffer_bytes, &below),
        Err(Error::ResourceLimit(_))
    ));
    assert_eq!(below.info().unwrap().current_bytes, 0);
    let exact = MemoryAdmission::try_new(capacity, 1).unwrap();
    let mut staging =
        WriterStaging::new(private_file(true, true), &p, &[7], buffer_bytes, &exact).unwrap();
    assert_eq!(staging.resident_bytes(), capacity);
    assert_eq!(
        bytes(
            &staging
                .read_block(Window::new(0, 0, 3, 2).unwrap())
                .unwrap()
        ),
        &[7; 6]
    );
    drop(staging);
    assert_eq!(exact.info().unwrap().current_bytes, 0);
}

#[test]
fn append_file_is_refused_before_initialization_changes_storage() {
    let path = TestFilePath::new();
    let file = OpenOptions::new()
        .read(true)
        .append(true)
        .create_new(true)
        .open(&path.0)
        .unwrap();
    std::fs::remove_file(&path.0).unwrap();
    let observer = file.try_clone().unwrap();
    let admission = MemoryAdmission::try_new(4096, 1).unwrap();
    let result = WriterStaging::new(
        file,
        &profile(4, 2, 1, NativeSampleType::U8),
        &[7],
        64,
        &admission,
    );
    if let Ok(mut staging) = result {
        let input = [42_u8; 8];
        let source = unsafe {
            NativeRaster::from_raw(input.as_ptr(), 8, 4, 2, 1, 4, 1, 1, NativeSampleType::U8)
        }
        .unwrap();
        staging.copy_full(&source).unwrap();
        let disk = staging.disk_usage().unwrap();
        let block = staging
            .read_block(Window::new(0, 0, 4, 2).unwrap())
            .unwrap();
        panic!(
            "append file accepted: returned {:?}, disk length {}",
            bytes(&block),
            disk.logical_bytes
        );
    }
    assert!(matches!(result, Err(Error::InvalidArgument(_))));
    assert_eq!(observer.metadata().unwrap().len(), 0);
    assert_eq!(admission.info().unwrap().current_bytes, 0);
}

#[test]
fn linked_test_file_is_removed_during_unwinding() {
    let path = TestFilePath::new().0.clone();
    let result = std::panic::catch_unwind(|| {
        let guard = TestFilePath(path.clone());
        File::create(&guard.0).unwrap();
        panic!("exercise test-file cleanup");
    });
    assert!(result.is_err());
    assert!(!path.exists());
}

#[test]
fn sampled_disk_rows_preserve_bits_and_canaries_across_dense_and_sparse_steps() {
    let (width, height, bands) = (257_usize, 3_usize, 3_usize);
    for dtype in [
        NativeSampleType::U8,
        NativeSampleType::U16,
        NativeSampleType::I16,
        NativeSampleType::I32,
        NativeSampleType::F32,
        NativeSampleType::F64,
    ] {
        let element = dtype.size();
        let data: Vec<u8> = (0..height)
            .flat_map(|row| {
                (0..width).flat_map(move |col| {
                    (0..bands).flat_map(move |band| sample(dtype, band, row, col))
                })
            })
            .collect();
        let mut aligned = vec![0_u64; data.len().div_ceil(8)];
        let raw = unsafe {
            std::slice::from_raw_parts_mut(aligned.as_mut_ptr().cast::<u8>(), aligned.len() * 8)
        };
        raw[..data.len()].copy_from_slice(&data);
        let source = unsafe {
            NativeRaster::from_raw(
                raw.as_ptr(),
                data.len(),
                width,
                height,
                bands,
                width * bands * element,
                bands * element,
                element,
                dtype,
            )
        }
        .unwrap();
        for capacity in [8, 64, 512] {
            let admission = MemoryAdmission::try_new(4096, 1).unwrap();
            let mut staging = WriterStaging::new(
                private_file(true, true),
                &profile(width, height, bands, dtype),
                &vec![0; element],
                capacity,
                &admission,
            )
            .unwrap();
            staging.copy_full(&source).unwrap();
            let charge = staging.resident_bytes();
            for step in [1, 2, 5, 32, 256] {
                let pixels = 1 + (width - 1) / step;
                let bytes = pixels * bands * element;
                let mut output = vec![0xcc; bytes + 16];
                staging
                    .copy_sampled_row(2, 0, step, pixels, &mut output[8..8 + bytes])
                    .unwrap();
                let expected: Vec<u8> = (0..width)
                    .step_by(step)
                    .flat_map(|col| (0..bands).flat_map(move |band| sample(dtype, band, 2, col)))
                    .collect();
                assert_eq!(&output[8..8 + bytes], expected);
                assert_eq!(&output[..8], &[0xcc; 8]);
                assert_eq!(&output[8 + bytes..], &[0xcc; 8]);
                assert_eq!(staging.resident_bytes(), charge);
            }
            let mut one = vec![0; bands * element];
            staging
                .copy_sampled_row(0, width - 1, usize::MAX, 1, &mut one)
                .unwrap();
            assert_eq!(
                one,
                (0..bands)
                    .flat_map(|band| sample(dtype, band, 0, width - 1))
                    .collect::<Vec<_>>()
            );
            let mut output = vec![0xcc; bands * element * 2];
            for (y, x, step, pixels) in [
                (height, 0, 1, 2),
                (0, width, 1, 2),
                (0, 0, 0, 2),
                (0, 0, 1, 0),
                (0, 1, usize::MAX, 2),
                (0, width - 1, 2, 2),
            ] {
                assert!(matches!(
                    staging.copy_sampled_row(y, x, step, pixels, &mut output),
                    Err(Error::InvalidArgument(_))
                ));
                assert_eq!(output, vec![0xcc; output.len()]);
            }
            assert!(matches!(
                staging.copy_sampled_row(0, 0, 1, 1, &mut output),
                Err(Error::Buffer(_))
            ));
            assert_eq!(output, vec![0xcc; output.len()]);
        }
    }
}

#[test]
fn sampled_disk_rows_propagate_real_truncation_for_both_io_strategies() {
    for capacity in [8, 64] {
        let file = private_file(true, true);
        let fault = file.try_clone().unwrap();
        let admission = MemoryAdmission::try_new(4096, 1).unwrap();
        let mut staging = WriterStaging::new(
            file,
            &profile(64, 1, 1, NativeSampleType::U8),
            &[7],
            capacity,
            &admission,
        )
        .unwrap();
        fault.set_len(31).unwrap();
        for step in [1, 2, 32] {
            let pixels = 1 + 63 / step;
            let mut output = vec![0xcc; pixels];
            assert!(matches!(
                staging.copy_sampled_row(0, 0, step, pixels, &mut output),
                Err(Error::Io(_))
            ));
        }
        drop(fault);
        drop(staging);
        assert_eq!(admission.info().unwrap().current_bytes, 0);
    }
}

#[test]
fn window_replacements_preserve_untouched_samples_and_padded_input_with_tiny_workspace() {
    let (width, height, bands) = (11, 5, 2);
    let admission = MemoryAdmission::try_new(4096, 2).unwrap();
    let file = private_file(true, true);
    let observer = file.try_clone().unwrap();
    let mut staging = WriterStaging::new(
        file,
        &profile(width, height, bands, NativeSampleType::U16),
        &7_u16.to_ne_bytes(),
        8,
        &admission,
    )
    .unwrap();
    let mut expected = vec![7_u16; width * height * bands];
    for (pass, window) in [
        Window::new(2, 1, 5, 3).unwrap(),
        Window::new(6, 3, 5, 2).unwrap(),
    ]
    .into_iter()
    .enumerate()
    {
        let (origin, row_step, pixel_step) = (3, 17, 3);
        let extent = (window.height() - 1) * row_step + (window.width() - 1) * pixel_step + bands;
        let mut input = vec![0xa5a5_u16; origin + extent + 4];
        for row in 0..window.height() {
            for column in 0..window.width() {
                for band in 0..bands {
                    let value = (pass * 1000 + row * 100 + column * 10 + band) as u16;
                    input[origin + row * row_step + column * pixel_step + band] = value;
                    expected[((window.y() + row) * width + window.x() + column) * bands + band] =
                        value;
                }
            }
        }
        let snapshot = input.clone();
        let source = unsafe {
            NativeRaster::from_raw(
                input.as_ptr().add(origin).cast(),
                extent * 2,
                window.width(),
                window.height(),
                bands,
                row_step * 2,
                pixel_step * 2,
                2,
                NativeSampleType::U16,
            )
        }
        .unwrap();
        staging.copy_window(window, &source).unwrap();
        assert_eq!(input, snapshot);
        input.fill(0xffff);
        drop(input);
        let mut actual = vec![0; expected.len() * 2];
        std::os::unix::fs::FileExt::read_exact_at(&observer, &mut actual, 0).unwrap();
        assert_eq!(
            actual,
            expected
                .iter()
                .flat_map(|v| v.to_ne_bytes())
                .collect::<Vec<_>>()
        );
    }
    let input = [31_u16, 42];
    let source = unsafe {
        NativeRaster::from_raw(
            input.as_ptr().cast(),
            4,
            1,
            1,
            bands,
            4,
            4,
            2,
            NativeSampleType::U16,
        )
    }
    .unwrap();
    for window in [
        Window::new(width, 0, 1, 1).unwrap(),
        Window::new(0, height, 1, 1).unwrap(),
        Window::new(0, 0, 2, 1).unwrap(),
    ] {
        assert!(matches!(
            staging.copy_window(window, &source),
            Err(Error::InvalidArgument(_))
        ));
    }
    let mut actual = vec![0; expected.len() * 2];
    std::os::unix::fs::FileExt::read_exact_at(&observer, &mut actual, 0).unwrap();
    assert_eq!(
        actual,
        expected
            .iter()
            .flat_map(|v| v.to_ne_bytes())
            .collect::<Vec<_>>()
    );
    drop(staging);
    assert_eq!(admission.info().unwrap().current_bytes, 0);
}
