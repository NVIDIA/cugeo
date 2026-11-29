// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::FAIL_NEXT_PHASE2_HANDLE_ALLOCATION;
use crate::ColorInterpretation;
use crate::Error;
use crate::MemoryAdmission;
use crate::NativeRaster;
use crate::NativeSampleType;
use crate::RasterWriteDriver;
use crate::RasterWriteProfile;
use crate::RasterWriteSession;
use crate::WriteBandMetadata;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

struct Directory(PathBuf);
impl Drop for Directory {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn staging_box_failure_after_initialization_is_terminal_and_cleans_storage() {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let directory = Directory(std::env::temp_dir().join(format!(
        "cugeo-writer-box-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    )));
    std::fs::create_dir(&directory.0).unwrap();
    let target = directory.0.join("output.tif");
    std::fs::write(&target, b"old-destination").unwrap();
    let admission = MemoryAdmission::try_new(1_000_000, 4096).unwrap();
    let profile = RasterWriteProfile::new(
        RasterWriteDriver::GeoTiff,
        7,
        5,
        NativeSampleType::U16,
        vec![WriteBandMetadata::new(ColorInterpretation::Gray)],
    )
    .unwrap();
    let mut session =
        RasterWriteSession::create(profile, target.clone(), admission.clone(), 64).unwrap();
    let baseline = admission.info().unwrap().current_bytes;
    let samples = [13_u16; 35];
    // SAFETY: the live u16 array covers the exact packed 7x5 single-band extent.
    let source = unsafe {
        NativeRaster::from_raw(
            samples.as_ptr().cast(),
            70,
            7,
            5,
            1,
            14,
            2,
            2,
            NativeSampleType::U16,
        )
    }
    .unwrap();
    FAIL_NEXT_PHASE2_HANDLE_ALLOCATION.with(|flag| flag.set(true));
    assert!(matches!(
        session.write_full(&source, 70),
        Err(Error::ResourceLimit(_))
    ));
    assert!(!session.is_open());
    assert!(matches!(session.close(), Err(Error::ResourceLimit(_))));
    assert!(matches!(session.close(), Err(Error::ResourceLimit(_))));
    assert!(matches!(
        session.write_full(&source, 70),
        Err(Error::InvalidArgument(_))
    ));
    assert!(session.receipt().is_none());
    assert_eq!(admission.info().unwrap().current_bytes, baseline);
    assert_eq!(std::fs::read(&target).unwrap(), b"old-destination");
    assert!(!std::fs::read_dir(&directory.0).unwrap().any(|entry| entry
        .unwrap()
        .file_name()
        .to_string_lossy()
        .starts_with(".cugeo-raster-")));
    drop(session);
    assert_eq!(admission.info().unwrap().current_bytes, 0);
}

#[test]
fn failed_create_nulls_the_callers_nonnull_output() {
    let mut output = std::ptr::dangling_mut::<crate::ffi::CWriterSession>();
    let mut error = super::c_error();
    // SAFETY: output/error are writable records; null options force refusal
    // before any other input pointer can be dereferenced.
    let code = unsafe {
        crate::ffi::cugeo_raster_writer_session_create(
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            0,
            std::ptr::null(),
            &mut output,
            &mut error,
        )
    };
    assert_eq!(code, 1);
    assert!(output.is_null());
    assert_eq!(error.code, 1);
}
