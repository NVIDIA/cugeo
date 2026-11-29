// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

fn fixture_path(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/dataset_masks")
        .join(name)
}

fn mask_bytes(dataset: &crate::io::Dataset) -> Vec<u8> {
    let image = dataset.image_info(0).unwrap();
    let (width, height, bands) = (image.width(), image.height(), image.bands());
    let mut bytes = vec![93; width * height * bands];
    let mut output = unsafe {
        NativeRasterMut::from_raw(
            bytes.as_mut_ptr(),
            bytes.len(),
            width,
            height,
            bands,
            width,
            1,
            width * height,
            NativeSampleType::U8,
        )
    }
    .unwrap();
    dataset
        .read_masks_into(
            0,
            crate::ReadGeometryRequest {
                window: [0., 0., width as f64, height as f64],
                image: crate::RasterExtent::new(width, height).unwrap(),
                output_shape: None,
                boundless: false,
                fill_value: None,
            },
            crate::Interpolation::Nearest,
            None,
            false,
            &mut output,
            1 << 24,
        )
        .unwrap();
    bytes
}

fn shared_mask_oracle() -> Vec<u8> {
    let text = std::fs::read_to_string(fixture_path("oracles.json")).unwrap();
    let oracle: serde_json::Value = serde_json::from_str(&text).unwrap();
    oracle["shared_sidecar"]["band_masks"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|band| band.as_array().unwrap().iter())
        .flat_map(|row| row.as_array().unwrap().iter())
        .map(|value| value.as_u64().unwrap() as u8)
        .collect()
}

#[test]
fn scoped_sidecar_storage_stays_admitted_after_scope_and_file_unlink_until_drop() {
    // dataset-writer-contract.md: native retained storage stays admitted until
    // its actual owner is released; independent GDAL bytes guard source identity.
    use std::os::fd::AsRawFd;
    use std::os::unix::fs::MetadataExt;
    let dir = Directory::new();
    let target = dir.0.join("source.tif");
    let sidecar = dir.0.join("source.tif.MSK");
    std::fs::copy(fixture_path("shared_sidecar.tif"), &target).unwrap();
    let admission = MemoryAdmission::try_new(1 << 24, 1024).unwrap();
    let base =
        writer_session::with_writer_admission(&admission, || crate::io::Dataset::open(&target))
            .unwrap();
    let base_resident = admission.info().unwrap().current_bytes;
    drop(base);
    assert_eq!(admission.info().unwrap().current_bytes, 0);
    std::fs::copy(fixture_path("shared_sidecar.tif.msk"), &sidecar).unwrap();
    std::fs::write(dir.0.join("source.tif.MSK.msk"), b"bad nested TIFF").unwrap();
    std::fs::write(
        dir.0.join("source.tif.MSK.aux.xml"),
        b"<PAMDataset><MaskBand/></PAMDataset>",
    )
    .unwrap();
    let source =
        writer_session::with_writer_admission(&admission, || crate::io::Dataset::open(&target))
            .unwrap();
    assert!(admission.info().unwrap().current_bytes > base_resident);
    let facts = source.mask_sources(0).unwrap();
    assert!(facts
        .iter()
        .all(|fact| fact.kind == crate::io::MaskSourceKind::External));
    let backing = source.as_raster_source().mask_storage(&facts[0]).unwrap();
    assert!(backing
        .mask_sources(0)
        .unwrap()
        .iter()
        .all(|source| source.kind == crate::io::MaskSourceKind::AllValid));
    let fd = backing.file.as_raw_fd();
    let identity = backing.file.metadata().unwrap();
    std::fs::remove_file(&sidecar).unwrap();
    assert_eq!(mask_bytes(&source), shared_mask_oracle());
    assert!(admission.info().unwrap().current_bytes > base_resident);
    drop(source);
    assert_eq!(admission.info().unwrap().current_bytes, 0);
    match std::fs::metadata(format!("/proc/self/fd/{fd}")) {
        Ok(metadata) => assert_ne!(
            (metadata.dev(), metadata.ino()),
            (identity.dev(), identity.ino())
        ),
        Err(error) => assert_eq!(error.kind(), std::io::ErrorKind::NotFound),
    }
}

#[test]
fn pam_failures_remain_distinct_and_internal_masks_keep_precedence() {
    let dir = Directory::new();
    let target = dir.0.join("source.tif");
    let pam = dir.0.join("source.tif.aux.xml");
    let admission = MemoryAdmission::try_new(1 << 24, 1024).unwrap();
    std::fs::copy(fixture_path("all_valid.tif"), &target).unwrap();
    for text in [&b"<PAMDataset>"[..], &[0xff, 0xfe][..]] {
        std::fs::write(&pam, text).unwrap();
        let source =
            writer_session::with_writer_admission(&admission, || crate::io::Dataset::open(&target))
                .unwrap();
        assert!(matches!(source.mask_sources(0), Err(Error::Io(_))));
        drop(source);
        assert_eq!(admission.info().unwrap().current_bytes, 0);
    }
    std::fs::write(&pam, b"<PAMDataset><MaskBand/></PAMDataset>").unwrap();
    let source =
        writer_session::with_writer_admission(&admission, || crate::io::Dataset::open(&target))
            .unwrap();
    assert!(matches!(source.mask_sources(0), Err(Error::Unsupported(_))));
    drop(source);
    assert_eq!(admission.info().unwrap().current_bytes, 0);
    std::fs::copy(fixture_path("internal_uncompressed.tif"), &target).unwrap();
    std::fs::write(&pam, b"bad PAM").unwrap();
    let source =
        writer_session::with_writer_admission(&admission, || crate::io::Dataset::open(&target))
            .unwrap();
    assert!(source
        .mask_sources(0)
        .unwrap()
        .iter()
        .all(|source| source.kind == crate::io::MaskSourceKind::Internal));
    drop(source);
    assert_eq!(admission.info().unwrap().current_bytes, 0);
}

#[test]
fn scoped_source_resource_and_io_failures_release_all_admission() {
    let dir = Directory::new();
    let target = dir.0.join("source.tif");
    std::fs::copy(fixture_path("shared_sidecar.tif"), &target).unwrap();
    let tiny = MemoryAdmission::try_new(32, 1).unwrap();
    assert!(matches!(
        writer_session::with_writer_admission(&tiny, || crate::io::Dataset::open(&target)),
        Err(Error::ResourceLimit(_))
    ));
    assert_eq!(tiny.info().unwrap().current_bytes, 0);
    let admission = MemoryAdmission::try_new(1 << 24, 1024).unwrap();
    for bytes in [&b"bad TIFF"[..], &b"II*\0\xff\xff\xff\xff"[..]] {
        std::fs::write(&target, bytes).unwrap();
        assert!(matches!(
            writer_session::with_writer_admission(&admission, || crate::io::Dataset::open(&target)),
            Err(Error::Io(_))
        ));
        assert_eq!(admission.info().unwrap().current_bytes, 0);
    }
    std::fs::copy(fixture_path("shared_sidecar.tif"), &target).unwrap();
    std::fs::write(dir.0.join("source.tif.msk"), b"bad TIFF").unwrap();
    let source =
        writer_session::with_writer_admission(&admission, || crate::io::Dataset::open(&target))
            .unwrap();
    assert!(matches!(source.mask_sources(0), Err(Error::Io(_))));
    drop(source);
    assert_eq!(admission.info().unwrap().current_bytes, 0);
}

#[test]
fn pam_workspace_exhaustion_is_typed_and_releases_transient_text() {
    let dir = Directory::new();
    let target = dir.0.join("source.tif");
    std::fs::copy(fixture_path("all_valid.tif"), &target).unwrap();
    let roomy = MemoryAdmission::try_new(1 << 24, 1024).unwrap();
    let source =
        writer_session::with_writer_admission(&roomy, || crate::io::Dataset::open(&target))
            .unwrap();
    let baseline_peak = roomy.info().unwrap().peak_bytes;
    drop(source);
    assert_eq!(roomy.info().unwrap().current_bytes, 0);
    std::fs::write(
        dir.0.join("source.tif.aux.xml"),
        format!("<PAMDataset>{}</PAMDataset>", " ".repeat(baseline_peak * 4)),
    )
    .unwrap();
    let constrained = MemoryAdmission::try_new(baseline_peak, 1024).unwrap();
    let source =
        writer_session::with_writer_admission(&constrained, || crate::io::Dataset::open(&target))
            .unwrap();
    assert!(matches!(
        source.mask_sources(0),
        Err(Error::ResourceLimit(_))
    ));
    assert!(constrained.info().unwrap().peak_bytes <= baseline_peak);
    drop(source);
    assert_eq!(constrained.info().unwrap().current_bytes, 0);
    let source =
        writer_session::with_writer_admission(&roomy, || crate::io::Dataset::open(&target))
            .unwrap();
    assert!(source
        .mask_sources(0)
        .unwrap()
        .iter()
        .all(|source| source.flags == 1));
    drop(source);
    assert_eq!(roomy.info().unwrap().current_bytes, 0);
    assert!(roomy.info().unwrap().peak_bytes > baseline_peak);
}

#[test]
fn captured_relative_source_reopens_after_cwd_change_and_sidecar_replacement() {
    if std::env::var_os("CUGEO_MASK_SOURCE_CWD_CHILD").is_none() {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "tiff::writer_masks::tests::captured_relative_source_reopens_after_cwd_change_and_sidecar_replacement", "--nocapture"])
            .env("CUGEO_MASK_SOURCE_CWD_CHILD", "1").status().unwrap();
        assert!(status.success());
        return;
    }
    let dir = Directory::new();
    let target = dir.0.join("source.tif");
    let sidecar = dir.0.join("source.tif.msk");
    std::fs::copy(fixture_path("shared_sidecar.tif"), &target).unwrap();
    std::fs::copy(fixture_path("shared_sidecar.tif.msk"), &sidecar).unwrap();
    let prior = std::env::current_dir().unwrap();
    std::env::set_current_dir(&dir.0).unwrap();
    let relative = PathBuf::from("source.tif");
    let source = crate::io::Dataset::open(&relative).unwrap();
    assert_eq!(mask_bytes(&source), shared_mask_oracle());
    std::env::set_current_dir("/").unwrap();
    let reopened = source.reopen().unwrap();
    assert_eq!(reopened.path(), relative);
    assert_eq!(mask_bytes(&reopened), shared_mask_oracle());
    std::fs::remove_file(&sidecar).unwrap();
    let absent = source.reopen().unwrap();
    assert!(absent
        .mask_sources(0)
        .unwrap()
        .iter()
        .all(|source| source.kind != crate::io::MaskSourceKind::External));
    assert_eq!(mask_bytes(&source), shared_mask_oracle());
    assert_eq!(mask_bytes(&reopened), shared_mask_oracle());
    std::env::set_current_dir(prior).unwrap();
}

#[test]
fn admitted_absolute_paths_match_standard_unix_resolution() {
    for prefix in ["", "/", "//", "///", "./", "../"] {
        for body in ["a", "a/b", ".", "a/./b", "a/../b", "a//b", "./.."] {
            for suffix in ["", "/", "/."] {
                let path = PathBuf::from(format!("{prefix}{body}{suffix}"));
                let mut leases = writer_vec(0).unwrap();
                assert_eq!(
                    source_absolute_path(&path, &mut leases).unwrap(),
                    std::path::absolute(&path).unwrap()
                );
            }
        }
    }
    let admission = MemoryAdmission::try_new(1, 1).unwrap();
    let result = writer_session::with_writer_admission(&admission, || {
        let mut leases = writer_vec(0)?;
        source_absolute_path(Path::new("relative.tif"), &mut leases)
    });
    assert!(matches!(result, Err(Error::ResourceLimit(_))));
    assert_eq!(admission.info().unwrap().current_bytes, 0);
}

#[test]
fn bounded_source_metadata_preserves_gdal_masks_and_snapshot_storage() {
    let dir = Directory::new();
    let target = dir.0.join("source.tif");
    std::fs::copy(fixture_path("shared_sidecar.tif"), &target).unwrap();
    std::fs::copy(
        fixture_path("shared_sidecar.tif.msk"),
        dir.0.join("source.tif.msk"),
    )
    .unwrap();
    let capacity = 1 << 24;
    let input_bytes = 8192;
    assert!(matches!(
        crate::io::Dataset::open_with_memory_budget(&target, 0, input_bytes),
        Err(Error::InvalidArgument(_))
    ));
    let source =
        crate::io::Dataset::open_with_memory_budget(&target, capacity, input_bytes).unwrap();
    assert_eq!(mask_bytes(&source), shared_mask_oracle());
    let initial = source.source_memory_info().unwrap().unwrap();
    assert!(initial.retained_bytes > initial.control_bytes);
    assert!(initial.known_peak_bytes >= initial.retained_bytes + input_bytes);
    assert!(initial.known_peak_bytes <= capacity);
    let reopened = source.reopen().unwrap();
    assert_eq!(mask_bytes(&reopened), shared_mask_oracle());
    let replacement = reopened.source_memory_info().unwrap().unwrap();
    assert!(
        replacement.known_peak_bytes
            >= replacement.retained_bytes + initial.retained_bytes + input_bytes
    );
    assert!(replacement.known_peak_bytes <= capacity);
    drop(reopened);
    assert_eq!(
        source.source_memory_info().unwrap().unwrap().retained_bytes,
        initial.retained_bytes
    );
    assert!(matches!(
        crate::io::Dataset::open_with_memory_budget(
            &target,
            initial.retained_bytes - 1,
            input_bytes
        ),
        Err(Error::ResourceLimit(_))
    ));
    assert_eq!(mask_bytes(&source), shared_mask_oracle());
    std::fs::write(dir.0.join("corrupt.tif"), b"bad TIFF").unwrap();
    assert!(matches!(
        crate::io::Dataset::open_with_memory_budget(
            dir.0.join("corrupt.tif"),
            capacity,
            input_bytes
        ),
        Err(Error::Io(_))
    ));
}
