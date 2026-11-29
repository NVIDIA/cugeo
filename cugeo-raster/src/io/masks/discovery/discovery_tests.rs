// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Merge tier; dataset-mask-contract.md native source-path discovery.
use super::{appended_path, inspect_pam_validity, mask_sidecar_path, Error};
use std::fs::File;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

struct SourceDirectory(PathBuf);

impl SourceDirectory {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "cugeo-mask-discovery-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&path).unwrap();
        std::fs::write(
            path.join("source.j2k"),
            include_bytes!("../../../../tests/data/jpeg2000_masks/raw_u8.j2k"),
        )
        .unwrap();
        Self(path)
    }

    fn source(&self) -> PathBuf {
        self.0.join("source.j2k")
    }
}

impl Drop for SourceDirectory {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.0).unwrap();
    }
}

#[test]
fn jp2_source_path_selects_lowercase_before_uppercase_sidecar() {
    let directory = SourceDirectory::new();
    let source = directory.source();
    assert!(mask_sidecar_path(&source).is_none());
    let upper = appended_path(&source, ".MSK").unwrap();
    std::fs::write(&upper.path, b"upper").unwrap();
    assert_eq!(
        mask_sidecar_path(&source).unwrap().unwrap().path,
        upper.path
    );
    let lower = appended_path(&source, ".msk").unwrap();
    std::fs::write(&lower.path, b"lower").unwrap();
    assert_eq!(
        mask_sidecar_path(&source).unwrap().unwrap().path,
        lower.path
    );
}

#[test]
fn existing_broken_lowercase_sidecar_does_not_select_uppercase() {
    let directory = SourceDirectory::new();
    let source = directory.source();
    let lower = appended_path(&source, ".msk").unwrap();
    std::os::unix::fs::symlink("missing", &lower.path).unwrap();
    std::fs::write(appended_path(&source, ".MSK").unwrap().path, b"upper").unwrap();
    assert_eq!(
        mask_sidecar_path(&source).unwrap().unwrap().path,
        lower.path
    );
    assert!(File::open(&lower.path).is_err());
}

#[test]
fn jp2_pam_validity_detection_keeps_color_nodata_and_masks_distinct_from_tags() {
    let directory = SourceDirectory::new();
    let source = directory.source();
    assert!(!inspect_pam_validity(&source).unwrap());
    for (xml, expected) in [
        ("<PAMDataset/>", false),
        ("<PAMDataset><Metadata><MDI key=\"QA\">0</MDI></Metadata></PAMDataset>", false),
        ("<PAMDataset><PAMRasterBand band=\"1\"><ColorInterp>Alpha</ColorInterp></PAMRasterBand></PAMDataset>", true),
        ("<PAMDataset><PAMRasterBand band=\"1\"><NoDataValue>0</NoDataValue></PAMRasterBand></PAMDataset>", true),
        ("<PAMDataset><PAMRasterBand band=\"1\"><MaskBand/></PAMRasterBand></PAMDataset>", true),
        ("<PAMDataset><Metadata><MDI key=\"nodata_values\">0</MDI></Metadata></PAMDataset>", true),
    ] {
        std::fs::write(appended_path(&source, ".aux.xml").unwrap().path, xml).unwrap();
        assert_eq!(inspect_pam_validity(&source).unwrap(), expected, "{xml}");
    }
}

#[test]
fn malformed_or_unreadable_pam_preserves_io_failure() {
    let directory = SourceDirectory::new();
    let source = directory.source();
    for bytes in [b"<PAMDataset>".as_slice(), &[0xff]] {
        std::fs::write(appended_path(&source, ".aux.xml").unwrap().path, bytes).unwrap();
        let failure = inspect_pam_validity(&source).unwrap_err();
        assert!(matches!(failure.error(), Error::Io(_)));
        assert!(matches!(failure.error(), Error::Io(_)));
    }
}
