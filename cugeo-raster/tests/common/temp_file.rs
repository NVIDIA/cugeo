// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Uniquely named temporary TIFF paths and files removed on drop.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

/// A `.tif` path under the system temporary directory that no other call in
/// any test process returns. The caller owns the file it creates there.
pub fn temporary_path(label: &str) -> PathBuf {
    static SEQUENCE: AtomicU64 = AtomicU64::new(0);
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let sequence = SEQUENCE.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "cugeo-raster-{label}-{}-{nonce}-{sequence}.tif",
        std::process::id()
    ))
}

/// A file at a [`temporary_path`] holding `bytes`, removed when dropped.
pub struct TempFile(PathBuf);

impl TempFile {
    pub fn write(label: &str, bytes: &[u8]) -> Self {
        let path = temporary_path(label);
        std::fs::write(&path, bytes).unwrap();
        Self(path)
    }

    pub fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}
