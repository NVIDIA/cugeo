// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The live tests' call of the library's Buffer comparison,
//! `tests/support/buffer_geometry_comparison.py`, which decides Buffer EWKB
//! and Buffer area cells by the BUFFER tolerance. Its module documentation
//! states the request each batch is.

use std::{
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

/// Whether the rows of each batch match, in batch order, from one request
/// with input tables under `root`. Panics when there is no batch, when the
/// comparison fails (a malformed batch included) or when it answers
/// another number of batches.
pub fn matches(root: &Path, batches: &[serde_json::Value]) -> Vec<bool> {
    assert!(!batches.is_empty(), "missing Buffer comparison batches");
    let crate_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let mut child = Command::new("uv")
        .args(["run", "--frozen", "--only-group", "dev", "--project"])
        .arg(crate_dir.join("../.."))
        .arg("python")
        .arg(crate_dir.join("tests/support/buffer_geometry_comparison.py"))
        .env("UV_OFFLINE", "1")
        .env("UV_NO_BUILD", "1")
        .env("UV_PYTHON_DOWNLOADS", "never")
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("start the library Buffer comparison");
    serde_json::to_writer(
        child.stdin.take().unwrap(),
        &serde_json::json!({"root": root, "batches": batches}),
    )
    .unwrap();
    let output = child.wait_with_output().unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    reply(&output.stdout, batches.len())
}

/// The `count` booleans of a comparison reply; panics on anything else.
pub fn reply(bytes: &[u8], count: usize) -> Vec<bool> {
    let results: Vec<bool> =
        serde_json::from_slice(bytes).expect("invalid Buffer comparison reply");
    assert_eq!(results.len(), count, "missing Buffer row-bag results");
    results
}
