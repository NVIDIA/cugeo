// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The shared library carries the SONAME `libcugeo_proj.so`. Merge tier.
#![cfg(target_os = "linux")]

use std::process::Command;

#[test]
fn shared_library_has_soname() {
    let executable = std::env::current_exe().expect("current test executable");
    // Cargo builds the cdylib beside the integration-test executables.
    let library = executable.with_file_name("libcugeo_proj.so");
    assert!(library.is_file(), "{} is missing", library.display());
    let output = Command::new("readelf")
        .arg("-d")
        .arg(&library)
        .output()
        .expect("run readelf");
    assert!(
        output.status.success(),
        "readelf -d {} failed",
        library.display()
    );
    let dynamic = String::from_utf8(output.stdout).expect("readelf output is UTF-8");
    assert!(
        dynamic.contains("Dynamic section"),
        "readelf -d {} printed no dynamic section",
        library.display()
    );
    let soname: Vec<&str> = dynamic
        .lines()
        .filter(|line| line.contains("(SONAME)"))
        .collect();
    assert_eq!(soname.len(), 1, "{dynamic}");
    assert!(soname[0].ends_with("[libcugeo_proj.so]"), "{}", soname[0]);
}
