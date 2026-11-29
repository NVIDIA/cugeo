// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The build-script half of tools/abi_mirrors.py, `include!`d by the build
// scripts of the crates whose ABI mirrors, layout tests and status-class
// renderings are generated: `generate_abi_mirrors(names)` writes each named
// output into OUT_DIR, where the crate `include!`s it, and reruns the build
// script when a header, table, Rust enumeration, digest helper or generator
// module the depfile names changes, or when an environment variable the
// header parse reads does. It panics with the generator's diagnostics when the
// generator fails or cannot start (it runs through `uv run --no-project`).

fn generate_abi_mirrors(names: &[&str]) {
    let manifest = std::path::PathBuf::from(
        std::env::var_os("CARGO_MANIFEST_DIR").expect("cargo sets CARGO_MANIFEST_DIR"),
    );
    let out = std::path::PathBuf::from(std::env::var_os("OUT_DIR").expect("cargo sets OUT_DIR"));
    let generator = manifest
        .ancestors()
        .map(|directory| directory.join("tools/abi_mirrors.py"))
        .find(|path| path.is_file())
        .expect("tools/abi_mirrors.py in a directory above the crate");
    let depfile = out.join("abi_mirrors.d");
    let output = std::process::Command::new("uv")
        .args(["run", "--quiet", "--no-project", "--python", ">=3.12", "python"])
        .arg(&generator)
        .arg(&out)
        .args(names)
        .arg("--depfile")
        .arg(&depfile)
        .output()
        .unwrap_or_else(|error| panic!("uv run {}: {error}", generator.display()));
    assert!(
        output.status.success(),
        "{} failed ({}):\n{}",
        generator.display(),
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );
    let text = std::fs::read_to_string(&depfile)
        .unwrap_or_else(|error| panic!("{}: {error}", depfile.display()));
    for line in text.lines().skip(1) {
        let path = line
            .trim()
            .trim_end_matches('\\')
            .trim_end()
            .replace("\\ ", " ")
            .replace("\\#", "#")
            .replace("$$", "$");
        println!("cargo:rerun-if-changed={path}");
    }
    for variable in ["LIBCLANG_PATH", "BINDGEN_EXTRA_CLANG_ARGS", "CUDA_HOME", "CUDA_PATH"] {
        println!("cargo:rerun-if-env-changed={variable}");
    }
}
