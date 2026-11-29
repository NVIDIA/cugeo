// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[allow(dead_code)]
#[path = "../build.rs"]
mod build_script;

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

fn fixture(name: &str) -> PathBuf {
    let directory = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("build-harness-{}-{name}", std::process::id()));
    fs::create_dir_all(&directory).expect("create build-harness fixture");
    directory
}

#[test]
fn explicit_cugeo_proj_library_does_not_resolve_a_root() {
    let directory = fixture("explicit-library");
    let library = directory.join("libcugeo_proj.so");
    fs::write(&library, b"test cugeo-proj shared library").expect("write fake library");
    let missing_root = directory.join("missing-root");

    let resolved = build_script::resolve_cugeo_proj_library(
        Some(library.clone()),
        Some(missing_root.clone()),
        &missing_root,
        false,
    );

    assert_eq!(resolved, library.canonicalize().expect("canonical library"));
    assert!(!missing_root.exists());
}

#[test]
fn cugeo_proj_root_is_used_only_for_library_discovery() {
    let root = fixture("root-discovery");
    let release = root.join("target/release");
    fs::create_dir_all(&release).expect("create release fixture");
    let library = release.join("libcugeo_proj.so");
    fs::write(&library, b"test cugeo-proj shared library").expect("write fake library");

    let resolved =
        build_script::resolve_cugeo_proj_library(None, Some(root), &PathBuf::from("unused"), false);

    assert_eq!(resolved, library);
}

#[test]
fn cuda_build_rejects_an_invalid_proj_artifact() {
    let root = fixture("invalid-proj");
    let release = root.join("target/release");
    fs::create_dir_all(&release).expect("create release directory");
    let library = release.join("libcugeo_proj.so");
    fs::write(&library, b"not a shared library").expect("write invalid artifact");
    assert_cuda_selection(&library, &root, false);
}

#[test]
fn cuda_build_uses_proj_metadata_independent_of_wording_and_runtime_dependencies() {
    #[link(name = "cugeo_proj")]
    extern "C" {
        fn cugeo_proj_built_with_cuda() -> u32;
    }
    let cuda = match unsafe { cugeo_proj_built_with_cuda() } {
        0 => false,
        1 => true,
        value => panic!("invalid native CUDA build capability {value}"),
    };
    let library = build_script::resolve_cugeo_proj_library(
        std::env::var_os("CUGEO_PROJ_LIBRARY")
            .filter(|value| !value.is_empty())
            .map(PathBuf::from),
        std::env::var_os("CUGEO_PROJ_ROOT")
            .filter(|value| !value.is_empty())
            .map(PathBuf::from),
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../cugeo-proj"),
        false,
    );
    let root = fixture("proj-wording");
    assert_cuda_selection(&library, &root, cuda);

    let mut bytes = fs::read(&library).expect("read real PROJ library");
    let diagnostic = b"library was built without the cuda feature";
    for index in 0..bytes.len().saturating_sub(diagnostic.len() - 1) {
        if bytes[index..].starts_with(diagnostic) {
            bytes[index] = b'L';
        }
    }
    let release = root.join("target/release");
    fs::create_dir_all(&release).expect("create release directory");
    let control = release.join("libcugeo_proj.so");
    fs::write(&control, &bytes).expect("write wording control");
    assert_cuda_selection(&control, &root, cuda);

    let dependency = b"libproj.so.";
    let mut changed = false;
    for index in 0..bytes.len().saturating_sub(dependency.len() - 1) {
        if bytes[index..].starts_with(dependency) {
            bytes[index + 5] = b'0';
            changed = true;
        }
    }
    assert!(
        changed,
        "real PROJ artifact has a direct runtime PROJ dependency"
    );
    fs::write(&control, &bytes).expect("write unavailable-dependency control");
    assert_cuda_selection(&control, &root, cuda);

    let installed = root.join("libcugeo_proj_cuda13.so");
    fs::write(&installed, bytes).expect("write renamed installed payload");
    assert_cuda_selection(&installed, &root, cuda);

    let debug = root.join("target/debug/libcugeo_proj.so");
    fs::create_dir_all(debug.parent().unwrap()).expect("create debug directory");
    fs::copy(&library, &debug).expect("copy real debug artifact");
    fs::write(&control, b"not a shared library").expect("invalidate release artifact");
    let discovered = std::panic::catch_unwind(|| {
        build_script::resolve_cugeo_proj_library(None, Some(root.clone()), &root, true)
    });
    assert_eq!(discovered.is_ok(), cuda, "CUDA debug artifact discovery");
    if cuda {
        assert_eq!(discovered.unwrap(), debug);
    }
}

fn assert_cuda_selection(library: &Path, root: &Path, accepted: bool) {
    let explicit = std::panic::catch_unwind(|| {
        build_script::resolve_cugeo_proj_library(
            Some(library.to_path_buf()),
            None,
            Path::new("unused"),
            true,
        )
    });
    assert_eq!(
        explicit.is_ok(),
        accepted,
        "explicit CUDA artifact selection"
    );
    if library == root.join("target/release/libcugeo_proj.so") {
        let discovered = std::panic::catch_unwind(|| {
            build_script::resolve_cugeo_proj_library(None, Some(root.to_path_buf()), root, true)
        });
        assert_eq!(discovered.is_ok(), accepted, "CUDA artifact discovery");
    }
}

#[test]
fn nvimagecodec_batch_success_requires_a_future_before_waiting() {
    let source = include_str!("../kernels/io/nvimgcodec.cpp");
    let success_boundary = source
        .split("cugeo_raster_nvimagecodec_prepared_decode_batch_impl")
        .nth(1)
        .expect("batch enqueue implementation");
    let future_check = success_boundary
        .find("if (decode->future == nullptr) std::abort();")
        .expect("successful batch decode must reject a null future");
    let future_wait = success_boundary
        .find("status = nvimgcodecFutureWaitForAll(decode->future);")
        .expect("successful batch decode waits for host scheduling");
    assert!(future_check < future_wait);
}

#[test]
fn native_adapter_rerun_headers_are_exactly_the_headers_each_adapter_includes() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .canonicalize()
        .expect("canonical crate root");
    let contract =
        fs::read_to_string(root.join("config/production-build.txt")).expect("read contract");
    for (adapter, headers) in [
        ("nvimagecodec", build_script::NVIMAGECODEC_HEADERS),
        ("nvjpeg2k", build_script::NVJPEG2K_HEADERS),
        ("nvtiff", build_script::NVTIFF_HEADERS),
        ("gds", build_script::GDS_HEADERS),
    ] {
        let key = format!("native.cpp.source.{adapter}=");
        let source = contract
            .lines()
            .find_map(|line| line.strip_prefix(&key))
            .unwrap_or_else(|| panic!("contract names no {key}"));
        let mut included = BTreeSet::new();
        collect_quoted_includes(&root, &root.join(source), &mut included);
        let declared: BTreeSet<String> = headers.iter().map(|header| header.to_string()).collect();
        assert!(!declared.is_empty(), "{adapter} declares no headers");
        assert_eq!(included, declared, "{adapter} rerun headers");
    }
}

fn collect_quoted_includes(root: &Path, file: &Path, found: &mut BTreeSet<String>) {
    let text =
        fs::read_to_string(file).unwrap_or_else(|error| panic!("read {}: {error}", file.display()));
    let directory = file.parent().expect("source directory");
    for line in text.lines() {
        let Some(rest) = line.trim_start().strip_prefix("#include \"") else {
            continue;
        };
        let name = rest
            .split('"')
            .next()
            .unwrap_or_else(|| panic!("{}: unterminated include {line}", file.display()));
        let header = directory
            .join(name)
            .canonicalize()
            .unwrap_or_else(|error| panic!("{}: resolve {name}: {error}", file.display()));
        let relative = header
            .strip_prefix(root)
            .unwrap_or_else(|_| panic!("{} is outside the crate", header.display()))
            .to_str()
            .expect("UTF-8 header path")
            .to_owned();
        if found.insert(relative) {
            collect_quoted_includes(root, &header, found);
        }
    }
}
