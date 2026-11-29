// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(all(feature = "cudf-request", target_os = "linux", target_env = "gnu"))]
//! Both image loaders name a `librmm.so` another component loaded first only
//! when nothing in the image's lookup scope defines an `rmm` symbol the image
//! binds. The libraries are compiled here: a stand-in `librmm.so` loaded by
//! path with `RTLD_LOCAL`, as the rmm wheel loads its own, and a provider
//! loaded with `RTLD_GLOBAL`. This test binary is its own process, so the
//! stand-in is the process's `librmm.so`.

use cugeo_geometry_execution::{
    data::c_abi::CugeoGeometryCudfDigest256,
    native_grouped_request::{ConflictingLibrary, NativeGroupedRequestRuntime},
    native_projection_request::{
        NativeProjectionRequestRuntime, NativeProjectionResources, NativeProjectionRuntimeConfig,
    },
};
use libloading::os::unix::{Library, RTLD_GLOBAL, RTLD_LOCAL, RTLD_NOW};
use std::{
    path::{Path, PathBuf},
    process::Command,
    sync::OnceLock,
};

/// `rmm::_RMM_26_12::absent()`: no library defines it.
const ABSENT: &str = "_ZN3rmm10_RMM_26_126absentEv";
/// `rmm::_RMM_26_12::global()`: defined by a library in the global scope.
const GLOBAL: &str = "_ZN3rmm10_RMM_26_126globalEv";
/// `rmm::_RMM_26_12::resident()`: defined by the resident `librmm.so`.
const RESIDENT: &str = "_ZN3rmm10_RMM_26_128residentEv";
/// `rmm::_RMM_26_12::dependency()`: defined by another loaded dependency of
/// the image.
const DEPENDENCY: &str = "_ZN3rmm10_RMM_26_1210dependencyEv";

struct Fixture {
    directory: PathBuf,
    stand_in: PathBuf,
    _loaded: [Library; 3],
}

fn compile(directory: &Path, name: &str, source: &str, arguments: &[&str]) -> PathBuf {
    let file = directory.join(format!("{name}.c"));
    std::fs::write(&file, source).unwrap();
    let output = directory.join(format!("{name}.so"));
    let compiled = Command::new(std::env::var_os("CC").unwrap_or_else(|| "cc".into()))
        .args(["-shared", "-fPIC", "-o"])
        .arg(&output)
        .arg(&file)
        .args(arguments)
        .output()
        .unwrap();
    assert!(
        compiled.status.success(),
        "{}",
        String::from_utf8_lossy(&compiled.stderr)
    );
    output
}

/// A C function whose name is the mangled `symbol`.
fn function(symbol: &str) -> String {
    format!("void {symbol}(void) {{}}\n")
}

fn fixture() -> &'static Fixture {
    static FIXTURE: OnceLock<Fixture> = OnceLock::new();
    FIXTURE.get_or_init(|| {
        let directory = std::env::temp_dir().join(format!(
            "cugeo-geometry-execution-conflicting-library-{}",
            std::process::id()
        ));
        let rmm = directory.join("rmm");
        std::fs::create_dir_all(&rmm).unwrap();
        let stand_in = compile(
            &rmm,
            "librmm",
            &function(RESIDENT),
            &["-Wl,-soname,librmm.so"],
        );
        let provider = compile(&directory, "provider", &function(GLOBAL), &[]);
        let dependency = compile(
            &rmm,
            "libcugeo_probe_dependency",
            &function(DEPENDENCY),
            &["-Wl,-soname,libcugeo_probe_dependency.so"],
        );
        // SAFETY: the libraries were compiled above and have no initializers.
        let loaded = unsafe {
            [
                Library::open(Some(&stand_in), RTLD_NOW | RTLD_LOCAL).unwrap(),
                Library::open(Some(&provider), RTLD_NOW | RTLD_GLOBAL).unwrap(),
                Library::open(Some(&dependency), RTLD_NOW | RTLD_LOCAL).unwrap(),
            ]
        };
        Fixture {
            directory,
            stand_in,
            _loaded: loaded,
        }
    })
}

/// An image that needs `librmm.so` and `libcugeo_probe_dependency.so` and
/// calls each of `calls`.
fn image(name: &str, calls: &[&str]) -> PathBuf {
    let fixture = fixture();
    let declarations = calls.iter().map(|call| format!("void {call}(void);\n"));
    let body = calls
        .iter()
        .map(|call| format!("{call}();"))
        .collect::<Vec<_>>();
    let source = format!(
        "{}void cugeo_probe_{name}(void) {{ {} }}\n",
        declarations.collect::<Vec<_>>().concat(),
        body.concat()
    );
    let rmm = fixture.directory.join("rmm");
    compile(
        &fixture.directory,
        name,
        &source,
        &[
            "-Wl,--no-as-needed",
            &format!("-L{}", rmm.display()),
            "-l:librmm.so",
            "-l:libcugeo_probe_dependency.so",
        ],
    )
}

/// A copy of `image` without section headers, which the loader does not
/// read.
fn without_section_headers(image: &Path) -> PathBuf {
    let mut bytes = std::fs::read(image).unwrap();
    assert_eq!(&bytes[..5], b"\x7fELF\x02", "an ELF64 image");
    // e_shoff (8 bytes at 0x28), e_shnum (0x3c) and e_shstrndx (0x3e).
    bytes[0x28..0x30].fill(0);
    bytes[0x3c..0x40].fill(0);
    let stripped = image.with_extension("stripped.so");
    std::fs::write(&stripped, bytes).unwrap();
    stripped
}

/// The conflict each loader reports for `image`, which must fail to load.
fn conflicts(image: &Path) -> [Option<ConflictingLibrary>; 2] {
    // SAFETY: the image was compiled by this test; it fails to load.
    let grouped = unsafe { NativeGroupedRequestRuntime::preload(image) }
        .err()
        .expect("the image does not load");
    let config = NativeProjectionRuntimeConfig::new(
        NativeProjectionResources::development(),
        CugeoGeometryCudfDigest256 { bytes: [0x5a; 32] },
    );
    // SAFETY: as above.
    let projection = unsafe { NativeProjectionRequestRuntime::load(image, config) }
        .err()
        .expect("the image does not load");
    [
        grouped.conflicting_library().cloned(),
        projection.conflicting_library().cloned(),
    ]
}

fn conflict_on(symbol: &str) -> Option<ConflictingLibrary> {
    Some(ConflictingLibrary {
        soname: "librmm.so",
        resident: fixture().stand_in.clone(),
        missing_symbol: symbol.to_owned(),
    })
}

#[test]
fn an_rmm_symbol_nothing_in_scope_defines_names_the_resident_librmm() {
    let image = image("absent", &[ABSENT]);
    assert_eq!(
        conflicts(&image),
        [conflict_on(ABSENT), conflict_on(ABSENT)]
    );
}

#[test]
fn the_dynamic_segment_names_the_conflict_without_section_headers() {
    let loadable = without_section_headers(&image("loadable", &[RESIDENT]));
    // SAFETY: compiled by this test, without initializers.
    unsafe { Library::open(Some(&loadable), RTLD_NOW | RTLD_LOCAL) }
        .expect("an image without section headers loads");
    let image = without_section_headers(&image("absent_stripped", &[ABSENT]));
    assert_eq!(
        conflicts(&image),
        [conflict_on(ABSENT), conflict_on(ABSENT)]
    );
}

#[test]
fn an_rmm_symbol_the_global_scope_defines_is_no_conflict() {
    let image = image("global", &[GLOBAL, "cugeo_probe_other_missing"]);
    assert_eq!(conflicts(&image), [None, None]);
}

#[test]
fn an_rmm_symbol_the_resident_librmm_defines_is_no_conflict() {
    let image = image("resident", &[RESIDENT, "cugeo_probe_other_missing"]);
    assert_eq!(conflicts(&image), [None, None]);
}

#[test]
fn an_rmm_symbol_another_loaded_dependency_defines_is_no_conflict() {
    let image = image("dependency", &[DEPENDENCY, "cugeo_probe_other_missing"]);
    assert_eq!(conflicts(&image), [None, None]);
}
