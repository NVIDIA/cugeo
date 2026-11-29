// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Compiles the native admission oracle: cugeo-geometry-cudf's CPU-only program
//! checks (PV, the Read binding schema, StagePlan and the stream contract of
//! `stage_plan/stage_roles.cpp`) and its table descriptor preflight
//! (`table_validation.cpp`) from `backends/cudf/src`, with the C
//! entries in `native/stage_admission.cpp` and `native/table_preflight.cpp`.
//! The profile guard header is generated from cugeo-geometry-plan, and the
//! enumerations' declared values (`cugeo_geometry_cudf_enumerations.hpp`) from `api.h` by
//! `tools/abi_mirrors.py`. No libcudf, CUDA or device.
//!
//! The sources are those `backends/cudf/cmake/cpu-admission-sources.txt`
//! lists, the list cugeo-geometry-cudf's CMake builds them from too. The build reruns
//! when the list, a listed source or a header they include (transitively,
//! within the repository) changes. The build fails when a file of that
//! closure names a C environment reader (`refuse_environment_readers`).

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

#[path = "../plan/examples/semantic_identities/header.rs"]
mod semantic_identities;

const SOURCE_LIST: &str = "cmake/cpu-admission-sources.txt";

/// The sources `cpu-admission-sources.txt` lists, relative to `backend`.
fn listed_sources(backend: &Path) -> Vec<PathBuf> {
    let list = backend.join(SOURCE_LIST);
    let text = std::fs::read_to_string(&list)
        .unwrap_or_else(|error| panic!("reading {}: {error}", list.display()));
    // CMake keeps only lines matching `^src/` verbatim; refuse any other
    // non-comment line so the two consumers cannot read different lists.
    text.lines()
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .map(|line| {
            assert!(
                line.starts_with("src/") && line.trim() == line,
                "{}: expected a path under src/ with no surrounding whitespace, got {line:?}",
                list.display()
            );
            backend.join(line)
        })
        .collect()
}

/// The quoted `#include "..."` targets of `file` that resolve against its own
/// directory or `include_dirs`; angle-bracket (system) includes are skipped.
fn local_includes(file: &Path, include_dirs: &[PathBuf]) -> Vec<PathBuf> {
    let text = std::fs::read_to_string(file)
        .unwrap_or_else(|error| panic!("reading {}: {error}", file.display()));
    let here = file.parent().map(Path::to_path_buf).unwrap_or_default();
    text.lines()
        .filter_map(|line| {
            let rest = line.trim_start().strip_prefix('#')?.trim_start();
            let rest = rest.strip_prefix("include")?.trim_start();
            let name = rest.strip_prefix('"')?.split('"').next()?;
            std::iter::once(&here)
                .chain(include_dirs)
                .map(|dir| dir.join(name))
                .find(|path| path.is_file())
        })
        .collect()
}

/// `roots` and every repository header they include, transitively.
fn include_closure(roots: &[PathBuf], include_dirs: &[PathBuf]) -> BTreeSet<PathBuf> {
    let mut seen = BTreeSet::new();
    let mut pending = roots.to_vec();
    while let Some(file) = pending.pop() {
        let file = file.canonicalize().unwrap_or(file);
        if seen.insert(file.clone()) {
            pending.extend(local_includes(&file, include_dirs));
        }
    }
    seen
}

/// Panics when a file of `closure` names `getenv`, `secure_getenv`,
/// `environ`, `_environ` or `__environ`: the oracle compiles into
/// cugeo-geometry-cases, which reads the environment only through
/// `cugeo_geometry_cases::switch` (`crates/cases/AGENTS.md`, rule "Every
/// switch is listed").
fn refuse_environment_readers(closure: &BTreeSet<PathBuf>) {
    for file in closure {
        let text = std::fs::read_to_string(file)
            .unwrap_or_else(|error| panic!("reading {}: {error}", file.display()));
        if let Some(word) = text
            .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
            .find(|word| {
                matches!(
                    *word,
                    "getenv" | "secure_getenv" | "environ" | "_environ" | "__environ"
                )
            })
        {
            panic!(
                "{}: names {word}; the native admission oracle reads no environment \
                 (crates/cases/AGENTS.md, rule \"Every switch is listed\")",
                file.display()
            );
        }
    }
}

fn main() {
    // Cargo runs a build script in its package's directory.
    let manifest = std::env::current_dir().expect("the build script's working directory");
    let backend = manifest.join("../../backends/cudf");
    let scratch_dir = tempfile::tempdir().expect("create native admission build scratch");
    let scratch = scratch_dir
        .path()
        .canonicalize()
        .expect("resolve native admission build scratch");
    std::fs::write(
        scratch.join("semantic_identities.hpp"),
        semantic_identities::render(),
    )
    .expect("write native semantic identities");
    let helper = backend.join("../cuda/cmake/ContractDigest.cmake");
    let status = std::process::Command::new("cmake")
        .arg(format!("-DSOURCE_ROOT={}", backend.display()))
        .arg("-DCONTRACT=cugeo-geometry-cudf")
        .arg(format!(
            "-DOUTPUT_HEADER={}/cugeo/geometry/cudf/contract_digest.h",
            scratch.display()
        ))
        .arg("-P")
        .arg(&helper)
        .status()
        .expect("start contract helper");
    assert!(
        status.success(),
        "CUGEO_GEOMETRY_CUDF contract helper failed"
    );
    println!("cargo:rerun-if-changed={}", helper.display());
    let tools = manifest.join("../../tools");
    let generated = std::process::Command::new("uv")
        .args([
            "run",
            "--quiet",
            "--no-project",
            "--python",
            ">=3.12",
            "python",
        ])
        .arg(tools.join("abi_mirrors.py"))
        .arg(&scratch)
        .arg("cugeo_geometry_cudf_enumerations.hpp")
        .output()
        .expect("start tools/abi_mirrors.py");
    assert!(
        generated.status.success(),
        "tools/abi_mirrors.py failed ({}):\n{}",
        generated.status,
        String::from_utf8_lossy(&generated.stderr)
    );
    for module in std::fs::read_dir(&tools).expect("read tools/") {
        let path = module.expect("tools/ entry").path();
        let name = path
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("");
        if name.starts_with("abi_") && name.ends_with(".py") {
            println!("cargo:rerun-if-changed={}", path.display());
        }
    }
    let include_dirs = [
        backend.join("include"),
        backend.join("src"),
        scratch.clone(),
    ];
    let mut sources = listed_sources(&backend);
    sources.push(manifest.join("native/stage_admission.cpp"));
    sources.push(manifest.join("native/table_preflight.cpp"));
    sources.push(manifest.join("native/postgis_srid.cpp"));

    let closure = include_closure(&sources, &include_dirs);
    refuse_environment_readers(&closure);

    let mut build = cc::Build::new();
    build.cpp(true).std("c++20").includes(&include_dirs);
    for source in &sources {
        build.file(source);
    }
    build.compile("spatial_cases_stage_admission");

    println!(
        "cargo:rerun-if-changed={}",
        backend.join(SOURCE_LIST).display()
    );
    for file in closure.iter().filter(|file| !file.starts_with(&scratch)) {
        println!("cargo:rerun-if-changed={}", file.display());
    }
}
