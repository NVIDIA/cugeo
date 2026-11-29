// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const CUDA_BUILD_CONTRACT: &str = "config/cuda-build-contract.json";

#[derive(Deserialize)]
struct CudaBuildContract {
    sources: Vec<String>,
    common_inputs: Vec<String>,
    compiler: CudaCompilerContract,
    architectures: CudaArchitectureContract,
    argument_layout: ArgumentLayoutContract,
}

#[derive(Deserialize)]
struct CudaCompilerContract {
    environment_override: String,
    toolkit_environment_roots: Vec<String>,
    path_executable: String,
    fallback: String,
    flags: Vec<String>,
}

#[derive(Deserialize)]
struct CudaArchitectureContract {
    environment_override: String,
    default_sass: Vec<String>,
    default_ptx: Vec<String>,
    ptx_policy: String,
    minimum_toolkit_versions: BTreeMap<String, String>,
    unsupported_default_policy: String,
}

#[derive(Deserialize)]
struct ArgumentLayoutContract {
    path: String,
    version: u32,
}

fn digest(path: &Path) -> String {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    format!("{:x}", Sha256::digest(bytes))
}

fn combined_digest(paths: &[&Path]) -> String {
    let mut value = Sha256::new();
    for path in paths {
        value.update(path.to_string_lossy().as_bytes());
        value.update([0]);
        value.update(fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display())));
        value.update([0]);
    }
    format!("{:x}", value.finalize())
}

fn find_versioned_proj() -> Option<PathBuf> {
    [
        "/lib/x86_64-linux-gnu/libproj.so.25",
        "/usr/lib/x86_64-linux-gnu/libproj.so.25",
        "/lib/aarch64-linux-gnu/libproj.so.25",
        "/usr/lib/aarch64-linux-gnu/libproj.so.25",
    ]
    .into_iter()
    .map(PathBuf::from)
    .find(|p| p.exists())
}

fn configure_proj_link(out: &Path) {
    println!("cargo:rerun-if-env-changed=PROJ_LIB_DIR");
    println!("cargo:rerun-if-env-changed=PROJ_LIB_NAME");
    if let Some(directory) = env::var_os("PROJ_LIB_DIR") {
        let directory = PathBuf::from(directory);
        println!("cargo:rustc-link-search=native={}", directory.display());
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", directory.display());
        println!(
            "cargo:rustc-link-lib=dylib={}",
            env::var("PROJ_LIB_NAME").unwrap_or_else(|_| "proj".into())
        );
        return;
    }
    if let Ok(output) = Command::new("pkg-config")
        .args(["--libs-only-L", "proj"])
        .output()
    {
        if output.status.success() {
            for token in String::from_utf8_lossy(&output.stdout).split_whitespace() {
                if let Some(directory) = token.strip_prefix("-L") {
                    println!("cargo:rustc-link-search=native={directory}");
                }
            }
            println!("cargo:rustc-link-lib=dylib=proj");
            return;
        }
    }
    if let Some(proj) = find_versioned_proj() {
        let link = out.join("libproj.so");
        let _ = fs::remove_file(&link);
        #[cfg(unix)]
        std::os::unix::fs::symlink(&proj, &link).expect("create PROJ linker symlink");
        println!("cargo:rustc-link-search=native={}", out.display());
    }
    println!("cargo:rustc-link-lib=dylib=proj");
}

/// Gives the shared library the SONAME `libcugeo_proj.so`. A consumer linked
/// against it records that name as NEEDED, so a copy already loaded by full
/// path (CUGEO_PROJ_LIBRARY) satisfies the entry.
fn configure_soname() {
    // Cargo 1.85 also applies cdylib link arguments to the library's unit-test
    // and bench executables. A SONAME on them is harmless; this ends when the
    // pinned cargo applies cdylib arguments to the cdylib alone.
    println!("cargo:rustc-cdylib-link-arg=-Wl,-soname,libcugeo_proj.so");
}

const MINIMUM_LIBTIFF: &str = "4.5.1";

fn configure_tiff_link() {
    println!("cargo:rerun-if-env-changed=TIFF_LIB_DIR");
    if let Some(directory) = env::var_os("TIFF_LIB_DIR") {
        let directory = PathBuf::from(directory);
        println!("cargo:rustc-link-search=native={}", directory.display());
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", directory.display());
        println!("cargo:rustc-link-lib=dylib=tiff");
        return;
    }
    let pkg_config = |args: &[&str]| Command::new("pkg-config").args(args).output().ok();
    match pkg_config(&["--modversion", "libtiff-4"]) {
        Some(output) if output.status.success() => {
            let version = String::from_utf8_lossy(&output.stdout).trim().to_owned();
            let supported = pkg_config(&[
                &format!("--atleast-version={MINIMUM_LIBTIFF}"),
                "libtiff-4",
            ])
            .is_some_and(|output| output.status.success());
            if !supported {
                panic!("libtiff {version} is older than the required {MINIMUM_LIBTIFF}; set TIFF_LIB_DIR");
            }
            if let Some(output) = pkg_config(&["--libs-only-L", "libtiff-4"]) {
                for token in String::from_utf8_lossy(&output.stdout).split_whitespace() {
                    if let Some(directory) = token.strip_prefix("-L") {
                        println!("cargo:rustc-link-search=native={directory}");
                    }
                }
            }
        }
        _ => println!(
            "cargo:warning=pkg-config does not describe libtiff-4; linking the default libtiff without a build-time version check"
        ),
    }
    println!("cargo:rustc-link-lib=dylib=tiff");
}

fn read_cuda_contract() -> CudaBuildContract {
    let bytes = fs::read(CUDA_BUILD_CONTRACT).expect("read CUDA build contract");
    let contract: CudaBuildContract =
        serde_json::from_slice(&bytes).expect("parse CUDA build contract");
    assert_eq!(
        contract.argument_layout.path, "registry/cuda_argument_layouts.json",
        "CUDA build contract must name the canonical argument layout"
    );
    let layout: serde_json::Value = serde_json::from_slice(
        &fs::read(&contract.argument_layout.path).expect("read CUDA argument layout"),
    )
    .expect("parse CUDA argument layout");
    assert_eq!(
        layout["argument_layout_version"].as_u64(),
        Some(u64::from(contract.argument_layout.version)),
        "CUDA build contract and argument layout versions differ"
    );
    contract
}

fn resolve_nvcc(contract: &CudaCompilerContract) -> PathBuf {
    println!(
        "cargo:rerun-if-env-changed={}",
        contract.environment_override
    );
    if let Some(executable) = env::var_os(&contract.environment_override) {
        return PathBuf::from(executable);
    }
    for root_name in &contract.toolkit_environment_roots {
        println!("cargo:rerun-if-env-changed={root_name}");
        if let Some(root) = env::var_os(root_name) {
            let candidate = PathBuf::from(root).join("bin/nvcc");
            if candidate.is_file() {
                return candidate;
            }
        }
    }
    if Command::new(&contract.path_executable)
        .arg("--version")
        .output()
        .is_ok_and(|output| output.status.success())
    {
        return PathBuf::from(&contract.path_executable);
    }
    PathBuf::from(&contract.fallback)
}

fn parse_cuda_version(value: &str) -> (u32, u32) {
    let mut components = value.split('.');
    let major = components
        .next()
        .and_then(|component| component.parse::<u32>().ok())
        .unwrap_or_else(|| panic!("invalid CUDA toolkit version {value:?}"));
    let minor = components
        .next()
        .and_then(|component| component.parse::<u32>().ok())
        .unwrap_or_else(|| panic!("invalid CUDA toolkit version {value:?}"));
    (major, minor)
}

fn detected_cuda_version(nvcc: &Path) -> (u32, u32) {
    let output = Command::new(nvcc)
        .arg("--version")
        .output()
        .unwrap_or_else(|e| panic!("failed to run {} --version: {e}", nvcc.display()));
    assert!(
        output.status.success(),
        "{} --version failed with status {}",
        nvcc.display(),
        output.status
    );
    let text = String::from_utf8_lossy(&output.stdout);
    let mut words = text.split_whitespace();
    while let Some(word) = words.next() {
        if word == "release" {
            let version = words
                .next()
                .expect("nvcc --version output must include a release version")
                .trim_end_matches(',');
            return parse_cuda_version(version);
        }
    }
    panic!(
        "could not find the CUDA release version in {} --version output: {text}",
        nvcc.display()
    );
}

fn minimum_toolkit_version(
    architectures: &CudaArchitectureContract,
    architecture: &str,
) -> (u32, u32) {
    let minimum = architectures
        .minimum_toolkit_versions
        .get(architecture)
        .unwrap_or_else(|| panic!("missing minimum CUDA toolkit version for {architecture}"));
    parse_cuda_version(minimum)
}

fn supports_architecture(
    architectures: &CudaArchitectureContract,
    architecture: &str,
    toolkit_version: (u32, u32),
) -> bool {
    toolkit_version >= minimum_toolkit_version(architectures, architecture)
}

fn validate_architecture_contract(architectures: &CudaArchitectureContract) {
    assert!(
        !architectures.default_sass.is_empty(),
        "CUDA build contract must provide at least one default SASS architecture"
    );
    assert_eq!(
        architectures.ptx_policy, "first configured architecture",
        "unsupported CUDA build contract PTX policy"
    );
    assert_eq!(
        architectures.default_ptx.len(),
        1,
        "CUDA build contract must provide exactly one default PTX architecture"
    );
    assert_eq!(
        architectures.default_ptx[0],
        architectures.default_sass[0].replacen("sm_", "compute_", 1),
        "default PTX must match the first default SASS architecture"
    );
    assert_eq!(
        architectures.minimum_toolkit_versions.len(),
        architectures.default_sass.len(),
        "CUDA build contract must provide one toolkit minimum for every default SASS architecture"
    );
    for architecture in &architectures.default_sass {
        assert!(
            architecture
                .strip_prefix("sm_")
                .is_some_and(|value| !value.is_empty() && value.chars().all(|c| c.is_ascii_digit())),
            "invalid default SASS architecture {architecture}"
        );
        let _ = minimum_toolkit_version(architectures, architecture);
    }
    assert_eq!(
        architectures.unsupported_default_policy,
        "omit targets unsupported by the detected CUDA toolkit",
        "unsupported CUDA build contract default target policy"
    );
}

fn architecture_numbers(value: &str, environment_override: &str) -> Vec<String> {
    let architectures = value
        .split(',')
        .map(str::trim)
        .map(str::to_owned)
        .collect::<Vec<_>>();
    assert!(
        !architectures.is_empty()
            && architectures
                .iter()
                .all(|architecture| !architecture.is_empty()
                    && architecture
                        .chars()
                        .all(|character| character.is_ascii_digit())),
        "{environment_override} must be a comma-separated list of CUDA architecture numbers"
    );
    architectures
}

fn configure_path_workspace(out: &Path) {
    println!("cargo:rerun-if-env-changed=CC");
    let bound = if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux") {
        Command::new(env::var_os("CC").unwrap_or_else(|| "cc".into()))
            .args(["-dM", "-E", "-include", "limits.h", "-"])
            .stdin(std::process::Stdio::null())
            .output()
            .ok()
            .filter(|output| output.status.success())
            .and_then(|output| String::from_utf8(output.stdout).ok())
            .and_then(|macros| {
                macros.lines().find_map(|line| {
                    line.strip_prefix("#define PATH_MAX ")
                        .and_then(|value| value.parse::<usize>().ok())
                })
            })
            .unwrap_or(0)
    } else {
        0
    };
    fs::write(out.join("path_workspace.rs"), format!(
        "// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.\n// SPDX-License-Identifier: Apache-2.0\npub(super) const PATH_WORKSPACE_BYTES: usize = {bound};\n"
    )).expect("write native path workspace constant");
}

fn main() {
    println!("cargo:rerun-if-changed=registry/operations.json");
    println!("cargo:rerun-if-changed=registry/cuda_argument_layouts.json");
    println!("cargo:rerun-if-changed={CUDA_BUILD_CONTRACT}");
    println!("cargo:rerun-if-changed=VERSION");
    println!(
        "cargo:rustc-env=CUGEO_PROJ_REGISTRY_SHA256={}",
        digest(Path::new("registry/operations.json"))
    );

    let out = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR"));
    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux") {
        configure_soname();
    }
    configure_path_workspace(&out);
    configure_proj_link(&out);
    configure_tiff_link();

    if env::var_os("CARGO_FEATURE_CUDA").is_some() {
        build_cuda(&out);
    } else {
        println!("cargo:rustc-env=CUGEO_PROJ_CUDA_SOURCE_SHA256=not-built");
    }
}

fn build_cuda(out: &Path) {
    let contract = read_cuda_contract();
    let sources: Vec<PathBuf> = contract.sources.iter().map(PathBuf::from).collect();
    let common_inputs: Vec<PathBuf> = contract.common_inputs.iter().map(PathBuf::from).collect();
    for source in &sources {
        println!("cargo:rerun-if-changed={}", source.display());
    }
    for input in &common_inputs {
        println!("cargo:rerun-if-changed={}", input.display());
    }
    let nvcc = resolve_nvcc(&contract.compiler);
    println!(
        "cargo:rerun-if-env-changed={}",
        contract.architectures.environment_override
    );
    validate_architecture_contract(&contract.architectures);
    let toolkit_version = detected_cuda_version(&nvcc);
    println!("cargo:rerun-if-env-changed=CUGEO_PROJ_CUDA_MAJOR");
    if let Some(configured_major) = env::var_os("CUGEO_PROJ_CUDA_MAJOR") {
        assert!(
            configured_major == toolkit_version.0.to_string().as_str(),
            "CUGEO_PROJ_CUDA_MAJOR={} does not match CUDA toolkit {}.{} from {}",
            configured_major.to_string_lossy(),
            toolkit_version.0,
            toolkit_version.1,
            nvcc.display(),
        );
    }
    let architecture_override = env::var(&contract.architectures.environment_override).ok();
    let architecture_numbers = if let Some(configured) = &architecture_override {
        let configured_architectures =
            architecture_numbers(configured, &contract.architectures.environment_override);
        for architecture in &configured_architectures {
            let sass = format!("sm_{architecture}");
            if contract
                .architectures
                .minimum_toolkit_versions
                .contains_key(&sass)
            {
                let minimum = minimum_toolkit_version(&contract.architectures, &sass);
                assert!(
                    toolkit_version >= minimum,
                    "{sass} requires CUDA toolkit {}.{} or newer; {} is {}.{}. Set {} to supported targets or use a newer toolkit.",
                    minimum.0,
                    minimum.1,
                    nvcc.display(),
                    toolkit_version.0,
                    toolkit_version.1,
                    contract.architectures.environment_override,
                );
            }
        }
        configured_architectures
    } else {
        let unsupported = contract
            .architectures
            .default_sass
            .iter()
            .filter(|architecture| {
                !supports_architecture(&contract.architectures, architecture, toolkit_version)
            })
            .cloned()
            .collect::<Vec<_>>();
        let resolved = contract
            .architectures
            .default_sass
            .iter()
            .filter(|architecture| {
                supports_architecture(&contract.architectures, architecture, toolkit_version)
            })
            .map(|architecture| {
                architecture
                    .strip_prefix("sm_")
                    .expect("validated default SASS architecture")
                    .to_owned()
            })
            .collect::<Vec<_>>();
        assert!(
            !resolved.is_empty(),
            "CUDA toolkit {}.{} does not support any default SASS architectures; set {} to supported targets.",
            toolkit_version.0,
            toolkit_version.1,
            contract.architectures.environment_override,
        );
        if !unsupported.is_empty() {
            println!(
                "cargo:warning=CUDA toolkit {}.{} does not support default target(s) {}; omitting them. Set {} to select a compatible target list explicitly.",
                toolkit_version.0,
                toolkit_version.1,
                unsupported.join(", "),
                contract.architectures.environment_override,
            );
        }
        resolved
    };
    let architectures = architecture_numbers.join(",");
    let mut objects = Vec::new();
    for source in &sources {
        let object = out.join(format!(
            "{}_cuda.o",
            source.file_stem().unwrap().to_string_lossy()
        ));
        let mut command = Command::new(&nvcc);
        command.args(&contract.compiler.flags);
        if env::var_os("CARGO_FEATURE_QUALIFICATION_TELEMETRY").is_some() {
            command.arg("-DCUGEO_PROJ_QUALIFICATION_TELEMETRY=1");
        }
        for architecture in &architecture_numbers {
            command.args([
                "-gencode",
                &format!("arch=compute_{architecture},code=sm_{architecture}"),
            ]);
        }
        let ptx = if architecture_override.is_some() {
            architecture_numbers
                .first()
                .expect("one configured CUDA architecture")
                .as_str()
        } else {
            contract.architectures.default_ptx[0]
                .strip_prefix("compute_")
                .expect("compute_ PTX architecture")
        };
        command.args([
            "-gencode",
            &format!("arch=compute_{ptx},code=compute_{ptx}"),
        ]);
        let status = command
            .arg(source)
            .arg("-o")
            .arg(&object)
            .status()
            .unwrap_or_else(|e| panic!("failed to run {}: {e}", nvcc.display()));
        assert!(
            status.success(),
            "CUDA compilation failed for {}",
            source.display()
        );
        objects.push(object);
    }

    let archive = out.join("libcugeo_proj_cuda.a");
    let status = Command::new("ar")
        .args(["crus"])
        .arg(&archive)
        .args(&objects)
        .status()
        .expect("run ar");
    assert!(status.success(), "CUDA archive creation failed");
    println!("cargo:rustc-link-search=native={}", out.display());
    if let Some(toolkit) = nvcc.parent().and_then(Path::parent) {
        println!(
            "cargo:rustc-link-search=native={}",
            toolkit.join("lib64").display()
        );
    }
    println!("cargo:rustc-link-lib=static:+whole-archive=cugeo_proj_cuda");
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=cuda");
    println!("cargo:rustc-link-lib=dylib=stdc++");
    println!("cargo:rustc-env=CUGEO_PROJ_CUDA_ARCHS={architectures}");
    println!(
        "cargo:rustc-env=CUGEO_PROJ_CUDA_SOURCE_SHA256={}",
        combined_digest(
            &sources
                .iter()
                .map(PathBuf::as_path)
                .chain(common_inputs.iter().map(PathBuf::as_path))
                .chain(std::iter::once(Path::new(CUDA_BUILD_CONTRACT)))
                .collect::<Vec<_>>()
        )
    );
}
