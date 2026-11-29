// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

fn cuda_toolkit_root() -> PathBuf {
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=CUDACXX");
    let configured = nonempty_env("CUDA_HOME")
        .or_else(|| nonempty_env("CUDA_PATH"))
        .map(PathBuf::from);
    let derived = nonempty_env("CUDACXX").and_then(|value| {
        let compiler = find_executable(Path::new(&value))?.canonicalize().ok()?;
        compiler.parent()?.parent().map(Path::to_path_buf)
    });
    let root = configured
        .or(derived)
        .unwrap_or_else(|| PathBuf::from("/usr/local/cuda"));
    let root = root
        .canonicalize()
        .unwrap_or_else(|error| panic!("resolve CUDA toolkit root {}: {error}", root.display()));
    assert!(
        root.join("include/cuda_runtime_api.h").is_file(),
        "CUDA toolkit root {} is missing include/cuda_runtime_api.h",
        root.display()
    );
    root
}

fn cuda_library_dir(root: &Path) -> PathBuf {
    [root.join("lib64"), root.join("lib")]
        .into_iter()
        .find(|directory| directory.join("libcudart.so").exists())
        .unwrap_or_else(|| {
            panic!(
                "CUDA toolkit root {} has no lib64/libcudart.so or lib/libcudart.so",
                root.display()
            )
        })
}

fn link_optional_runtime(dev_library_dir: &Path) {
    // Shipped cdylibs discover copied optional DSOs beside libcugeo_raster. Cargo
    // executable links are separate ELF artifacts; the wrapper gives only those
    // artifacts the resolved build-machine directory.
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("linux") {
        return;
    }
    assert!(
        dev_library_dir.is_dir(),
        "optional runtime library directory is missing: {}",
        dev_library_dir.display()
    );
    assert!(
        !dev_library_dir.as_os_str().to_string_lossy().contains('\n'),
        "optional runtime library directory contains a newline: {}",
        dev_library_dir.display()
    );
    println!("cargo:rustc-cdylib-link-arg=-Wl,-rpath,$ORIGIN");
    let out = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR"));
    let runpaths_file = out.join("cugeo-raster-dev-runpaths");
    let existing = fs::read_to_string(&runpaths_file)
        .unwrap_or_else(|error| panic!("read {}: {error}", runpaths_file.display()));
    if !existing
        .lines()
        .any(|path| Path::new(path) == dev_library_dir)
    {
        let mut runpaths = OpenOptions::new()
            .append(true)
            .open(&runpaths_file)
            .unwrap_or_else(|error| panic!("open {}: {error}", runpaths_file.display()));
        writeln!(runpaths, "{}", dev_library_dir.display())
            .unwrap_or_else(|error| panic!("write {}: {error}", runpaths_file.display()));
    }
}

fn link_development_runtime_library(library: &str) {
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("linux") {
        return;
    }
    assert!(
        !library.is_empty()
            && library
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_'),
        "invalid ELF development runtime library name: {library}"
    );
    let out = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR"));
    let libraries_file = out.join("cugeo-raster-dev-link-libraries");
    let mut libraries = OpenOptions::new()
        .append(true)
        .open(&libraries_file)
        .unwrap_or_else(|error| panic!("open {}: {error}", libraries_file.display()));
    writeln!(libraries, "{library}")
        .unwrap_or_else(|error| panic!("write {}: {error}", libraries_file.display()));
}

fn find_python_nvidia_root(package: &str, header: &str) -> Option<PathBuf> {
    let site_packages = Path::new(".venv/lib");
    fs::read_dir(site_packages)
        .ok()?
        .filter_map(|entry| entry.ok())
        .map(|entry| entry.path().join("site-packages/nvidia").join(package))
        .find(|root| root.join("include").join(header).exists())
}

/// Emits a Cargo rerun input for each header that `file` includes by a quoted
/// path relative to its own directory, and for the headers those include.
/// A quoted include that resolves only under `include_paths` is skipped;
/// `build_cuda` names those headers itself. Panics when a quoted include
/// resolves in neither place.
fn rerun_if_local_includes_changed(
    file: &Path,
    include_paths: &[&str],
    seen: &mut std::collections::BTreeSet<PathBuf>,
) {
    let text = fs::read_to_string(file)
        .unwrap_or_else(|error| panic!("failed to read {}: {error}", file.display()));
    let directory = file.parent().expect("CUDA source directory");
    for line in text.lines() {
        let Some(name) = quoted_include(line) else {
            continue;
        };
        let header = directory.join(name);
        if header.is_file() {
            if seen.insert(header.clone()) {
                println!("cargo:rerun-if-changed={}", header.display());
                rerun_if_local_includes_changed(&header, include_paths, seen);
            }
        } else if !include_paths
            .iter()
            .any(|include| Path::new(include).join(name).is_file())
        {
            panic!(
                "{} includes \"{name}\", which is neither beside it nor under cuda.include_paths",
                file.display()
            );
        }
    }
}

/// Returns the path of a `#include "path"` directive, allowing the whitespace
/// the preprocessor accepts around `#` and `include`.
fn quoted_include(line: &str) -> Option<&str> {
    let directive = line.trim_start().strip_prefix('#')?.trim_start();
    let rest = directive.strip_prefix("include")?.trim_start();
    rest.strip_prefix('"')?.split('"').next()
}

fn build_cuda(cuda_root: &Path, contract: &ProductionContract) {
    let out = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR"));
    println!("cargo:rerun-if-changed=include/cugeo/raster/cuda.h");
    println!("cargo:rerun-if-changed=include/cugeo/raster/composite_cuda.h");
    println!("cargo:rerun-if-changed=include/cugeo/raster/layout_cuda_internal.h");
    println!("cargo:rerun-if-changed=include/cugeo/raster/sample_minimum_cuda.h");
    println!("cargo:rerun-if-changed=include/cugeo/raster/geolocation_cuda.h");
    println!("cargo:rerun-if-changed=include/cugeo/raster/rpc_cuda_internal.h");
    assert_eq!(contract.required("cuda.standard"), "c++17");
    assert_eq!(contract.required("cuda.ptx"), "lowest-configured");
    let mut sources = contract
        .list("cuda.sources")
        .map(Path::new)
        .collect::<Vec<_>>();
    if env::var_os("CARGO_FEATURE_EXTENSION_SENTINEL2").is_some() {
        sources.push(Path::new(
            contract.required("cuda.source.extension-sentinel2"),
        ));
    }
    if env::var_os("CARGO_FEATURE_ORTHORECT").is_some() {
        println!("cargo:rerun-if-changed=include/cugeo/raster/orthorect_cuda.h");
        sources.push(Path::new(contract.required("cuda.source.orthorect")));
    }
    if env::var_os("CARGO_FEATURE_NPP").is_some() {
        sources.push(Path::new(contract.required("cuda.source.npp")));
    }
    let nvcc = nonempty_env("CUDACXX")
        .map(PathBuf::from)
        .unwrap_or_else(|| cuda_root.join("bin/nvcc"));
    let architectures = env::var("CUGEO_RASTER_CUDA_ARCHS")
        .unwrap_or_else(|_| contract.required("cuda.architectures.default").into());
    let architectures = architectures
        .split(',')
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .collect::<Vec<_>>();
    assert!(
        !architectures.is_empty()
            && architectures
                .iter()
                .all(|value| value.chars().all(|character| character.is_ascii_digit())),
        "CUGEO_RASTER_CUDA_ARCHS must be a comma-separated list of numeric SM versions"
    );
    println!("cargo:rerun-if-env-changed=CUGEO_RASTER_CUDA_ARCHS");
    let include_paths = contract.list("cuda.include_paths").collect::<Vec<_>>();
    let mut objects = Vec::new();
    for source in sources {
        println!("cargo:rerun-if-changed={}", source.display());
        rerun_if_local_includes_changed(
            source,
            &include_paths,
            &mut std::collections::BTreeSet::new(),
        );
        let object = out.join(format!(
            "{}_cuda.o",
            source
                .file_stem()
                .expect("CUDA source stem")
                .to_string_lossy()
        ));
        let mut command = Command::new(&nvcc);
        command.args(contract.list("cuda.flags"));
        for architecture in &architectures {
            command.args([
                "-gencode",
                &format!("arch=compute_{architecture},code=sm_{architecture}"),
            ]);
        }
        let ptx = architectures[0];
        command.args([
            "-gencode",
            &format!("arch=compute_{ptx},code=compute_{ptx}"),
        ]);
        for include in &include_paths {
            command.arg(format!("-I{include}"));
        }
        let status = command
            .arg("-c")
            .arg(source)
            .arg("-o")
            .arg(&object)
            .status()
            .unwrap_or_else(|error| panic!("failed to run {}: {error}", nvcc.display()));
        assert!(
            status.success(),
            "CUDA compilation failed for {}",
            source.display()
        );
        objects.push(object);
    }

    let archive = out.join("libcugeo_raster_cuda.a");
    let status = Command::new("ar")
        .args(["crus"])
        .arg(&archive)
        .args(&objects)
        .status()
        .expect("run ar");
    assert!(status.success(), "CUDA archive creation failed");
    println!("cargo:rustc-link-search=native={}", out.display());
    println!(
        "cargo:rustc-link-search=native={}",
        cuda_library_dir(cuda_root).display()
    );
    println!("cargo:rustc-link-lib=static:+whole-archive=cugeo_raster_cuda");
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=cuda");
    if env::var_os("CARGO_FEATURE_NPP").is_some() {
        println!("cargo:rustc-link-lib=dylib=nppc");
        println!("cargo:rustc-link-lib=dylib=nppig");
    }
    println!("cargo:rustc-link-lib=dylib=stdc++");
}

fn require_file(path: &Path, description: &str) {
    assert!(
        path.is_file(),
        "{description} is missing: {}",
        path.display()
    );
}

fn require_exact_line(path: &Path, expected: &str, description: &str) {
    let value =
        fs::read_to_string(path).unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
    assert!(
        value.lines().any(|line| line.trim() == expected),
        "{description} is not the pinned value in {}",
        path.display()
    );
}
