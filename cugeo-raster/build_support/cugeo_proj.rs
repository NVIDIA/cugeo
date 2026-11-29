// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

fn link_cugeo_proj() {
    println!("cargo:rerun-if-env-changed=CUGEO_PROJ_ROOT");
    println!("cargo:rerun-if-env-changed=CUGEO_PROJ_LIBRARY");
    let require_cuda = env::var_os("CARGO_FEATURE_CUDA").is_some();
    let library = resolve_cugeo_proj_library(
        nonempty_env("CUGEO_PROJ_LIBRARY").map(PathBuf::from),
        nonempty_env("CUGEO_PROJ_ROOT").map(PathBuf::from),
        Path::new("../cugeo-proj"),
        require_cuda,
    );
    println!("cargo:rerun-if-changed={}", library.display());
    let out = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR"));
    let link = out.join("libcugeo_proj.so");
    let _ = fs::remove_file(&link);
    #[cfg(unix)]
    std::os::unix::fs::symlink(&library, &link).expect("create cugeo-proj linker symlink");
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=dylib=cugeo_proj");
    link_optional_runtime(
        library
            .parent()
            .expect("cugeo-proj shared library has a parent directory"),
    );
}

pub(crate) fn resolve_cugeo_proj_library(
    explicit_library: Option<PathBuf>,
    explicit_root: Option<PathBuf>,
    default_root: &Path,
    require_cuda: bool,
) -> PathBuf {
    explicit_library
        .map(|path| {
            let path = path.canonicalize().unwrap_or_else(|error| {
                panic!("resolve cugeo-proj library {}: {error}", path.display())
            });
            require_file(&path, "configured cugeo-proj shared library");
            assert!(
                !require_cuda || cugeo_proj_has_cuda(&path),
                "{} is not a CUDA-enabled cugeo-proj shared library but this cugeo-raster build enables CUDA",
                path.display()
            );
            path
        })
        .unwrap_or_else(|| {
            let root = explicit_root.unwrap_or_else(|| default_root.to_path_buf());
            let root = root.canonicalize().unwrap_or_else(|error| {
                panic!("resolve cugeo-proj root {}: {error}", root.display())
            });
            ["release", "debug"]
                .iter()
                .map(|profile| root.join("target").join(profile).join("libcugeo_proj.so"))
                .filter(|path| path.is_file())
                .find(|path| !require_cuda || cugeo_proj_has_cuda(path))
                .unwrap_or_else(|| {
                    panic!(
                        "a {}cugeo-proj native library is missing under {}; build it or set CUGEO_PROJ_LIBRARY",
                        if require_cuda { "CUDA-enabled " } else { "" }, root.display()
                    )
                })
        })
}

fn cugeo_proj_has_cuda(library: &Path) -> bool {
    let output = Command::new("readelf")
        .env("LC_ALL", "C")
        .args(["--file-header", "--dynamic", "--dyn-syms", "--wide", "--"])
        .arg(library)
        .output()
        .expect("readelf is required to inspect cugeo-proj CUDA build metadata");
    if !output.status.success() || !output.stderr.is_empty() {
        return false;
    }
    let metadata = String::from_utf8(output.stdout).expect("readelf output is UTF-8");
    let shared_object = metadata.lines().any(|line| {
        let mut fields = line.split_whitespace();
        fields.next() == Some("Type:") && fields.next() == Some("DYN")
    });
    let tag_values = |tag: &str| {
        metadata
            .lines()
            .filter(|line| line.split_whitespace().nth(1) == Some(tag))
            .filter_map(|line| {
                line.split_once('[')?
                    .1
                    .split_once(']')
                    .map(|(value, _)| value)
            })
            .collect::<Vec<_>>()
    };
    let exports = |name: &str| {
        metadata.lines().any(|line| {
            let fields: Vec<_> = line.split_whitespace().collect();
            fields.len() == 8
                && fields[3] == "FUNC"
                && fields[4] == "GLOBAL"
                && fields[5] == "DEFAULT"
                && fields[6].parse::<u32>().is_ok()
                && fields[7] == name
        })
    };
    // cugeo-proj/build.rs sets this SONAME and links both CUDA libraries only
    // with its CUDA backend. Installed payloads keep these tags when renamed.
    let needed = tag_values("(NEEDED)");
    shared_object
        && tag_values("(SONAME)") == ["libcugeo_proj.so"]
        && exports("cugeo_proj_abi_version")
        && exports("cugeo_proj_built_with_cuda")
        && needed.contains(&"libcuda.so.1")
        && needed.iter().any(|name| {
            name.strip_prefix("libcudart.so.")
                .is_some_and(|major| major.parse::<u32>().is_ok_and(|value| value > 0))
        })
}
