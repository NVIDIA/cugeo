// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

fn build_nvcomp(cuda_root: &Path, contract: &ProductionContract) {
    println!("cargo:rerun-if-env-changed=NVCOMP_ROOT");
    let root = env::var_os("NVCOMP_ROOT")
        .map(PathBuf::from)
        .or_else(|| find_python_nvidia_root("libnvcomp", "nvcomp.h"))
        .unwrap_or_else(|| {
            panic!(
                "nvCOMP headers were not found; set NVCOMP_ROOT to an nvCOMP install containing include/nvcomp.h"
            )
        });
    let root = root
        .canonicalize()
        .unwrap_or_else(|error| panic!("resolve {}: {error}", root.display()));
    // Only headers are needed: the adapter loads libnvcomp.so.6 on first use.
    assert!(
        root.join("include/nvcomp/deflate.h").is_file(),
        "{} has no include/nvcomp/deflate.h",
        root.display()
    );
    let source = Path::new(contract.required("cuda.source.nvcomp"));
    println!("cargo:rerun-if-changed={}", source.display());
    let out = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR"));
    let object = out.join("nvcomp_deflate_cuda.o");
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
    let status = command
        .arg(format!("-I{}", root.join("include").display()))
        .arg("-c")
        .arg(source)
        .arg("-o")
        .arg(&object)
        .status()
        .unwrap_or_else(|error| panic!("failed to run {}: {error}", nvcc.display()));
    assert!(status.success(), "nvCOMP Deflate adapter compilation failed");
    let archive = out.join("libcugeo_raster_nvcomp.a");
    let status = Command::new("ar")
        .args(["crus"])
        .arg(&archive)
        .arg(&object)
        .status()
        .expect("run ar");
    assert!(status.success(), "nvCOMP Deflate adapter archive failed");

    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static:+whole-archive=cugeo_raster_nvcomp");
    println!("cargo:rustc-link-lib=dylib=dl");
}
