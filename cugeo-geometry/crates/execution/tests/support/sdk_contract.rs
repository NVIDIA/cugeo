// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use std::{
    fs,
    mem::{align_of, offset_of},
    path::Path,
    process::Command,
};

fn scratch(name: &str) -> PathBuf {
    let path = env::temp_dir().join(format!("spatial-sdk-{name}-{}", std::process::id()));
    fs::create_dir(&path).expect("fresh SDK contract scratch directory");
    path
}

fn checked(command: &mut Command) -> String {
    let output = command.output().expect("run host compiler/helper");
    assert!(
        output.status.success(),
        "{command:?}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).expect("host output is UTF-8")
}

fn stage(root: &Path, output: &Path) {
    checked(
        Command::new("cmake")
            .arg(format!("-DSOURCE_ROOT={}", root.display()))
            .arg(format!(
                "-DOUTPUT_HEADER={}/cugeo/geometry/cuda/contract_digest.h",
                output.display()
            ))
            .arg("-P")
            .arg(root.join("cmake/ContractDigest.cmake")),
    );
}

#[test]
fn sdk_records_match_the_c_compiler() {
    let dir = scratch("layout");
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../backends/cuda");
    stage(&root, &dir);
    let source = dir.join("layout.c");
    fs::write(&source, r#"
#include <cugeo/geometry/cuda/api.h>
#include <stddef.h>
#include <stdio.h>
int main(void) {
    printf("%zu %zu %zu %zu %zu %zu %zu %zu %zu\n",
        sizeof(cugeo_geometry_cuda_diagnostic), _Alignof(cugeo_geometry_cuda_diagnostic), offsetof(cugeo_geometry_cuda_diagnostic, status),
        sizeof(cugeo_geometry_cuda_memory_info), _Alignof(cugeo_geometry_cuda_memory_info), offsetof(cugeo_geometry_cuda_memory_info, provider),
        sizeof(cugeo_geometry_cuda_geometry_desc), _Alignof(cugeo_geometry_cuda_geometry_desc), offsetof(cugeo_geometry_cuda_geometry_desc, flags));
}
"#).unwrap();
    let binary = dir.join("layout");
    checked(
        Command::new(env::var_os("CC").unwrap_or_else(|| "cc".into()))
            .args([
                "-std=c11",
                "-pedantic-errors",
                "-Wall",
                "-Wextra",
                "-Werror",
            ])
            .arg("-I")
            .arg(&dir)
            .arg("-I")
            .arg(root.join("include"))
            .arg(&source)
            .arg("-o")
            .arg(&binary),
    );
    let actual = [
        size_of::<CugeoGeometryCudaDiagnostic>(),
        align_of::<CugeoGeometryCudaDiagnostic>(),
        offset_of!(CugeoGeometryCudaDiagnostic, status),
        size_of::<CugeoGeometryCudaMemoryInfo>(),
        align_of::<CugeoGeometryCudaMemoryInfo>(),
        offset_of!(CugeoGeometryCudaMemoryInfo, provider),
        size_of::<CugeoGeometryCudaGeometryDesc>(),
        align_of::<CugeoGeometryCudaGeometryDesc>(),
        offset_of!(CugeoGeometryCudaGeometryDesc, flags),
    ];
    let expected: Vec<usize> = checked(&mut Command::new(binary))
        .split_whitespace()
        .map(|v| v.parse().expect("compiler layout number"))
        .collect();
    // api.h requires the current field layout, even when descriptor sizes coincide.
    assert_eq!(actual.as_slice(), expected.as_slice());
}

#[test]
fn loader_rejects_incompatible_sdk_before_descriptors() {
    let dir = scratch("loader");
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../backends/cuda");
    stage(&root, &dir);
    let cudf = root.join("../cudf");
    checked(
        Command::new("cmake")
            .arg(format!("-DSOURCE_ROOT={}", cudf.display()))
            .arg("-DCONTRACT=cugeo-geometry-cudf")
            .arg(format!(
                "-DOUTPUT_HEADER={}/cugeo/geometry/cudf/contract_digest.h",
                dir.display()
            ))
            .arg("-P")
            .arg(root.join("cmake/ContractDigest.cmake")),
    );
    let source = dir.join("boundary.c");
    fs::write(
        &source,
        r#"
#include <cugeo/geometry/cuda/api.h>
#include <cugeo/geometry/cudf/api.h>
#include <stdlib.h>
#include <string.h>
cugeo_geometry_cudf_status cugeo_geometry_cudf_get_build_identity(const uint8_t* expected, uint64_t length, cugeo_geometry_cudf_build_identity_info* output, cugeo_geometry_cudf_diagnostic* diagnostic) {
  (void)diagnostic;
  if (!expected || length!=64) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  if (memcmp(expected,CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST,64)!=0) return CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH;
  memcpy(output->contract_digest,CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST,64);
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}
static int touched;
#if MODE != 0
const char* cugeo_geometry_cuda_contract_digest(void) {
#if MODE == 1
    return NULL;
#elif MODE == 2
    return "wrong";
#else
    return CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST;
#endif
}
#endif
cugeo_geometry_cuda_status cugeo_geometry_cuda_geometry_upload(cugeo_geometry_cuda_context* context, const cugeo_geometry_cuda_geometry_desc* desc,
                                   cugeo_geometry_cuda_geometry** out, cugeo_geometry_cuda_diagnostic* diagnostic) {
    (void)context; (void)out;
    if (MODE != 3) abort();
    touched = 1;
    if (desc->struct_size != sizeof(*desc) || desc->flags != 0 ||
        (desc->kind != CUGEO_GEOMETRY_CUDA_POINT && desc->kind != CUGEO_GEOMETRY_CUDA_REGION) ||
        diagnostic->struct_size != sizeof(*diagnostic)) return CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR;
    return CUGEO_GEOMETRY_CUDA_SUCCESS;
}
cugeo_geometry_cuda_status cugeo_geometry_cuda_context_get_memory_info(cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_memory_info* out,
                                          cugeo_geometry_cuda_diagnostic* diagnostic) {
    (void)context;
    if (MODE != 3) abort();
    if (out->struct_size != sizeof(*out) || diagnostic->struct_size != sizeof(*diagnostic))
        return CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR;
    out->owned_device_bytes = 17;
    return CUGEO_GEOMETRY_CUDA_SUCCESS;
}
int sdk_descriptor_touched(void) { return touched; }
"#,
    )
    .unwrap();
    for mode in 0..=3 {
        let case = dir.join(mode.to_string());
        fs::create_dir(&case).unwrap();
        let library = case.join("libcugeo_geometry_cudf.so");
        checked(
            Command::new(env::var_os("CC").unwrap_or_else(|| "cc".into()))
                .args([
                    "-std=c11",
                    "-pedantic-errors",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-shared",
                    "-fPIC",
                ])
                .arg(format!("-DMODE={mode}"))
                .arg("-I")
                .arg(&dir)
                .arg("-I")
                .arg(root.join("include"))
                .arg("-I")
                .arg(cudf.join("include"))
                .arg(&source)
                .arg("-o")
                .arg(&library),
        );
        let loaded = panic::catch_unwind(|| {
            let api = NativeApi::load_at(&library);
            for kind in [1, 2] {
                let descriptor = CugeoGeometryCudaGeometryDesc {
                    kind,
                    ..CugeoGeometryCudaGeometryDesc::new()
                };
                let mut diagnostic = CugeoGeometryCudaDiagnostic::new();
                let mut geometry = ptr::null_mut();
                assert_eq!(
                    api.upload_geometry(
                        ptr::null_mut(),
                        &descriptor,
                        &mut geometry,
                        &mut diagnostic
                    ),
                    0
                );
            }
            assert_eq!(
                api.spatial_memory_telemetry(ptr::null_mut())
                    .owned_device_bytes,
                17
            );
            // SAFETY: this boundary library declares the exact probe signature
            // and the owning handle remains alive until after the observation.
            let touched = unsafe {
                api.public_library
                    .get::<unsafe extern "C" fn() -> i32>(b"sdk_descriptor_touched\0")
                    .unwrap()()
            };
            assert_ne!(touched, 0);
        });
        assert_eq!(loaded.is_ok(), mode == 3);
    }
}
