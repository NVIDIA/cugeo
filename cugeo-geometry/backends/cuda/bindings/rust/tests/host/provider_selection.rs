// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Host-only native doubles verify that provider selection cannot silently switch.
use super::header_staging;
use cugeo_geometry_cuda::{Client, Provider};
use std::{path::PathBuf, process::Command};

#[test]
fn explicit_selection_is_enforced_and_default_is_resolved_once() {
    let include = std::env::var_os("CUGEO_GEOMETRY_CUDA_TEST_INCLUDE")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../include"));
    let temp = std::env::temp_dir().join(format!(
        "cugeo_geometry_cuda-provider-selection-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&temp).unwrap();
    if std::env::var_os("CUGEO_GEOMETRY_CUDA_TEST_INCLUDE").is_none() {
        header_staging::stage_contract_digest(
            &PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../.."),
            &temp,
        );
    }
    let source = temp.join("provider.c");
    std::fs::write(
        &source,
        r#"
#include <cugeo/geometry/cuda/api.h>
const char* cugeo_geometry_cuda_contract_digest(void) { return CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST; }
#include <string.h>
static unsigned calls;
unsigned capability_calls(void) { return calls; }
cugeo_geometry_cuda_status cugeo_geometry_cuda_build_info(uint32_t requested, cugeo_geometry_cuda_build_info_t* out, cugeo_geometry_cuda_diagnostic* d) {
    (void)requested; (void)d;
    out->provider=RETURN_PROVIDER; out->profile=1; out->qualification=1;
    out->implementation="provider selection double"; out->build_contract_json="{}";
    return CUGEO_GEOMETRY_CUDA_SUCCESS;
}
cugeo_geometry_cuda_status cugeo_geometry_cuda_capabilities(uint32_t provider, cugeo_geometry_cuda_capability* out, uint64_t capacity,
                              uint64_t* count, cugeo_geometry_cuda_diagnostic* d) {
    (void)out; (void)capacity;
    ++calls;
    if (provider!=RETURN_PROVIDER) {
        strcpy(d->message,"provider was resolved again");
        return CUGEO_GEOMETRY_CUDA_WRONG_OWNER;
    }
    *count=0;
    if (calls==1) return CUGEO_GEOMETRY_CUDA_SUCCESS;
    strcpy(d->message,"resolved provider used for both capability reads");
    return CUGEO_GEOMETRY_CUDA_NOT_READY;
}
"#,
    )
    .unwrap();
    let cases = [
        (Provider::CudaCpp, 2, false),
        (Provider::CudaOxide, 1, false),
        (Provider::Default, 0, false),
        (Provider::Default, 99, false),
        (Provider::Default, 1, true),
        (Provider::Default, 2, true),
        (Provider::CudaCpp, 1, true),
        (Provider::CudaOxide, 2, true),
    ];
    for (index, (requested, returned, compatible)) in cases.into_iter().enumerate() {
        let path = temp.join(format!("provider-{index}.so"));
        let output = Command::new("cc")
            .args(["-std=c11", "-shared", "-fPIC"])
            .arg(format!("-DRETURN_PROVIDER={returned}"))
            .arg("-I")
            .arg(&include)
            .arg("-I")
            .arg(&temp)
            .arg(&source)
            .arg("-o")
            .arg(&path)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        // Hold the double loaded to inspect its call count after Client::load
        // rejects. It intentionally stops before context/geometry API loading.
        let library = unsafe { libloading::Library::new(&path) }.unwrap();
        let error = unsafe { Client::load(&path, requested) }
            .err()
            .expect("double always stops");
        let calls = unsafe {
            library
                .get::<unsafe extern "C" fn() -> u32>(b"capability_calls\0")
                .unwrap()()
        };
        if compatible {
            assert_eq!(error.status, 11);
            assert_eq!(
                error.message,
                "resolved provider used for both capability reads"
            );
            assert_eq!(calls, 2);
        } else {
            assert_eq!(error.status, 8);
            assert_eq!(calls, 0, "wrong provider reached capability discovery");
        }
    }
    std::fs::remove_dir_all(temp).unwrap();
}
