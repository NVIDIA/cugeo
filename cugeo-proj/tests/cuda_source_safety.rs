// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::fs;
use std::path::{Path, PathBuf};

fn repository_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn read(path: impl AsRef<Path>) -> String {
    fs::read_to_string(repository_root().join(path)).expect("read CUDA source")
}

#[test]
fn launch_checks_preserve_unrelated_errors_and_consume_owned_errors() {
    let cuda = repository_root().join("kernels/cuda");
    let safety_path = cuda.join("common/launch_safety.cuh");
    let mut pending = vec![cuda];
    while let Some(directory) = pending.pop() {
        for entry in fs::read_dir(directory).expect("read CUDA source directory") {
            let path = entry.expect("read CUDA source entry").path();
            if path.is_dir() {
                pending.push(path);
            } else if matches!(
                path.extension().and_then(|value| value.to_str()),
                Some("cu" | "cuh")
            ) {
                let source = fs::read_to_string(&path).expect("read CUDA translation unit");
                if path != safety_path {
                    assert!(
                        !source.contains("cudaGetLastError"),
                        "{} bypasses the ownership-safe launch helper",
                        path.display()
                    );
                }
            }
        }
    }

    let safety = read("kernels/cuda/common/launch_safety.cuh");
    let preflight = safety
        .split("cudaError_t cugeo_proj_cuda_launch_ready()")
        .nth(1)
        .expect("launch preflight helper")
        .split('}')
        .next()
        .expect("launch preflight body");
    assert!(preflight.contains("cudaPeekAtLastError"));
    assert!(!preflight.contains("cudaGetLastError"));

    let result = safety
        .split("cudaError_t cugeo_proj_cuda_launch_result()")
        .nth(1)
        .expect("launch result helper")
        .split('}')
        .next()
        .expect("launch result body");
    assert!(result.contains("cudaGetLastError"));
    assert!(!result.contains("cudaPeekAtLastError"));

    let runtime_consume = safety
        .split("void cugeo_proj_cuda_consume_owned_runtime_error(")
        .nth(1)
        .expect("owned runtime-error consumer")
        .split("\n}")
        .next()
        .expect("owned runtime-error consumer body");
    assert!(runtime_consume.contains("cudaGetLastError"));

    for source_path in [
        "kernels/cuda/utm.cu",
        "kernels/cuda/operations/frame.cu",
        "kernels/cuda/operations/geocentric.cu",
        "kernels/cuda/operations/helmert.cu",
        "kernels/cuda/operations/route.cu",
        "kernels/cuda/resources/device_memory.cu",
        "kernels/cuda/arrow.cu",
    ] {
        let source = read(source_path);
        assert!(
            source.contains("cugeo_proj_cuda_consume_owned_runtime_error"),
            "{source_path} must consume owned runtime failures"
        );
        for (offset, _) in source.match_indices("cudaEventRecord(") {
            let end = (offset + 500).min(source.len());
            assert!(
                source[offset..end].contains("cugeo_proj_cuda_consume_owned_runtime_error"),
                "{source_path} does not consume a failed event record"
            );
        }
    }

    let arrow = read("kernels/cuda/arrow.cu");
    let wait = arrow
        .split("cudaStreamWaitEvent(")
        .nth(1)
        .expect("Arrow stream wait");
    assert!(wait.contains("cugeo_proj_cuda_consume_owned_runtime_error"));

    let helmert = read("kernels/cuda/operations/helmert.cu");
    assert!(helmert.contains("pre-existing CUDA runtime error before Helmert enqueue"));
    assert!(helmert.contains("public_error(error, CUGEO_PROJ_CUDA_ERROR, detail)"));

    let helmert_manifest = read("artifacts/cuda/helmert_manifest.json");
    assert!(helmert_manifest.contains("kernels/cuda/common/launch_safety.cuh"));
    let projection_manifest = read("artifacts/cuda/utm_manifest.json");
    assert!(projection_manifest.contains("kernels/cuda/arrow.cu"));
    assert!(projection_manifest.contains("kernels/cuda/common/launch_safety.cuh"));
}

#[test]
fn sliced_validity_updates_use_atomic_masked_bytes() {
    let safety = read("kernels/cuda/common/launch_safety.cuh");
    assert!(safety.contains("cugeo_proj_atomic_bitmap_update"));
    assert!(safety.contains("cuda::atomic_ref<uint8_t"));
    assert!(safety.contains("compare_exchange_weak"));
    let runtime = read("kernels/cuda/common/runtime.cuh");
    assert!(!runtime.contains("io.output_validity.data[byte] = value"));

    for operation in ["helmert.cu", "geocentric.cu", "route.cu"] {
        let source = read(format!("kernels/cuda/operations/{operation}"));
        assert!(source.contains("cugeo_proj_atomic_bitmap_update"));
    }
}

#[test]
fn guarded_small_kernels_keep_internal_bounds_and_grid_coverage() {
    let world = read("kernels/cuda/projections/world.cu");
    let mollweide = world
        .split("mollweide_exact_inverse_contiguous_kernel")
        .nth(1)
        .expect("Mollweide small kernel");
    assert!(mollweide.contains("blockIdx.x"));
    assert!(mollweide.contains("if (row >= count) return"));
    assert!(world.contains("mollweide_exact_inverse_contiguous_kernel<<<blocks, 32"));

    let repair = read("kernels/cuda/projections/repair.cu");
    let sterea = read("kernels/cuda/projections/repair/sterea.cuh");
    let sterea = sterea
        .split("sterea_inverse_exact_small_contiguous_kernel")
        .nth(1)
        .expect("sterea small kernel");
    assert!(sterea.contains("blockIdx.x"));
    assert!(sterea.contains("if (row >= count) return"));
    assert!(repair.contains("<<<exact_blocks, threads"));
}

/// `source` without comments. For Rust, each test module (a
/// `#[cfg(...test...)]` attribute followed by `mod`) is removed as
/// `without_test_modules` states; code after it is kept.
fn production_code(source: &str, rust: bool) -> String {
    if rust {
        without_comments(&without_test_modules(source))
    } else {
        without_comments(source)
    }
}

fn without_comments(source: &str) -> String {
    let mut code = String::new();
    let mut in_block = false;
    for line in source.lines() {
        let mut rest = line;
        loop {
            if in_block {
                match rest.find("*/") {
                    Some(end) => {
                        rest = &rest[end + 2..];
                        in_block = false;
                    }
                    None => break,
                }
            } else {
                let block = rest.find("/*");
                let comment = rest.find("//");
                match (block, comment) {
                    (Some(b), Some(c)) if c < b => {
                        code.push_str(&rest[..c]);
                        break;
                    }
                    (None, Some(c)) => {
                        code.push_str(&rest[..c]);
                        break;
                    }
                    (Some(b), _) => {
                        code.push_str(&rest[..b]);
                        rest = &rest[b + 2..];
                        in_block = true;
                    }
                    (None, None) => {
                        code.push_str(rest);
                        break;
                    }
                }
            }
        }
        code.push('\n');
    }
    code
}

/// `code` without each `#[cfg(...test...)]` module: its attribute line, an
/// out-of-line `mod name;`, or the brace-balanced body of an inline module.
/// Panics when an inline test module never closes, so the scan cannot drop
/// the rest of a file.
fn without_test_modules(code: &str) -> String {
    let lines: Vec<&str> = code.lines().collect();
    let mut kept = String::new();
    let mut index = 0;
    while index < lines.len() {
        let attribute = lines[index].trim();
        let test_module = attribute.starts_with("#[cfg(")
            && attribute.contains("test")
            && !attribute.starts_with("#[cfg(any(")
            && lines
                .get(index + 1)
                .is_some_and(|line| line.trim_start().starts_with("mod "));
        if test_module {
            index = test_module_end(&lines, index + 1) + 1;
            continue;
        }
        kept.push_str(lines[index]);
        kept.push('\n');
        index += 1;
    }
    kept
}

/// The index of the line that ends the module declared on `lines[start]`.
/// Braces inside comments and string and character literals do not count.
fn test_module_end(lines: &[&str], start: usize) -> usize {
    let mut depth = 0usize;
    let mut opened = false;
    let mut in_string = false;
    let mut in_block = false;
    for (index, line) in lines.iter().enumerate().skip(start) {
        let characters: Vec<char> = line.chars().collect();
        let mut at = 0;
        while at < characters.len() {
            let character = characters[at];
            let next = characters.get(at + 1).copied();
            if in_block {
                if character == '*' && next == Some('/') {
                    in_block = false;
                    at += 1;
                }
            } else if in_string {
                match character {
                    '\\' => at += 1,
                    '"' => in_string = false,
                    _ => {}
                }
            } else {
                match character {
                    '/' if next == Some('/') => break,
                    '/' if next == Some('*') => {
                        in_block = true;
                        at += 1;
                    }
                    '"' => in_string = true,
                    '\'' if characters.get(at + 2) == Some(&'\'') => at += 2,
                    '\'' if next == Some('\\') => {
                        while at + 1 < characters.len() && characters[at + 1] != '\'' {
                            at += 1;
                        }
                        at += 1;
                    }
                    ';' if !opened => return index,
                    '{' => {
                        depth += 1;
                        opened = true;
                    }
                    '}' => {
                        depth = depth.checked_sub(1).unwrap_or_else(|| {
                            panic!("unbalanced braces in the test module at line {}", start + 1)
                        });
                        if depth == 0 {
                            return index;
                        }
                    }
                    _ => {}
                }
            }
            at += 1;
        }
    }
    panic!("the test module at line {} never closes", start + 1);
}

/// Device allocation and deallocation entry points of the CUDA runtime and
/// driver named in `code`.
fn device_allocator_calls(code: &str) -> Vec<String> {
    const EXACT: &[&str] = &[
        "cudaMalloc",
        "cudaMallocAsync",
        "cudaMallocFromPoolAsync",
        "cudaMallocManaged",
        "cudaMallocPitch",
        "cudaMalloc3D",
        "cudaMallocArray",
        "cudaMalloc3DArray",
        "cudaMallocMipmappedArray",
        "cudaFree",
        "cudaFreeAsync",
        "cudaFreeArray",
        "cudaFreeMipmappedArray",
        "cuMemCreate",
        "cuMemMap",
    ];
    code.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .filter(|token| {
            EXACT.contains(token)
                || ["cuMemAlloc", "cuMemFree"]
                    .iter()
                    .any(|prefix| token.starts_with(prefix) && !token.starts_with("cuMemAllocHost"))
        })
        .map(str::to_owned)
        .collect()
}

#[test]
fn device_memory_has_one_allocation_owner() {
    let root = repository_root();
    let owner = root.join("kernels/cuda/resources/device_memory.cu");
    let mut pending = vec![root.join("kernels"), root.join("src"), root.join("include")];
    let mut scanned = 0;
    let mut offenders = Vec::new();
    while let Some(directory) = pending.pop() {
        for entry in fs::read_dir(directory).expect("read source directory") {
            let path = entry.expect("read source entry").path();
            if path.is_dir() {
                pending.push(path);
                continue;
            }
            let extension = path.extension().and_then(|value| value.to_str());
            if !matches!(
                extension,
                Some("cu" | "cuh" | "h" | "hpp" | "cpp" | "c" | "rs")
            ) {
                continue;
            }
            scanned += 1;
            let source = fs::read_to_string(&path).expect("read source");
            let calls = device_allocator_calls(&production_code(&source, extension == Some("rs")));
            if path == owner {
                assert!(
                    calls.iter().any(|call| call == "cudaMalloc")
                        && calls.iter().any(|call| call == "cudaFree"),
                    "the allocation owner no longer holds the built-in allocator"
                );
            } else if !calls.is_empty() {
                offenders.push(format!("{}: {}", path.display(), calls.join(", ")));
            }
        }
    }
    assert!(scanned > 50, "scanned only {scanned} source files");
    assert!(
        offenders.is_empty(),
        "device memory is allocated outside kernels/cuda/resources/device_memory.cu, \
         which serves every caller device resource:\n{}",
        offenders.join("\n")
    );
}

#[test]
fn allocation_owner_scan_recognizes_calls_and_skips_comments_and_tests() {
    let code = production_code(
        "void* p; cudaMallocAsync(&p, 1, s); // cudaMalloc\n/* cuMemAlloc_v2 */ cuMemFree_v2(p);\ncudaMallocHost(&p, 1);\n",
        false,
    );
    assert_eq!(
        device_allocator_calls(&code),
        ["cudaMallocAsync", "cuMemFree_v2"]
    );
    let rust = production_code(
        "fn f() { cudaMalloc(); }\n#[cfg(all(test, feature = \"cuda\"))]\nmod tests {\n fn g() { cudaFree(); }\n}\n",
        true,
    );
    assert_eq!(device_allocator_calls(&rust), ["cudaMalloc"]);
    let after_tests = production_code(
        "#[cfg(test)]\nmod tests {\n fn g() { let s = \"}//\"; let c = '{'; cudaFree(); }\n\
         // }\n /* } */\n}\nfn h() { cudaMallocAsync(); }\n#[cfg(test)]\nmod more;\n\
         fn k() { cuMemAlloc_v2(); }\n",
        true,
    );
    assert_eq!(
        device_allocator_calls(&after_tests),
        ["cudaMallocAsync", "cuMemAlloc_v2"]
    );
}

#[test]
fn allocation_owner_scan_fails_on_an_unclosed_test_module() {
    let unclosed = std::panic::catch_unwind(|| {
        production_code("#[cfg(test)]\nmod tests {\n fn g() {}\n", true)
    });
    assert!(
        unclosed.is_err(),
        "an unclosed test module hid the rest of the file"
    );
}
