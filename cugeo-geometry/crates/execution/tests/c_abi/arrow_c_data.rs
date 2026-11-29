// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "arrow-c-data")]

use cugeo_geometry_execution::data::arrow::*;
use std::{
    collections::BTreeMap,
    fs,
    mem::{align_of, offset_of, size_of},
    path::Path,
    process::Command,
    time::{SystemTime, UNIX_EPOCH},
};

#[test]
fn c_and_cpp_arrow_layouts_match_rust() {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let root = manifest.parent().unwrap().parent().unwrap();
    let source = root.join("backends/cudf/descriptor-tests/arrow_layout_probe.c");
    let include = root.join("backends/cudf/include");
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let temporary = std::env::temp_dir().join(format!(
        "cugeo_geometry_cudf-arrow-layout-{}-{nonce}",
        std::process::id()
    ));
    fs::create_dir(&temporary).unwrap();
    let c_binary = temporary.join("probe-c");
    let cpp_binary = temporary.join("probe-cpp");
    compile_probe(
        "cc",
        &["-std=c99", "-pedantic-errors"],
        &source,
        &include,
        &c_binary,
    );
    compile_probe(
        "c++",
        &["-x", "c++", "-std=c++17", "-pedantic-errors"],
        &source,
        &include,
        &cpp_binary,
    );
    let c = run_probe(&c_binary);
    assert_eq!(c, run_probe(&cpp_binary));
    assert_eq!(c, rust_layout());
    fs::remove_dir_all(temporary).unwrap();
}

fn compile_probe(compiler: &str, flags: &[&str], source: &Path, include: &Path, output: &Path) {
    let status = Command::new(compiler)
        .args(flags)
        .args(["-Wall", "-Wextra", "-Werror", "-I"])
        .arg(include)
        .arg(source)
        .arg("-o")
        .arg(output)
        .status()
        .unwrap();
    assert!(status.success());
}

fn run_probe(binary: &Path) -> BTreeMap<String, usize> {
    let output = Command::new(binary).output().unwrap();
    assert!(output.status.success());
    String::from_utf8(output.stdout)
        .unwrap()
        .lines()
        .flat_map(|line| {
            let fields = line.split_whitespace().collect::<Vec<_>>();
            match fields.as_slice() {
                ["S", name, size, alignment] => vec![
                    (format!("{name}.size"), size.parse().unwrap()),
                    (format!("{name}.align"), alignment.parse().unwrap()),
                ],
                ["F", name, field, offset] => {
                    vec![(format!("{name}.{field}"), offset.parse().unwrap())]
                }
                _ => panic!("unexpected line: {line}"),
            }
        })
        .collect()
}

macro_rules! layout {
    ($map:ident, $name:literal, $ty:ty, [$($field:ident),* $(,)?]) => {{
        $map.insert(format!("{}.size", $name), size_of::<$ty>());
        $map.insert(format!("{}.align", $name), align_of::<$ty>());
        $($map.insert(format!("{}.{}", $name, stringify!($field)), offset_of!($ty, $field));)*
    }};
}

fn rust_layout() -> BTreeMap<String, usize> {
    let mut values = BTreeMap::new();
    layout!(
        values,
        "ArrowSchema",
        ArrowSchema,
        [
            format,
            name,
            metadata,
            flags,
            n_children,
            children,
            dictionary,
            release,
            private_data
        ]
    );
    layout!(
        values,
        "ArrowArray",
        ArrowArray,
        [
            length,
            null_count,
            offset,
            n_buffers,
            n_children,
            buffers,
            children,
            dictionary,
            release,
            private_data
        ]
    );
    layout!(
        values,
        "ArrowDeviceArray",
        ArrowDeviceArray,
        [array, device_id, device_type, sync_event, reserved]
    );
    values
}
