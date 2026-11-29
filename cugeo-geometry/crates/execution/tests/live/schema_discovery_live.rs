// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

use sha2::{Digest, Sha256};
use std::{fs, io::Read, path::Path, process::Command};

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY, SPATIALBENCH_TRIP_PARQUET; run tools/live_tests.py"]
fn schema_export_checks_real_sources_and_rejects_drift() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let trip = std::env::var_os("SPATIALBENCH_TRIP_PARQUET").unwrap();
    let trip = Path::new(&trip);
    let dataset = if trip.is_file() {
        trip.parent().unwrap()
    } else {
        trip
    };
    let dataset = dataset.parent().unwrap();
    let mut tables = serde_json::Map::new();
    for name in ["building", "customer", "driver", "trip", "vehicle", "zone"] {
        let mut shards: Vec<_> = fs::read_dir(dataset.join(name))
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .filter(|path| {
                path.extension()
                    .is_some_and(|extension| extension == "parquet")
            })
            .collect();
        shards.sort();
        tables.insert(
            name.into(),
            serde_json::json!(shards.first().expect("source needs a Parquet shard")),
        );
    }
    let temp = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("schema-discovery-{}", std::process::id()));
    fs::create_dir_all(temp.parent().unwrap()).unwrap();
    fs::create_dir(&temp).unwrap();
    let sources = temp.join("sources.json");
    let source =
        serde_json::json!({"identity": "SpatialBench schema boundary controls", "tables": tables});
    fs::write(&sources, serde_json::to_vec(&source).unwrap()).unwrap();
    let expected = temp.join("schema.json");
    let manifest = temp.join("manifest.json");
    let invoke = |mode: &str, success: bool| {
        let output = Command::new("cargo")
            .current_dir(&root)
            .args([
                "run",
                "--release",
                "--locked",
                "-p",
                "cugeo-geometry-execution",
                "--features",
                "cudf-request",
                "--example",
                "discover_sql_schema",
                "--",
                mode,
                "--sources",
            ])
            .arg(&sources)
            .arg("--expected")
            .arg(&expected)
            .arg("--manifest")
            .arg(&manifest)
            .output()
            .unwrap();
        assert_eq!(
            output.status.code(),
            Some(if success { 0 } else { 1 }),
            "{mode}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
    };
    invoke("generate", true);
    let schema = fs::read(&expected).unwrap();
    let provenance = fs::read(&manifest).unwrap();
    let generated: serde_json::Value = serde_json::from_slice(&provenance).unwrap();
    let hash = |path: &Path| {
        let mut file = fs::File::open(path).unwrap();
        let mut digest = Sha256::new();
        let mut buffer = [0; 65536];
        loop {
            let count = file.read(&mut buffer).unwrap();
            if count == 0 {
                break;
            }
            digest.update(&buffer[..count]);
        }
        format!("{:x}", digest.finalize())
    };
    for (name, path) in source["tables"].as_object().unwrap() {
        assert_eq!(
            generated["input_sha256"][name],
            hash(Path::new(path.as_str().unwrap())),
            "{name}"
        );
    }
    let generator = root.join("crates/execution/examples/discover_sql_schema.rs");
    let library = std::env::var_os("CUGEO_GEOMETRY_CUDF_LIBRARY").unwrap();
    for (field, path) in [
        ("schema_sha256", expected.as_path()),
        ("generator_sha256", generator.as_path()),
        ("native_library_sha256", Path::new(&library)),
    ] {
        assert_eq!(generated[field], hash(path), "{field}");
    }
    let pinned: serde_json::Value = serde_json::from_slice(
        &fs::read(root.join("tools/spatialbench_generalization/schema.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&schema).unwrap(),
        pinned
    );
    invoke("check", true);
    fs::write(&manifest, b"{}").unwrap();
    invoke("check", false);
    assert_eq!(fs::read(&manifest).unwrap(), b"{}");
    fs::write(&manifest, &provenance).unwrap();
    let mut changed = pinned.clone();
    let nullable = changed[0]["columns"][0]["value_type"]["nullable"]
        .as_bool()
        .unwrap();
    changed[0]["columns"][0]["value_type"]["nullable"] = serde_json::json!(!nullable);
    let changed = serde_json::to_vec(&changed).unwrap();
    fs::write(&expected, &changed).unwrap();
    invoke("check", false);
    assert_eq!(fs::read(&expected).unwrap(), changed);
    fs::write(&expected, &schema).unwrap();
    let mut extra = pinned.clone();
    extra[0]["unexpected"] = serde_json::json!(true);
    fs::write(&expected, serde_json::to_vec(&extra).unwrap()).unwrap();
    invoke("check", false);
    fs::write(&expected, &schema).unwrap();
    let mut missing = source["tables"].clone();
    *missing
        .as_object_mut()
        .unwrap()
        .values_mut()
        .next()
        .unwrap() = serde_json::json!(temp.join("absent.parquet"));
    let empty = temp.join("empty.parquet");
    fs::write(&empty, []).unwrap();
    let mut empty_file = source["tables"].clone();
    *empty_file
        .as_object_mut()
        .unwrap()
        .values_mut()
        .next()
        .unwrap() = serde_json::json!(empty);
    for tables in [serde_json::json!({}), missing, empty_file] {
        fs::write(
            &sources,
            serde_json::to_vec(
                &serde_json::json!({"identity": source["identity"], "tables": tables}),
            )
            .unwrap(),
        )
        .unwrap();
        invoke("check", false);
        invoke("generate", false);
        assert_eq!(fs::read(&expected).unwrap(), schema);
        assert_eq!(fs::read(&manifest).unwrap(), provenance);
    }
    fs::write(&sources, serde_json::to_vec(&source).unwrap()).unwrap();
    invoke("check", true);
    assert_eq!(fs::read(&expected).unwrap(), schema);
    assert_eq!(fs::read(&manifest).unwrap(), provenance);
    fs::remove_dir_all(temp).unwrap();
}
