// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Generator/check for SQL declarations and schema-manifest.json from native file discovery.

use cugeo_geometry_execution::{
    grouped_request::GroupedRequestLimits,
    native_grouped_request::{
        NativeGroupedRequestRuntime, NativeGroupedResources, NativeGroupedRuntimeConfig,
    },
    source::LocalFileCatalog,
};
use cugeo_geometry_sql::{SqlCatalog, SqlRelationSchema};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, error::Error, fs, io::Read, path::Path};

const ENTRY: &str = "cugeo-geometry/crates/execution/examples/discover_sql_schema.rs";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Sources {
    identity: String,
    tables: BTreeMap<String, String>,
}

fn hash(path: &Path) -> Result<String, Box<dyn Error>> {
    let mut file = fs::File::open(path)?;
    let mut digest = Sha256::new();
    let mut buffer = [0; 65536];
    loop {
        let count = file.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        digest.update(&buffer[..count]);
    }
    Ok(format!("{:x}", digest.finalize()))
}

fn pretty(value: &impl Serialize) -> Result<Vec<u8>, serde_json::Error> {
    let mut bytes = serde_json::to_vec_pretty(value)?;
    bytes.push(b'\n');
    Ok(bytes)
}

fn declarations(relations: &[SqlRelationSchema]) -> Result<Vec<u8>, Box<dyn Error>> {
    if relations.is_empty() || relations.iter().any(|relation| relation.columns.is_empty()) {
        return Err("discovery returned no relations or an empty relation".into());
    }
    Ok(pretty(&relations)?)
}

fn compare(expected: &Path, actual: &[u8]) -> Result<(), Box<dyn Error>> {
    let records: serde_json::Value = serde_json::from_slice(&fs::read(expected)?)?;
    if records != serde_json::from_slice::<serde_json::Value>(actual)? {
        return Err(format!("discovered declarations differ from {}", expected.display()).into());
    }
    Ok(())
}

fn run() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args().skip(1);
    let mode = args.next().ok_or("expected generate or check")?;
    if !matches!(mode.as_str(), "generate" | "check") {
        return Err("expected generate or check".into());
    }
    let mut options = BTreeMap::new();
    while let Some(key) = args.next() {
        if !matches!(key.as_str(), "--sources" | "--expected" | "--manifest") {
            return Err(format!("unknown option {key}").into());
        }
        let value = args.next().ok_or("option needs a value")?;
        if options.insert(key, value).is_some() {
            return Err("duplicate option".into());
        }
    }
    let required = |name: &str| options.get(name).ok_or_else(|| format!("missing {name}"));
    let expected = Path::new(required("--expected")?);
    let manifest = Path::new(required("--manifest")?);
    let sources: Sources = serde_json::from_slice(&fs::read(required("--sources")?)?)?;
    if sources.identity.trim().is_empty() || expected == manifest {
        return Err("source identity must be nonempty; output paths must differ".into());
    }
    let mut files = LocalFileCatalog::new();
    let mut inputs = BTreeMap::new();
    for (relation, path) in &sources.tables {
        let path = Path::new(path);
        // A mapping names a concrete file so its hash identifies exactly the input discovered.
        if !path.is_file() || fs::metadata(path)?.len() == 0 {
            return Err(format!("source {relation} must name a nonempty file").into());
        }
        inputs.insert(relation.clone(), hash(path)?);
        files.insert_file(relation, path)?;
    }
    let library = std::env::var_os("CUGEO_GEOMETRY_CUDF_LIBRARY")
        .ok_or("CUGEO_GEOMETRY_CUDF_LIBRARY must name the trusted isolated native build")?;
    let library_hash = hash(Path::new(&library))?;
    // SAFETY: the developer supplies the trusted ABI-compatible image and dependencies.
    let image = unsafe { NativeGroupedRequestRuntime::preload(&library) }?;
    let identity = image.build_identity()?;
    let mut config = NativeGroupedRuntimeConfig::new(NativeGroupedResources::phase4_development());
    config.expected_backend_digest = Some(identity.complete_backend_digest);
    // SAFETY: the preloaded image and its dependencies remain unchanged through discovery.
    let mut runtime = unsafe { NativeGroupedRequestRuntime::load(&library, config) }?;
    let discovered = runtime.discover_local_file_catalog(
        cugeo_geometry_execution::file_query::sql_source_assignments(&files)?,
        GroupedRequestLimits::default(),
    )?;
    let (_, records) = cugeo_geometry_execution::file_query::install_sql_sources(
        &discovered,
        SqlCatalog::default(),
    )?;
    let output = declarations(&records)?;
    if records.len() != sources.tables.len() {
        return Err("discovery did not return every configured source".into());
    }
    let provenance = serde_json::json!({
        "generator": ENTRY,
        "generator_sha256": format!("{:x}", Sha256::digest(include_bytes!("discover_sql_schema.rs"))),
        "source_identity": sources.identity,
        "input_sha256": inputs,
        "native_build_identity": identity,
        "native_library_sha256": library_hash,
        "schema_sha256": format!("{:x}", Sha256::digest(&output)),
    });
    if mode == "check" {
        compare(expected, &output)?;
        let recorded: serde_json::Value = serde_json::from_slice(&fs::read(manifest)?)?;
        if recorded != provenance {
            return Err("schema provenance differs".into());
        }
        println!(
            "checked {} relations, {} columns",
            records.len(),
            records.iter().map(|r| r.columns.len()).sum::<usize>()
        );
    } else {
        fs::write(expected, &output)?;
        fs::write(manifest, pretty(&provenance)?)?;
        println!("generated declarations and provenance; run check to validate");
    }
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("{error}");
        std::process::exit(1);
    }
}
