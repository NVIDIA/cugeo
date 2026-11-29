// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]
//! Schema/SRID facts are independent stored SQL captures in fixtures/geojson-discovery.

use cugeo_geometry_execution::{
    data::c_abi::CUGEO_GEOMETRY_CUDF_IO_ERROR,
    file_query::FileQueryRuntime,
    grouped_request::GroupedRequestLimits,
    native_grouped_request::{
        NativeFileCatalogDiscovery, NativeGroupedContext, NativeGroupedRequestError,
        NativeGroupedRequestRuntime, NativeGroupedResources, NativeGroupedRuntimeConfig,
    },
    source::{FileRelation, FileSource, LocalFileCatalog, LocalFileFormat},
};
use cugeo_geometry_plan::{DataType, ValueType};
use std::path::{Path, PathBuf};

fn fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/geojson-discovery")
}

fn manifest() -> serde_json::Value {
    serde_json::from_str(&std::fs::read_to_string(fixture_dir().join("manifest.json")).unwrap())
        .unwrap()
}

fn entries<'a>(manifest: &'a serde_json::Value, list: &str) -> &'a [serde_json::Value] {
    let entries = manifest[list].as_array().unwrap();
    assert!(!entries.is_empty(), "the manifest lists no {list}");
    entries
}

fn load_runtime() -> NativeGroupedRequestRuntime {
    let library = PathBuf::from(std::env::var_os("CUGEO_GEOMETRY_CUDF_LIBRARY").unwrap());
    let config = NativeGroupedRuntimeConfig::new(NativeGroupedResources::phase4_development());
    // SAFETY: the live gate supplies one exact built image from this source tree.
    unsafe { NativeGroupedRequestRuntime::load(library, config) }.unwrap()
}

/// `path` as `relation`, its reader named by `format` or, when `format`
/// is `None`, chosen by its extension.
fn insert(files: &mut LocalFileCatalog, relation: &str, path: &Path, format: Option<&str>) {
    files
        .insert_file_source(
            "public",
            relation,
            FileSource {
                path: path.to_owned(),
                format: format.map(str::to_owned),
                options: Default::default(),
            },
        )
        .unwrap();
}

/// `path` as relation `features`, its reader chosen by its extension, which
/// must select the manifest's `format`.
fn catalog(path: &Path, format: &str) -> LocalFileCatalog {
    assert_eq!(
        LocalFileFormat::resolve(path, None).unwrap(),
        LocalFileFormat::resolve(path, Some(format)).unwrap(),
        "{}",
        path.display()
    );
    let mut files = LocalFileCatalog::new();
    insert(&mut files, "features", path, None);
    files
}

fn discover_in(
    runtime: &mut NativeGroupedRequestRuntime,
    context: &mut NativeGroupedContext,
    files: &LocalFileCatalog,
) -> Result<NativeFileCatalogDiscovery, NativeGroupedRequestError> {
    runtime.discover_local_file_catalog_in(
        context,
        cugeo_geometry_execution::file_query::sql_source_assignments(files).unwrap(),
    )
}

fn expected_type(name: &str) -> ValueType {
    match name {
        "bigint" => ValueType::int64(true),
        "double precision" => ValueType::float64(true),
        "text" => ValueType::text(true),
        "boolean" => ValueType::boolean(true),
        "bytea" => {
            let mut geometry =
                cugeo_geometry_plan::GeometryType::planar(cugeo_geometry_plan::Family::all());
            geometry.axes = [
                cugeo_geometry_plan::Axes::XY,
                cugeo_geometry_plan::Axes::XYZ,
            ]
            .into();
            geometry
                .properties
                .iter_mut()
                .find(|property| property.id == "spatial:crs")
                .unwrap()
                .value = cugeo_geometry_plan::PropertyState::Uniform(Some(
                cugeo_geometry_plan::PropertyValue::Crs(cugeo_geometry_plan::Crs::Opaque {
                    producer: "postgis:srid".into(),
                    identity: "4326".into(),
                }),
            ));
            ValueType {
                data: DataType::Geometry(geometry),
                nullable: true,
            }
        }
        other => panic!("the manifest names type {other}"),
    }
}

/// Every document is a relation of one catalog, named as the document, so
/// each relation must reach its own source.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn geojson_documents_discover_the_reader_columns_rows_and_srid() {
    let manifest = manifest();
    let documents = entries(&manifest, "documents");
    // The Feature counts below cover NULL and EMPTY geometries only while the
    // fixture holds some.
    for fact in ["null_geometries", "empty_geometries"] {
        assert!(
            documents
                .iter()
                .any(|document| document[fact].as_u64() > Some(0)),
            "no fixture document has {fact}"
        );
    }
    let mut files = LocalFileCatalog::new();
    for document in documents {
        let path = fixture_dir().join(document["file"].as_str().unwrap());
        let format = document["format"].as_str().unwrap();
        assert_eq!(
            LocalFileFormat::resolve(&path, None).unwrap(),
            LocalFileFormat::resolve(&path, Some(format)).unwrap(),
            "{}",
            path.display()
        );
        insert(&mut files, document["name"].as_str().unwrap(), &path, None);
    }
    let mut runtime = load_runtime();
    let discovered = runtime
        .discover_local_file_catalog(
            cugeo_geometry_execution::file_query::sql_source_assignments(&files).unwrap(),
            GroupedRequestLimits::default(),
        )
        .unwrap();
    assert_eq!(discovered.declarations().len(), documents.len());
    let (_, sql_relations) = cugeo_geometry_execution::file_query::install_sql_sources(
        &discovered,
        cugeo_geometry_sql::SqlCatalog::default(),
    )
    .unwrap();
    for document in documents {
        let name = document["name"].as_str().unwrap();
        let relation = discovered
            .declarations()
            .iter()
            .find(|relation| relation.name == name)
            .unwrap_or_else(|| panic!("{name}: no discovered relation"));
        let columns = &relation.fields;
        let sql_relation = sql_relations
            .iter()
            .find(|relation| relation.input == name)
            .unwrap();
        let expected = document["columns"].as_array().unwrap();
        assert_eq!(
            columns
                .iter()
                .map(|column| column.name.as_str())
                .collect::<Vec<_>>(),
            expected
                .iter()
                .map(|column| column[0].as_str().unwrap())
                .collect::<Vec<_>>(),
            "{name}: column names in reader order"
        );
        for (column, expected) in columns.iter().zip(expected) {
            let base = match expected[1].as_str().unwrap() {
                "bigint" => Some("int8"),
                "double precision" => Some("float8"),
                "text" => Some("text"),
                "boolean" => Some("bool"),
                "bytea" => Some("geometry"),
                "opaque" => None,
                other => panic!("the reference names type {other}"),
            };
            assert_eq!(
                sql_relation.source_types.get(&column.name),
                base.map(|name| cugeo_geometry_sql::SqlTypeKey::new(
                    if name == "geometry" {
                        "public"
                    } else {
                        "pg_catalog"
                    },
                    name
                ))
                .as_ref()
            );
            match expected[1].as_str().unwrap() {
                // A type conflict: queryable source, unprojectable column.
                "opaque" => assert!(
                    matches!(column.value_type.data, DataType::Opaque { .. })
                        && column.value_type.nullable,
                    "{name}.{}: {:?}",
                    column.name,
                    column.value_type
                ),
                other => assert_eq!(
                    column.value_type,
                    expected_type(other),
                    "{name}.{}",
                    column.name
                ),
            }
        }
        assert_eq!(
            discovered
                .bound_catalog()
                .get(&cugeo_geometry_execution::data::InputId::try_new(name).unwrap())
                .map(|source| source.row_count()),
            Some(Some(document["rows"].as_u64().unwrap())),
            "{name}: Feature count"
        );
        let geometry = (name.to_owned(), "geometry".to_owned());
        assert_eq!(
            discovered.geometry_srids().get(&geometry),
            Some(&(document["srid"].as_i64().unwrap() as i32)),
            "{name}: geometry SRID"
        );
        // Families are decided per Feature at decode, never declared.
        assert!(
            !discovered.geometry_hints().contains_key(&geometry),
            "{name}"
        );
        assert!(
            !discovered.observed_families().contains_key(&geometry),
            "{name}"
        );
    }
    assert_eq!(discovered.geometry_srids().len(), documents.len());
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn malformed_and_missing_geojson_fail_discovery_with_a_native_io_error() {
    let manifest = manifest();
    let mut cases = entries(&manifest, "malformed")
        .iter()
        .map(|case| {
            (
                case["name"].as_str().unwrap().to_owned(),
                fixture_dir().join(case["file"].as_str().unwrap()),
                case["format"].as_str().unwrap().to_owned(),
            )
        })
        .collect::<Vec<_>>();
    let absent = fixture_dir().join("absent.geojson");
    assert!(!absent.exists());
    cases.push(("absent".to_owned(), absent, "geojson".to_owned()));
    let mut runtime = load_runtime();
    let mut context = runtime
        .create_context(GroupedRequestLimits::default())
        .unwrap();
    for (name, path, format) in cases {
        let error = match discover_in(&mut runtime, &mut context, &catalog(&path, &format)) {
            Ok(discovered) => panic!(
                "{name}: discovery succeeded with columns {:?}",
                discovered.declarations()[0].fields
            ),
            Err(error) => error,
        };
        assert_eq!(
            (error.operation(), error.status()),
            (
                "cugeo_geometry_cudf_geojson_source_open",
                Some(CUGEO_GEOMETRY_CUDF_IO_ERROR)
            ),
            "{name}: {error}"
        );
    }
    // The context stays usable after the failed opens.
    let manifest_documents = entries(&manifest, "documents");
    let first = &manifest_documents[0];
    let path = fixture_dir().join(first["file"].as_str().unwrap());
    discover_in(
        &mut runtime,
        &mut context,
        &catalog(&path, first["format"].as_str().unwrap()),
    )
    .unwrap();
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn a_discovered_geojson_source_stays_open_until_its_context_releases_sources() {
    let manifest = manifest();
    let document = &entries(&manifest, "documents")[0];
    let directory =
        std::env::temp_dir().join(format!("cugeo-geojson-discovery-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    let file = document["file"].as_str().unwrap();
    let path = directory.join(file);
    std::fs::copy(fixture_dir().join(file), &path).unwrap();
    let files = catalog(&path, document["format"].as_str().unwrap());
    let features = FileRelation::new("features").unwrap();
    let rows = Some(Some(document["rows"].as_u64().unwrap()));

    let mut runtime = load_runtime();
    let mut context = runtime
        .create_context(GroupedRequestLimits::default())
        .unwrap();
    let first = discover_in(&mut runtime, &mut context, &files).unwrap();
    assert_eq!(
        first
            .bound_catalog()
            .get(&cugeo_geometry_execution::data::InputId::try_new(features.name()).unwrap())
            .map(|source| source.row_count()),
        rows
    );
    // The context keeps the opened source with its resident document: a
    // second discovery through it reads no file.
    std::fs::remove_file(&path).unwrap();
    let again = discover_in(&mut runtime, &mut context, &files).unwrap();
    assert_eq!(
        again
            .bound_catalog()
            .get(&cugeo_geometry_execution::data::InputId::try_new(features.name()).unwrap())
            .map(|source| source.row_count()),
        rows
    );
    assert_eq!(again.declarations(), first.declarations());
    // A source is keyed by path and format: the same path read as a sequence
    // is another source, opened afresh (and the file is gone).
    let mut as_sequence = LocalFileCatalog::new();
    insert(&mut as_sequence, "features", &path, Some("geojsonseq"));
    let error = discover_in(&mut runtime, &mut context, &as_sequence)
        .err()
        .expect("a removed file read as another format was discovered");
    assert_eq!(
        (error.operation(), error.status()),
        (
            "cugeo_geometry_cudf_geojson_source_open",
            Some(CUGEO_GEOMETRY_CUDF_IO_ERROR)
        )
    );
    // Released sources are opened afresh, from the file as it is then.
    context.release_sources();
    let error = discover_in(&mut runtime, &mut context, &files)
        .err()
        .expect("a released source whose file is gone was discovered");
    assert_eq!(
        (error.operation(), error.status()),
        (
            "cugeo_geometry_cudf_geojson_source_open",
            Some(CUGEO_GEOMETRY_CUDF_IO_ERROR)
        )
    );
    std::fs::remove_dir_all(&directory).unwrap();
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn geojson_projected_rows_preserve_postgis_empty_members() {
    use cugeo_geometry_execution::query_cli::{
        execute_local_file_query, write_tsv, LocalFileQueryRequest, NativeQueryBootstrap,
    };
    let captured = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../backends/cuda/tests/geometry/fixtures/empty-members-oracle.tsv");
    let text = std::fs::read_to_string(captured).unwrap();
    let rows = text
        .lines()
        .skip(1)
        .map(|line| line.split('\t').collect::<Vec<_>>())
        .filter(|row| !row[0].ends_with("-every"))
        .collect::<Vec<_>>();
    assert!(!rows.is_empty());
    let mut features = Vec::new();
    let mut expected = String::new();
    for (id, row) in rows.iter().enumerate() {
        features.push(
            serde_json::json!({"type": "Feature", "properties": {"key": id, "label": row[0]},
            "geometry": serde_json::from_str::<serde_json::Value>(row[3]).unwrap()}),
        );
        let root_type = u32::from_str_radix(&row[2][2..4], 16).unwrap() | 0x20000000;
        use std::fmt::Write;
        let mut type_hex = String::new();
        for byte in root_type.to_le_bytes() {
            write!(type_hex, "{byte:02X}").unwrap();
        }
        writeln!(
            expected,
            "{id}\t{}\t01{type_hex}E6100000{}",
            row[0],
            row[2][10..].to_uppercase()
        )
        .unwrap();
    }
    features.push(features[0].clone());
    let duplicate = expected.lines().next().unwrap().to_owned();
    expected.push_str(&duplicate);
    expected.push_str("\n99\t\\N\t\\N\n");
    features.push(serde_json::json!({"type": "Feature", "properties": {"key": 99, "label": null}, "geometry": null}));
    let directory =
        std::env::temp_dir().join(format!("cugeo-geojson-projected-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    for (suffix, content) in [
        (
            "geojson",
            serde_json::json!({"type": "FeatureCollection", "features": features}).to_string(),
        ),
        (
            "geojsonl",
            features
                .iter()
                .map(serde_json::Value::to_string)
                .collect::<Vec<_>>()
                .join("\n"),
        ),
    ] {
        let path = directory.join(format!("members.{suffix}"));
        std::fs::write(&path, content).unwrap();
        let mut files = LocalFileCatalog::new();
        files.insert_file("members", path).unwrap();
        let request = LocalFileQueryRequest {
            sql: "SELECT key, label, ST_GeomFromWKB(geometry) AS g FROM members".to_owned(),
            sql_path: directory.join("query.sql"),
            file_catalog: files,
        };
        let result = execute_local_file_query(&request, &bootstrap).unwrap();
        let mut output = Vec::new();
        write_tsv(&result, &mut output).unwrap();
        let output = String::from_utf8(output).unwrap();
        let mut got = output.lines().skip(1).collect::<Vec<_>>();
        let mut want = expected.lines().collect::<Vec<_>>();
        got.sort_unstable();
        want.sort_unstable();
        assert_eq!(got, want, "{suffix}");
    }
    std::fs::remove_dir_all(directory).unwrap();
}
