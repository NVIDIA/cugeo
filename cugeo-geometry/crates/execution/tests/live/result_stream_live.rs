// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

//! Results delivered in batches (`FileQueryAdapter::execute_stream_in_context`)
//! through the native runtime on the GPU, over the `materialized-joins`
//! fixture (rectangles and Points with NULL and EMPTY rows, duplicate
//! geometries and duplicate matches).
//!
//! The KNN join over a pair join's Points against its pinned reference
//! result (a bag, its distances within the distance band of
//! `distance_band.rs`), delivered as one row per batch and as the plan's batches;
//! a LEFT spatial join and the same join under ORDER BY, streamed, against
//! the whole result of the same query (as a bag and as a sequence); an
//! aggregate that does not stream, delivered whole as one batch; and a
//! session's chunked read (`QuerySession::execute_chunked`), whose chunks
//! all have the Arrow schema fixed before the first, a geometry column the
//! plan proves a family or its Multi family published as ISO WKB under
//! `auto`. Does not
//! own: the native stream's own oracle, memory bounds and failures
//! (`backends/cudf` `live_result_stream_test.cpp`), the shape
//! decision (`cugeo-geometry-cases` `stage_admission_oracle.rs`) or retries and
//! release order (`file_query_adapter/result_streams.rs`).

use crate::distance_band::{canonical, Band};
use cugeo_geometry_execution::{
    data::arrow::ArrowSchema,
    file_query::{FileQueryAdapter, FileQueryConfig, FileQueryRuntime, ResultGeometryEncoding},
    grouped_request::{GroupedHostResult, GroupedRequestLimits},
    native_grouped_request::{
        HostResultTable, HostResultValues, NativeFileCatalogDiscovery, NativeGroupedRequestRuntime,
        NativeGroupedResources, NativeGroupedRuntimeConfig,
    },
    query_cli::{write_tsv, NativeQueryBootstrap, QuerySession, SessionMemory},
    source::LocalFileCatalog,
};
use cugeo_geometry_sql::SqlCatalog;
use std::{collections::BTreeMap, ffi::CStr, fs, path::PathBuf};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/materialized-joins")
}

fn load_runtime() -> NativeGroupedRequestRuntime {
    let library = PathBuf::from(std::env::var_os("CUGEO_GEOMETRY_CUDF_LIBRARY").unwrap());
    let config = NativeGroupedRuntimeConfig::new(NativeGroupedResources::phase4_development());
    // SAFETY: the live gate supplies one exact built image from this source tree.
    unsafe { NativeGroupedRequestRuntime::load(library, config) }.unwrap()
}

/// The adapter over the fixture's tables and the sources it discovered.
struct Fixture {
    adapter: FileQueryAdapter<NativeGroupedRequestRuntime>,
    discovery: NativeFileCatalogDiscovery,
}

fn fixture(declared: bool) -> Fixture {
    let mut runtime = load_runtime();
    let suffix = if declared { "declared" } else { "undeclared" };
    let mut files = LocalFileCatalog::new();
    for table in ["zone", "building", "trip"] {
        files
            .insert_file(table, root().join(format!("{table}-{suffix}.parquet")))
            .unwrap();
    }
    let discovery: NativeFileCatalogDiscovery = runtime
        .discover_local_file_catalog(
            cugeo_geometry_execution::file_query::sql_source_assignments(&files).unwrap(),
            GroupedRequestLimits::default(),
        )
        .unwrap();
    let mut config = FileQueryConfig::new(
        cugeo_geometry_execution::file_query::install_sql_sources(
            &discovery,
            SqlCatalog::default(),
        )
        .unwrap()
        .0,
    );
    config.geometry_hints = discovery.geometry_hints().clone();
    config.observed_families = discovery.observed_families().clone();
    Fixture {
        adapter: FileQueryAdapter::new(runtime, config),
        discovery,
    }
}

/// A host result's rows as TSV lines, Float64 cells (`f` in `types`) as
/// their exact bits.
fn rows(result: &GroupedHostResult, types: &str) -> Vec<Vec<String>> {
    let mut tsv = Vec::new();
    write_tsv(result, &mut tsv).unwrap();
    String::from_utf8(tsv)
        .unwrap()
        .lines()
        .skip(1)
        .map(|line| canonical(line, types))
        .collect()
}

/// What one batched delivery returned.
struct Delivered {
    streams: bool,
    batches: usize,
    rows: Vec<Vec<String>>,
}

fn deliver(fixture: &mut Fixture, sql: &str, types: &str, chunk_read_limit: u64) -> Delivered {
    let adapter = &mut fixture.adapter;
    let mut context = adapter.create_context().unwrap();
    let mut batches = adapter
        .execute_stream_in_context(
            &mut context,
            sql,
            fixture.discovery.bound_catalog(),
            chunk_read_limit,
        )
        .unwrap_or_else(|error| panic!("{sql}: {error}"));
    let fields = batches.fields.clone();
    let streams = batches.streams();
    let mut delivered = Delivered {
        streams,
        batches: 0,
        rows: Vec::new(),
    };
    while let Some(mut batch) = adapter
        .stream_next(&mut batches)
        .unwrap_or_else(|error| panic!("{sql}: {error}"))
    {
        delivered.batches += 1;
        let host = adapter
            .runtime_mut()
            .export_host(&mut batch, &fields)
            .unwrap();
        delivered.rows.extend(rows(&host, types));
        adapter.runtime_mut().release_result(batch);
    }
    adapter.release_stream(batches);
    adapter.runtime_mut().release_context(context);
    delivered
}

fn whole(fixture: &mut Fixture, sql: &str, types: &str) -> Vec<Vec<String>> {
    let result = fixture
        .adapter
        .execute(sql, fixture.discovery.bound_catalog())
        .unwrap_or_else(|error| panic!("{sql}: {error}"));
    rows(&result, types)
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn a_knn_join_over_pairs_streams_the_postgis_rows() {
    let manifest: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(root().join("manifest.json")).unwrap()).unwrap();
    let sql = fs::read_to_string(root().join("knn-target-pairs.sql")).unwrap();
    let mut expected: Vec<_> = fs::read_to_string(root().join("knn-target-pairs.tsv"))
        .unwrap()
        .lines()
        .map(|line| canonical(line, "if"))
        .collect();
    expected.sort();
    assert!(expected.len() > 1, "the fixture has rows to split");
    for declared in [false, true] {
        let name = if declared { "declared" } else { "undeclared" };
        let case = manifest["cases"]
            .as_array()
            .unwrap()
            .iter()
            .find(|case| case["name"] == format!("{name}-knn-target-pairs").as_str())
            .expect("the manifest lists the case");
        let band = Band::of(&manifest, case);
        let mut fixture = fixture(declared);
        for limit in [0, 1] {
            let mut delivered = deliver(&mut fixture, &sql, "if", limit);
            assert!(delivered.streams, "declared {declared} limit {limit}");
            delivered.rows.sort();
            assert!(
                band.rows_match(&delivered.rows, &expected, "if"),
                "declared {declared} limit {limit}: {:?} against {expected:?}",
                delivered.rows
            );
            if limit == 1 {
                // One row per batch: every batch's retained bytes pass 1.
                assert_eq!(delivered.batches, expected.len(), "declared {declared}");
            }
        }
    }
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn streamed_joins_return_the_whole_result_as_a_bag_or_in_order() {
    const LEFT: &str = "SELECT t.t_tripkey, z.z_zonekey FROM trip t LEFT JOIN zone z \
         ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary))";
    let sorted = format!("{LEFT} ORDER BY t.t_tripkey, z.z_zonekey");
    for declared in [false, true] {
        let mut fixture = fixture(declared);
        let mut expected = whole(&mut fixture, LEFT, "ii");
        expected.sort();
        assert!(
            expected.iter().any(|row| row[1] == "\\N"),
            "the LEFT join keeps an unmatched trip: {expected:?}"
        );
        for limit in [0, 1] {
            let mut delivered = deliver(&mut fixture, LEFT, "ii", limit);
            assert!(delivered.streams, "declared {declared} limit {limit}");
            delivered.rows.sort();
            assert_eq!(
                delivered.rows, expected,
                "declared {declared} limit {limit}"
            );
            let ordered_whole = whole(&mut fixture, &sorted, "ii");
            let ordered = deliver(&mut fixture, &sorted, "ii", limit);
            assert!(ordered.streams, "declared {declared} limit {limit}");
            assert_eq!(
                ordered.rows, ordered_whole,
                "declared {declared} limit {limit}"
            );
            if limit == 1 {
                assert_eq!(ordered.batches, ordered_whole.len(), "declared {declared}");
            }
        }
    }
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn an_aggregate_is_delivered_whole_as_one_batch() {
    let sql = fs::read_to_string(root().join("chain-within.sql")).unwrap();
    let expected: Vec<Vec<String>> = fs::read_to_string(root().join("chain-within.tsv"))
        .unwrap()
        .lines()
        .map(|line| line.split('\t').map(str::to_owned).collect())
        .collect();
    let mut fixture = fixture(false);
    let delivered = deliver(&mut fixture, &sql, "ii", 1);
    assert!(!delivered.streams);
    assert_eq!(delivered.batches, 1);
    assert_eq!(delivered.rows, expected);
}

/// `schema`'s format, name, flags and metadata, recursively, without the
/// column owner and version identities each chunk, a result of its own,
/// has; and the `ARROW:extension:name` of each top-level field by name.
fn schema_text(schema: &ArrowSchema) -> (String, BTreeMap<String, String>) {
    fn text(schema: &ArrowSchema, extensions: Option<&mut BTreeMap<String, String>>) -> String {
        // SAFETY: a live exported schema: NUL-terminated strings, metadata in
        // the Arrow C data layout and `n_children` live children.
        unsafe {
            let name = if schema.name.is_null() {
                String::new()
            } else {
                CStr::from_ptr(schema.name).to_string_lossy().into_owned()
            };
            let mut out = format!(
                "{}|{name}|{}|",
                CStr::from_ptr(schema.format).to_string_lossy(),
                schema.flags
            );
            if !schema.metadata.is_null() {
                let mut at = schema.metadata.cast::<u8>();
                let mut take = |length: usize| {
                    let bytes = std::slice::from_raw_parts(at, length);
                    at = at.add(length);
                    bytes
                };
                let int = |bytes: &[u8]| i32::from_ne_bytes(bytes.try_into().unwrap()) as usize;
                let pairs = int(take(4));
                for _ in 0..pairs {
                    let length = int(take(4));
                    let key = String::from_utf8_lossy(take(length)).into_owned();
                    let length = int(take(4));
                    let value = String::from_utf8_lossy(take(length)).into_owned();
                    if key.starts_with("spatial-cudf.column-owner")
                        || key.starts_with("spatial-cudf.column-version")
                    {
                        continue;
                    }
                    out += &format!("{key}={value};");
                }
            }
            out.push('(');
            let mut extensions = extensions;
            for c in 0..schema.n_children as usize {
                let child = &**schema.children.add(c);
                let child_text = text(child, None);
                if let Some(extensions) = extensions.as_deref_mut() {
                    let name = CStr::from_ptr(child.name).to_string_lossy().into_owned();
                    let extension = child_text
                        .split(';')
                        .find_map(|item| item.split_once("ARROW:extension:name="))
                        .map_or(String::new(), |(_, value)| value.to_owned());
                    extensions.insert(name, extension);
                }
                out += &child_text;
                out.push(',');
            }
            out.push(')');
            out
        }
    }
    let mut extensions = BTreeMap::new();
    let text = text(schema, Some(&mut extensions));
    (text, extensions)
}

/// A zone geometry carried through a spatial join, chunked one row per
/// chunk, publishes the schema the plan fixes before the first chunk in
/// every chunk: under `auto`, ISO WKB (`geoarrow.wkb`) for a buffer of a
/// region (a Polygon or a MultiPolygon), with the rows the `wkb` encoding
/// gives the whole result; under `geoarrow`, the MultiPolygon type; a
/// centroid, one family, `geoarrow.point`.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn a_chunked_read_publishes_one_schema_and_a_mixed_family_column_as_wkb() {
    const JOIN: &str = "FROM trip t JOIN zone z \
         ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary))";
    let buffer =
        format!("SELECT t.t_tripkey, ST_Buffer(ST_GeomFromWKB(z.z_boundary), 1.0) AS g {JOIN}");
    let centroid =
        format!("SELECT t.t_tripkey, ST_Centroid(ST_GeomFromWKB(z.z_boundary)) AS g {JOIN}");
    let mut session = QuerySession::new(
        NativeQueryBootstrap::from_process_env().unwrap(),
        0,
        SessionMemory::default(),
    )
    .unwrap();
    let mut files = LocalFileCatalog::new();
    for table in ["zone", "building", "trip"] {
        files
            .insert_file(table, root().join(format!("{table}-declared.parquet")))
            .unwrap();
    }
    let mut iso = whole_rows(
        &mut session,
        &buffer,
        &files,
        ResultGeometryEncoding::IsoWkb,
    );
    iso.sort();
    assert!(
        iso.len() > 1 && iso.iter().all(|(_, bytes)| bytes.is_some()),
        "every joined row has a buffer"
    );
    for (sql, encoding, extension) in [
        (&buffer, ResultGeometryEncoding::Auto, "geoarrow.wkb"),
        (
            &buffer,
            ResultGeometryEncoding::GeoArrow,
            "geoarrow.multipolygon",
        ),
        (&centroid, ResultGeometryEncoding::Auto, "geoarrow.point"),
    ] {
        let check = format!("{encoding:?} {sql}");
        let mut chunks = session
            .execute_chunked(sql, &files, encoding, 1)
            .unwrap_or_else(|error| panic!("{check}: {error}"));
        assert!(chunks.streamed(), "{check}");
        let (schema, extensions) = schema_text(chunks.arrow_schema().schema());
        assert_eq!(extensions["g"], extension, "{check}");
        let mut rows = Vec::new();
        let mut count = 0;
        while let Some(mut chunk) = chunks.read_chunk().unwrap() {
            count += 1;
            let chunk_schema = chunk.arrow_schema().unwrap();
            assert_eq!(
                schema_text(chunk_schema.schema()).0,
                schema,
                "{check}: chunk {count}"
            );
            rows.extend(key_and_bytes(&chunk.export_host_table(None).unwrap()));
        }
        assert!(count > 1, "{check}: {count} chunks");
        assert!(!chunks.has_next().unwrap(), "{check}");
        if encoding == ResultGeometryEncoding::Auto && sql == &buffer {
            rows.sort();
            assert_eq!(rows, iso, "{check}");
        }
    }
}

fn whole_rows(
    session: &mut QuerySession,
    sql: &str,
    files: &LocalFileCatalog,
    encoding: ResultGeometryEncoding,
) -> Vec<(i64, Option<Vec<u8>>)> {
    let mut result = session.execute(sql, files, encoding).unwrap();
    key_and_bytes(&result.export_host_table(None).unwrap())
}

/// The rows of a host table of an Int64 key and a binary or GeoArrow
/// geometry; a GeoArrow geometry gives no bytes.
fn key_and_bytes(table: &HostResultTable) -> Vec<(i64, Option<Vec<u8>>)> {
    let [key, geometry] = table.columns() else {
        panic!("two columns");
    };
    let HostResultValues::Int64(keys) = key.values() else {
        panic!("an Int64 key");
    };
    (0..table.row_count() as usize)
        .map(|row| {
            let bytes = match geometry.values() {
                HostResultValues::Binary { offsets, bytes } if geometry.is_valid(row) => {
                    Some(HostResultValues::slice(offsets, bytes, row).to_vec())
                }
                _ => None,
            };
            (keys[row], bytes)
        })
        .collect()
}

/// Merge tier: independent reference full rows for typed and SQL compilation,
/// retained and genuinely streamed results. No input chunk or exhaustion override.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn discovered_typed_and_sql_compilers_deliver_the_postgis_pair_bag() {
    use cugeo_geometry_execution::{
        data::InputId,
        engine::{EngineBuilder, EngineJoin},
        file_query::{BoundQuery, BoundQueryOptions, FileQueryError},
        source::{BoundParquetSource, FileRelation},
    };
    use cugeo_geometry_plan::{
        catalog::Operation, BindingOutcome, CompilerLimits, Literal, SchemaSnapshot,
        SemanticEnvironment, ValueType,
    };

    fn compile(
        discovery: &NativeFileCatalogDiscovery,
        semantics: &SemanticEnvironment,
        options: &BoundQueryOptions,
    ) -> Result<BoundQuery, FileQueryError> {
        let declarations = SchemaSnapshot {
            version: "typed-file-request".into(),
            inputs: discovery.declarations().to_vec(),
            ..SchemaSnapshot::default()
        };
        let limits = CompilerLimits::default();
        let mut builder = EngineBuilder::new(&declarations, semantics, &limits);
        let mut reads = Vec::new();
        for input in &declarations.inputs {
            let read = builder.read(&input.name).unwrap();
            let field = |name| {
                input
                    .fields
                    .iter()
                    .find(|field| field.name == name)
                    .unwrap()
            };
            let wkb = field("t_pickuploc");
            assert_eq!(wkb.value_type, ValueType::binary(false));
            let bytes = builder
                .field(&builder.source_field(&read, wkb.id).unwrap())
                .unwrap();
            let geometry = builder.call(Operation::GeomFromWkb, &[&bytes]).unwrap();
            let key = builder
                .field(&builder.source_field(&read, field("t_tripkey").id).unwrap())
                .unwrap();
            reads.push((read, key, geometry));
        }
        let [(left, left_key, left_geometry), (right, right_key, right_geometry)] = &reads[..]
        else {
            panic!("two reads")
        };
        let radius = builder
            .literal(
                &Literal::Float64(1.0f64.to_bits()),
                &ValueType::float64(false),
            )
            .unwrap();
        let predicate = builder
            .call(
                Operation::DWithin,
                &[left_geometry, right_geometry, &radius],
            )
            .unwrap();
        let join = builder
            .join(left, right, EngineJoin::Inner, &predicate)
            .unwrap();
        let contains = builder
            .call(Operation::Contains, &[left_geometry, right_geometry])
            .unwrap();
        let project = builder
            .project(
                &join,
                &[
                    ("left_key", left_key),
                    ("right_key", right_key),
                    ("contains", &contains),
                ],
            )
            .unwrap();
        let BindingOutcome::Bound { plan, .. } = builder.bind(&project).unwrap() else {
            panic!("typed plan binds")
        };
        Ok(BoundQuery {
            parameters: Vec::new(),
            plan,
            declarations,
            semantics: semantics.clone(),
            options: options.clone(),
        })
    }

    for name in [
        "CUGEO_GEOMETRY_CUDF_TEST_SCAN_CHUNK_ROWS",
        "CUGEO_GEOMETRY_CUDF_TEST_PARTITION_ROWS",
        "CUGEO_GEOMETRY_CUDF_TEST_RESIDENT_EXHAUSTION",
    ] {
        assert!(
            std::env::var_os(name).is_none(),
            "{name} must be off for result streaming"
        );
    }
    let fixture = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/streamed-edges");
    let mut files = LocalFileCatalog::new();
    // Assignment order differs from both locator and input lexical order.
    for name in ["source_2", "source_10"] {
        files
            .insert_file(name, fixture.join("trip-declared-point.parquet"))
            .unwrap();
    }
    let assignments = || {
        ["source_2", "source_10"]
            .into_iter()
            .enumerate()
            .map(|(i, name)| {
                let source = files.get(&FileRelation::new(name).unwrap()).unwrap();
                (
                    BoundParquetSource::new(
                        source,
                        InputId::try_new(if i == 0 { "z-input" } else { "a-input" }).unwrap(),
                    ),
                    format!("domain-{i}"),
                )
            })
            .collect()
    };
    const SQL: &str = "SELECT a.t_tripkey AS left_key, b.t_tripkey AS right_key, \
        ST_Contains(ST_GeomFromWKB(a.t_pickuploc), ST_GeomFromWKB(b.t_pickuploc)) AS contains \
        FROM source_2 a JOIN source_10 b ON ST_DWithin(ST_GeomFromWKB(a.t_pickuploc), ST_GeomFromWKB(b.t_pickuploc), 1.0)";
    let mut expected: Vec<Vec<String>> =
        fs::read_to_string(fixture.join("zone-point-rows-point-pairs-contains.tsv"))
            .unwrap()
            .lines()
            .map(|line| line.split('\t').map(str::to_owned).collect())
            .collect();
    expected.sort();
    assert!(expected.len() > 1 && expected.iter().flatten().any(|cell| cell == "\\N"));
    let expected_types = [
        ValueType::int64(true),
        ValueType::int64(true),
        ValueType::boolean(false),
    ];
    let check_schema = |fields: &[cugeo_geometry_plan::Field]| {
        assert_eq!(
            fields
                .iter()
                .map(|field| (field.name.as_str(), field.value_type.clone()))
                .collect::<Vec<_>>(),
            ["left_key", "right_key", "contains"]
                .into_iter()
                .zip(expected_types.clone())
                .collect::<Vec<_>>()
        );
    };
    let mut session = QuerySession::new(
        NativeQueryBootstrap::from_process_env().unwrap(),
        0,
        SessionMemory::default(),
    )
    .unwrap();
    for typed in [false, true] {
        let calls = std::cell::Cell::new(0);
        let compiler = |discovery: &NativeFileCatalogDiscovery,
                        semantics: &SemanticEnvironment,
                        options: &BoundQueryOptions| {
            calls.set(calls.get() + 1);
            assert_eq!(
                discovery
                    .declarations()
                    .iter()
                    .map(|input| input.name.as_str())
                    .collect::<Vec<_>>(),
                ["z-input", "a-input"]
            );
            assert_eq!(
                discovery
                    .declarations()
                    .iter()
                    .map(|input| input.row_domain.as_str())
                    .collect::<Vec<_>>(),
                ["domain-0", "domain-1"]
            );
            compile(discovery, semantics, options)
        };
        let mut retained = if typed {
            session.execute_compiled(assignments(), ResultGeometryEncoding::Ewkb, compiler)
        } else {
            session.execute(SQL, &files, ResultGeometryEncoding::Ewkb)
        }
        .unwrap();
        assert_eq!(calls.get(), usize::from(typed));
        check_schema(retained.fields());
        let mut actual = rows(&retained.export_host().unwrap(), "iib");
        actual.sort();
        assert_eq!(actual, expected);
        let mut chunks = if typed {
            session.execute_compiled_chunked(
                assignments(),
                ResultGeometryEncoding::Ewkb,
                1,
                compiler,
            )
        } else {
            session.execute_chunked(SQL, &files, ResultGeometryEncoding::Ewkb, 1)
        }
        .unwrap();
        assert_eq!(calls.get(), 2 * usize::from(typed));
        assert!(chunks.streamed());
        check_schema(chunks.fields());
        let schema = schema_text(chunks.arrow_schema().schema()).0;
        let mut delivered = Vec::new();
        let mut batches = 0;
        while let Some(mut batch) = chunks.read_chunk().unwrap() {
            batches += 1;
            assert_eq!(
                schema_text(batch.arrow_schema().unwrap().schema()).0,
                schema
            );
            delivered.extend(rows(&batch.export_host().unwrap(), "iib"));
        }
        assert!(batches > 1);
        delivered.sort();
        assert_eq!(delivered, expected);
        assert!(!chunks.has_next().unwrap());
    }
}
