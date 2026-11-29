// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::data::c_abi::CUGEO_GEOMETRY_CUDF_FAMILY_POINT;
use crate::{engine::EngineBuilder, file_query::BoundQueryOptions, source::*};
use cugeo_geometry_plan::*;

struct Inputs(PathBuf);
impl Inputs {
    fn new() -> Self {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "cugeo-warm-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        fs::create_dir_all(&path).unwrap();
        for name in ["left", "right"] {
            fs::write(path.join(format!("{name}.parquet")), b"input").unwrap();
        }
        Self(path)
    }
    fn catalog(&self) -> BoundFileCatalog {
        let mut files = LocalFileCatalog::new();
        for name in ["left", "right"] {
            files
                .insert_file(name, self.0.join(format!("{name}.parquet")))
                .unwrap();
        }
        BoundFileCatalog::new(
            crate::file_query::sql_source_assignments(&files)
                .unwrap()
                .into_iter()
                .map(|(mut source, _)| {
                    source.record_row_count(Some(7));
                    source
                }),
        )
        .unwrap()
    }
}
impl Drop for Inputs {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

fn request(
    declarations: SchemaSnapshot,
    semantics: SemanticEnvironment,
    literal: i64,
) -> BoundQuery {
    let limits = CompilerLimits::default();
    let mut builder = EngineBuilder::new(&declarations, &semantics, &limits);
    let input = builder.read("left").unwrap();
    let value = builder
        .field(&builder.source_field(&input, FieldId(0)).unwrap())
        .unwrap();
    let parameter = builder.parameter("p").unwrap();
    let constant = builder
        .literal(&Literal::Int64(literal), &ValueType::int64(false))
        .unwrap();
    let root = builder
        .project(
            &input,
            &[
                ("value", &value),
                ("parameter", &parameter),
                ("constant", &constant),
            ],
        )
        .unwrap();
    let BindingOutcome::Bound { plan, .. } = builder.bind(&root).unwrap() else {
        panic!("bind")
    };
    BoundQuery {
        plan,
        declarations,
        semantics,
        options: BoundQueryOptions::default(),
        parameters: Vec::new(),
    }
}
fn declarations() -> SchemaSnapshot {
    SchemaSnapshot {
        parameters: [("p".into(), ValueType::int64(true))].into(),
        inputs: ["left", "right"]
            .into_iter()
            .map(|name| InputSchema {
                name: name.into(),
                fields: vec![Field {
                    id: FieldId(0),
                    name: "value".into(),
                    value_type: ValueType::int64(true),
                }],
                shape: Shape::Relation,
                row_domain: format!("{name}-rows"),
                active_geometry: None,
                host: None,
            })
            .collect(),
        ..Default::default()
    }
}
fn same(
    a: &PlannedFileQuery<BoundParquetSource>,
    b: &PlannedFileQuery<BoundParquetSource>,
) -> bool {
    // WarmCache's contract retains the verified physical program on a hit.
    std::ptr::eq(a.physical(), b.physical())
}

#[test]
fn preparation_reuses_verified_program_and_rebinds_current_sources() {
    let inputs = Inputs::new();
    let sources = inputs.catalog();
    let request = request(declarations(), Default::default(), 9);
    let backend = CugeoGeometryCudfDigest256 { bytes: [7; 32] };
    let mut cache = WarmCache::default();
    let first = cache.prepare(&request, &sources, backend).unwrap();
    let mut rebound = request.clone();
    rebound
        .parameters
        .push(crate::file_query::ParameterBinding {
            name: "p".into(),
            value_type: ValueType::int64(true),
            value: Some(crate::file_query::ParameterValue::Int64(42)),
        });
    let hit = cache.prepare(&rebound, &inputs.catalog(), backend).unwrap();
    assert!(same(&first, &hit), "execution values preserve reuse");
    for environment in [false, true] {
        let mut mismatch = rebound.clone();
        if environment {
            mismatch.semantics.crs_equivalences.push((
                Crs::Authority {
                    authority: "EPSG".into(),
                    code: "4326".into(),
                    definition_version: "test".into(),
                },
                Crs::Authority {
                    authority: "EPSG".into(),
                    code: "4269".into(),
                    definition_version: "test".into(),
                },
            ));
        } else {
            mismatch.declarations.inputs[0].fields[0].value_type = ValueType::int32(true);
        }
        let error = cache.prepare(&mismatch, &sources, backend).err().unwrap();
        assert_eq!(
            error.binding_diagnostic().unwrap().code,
            DiagnosticCode::CachedPlanMismatch
        );
    }
    let cold = crate::file_query::prepare_bound_query(&rebound, &sources, backend).unwrap();
    assert_eq!(
        hit.physical().explain_json(),
        cold.physical().explain_json()
    );
    assert_eq!(hit.input_roles(), cold.input_roles());
    assert_eq!(
        hit.descriptor().normalized_record_digest(),
        cold.descriptor().normalized_record_digest()
    );
}

#[test]
fn preparation_invalidates_every_source_statistics_schema_crs_type_option_and_literal() {
    let inputs = Inputs::new();
    let base = request(declarations(), Default::default(), 9);
    let backend = CugeoGeometryCudfDigest256 { bytes: [7; 32] };
    type OptionChange = (&'static str, Box<dyn Fn(&mut BoundQuery)>);
    let variants: Vec<OptionChange> = vec![
        (
            "physical limits",
            Box::new(|q| {
                let l = q.options.physical_limits;
                q.options.physical_limits = crate::planning::physical::ir::PhysicalLimits::try_new(
                    l.stages() + 1,
                    l.boundaries(),
                    l.operators(),
                    l.assignments(),
                    l.edges(),
                    l.diagnostics(),
                    l.string_bytes(),
                )
                .unwrap();
            }),
        ),
        (
            "capability limits",
            Box::new(|q| {
                let l = q.options.capability_limits;
                q.options.capability_limits =
                    crate::planning::physical::capability::CapabilityLimits::try_new(
                        l.offers() + 1,
                        l.capabilities_per_offer(),
                        l.values_per_signature(),
                        l.sources_per_identity(),
                        l.string_bytes(),
                    )
                    .unwrap();
            }),
        ),
        (
            "request limits",
            Box::new(|q| q.options.request_limits.maximum_distinct_keys -= 1),
        ),
        (
            "selection",
            Box::new(|q| {
                q.options.select.fusion = crate::planning::physical::select::Fusion::Disabled
            }),
        ),
        (
            "declared families",
            Box::new(|q| {
                q.options.geometry_hints.insert(
                    ("left".into(), "value".into()),
                    CUGEO_GEOMETRY_CUDF_FAMILY_POINT,
                );
            }),
        ),
        (
            "observed statistics",
            Box::new(|q| {
                q.options.observed_families.insert(
                    ("left".into(), "value".into()),
                    crate::planning::physical::select::ObservedFamily {
                        axes_mask: 0,
                        mask: CUGEO_GEOMETRY_CUDF_FAMILY_POINT,
                        coverage: crate::planning::physical::select::ObservedCoverage::Partial,
                        refuted: false,
                    },
                );
            }),
        ),
        (
            "keys",
            Box::new(|q| {
                q.options
                    .unique_keys
                    .insert(("left".into(), "value".into()));
            }),
        ),
        (
            "result encoding",
            Box::new(|q| {
                q.options.result_geometry_encoding =
                    crate::file_query::ResultGeometryEncoding::IsoWkb
            }),
        ),
    ];
    for (name, change) in variants {
        let mut cache = WarmCache::default();
        let first = cache.prepare(&base, &inputs.catalog(), backend).unwrap();
        let mut changed = base.clone();
        change(&mut changed);
        let next = cache.prepare(&changed, &inputs.catalog(), backend).unwrap();
        assert!(!same(&first, &next), "{name} must invalidate");
    }
    for name in ["left", "right"] {
        let mut cache = WarmCache::default();
        let first = cache.prepare(&base, &inputs.catalog(), backend).unwrap();
        let path = inputs.0.join(format!("{name}.parquet"));
        let metadata = fs::metadata(&path).unwrap();
        std::fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_modified(metadata.modified().unwrap() + std::time::Duration::from_secs(1))
            .unwrap();
        let next = cache.prepare(&base, &inputs.catalog(), backend).unwrap();
        assert_ne!(
            metadata.modified().unwrap(),
            fs::metadata(&path).unwrap().modified().unwrap(),
            "{name} file mtime changed"
        );
        assert!(same(&first, &next), "{name} mtime preserves planning facts");
        let before = fs::metadata(&path).unwrap();
        let modified = before.modified().unwrap();
        fs::write(&path, b"different size").unwrap();
        fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_modified(modified)
            .unwrap();
        let next2 = cache.prepare(&base, &inputs.catalog(), backend).unwrap();
        assert_ne!(
            before.len(),
            fs::metadata(&path).unwrap().len(),
            "{name} file size changed"
        );
        assert!(same(&next, &next2), "{name} size preserves planning facts");
    }
    for name in ["left", "right"] {
        let mut cache = WarmCache::default();
        let first = cache.prepare(&base, &inputs.catalog(), backend).unwrap();
        let mut sources = inputs.catalog();
        let mut entries: Vec<_> = sources.iter().cloned().collect();
        entries
            .iter_mut()
            .find(|source| source.input().as_str() == name)
            .unwrap()
            .record_row_count(Some(8));
        sources = BoundFileCatalog::new(entries).unwrap();
        assert_eq!(
            same(&first, &cache.prepare(&base, &sources, backend).unwrap()),
            name == "right",
            "only consumed statistics invalidate: {name}"
        );
    }
    let other = Inputs::new();
    for name in ["left", "right"] {
        let source = inputs.0.join(format!("{name}.parquet"));
        let target = other.0.join(format!("{name}.parquet"));
        fs::copy(&source, &target).unwrap();
        fs::OpenOptions::new()
            .write(true)
            .open(target)
            .unwrap()
            .set_modified(fs::metadata(source).unwrap().modified().unwrap())
            .unwrap();
    }
    assert_ne!(
        parquet_identity(&inputs.0.join("left.parquet")),
        parquet_identity(&other.0.join("left.parquet")),
        "footer identity includes the mapped path"
    );
    let mut cache = WarmCache::default();
    let first = cache.prepare(&base, &inputs.catalog(), backend).unwrap();
    assert!(
        same(
            &first,
            &cache.prepare(&base, &other.catalog(), backend).unwrap()
        ),
        "source path preserves planning facts"
    );
    assert!(
        !same(
            &first,
            &cache
                .prepare(
                    &base,
                    &inputs.catalog(),
                    CugeoGeometryCudfDigest256 { bytes: [8; 32] }
                )
                .unwrap()
        ),
        "backend must invalidate"
    );
    let mut semantics = SemanticEnvironment::default();
    let crs = |code: &str| Crs::Authority {
        authority: "EPSG".into(),
        code: code.into(),
        definition_version: "test".into(),
    };
    semantics.crs_equivalences.push((crs("4326"), crs("4269")));
    let changed = request(declarations(), semantics, 9);
    assert!(
        !same(
            &first,
            &cache.prepare(&changed, &inputs.catalog(), backend).unwrap()
        ),
        "CRS equivalences must invalidate"
    );
    let mut schemas = vec![];
    let mut schema = declarations();
    schema.inputs[0].fields[0].value_type = ValueType::int32(true);
    schemas.push(("schema", schema));
    let mut schema = declarations();
    schema.parameters.insert("p".into(), ValueType::int32(true));
    schemas.push(("parameter type", schema));
    for (name, schema) in schemas {
        let mut cache = WarmCache::default();
        let first = cache.prepare(&base, &inputs.catalog(), backend).unwrap();
        let changed = request(schema, Default::default(), 9);
        let next = cache.prepare(&changed, &inputs.catalog(), backend).unwrap();
        assert!(!same(&first, &next), "{name} must invalidate");
    }
    let mut cache = WarmCache::default();
    let first = cache.prepare(&base, &inputs.catalog(), backend).unwrap();
    let changed = request(declarations(), Default::default(), 10);
    assert!(!same(
        &first,
        &cache.prepare(&changed, &inputs.catalog(), backend).unwrap()
    ));
}

#[test]
fn preparation_invalidates_consumed_reader_properties() {
    struct Reader<const FILTER: bool, const WKB: bool>(BoundFileCatalog);
    impl<const FILTER: bool, const WKB: bool> GroupedSourceCatalog for Reader<FILTER, WKB> {
        type Source = BoundParquetSource;
        fn resolve(&self, id: &crate::data::InputId) -> Option<Self::Source> {
            self.0.resolve(id)
        }
        fn row_count(&self, id: &crate::data::InputId) -> Option<u64> {
            self.0.row_count(id)
        }
        fn pushes_row_filter(_: &Self::Source) -> bool {
            FILTER
        }
        fn carries_wkb(_: &Self::Source) -> bool {
            WKB
        }
        fn prunes_bbox(source: &Self::Source, column: &str) -> bool {
            source.bbox_prunable(column)
        }
    }
    // An integer filter, unary WKB decode (each record decides its SRID) and
    // decode under a literal SRID 0 label.
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Read {
        Integer,
        RecordLabelled,
        Labelled,
    }
    let inputs = Inputs::new();
    let backend = CugeoGeometryCudfDigest256 { bytes: [7; 32] };
    for read_kind in [Read::Integer, Read::RecordLabelled, Read::Labelled] {
        let geometry = read_kind != Read::Integer;
        let mut schema = declarations();
        if geometry {
            schema.inputs[0].fields[0].value_type = ValueType::binary(true);
        }
        let semantics = SemanticEnvironment::default();
        let limits = CompilerLimits::default();
        let mut builder = EngineBuilder::new(&schema, &semantics, &limits);
        let read = builder.read("left").unwrap();
        let field = builder
            .field(&builder.source_field(&read, FieldId(0)).unwrap())
            .unwrap();
        let predicate = if geometry {
            let decoded = if read_kind == Read::Labelled {
                let label = builder
                    .literal(&Literal::Int32(0), &ValueType::int32(false))
                    .unwrap();
                builder
                    .call(catalog::Operation::GeomFromWkb, &[&field, &label])
                    .unwrap()
            } else {
                builder
                    .call(catalog::Operation::GeomFromWkb, &[&field])
                    .unwrap()
            };
            let text = "POINT (3 5)";
            let point = builder
                .literal(
                    &Literal::GeometryWkt { text: text.into() },
                    &geometry_wkt_literal_type(text).unwrap(),
                )
                .unwrap();
            builder
                .call(catalog::Operation::Intersects, &[&decoded, &point])
                .unwrap()
        } else {
            let literal = builder
                .literal(&Literal::Int64(3), &ValueType::int64(false))
                .unwrap();
            builder
                .call(catalog::Operation::Equal, &[&field, &literal])
                .unwrap()
        };
        let root = builder.filter(&read, &predicate).unwrap();
        let BindingOutcome::Bound { plan, .. } = builder.bind(&root).unwrap() else {
            panic!("bind")
        };
        let request = BoundQuery {
            plan,
            declarations: schema,
            semantics,
            options: Default::default(),
            parameters: Vec::new(),
        };
        let sources = Reader::<true, true>(inputs.catalog());
        let mut cache = WarmCache::default();
        let first = cache.prepare(&request, &sources, backend).unwrap();
        let no_wkb = cache.prepare(&request, &Reader::<true, false>(inputs.catalog()), backend);
        if geometry {
            assert_eq!(
                no_wkb.err().unwrap().refusal_class(),
                Some(crate::failure::RefusalClass::MissingCapability)
            );
        } else {
            assert!(
                !same(&first, &no_wkb.unwrap()),
                "reader WKB availability invalidates"
            );
        }
        if geometry {
            for column in ["unused", "value"] {
                let changed =
                    BoundFileCatalog::new(inputs.catalog().iter().cloned().map(|mut source| {
                        source.record_bbox_prunable([column.to_owned()].into());
                        source
                    }))
                    .unwrap();
                let next = cache
                    .prepare(&request, &Reader::<true, true>(changed), backend)
                    .unwrap();
                // A bbox prune needs the rows' SRID: a record-labelled decode
                // has none at planning, so its preparation consumes no bbox
                // support.
                assert_eq!(
                    same(&first, &next),
                    column == "unused" || read_kind == Read::RecordLabelled,
                    "{read_kind:?}: only consumed bbox support invalidates"
                );
            }
        } else {
            let next = cache
                .prepare(&request, &Reader::<false, true>(inputs.catalog()), backend)
                .unwrap();
            assert!(!same(&first, &next), "reader filter pushdown invalidates");
        }
    }
}

#[test]
fn dataset_identity_changes_with_membership_and_cache_evicts_least_recent_preparations() {
    let inputs = Inputs::new();
    let before = parquet_identity(&inputs.0).unwrap();
    fs::write(inputs.0.join("another.parquet"), b"part").unwrap();
    assert_ne!(before, parquet_identity(&inputs.0).unwrap());
    fs::remove_file(inputs.0.join("another.parquet")).unwrap();
    assert_eq!(before, parquet_identity(&inputs.0).unwrap());
    let mut cache = WarmCache::default();
    let backend = CugeoGeometryCudfDigest256 { bytes: [7; 32] };
    let first = cache
        .prepare(
            &request(declarations(), Default::default(), 0),
            &inputs.catalog(),
            backend,
        )
        .unwrap();
    for literal in 1..=PLAN_ENTRIES as i64 {
        cache
            .prepare(
                &request(declarations(), Default::default(), literal),
                &inputs.catalog(),
                backend,
            )
            .unwrap();
    }
    let evicted = cache
        .prepare(
            &request(declarations(), Default::default(), 0),
            &inputs.catalog(),
            backend,
        )
        .unwrap();
    assert!(
        !same(&first, &evicted),
        "LRU eviction releases preparation authority"
    );
}

#[test]
fn oversized_preparation_keys_stop_at_the_bound_and_bypass_the_cache() {
    let mut key = KeyDigest::default();
    key.write_all(&vec![0; PLAN_BYTES]).unwrap();
    assert!(key.write_all(&[0]).is_err(), "one byte past the bound");

    let payload = vec![0_u8; PLAN_BYTES];
    let mut key = KeyDigest::default();
    assert!(serde_json::to_writer(&mut key, &payload).is_err());
    // serde_json writes one token at a time, so the refusal comes within a
    // token of the bound rather than after the whole 2 MiB encoding.
    assert!(key.written < PLAN_BYTES + 64, "{}", key.written);

    let inputs = Inputs::new();
    let backend = CugeoGeometryCudfDigest256 { bytes: [7; 32] };
    let mut declarations = declarations();
    declarations.inputs[1].row_domain = "r".repeat(PLAN_BYTES);
    let request = request(declarations, Default::default(), 9);
    let mut cache = WarmCache::default();
    let first = cache.prepare(&request, &inputs.catalog(), backend).unwrap();
    assert!(cache.plans.is_empty() && cache.active.is_none());
    let next = cache.prepare(&request, &inputs.catalog(), backend).unwrap();
    assert!(!same(&first, &next), "an oversized request prepares afresh");
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn warm_queries_and_changed_footers_preserve_postgis_rows_and_native_reuse() {
    use crate::{
        file_query::FileQueryRuntime, grouped_request::GroupedRequestLimits, query_cli::write_tsv,
    };
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qual-order");
    let inputs = Inputs::new();
    let path = inputs.0.join("qa.parquet");
    fs::copy(root.join("qa.parquet"), &path).unwrap();
    let mut files = LocalFileCatalog::new();
    files.insert_file("qa", &path).unwrap();
    let sql = fs::read_to_string(root.join("derived-null-duplicate-payload.sql")).unwrap();
    let expected = fs::read_to_string(root.join("derived-null-duplicate-payload.tsv")).unwrap();
    for fusion in [
        crate::planning::physical::select::Fusion::Enabled,
        crate::planning::physical::select::Fusion::Disabled,
    ] {
        let config = NativeGroupedRuntimeConfig::new(NativeGroupedResources::phase4_development());
        // SAFETY: the live runner supplies the built public native image.
        let mut runtime = unsafe {
            NativeGroupedRequestRuntime::load(
                std::env::var_os("CUGEO_GEOMETRY_CUDF_LIBRARY").unwrap(),
                config,
            )
        }
        .unwrap();
        let mut context = runtime
            .create_context(GroupedRequestLimits::default())
            .unwrap();
        let mut first_plan = None;
        let mut first_program = None;
        let mut previous_footer = None;
        for round in 0..7 {
            if round == 3 {
                let modified = fs::metadata(&path).unwrap().modified().unwrap();
                fs::OpenOptions::new()
                    .write(true)
                    .open(&path)
                    .unwrap()
                    .set_modified(modified + std::time::Duration::from_secs(1))
                    .unwrap();
            }
            if round == 4 {
                use std::os::unix::fs::{MetadataExt, PermissionsExt};
                let before = fs::metadata(&path).unwrap();
                fs::set_permissions(
                    &path,
                    fs::Permissions::from_mode(before.permissions().mode() ^ 0o100),
                )
                .unwrap();
                let after = fs::metadata(&path).unwrap();
                assert_eq!(before.ino(), after.ino());
                assert_eq!(before.len(), after.len());
                assert_eq!(before.modified().unwrap(), after.modified().unwrap());
                assert_ne!(
                    (before.ctime(), before.ctime_nsec()),
                    (after.ctime(), after.ctime_nsec()),
                    "chmod changes only ctime among the file identity fields"
                );
            }
            if round == 5 {
                use std::os::unix::fs::MetadataExt;
                let before = fs::metadata(&path).unwrap();
                let replacement = inputs.0.join("replacement.parquet");
                fs::copy(&path, &replacement).unwrap();
                fs::OpenOptions::new()
                    .write(true)
                    .open(&replacement)
                    .unwrap()
                    .set_modified(before.modified().unwrap())
                    .unwrap();
                assert_eq!(fs::read(&path).unwrap(), fs::read(&replacement).unwrap());
                fs::rename(&replacement, &path).unwrap();
                let after = fs::metadata(&path).unwrap();
                assert_ne!(before.ino(), after.ino());
                assert_eq!(before.len(), after.len());
                assert_eq!(before.modified().unwrap(), after.modified().unwrap());
            }
            let discovery = runtime
                .discover_local_file_catalog_in(
                    &mut context,
                    crate::file_query::sql_source_assignments(&files).unwrap(),
                )
                .unwrap();
            let options = BoundQueryOptions {
                select: crate::planning::physical::select::SelectOptions::stage_route(fusion),
                ..Default::default()
            };
            let request = crate::file_query::compile_discovered(
                &sql,
                &discovery,
                &Default::default(),
                |_| {},
                &options,
            )
            .unwrap();
            let planned = runtime
                .prepare_query(Some(&mut context), &request, discovery.bound_catalog())
                .unwrap();
            if let Some(first) = &first_plan {
                assert!(
                    same(first, &planned),
                    "file stamps do not change planning facts"
                );
            }
            let result = crate::file_query::execute_bound_query_in_context(
                &mut runtime,
                &mut context,
                &request,
                discovery.bound_catalog(),
            )
            .unwrap_or_else(|error| panic!("round {round}: {error}"));
            let mut actual = Vec::new();
            write_tsv(&result, &mut actual).unwrap();
            assert_eq!(
                String::from_utf8(actual)
                    .unwrap()
                    .split_once('\n')
                    .unwrap()
                    .1,
                expected,
                "PostGIS row, duplicate and NULL equality"
            );
            let program = context.programs.back().unwrap().2.raw;
            if let Some(first) = first_program {
                assert_eq!(first, program, "native program reuse across file stamps");
            }
            let footer = Rc::clone(&context.parquet_sources[0].1);
            if let Some(previous) = &previous_footer {
                assert_eq!(
                    Rc::ptr_eq(previous, &footer),
                    !(3..=5).contains(&round),
                    "footer invalidation after round {round}"
                );
            }
            if round == 0 {
                first_plan = Some(planned);
                first_program = Some(program);
            }
            previous_footer = Some(footer);
            context.release_sources();
            if round == 0 {
                let retained = crate::file_query::execute_bound_retained_in_context(
                    &mut runtime,
                    &mut context,
                    &request,
                    discovery.bound_catalog(),
                )
                .unwrap();
                let mut previous_owner = None;
                let mut registered_plan = None;
                let mut registered_program: Option<NativeGroupedProgram> = None;
                for _ in 0..2 {
                    let owner = runtime
                        .register_result(&context, &retained.result, &[])
                        .unwrap();
                    if let Some(previous) = &previous_owner {
                        assert_ne!(previous, &owner);
                    }
                    let mut registered = LocalFileCatalog::new();
                    registered
                        .insert_registered(FileRelation::new("r").unwrap(), owner.clone())
                        .unwrap();
                    let discovery = runtime
                        .discover_local_file_catalog_in(
                            &mut context,
                            crate::file_query::sql_source_assignments(&registered).unwrap(),
                        )
                        .unwrap();
                    let request = crate::file_query::compile_discovered(
                        "SELECT k, t2, h, q FROM r",
                        &discovery,
                        &Default::default(),
                        |_| {},
                        &options,
                    )
                    .unwrap();
                    let next = runtime
                        .prepare_query(Some(&mut context), &request, discovery.bound_catalog())
                        .unwrap();
                    if let Some(first) = &registered_plan {
                        assert!(same(first, &next), "preparation reuses facts across owners");
                    }
                    let program = runtime
                        .compile_program(&mut context, next.physical(), next.descriptor())
                        .unwrap();
                    if let Some(first) = &registered_program {
                        assert_eq!(
                            program.raw, first.raw,
                            "native program reuses facts across owners"
                        );
                    }
                    let result = crate::file_query::execute_bound_query_in_context(
                        &mut runtime,
                        &mut context,
                        &request,
                        discovery.bound_catalog(),
                    )
                    .unwrap();
                    let mut actual = Vec::new();
                    write_tsv(&result, &mut actual).unwrap();
                    let actual = String::from_utf8(actual).unwrap();
                    let mut rows: Vec<_> = actual.lines().skip(1).collect();
                    rows.sort();
                    let mut reference: Vec<_> = expected.lines().collect();
                    reference.sort();
                    assert_eq!(
                        rows, reference,
                        "rebound registration preserves PostGIS rows"
                    );
                    previous_owner = Some(owner);
                    registered_plan = Some(next);
                    registered_program = Some(program);
                    context.release_sources();
                }
            }
            if round < 6 {
                let floor = crate::file_query::compile_discovered(
                    "SELECT 1 AS floor",
                    &discovery,
                    &Default::default(),
                    |_| {},
                    &options,
                )
                .unwrap();
                crate::file_query::execute_bound_query_in_context(
                    &mut runtime,
                    &mut context,
                    &floor,
                    discovery.bound_catalog(),
                )
                .unwrap();
                context.release_sources();
            }
        }
        let before_eviction = runtime
            .parquet_source(&mut context, &path, LocalFileFormat::Parquet)
            .unwrap();
        context.release_sources();
        for index in 0..=FOOTER_ENTRIES {
            let part = inputs.0.join(format!("part-{index}.parquet"));
            fs::copy(root.join("qa.parquet"), &part).unwrap();
            runtime
                .parquet_source(&mut context, &part, LocalFileFormat::Parquet)
                .unwrap();
            context.release_sources();
            assert!(
                context.warm.footers.len() <= FOOTER_ENTRIES,
                "WarmCache's source-handle bound"
            );
        }
        let after_eviction = runtime
            .parquet_source(&mut context, &path, LocalFileFormat::Parquet)
            .unwrap();
        assert!(
            !Rc::ptr_eq(&before_eviction, &after_eviction),
            "least recently used footer is reopened"
        );
        context.release_sources();
        {
            struct RestoreDirectory(PathBuf);
            impl Drop for RestoreDirectory {
                fn drop(&mut self) {
                    std::env::set_current_dir(&self.0).unwrap();
                }
            }
            let restore = RestoreDirectory(std::env::current_dir().unwrap());
            let other = Inputs::new();
            let replacement = other.0.join("qa.parquet");
            fs::copy(&path, &replacement).unwrap();
            fs::OpenOptions::new()
                .write(true)
                .open(&replacement)
                .unwrap()
                .set_modified(fs::metadata(&path).unwrap().modified().unwrap())
                .unwrap();
            std::env::set_current_dir(&inputs.0).unwrap();
            let original = runtime
                .parquet_source(
                    &mut context,
                    Path::new("qa.parquet"),
                    LocalFileFormat::Parquet,
                )
                .unwrap();
            context.release_sources();
            std::env::set_current_dir(&other.0).unwrap();
            let replaced = runtime
                .parquet_source(
                    &mut context,
                    Path::new("qa.parquet"),
                    LocalFileFormat::Parquet,
                )
                .unwrap();
            assert!(
                !Rc::ptr_eq(&original, &replaced),
                "a relative path in another working directory names another source"
            );
            context.release_sources();
            drop(restore);
        }
        drop((
            before_eviction,
            after_eviction,
            previous_footer,
            context,
            runtime,
        ));
        let mut session = crate::query_cli::QuerySession::new(
            crate::query_cli::NativeQueryBootstrap::from_process_env().unwrap(),
            0,
            Default::default(),
        )
        .unwrap();
        for _ in 0..2 {
            let mut result = session
                .execute(
                    &sql,
                    &files,
                    crate::file_query::ResultGeometryEncoding::Ewkb,
                )
                .unwrap();
            let mut actual = Vec::new();
            write_tsv(&result.export_host().unwrap(), &mut actual).unwrap();
            assert_eq!(
                String::from_utf8(actual)
                    .unwrap()
                    .split_once('\n')
                    .unwrap()
                    .1,
                expected
            );
        }
        let result = session
            .execute(
                &sql,
                &files,
                crate::file_query::ResultGeometryEncoding::Ewkb,
            )
            .unwrap();
        let mut cache = WarmCache::default();
        let mut registered_plan = None;
        let mut previous_owner = None;
        for _ in 0..2 {
            let table = session.register_result(&result, &[]).unwrap();
            if let Some(previous) = &previous_owner {
                assert_ne!(previous, &table);
            }
            previous_owner = Some(table.clone());
            let mut registered = LocalFileCatalog::new();
            registered
                .insert_registered(FileRelation::new("r").unwrap(), table)
                .unwrap();
            let mut output = session
                .execute_compiled(
                    crate::file_query::sql_source_assignments(&registered).unwrap(),
                    crate::file_query::ResultGeometryEncoding::Ewkb,
                    |discovery, semantics, options| {
                        let request = crate::file_query::compile_discovered(
                            "SELECT k, t2, h, q FROM r",
                            discovery,
                            semantics,
                            |_| {},
                            options,
                        )?;
                        let next = cache.prepare(
                            &request,
                            discovery.bound_catalog(),
                            CugeoGeometryCudfDigest256 { bytes: [7; 32] },
                        )?;
                        if let Some(first) = &registered_plan {
                            assert!(
                                same(first, &next),
                                "registered owner replacement preserves planning facts"
                            );
                        }
                        registered_plan = Some(next);
                        Ok(request)
                    },
                )
                .unwrap();
            let mut actual = Vec::new();
            write_tsv(&output.export_host().unwrap(), &mut actual).unwrap();
            let actual = String::from_utf8(actual).unwrap();
            let mut rows: Vec<_> = actual.lines().skip(1).collect();
            rows.sort();
            let mut reference: Vec<_> = expected.lines().collect();
            reference.sort();
            assert_eq!(rows, reference);
        }
        let mut chunks = session
            .execute_chunked(
                &sql,
                &files,
                crate::file_query::ResultGeometryEncoding::Ewkb,
                1024,
            )
            .unwrap();
        let mut rows = Vec::new();
        while let Some(mut chunk) = chunks.read_chunk().unwrap() {
            let mut bytes = Vec::new();
            write_tsv(&chunk.export_host().unwrap(), &mut bytes).unwrap();
            rows.extend(
                String::from_utf8(bytes)
                    .unwrap()
                    .lines()
                    .skip(1)
                    .map(str::to_owned),
            );
        }
        rows.sort();
        let mut reference: Vec<_> = expected.lines().map(str::to_owned).collect();
        reference.sort();
        assert_eq!(rows, reference);
    }
}
