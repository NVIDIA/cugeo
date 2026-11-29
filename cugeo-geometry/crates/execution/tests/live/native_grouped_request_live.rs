// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

use crate::spatialbench_q8_data as q8;

use cugeo_geometry_execution::{
    data::{arrow::ArrowSchema, c_abi::CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH},
    file_query::{FileQueryAdapter, FileQueryConfig},
    grouped_request::{GroupedHostResult, GroupedRequestLimits},
    native_grouped_request::{
        NativeFileCatalogDiscovery, NativeGroupedRequestRuntime, NativeGroupedResources,
        NativeGroupedRuntimeConfig,
    },
    planning::physical::{
        capability::{CapabilityLimits, CountLowering, ImplementationIdentity},
        contract::ContractTarget,
        ir::PhysicalLimits,
        lower_with_options,
    },
    source::LocalFileCatalog,
};
use cugeo_geometry_plan::{DataType, Family, Field, FieldId, InputSchema, Shape, ValueType};
use cugeo_geometry_sql::{CompileOutcome, SqlCatalog, SqlLimits, SqlTable};
use std::{collections::BTreeMap, path::PathBuf, ptr};

fn fixture(path: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(path)
}

fn load_runtime() -> NativeGroupedRequestRuntime {
    let library = PathBuf::from(std::env::var_os("CUGEO_GEOMETRY_CUDF_LIBRARY").unwrap());
    let runtime_config =
        NativeGroupedRuntimeConfig::new(NativeGroupedResources::phase4_development());
    // SAFETY: the live gate supplies one exact built image from this source tree.
    unsafe { NativeGroupedRequestRuntime::load(library, runtime_config) }.unwrap()
}

/// Map relations to Parquet files and discover their catalog exactly as the
/// local-file product path (`cugeo-geometry-query`) does: the SQL typing is whatever the
/// native Parquet metadata reports, never a hand-written declaration.
fn discover(
    runtime: &mut NativeGroupedRequestRuntime,
    tables: &[(&str, PathBuf)],
) -> NativeFileCatalogDiscovery {
    let mut files = LocalFileCatalog::new();
    for (relation, path) in tables {
        files.insert_file(*relation, path.clone()).unwrap();
    }
    runtime
        .discover_local_file_catalog(
            cugeo_geometry_execution::file_query::sql_source_assignments(&files).unwrap(),
            GroupedRequestLimits::default(),
        )
        .unwrap()
}

/// Execute `sql` through the product file-query adapter over discovered
/// sources.
fn execute_file_query(
    runtime: NativeGroupedRequestRuntime,
    discovery: &NativeFileCatalogDiscovery,
    sql: &str,
) -> (
    NativeGroupedRequestRuntime,
    Result<GroupedHostResult, String>,
) {
    let config = FileQueryConfig::new(
        cugeo_geometry_execution::file_query::install_sql_sources(discovery, SqlCatalog::default())
            .unwrap()
            .0,
    );
    let mut adapter = FileQueryAdapter::new(runtime, config);
    let result = adapter
        .execute(sql, discovery.bound_catalog())
        .map_err(|error| error.to_string());
    (adapter.into_runtime(), result)
}

fn topology_sql() -> Vec<(String, bool)> {
    topology_sql_over("p.geom", "z.geom")
}

/// The five topology predicates in both operand orders, with whether the one
/// caller point at (1, 1) matches the one 2x2 zone keyed 7.
fn topology_sql_over(point: &str, zone: &str) -> Vec<(String, bool)> {
    let point_region = format!("{point},{zone}");
    let region_point = format!("{zone},{point}");
    [
        ("Intersects", true, true),
        ("Contains", false, true),
        ("Within", true, false),
        ("Covers", false, true),
        ("CoveredBy", true, false),
    ]
    .into_iter()
    .flat_map(|(operation, point_region_matches, region_point_matches)| {
        [
            (point_region.clone(), point_region_matches),
            (region_point.clone(), region_point_matches),
        ]
        .into_iter()
        .map(move |(arguments, matches)| {
            (
                format!(
                    "SELECT z.key AS key, count(*) AS count FROM points p JOIN zones z ON ST_{operation}({arguments}) GROUP BY z.key"
                ),
                matches,
            )
        })
    })
    .collect()
}

fn field(id: u32, name: &str, value_type: ValueType) -> Field {
    Field {
        id: FieldId(id),
        name: name.into(),
        value_type,
    }
}

fn sql_catalog() -> SqlCatalog {
    let inputs = vec![
        InputSchema {
            name: "points".into(),
            fields: vec![field(
                10,
                "geom",
                ValueType::geometry([Family::Point], true),
            )],
            shape: Shape::Relation,
            row_domain: "point-rows".into(),
            active_geometry: Some(FieldId(10)),
            host: None,
        },
        InputSchema {
            name: "zones".into(),
            fields: vec![
                field(20, "geom", ValueType::geometry([Family::Polygon], true)),
                field(21, "key", ValueType::int64(true)),
            ],
            shape: Shape::Relation,
            row_domain: "zone-rows".into(),
            active_geometry: Some(FieldId(20)),
            host: None,
        },
    ];
    SqlCatalog {
        version: "phase4-product-smoke:1".into(),
        tables: inputs
            .into_iter()
            .map(|declaration| SqlTable {
                schema: "public".into(),
                name: declaration.name.clone(),
                source_types: cugeo_geometry_sql::SqlSourceProfile {
                    text: cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "text"),
                    geometry: cugeo_geometry_sql::SqlTypeKey::new("public", "geometry"),
                }
                .fields(&declaration.fields),
                declaration,
                plain_relation: true,
                geometry_typmods: BTreeMap::new(),
            })
            .collect(),
        ..SqlCatalog::default()
    }
}

fn phase4_target() -> ContractTarget {
    let base = ContractTarget::default();
    ContractTarget::try_new(
        base.residency(),
        base.fixed_width_layout(),
        base.text_layout(),
        base.geometry_layout(),
        base.opaque_layout(),
        base.stream(),
        base.synchronization(),
        base.intermediate_resources(),
        base.result_resources(),
        CountLowering::SignedInt64SumOfOnes,
        base.count_valid_lowering(),
    )
    .unwrap()
}

fn implementation_for(plan: &cugeo_geometry_plan::CanonicalPlan) -> ImplementationIdentity {
    ImplementationIdentity::try_new(
        "phase4-product-smoke",
        "native-grouped-request",
        1,
        "11".repeat(32),
        "spatial-cudf-v1",
        [(plan.semantic_profile(), plan.semantic_profile_digest())],
        BTreeMap::new(),
        BTreeMap::from([("native_grouped_request_live.rs".into(), "22".repeat(32))]),
        CapabilityLimits::default(),
    )
    .unwrap()
}

/// Discovery reports a geometry column prunable only where its source gives
/// row-group bounds (a GeoParquet covering): not the uncovered twin, nor
/// plain WKB Parquet.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn discovery_records_only_columns_with_row_group_bounds() {
    use cugeo_geometry_execution::{data::InputId, grouped_request::GroupedSourceCatalog as _};
    let mut runtime = load_runtime();
    for (path, column, prunable) in [
        (
            "geoparquet-bbox-prune/trip-covered.parquet",
            "t_pickuploc",
            true,
        ),
        (
            "geoparquet-bbox-prune/trip-uncovered.parquet",
            "t_pickuploc",
            false,
        ),
        ("repeated-reads/rr.parquet", "pt", false),
    ] {
        let discovery = discover(&mut runtime, &[("t", fixture(path))]);
        let source = discovery
            .bound_catalog()
            .resolve(&InputId::try_new("t").unwrap());
        assert_eq!(source.unwrap().bbox_prunable(column), prunable, "{path}");
    }
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn shared_image_runtime_rejects_a_context_from_a_different_resource_envelope() {
    use cugeo_geometry_execution::file_query::FileQueryRuntime;
    let library = PathBuf::from(std::env::var_os("CUGEO_GEOMETRY_CUDF_LIBRARY").unwrap());
    let resources = NativeGroupedResources::phase4_development();
    let mut other_resources = resources;
    other_resources.relational_device_bytes /= 2;
    other_resources.composite_device_bytes -= other_resources.relational_device_bytes;
    // SAFETY: the live gate supplies one exact built image. Both runtimes
    // share the cached image.
    let mut first = unsafe {
        NativeGroupedRequestRuntime::load(&library, NativeGroupedRuntimeConfig::new(resources))
    }
    .unwrap();
    let second = unsafe {
        NativeGroupedRequestRuntime::load(
            &library,
            NativeGroupedRuntimeConfig::new(other_resources),
        )
    }
    .unwrap();
    let limits = GroupedRequestLimits::default();
    let context = FileQueryRuntime::create_context(&mut first, limits).unwrap();
    assert!(FileQueryRuntime::context_matches_limits(
        &first, &context, limits
    ));
    assert!(!FileQueryRuntime::context_matches_limits(
        &second, &context, limits
    ));
    drop(context);
}

unsafe extern "C" fn release_field_schema(schema: *mut ArrowSchema) {
    // SAFETY: the consumer calls this once on the live field.
    unsafe { (*schema).release = None };
}

unsafe extern "C" fn release_struct_schema(schema: *mut ArrowSchema) {
    // SAFETY: private_data is the Box `id_schema` leaked, which owns the field.
    unsafe {
        drop(Box::from_raw(
            (*schema)
                .private_data
                .cast::<(ArrowSchema, *mut ArrowSchema)>(),
        ));
        (*schema).release = None;
    }
}

/// A producer's struct schema of one non-nullable Int64 field, `id`.
fn id_schema() -> ArrowSchema {
    let field = Box::into_raw(Box::new((
        ArrowSchema {
            format: c"l".as_ptr(),
            name: c"id".as_ptr(),
            release: Some(release_field_schema),
            ..ArrowSchema::default()
        },
        ptr::null_mut(),
    )));
    // SAFETY: `field` is live until the schema's release frees it.
    let children = unsafe {
        (*field).1 = ptr::addr_of_mut!((*field).0);
        ptr::addr_of_mut!((*field).1)
    };
    ArrowSchema {
        format: c"+s".as_ptr(),
        name: c"".as_ptr(),
        n_children: 1,
        children,
        release: Some(release_struct_schema),
        private_data: field.cast(),
        ..ArrowSchema::default()
    }
}

/// An Arrow source import finishes only in the native context that began
/// it: finishing it in another context of the same runtime is refused with
/// CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, and the context that began an import of no batch
/// finishes it as a table of no rows and the schema's one column.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn an_arrow_source_import_finishes_only_in_the_context_that_began_it() {
    use cugeo_geometry_execution::file_query::FileQueryRuntime;
    let mut runtime = load_runtime();
    let limits = GroupedRequestLimits::default();
    let began = FileQueryRuntime::create_context(&mut runtime, limits).unwrap();
    let other = FileQueryRuntime::create_context(&mut runtime, limits).unwrap();
    let import = runtime
        .begin_arrow_import(&began, id_schema(), &[])
        .unwrap();
    let refused = runtime
        .finish_arrow_import(&other, import)
        .expect_err("another context finished the import");
    assert_eq!(
        refused.status(),
        Some(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH),
        "{refused}"
    );
    let import = runtime
        .begin_arrow_import(&began, id_schema(), &[])
        .unwrap();
    let table = runtime.finish_arrow_import(&began, import).unwrap();
    assert_eq!((table.row_count(), table.column_count()), (0, 1));
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY, SPATIALBENCH_TRIP_PARQUET, SPATIALBENCH_BUILDING_PARQUET; run tools/live_tests.py"]
fn native_parquet_metadata_discovery_keeps_wkb_binary() {
    let library = PathBuf::from(std::env::var_os("CUGEO_GEOMETRY_CUDF_LIBRARY").unwrap());
    let mut files = LocalFileCatalog::new();
    files
        .insert_file(
            "trip",
            PathBuf::from(std::env::var_os("SPATIALBENCH_TRIP_PARQUET").unwrap()),
        )
        .unwrap();
    files
        .insert_file(
            "building",
            PathBuf::from(std::env::var_os("SPATIALBENCH_BUILDING_PARQUET").unwrap()),
        )
        .unwrap();
    let runtime_config =
        NativeGroupedRuntimeConfig::new(NativeGroupedResources::phase4_development());
    // SAFETY: the live gate supplies one exact built image.
    let mut runtime =
        unsafe { NativeGroupedRequestRuntime::load(library, runtime_config) }.unwrap();
    let discovered = runtime
        .discover_local_file_catalog(
            cugeo_geometry_execution::file_query::sql_source_assignments(&files).unwrap(),
            GroupedRequestLimits::default(),
        )
        .unwrap();
    assert_eq!(discovered.declarations().len(), 2);
    assert_eq!(discovered.bound_catalog().len(), 2);
    let trip = discovered
        .declarations()
        .iter()
        .find(|relation| relation.name == "trip")
        .unwrap();
    let pickup = trip
        .fields
        .iter()
        .find(|column| column.name == "t_pickuploc")
        .unwrap();
    assert_eq!(pickup.value_type.data, DataType::Binary);
    let tip = trip
        .fields
        .iter()
        .find(|column| column.name == "t_tip")
        .unwrap();
    assert_eq!(tip.value_type, ValueType::decimal(15, 5, false));
    let building = discovered
        .declarations()
        .iter()
        .find(|relation| relation.name == "building")
        .unwrap();
    let boundary = building
        .fields
        .iter()
        .find(|column| column.name == "b_boundary")
        .unwrap();
    assert_eq!(boundary.value_type.data, DataType::Binary);
}

#[test]
fn product_smoke_topology_lowers_under_the_phase4_contract_target() {
    let sql = sql_catalog();
    for (text, _) in topology_sql() {
        let plan = match cugeo_geometry_sql::compile(&text, &sql, &SqlLimits::default()) {
            CompileOutcome::Compiled(compiled) => compiled.plan,
            other => panic!("product-smoke SQL did not compile: {other:?}"),
        };
        lower_with_options(
            &plan,
            &implementation_for(&plan),
            phase4_target(),
            PhysicalLimits::default(),
            CapabilityLimits::default(),
        )
        .expect("complete product-smoke authority must lower");
    }
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn topology_matrix_and_caller_data_cross_the_product_adapter_to_typed_host_output() {
    // The caller rows (one point, one zone keyed 7) are the checked-in
    // `grouped-topology` Parquet files: grouped requests load projected
    // file sources, and Parquet geometry is WKB decoded by ST_GeomFromWKB.
    // The matrix runs over nullable and over required geometry columns.
    let mut runtime = load_runtime();
    for suffix in ["", "-required"] {
        let discovery = discover(
            &mut runtime,
            &[
                (
                    "points",
                    fixture(&format!("grouped-topology/points{suffix}.parquet")),
                ),
                (
                    "zones",
                    fixture(&format!("grouped-topology/zones{suffix}.parquet")),
                ),
            ],
        );
        for (text, matches) in topology_sql_over("ST_GeomFromWKB(p.geom)", "ST_GeomFromWKB(z.geom)")
        {
            let text = format!("{text} -- points{suffix}");
            let (next, result) = execute_file_query(runtime, &discovery, &text);
            runtime = next;
            let result = result.unwrap_or_else(|error| panic!("{text}: {error}"));
            if matches {
                assert_eq!(result.row_count(), 1, "{text}");
                assert_eq!(result.columns()[0].int64_values().unwrap(), [7], "{text}");
                assert_eq!(
                    result.columns()[0].validity(),
                    Some([1].as_slice()),
                    "{text}"
                );
                assert_eq!(result.columns()[1].int64_values().unwrap(), [1], "{text}");
                assert_eq!(result.columns()[1].validity(), None, "{text}");
            } else {
                assert_eq!(result.row_count(), 0, "{text}");
                assert!(
                    result.columns()[0].int64_values().unwrap().is_empty(),
                    "{text}"
                );
                assert_eq!(
                    result.columns()[0].validity(),
                    Some([].as_slice()),
                    "{text}"
                );
                assert!(
                    result.columns()[1].int64_values().unwrap().is_empty(),
                    "{text}"
                );
                assert_eq!(result.columns()[1].validity(), None, "{text}");
            }
        }
    }
}

fn validate_q8(adapter: &str, result: &GroupedHostResult, expected: &[q8::ResultRow]) {
    assert_eq!(result.row_count(), q8::LIMIT as u64, "{adapter}");
    assert_eq!(result.columns().len(), 3, "{adapter}");
    assert_eq!(result.columns()[0].field().name, "b_buildingkey");
    assert_eq!(result.columns()[1].field().name, "b_name");
    assert_eq!(result.columns()[2].field().name, "nearby_pickup_count");
    let keys = result.columns()[0].int64_values().unwrap();
    let names = result.columns()[1].text_values().unwrap();
    let counts = result.columns()[2].int64_values().unwrap();
    assert_eq!(keys.len(), q8::LIMIT);
    assert_eq!(names.len(), q8::LIMIT);
    assert_eq!(counts.len(), q8::LIMIT);
    let actual = keys
        .iter()
        .zip(names)
        .zip(counts)
        .map(
            |((&building_key, name), &nearby_pickup_count)| q8::ResultRow {
                building_key,
                name: Some(name.clone()),
                nearby_pickup_count,
            },
        )
        .collect::<Vec<_>>();
    q8::validate_result(&actual, expected).unwrap_or_else(|error| panic!("{adapter}: {error}"));
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn wkb_spatialbench_q8_executes_to_ordered_limited_host_rows() {
    // The checked-in Q8 files hold `q8::fixture()`; `building-nonnull` spells
    // its null names "Unnamed" (Q8 groups by a nonnullable name).
    let mut rows = q8::fixture();
    for building in &mut rows.buildings {
        if building.name.is_none() {
            building.name = Some("Unnamed".to_owned());
        }
    }
    let expected = q8::cpu_oracle(&rows, q8::LIMIT).unwrap();
    let root = "spatialbench-q8-local-files";
    let mut runtime = load_runtime();
    let discovery = discover(
        &mut runtime,
        &[
            ("trip", fixture(&format!("{root}/trip.parquet"))),
            (
                "building",
                fixture(&format!("{root}/building-nonnull.parquet")),
            ),
        ],
    );

    // Q8 as `cugeo-geometry-query` executes it: the discovered catalog through the
    // file-query adapter.
    let (_, result) = execute_file_query(runtime, &discovery, q8::SQL);
    validate_q8("file-query adapter", &result.unwrap(), &expected);
}

/// Sorted `(key, count)` groups of a two-column grouped count result; a NULL
/// key is `None` and sorts first, as in the oracle.
fn grouped_counts(text: &str, result: &GroupedHostResult) -> Vec<(Option<i64>, i64)> {
    let rows = usize::try_from(result.row_count()).unwrap();
    assert_eq!(result.columns().len(), 2, "{text}");
    let keys = result.columns()[0].int64_values().unwrap();
    let counts = result.columns()[1].int64_values().unwrap();
    assert_eq!((keys.len(), counts.len()), (rows, rows), "{text}");
    assert_eq!(result.columns()[1].validity(), None, "{text}");
    let valid = |row: usize| {
        result.columns()[0]
            .validity()
            .is_none_or(|validity| validity[row] != 0)
    };
    let mut groups = (0..rows)
        .map(|row| (valid(row).then_some(keys[row]), counts[row]))
        .collect::<Vec<_>>();
    groups.sort_unstable();
    groups
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn topology_boundary_matrix_matches_the_postgis_oracle_in_both_operand_orders() {
    // Half-unit grid points lie exactly on boundaries where Contains/Within
    // differ from Covers/CoveredBy. expected.json is a SQL spatial extension
    // 3.6.4 capture over these WKB bytes.
    let root = "grouped-topology-boundary";
    let oracle: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(fixture(&format!("{root}/expected.json"))).unwrap(),
    )
    .unwrap();
    let mut runtime = load_runtime();
    let mut checked = 0;
    for (nullability, suffix) in [("nullable", ""), ("required", "-required")] {
        for (points, zones, point_geometry, zone_geometry, key) in [
            ("points", "zones", "geom", "geom", "key"),
            ("pickups", "districts", "pickup", "boundary", "district_id"),
        ] {
            let discovery = discover(
                &mut runtime,
                &[
                    (points, fixture(&format!("{root}/{points}{suffix}.parquet"))),
                    (zones, fixture(&format!("{root}/{zones}{suffix}.parquet"))),
                ],
            );
            let point = format!("ST_GeomFromWKB(a.{point_geometry})");
            let zone = format!("ST_GeomFromWKB(b.{zone_geometry})");
            for operation in ["Intersects", "Contains", "Within", "Covers", "CoveredBy"] {
                for (order, arguments) in [
                    ("point-region", format!("{point}, {zone}")),
                    ("region-point", format!("{zone}, {point}")),
                ] {
                    let text = format!(
                        "SELECT b.{key} AS grp, count(*) AS n FROM {points} a JOIN {zones} b \
                         ON ST_{operation}({arguments}) GROUP BY b.{key}"
                    );
                    let expected = oracle["groups"][format!("{nullability}/{operation}/{order}")]
                        .as_array()
                        .unwrap_or_else(|| panic!("no oracle for {text}"))
                        .iter()
                        .map(|group| (group[0].as_i64(), group[1].as_i64().unwrap()))
                        .collect::<Vec<_>>();
                    let (next, result) = execute_file_query(runtime, &discovery, &text);
                    runtime = next;
                    let result = result.unwrap_or_else(|error| panic!("{text}: {error}"));
                    assert_eq!(
                        grouped_counts(&text, &result),
                        expected,
                        "{nullability}: {text}"
                    );
                    checked += 1;
                }
            }
        }
    }
    assert_eq!(checked, 40);
}

/// requirements.rs chooses from physical source sizes discovered before
/// planning, independent of input names and SQL aliases. Merge tier.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn discovered_source_rows_choose_the_largest_stream() {
    let mut runtime = load_runtime();
    let discovered = discover(
        &mut runtime,
        &[
            (
                "fewer",
                fixture("spatialbench-q10-local-files/trip.parquet"),
            ),
            ("more", fixture("spatialbench-q1-local-files/trip.parquet")),
        ],
    );
    let rows = |name: &str| {
        discovered
            .bound_catalog()
            .get(&cugeo_geometry_execution::data::InputId::try_new(name).unwrap())
            .map(|source| source.row_count())
            .unwrap()
            .unwrap()
    };
    assert!(rows("more") > rows("fewer"));
    let sql = "SELECT ST_X(ST_GeomFromWKB(a.t_pickuploc)) AS x, \
        ST_X(ST_GeomFromWKB(b.t_pickuploc)) AS y FROM fewer a JOIN more b \
        ON a.t_tripkey = b.t_tripkey";
    let config = FileQueryConfig::new(
        cugeo_geometry_execution::file_query::install_sql_sources(
            &discovered,
            SqlCatalog::default(),
        )
        .unwrap()
        .0,
    );
    let planned = cugeo_geometry_execution::file_query::plan_file_query(
        sql,
        &config,
        discovered.bound_catalog(),
        cugeo_geometry_execution::data::c_abi::CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] },
    )
    .unwrap();
    let streamed: Vec<_> = planned
        .input_roles()
        .into_iter()
        .filter(|input| input.streamed)
        .map(|input| input.input)
        .collect();
    assert_eq!(streamed, ["more"]);
}
