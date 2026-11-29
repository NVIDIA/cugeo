// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Unit tests for the query CLI: argument parsing, request loading, bootstrap
//! lookup and TSV rendering.

use super::*;

#[test]
fn civil_dates_match_the_proleptic_gregorian_calendar() {
    assert_eq!(civil_from_days(0), (1970, 1, 1));
    assert_eq!(civil_from_days(-1), (1969, 12, 31));
    assert_eq!(civil_from_days(1), (1970, 1, 2));
    assert_eq!(civil_from_days(19_782), (2024, 2, 29));
    assert_eq!(civil_from_days(-25_567), (1900, 1, 1));
    assert_eq!(civil_from_days(2_932_896), (9999, 12, 31));
    assert_eq!(civil_from_days(-719_162), (1, 1, 1));
    assert_eq!(civil_from_days(-719_163), (0, 12, 31));
}

#[test]
fn timestamps_print_as_postgresql_iso_text() {
    use cugeo_geometry_plan::TimeUnit::{Microsecond, Millisecond};
    assert_eq!(timestamp_text(0, Microsecond), "1970-01-01 00:00:00");
    assert_eq!(
        timestamp_text(-1, Microsecond),
        "1969-12-31 23:59:59.999999"
    );
    assert_eq!(timestamp_text(1_500, Millisecond), "1970-01-01 00:00:01.5");
    assert_eq!(
        timestamp_text(1_709_210_096_120_000, Microsecond),
        "2024-02-29 12:34:56.12"
    );
    // 0001-01-01 BC and PostgreSQL's earliest timestamp, 4714-11-24 BC.
    assert_eq!(
        timestamp_text(-62_167_219_200_000_000, Microsecond),
        "0001-01-01 00:00:00 BC"
    );
    assert_eq!(
        timestamp_text(-210_866_803_200_000_000, Microsecond),
        "4714-11-24 00:00:00 BC"
    );
    assert_eq!(
        timestamp_text(i64::MAX, Microsecond),
        "294247-01-10 04:00:54.775807"
    );
}
use crate::source::FileRelation;
#[cfg(feature = "cudf-request")]
use crate::{
    data::HostColumnValues,
    grouped_request::{GroupedHostColumn, GroupedHostResult},
};
#[cfg(feature = "cudf-request")]
use cugeo_geometry_plan::{Field, FieldId, ValueType};
#[cfg(feature = "cudf-request")]
use cugeo_geometry_sql::{SqlCatalog, SqlColumnSchema, SqlRelationSchema};

#[test]
fn published_types_use_postgresql_type_names() {
    use cugeo_geometry_plan::{DataType, TimeUnit};
    let name = |data: DataType| postgres_type_name(&data);
    assert_eq!(name(DataType::Int32), "integer");
    assert_eq!(name(DataType::Int64), "bigint");
    assert_eq!(name(DataType::Float64), "double precision");
    assert_eq!(name(DataType::Numeric), "numeric");
    assert_eq!(
        name(DataType::Decimal {
            precision: 38,
            scale: 0
        }),
        "numeric"
    );
    assert_eq!(
        name(DataType::Timestamp {
            unit: TimeUnit::Millisecond
        }),
        "timestamp without time zone"
    );
    assert_eq!(
        name(DataType::Duration {
            unit: TimeUnit::Microsecond
        }),
        "interval"
    );
}
#[cfg(feature = "cudf-request")]
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(feature = "cudf-request")]
use std::sync::Arc;

static NEXT_TEMP_FILE: AtomicU64 = AtomicU64::new(0);

fn parse(arguments: &[&str]) -> Result<ParseOutcome, CliArgumentError> {
    parse_args(arguments.iter().copied())
}

#[test]
fn device_allocator_library_flag_exists_only_for_test_support() {
    let args = [
        "--sql",
        "q.sql",
        "--table",
        "trip=/t",
        "--device-allocator-library",
        "/lib/allocator.so",
    ];
    #[cfg(feature = "test-device-allocator")]
    {
        let ParseOutcome::Run(config) = parse(&args).unwrap() else {
            panic!("expected run configuration");
        };
        assert_eq!(
            config.device_allocator_library.as_deref(),
            Some(Path::new("/lib/allocator.so"))
        );
        assert!(parse(&args[..5]).is_err());
        assert!(USAGE.contains("--device-allocator-library"));
    }
    #[cfg(not(feature = "test-device-allocator"))]
    {
        let error = parse(&args).unwrap_err().to_string();
        assert!(error.contains("unknown option"), "{error}");
        assert!(!USAGE.contains("--device-allocator-library"));
    }
}

#[test]
fn device_memory_limit_flag_parses_binary_sizes() {
    let limit = |value: &str| {
        parse(&[
            "--sql",
            "q.sql",
            "--table",
            "trip=/t",
            "--device-memory-limit",
            value,
        ])
        .map(|outcome| match outcome {
            ParseOutcome::Run(config) => config.device_memory_limit_bytes,
            ParseOutcome::Help => panic!("expected run configuration"),
        })
    };
    let ParseOutcome::Run(default) = parse(&["--sql", "q.sql", "--table", "trip=/t"]).unwrap()
    else {
        panic!("expected run configuration");
    };
    assert_eq!(default.device_memory_limit_bytes, 0);
    assert_eq!(limit("4GiB").unwrap(), 4 << 30);
    assert_eq!(limit("8G").unwrap(), 8 << 30);
    assert_eq!(limit("1536M").unwrap(), 1536 << 20);
    assert_eq!(limit("1073741824").unwrap(), 1 << 30);
    for bad in ["", "1023M", "4X", "GiB", "-4G", "99999999999T"] {
        assert!(limit(bad).is_err(), "{bad:?} must be rejected");
    }
}

#[test]
fn device_reserve_flag_takes_a_nonzero_size_or_limit() {
    let reserve = |values: &[&str]| {
        let mut arguments = vec!["--sql", "q.sql", "--table", "trip=/t"];
        for value in values {
            arguments.extend_from_slice(&["--device-reserve", value]);
        }
        parse(&arguments).map(|outcome| match outcome {
            ParseOutcome::Run(config) => config.device_reserve,
            ParseOutcome::Help => panic!("expected run configuration"),
        })
    };
    assert_eq!(reserve(&[]).unwrap(), None);
    assert_eq!(
        reserve(&["4GiB"]).unwrap(),
        Some(DeviceReserveRequest::Bytes(4 << 30))
    );
    assert_eq!(
        reserve(&["512M"]).unwrap(),
        Some(DeviceReserveRequest::Bytes(512 << 20))
    );
    assert_eq!(
        reserve(&["1"]).unwrap(),
        Some(DeviceReserveRequest::Bytes(1))
    );
    assert_eq!(
        reserve(&["limit"]).unwrap(),
        Some(DeviceReserveRequest::Limit)
    );
    assert_eq!(DeviceReserveRequest::Limit.requested_bytes(), u64::MAX);
    for bad in ["", "0", "0G", "x", "Limit", "-1G", "99999999999T"] {
        let error = reserve(&[bad]).unwrap_err().to_string();
        assert!(error.contains("--device-reserve"), "{bad:?}: {error}");
    }
    assert!(reserve(&["1G", "2G"]).is_err(), "given twice");
    assert!(parse(&["--sql", "q.sql", "--table", "trip=/t", "--device-reserve"]).is_err());
    let help = USAGE
        .split("--device-reserve SIZE|limit")
        .nth(1)
        .and_then(|rest| rest.split("\n  --").next())
        .expect("--help names --device-reserve");
    assert!(
        help.contains("integrated device") && help.contains("one query"),
        "{help}"
    );
}

#[test]
fn stage_route_flags_select_the_planner_options() {
    let select = |flags: &[&str]| {
        let mut arguments = vec!["--sql", "q.sql", "--table", "trip=/data/trip"];
        arguments.extend_from_slice(flags);
        let ParseOutcome::Run(config) = parse(&arguments).unwrap() else {
            panic!("expected run configuration");
        };
        config.select
    };
    assert_eq!(select(&[]), SelectOptions::default());
    assert_eq!(select(&[]), SelectOptions::stage_route(Fusion::Enabled));
    assert_eq!(
        select(&["--force-generic"]),
        SelectOptions::stage_route(Fusion::Disabled)
    );
    assert!(parse(&["--sql", "q.sql", "--table", "trip=/t", "--force-routed"]).is_err());
    assert!(parse(&["--sql", "q.sql", "--table", "trip=/t", "--base-vocabulary"]).is_err());
    assert!(parse(&["--sql", "q.sql", "--table", "trip=/t", "--stage-route"]).is_err());
}

#[test]
fn unique_key_flags_declare_columns_of_mapped_relations() {
    let keys = |flags: &[&str]| {
        let mut arguments = vec!["--sql", "q.sql", "--table", "trip=/data/trip"];
        arguments.extend_from_slice(flags);
        parse(&arguments).map(|outcome| match outcome {
            ParseOutcome::Run(config) => config.unique_keys,
            ParseOutcome::Help => panic!("expected run configuration"),
        })
    };
    assert!(keys(&[]).unwrap().is_empty());
    assert_eq!(
        keys(&["--unique-key", "trip.T_TripKey", "--unique-key", "trip.id"]).unwrap(),
        UniqueKeys::from([
            ("trip".to_owned(), "id".to_owned()),
            ("trip".to_owned(), "t_tripkey".to_owned()),
        ])
    );
    for bad in ["trip", "trip.", ".id"] {
        let error = keys(&["--unique-key", bad]).unwrap_err().to_string();
        assert!(error.contains("expects RELATION.COLUMN"), "{bad}: {error}");
    }
    let error = keys(&["--unique-key", "zone.id"]).unwrap_err().to_string();
    assert!(error.contains("which no source mapping maps"), "{error}");
    assert!(keys(&["--unique-key"]).is_err());
}

#[test]
fn parses_sql_and_repeatable_table_mappings() {
    let parsed = parse(&[
        "--sql",
        "queries/q8.sql",
        "--table",
        "trip=/data/trip",
        "--table",
        "Building=/data/building=v1",
    ])
    .unwrap();

    let ParseOutcome::Run(config) = parsed else {
        panic!("expected run configuration");
    };
    assert_eq!(config.sql_path, PathBuf::from("queries/q8.sql"));
    assert_eq!(
        config
            .file_catalog
            .get(&FileRelation::new("trip").unwrap())
            .unwrap()
            .path(),
        Some(Path::new("/data/trip"))
    );
    assert_eq!(
        config
            .file_catalog
            .get(&FileRelation::new("building").unwrap())
            .unwrap()
            .path(),
        Some(Path::new("/data/building=v1"))
    );
}

#[test]
fn parses_csv_mappings_with_declared_geometry() {
    use crate::source::{CsvGeometry, CsvSourceOptions, LocalFileFormat};
    let parsed = parse(&[
        "--sql",
        "q.sql",
        "--csv",
        "pts=/data/pts.csv",
        "point:lon,lat@0",
        "--csv",
        "zones=/data/zones.csv",
        "wkt:boundary@",
        "--csv",
        "raw=/data/raw.csv",
        "hexwkb:g@x",
        "--csv",
        "attrs=/data/attrs.csv",
        "none",
    ])
    .unwrap();
    let ParseOutcome::Run(config) = parsed else {
        panic!("expected run configuration");
    };
    let csv = |name: &str| {
        let source = config
            .file_catalog
            .get(&FileRelation::new(name).unwrap())
            .unwrap();
        assert_eq!(source.format(), Some(LocalFileFormat::Csv));
        source.csv().unwrap().clone()
    };
    assert_eq!(
        csv("pts"),
        CsvSourceOptions::new(
            CsvGeometry::PointXy {
                x: "lon".into(),
                y: "lat".into()
            },
            0
        )
    );
    // A suffix that is not all digits belongs to the column name.
    assert_eq!(
        csv("zones").geometry,
        CsvGeometry::Wkt {
            column: "boundary@".into()
        }
    );
    assert_eq!(
        csv("raw").geometry,
        CsvGeometry::HexWkb {
            column: "g@x".into()
        }
    );
    assert_eq!(csv("attrs").geometry, CsvGeometry::None);
    for bad in [
        &["--csv", "pts=/p.csv"][..],
        &["--csv", "pts=/p.csv", "point:lon"],
        &["--csv", "pts=/p.csv", "wkt:"],
        &["--csv", "pts=/p.csv", "geojson:g"],
        &["--csv", "pts=/p.csv", "none@4326"],
        &["--csv", "pts=/p.csv", "point:a,a"],
    ] {
        let mut arguments = vec!["--sql", "q.sql"];
        arguments.extend_from_slice(bad);
        assert!(parse(&arguments).is_err(), "{bad:?}");
    }
    let refusal = |geometry: &str| {
        parse(&["--sql", "q.sql", "--csv", "pts=/p.csv", geometry])
            .unwrap_err()
            .to_string()
    };
    assert!(refusal("wkt:g@4326").contains("declares SRID 4326"));
    assert!(refusal("point:x,y,z").contains("Z is not supported"));
}

#[test]
fn help_must_stand_alone() {
    assert_eq!(parse(&["--help"]).unwrap(), ParseOutcome::Help);
    assert_eq!(
        parse(&["--help", "--sql", "q.sql"])
            .unwrap_err()
            .to_string(),
        "--help cannot be combined with query arguments"
    );
}

#[test]
fn requires_sql_and_accepts_source_free_queries() {
    assert_eq!(
        parse(&["--table", "trip=/data/trip"])
            .unwrap_err()
            .to_string(),
        "required option --sql is missing"
    );
    let ParseOutcome::Run(args) = parse(&["--sql", "q.sql"]).unwrap() else {
        panic!("query arguments expected");
    };
    assert!(args.file_catalog.is_empty());
}

#[test]
fn rejects_unknown_duplicate_and_positional_arguments() {
    assert_eq!(
        parse(&["--wat"]).unwrap_err().to_string(),
        "unknown option \"--wat\""
    );
    assert_eq!(
        parse(&["q.sql"]).unwrap_err().to_string(),
        "unexpected positional argument \"q.sql\""
    );
    assert_eq!(
        parse(&[
            "--sql",
            "a.sql",
            "--sql",
            "b.sql",
            "--table",
            "trip=/data/trip",
        ])
        .unwrap_err()
        .to_string(),
        "--sql may be specified only once"
    );
}

#[test]
fn rejects_malformed_and_duplicate_table_mappings() {
    for mapping in ["trip", "=path", "trip-name=path", "trip="] {
        assert!(
            parse(&["--sql", "q.sql", "--table", mapping]).is_err(),
            "accepted {mapping:?}"
        );
    }
    assert_eq!(
        parse(&[
            "--sql",
            "q.sql",
            "--table",
            "Trip=/one",
            "--table",
            "trip=/two",
        ])
        .unwrap_err()
        .to_string(),
        "duplicate local file mapping for \"public\".\"trip\""
    );
}

#[test]
fn reports_missing_option_values_at_the_option() {
    assert_eq!(
        parse(&["--sql", "--table", "trip=/data/trip"])
            .unwrap_err()
            .to_string(),
        "--sql requires a value"
    );
    assert_eq!(
        parse(&["--sql", "q.sql", "--table"])
            .unwrap_err()
            .to_string(),
        "--table requires a value"
    );
}

#[test]
fn loads_nonempty_sql_into_the_execution_request() {
    let suffix = NEXT_TEMP_FILE.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!(
        "cugeo-geometry-query-{}-{suffix}.sql",
        std::process::id()
    ));
    std::fs::write(&path, "SELECT * FROM trip\n").unwrap();
    let mut file_catalog = LocalFileCatalog::new();
    file_catalog.insert_file("trip", "/data/trip").unwrap();
    let config = QueryCliConfig {
        sql_path: path.clone(),
        file_catalog,
        select: SelectOptions::default(),
        unique_keys: UniqueKeys::new(),
        device_memory_limit_bytes: 0,
        #[cfg(feature = "test-device-allocator")]
        device_allocator_library: None,
        device_reserve: None,
    };

    let request = load_request(config).unwrap();
    std::fs::remove_file(path).unwrap();
    assert_eq!(request.sql, "SELECT * FROM trip\n");
    assert_eq!(
        request
            .file_catalog
            .get(&FileRelation::new("trip").unwrap())
            .unwrap()
            .path(),
        Some(Path::new("/data/trip"))
    );
}

#[test]
fn rejects_an_empty_sql_file() {
    let suffix = NEXT_TEMP_FILE.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!(
        "cugeo-geometry-query-{}-{suffix}.sql",
        std::process::id()
    ));
    std::fs::write(&path, "  \n").unwrap();
    let mut file_catalog = LocalFileCatalog::new();
    file_catalog.insert_file("trip", "/data/trip").unwrap();
    let config = QueryCliConfig {
        sql_path: path.clone(),
        file_catalog,
        select: SelectOptions::default(),
        unique_keys: UniqueKeys::new(),
        device_memory_limit_bytes: 0,
        #[cfg(feature = "test-device-allocator")]
        device_allocator_library: None,
        device_reserve: None,
    };

    let error = load_request(config).unwrap_err();
    std::fs::remove_file(&path).unwrap();
    assert_eq!(
        error.to_string(),
        format!("SQL file {} is empty", path.display())
    );
}

#[cfg(feature = "cudf-request")]
#[test]
fn bootstrap_requires_artifact_paths_and_accepts_an_optional_exact_digest() {
    let values = BTreeMap::from([(
        "CUGEO_GEOMETRY_CUDF_LIBRARY",
        OsString::from("/native/lib.so"),
    )]);
    let bootstrap = NativeQueryBootstrap::from_lookup(|name| values.get(name).cloned()).unwrap();
    assert_eq!(bootstrap.library, Path::new("/native/lib.so"));
    assert_eq!(bootstrap.expected_backend_digest, None);

    let mut pinned = values;
    pinned.insert(
        "CUGEO_GEOMETRY_CUDF_EXPECTED_BACKEND_DIGEST",
        OsString::from("ab".repeat(32)),
    );
    let bootstrap = NativeQueryBootstrap::from_lookup(|name| pinned.get(name).cloned()).unwrap();
    assert_eq!(
        bootstrap.expected_backend_digest,
        Some(CugeoGeometryCudfDigest256 { bytes: [0xab; 32] })
    );
}

#[cfg(feature = "cudf-request")]
#[test]
fn bootstrap_reports_missing_paths_and_malformed_optional_digest() {
    let error = NativeQueryBootstrap::from_lookup(|_| None).unwrap_err();
    assert_eq!(
        error.to_string(),
        "required bootstrap environment variable CUGEO_GEOMETRY_CUDF_LIBRARY is not set"
    );
    let values = BTreeMap::from([
        (
            "CUGEO_GEOMETRY_CUDF_LIBRARY",
            OsString::from("/native/lib.so"),
        ),
        (
            "CUGEO_GEOMETRY_CUDF_EXPECTED_BACKEND_DIGEST",
            OsString::from("not-a-digest"),
        ),
    ]);
    assert_eq!(
        NativeQueryBootstrap::from_lookup(|name| values.get(name).cloned())
            .unwrap_err()
            .to_string(),
        "CUGEO_GEOMETRY_CUDF_EXPECTED_BACKEND_DIGEST must be exactly 64 hexadecimal digits"
    );
}

#[cfg(feature = "cudf-request")]
#[test]
fn local_file_resource_profile_shares_free_device_memory() {
    const MIB: u64 = 1024 * 1024;
    const GIB: u64 = 1024 * MIB;
    // A 48 GiB device with 45 GiB free keeps 6 GiB of headroom, and every
    // domain may use the whole remaining budget.
    let resources = local_file_development_resources(0, 45 * GIB, 48 * GIB, 64 * GIB, 0).unwrap();
    for domain in [
        resources.input_device_bytes,
        resources.spatial_device_bytes,
        resources.relational_device_bytes,
        resources.export_device_bytes,
        resources.composite_device_bytes,
    ] {
        assert_eq!(domain, 39 * GIB);
    }
    assert_eq!(resources.pinned_host_bytes, 64 * GIB);
    // Small devices keep at least 2 GiB of headroom.
    let small = local_file_development_resources(0, 4 * GIB, 8 * GIB, 0, 0).unwrap();
    assert_eq!(small.composite_device_bytes, 2 * GIB);
    assert_eq!(small.pinned_host_bytes, MIB);
    // Other processes holding most of the device shrink the headroom to
    // half of what is free rather than refusing the query up front.
    let crowded = local_file_development_resources(0, 2 * GIB, 48 * GIB, 0, 0).unwrap();
    assert_eq!(crowded.composite_device_bytes, GIB);
    let crowded = local_file_development_resources(0, 9 * GIB, 48 * GIB, 0, 0).unwrap();
    assert_eq!(crowded.composite_device_bytes, 9 * GIB / 2);
    // Only a device with no free MiB is out of memory: a device resource
    // limit with no native status.
    for free in [MIB, 0] {
        let error = local_file_development_resources(0, free, 48 * GIB, 0, 0).unwrap_err();
        assert_eq!(
            (
                error.native_status(),
                error.refusal_class(),
                error.sqlstate(),
                error.exhausts_device_memory(),
                error.exhausts_host_memory(),
            ),
            (
                None,
                Some(crate::failure::RefusalClass::ResourceLimit),
                Some("53200"),
                true,
                false
            ),
            "{error:?}"
        );
    }
    // A device memory limit caps the budget and reaches the context.
    let limited = local_file_development_resources(0, 45 * GIB, 48 * GIB, 0, 4 * GIB).unwrap();
    assert_eq!(limited.composite_device_bytes, 4 * GIB);
    assert_eq!(limited.relational_device_bytes, 4 * GIB);
    assert_eq!(limited.device_memory_limit_bytes, 4 * GIB);
    let roomy = local_file_development_resources(0, 9 * GIB, 48 * GIB, 0, 8 * GIB).unwrap();
    assert_eq!(roomy.composite_device_bytes, 9 * GIB / 2);
    assert_eq!(roomy.device_memory_limit_bytes, 8 * GIB);
}

#[cfg(feature = "cudf-request")]
#[test]
fn compiled_reads_bind_only_referenced_columns_without_renumbering_source_fields() {
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([
            {
                let columns: Vec<_> = ([
                    SqlColumnSchema::new("ignored", ValueType::int64(false)),
                    SqlColumnSchema::new("t_pickuploc", ValueType::binary(false)),
                ])
                .into_iter()
                .collect();
                let source_types = cugeo_geometry_sql::SqlSourceProfile {
                    text: cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "text"),
                    geometry: cugeo_geometry_sql::SqlTypeKey::new("public", "geometry"),
                }
                .columns(&columns);
                SqlRelationSchema::new("public", "trip", "trip", "trip-rows", columns, source_types)
            },
            {
                let columns: Vec<_> = ([
                    SqlColumnSchema::new("ignored", ValueType::int64(false)),
                    SqlColumnSchema::new("b_boundary", ValueType::binary(false)),
                    SqlColumnSchema::new("b_buildingkey", ValueType::int64(false)),
                    SqlColumnSchema::new("b_name", ValueType::text(false)),
                    SqlColumnSchema::new("also_ignored", ValueType::int64(true)),
                ])
                .into_iter()
                .collect();
                let source_types = cugeo_geometry_sql::SqlSourceProfile {
                    text: cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "text"),
                    geometry: cugeo_geometry_sql::SqlTypeKey::new("public", "geometry"),
                }
                .columns(&columns);
                SqlRelationSchema::new(
                    "public",
                    "building",
                    "building",
                    "building-rows",
                    columns,
                    source_types,
                )
            },
        ])
        .unwrap();
    let sql = "SELECT b.b_buildingkey, b.b_name, COUNT(*) AS nearby_pickup_count \
                   FROM trip t JOIN building b ON ST_DWithin(\
                   ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(b.b_boundary), 0.0045) \
                   GROUP BY b.b_buildingkey, b.b_name \
                   ORDER BY nearby_pickup_count DESC, b.b_buildingkey ASC LIMIT 100";

    let compiled =
        crate::file_query::compile(sql, &catalog, &cugeo_geometry_sql::SqlLimits::default())
            .unwrap();
    // Each Read binds, and each source projection scans, only the
    // referenced columns, under their source field ids.
    let reads = |relation: &str| {
        compiled
                .plan
                .graph()
                .relations
                .iter()
                .filter(|bound| {
                    matches!(&bound.kind, cugeo_geometry_plan::BoundRelationKind::Read { input, .. } if input == relation)
                })
                .flat_map(|bound| &bound.fields)
                .map(|field| match &field.lineage {
                    cugeo_geometry_plan::FieldLineage::Input { field: source, .. } => *source,
                    other => panic!("Read field lineage {other:?}"),
                })
                .collect::<Vec<_>>()
    };
    let requirements = cugeo_geometry_plan::derive_input_requirements(
        &compiled.plan,
        &compiled.declarations,
        &catalog.semantics,
    )
    .unwrap();
    let fields = |relation: &str| {
        let projection = requirements
            .iter()
            .find(|projection| projection.input == relation)
            .unwrap();
        let fields = projection
            .fields
            .iter()
            .map(|field| (field.id, field.name.as_str()))
            .collect::<Vec<_>>();
        assert_eq!(
            reads(relation),
            fields.iter().map(|(id, _)| *id).collect::<Vec<_>>()
        );
        fields
    };
    assert_eq!(fields("trip"), [(FieldId(1), "t_pickuploc")]);
    assert_eq!(
        fields("building"),
        [
            (FieldId(1), "b_boundary"),
            (FieldId(2), "b_buildingkey"),
            (FieldId(3), "b_name"),
        ]
    );
}

#[cfg(feature = "cudf-request")]
#[test]
fn tsv_has_a_header_and_unambiguous_null_and_text_escaping() {
    let field = |id, name: &str, value_type| Field {
        id: FieldId(id),
        name: name.into(),
        value_type,
    };
    let result = GroupedHostResult::new(
        2,
        vec![
            GroupedHostColumn::new(
                field(1, "key", ValueType::int64(false)),
                HostColumnValues::Int64(Arc::from([7, 8])),
                None,
            ),
            GroupedHostColumn::new(
                field(2, "name", ValueType::text(true)),
                HostColumnValues::Text(Arc::from([
                    String::from("a\\b\tc\nd\r"),
                    String::from("ignored-null-payload"),
                ])),
                Some(vec![1, 0]),
            ),
            GroupedHostColumn::new(
                field(3, "blob", ValueType::binary(false)),
                HostColumnValues::Binary(Arc::from([vec![0x00, 0xab, 0x5c], vec![]])),
                None,
            ),
            GroupedHostColumn::new(
                field(
                    4,
                    "shape",
                    ValueType::geometry([cugeo_geometry_plan::Family::Polygon], true),
                ),
                HostColumnValues::Binary(Arc::from([
                    vec![0x01, 0x03, 0, 0, 0, 0, 0, 0, 0],
                    vec![],
                ])),
                Some(vec![1, 0]),
            ),
        ],
    );
    let mut output = Vec::new();
    write_tsv(&result, &mut output).unwrap();
    // Binary is PostgreSQL's bytea hex output with its backslash escaped;
    // geometry is the reference's geometry_out, upper-case hex EWKB.
    assert_eq!(
        String::from_utf8(output).unwrap(),
        "key\tname\tblob\tshape\n7\ta\\\\b\\tc\\nd\\r\t\\\\x00ab5c\t010300000000000000\n\
         8\t\\N\t\\\\x\t\\N\n"
    );
}

#[cfg(feature = "cudf-request")]
#[test]
fn iso_wkb_geometry_has_no_tsv_output() {
    use crate::file_query::ResultGeometryEncoding;
    let geometry = Field {
        id: FieldId(1),
        name: "g".into(),
        value_type: ValueType::geometry([cugeo_geometry_plan::Family::Point], false),
    };
    let point = vec![
        0x01, 0x01, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    ];
    let column =
        GroupedHostColumn::new(geometry, HostColumnValues::Binary(Arc::from([point])), None);
    assert_eq!(
        column.geometry_encoding(),
        Some(ResultGeometryEncoding::Ewkb)
    );
    let iso = column.with_geometry_encoding(ResultGeometryEncoding::IsoWkb);
    assert_eq!(
        iso.geometry_encoding(),
        Some(ResultGeometryEncoding::IsoWkb)
    );
    let mut output = Vec::new();
    assert!(matches!(
        write_tsv(&GroupedHostResult::new(1, vec![iso]), &mut output),
        Err(LocalFileQueryError::Query(_))
    ));
    assert!(output.is_empty());
    let int64 = GroupedHostColumn::new(
        Field {
            id: FieldId(2),
            name: "n".into(),
            value_type: ValueType::int64(false),
        },
        HostColumnValues::Int64(Arc::from([1])),
        None,
    )
    .with_geometry_encoding(ResultGeometryEncoding::IsoWkb);
    assert_eq!(int64.geometry_encoding(), None);
}

#[cfg(feature = "cudf-request")]
#[test]
fn a_native_resource_failure_before_the_adapter_reaches_a_session_as_a_resource_limit() {
    use crate::data::c_abi::{
        CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED, CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED,
        CUGEO_GEOMETRY_CUDF_IO_ERROR, CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,
    };
    use crate::native_grouped_request::NativeGroupedRequestError;
    for status in [
        CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,
        CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED,
    ] {
        let failure = native_query_error(
            FileQueryStage::InputLoad,
            NativeGroupedRequestError::native_for_test(
                "cugeo_geometry_cudf_csv_source_read",
                status,
                "csv",
            ),
        );
        let LocalFileQueryError::Failed(error) = &failure else {
            panic!("a native failure is a typed query failure");
        };
        assert_eq!(error.stage(), FileQueryStage::InputLoad);
        assert!(error.exhausts_device_memory());
        match session::session_error(failure, 7, 1) {
            LocalFileQueryError::ResourceLimit {
                error,
                memory:
                    ExhaustedMemory::Device {
                        retained_device_bytes,
                        retained_results,
                    },
            } => {
                assert_eq!((retained_device_bytes, retained_results), (7, 1));
                assert_eq!(error.native_status(), Some(status));
                assert_eq!(
                    error.refusal_class(),
                    Some(crate::failure::RefusalClass::ResourceLimit)
                );
            }
            other => panic!("status {status}: expected a resource limit, got {other:?}"),
        }
    }
    let failure = native_query_error(
        FileQueryStage::InputLoad,
        NativeGroupedRequestError::native_for_test(
            "cugeo_geometry_cudf_parquet_source_read",
            CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED,
            "pinned and pageable host memory refused 4096 bytes",
        ),
    );
    let LocalFileQueryError::Failed(error) = &failure else {
        panic!("a native failure is a typed query failure");
    };
    assert!(error.exhausts_resources() && error.exhausts_host_memory());
    assert!(!error.exhausts_device_memory());
    assert_eq!(error.sqlstate(), Some("53200"));
    let error = session::session_error(failure, 7, 1);
    let rendered = error.to_string();
    match error {
        LocalFileQueryError::ResourceLimit {
            error,
            memory: ExhaustedMemory::Host,
        } => {
            assert_eq!(
                error.native_status(),
                Some(CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED)
            );
            assert_eq!(
                error.refusal_class(),
                Some(crate::failure::RefusalClass::ResourceLimit)
            );
            assert!(
                rendered.contains("resource limit: host memory ran out"),
                "{rendered}"
            );
            assert!(!rendered.contains("device bytes"), "{rendered}");
        }
        other => panic!("expected a host resource limit, got {other:?}"),
    }
    let failure = native_query_error(
        FileQueryStage::InputLoad,
        NativeGroupedRequestError::native_for_test(
            "cugeo_geometry_cudf_csv_source_read",
            CUGEO_GEOMETRY_CUDF_IO_ERROR,
            "device memory limit exceeded",
        ),
    );
    let error = session::session_error(failure, 7, 1);
    let LocalFileQueryError::Failed(stage_failure) = &error else {
        panic!("expected a typed stage failure, got {error:?}");
    };
    assert_eq!(
        stage_failure.native_status(),
        Some(CUGEO_GEOMETRY_CUDF_IO_ERROR)
    );
    assert_eq!(stage_failure.refusal_class(), None);
    assert_eq!(error.native_status(), Some(CUGEO_GEOMETRY_CUDF_IO_ERROR));
}

#[cfg(feature = "cudf-request")]
#[test]
fn a_capability_gap_found_before_any_native_call_is_a_planner_refusal() {
    use crate::file_query::RejectionLayer;
    use crate::native_grouped_request::NativeGroupedRequestError;
    let LocalFileQueryError::Failed(error) = native_query_error(
        FileQueryStage::InputLoad,
        NativeGroupedRequestError::capability_gap("source routing", "GeoJSON"),
    ) else {
        panic!("a capability gap is a typed query failure");
    };
    assert_eq!(
        (error.refusal_class(), error.layer(), error.native_status()),
        (
            Some(RefusalClass::MissingCapability),
            RejectionLayer::Planner,
            None
        )
    );
}

/// Every native status a stage fails with gives the failure the refusal
/// class, SQLSTATE and exhaustion of
/// `tests/support/native_status_expectations.rs`.
#[cfg(feature = "cudf-request")]
#[test]
fn native_statuses_map_to_their_refusal_classes() {
    use crate::failure::RefusalClass;
    use crate::file_query::native_status_expectations;
    use crate::native_grouped_request::NativeGroupedRequestError;
    let mut compared = 0;
    for &(name, status) in crate::data::c_abi::CUGEO_GEOMETRY_CUDF_STATUSES {
        if status == crate::data::c_abi::CUGEO_GEOMETRY_CUDF_SUCCESS {
            continue;
        }
        let LocalFileQueryError::Failed(error) = native_query_error(
            FileQueryStage::Execution,
            NativeGroupedRequestError::native_for_test(
                "cugeo_geometry_cudf_execute",
                status,
                "values",
            ),
        ) else {
            panic!("a native failure is a typed query failure");
        };
        let expected = native_status_expectations::expected(name);
        assert_eq!(
            (
                error.refusal_class().map(RefusalClass::as_str),
                error.native_status(),
                error.sqlstate(),
                error.exhausts_resources(),
                error.exhausts_host_memory(),
                error.exhausts_device_memory(),
            ),
            (
                expected.refusal,
                Some(status),
                expected.sqlstate,
                expected.exhausts_resources,
                expected.exhausts_host_memory,
                expected.exhausts_resources && !expected.exhausts_host_memory,
            ),
            "{name}"
        );
        compared += 1;
    }
    assert_eq!(compared, native_status_expectations::EXPECTED.len());
}

#[cfg(feature = "cudf-request")]
#[test]
fn an_image_a_library_loaded_first_keeps_out_is_a_classified_bootstrap_refusal() {
    use crate::native_grouped_request::ConflictingLibrary;
    let failure = CliFailure::Run(LocalFileQueryError::ConflictingLibrary(
        ConflictingLibrary {
            soname: "librmm.so",
            resident: PathBuf::from("/wheel/librmm.so"),
            missing_symbol: "_ZN3rmm10_RMM_26_121aEv".to_owned(),
        },
    ));
    let record = failure.record();
    assert_eq!(failure.kind(), CliFailureKind::Bootstrap);
    for (field, value) in [
        ("kind", serde_json::json!("bootstrap")),
        ("stage", serde_json::Value::Null),
        ("layer", serde_json::Value::Null),
        ("refusal_class", serde_json::json!("missing_capability")),
        ("native_status", serde_json::Value::Null),
        ("sql_code", serde_json::Value::Null),
        ("sqlstate", serde_json::json!("0A000")),
        ("device_memory_exhausted", serde_json::json!(false)),
    ] {
        assert_eq!(record[field], value, "{field}");
    }
}

/// A native failure outside any query stage keeps its status, at bootstrap
/// and while sizing a query: the error and its CLI record have the refusal
/// class, SQLSTATE and exhaustion of
/// `tests/support/native_status_expectations.rs` and the native layer, and
/// the variant, never the status or the message, decides the CLI kind. A
/// check Rust makes has no status and no layer.
#[cfg(feature = "cudf-request")]
#[test]
fn a_native_failure_outside_a_stage_keeps_its_status() {
    use crate::file_query::native_status_expectations;
    use crate::native_grouped_request::NativeGroupedRequestError;
    type Variant = fn(Box<NativeGroupedRequestError>) -> LocalFileQueryError;
    let variants: [(Variant, CliFailureKind); 2] = [
        (LocalFileQueryError::Native, CliFailureKind::Bootstrap),
        (LocalFileQueryError::QuerySizing, CliFailureKind::Query),
    ];
    let mut compared = 0;
    for &(name, status) in crate::data::c_abi::CUGEO_GEOMETRY_CUDF_STATUSES {
        if status == crate::data::c_abi::CUGEO_GEOMETRY_CUDF_SUCCESS {
            continue;
        }
        let expected = native_status_expectations::expected(name);
        for (variant, kind) in variants {
            let error = variant(Box::new(NativeGroupedRequestError::native_for_test(
                "cugeo_geometry_cudf_device_reserve_get",
                status,
                "reserve",
            )));
            assert_eq!(
                (
                    error.native_status(),
                    error.refusal_class().map(RefusalClass::as_str),
                    error.sqlstate(),
                ),
                (Some(status), expected.refusal, expected.sqlstate),
                "{name}"
            );
            let failure = CliFailure::Run(error);
            assert_eq!(failure.kind(), kind, "{name}");
            let record = failure.record();
            assert_eq!(
                (
                    &record["kind"],
                    &record["stage"],
                    &record["layer"],
                    &record["native_status"],
                    &record["refusal_class"],
                    &record["sqlstate"],
                    &record["device_memory_exhausted"],
                    &record["host_memory_exhausted"],
                ),
                (
                    &serde_json::json!(kind.as_str()),
                    &serde_json::Value::Null,
                    &serde_json::json!("native"),
                    &serde_json::json!(status),
                    &serde_json::json!(expected.refusal),
                    &serde_json::json!(expected.sqlstate),
                    &serde_json::json!(
                        expected.exhausts_resources && !expected.exhausts_host_memory
                    ),
                    &serde_json::json!(expected.exhausts_host_memory),
                ),
                "{name}"
            );
        }
        compared += 1;
    }
    assert_eq!(compared, native_status_expectations::EXPECTED.len());
    for ((variant, kind), message) in variants.into_iter().zip([
        "native bootstrap failed: device memory: cuInit returned CUDA status 100",
        "sizing the query's device memory: device memory: cuInit returned CUDA status 100",
    ]) {
        let failure = CliFailure::Run(variant(Box::new(NativeGroupedRequestError::check(
            "device memory",
            "device memory: cuInit returned CUDA status 100",
        ))));
        assert_eq!(failure.kind(), kind);
        let record = failure.record();
        assert_eq!(record["message"], message);
        for field in ["layer", "native_status", "refusal_class", "sqlstate"] {
            assert_eq!(record[field], serde_json::Value::Null, "{field}");
        }
        for field in ["device_memory_exhausted", "host_memory_exhausted"] {
            assert_eq!(record[field], false, "{field}");
        }
    }
}

/// A check Rust makes outside a stage that found no device memory to give
/// is a device resource limit by its code, whatever its text: the class,
/// exhaustion and SQLSTATE of `CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED`, without a stage,
/// layer or native status. A plain check whose text reads as exhaustion is
/// no refusal. A session reports such a sizing as its device resource
/// limit, naming what its live results retain.
#[cfg(feature = "cudf-request")]
#[test]
fn a_check_that_found_no_device_memory_is_a_device_resource_limit_by_code() {
    use crate::native_grouped_request::NativeGroupedRequestError;
    let exhausted =
        || NativeGroupedRequestError::device_memory_exhausted("device memory", "a budget of zero");
    let plain = || {
        NativeGroupedRequestError::check("device memory", "device 0 is out of memory: 0 bytes free")
    };
    let classes = |error: &LocalFileQueryError| {
        (
            error.stage_failure().is_none(),
            error.layer(),
            error.native_status(),
            error.refusal_class(),
            error.sqlstate(),
            error.exhausts_device_memory(),
            error.exhausts_host_memory(),
        )
    };
    let refused = (
        true,
        None,
        None,
        Some(crate::failure::RefusalClass::ResourceLimit),
        Some("53200"),
        true,
        false,
    );
    let unclassified = (true, None, None, None, None, false, false);
    for variant in [
        LocalFileQueryError::Native,
        LocalFileQueryError::QuerySizing,
    ] {
        assert_eq!(classes(&variant(Box::new(exhausted()))), refused);
        assert_eq!(classes(&variant(Box::new(plain()))), unclassified);
    }

    let record = CliFailure::Run(LocalFileQueryError::native(exhausted())).record();
    for (field, value) in [
        ("kind", serde_json::json!("bootstrap")),
        ("stage", serde_json::Value::Null),
        ("layer", serde_json::Value::Null),
        ("native_status", serde_json::Value::Null),
        ("refusal_class", serde_json::json!("resource_limit")),
        ("sqlstate", serde_json::json!("53200")),
        ("device_memory_exhausted", serde_json::json!(true)),
        ("host_memory_exhausted", serde_json::json!(false)),
    ] {
        assert_eq!(record[field], value, "{field}");
    }

    let error = session::session_error(
        LocalFileQueryError::QuerySizing(Box::new(exhausted())),
        7,
        1,
    );
    assert_eq!(classes(&error), refused);
    match &error {
        LocalFileQueryError::ResourceLimit {
            error: sizing,
            memory:
                ExhaustedMemory::Device {
                    retained_device_bytes: 7,
                    retained_results: 1,
                },
        } => assert!(
            matches!(**sizing, LocalFileQueryError::QuerySizing(_)),
            "{sizing:?}"
        ),
        other => panic!("expected a device resource limit, got {other:?}"),
    }
    assert_eq!(CliFailure::Run(error).kind(), CliFailureKind::Query);
    let error = session::session_error(LocalFileQueryError::QuerySizing(Box::new(plain())), 7, 1);
    assert!(
        matches!(error, LocalFileQueryError::QuerySizing(_)),
        "{error:?}"
    );
}

/// A device whose pool releases `trim` bytes of its reserve to the free
/// figure right after native reading number `release_after` (1-based), or
/// after every reading when `release_every`; it records which readings a
/// session took.
#[cfg(feature = "cudf-request")]
struct ReleasingDevice {
    state: std::cell::RefCell<ReleasingDeviceState>,
}

#[cfg(feature = "cudf-request")]
struct ReleasingDeviceState {
    free: u64,
    reserve: u64,
    trim: u64,
    readings: Vec<&'static str>,
    release_after: Option<usize>,
    release_every: bool,
}

#[cfg(feature = "cudf-request")]
impl ReleasingDevice {
    fn new(free: u64, reserve: u64, trim: u64, release_after: Option<usize>) -> Self {
        Self {
            state: std::cell::RefCell::new(ReleasingDeviceState {
                free,
                reserve,
                trim,
                readings: Vec::new(),
                release_after,
                release_every: false,
            }),
        }
    }

    fn read(&self, which: &'static str) -> u64 {
        let mut state = self.state.borrow_mut();
        let value = if which == "free" {
            state.free
        } else {
            state.reserve
        };
        state.readings.push(which);
        let count = state.readings.len();
        if state.release_every || state.release_after == Some(count) {
            let trim = state.trim.min(state.reserve);
            state.reserve -= trim;
            state.free += trim;
        }
        value
    }

    fn readings(&self) -> Vec<&'static str> {
        self.state.borrow().readings.clone()
    }
}

#[cfg(feature = "cudf-request")]
impl DeviceMemoryReadings for ReleasingDevice {
    fn free_bytes(
        &self,
        _: i32,
    ) -> Result<u64, crate::native_grouped_request::NativeGroupedRequestError> {
        Ok(self.read("free"))
    }
    fn pool_reserve_bytes(
        &self,
        _: i32,
    ) -> Result<u64, crate::native_grouped_request::NativeGroupedRequestError> {
        Ok(self.read("reserve"))
    }
}

/// A release of the pool's reserve between a pool session's readings never
/// understates its room: the free and reserve bytes total 10 GiB before and
/// after a 3 GiB release, wherever among the readings it lands, and a
/// sample that saw it is taken again.
#[cfg(feature = "cudf-request")]
#[test]
fn a_release_between_the_readings_never_understates_a_pool_sessions_room() {
    const GIB: u64 = 1 << 30;
    let room = |release_after| {
        let device = ReleasingDevice::new(6 * GIB, 4 * GIB, 3 * GIB, release_after);
        let room = session_device_room(&device, 0, None).unwrap();
        (room, device.readings())
    };
    let releases = [None, Some(1), Some(2), Some(3)];
    let sampled: Vec<_> = releases.iter().map(|&release| room(release)).collect();
    for (release, (room, _)) in releases.iter().zip(&sampled) {
        assert_eq!(room.bytes(), 10 * GIB, "release after reading {release:?}");
    }
    let readings: Vec<_> = sampled.iter().map(|(_, readings)| readings.len()).collect();
    assert_eq!(sampled[0].1, ["reserve", "free", "reserve"]);
    // A release after the first or second reading is seen by the sample's
    // second reserve reading, so the sample is taken again.
    assert_eq!(readings, [3, 6, 6, 3]);
}

/// A device whose readings follow a script, one value per reading in order.
#[cfg(feature = "cudf-request")]
struct ScriptedDevice(std::cell::RefCell<std::collections::VecDeque<(&'static str, u64)>>);

#[cfg(feature = "cudf-request")]
impl ScriptedDevice {
    fn read(&self, which: &'static str) -> u64 {
        let (expected, value) = self.0.borrow_mut().pop_front().expect("a scripted reading");
        assert_eq!(which, expected);
        value
    }
}

#[cfg(feature = "cudf-request")]
impl DeviceMemoryReadings for ScriptedDevice {
    fn free_bytes(
        &self,
        _: i32,
    ) -> Result<u64, crate::native_grouped_request::NativeGroupedRequestError> {
        Ok(self.read("free"))
    }
    fn pool_reserve_bytes(
        &self,
        _: i32,
    ) -> Result<u64, crate::native_grouped_request::NativeGroupedRequestError> {
        Ok(self.read("reserve"))
    }
}

/// A pool session whose readings never settle takes the smallest room a
/// sample gave, counting each sample's smaller reserve reading, after
/// `POOL_ROOM_SAMPLES` samples and no more.
#[cfg(feature = "cudf-request")]
#[test]
fn an_unsettled_pool_room_takes_the_smallest_sample() {
    const GIB: u64 = 1 << 30;
    let samples = [(8, 2, 7), (6, 2, 5), (5, 4, 4), (9, 1, 8)];
    assert_eq!(samples.len(), POOL_ROOM_SAMPLES);
    let device = ScriptedDevice(std::cell::RefCell::new(
        samples
            .iter()
            .flat_map(|&(before, free, after)| {
                [
                    ("reserve", before * GIB),
                    ("free", free * GIB),
                    ("reserve", after * GIB),
                ]
            })
            .collect(),
    ));
    let room = session_device_room(&device, 0, None).unwrap();
    assert!(device.0.borrow().is_empty());
    assert_eq!(
        room,
        SessionDeviceRoom {
            free: 2 * GIB,
            reserve: 5 * GIB,
        }
    );
}

/// A session with an application allocator sizes its room from the device's
/// free bytes and its allocator's report, never from the process pool's
/// reserve, which it does not read even while the pool holds one.
#[cfg(feature = "cudf-request")]
#[test]
fn an_allocator_session_does_not_count_the_pools_reserve() {
    const GIB: u64 = 1 << 30;
    let device = ReleasingDevice::new(6 * GIB, 4 * GIB, 0, None);
    let room = session_device_room(&device, 0, Some(GIB)).unwrap();
    assert_eq!(
        room,
        SessionDeviceRoom {
            free: 6 * GIB,
            reserve: GIB,
        }
    );
    assert_eq!(device.readings(), ["free"]);
}

#[test]
fn filegdb_cli_preserves_exact_layer_and_path() {
    let ParseOutcome::Run(config) =
        parse(&["--sql", "q.sql", "--filegdb", "t=/data/a.gdb", "Points"]).unwrap()
    else {
        panic!("query configuration");
    };
    let source = config
        .file_catalog
        .get(&FileRelation::new("t").unwrap())
        .unwrap();
    assert_eq!(source.path(), Some(Path::new("/data/a.gdb")));
    assert_eq!(source.layer().unwrap().layer, "Points");
    assert!(parse(&["--sql", "q.sql", "--filegdb", "t=/data/a.gdb"]).is_err());
    assert!(parse(&["--sql", "q.sql", "--filegdb", "t=/data/a.gdb", ""]).is_err());
}

#[test]
fn kml_cli_selects_exact_layers_and_single_layer_sources() {
    let ParseOutcome::Run(args) =
        parse(&["--sql", "q.sql", "--kml", "t=/data/a.xml", "Folder é 水"]).unwrap()
    else {
        panic!("query")
    };
    let source = args.file_catalog.iter().next().unwrap();
    assert_eq!(source.format(), Some(crate::source::LocalFileFormat::Kml));
    assert_eq!(source.layer().unwrap().layer, "Folder é 水");
    assert!(parse(&["--sql", "q.sql", "--table", "t=/data/a.kml"]).is_ok());
    assert!(parse(&["--sql", "q.sql", "--kml", "t=/data/a.kml"]).is_err());
}

#[test]
fn osm_pbf_cli_requires_a_layer_and_selects_the_explicit_reader() {
    for layer in [
        "points",
        "lines",
        "multilinestrings",
        "multipolygons",
        "other_relations",
    ] {
        let ParseOutcome::Run(args) =
            parse(&["--sql", "q.sql", "--osm-pbf", "t=/data/a.pbf", layer]).unwrap()
        else {
            panic!("query")
        };
        let source = args.file_catalog.iter().next().unwrap();
        assert_eq!(
            source.format(),
            Some(crate::source::LocalFileFormat::OsmPbf)
        );
        assert_eq!(source.layer().unwrap().layer, layer);
    }
    assert!(parse(&["--sql", "q.sql", "--osm-pbf", "t=/data/a.pbf"]).is_err());
    assert!(parse(&["--sql", "q.sql", "--osm-pbf", "t=/data/a.pbf", ""]).is_err());
    assert!(parse(&["--sql", "q.sql", "--table", "t=/data/a.osm.pbf"]).is_err());
}
