// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_geometry_execution::source::{
    FileCatalogError, FileRelation, FileSource, LocalFileCatalog, LocalFileFormat,
    DEFAULT_FILE_SCHEMA,
};
use std::path::Path;

#[test]
fn generic_file_sources_use_shared_detection_and_explicit_overrides() {
    let mut catalog = LocalFileCatalog::new();
    for (name, path, format) in [
        ("trip", "/data/trip.PARQUET", None),
        ("zones", "/data/zones", None),
        ("odd", "/data/opaque.bin", Some("PARQUET")),
    ] {
        let source: FileSource = serde_json::from_value(serde_json::json!({
            "path": path, "format": format,
        }))
        .unwrap();
        catalog.insert_file_source("public", name, source).unwrap();
        assert_eq!(
            catalog
                .get(&FileRelation::new(name).unwrap())
                .unwrap()
                .path(),
            Some(Path::new(path))
        );
    }
}

#[test]
fn generic_file_sources_reject_unknown_formats_options_and_fields() {
    let mut catalog = LocalFileCatalog::new();
    for source in [
        serde_json::json!({"path": "/data/input.csv"}),
        serde_json::json!({"path": "/data/input", "format": "unknown"}),
        serde_json::json!({"path": "/data/input.parquet", "options": {"ignored": true}}),
        serde_json::json!({"path": ""}),
    ] {
        let source = serde_json::from_value(source).unwrap();
        assert!(catalog
            .insert_file_source("public", "input", source)
            .is_err());
        assert!(catalog.is_empty());
    }
    assert!(serde_json::from_value::<FileSource>(serde_json::json!({
        "path": "/data/input.parquet", "typo": true,
    }))
    .is_err());
}

#[cfg(feature = "cudf-request")]
#[test]
fn a_missing_reader_is_a_missing_capability_and_an_unknown_extension_is_invalid() {
    use cugeo_geometry_execution::failure::RefusalClass;
    let mut catalog = LocalFileCatalog::new();
    for (source, class) in [
        (serde_json::json!({"path": "/data/input.csv"}), None),
        (
            serde_json::json!({"path": "/data/input", "format": "orc"}),
            Some(RefusalClass::MissingCapability),
        ),
        (
            serde_json::json!({"path": "/data/input.parquet", "options": {"x": 1}}),
            Some(RefusalClass::MissingCapability),
        ),
        (serde_json::json!({"path": "/data/input.xyz"}), None),
    ] {
        let source = serde_json::from_value(source).unwrap();
        let error = catalog
            .insert_file_source("public", "input", source)
            .unwrap_err();
        assert_eq!(error.refusal_class(), class, "{error}");
    }
}

#[test]
fn maps_unqualified_and_qualified_relations_deterministically() {
    let mut catalog = LocalFileCatalog::new();
    catalog
        .insert_qualified_file("analytics", "zones", "/data/zones")
        .unwrap();
    catalog.insert_file("trip", "/data/trip.parquet").unwrap();
    catalog.insert_file("building", "/data/building").unwrap();

    let actual = catalog
        .iter()
        .map(|source| {
            (
                source.relation().to_string(),
                source.path().unwrap().to_path_buf(),
            )
        })
        .collect::<Vec<_>>();
    assert_eq!(
        actual,
        vec![
            ("\"analytics\".\"zones\"".into(), "/data/zones".into()),
            ("\"public\".\"building\"".into(), "/data/building".into()),
            ("\"public\".\"trip\"".into(), "/data/trip.parquet".into()),
        ]
    );
    assert_eq!(
        FileRelation::new("trip").unwrap().schema(),
        DEFAULT_FILE_SCHEMA
    );
    assert_eq!(
        catalog
            .get(&FileRelation::new("trip").unwrap())
            .unwrap()
            .format(),
        Some(LocalFileFormat::Parquet)
    );
}

#[test]
fn rejects_invalid_names_paths_and_duplicate_relations_without_mutation() {
    assert!(matches!(
        FileRelation::new(""),
        Err(FileCatalogError::InvalidIdentifier {
            component: "relation",
            ..
        })
    ));
    assert!(matches!(
        FileRelation::qualified("", "trip"),
        Err(FileCatalogError::InvalidIdentifier {
            component: "schema",
            ..
        })
    ));
    assert!(FileRelation::new("x".repeat(64)).is_err());

    let mut catalog = LocalFileCatalog::new();
    assert!(matches!(
        catalog.insert_file("trip", Path::new("")),
        Err(FileCatalogError::InvalidPath(_))
    ));
    assert!(catalog.is_empty());

    catalog
        .insert_file("trip", "relative/trip.parquet")
        .unwrap();
    assert!(matches!(
        catalog.insert_file("trip", "/different/trip.parquet"),
        Err(FileCatalogError::DuplicateRelation(_))
    ));
    assert_eq!(catalog.len(), 1);
    assert_eq!(
        catalog
            .get(&FileRelation::new("trip").unwrap())
            .unwrap()
            .path(),
        Some(Path::new("relative/trip.parquet"))
    );
}

#[cfg(feature = "cudf-request")]
mod sql_binding {
    use super::*;
    use cugeo_geometry_execution::{
        data::InputId,
        file_query::sql_source_assignments,
        source::{BoundFileCatalog, BoundParquetSource},
    };
    use cugeo_geometry_plan::{Field, FieldId, InputSchema, Shape, ValueType};
    use cugeo_geometry_sql::{compile, CompileOutcome, SqlCatalog, SqlLimits, SqlTable};
    use std::collections::BTreeMap;

    fn table(schema: &str, name: &str, input: &str) -> SqlTable {
        SqlTable {
            schema: schema.into(),
            name: name.into(),
            source_types: [(
                FieldId(1),
                cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "int8"),
            )]
            .into(),
            declaration: InputSchema {
                name: input.into(),
                fields: vec![Field {
                    id: FieldId(1),
                    name: "id".into(),
                    value_type: ValueType::int64(false),
                }],
                shape: Shape::Relation,
                row_domain: format!("{input}-rows"),
                active_geometry: None,
                host: None,
            },
            plain_relation: true,
            geometry_typmods: BTreeMap::new(),
        }
    }

    #[test]
    fn binds_exact_sql_relations_to_canonical_plan_inputs() {
        let mut files = LocalFileCatalog::new();
        files.insert_file("trip", "/data/trip.parquet").unwrap();
        files.insert_file("building", "/data/building").unwrap();
        let sql = SqlCatalog {
            tables: vec![
                table("public", "building", "spatialbench-building"),
                table("public", "trip", "spatialbench-trip"),
            ],
            ..SqlCatalog::default()
        };

        let bound = BoundFileCatalog::new(
            [
                ("building", "spatialbench-building"),
                ("trip", "spatialbench-trip"),
            ]
            .into_iter()
            .map(|(relation, input)| {
                BoundParquetSource::new(
                    files.get(&FileRelation::new(relation).unwrap()).unwrap(),
                    InputId::try_new(input).unwrap(),
                )
            }),
        )
        .unwrap();
        assert!(matches!(
            compile("SELECT id FROM trip", &sql, &SqlLimits::default()),
            CompileOutcome::Compiled(_)
        ));
        assert_eq!(bound.len(), 2);
        let trip = InputId::try_new("spatialbench-trip").unwrap();
        assert_eq!(
            bound.require(&trip).unwrap().path(),
            Some(Path::new("/data/trip.parquet"))
        );
        assert_eq!(
            bound
                .iter()
                .map(|source| source.input().as_str())
                .collect::<Vec<_>>(),
            vec!["spatialbench-building", "spatialbench-trip"]
        );
        let missing = InputId::try_new("missing").unwrap();
        assert!(matches!(
            bound.require(&missing),
            Err(FileCatalogError::MissingInput(input)) if input == "missing"
        ));
    }

    #[test]
    fn preserves_quoted_schema_and_relation_catalog_identities() {
        let relation = FileRelation::qualified("Tenant.Space", "Trip\"2026").unwrap();
        assert_eq!(relation.to_string(), "\"Tenant.Space\".\"Trip\"\"2026\"");

        let mut files = LocalFileCatalog::new();
        files.insert(relation, "relative/trip.parquet").unwrap();
        let sql = SqlCatalog {
            tables: vec![table("Tenant.Space", "Trip\"2026", "trip-input")],
            ..SqlCatalog::default()
        };

        let compiled = compile(
            "SELECT id FROM \"Tenant.Space\".\"Trip\"\"2026\"",
            &sql,
            &SqlLimits::default(),
        );
        assert!(matches!(compiled, CompileOutcome::Compiled(_)));

        let assignments = sql_source_assignments(&files).unwrap();
        assert_eq!(assignments[0].0.input().as_str(), "Tenant.Space.Trip\"2026");
        let input = InputId::try_new("trip-input").unwrap();
        let bound = BoundFileCatalog::new([BoundParquetSource::new(
            files.iter().next().unwrap(),
            input.clone(),
        )])
        .unwrap();
        let source = bound.require(&input).unwrap();
        assert_eq!(source.relation().schema(), "Tenant.Space");
        assert_eq!(source.relation().name(), "Trip\"2026");
        assert_eq!(source.path(), Some(Path::new("relative/trip.parquet")));
    }
}

#[cfg(feature = "cudf-request")]
#[test]
fn neutral_assignments_keep_identity_independent_of_locator_and_path() {
    use cugeo_geometry_execution::{
        data::InputId,
        file_query::sql_source_assignments,
        source::{BoundFileCatalog, BoundParquetSource},
    };
    let mut files = LocalFileCatalog::new();
    files.insert_file("source_2", "/data/same.parquet").unwrap();
    files
        .insert_file("source_10", "/data/same.parquet")
        .unwrap();
    let source = files.get(&FileRelation::new("source_2").unwrap()).unwrap();
    let input = InputId::try_new("typed-input".repeat(12)).unwrap();
    let first = BoundParquetSource::new(source, input.clone());
    let second = BoundParquetSource::new(source, InputId::try_new("other-input").unwrap());
    let bound = BoundFileCatalog::new([first.clone(), second]).unwrap();
    assert_eq!(bound.len(), 2);
    assert_eq!(bound.require(&input).unwrap().path(), source.path());
    assert_eq!(bound.require(&input).unwrap().row_count(), None);
    assert!(bound.get(&InputId::try_new("absent").unwrap()).is_none());
    assert!(matches!(
        BoundFileCatalog::new([first.clone(), first]),
        Err(FileCatalogError::DuplicateInput(_))
    ));
    let sql = sql_source_assignments(&files).unwrap();
    assert_eq!(
        sql.iter()
            .map(|(source, domain)| (source.input().as_str(), domain.as_str()))
            .collect::<Vec<_>>(),
        [
            ("source_10", "source_10-rows"),
            ("source_2", "source_2-rows")
        ]
    );
}
