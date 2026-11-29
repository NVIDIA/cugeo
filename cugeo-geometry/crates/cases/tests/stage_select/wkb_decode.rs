// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_geometry_execution::{
    data::{c_abi::CugeoGeometryCudfDigest256, InputId},
    file_query::{plan_file_query, FileQueryConfig},
    grouped_request::GroupedSourceCatalog,
    planning::physical::select::{Fusion, SelectOptions, Selection},
};
use cugeo_geometry_plan::ValueType;
use cugeo_geometry_sql::{SqlCatalog, SqlColumnSchema, SqlRelationSchema};

struct Source;
impl GroupedSourceCatalog for Source {
    type Source = ();
    fn resolve(&self, _: &InputId) -> Option<()> {
        Some(())
    }
}

fn catalog() -> SqlCatalog {
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([SqlRelationSchema::new(
            "public",
            "t",
            "t",
            "rows",
            [
                SqlColumnSchema::new("g", ValueType::binary(true)),
                SqlColumnSchema::new("id", ValueType::int64(false)),
            ],
            [
                (
                    "g".into(),
                    cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "bytea"),
                ),
                (
                    "id".into(),
                    cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "int8"),
                ),
            ]
            .into(),
        )])
        .unwrap();
    catalog
}

#[test]
fn raw_and_distinct_policy_decodes_use_generic_cuda_admission() {
    let catalog = catalog();
    for (sql, program) in [
        ("SELECT ST_GeomFromWKB(g) FROM t", false),
        ("SELECT ST_GeomFromWKB(g,0) FROM t", false),
        ("SELECT ST_GeomFromWKB(g,4326) FROM t", false),
        ("SELECT id FROM t WHERE ST_Intersects(ST_GeomFromWKB(g,4326),ST_GeomFromText('POLYGON ((0 0, 1 0, 1 1, 0 0))'))", false),
        ("SELECT g, ST_GeomFromWKB(g) FROM t", true),
        ("SELECT g, ST_GeomFromWKB(g,4326) FROM t", true),
        ("SELECT g, ST_X(ST_GeomFromWKB(g,0)) FROM t", true),
        ("SELECT a.g,b.g,ST_GeomFromWKB(b.g,4326) FROM t a JOIN t b ON a.id=b.id", true),
        (
            "SELECT ST_GeomFromWKB(g,0), ST_GeomFromWKB(g,4326) FROM t",
            true,
        ),
        ("SELECT ST_GeomFromWKB(g), ST_GeomFromWKB(g,0) FROM t", true),
        (
            "SELECT a.g, ST_GeomFromWKB(a.g,0), ST_GeomFromWKB(b.g,4326) FROM t a JOIN t b ON a.id=b.id",
            true,
        ),
        (
            "SELECT min(g),max(g) FROM t WHERE ST_Y(ST_GeomFromWKB(g,0))<3",
            true,
        ),
        (
            "SELECT g,CASE WHEN g IS NULL THEN NULL ELSE ST_X(ST_GeomFromWKB(g,4326)) END FROM t",
            true,
        ),
        (
            "SELECT ST_IsEmpty(ST_GeomFromWKB(g,0)), ST_IsEmpty(ST_GeomFromWKB(g,4326)) FROM t",
            false,
        ),
        ("SELECT a.g,ST_IsEmpty(ST_GeomFromWKB(a.g)),ST_Area(ST_GeomFromWKB(b.g)) FROM t a JOIN t b ON a.id=b.id", false),
        ("SELECT a.g,ST_IsEmpty(ST_GeomFromWKB(a.g,0)),ST_Area(ST_GeomFromWKB(b.g,0)) FROM t a JOIN t b ON a.id=b.id", false),
        ("SELECT a.g,ST_IsEmpty(ST_GeomFromWKB(a.g,4326)),ST_Area(ST_GeomFromWKB(b.g,4326)) FROM t a JOIN t b ON a.id=b.id", false),
        ("SELECT a.id,a.g,ST_IsEmpty(ST_GeomFromWKB(a.g)) e,ST_GeomFromWKB(b.g) d FROM t a JOIN t b ON a.id=b.id ORDER BY a.id", false),
        ("SELECT a.id,a.g,ST_IsEmpty(ST_GeomFromWKB(a.g,0)) e,ST_GeomFromWKB(b.g,0) d FROM t a JOIN t b ON a.id=b.id ORDER BY a.id", false),
        ("SELECT a.id,a.g,ST_IsEmpty(ST_GeomFromWKB(a.g,4326)) e,ST_GeomFromWKB(b.g,4326) d FROM t a JOIN t b ON a.id=b.id ORDER BY a.id", false),
        ("SELECT a.g,ST_IsEmpty(ST_GeomFromWKB(a.g)),ST_Area(ST_GeomFromWKB(b.g,0)) FROM t a JOIN t b ON a.id=b.id", true),
        ("SELECT a.g,ST_IsEmpty(ST_GeomFromWKB(a.g,0)),ST_Area(ST_GeomFromWKB(b.g,4326)) FROM t a JOIN t b ON a.id=b.id", true),
        ("SELECT q.g, ST_GeomFromWKB(q.g,0), ST_GeomFromWKB(q.g,4326) FROM (SELECT (SELECT g FROM t LIMIT 1) AS g) q", true),
        ("SELECT q.g, CASE WHEN q.g IS NULL THEN NULL ELSE ST_X(ST_GeomFromWKB(q.g,4326)) END FROM (SELECT (SELECT g FROM t LIMIT 0) AS g) q", true),
    ] {
        for (fusion, declared) in [(Fusion::Enabled, false), (Fusion::Disabled, false),
                                   (Fusion::Enabled, true), (Fusion::Disabled, true)] {
            let mut config = FileQueryConfig::new(catalog.clone());
            if declared {
                config.geometry_hints.insert(("t".into(), "g".into()),
                    cugeo_geometry_execution::data::c_abi::CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON);
            }
            config.select = SelectOptions::stage_route(fusion);
            let planned =
                plan_file_query(sql, &config, &Source, CugeoGeometryCudfDigest256 { bytes: [0x5c; 32] })
                    .unwrap_or_else(|e| panic!("{sql}: {e}"));
            cugeo_geometry_cases::assert_native_admits(sql, &planned);
            eprintln!("WKB form admitted {fusion:?} declared={declared}: {sql}");
            let Selection::Stage(stage) = planned.selection() else {
                panic!("stage")
            };
            assert_eq!(
                stage.inputs.iter().any(|read| !read.program_decoded.is_empty()),
                program,
                "{sql}"
            );
        }
    }
}

struct DecodedSource;
impl GroupedSourceCatalog for DecodedSource {
    type Source = ();
    fn resolve(&self, _: &InputId) -> Option<()> {
        Some(())
    }
    fn carries_wkb(_: &()) -> bool {
        false
    }
}

#[test]
fn collection_members_bind_raw_or_decoded_sources() {
    for fusion in [Fusion::Enabled, Fusion::Disabled] {
        let mut config = FileQueryConfig::new(catalog());
        config.select = SelectOptions::stage_route(fusion);
        for sql in [
            "SELECT ST_Collect(ST_GeomFromWKB(g)) FROM t",
            "SELECT id, ST_Area(ST_ConvexHull(ST_Collect(ST_GeomFromWKB(g)))) FROM t GROUP BY id",
            "SELECT id, COUNT(*) FROM t GROUP BY id HAVING COUNT(*)<3 OR ST_Area(ST_ConvexHull(ST_Collect(ST_GeomFromWKB(g))))>1",
        ] {
            for carries_wkb in [true, false] {
                let identity = CugeoGeometryCudfDigest256 { bytes: [0x5c; 32] };
                let planned = if carries_wkb {
                    plan_file_query(sql, &config, &Source, identity)
                } else {
                    plan_file_query(sql, &config, &DecodedSource, identity)
                }.unwrap_or_else(|error| panic!("{sql} WKB={carries_wkb}: {error}"));
                cugeo_geometry_cases::assert_native_admits(sql, &planned);
            }
        }
    }
}

#[test]
fn mixed_policies_without_raw_wkb_are_a_select_capability_refusal() {
    for sql in [
        "SELECT g,ST_GeomFromWKB(g) FROM t",
        "SELECT g,ST_GeomFromWKB(g,0) FROM t",
        "SELECT g,ST_GeomFromWKB(g,4326) FROM t",
        "SELECT ST_GeomFromWKB(g),ST_GeomFromWKB(g,0) FROM t",
        "SELECT ST_GeomFromWKB(g,0),ST_GeomFromWKB(g,4326) FROM t",
        "SELECT ST_IsEmpty(ST_GeomFromWKB(g,0)),ST_IsEmpty(ST_GeomFromWKB(g,4326)) FROM t",
        "SELECT ST_GeomFromWKB(a.g,0),ST_GeomFromWKB(b.g,4326) FROM t a JOIN t b ON a.id=b.id",
    ] {
        for fusion in [Fusion::Enabled, Fusion::Disabled] {
            let mut config = FileQueryConfig::new(catalog());
            config.select = SelectOptions::stage_route(fusion);
            let error = plan_file_query(
                sql,
                &config,
                &DecodedSource,
                CugeoGeometryCudfDigest256 { bytes: [0x5c; 32] },
            )
            .err()
            .expect("source cannot supply the required raw WKB");
            assert_eq!(
                error.stage(),
                cugeo_geometry_execution::file_query::FileQueryStage::PhysicalLowering
            );
            let failure = &error;
            assert_eq!(
                failure.layer(),
                cugeo_geometry_execution::file_query::RejectionLayer::Planner
            );
            assert_eq!(
                failure.refusal_class(),
                Some(cugeo_geometry_execution::failure::RefusalClass::MissingCapability)
            );
            assert!(error.to_string().contains("t.g"), "{error}");
        }
    }
}
