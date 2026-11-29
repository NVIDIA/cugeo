// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_geometry_plan::catalog::Profile;
use cugeo_geometry_plan::*;
use cugeo_geometry_sql::*;

/// `t(id int8, geom geometry)` under `semantics`.
fn catalog(semantics: SemanticEnvironment) -> SqlCatalog {
    let mut catalog = SqlCatalog {
        semantics,
        ..SqlCatalog::default()
    };
    let columns = vec![
        SqlColumnSchema::new("id", ValueType::int64(false)),
        SqlColumnSchema::new("geom", ValueType::geometry([Family::Point], true)),
    ];
    let source_types = SqlSourceProfile {
        text: SqlTypeKey::new("pg_catalog", "text"),
        geometry: SqlTypeKey::new("public", "geometry"),
    }
    .columns(&columns);
    catalog
        .register_relations([SqlRelationSchema::new(
            "public",
            "t",
            "t",
            "t:rows",
            columns,
            source_types,
        )])
        .unwrap();
    catalog
}

const STATEMENTS: [&str; 30] = [
    "SELECT 1",
    "SELECT ST_Area(geom) FROM t",
    // A strict spatial value function of a NULL constant.
    "SELECT ST_Area(NULL::geometry)",
    "SELECT ST_Distance(NULL::geometry, NULL::geometry)",
    "SELECT ST_X(NULL::geometry)",
    // A geometry constructor with a NULL SRID.
    "SELECT ST_GeomFromText('POINT(1 2)', NULL)",
    "SELECT ST_Point(1, 2, NULL)",
    "SELECT ST_MakeEnvelope(0, 0, 1, 1, NULL)",
    // COALESCE, GREATEST and LEAST left with at most one non-NULL argument.
    "SELECT COALESCE(NULL, 2.5::float8)",
    "SELECT COALESCE(NULL::float8)",
    "SELECT GREATEST(NULL, 1)",
    "SELECT LEAST(NULL::int)",
    // lag/lead with a NULL offset discards its value, default and keys.
    "SELECT lag(ST_Area($1::geometry), NULL) OVER ()",
    "SELECT lag(ST_Area(ST_Point(1, 2)), NULL) OVER ()",
    "SELECT lead(ST_NPoints(ST_Point(1, 2)), NULL) OVER ()",
    "SELECT lag(1.0::float8, NULL, ST_Area(NULL::geometry)) OVER ()",
    "SELECT lag(1.0::float8, NULL) OVER (PARTITION BY ST_Area(NULL::geometry))",
    "SELECT lag(1.0::float8, NULL) OVER (ORDER BY ST_Area(NULL::geometry))",
    "SELECT lag(1.0::float8, NULL, ST_Area(ST_Point(1, 2))) OVER ()",
    "SELECT lead(1.0::float8, NULL) OVER (PARTITION BY ST_X(ST_Point(1, 2)))",
    "SELECT lag(1.0::float8, NULL) OVER (ORDER BY ST_X(ST_Point(1, 2)))",
    "SELECT lag(ST_Area(geom), NULL) OVER () FROM t",
    "SELECT lag(id, NULL, 0::int8) OVER (PARTITION BY ST_X(geom)) FROM t",
    "SELECT lead(id, NULL) OVER (ORDER BY ST_X(geom)) FROM t",
    "SELECT lag(id, NULL) OVER (PARTITION BY id ORDER BY ST_Area(geom)) FROM t",
    // A discarded window key under an enclosing operation.
    "SELECT NOT lag(true, NULL) OVER (ORDER BY ST_Area(NULL::geometry))",
    "SELECT CASE WHEN lag(true, NULL) OVER (ORDER BY ST_Area(NULL::geometry)) THEN 1 ELSE 2 END",
    // An unused named window.
    "SELECT 1 WINDOW w AS (ORDER BY ST_Area(NULL::geometry))",
    "SELECT 1 WINDOW w AS (PARTITION BY ST_Area(NULL::geometry))",
    "SELECT lag(1, NULL) OVER () WINDOW w AS (PARTITION BY ST_Area(NULL::geometry))",
];

#[test]
fn sql_compiles_under_postgis_and_is_refused_under_another_registered_profile() {
    let postgis = catalog(SemanticEnvironment::under(Profile::Postgis));
    let presto = catalog(SemanticEnvironment::under(Profile::Presto));
    for sql in STATEMENTS {
        let compiled = compile(sql, &postgis, &SqlLimits::default());
        assert!(
            matches!(compiled, CompileOutcome::Compiled(_)),
            "{sql}: {compiled:?}"
        );
        let CompileOutcome::Invalid(diagnostic) = compile(sql, &presto, &SqlLimits::default())
        else {
            panic!("{sql}: not refused under the Presto profile")
        };
        assert_eq!(
            (&diagnostic.code, &diagnostic.subject, &diagnostic.binder),
            (
                &SqlCode::Unsupported,
                &SqlSubject::Text("profile".into()),
                &None
            ),
            "{sql}: {diagnostic:?}"
        );
    }
}

#[test]
fn an_unregistered_profile_reaches_the_binder() {
    let mut unregistered = SemanticEnvironment::under(Profile::Presto);
    unregistered.profile = "presto:velox-93d1786:geometry:xy".into();
    let mut crossed = SemanticEnvironment::under(Profile::Presto);
    crossed.profile_digest = Profile::Postgis.digest();
    for semantics in [unregistered, crossed] {
        let catalog = catalog(semantics);
        for sql in ["SELECT 1", "SELECT ST_Area(geom) FROM t"] {
            let CompileOutcome::Invalid(diagnostic) = compile(sql, &catalog, &SqlLimits::default())
            else {
                panic!("{sql}: an unregistered profile compiled")
            };
            assert_eq!(
                diagnostic.binder.as_ref().map(|binder| binder.code),
                Some(DiagnosticCode::UnsupportedProfile),
                "{sql}: {diagnostic:?}"
            );
        }
    }
}
