// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_geometry_execution::failure::RefusalClass;
use cugeo_geometry_execution::{
    data::{
        c_abi::{
            CugeoGeometryCudfDigest256, CUGEO_GEOMETRY_CUDF_FAMILY_POINT,
            CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON,
        },
        InputId,
    },
    file_query::{plan_file_query, FileQueryConfig, FileQueryError, RejectionLayer},
    grouped_request::GroupedSourceCatalog,
    planning::physical::select::{Fusion, GeometryHints, SelectOptions},
};
use cugeo_geometry_plan::ValueType;
use cugeo_geometry_sql::{SqlCatalog, SqlColumnSchema, SqlRelationSchema};

struct AnySource;

impl GroupedSourceCatalog for AnySource {
    type Source = ();

    fn resolve(&self, _relation: &InputId) -> Option<()> {
        Some(())
    }
}

/// `parcels`: an undeclared `shape`, a Polygon `outline` and a Point `loc`;
/// `zones`: undeclared `bounds`.
fn catalog() -> SqlCatalog {
    let source = |name: &str, columns: Vec<SqlColumnSchema>| {
        let source_types = cugeo_geometry_sql::SqlSourceProfile {
            text: cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "text"),
            geometry: cugeo_geometry_sql::SqlTypeKey::new("public", "geometry"),
        }
        .columns(&columns);
        SqlRelationSchema::new(
            "public",
            name,
            name,
            format!("{name}-rows"),
            columns,
            source_types,
        )
    };
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([
            source(
                "parcels",
                vec![
                    SqlColumnSchema::new("id", ValueType::int64(false)),
                    SqlColumnSchema::new("owner", ValueType::text(true)),
                    SqlColumnSchema::new("shape", ValueType::binary(true)),
                    SqlColumnSchema::new("outline", ValueType::binary(true)),
                    SqlColumnSchema::new("loc", ValueType::binary(true)),
                ],
            ),
            source(
                "zones",
                vec![
                    SqlColumnSchema::new("zone_id", ValueType::int32(false)),
                    SqlColumnSchema::new("bounds", ValueType::binary(true)),
                ],
            ),
        ])
        .unwrap();
    catalog
}

fn hints() -> GeometryHints {
    [
        ("parcels", "outline", CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON),
        ("parcels", "loc", CUGEO_GEOMETRY_CUDF_FAMILY_POINT),
    ]
    .into_iter()
    .map(|(input, column, mask)| ((input.to_owned(), column.to_owned()), mask))
    .collect()
}

fn plan(sql: &str, fusion: Fusion) -> Result<(), FileQueryError> {
    let mut config = FileQueryConfig::new(catalog());
    config.geometry_hints = hints();
    config.select = SelectOptions::stage_route(fusion);
    plan_file_query(
        sql,
        &config,
        &AnySource,
        CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] },
    )
    .map(|planned| {
        assert!(planned.selection().stage_plan().is_some(), "{sql}");
        cugeo_geometry_cases::assert_native_admits(sql, &planned);
    })
}

/// Repairs published in every relational position, with the default and
/// the invalid-parameter overload.
#[test]
fn published_repairs_plan_in_every_position() {
    for repair in [
        "ST_MakeValid(ST_GeomFromWKB(p.shape))",
        "ST_MakeValid(ST_GeomFromWKB(p.outline))",
        "ST_MakeValid(ST_GeomFromWKB(p.shape), 'method=unknown')",
    ] {
        for sql in [
            format!("SELECT p.id, {repair} AS g FROM parcels p"),
            format!("SELECT p.id, p.owner, {repair} AS g FROM parcels p WHERE p.id > 3 ORDER BY p.id DESC"),
            format!("SELECT z.zone_id, p.id, {repair} AS g FROM parcels p JOIN zones z ON z.zone_id = p.id"),
            format!("SELECT t.id, t.g FROM (SELECT p.id, {repair} AS g FROM parcels p) t WHERE t.id < 9"),
            format!("SELECT p.id, {repair} AS g FROM parcels p, parcels q WHERE q.id = p.id"),
            format!("SELECT {repair} AS g FROM parcels p WHERE ST_Intersects(ST_GeomFromWKB(p.outline), ST_GeomFromText('POLYGON((0 0,1 0,1 1,0 1,0 0))'))"),
        ] {
            for fusion in [Fusion::Enabled, Fusion::Disabled] {
                plan(&sql, fusion).unwrap_or_else(|error| panic!("{sql} {fusion:?}: {error}"));
            }
        }
    }
    let top = "SELECT p.id, ST_MakeValid(ST_GeomFromWKB(p.shape)) AS g FROM parcels p ORDER BY p.id LIMIT 2";
    for fusion in [Fusion::Enabled, Fusion::Disabled] {
        plan(top, fusion).unwrap_or_else(|error| panic!("{top} {fusion:?}: {error}"));
    }
}

fn assert_refused(sql: &str, subject: &str) {
    for fusion in [Fusion::Enabled, Fusion::Disabled] {
        let error = plan(sql, fusion)
            .err()
            .unwrap_or_else(|| panic!("planned: {sql}"));
        assert_eq!(
            (error.layer(), error.refusal_class()),
            (
                RejectionLayer::Planner,
                Some(RefusalClass::MissingCapability)
            ),
            "{sql}: {error}"
        );
        let refusal = cugeo_geometry_cases::select_refusal(sql, &error);
        assert_eq!(refusal.subject, subject, "{sql}: {refusal}");
    }
}

/// A repair's output errors below LIMIT do not decide which rows it keeps.
#[test]
fn raising_repairs_below_a_limit_are_carried() {
    let sql = "SELECT p.id, ST_MakeValid(ST_GeomFromWKB(p.shape), 'method=unknown') AS g \
         FROM parcels p ORDER BY p.id LIMIT 2";
    for fusion in [Fusion::Enabled, Fusion::Disabled] {
        plan(sql, fusion).unwrap_or_else(|error| panic!("{sql}: {error}"));
    }
}

/// Every call reads a repair as it reads any computed geometry, directly or
/// through a projected field: Select and native admission decide by the
/// result's type, and the SDK refuses at run time a row it does not
/// execute.
#[test]
fn calls_read_a_repair_as_any_computed_geometry() {
    let square = "ST_GeomFromText('POLYGON((0 0,1 0,1 1,0 1,0 0))')";
    for sql in [
        "SELECT p.id, ST_Area(ST_MakeValid(ST_GeomFromWKB(p.shape))) FROM parcels p".to_owned(),
        "SELECT p.id FROM parcels p WHERE NOT ST_IsEmpty(ST_MakeValid(ST_GeomFromWKB(p.shape)))".to_owned(),
        "SELECT p.id FROM parcels p WHERE ST_MakeValid(ST_GeomFromWKB(p.shape)) IS NULL".to_owned(),
        "SELECT p.id, ST_Centroid(ST_MakeValid(ST_GeomFromWKB(p.outline))) FROM parcels p".to_owned(),
        "SELECT p.id, ST_MakeValid(ST_MakeValid(ST_GeomFromWKB(p.outline))) FROM parcels p".to_owned(),
        format!("SELECT p.id FROM parcels p WHERE ST_Contains({square}, ST_MakeValid(ST_GeomFromWKB(p.shape)))"),
        format!("SELECT p.id, ST_Intersection(ST_MakeValid(ST_GeomFromWKB(p.shape)), {square}) FROM parcels p"),
        "SELECT t.id, ST_NPoints(t.g) FROM (SELECT p.id, ST_MakeValid(ST_GeomFromWKB(p.shape)) AS g FROM parcels p) t".to_owned(),
        "SELECT p.id, CASE WHEN p.id > 2 THEN ST_MakeValid(ST_GeomFromWKB(p.shape)) END FROM parcels p".to_owned(),
        "SELECT p.id, z.zone_id, ST_Intersection(ST_MakeValid(ST_GeomFromWKB(p.shape)), ST_GeomFromWKB(z.bounds)) \
         FROM parcels p JOIN zones z ON ST_Intersects(ST_MakeValid(ST_GeomFromWKB(p.shape)), ST_GeomFromWKB(z.bounds))".to_owned(),
    ] {
        for fusion in [Fusion::Enabled, Fusion::Disabled] {
            plan(&sql, fusion).unwrap_or_else(|error| panic!("{sql} {fusion:?}: {error}"));
        }
    }
}

/// The repair reads Polygon and MultiPolygon rows only, so an operand
/// declared to hold none of them is a missing capability.
#[test]
fn point_operands_are_refused() {
    assert_refused(
        "SELECT p.id, ST_MakeValid(ST_GeomFromWKB(p.loc)) FROM parcels p",
        "spatial:make_valid",
    );
}

/// ST_Intersects reads a repair of any family as a filter against a
/// constant, a join condition, a residual beside an equi-join, an EXISTS
/// and through a projected field.
#[test]
fn intersects_reads_a_repair() {
    let square = "ST_GeomFromText('POLYGON((0 0,1 0,1 1,0 1,0 0))')";
    for sql in [
        format!("SELECT p.id FROM parcels p WHERE ST_Intersects(ST_MakeValid(ST_GeomFromWKB(p.shape)), {square})"),
        format!("SELECT t.id FROM (SELECT p.id, ST_MakeValid(ST_GeomFromWKB(p.shape)) AS g FROM parcels p) t WHERE ST_Intersects({square}, t.g)"),
        "SELECT p.id, z.zone_id FROM parcels p JOIN zones z \
         ON ST_Intersects(ST_MakeValid(ST_GeomFromWKB(p.shape)), ST_GeomFromWKB(z.bounds))".to_owned(),
        "SELECT p.id, z.zone_id FROM parcels p, zones z \
         WHERE ST_Intersects(ST_GeomFromWKB(z.bounds), ST_MakeValid(ST_GeomFromWKB(p.outline)))".to_owned(),
        "SELECT p.id, z.zone_id FROM parcels p LEFT JOIN zones z \
         ON ST_Intersects(ST_MakeValid(ST_GeomFromWKB(p.shape)), ST_GeomFromWKB(z.bounds))".to_owned(),
        "SELECT p.id, z.zone_id FROM parcels p JOIN zones z ON z.zone_id = p.id \
         WHERE ST_Intersects(ST_GeomFromWKB(z.bounds), ST_MakeValid(ST_GeomFromWKB(p.outline)))".to_owned(),
        "SELECT p.id FROM parcels p WHERE EXISTS (SELECT 1 FROM zones z \
         WHERE ST_Intersects(ST_MakeValid(ST_GeomFromWKB(p.shape)), ST_GeomFromWKB(z.bounds)))".to_owned(),
        "WITH r AS (SELECT p.id, ST_MakeValid(ST_GeomFromWKB(p.shape)) AS g FROM parcels p) \
         SELECT r.id, z.zone_id FROM r JOIN zones z ON ST_Intersects(r.g, ST_GeomFromWKB(z.bounds))".to_owned(),
    ] {
        for fusion in [Fusion::Enabled, Fusion::Disabled] {
            plan(&sql, fusion).unwrap_or_else(|error| panic!("{sql} {fusion:?}: {error}"));
        }
    }
}
