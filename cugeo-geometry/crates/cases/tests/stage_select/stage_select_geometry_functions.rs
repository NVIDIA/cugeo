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
    file_query::{
        plan_file_query, FileQueryConfig, FileQueryError, FileQueryStage, PlannedFileQuery,
        RejectionLayer,
    },
    grouped_request::GroupedSourceCatalog,
    planning::physical::select::{
        FamilyRequirement, Fusion, GeometryHints, SelectOptions, Selection,
        StageImplementation as I,
    },
};
use cugeo_geometry_plan::{Family, TimeUnit, ValueType};
use cugeo_geometry_sql::{SqlCatalog, SqlCode, SqlColumnSchema, SqlRelationSchema};

struct AnySource;

impl GroupedSourceCatalog for AnySource {
    type Source = ();

    fn resolve(&self, _relation: &InputId) -> Option<()> {
        Some(())
    }
}

/// `sites`: a Point `loc`, a Polygon `outline`, an undeclared `shape`, a
/// microsecond timestamp and a Float64 weight; `areas`: region rows, with a
/// nullable `bounds` and a non-nullable `frame`.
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
                "sites",
                vec![
                    SqlColumnSchema::new("site_id", ValueType::int64(false)),
                    SqlColumnSchema::new("loc", ValueType::binary(true)),
                    SqlColumnSchema::new("outline", ValueType::binary(true)),
                    SqlColumnSchema::new("shape", ValueType::binary(true)),
                    SqlColumnSchema::new("seen", ValueType::timestamp(TimeUnit::Microsecond, true)),
                    SqlColumnSchema::new("weight", ValueType::float64(true)),
                ],
            ),
            source(
                "areas",
                vec![
                    SqlColumnSchema::new("area_id", ValueType::int32(false)),
                    SqlColumnSchema::new("label", ValueType::text(true)),
                    SqlColumnSchema::new("bounds", ValueType::binary(true)),
                    SqlColumnSchema::new("frame", ValueType::binary(false)),
                    SqlColumnSchema::new("path", ValueType::geometry([Family::LineString], true)),
                ],
            ),
        ])
        .unwrap();
    catalog
}

fn declared() -> GeometryHints {
    [
        ("sites", "loc", CUGEO_GEOMETRY_CUDF_FAMILY_POINT),
        ("sites", "outline", CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON),
    ]
    .into_iter()
    .map(|(input, column, mask)| ((input.to_owned(), column.to_owned()), mask))
    .collect()
}

fn planned(sql: &str) -> Result<PlannedFileQuery<()>, String> {
    planned_hints(sql, Fusion::Enabled, declared())
}

fn select(sql: &str) -> Result<Selection, String> {
    planned(sql).map(|planned| planned.selection().clone())
}

fn select_hints(sql: &str, fusion: Fusion, hints: GeometryHints) -> Result<Selection, String> {
    planned_hints(sql, fusion, hints).map(|planned| planned.selection().clone())
}

fn planned_hints(
    sql: &str,
    fusion: Fusion,
    hints: GeometryHints,
) -> Result<PlannedFileQuery<()>, String> {
    let mut config = FileQueryConfig::new(catalog());
    config.geometry_hints = hints;
    config.select = SelectOptions::default();
    config.select.fusion = fusion;
    plan_file_query(
        sql,
        &config,
        &AnySource,
        CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] },
    )
    .inspect(|planned| cugeo_geometry_cases::assert_native_admits(sql, planned))
    .map_err(|error| error.to_string())
}

/// Computed areal results can probe a resident region index independently
/// of their source decode families (stage contracts: Geometry across breakers).
#[test]
fn computed_region_region_joins() {
    for source in ["loc", "outline", "shape"] {
        let a = "ST_Buffer(ST_GeomFromWKB(a.bounds), 0.25)";
        let s = format!("ST_Buffer(ST_GeomFromWKB(s.{source}), 0.5)");
        for predicate in [
            "ST_Intersects",
            "ST_Contains",
            "ST_Within",
            "ST_Covers",
            "ST_CoveredBy",
            "ST_Touches",
        ] {
            for (form, sql) in [
                format!("SELECT a.area_id, s.site_id FROM areas a JOIN sites s ON {predicate}({a}, {s})"),
                format!("SELECT a.area_id, s.site_id FROM areas a, sites s WHERE {predicate}({s}, {a})"),
                format!("WITH a AS (SELECT area_id, {a} AS g FROM areas a WHERE area_id > 0 ORDER BY area_id DESC LIMIT 4), s AS (SELECT site_id, {s} AS g FROM sites s WHERE site_id > 0 ORDER BY site_id DESC LIMIT 3) SELECT a.area_id, s.site_id FROM a JOIN s ON {predicate}(a.g, s.g)"),
                format!("WITH a AS (SELECT a.area_id, s.site_id AS payload, {a} AS g FROM areas a JOIN sites s ON a.area_id = s.site_id), s AS (SELECT s.site_id, a.area_id AS payload, {s} AS g FROM sites s JOIN areas a ON a.area_id = s.site_id) SELECT a.area_id, s.site_id, a.payload, s.payload FROM a JOIN s ON {predicate}(a.g, s.g)"),
                format!("SELECT a.area_id, s.site_id FROM areas a, sites s WHERE {predicate}({a}, {s})"),
                format!("WITH a AS (SELECT area_id, {a} AS g FROM areas a WHERE area_id > 0), s AS (SELECT site_id, {s} AS g FROM sites s WHERE site_id > 0) SELECT a.area_id, s.site_id FROM a, s WHERE {predicate}(a.g, s.g)"),
                format!("SELECT a.area_id, a.label, {a} AS g FROM areas a WHERE EXISTS (SELECT 1 FROM sites s WHERE {predicate}({a}, {s}))"),
                format!("SELECT a.area_id, a.label, {a} AS g FROM areas a WHERE NOT EXISTS (SELECT 1 FROM sites s WHERE {predicate}({s}, {a}))"),
                format!("WITH a AS (SELECT area_id, label, {a} AS g FROM areas a), s AS (SELECT site_id, {s} AS g FROM sites s) SELECT a.* FROM a WHERE EXISTS (SELECT 1 FROM s WHERE {predicate}(a.g, s.g))"),
                format!("WITH a AS (SELECT area_id, label, {a} AS g FROM areas a), s AS (SELECT site_id, {s} AS g FROM sites s) SELECT a.* FROM a WHERE NOT EXISTS (SELECT 1 FROM s WHERE {predicate}(s.g, a.g))"),
                format!("SELECT a.area_id, s.site_id, {a}, {s} FROM areas a LEFT JOIN sites s ON {predicate}({a}, {s})"),
                format!("WITH a AS (SELECT area_id, {a} AS g FROM areas a), s AS (SELECT site_id, {s} AS g FROM sites s) SELECT a.area_id, s.site_id, a.g, s.g FROM a LEFT JOIN s ON {predicate}(s.g, a.g)"),
            ].into_iter().enumerate() {
                for fusion in [Fusion::Enabled, Fusion::Disabled] {
                    let mut hints = declared();
                    hints.insert(("areas".to_owned(), "bounds".to_owned()), CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON);
                    let selection = select_hints(&sql, fusion, hints)
                        .unwrap_or_else(|error| panic!("{sql} {fusion:?}: {error}"));
                    let plan = selection.stage_plan().unwrap();
                    if form < 2 {
                        assert!(plan.inputs.iter().any(|input| input.streamed), "{sql}");
                    }
                    let inputs: Vec<_> = plan.inputs.iter().filter(|input| input.input == "sites" && input.families.contains_key(source)).collect();
                    assert!(!inputs.is_empty(), "{sql}");
                    for input in inputs {
                        assert_eq!(input.families[source], match source {
                            "loc" => FamilyRequirement::Point,
                            "outline" => FamilyRequirement::Region,
                            _ => FamilyRequirement::Any,
                        }, "{sql}");
                    }
                }
            }
        }
    }
    for distance in ["'NaN'::float8", "'Infinity'::float8", "'-Infinity'::float8"] {
        for operand in [
            format!("ST_Buffer(ST_GeomFromWKB(s.outline), {distance})"),
            format!("ST_Buffer(ST_Centroid(ST_GeomFromWKB(s.outline)), {distance})"),
        ] {
            for sql in [
                format!("SELECT a.area_id FROM areas a JOIN sites s ON a.area_id = s.site_id AND ST_Intersects(ST_Buffer(ST_GeomFromWKB(a.bounds), 0.25), {operand})"),
                format!("SELECT a.area_id FROM areas a WHERE EXISTS (SELECT 1 FROM sites s WHERE a.area_id = s.site_id AND ST_Intersects(ST_Buffer(ST_GeomFromWKB(a.bounds), 0.25), {operand}))"),
                format!("SELECT a.area_id FROM areas a WHERE NOT EXISTS (SELECT 1 FROM sites s WHERE a.area_id = s.site_id AND ST_Intersects(ST_Buffer(ST_GeomFromWKB(a.bounds), 0.25), {operand}))"),
            ] {
                for fusion in [Fusion::Enabled, Fusion::Disabled] {
                    staged_on(&sql, fusion);
                }
            }
        }
    }
}

/// An ST_Envelope result (canonical families within Point, LineString,
/// Polygon and MultiPolygon; region rows) of a buffer, a centroid (Point
/// boxes) or a LineString column (LineString boxes) is a region operand of
/// an INNER topology join: against a computed region, an envelope, a Point, region
/// or undeclared column, in either operand order, directly, projected and
/// reordered, filtered, and fanned out by an equality join with the
/// envelope returned, fused and generic. One SPATIAL_JOIN pairs them; the
/// envelope's input is resident against a source column, whose input
/// streams in a join of two tables, and its decode is independent of the
/// envelope's families.
#[test]
fn computed_envelope_operands_join_as_regions() {
    let envelopes = [
        "ST_Envelope(ST_Buffer(ST_GeomFromWKB(a.bounds), 0.5))",
        "ST_Envelope(ST_Centroid(ST_GeomFromWKB(a.bounds)))",
        "ST_Envelope(a.path)",
    ];
    let others = [
        ("ST_Buffer(ST_GeomFromWKB(s.outline), 0.25)", None),
        ("ST_Envelope(ST_Buffer(ST_GeomFromWKB(s.loc), 0.25))", None),
        ("ST_GeomFromWKB(s.loc)", Some(FamilyRequirement::Point)),
        ("ST_GeomFromWKB(s.outline)", Some(FamilyRequirement::Region)),
        ("ST_GeomFromWKB(s.shape)", Some(FamilyRequirement::Point)),
    ];
    for envelope in envelopes {
        for (other, decoded) in others {
            for predicate in [
                "ST_Intersects",
                "ST_Contains",
                "ST_Within",
                "ST_Covers",
                "ST_CoveredBy",
                "ST_Touches",
            ] {
                for (form, sql) in [
                    format!("SELECT a.area_id, s.site_id FROM areas a JOIN sites s ON {predicate}({envelope}, {other})"),
                    format!("SELECT a.area_id, s.site_id FROM sites s JOIN areas a ON {predicate}({other}, {envelope})"),
                    format!("SELECT a.area_id, s.site_id FROM areas a, sites s WHERE {predicate}({other}, {envelope}) AND s.site_id > 2"),
                    format!("WITH a AS (SELECT area_id, {envelope} AS g FROM areas a WHERE area_id > 0 ORDER BY area_id DESC) SELECT a.area_id, s.site_id, a.g FROM a JOIN sites s ON {predicate}(a.g, {other})"),
                    format!("WITH a AS (SELECT a.area_id, s.site_id AS payload, {envelope} AS g FROM areas a JOIN sites s ON a.area_id = s.site_id) SELECT a.area_id, a.payload, s.site_id, a.g FROM a JOIN sites s ON {predicate}({other}, a.g)"),
                ].into_iter().enumerate() {
                    for fusion in [Fusion::Enabled, Fusion::Disabled] {
                        let selection = select_hints(&sql, fusion, declared())
                            .unwrap_or_else(|error| panic!("{sql} {fusion:?}: {error}"));
                        let plan = selection.stage_plan().unwrap();
                        assert!(
                            plan.stages
                                .iter()
                                .any(|stage| stage.implementation == I::SpatialJoin),
                            "{sql}"
                        );
                        let area = plan.input("areas").unwrap();
                        if let Some(family) = area.families.get("bounds") {
                            assert_eq!(*family, FamilyRequirement::Any, "{sql}");
                        }
                        if decoded.is_some() {
                            assert!(!area.streamed, "{sql} {fusion:?}");
                            if form < 2 {
                                assert!(plan.input("sites").unwrap().streamed, "{sql} {fusion:?}");
                            }
                        }
                        let column = &other[other.find("s.").unwrap() + 2..other.find(')').unwrap()];
                        let expected = decoded.unwrap_or(match column {
                            "loc" => FamilyRequirement::Point,
                            _ => FamilyRequirement::Region,
                        });
                        for input in plan.inputs.iter().filter(|input| {
                            input.input == "sites" && input.families.contains_key(column)
                        }) {
                            assert_eq!(input.families[column], expected, "{sql}");
                        }
                    }
                }
            }
        }
    }
}

/// Intersects admits envelope operands in outer and existence joins, and
/// mixed-family CASE results, a buffer distance not proven finite included.
/// Contains retains its polygonal result bound.
#[test]
fn computed_envelope_pairs_admit_intersects_and_keep_other_refusals() {
    let envelope = "ST_Envelope(ST_Buffer(ST_GeomFromWKB(a.bounds), 0.5))";
    for other in [
        "ST_Buffer(ST_GeomFromWKB(s.outline), 0.25)",
        "ST_GeomFromWKB(s.loc)",
        "ST_GeomFromWKB(s.outline)",
    ] {
        let call = format!("ST_Intersects({envelope}, {other})");
        for sql in [
            format!("SELECT a.area_id, s.site_id FROM areas a LEFT JOIN sites s ON {call}"),
            format!("SELECT a.area_id, s.site_id FROM sites s LEFT JOIN areas a ON {call}"),
            format!("SELECT a.area_id FROM areas a WHERE EXISTS (SELECT 1 FROM sites s WHERE {call})"),
            format!("SELECT a.area_id FROM areas a WHERE NOT EXISTS (SELECT 1 FROM sites s WHERE {call})"),
            format!("SELECT s.site_id FROM sites s WHERE EXISTS (SELECT 1 FROM areas a WHERE {call})"),
        ] {
            staged(&sql);
        }
    }
    for operand in [
        "ST_Envelope(ST_GeomFromWKB(a.bounds))",
        "CASE WHEN a.area_id > 0 THEN ST_Centroid(ST_GeomFromWKB(a.bounds)) ELSE ST_Buffer(ST_GeomFromWKB(a.bounds), 0.5) END",
    ] {
        for sql in [
            format!("SELECT a.area_id, s.site_id FROM areas a JOIN sites s ON ST_Intersects({operand}, ST_Buffer(ST_GeomFromWKB(s.outline), 0.25))"),
            format!("SELECT a.area_id, s.site_id FROM areas a JOIN sites s ON ST_Contains(ST_GeomFromWKB(s.outline), {operand})"),
        ] {
            if sql.contains("ST_Contains") {
                assert_join_refused(&sql, "spatial:contains");
            } else {
                staged(&sql);
            }
        }
    }
    for distance in ["'NaN'::float8", "'Infinity'::float8"] {
        let sql = format!("SELECT a.area_id, s.site_id FROM areas a JOIN sites s ON a.area_id = s.site_id AND ST_Intersects(ST_Envelope(ST_Buffer(ST_GeomFromWKB(a.bounds), {distance})), ST_GeomFromWKB(s.outline))");
        staged(&sql);
    }
}

fn assert_join_refused(sql: &str, subject: &str) {
    let error = plan_error(sql);
    let refusal = cugeo_geometry_cases::select_refusal(sql, &error);
    assert_eq!(refusal.subject, subject, "{sql}: {error}");
    assert_eq!(
        (error.stage(), error.layer(), error.refusal_class()),
        (
            FileQueryStage::PhysicalLowering,
            RejectionLayer::Planner,
            Some(RefusalClass::MissingCapability)
        ),
        "{sql}: {error}"
    );
}

fn staged(sql: &str) {
    let selection = select(sql).unwrap_or_else(|error| panic!("{sql}: {error}"));
    assert!(
        selection.stage_plan().is_some(),
        "{sql}: {}",
        selection.summary()
    );
}

/// Asserts that Select refuses `sql` with `subject`, for a reason naming
/// `item`.
fn refused(sql: &str, subject: &str, item: &str) {
    let error = plan_error(sql);
    let refusal = cugeo_geometry_cases::select_refusal(sql, &error);
    assert_eq!(refusal.subject, subject, "{sql}: {error}");
    assert!(refusal.reason.contains(item), "{sql}: {error}");
}

const SHAPE: &str = "ST_GeomFromWKB(shape)";
const LOC: &str = "ST_GeomFromWKB(loc)";
const OUTLINE: &str = "ST_GeomFromWKB(outline)";

#[test]
fn transform_literal_targets_admit_without_runtime_capabilities() {
    for operand in [SHAPE, LOC, OUTLINE] {
        for target in ["3857", "4326", "0", "-1", "999283", "999999", "2147483647"] {
            let geometry = format!("ST_Transform({operand}, {target})");
            for sql in [
                format!("SELECT site_id, {geometry} FROM sites"),
                format!("SELECT site_id FROM sites WHERE ST_IsEmpty({geometry})"),
                format!("SELECT ST_NPoints({geometry}), COUNT(*) FROM sites GROUP BY ST_NPoints({geometry})"),
                format!("SELECT site_id FROM sites WHERE ST_DWithin({geometry}, ST_GeomFromText('POINT(0 0)'), 0.1)"),
            ] {
                staged(&sql);
            }
        }
        staged(&format!(
            "SELECT site_id, ST_Transform({operand}, NULL) FROM sites"
        ));
    }
}

/// The CUGEO_GEOMETRY_CUDF_OP_SCALAR_CALL contract keeps original operand
/// occurrences, including a Transform used by a join or DWithin.
#[test]
fn transform_records_reach_geometry_consumers() {
    for sql in [
        "SELECT s.site_id, a.area_id FROM sites s JOIN areas a ON ST_Intersects(ST_Transform(ST_Centroid(ST_GeomFromWKB(s.outline)),3857), ST_Transform(ST_Buffer(ST_GeomFromWKB(a.bounds),0.1),3857))",
        "SELECT site_id FROM sites WHERE ST_DWithin(ST_Transform(ST_GeomFromWKB(outline),3857), ST_GeomFromText('POINT(0 0)'),0.1)",
    ] {
        let planned = planned(sql).unwrap_or_else(|error| panic!("{sql}: {error}"));
        let desc = planned.descriptor();
        let names = desc.operation_name_bytes();
        let details = desc.operation_detail_bytes();
        let mut reached = false;
        for (i, op) in desc.operations().iter().enumerate() {
            if names[i] != b"spatial:transform" {
                continue;
            }
            assert_eq!(details[i], b"geometry_target_literal");
            assert_eq!(op.reference_count, 2);
            let refs = &desc.references()[op.reference_offset as usize..][..2];
            let target = desc.operations().iter().find(|value| value.subject_id == refs[1].id).unwrap();
            assert_eq!(target.operation_kind, cugeo_geometry_execution::data::c_abi::CUGEO_GEOMETRY_CUDF_OP_LITERAL);
            assert_eq!(target.logical_type, cugeo_geometry_execution::data::c_abi::CUGEO_GEOMETRY_CUDF_TYPE_INT32);
            assert_eq!(target.value_bits, 3857);
            reached |= desc.operations().iter().enumerate().any(|(consumer, operation)| {
                matches!(names[consumer], b"spatial:intersects" | b"spatial:dwithin")
                    && desc.references()[operation.reference_offset as usize..]
                        [..operation.reference_count as usize]
                        .iter()
                        .any(|reference| reference.kind == cugeo_geometry_execution::data::c_abi::CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE && reference.id == op.subject_id)
            });
        }
        assert!(reached, "{sql}: no consumer reads the Transform occurrence");
    }
}

#[test]
fn transform_native_stage_refuses_a_field_target() {
    use cugeo_geometry_execution::data::c_abi::*;
    let planned =
        planned("SELECT area_id, ST_Transform(ST_GeomFromWKB(bounds),3857) FROM areas").unwrap();
    let owned = planned.descriptor();
    let names = owned.operation_name_bytes();
    let transform = names
        .iter()
        .position(|name| *name == b"spatial:transform")
        .unwrap();
    let field = owned
        .operations()
        .iter()
        .find(|op| {
            op.operation_kind == CUGEO_GEOMETRY_CUDF_OP_FIELD
                && owned.fields().iter().any(|field| {
                    u64::from(field.field_id) == op.input0
                        && field.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_INT32
                })
        })
        .unwrap();
    let mut references = owned.references().to_vec();
    let target = owned.operations()[transform].reference_offset as usize + 1;
    let literal = references[target].id;
    for reference in &mut references {
        if reference.kind == CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE && reference.id == field.subject_id
        {
            reference.id = literal;
        }
    }
    references[target].id = field.subject_id;
    let mut descriptor = owned.descriptor();
    descriptor.references = references.as_ptr();
    let refusal = cugeo_geometry_cases::native_admission(&descriptor, &[], &[]).unwrap_err();
    assert_eq!(refusal.status, CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE);
    assert!(
        refusal
            .message
            .contains("ST_Transform target must be an Int32 literal or NULL"),
        "{}",
        refusal.message
    );
}

/// Literal SRID labels over source, computed and constant geometry, in every
/// relational position, with labels that normalize to themselves, to zero
/// and into the reference's reserved range, and a NULL label.
#[test]
fn literal_labels_plan_over_source_and_computed_geometry() {
    for operand in [
        SHAPE.to_owned(),
        LOC.to_owned(),
        OUTLINE.to_owned(),
        format!("ST_Centroid({SHAPE})"),
        format!("ST_Buffer({LOC}, 0.5)"),
        "ST_GeomFromText('POINT(1 2)')".to_owned(),
    ] {
        for label in [
            "4326",
            "0",
            "-1",
            "999999",
            "1000000",
            "2147483647",
            "-2147483648",
            "NULL",
        ] {
            let geometry = format!("ST_SetSRID({operand}, {label})");
            for sql in [
                format!("SELECT site_id, {geometry} AS g FROM sites"),
                format!("SELECT site_id FROM sites WHERE ST_IsEmpty({geometry})"),
                format!("SELECT ST_NPoints({geometry}), COUNT(*) FROM sites GROUP BY ST_NPoints({geometry})"),
                format!("SELECT site_id FROM sites ORDER BY {geometry}, site_id"),
                format!("SELECT site_id, ST_Centroid({geometry}) AS c FROM sites"),
            ] {
                staged(&sql);
            }
            if !operand.starts_with("ST_GeomFromText") {
                staged(&format!("SELECT site_id FROM sites WHERE ST_DWithin({geometry}, ST_SetSRID(ST_GeomFromText('POINT(0 0)'), {label}), 0.1)"));
            }
        }
    }
    for sql in [
        format!("SELECT ST_SetSRID(ST_SetSRID({SHAPE}, 4326), 0) AS g FROM sites"),
        format!(
            "SELECT site_id, ST_SetSRID({SHAPE}, 3857) AS g FROM sites ORDER BY site_id LIMIT 3"
        ),
    ] {
        staged(&sql);
    }
}

/// A label keeps its operand's families, so a Point x region join whose
/// operands are labeled sources or labeled computed geometry plans as the
/// unlabeled join does.
#[test]
fn labeled_operands_keep_point_region_joins() {
    let label = |g: &str| format!("ST_SetSRID({g}, 4326)");
    let bounds = "ST_GeomFromWKB(a.bounds)";
    let buffered = "ST_Buffer(ST_GeomFromWKB(a.bounds), 0.1)";
    for (point, region) in [
        (bounds.to_owned(), OUTLINE.replace("(", "(s.")),
        (LOC.replace("(", "(s."), buffered.to_owned()),
        (
            format!("ST_Centroid({})", OUTLINE.replace("(", "(s.")),
            buffered.to_owned(),
        ),
    ] {
        for (p, r) in [
            (label(&point), label(&region)),
            (label(&point), region.clone()),
            (point.clone(), label(&region)),
        ] {
            for sql in [
                format!("SELECT s.site_id, a.area_id FROM sites s JOIN areas a ON ST_Intersects({p}, {r})"),
                format!("SELECT s.site_id, a.area_id FROM sites s JOIN areas a ON ST_Contains({r}, {p})"),
                format!("SELECT s.site_id, a.area_id FROM sites s, areas a WHERE ST_Intersects({r}, {p})"),
            ] {
                staged(&sql);
            }
        }
    }
}

/// Literal labels retain source-column admission for pair metrics and KNN.
#[test]
fn labeled_source_operands_keep_source_pair_routes() {
    for sql in [
        "SELECT s.site_id, a.area_id FROM sites s JOIN areas a ON ST_DWithin(ST_SetSRID(ST_GeomFromWKB(s.loc), 4326), ST_SetSRID(ST_GeomFromWKB(a.bounds), 4326), 0.5)",
        "SELECT s.site_id, a.area_id FROM sites s JOIN areas a ON ST_Intersects(ST_SetSRID(ST_GeomFromWKB(s.shape), 4326), ST_SetSRID(ST_GeomFromWKB(a.bounds), 4326))",
        "SELECT s.site_id, a.area_id FROM sites s CROSS JOIN LATERAL (SELECT area_id FROM areas a ORDER BY ST_SetSRID(ST_GeomFromWKB(s.loc), 4326) <-> ST_SetSRID(ST_GeomFromWKB(a.bounds), 4326) LIMIT 2) a",
        "SELECT site_id, ST_DWithin(ST_SetSRID(ST_GeomFromWKB(loc), 4326), ST_SetSRID(ST_GeomFromWKB(shape), 4326), 0.5), ST_Distance(ST_SetSRID(ST_GeomFromWKB(loc), 4326), ST_SetSRID(ST_GeomFromWKB(shape), 4326)) FROM sites",
    ] {
        for fusion in [Fusion::Enabled, Fusion::Disabled] {
            staged_on(sql, fusion);
        }
    }
}

/// The CUGEO_GEOMETRY_CUDF_OP_SCALAR_CALL record carries the label as written; the
/// canonical result type, not the literal, holds the normalized SRID.
#[test]
fn set_srid_records_carry_the_written_label() {
    use cugeo_geometry_execution::data::c_abi::*;
    for (label, written) in [("4326", 4326_i64), ("1000000", 1_000_000), ("-5", -5)] {
        let sql = format!(
            "SELECT s.site_id FROM sites s JOIN areas a ON ST_Intersects(ST_SetSRID(ST_Centroid(ST_GeomFromWKB(a.bounds)), {label}), ST_SetSRID(ST_Buffer(ST_GeomFromWKB(s.outline), 0.1), {label}))"
        );
        let planned = planned(&sql).unwrap_or_else(|error| panic!("{sql}: {error}"));
        let desc = planned.descriptor();
        let names = desc.operation_name_bytes();
        let details = desc.operation_detail_bytes();
        let mut labels = 0;
        let mut reached = false;
        for (i, op) in desc.operations().iter().enumerate() {
            if names[i] != b"spatial:set_srid" {
                continue;
            }
            labels += 1;
            assert_eq!(details[i], b"geometry_srid_literal");
            assert_eq!(op.reference_count, 2);
            let refs = &desc.references()[op.reference_offset as usize..][..2];
            let literal = desc
                .operations()
                .iter()
                .find(|value| value.subject_id == refs[1].id)
                .unwrap();
            assert_eq!(literal.operation_kind, CUGEO_GEOMETRY_CUDF_OP_LITERAL);
            assert_eq!(literal.logical_type, CUGEO_GEOMETRY_CUDF_TYPE_INT32);
            assert_eq!(literal.value_bits as i64 as i32, written as i32, "{sql}");
            reached |= desc
                .operations()
                .iter()
                .enumerate()
                .any(|(consumer, operation)| {
                    names[consumer] == b"spatial:intersects"
                        && desc.references()[operation.reference_offset as usize..]
                            [..operation.reference_count as usize]
                            .iter()
                            .any(|reference| {
                                reference.kind == CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE
                                    && reference.id == op.subject_id
                            })
                });
        }
        assert_eq!(labels, 2, "{sql}");
        assert!(reached, "{sql}: no predicate reads a label occurrence");
    }
}

#[test]
fn set_srid_native_stage_refuses_a_field_label() {
    use cugeo_geometry_execution::data::c_abi::*;
    let planned =
        planned("SELECT area_id, ST_SetSRID(ST_Centroid(ST_GeomFromWKB(bounds)), 4326) FROM areas")
            .unwrap();
    let owned = planned.descriptor();
    let names = owned.operation_name_bytes();
    let label = names
        .iter()
        .position(|name| *name == b"spatial:set_srid")
        .unwrap();
    let field = owned
        .operations()
        .iter()
        .find(|op| {
            op.operation_kind == CUGEO_GEOMETRY_CUDF_OP_FIELD
                && owned.fields().iter().any(|field| {
                    u64::from(field.field_id) == op.input0
                        && field.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_INT32
                })
        })
        .unwrap();
    let mut references = owned.references().to_vec();
    let slot = owned.operations()[label].reference_offset as usize + 1;
    let literal = references[slot].id;
    for reference in &mut references {
        if reference.kind == CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE && reference.id == field.subject_id
        {
            reference.id = literal;
        }
    }
    references[slot].id = field.subject_id;
    let mut descriptor = owned.descriptor();
    descriptor.references = references.as_ptr();
    let refusal = cugeo_geometry_cases::native_admission(&descriptor, &[], &[]).unwrap_err();
    assert_eq!(
        refusal.status, CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE,
        "{}",
        refusal.message
    );
}

/// A planned `spatial:set_srid` operation whose result nullability differs from
/// its operands' (STRICT: nullable exactly when the geometry or the label
/// is) is refused by native admission's program validation of the call's
/// type contract. The operation's value contract and its output value record
/// come from the same call planned over a nullable column, so they stay
/// consistent with each other and with the consumer; its inputs and every
/// other record stay as planned over the non-nullable column. The status names
/// the layer: program validation refuses with `CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH`, while
/// StagePlan's check of the same types would refuse with `CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE`.
#[test]
fn set_srid_native_admission_refuses_a_flipped_result_nullability() {
    let query = |column: &str| {
        planned(&format!(
            "SELECT area_id, ST_SetSRID(ST_Centroid(ST_GeomFromWKB({column})), 4326) AS g FROM areas"
        ))
        .unwrap()
    };
    let set_srid =
        |owned: &cugeo_geometry_execution::data::c_abi::CugeoGeometryCudfOwnedProgramDesc| {
            owned
                .operation_name_bytes()
                .iter()
                .position(|name| *name == b"spatial:set_srid")
                .unwrap()
        };
    let (required_plan, nullable_plan) = (query("frame"), query("bounds"));
    let (required, nullable) = (required_plan.descriptor(), nullable_plan.descriptor());
    let (index, other) = (set_srid(required), set_srid(nullable));
    assert_eq!(required.operations()[index].nullable, 0);
    assert_eq!(nullable.operations()[other].nullable, 1);
    // The value record after the capability header and the two inputs.
    let output =
        |owned: &cugeo_geometry_execution::data::c_abi::CugeoGeometryCudfOwnedProgramDesc,
         index: usize| {
            usize::try_from(owned.operations()[index].semantic_offset).unwrap() + 3
        };
    let mut operations = required.operations().to_vec();
    operations[index].nullable = nullable.operations()[other].nullable;
    operations[index].type_digest = nullable.operations()[other].type_digest;
    let mut semantics = required.semantics().to_vec();
    semantics[output(required, index)] = nullable.semantics()[output(nullable, other)];
    let mut descriptor = required.descriptor();
    descriptor.operations = operations.as_ptr();
    descriptor.semantics = semantics.as_ptr();
    let refusal = cugeo_geometry_cases::native_admission(&descriptor, &[], &[]).unwrap_err();
    assert_eq!(
        refusal.status,
        cugeo_geometry_execution::data::c_abi::CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH,
        "{}",
        refusal.message
    );
}

/// Every function, as a projected value over each declared and undeclared
/// operand.
#[test]
fn functions_project_over_any_operand() {
    for operand in [SHAPE, LOC, OUTLINE] {
        for item in [
            format!("ST_Centroid({operand})"),
            format!("ST_Envelope({operand})"),
            format!("ST_X(ST_Centroid({operand}))"),
            format!("ST_Area({operand})"),
            format!("ST_Area(ST_Envelope({operand}))"),
            format!("ST_NPoints({operand})"),
            format!("GeometryType({operand})"),
            format!("ST_GeometryType({operand})"),
            format!("ST_XMin({operand})"),
            format!("ST_YMin({operand})"),
            format!("ST_XMax({operand})"),
            format!("ST_YMax({operand})"),
            format!("ST_Area({operand}) / ST_Area(ST_Envelope({operand}))"),
            format!("ST_ConvexHull({operand})"),
            format!("ST_Area(ST_ConvexHull({operand}))"),
            format!("ST_NPoints(ST_ConvexHull({operand}))"),
            format!("ST_GeometryType(ST_ConvexHull({operand}))"),
            format!("ST_ConvexHull(ST_Centroid({operand}))"),
            format!("ST_Envelope(ST_ConvexHull({operand}))"),
        ] {
            staged(&format!("SELECT site_id, {item} AS v FROM sites"));
        }
    }
    staged(&format!(
        "SELECT site_id, ST_Area(ST_Buffer({LOC}, 0.5)) AS v FROM sites"
    ));
    staged(&format!(
        "SELECT site_id, ST_Buffer({SHAPE}, 0.5) AS v FROM sites"
    ));
}

/// ST_SRID and the WKB writers project over every operand, in both byte
/// orders, and compose with filters, group keys and aggregates.
#[test]
fn srid_and_wkb_output_plan_in_every_position() {
    for operand in [SHAPE, LOC, OUTLINE, "ST_Centroid(ST_GeomFromWKB(shape))"] {
        for item in [
            format!("ST_SRID({operand})"),
            format!("ST_AsBinary({operand})"),
            format!("ST_AsBinary({operand}, 'XDR')"),
            format!("ST_AsBinary({operand}, 'ndr')"),
            format!("ST_AsEWKB({operand})"),
            format!("ST_AsEWKB({operand}, 'xdr')"),
        ] {
            staged(&format!("SELECT site_id, {item} AS v FROM sites"));
        }
    }
    for sql in [
        format!("SELECT site_id FROM sites WHERE ST_SRID({SHAPE}) = 0"),
        format!("SELECT ST_SRID({SHAPE}) AS s, COUNT(*) FROM sites GROUP BY s"),
        format!("SELECT COUNT(ST_AsBinary({SHAPE})) FROM sites"),
        format!("SELECT site_id FROM sites WHERE ST_AsEWKB({SHAPE}) IS NULL"),
        "SELECT a.label, ST_AsBinary(ST_GeomFromWKB(s.loc)) FROM sites s JOIN areas a ON s.site_id = a.area_id"
            .to_owned(),
    ] {
        staged(&sql);
    }
}

/// ST_Length of a geometry operand plans wherever ST_Area of it does: as a
/// projected value, filter, aggregate argument, sort key and join output, and
/// beside an `ST_Length(ST_MakeLine(a, b))` metric of the same Project. A
/// refusal fails with its stage, layer and refusal class.
#[test]
fn length_plans_wherever_area_does() {
    let templates = [
        "SELECT site_id, {m}({g}) AS v FROM sites s",
        "SELECT site_id, {m}({g}) / 1000 AS v FROM sites s",
        "SELECT site_id, {m}({g}) / 1000 AS v FROM sites s ORDER BY v DESC, site_id LIMIT 5",
        "SELECT site_id FROM sites s WHERE {m}({g}) > 4",
        "SELECT SUM({m}({g})), AVG({m}({g})) FROM sites s",
        "SELECT a.area_id, {m}({g}) AS v FROM areas a JOIN sites s \
         ON ST_Intersects(ST_GeomFromWKB(a.bounds), ST_GeomFromWKB(s.outline))",
        "SELECT site_id, ST_Length(ST_MakeLine(ST_GeomFromWKB(s.loc), ST_GeomFromWKB(s.loc))) \
         AS d, {m}({g}) AS v FROM sites s",
    ];
    for template in templates {
        for operand in ["shape", "loc", "outline"] {
            for measure in ["ST_Area", "ST_Length"] {
                let sql = template
                    .replace("{m}", measure)
                    .replace("{g}", &format!("ST_GeomFromWKB(s.{operand})"));
                let mut config = FileQueryConfig::new(catalog());
                config.geometry_hints = declared();
                match plan_file_query(
                    &sql,
                    &config,
                    &AnySource,
                    CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] },
                ) {
                    Ok(planned) => {
                        cugeo_geometry_cases::assert_native_admits(&sql, &planned);
                        assert!(planned.selection().stage_plan().is_some(), "{sql}");
                    }
                    Err(error) => panic!(
                        "{sql}: {:?}: {error}",
                        (error.stage(), error.layer(), error.refusal_class())
                    ),
                }
            }
        }
    }
}

/// ST_DistanceSphere of two Point operands, with and without a literal or
/// per-row radius, plans in every relational position, over a join's pairs and
/// against a constant, and native admission agrees; an operand declared
/// Polygon is refused before execution.
#[test]
fn distance_sphere_plans_over_point_operands() {
    let templates = [
        "SELECT site_id, {d} AS v FROM sites s",
        "SELECT site_id, {d} / 1000.0 AS v FROM sites s ORDER BY v, site_id LIMIT 3",
        "SELECT site_id FROM sites s WHERE {d} > 4",
        "SELECT SUM({d}), MIN({d}) FROM sites s",
        "SELECT site_id, ROW_NUMBER() OVER (PARTITION BY site_id ORDER BY {d}) FROM sites s",
        "SELECT a.area_id, {d} AS v FROM areas a JOIN sites s \
         ON ST_Intersects(ST_GeomFromWKB(a.bounds), ST_GeomFromWKB(s.loc))",
        "SELECT s.site_id, t.site_id, {d} AS v FROM sites s JOIN sites t ON s.site_id = t.site_id",
    ];
    for template in templates {
        for distance in [
            "ST_DistanceSphere(ST_GeomFromWKB(s.loc), ST_GeomFromWKB(s.loc))",
            "ST_DistanceSphere(ST_GeomFromWKB(s.loc), ST_GeomFromWKB(s.shape), 6371000.0)",
            "ST_DistanceSphere(ST_GeomFromWKB(s.loc), ST_GeomFromText('POINT(1 2)'), s.weight)",
        ] {
            staged(&template.replace("{d}", distance));
        }
    }
    let sql = format!("SELECT ST_DistanceSphere({LOC}, {OUTLINE}, 1.0) FROM sites");
    let error = plan_error(&sql);
    assert_eq!(
        (error.stage(), error.layer(), error.refusal_class()),
        (
            FileQueryStage::PhysicalLowering,
            RejectionLayer::Planner,
            Some(RefusalClass::MissingCapability)
        ),
        "{sql}: {error}"
    );
}

/// Over a derived operand whose type excludes LineString, Length has the
/// outcome Area has: the same admission or the same refusal class.
#[test]
fn length_follows_area_over_derived_operands() {
    let operands = [
        "ST_Centroid(ST_GeomFromWKB(s.shape))",
        "ST_Buffer(ST_GeomFromWKB(s.loc), 1.0)",
        "ST_Envelope(ST_GeomFromWKB(s.outline))",
        "ST_MakePoint(1.0, 2.0)",
        "ST_GeomFromText('POINT(1 2)')",
        "ST_GeomFromText('POLYGON((0 0,1 0,1 1,0 0))')",
    ];
    for operand in operands {
        let outcome = |measure: &str| {
            let sql = format!("SELECT site_id, {measure}({operand}) AS v FROM sites s");
            let mut config = FileQueryConfig::new(catalog());
            config.geometry_hints = declared();
            match plan_file_query(
                &sql,
                &config,
                &AnySource,
                CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] },
            ) {
                Ok(planned) => {
                    cugeo_geometry_cases::assert_native_admits(&sql, &planned);
                    Ok(planned.selection().stage_plan().is_some())
                }
                Err(error) => Err((error.stage(), error.layer(), error.refusal_class())),
            }
        };
        assert_eq!(outcome("ST_Length"), outcome("ST_Area"), "{operand}");
    }
}

/// The functions compose with filters, group keys, aggregates and sort keys
/// as any other scalar does.
#[test]
fn functions_compose_relationally() {
    for sql in [
        format!("SELECT site_id FROM sites WHERE ST_NPoints({SHAPE}) > 4"),
        format!("SELECT ST_GeometryType({SHAPE}) AS t, COUNT(*) FROM sites GROUP BY t"),
        format!(
            "SELECT COUNT(*) FROM sites WHERE ST_XMin({SHAPE}) >= -1 AND ST_XMax({SHAPE}) <= 1"
        ),
        format!("SELECT SUM(ST_NPoints({SHAPE})), AVG(ST_Area({SHAPE})) FROM sites"),
        format!(
            "SELECT site_id, ST_Area({SHAPE}) AS a FROM sites ORDER BY a DESC, site_id LIMIT 5"
        ),
        format!(
            "SELECT site_id, ST_X(ST_Centroid({SHAPE})) AS x FROM sites ORDER BY x, site_id LIMIT 3"
        ),
        "SELECT label, ST_YMax(ST_GeomFromWKB(bounds)) FROM areas WHERE label IS NOT NULL"
            .to_owned(),
        "SELECT FLOOR(weight / 0.25) AS bucket, COUNT(*) FROM sites GROUP BY bucket".to_owned(),
        "SELECT EXTRACT(HOUR FROM seen) AS h, COUNT(*) FROM sites GROUP BY h ORDER BY h".to_owned(),
        "SELECT site_id, date_part('dow', seen), EXTRACT(EPOCH FROM seen) FROM sites".to_owned(),
        "SELECT site_id FROM sites WHERE EXTRACT(YEAR FROM seen) = 2024".to_owned(),
        format!("SELECT site_id FROM sites WHERE ST_Area(ST_ConvexHull({SHAPE})) > 1"),
        format!(
            "SELECT ST_GeometryType(ST_ConvexHull({SHAPE})) AS t, COUNT(*) FROM sites GROUP BY t"
        ),
        format!("SELECT SUM(ST_Area(ST_ConvexHull({SHAPE}))) FROM sites"),
        format!(
            "SELECT site_id, ST_ConvexHull({SHAPE}) AS h FROM sites \
             ORDER BY ST_Area(ST_ConvexHull({SHAPE})) DESC, site_id LIMIT 5"
        ),
        format!(
            "SELECT site_id, ST_Area({OUTLINE}) / ST_Area(ST_ConvexHull({OUTLINE})) AS solidity \
             FROM sites WHERE ST_Area(ST_ConvexHull({OUTLINE})) > 0"
        ),
        format!(
            "SELECT site_id FROM sites WHERE ST_Intersects(ST_ConvexHull({SHAPE}), \
             ST_GeomFromText('POLYGON((0 0,2 0,2 2,0 2,0 0))'))"
        ),
        format!(
            "SELECT site_id, ST_Distance(ST_ConvexHull({SHAPE}), ST_GeomFromText('POINT(5 5)')) \
             FROM sites"
        ),
    ] {
        staged(&sql);
    }
}

/// Computed join operands keep source decode and result residency separate
/// (stage contracts: Geometry decode families, streaming and partitioning).
#[test]
fn computed_point_region_joins() {
    for source in ["loc", "outline", "shape"] {
        let region = format!("ST_Buffer(ST_GeomFromWKB(s.{source}), 0.1)");
        for point in [
            "ST_GeomFromWKB(a.bounds)",
            "ST_Centroid(ST_GeomFromWKB(a.bounds))",
        ] {
            for sql in [
            format!("SELECT a.area_id, s.site_id FROM areas a JOIN sites s ON ST_Intersects({point}, {region})"),
            format!("SELECT a.area_id, s.site_id FROM areas a, sites s WHERE ST_Intersects({point}, {region})"),
            format!("SELECT a.area_id, s.site_id FROM areas a JOIN sites s ON ST_Contains({region}, {point})"),
            format!("WITH r AS (SELECT site_id, {region} AS buffered FROM sites s) SELECT a.area_id, r.site_id FROM areas a JOIN r ON ST_Intersects({point}, r.buffered)"),
            format!("WITH r AS (SELECT site_id, {region} AS buffered FROM sites s ORDER BY site_id LIMIT 3) SELECT a.area_id, r.site_id FROM areas a JOIN r ON ST_Intersects({point}, r.buffered)"),
        ] {
            let selection = select(&sql).unwrap_or_else(|error| panic!("{sql}: {error}"));
            let inputs = selection.stage_plan().unwrap().input("sites").unwrap();
            assert!(!inputs.streamed, "{sql}");
            assert_eq!(inputs.families[source], match source {
                "loc" => FamilyRequirement::Point,
                "outline" => FamilyRequirement::Region,
                _ => FamilyRequirement::Any,
            }, "{sql}");
        }
        }
    }
    let sql = "WITH r AS (SELECT site_id, ST_Buffer(ST_GeomFromWKB(shape), 0.1) AS buffered FROM sites ORDER BY site_id LIMIT 3), p AS (SELECT area_id, ST_GeomFromWKB(bounds) AS pt FROM areas ORDER BY area_id LIMIT 4) SELECT p.area_id, r.site_id FROM p JOIN r ON ST_Intersects(p.pt, r.buffered)";
    let selection = select(sql).unwrap();
    assert!(
        selection
            .stage_plan()
            .unwrap()
            .input("areas")
            .unwrap()
            .streamed
    );
    refused(
        "SELECT a.area_id FROM areas a JOIN sites s ON ST_Intersects(ST_Centroid(ST_GeomFromWKB(a.bounds)), ST_Buffer(ST_GeomFromWKB(s.loc), s.weight))",
        "spatial:buffer", "distance",
    );
    staged(
        "SELECT a.area_id FROM areas a JOIN sites s ON ST_Intersects(ST_Centroid(ST_GeomFromWKB(a.bounds)), ST_Buffer(ST_GeomFromWKB(s.loc), 'NaN'::float8)) LIMIT 1",
    );
}

/// Buffer body errors remain runtime conditions in computed join operands
/// (stage contracts: selected-row evaluation and geometry expressions).
#[test]
fn computed_joins_admit_buffer_distance_errors() {
    for distance in [
        "'NaN'::float8",
        "'Infinity'::float8",
        "'-Infinity'::float8",
        "(SELECT MAX(weight) FROM sites)",
    ] {
        let buffered = format!("ST_Buffer(ST_Centroid(ST_GeomFromWKB(s.outline)), {distance})");
        for (form, sql) in [
            format!("SELECT a.area_id, s.site_id FROM areas a JOIN sites s ON a.area_id = s.site_id AND ST_Intersects(ST_GeomFromWKB(a.bounds), {buffered})"),
            format!("SELECT a.area_id, s.site_id FROM areas a, sites s WHERE ST_Contains({buffered}, ST_GeomFromWKB(a.bounds)) AND a.area_id < 0"),
            format!("SELECT a.area_id, r.site_id FROM areas a JOIN (SELECT site_id, {buffered} AS g FROM sites s) r ON ST_Intersects(ST_GeomFromWKB(a.bounds), r.g) WHERE a.area_id < 0"),
            format!("WITH source AS (SELECT site_id, ST_GeomFromWKB(outline) AS shape FROM sites), r AS (SELECT site_id, ST_Buffer(ST_Centroid(shape), {distance}) AS g FROM source) SELECT a.area_id, r.site_id FROM areas a JOIN r ON a.area_id = r.site_id AND ST_Intersects(ST_GeomFromWKB(a.bounds), r.g)"),
        ].into_iter().enumerate() {
            if distance.starts_with("(SELECT") && form < 2 {
                continue;
            }
            for fusion in [Fusion::Enabled, Fusion::Disabled] {
                staged_on(&sql, fusion);
            }
        }
    }
    refused(
        "SELECT a.area_id FROM areas a JOIN sites s ON ST_DWithin(ST_Centroid(ST_GeomFromWKB(a.bounds)), ST_Buffer(ST_GeomFromWKB(s.loc), 0.5), 1.0)",
        "spatial:dwithin", "per-row source operands",
    );
    let sql = "SELECT a.area_id, s.site_id FROM areas a JOIN sites s ON a.area_id = s.site_id AND ST_Intersects(ST_Centroid(ST_Buffer(ST_GeomFromWKB(a.bounds), '-Infinity'::float8)), ST_GeomFromWKB(s.outline))";
    for fusion in [Fusion::Enabled, Fusion::Disabled] {
        staged_on(sql, fusion);
    }
}

/// Computed overlays and unary region calls keep their full result type
/// through filters and pair with decoded or computed operands under Intersects. Native admission
/// checks each delivery choice independently of result families.
#[test]
fn computed_intersection_pairs_read_row_families() {
    for result in [
        "ST_Intersection(ST_GeomFromWKB(s.shape), ST_GeomFromWKB(a.bounds))",
        "ST_Difference(ST_GeomFromWKB(s.shape), ST_GeomFromWKB(a.bounds))",
        "ST_Union(ST_GeomFromWKB(s.shape), ST_GeomFromWKB(a.bounds))",
        "ST_SymDifference(ST_GeomFromWKB(s.shape), ST_GeomFromWKB(a.bounds))",
        "ST_UnaryUnion(ST_GeomFromWKB(s.shape))",
    ] {
        let clips = format!("SELECT s.site_id, {result} AS g FROM sites s JOIN areas a ON ST_Intersects(ST_GeomFromWKB(s.shape), ST_GeomFromWKB(a.bounds))");
        // backends/cudf/contracts/equi-join.md requires SPATIAL_JOIN for spatial joins.
        for filter in [
            "",
            " WHERE ST_GeometryType(c.g) IN ('ST_Polygon', 'ST_MultiPolygon')",
        ] {
            for other in [
                "ST_GeomFromWKB(d.bounds)",
                "ST_Envelope(ST_GeomFromWKB(d.bounds))",
            ] {
                for operands in [format!("c.g, {other}"), format!("{other}, c.g")] {
                    for sql in [
                        format!("WITH c AS ({clips}) SELECT c.site_id, d.area_id FROM c JOIN areas d ON ST_Intersects({operands}){filter}"),
                        format!("WITH c AS ({clips}) SELECT c.site_id FROM c WHERE EXISTS (SELECT 1 FROM areas d WHERE ST_Intersects({operands})){and_filter}", and_filter = filter.replace(" WHERE ", " AND ")),
                    ] {
                        for fusion in [Fusion::Enabled, Fusion::Disabled] {
                            let selection = select_hints(&sql, fusion, declared()).unwrap();
                            assert!(
                                selection.stage_plan().unwrap().stages.iter().all(|stage| stage.implementation != I::EquiJoin),
                                "{sql} {fusion:?}: {}", selection.summary()
                            );
                            assert!(selection.stage_plan().unwrap().stages.iter().any(|stage| stage.implementation == I::SpatialJoin), "{sql} {fusion:?}");
                        }
                    }
                }
            }
        }
    }
}

/// ST_Intersects, ST_Contains and ST_Within (which binds as the converse
/// ST_Contains) over a computed per-row operand evaluate
/// pair by pair over their relation's rows (stage contracts: spatial
/// predicates over two per-row operands): one row's own operands, a join's
/// pairs projected, filtered or carried through an ordered LIMIT, in either
/// operand order, fused and generic. Source decode is independent of each
/// computed row's family. Intersects
/// also admits centroids and envelopes; Contains requires Polygon and
/// MultiPolygon results. Other calls are refused.
#[test]
fn computed_scalar_pair_predicates() {
    let mut hints = declared();
    hints.insert(
        ("areas".to_owned(), "bounds".to_owned()),
        CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON,
    );
    for (source, computed) in [
        ("outline", "ST_Buffer(ST_GeomFromWKB(s.outline), 0.1)"),
        ("shape", "ST_Buffer(ST_GeomFromWKB(s.shape), 0)"),
        ("loc", "ST_Buffer(ST_GeomFromWKB(s.loc), 0.5)"),
    ] {
        let row = format!("ST_GeomFromWKB(s.{source})");
        let pairs = format!("SELECT a.area_id, s.site_id, ST_GeomFromWKB(a.bounds) AS ag, {computed} AS bg FROM areas a JOIN sites s ON a.area_id = s.site_id OR a.area_id < 0");
        for predicate in ["ST_Intersects", "ST_Contains", "ST_Within"] {
            for (left, right) in [("ag", "bg"), ("bg", "ag")] {
                for sql in [
                    format!("SELECT s.site_id, {predicate}({row}, {computed}) FROM sites s"),
                    format!("SELECT s.site_id, {predicate}({computed}, {row}) FROM sites s"),
                    format!("SELECT s.site_id FROM sites s WHERE {predicate}({computed}, {row})"),
                    format!("SELECT area_id, site_id, {predicate}({left}, {right}) FROM ({pairs}) p"),
                    format!("WITH p AS ({pairs}) SELECT area_id, site_id FROM p WHERE {predicate}({left}, {right})"),
                    format!("WITH p AS ({pairs} ORDER BY a.area_id DESC, s.site_id LIMIT 5) SELECT area_id, site_id, {predicate}({left}, {right}) FROM p"),
                ] {
                    for fusion in [Fusion::Enabled, Fusion::Disabled] {
                        let selection = select_hints(&sql, fusion, hints.clone())
                            .unwrap_or_else(|error| panic!("{sql} {fusion:?}: {error}"));
                        assert!(selection.stage_plan().is_some(), "{sql}");
                    }
                }
            }
        }
    }
    let computed = "ST_Buffer(ST_GeomFromWKB(outline), 0.1)";
    for (predicate, subject) in [
        ("ST_Covers", "spatial:covers"),
        ("ST_CoveredBy", "spatial:covered_by"),
        ("ST_Touches", "spatial:touches"),
    ] {
        refused(
            &format!("SELECT site_id, {predicate}({OUTLINE}, {computed}) FROM sites"),
            subject,
            "pairs only in ST_Intersects and ST_Contains",
        );
    }
    refused(
        &format!("SELECT site_id, ST_DWithin({OUTLINE}, {computed}, 1.0) FROM sites"),
        "spatial:dwithin",
        "pairs only in ST_Intersects and ST_Contains",
    );
    for other in [
        format!("ST_Centroid({OUTLINE})"),
        format!("ST_Envelope({OUTLINE})"),
    ] {
        staged(&format!(
            "SELECT site_id, ST_Intersects({OUTLINE}, {other}) FROM sites"
        ));
        refused(
            &format!("SELECT site_id, ST_Contains({OUTLINE}, {other}) FROM sites"),
            "spatial:contains",
            "result type holds",
        );
    }
    for distance in ["'NaN'::float8", "'Infinity'::float8"] {
        staged(&format!("SELECT site_id, ST_Contains(ST_Buffer({OUTLINE}, {distance}), {OUTLINE}) FROM sites LIMIT 2"));
    }
}

/// A Buffer executes over every family (a Polygon column, a constant
/// polygon, an undeclared column); a per-row distance is refused as missing
/// capability, never as invalid SQL.
#[test]
fn buffer_admits_every_family_and_refuses_a_per_row_distance() {
    for sql in [
        format!("SELECT ST_Area(ST_Buffer({OUTLINE}, 1.0)) FROM sites"),
        format!("SELECT site_id FROM sites WHERE ST_Area(ST_Buffer({SHAPE}, -0.5)) > 1"),
        format!("SELECT site_id FROM sites WHERE ST_Area(ST_Buffer({SHAPE}, -0.5, 'quad_segs=8')) > 1"),
        format!("SELECT ST_Area(ST_Buffer({OUTLINE}, 1.0, 'endcap=round join=round')) FROM sites"),
        "SELECT site_id, ST_Buffer(ST_GeomFromText('POLYGON((0 0, 1 0, 1 1, 0 0))'), 1.0) FROM sites"
            .to_owned(),
    ] {
        staged(&sql);
    }
    refused(
        &format!("SELECT ST_Buffer({LOC}, weight) FROM sites"),
        "spatial:buffer",
        "distance",
    );
}

/// ST_AsText and ST_AsEWKT plan in every position with no digit count, a
/// literal one or one constant over the rows (NULL and negative included);
/// a per-row count is refused, a null-extended side's constant included. An
/// outer join's ON condition keeps an input's constant count before null
/// extension, except a field from a zero-or-one input remains row-valued.
/// Their operand column keeps Z and M, so its planar load refuses a Z or M
/// record rather than writing its text flattened.
#[test]
fn geometry_text_admits_constant_digits_and_keeps_axes() {
    for sql in [
        format!("SELECT site_id, ST_AsText({SHAPE}), ST_AsEWKT({SHAPE}) FROM sites"),
        format!("SELECT ST_AsText({SHAPE}, 3), ST_AsEWKT({SHAPE}, -1) FROM sites"),
        format!("SELECT ST_AsText({SHAPE}, NULL::int4) FROM sites"),
        format!("SELECT ST_AsText({SHAPE}, (SELECT MAX(area_id) FROM areas)) FROM sites"),
        format!("SELECT site_id FROM sites WHERE ST_AsText({LOC}, 2) = 'POINT(1 1)'"),
        format!("SELECT ST_AsEWKT({OUTLINE}), count(*) FROM sites GROUP BY 1"),
        format!("SELECT site_id FROM sites ORDER BY ST_AsText({SHAPE}), site_id LIMIT 2"),
        "SELECT site_id, ST_AsText(ST_GeomFromText('POINT(0.1 -0.0)'), 3) FROM sites".to_owned(),
    ] {
        staged(&sql);
    }
    for function in ["ST_AsText", "ST_AsEWKT"] {
        let source = "(SELECT area_id, 3 AS d FROM areas) a";
        for (left, join, right) in [
            ("sites s", "LEFT", source),
            (source, "RIGHT", "sites s"),
            (source, "LEFT", "sites s"),
            ("sites s", "RIGHT", source),
        ] {
            staged(&format!(
                "SELECT s.site_id FROM {left} {join} JOIN {right} ON s.site_id = a.area_id \
                 AND {function}(ST_GeomFromWKB(s.shape), a.d) = 'POINT(1 2)'"
            ));
        }
    }
    for (function, operation) in [
        ("ST_AsText", "spatial:as_text"),
        ("ST_AsEWKT", "spatial:as_ewkt"),
    ] {
        for source in [
            "(SELECT area_id AS k, area_id AS d FROM areas ORDER BY area_id LIMIT 1) a",
            "(SELECT max(area_id) AS k, min(area_id) AS d FROM areas) a",
        ] {
            for (left, join, right) in [
                ("sites s", "LEFT", source),
                (source, "RIGHT", "sites s"),
                (source, "LEFT", "sites s"),
                ("sites s", "RIGHT", source),
            ] {
                refused(
                    &format!(
                        "SELECT s.site_id FROM {left} {join} JOIN {right} ON s.site_id = a.k \
                         AND {function}(ST_GeomFromWKB(s.shape), a.d) = 'POINT(1 2)'"
                    ),
                    operation,
                    "maxdecimaldigits",
                );
            }
        }
    }
    let singleton = "(SELECT site_id, shape FROM sites ORDER BY site_id LIMIT 1) s";
    for source in [
        "(SELECT area_id AS k, area_id AS d FROM areas ORDER BY area_id LIMIT 1) a",
        "(SELECT max(area_id) AS k, min(area_id) AS d FROM areas) a",
    ] {
        for (left, join, right) in [
            (singleton, "INNER", source),
            (source, "INNER", singleton),
            (singleton, "LEFT", source),
            (source, "RIGHT", singleton),
            (source, "LEFT", singleton),
            (singleton, "RIGHT", source),
        ] {
            for (function, operation) in [
                ("ST_AsText", "spatial:as_text"),
                ("ST_AsEWKT", "spatial:as_ewkt"),
            ] {
                refused(
                    &format!(
                        "SELECT s.site_id FROM {left} {join} JOIN {right} ON s.site_id = a.k \
                         AND {function}(ST_GeomFromWKB(s.shape), a.d) = 'POINT(1 2)'"
                    ),
                    operation,
                    "maxdecimaldigits",
                );
                staged(&format!(
                    "SELECT s.site_id FROM {left} {join} JOIN {right} ON s.site_id = a.k \
                     AND {function}(ST_GeomFromWKB(s.shape), 3) = 'POINT(1 2)'"
                ));
            }
            staged(&format!(
                "SELECT s.site_id FROM {left} {join} JOIN {right} ON s.site_id = a.k \
                 AND ST_IsEmpty(ST_Buffer(ST_GeomFromWKB(s.shape), a.d * 1.0))"
            ));
        }
    }
    refused(
        "SELECT ST_AsText(ST_GeomFromWKB(s.shape), a.area_id) FROM sites s JOIN areas a ON s.site_id = a.area_id",
        "spatial:as_text",
        "maxdecimaldigits",
    );
    refused(
        &format!("SELECT ST_AsEWKT({SHAPE}, CASE WHEN weight > 0 THEN 1 ELSE 2 END) FROM sites"),
        "spatial:as_ewkt",
        "maxdecimaldigits",
    );
    for (sql, operation) in [
        ("SELECT s.site_id, ST_AsText(ST_GeomFromWKB(s.shape), a.d) FROM sites s LEFT JOIN (SELECT area_id, 3 AS d FROM areas) a ON s.site_id = a.area_id ORDER BY s.site_id LIMIT 4", "spatial:as_text"),
        ("SELECT s.site_id, ST_AsEWKT(ST_GeomFromWKB(s.shape), a.d) FROM (SELECT area_id, 3 AS d FROM areas) a RIGHT JOIN sites s ON s.site_id = a.area_id", "spatial:as_ewkt"),
    ] {
        refused(sql, operation, "maxdecimaldigits");
    }
    let decode = |sql: &str| {
        let selection = select(sql).unwrap_or_else(|error| panic!("{sql}: {error}"));
        let tables = selection.stage_plan().expect(sql).tables();
        let [table] = &tables[..] else {
            panic!("{sql}: {} tables", tables.len());
        };
        (table.consumers("shape"), table.keeps_axes("shape"))
    };
    for (sql, consumers) in [
        (
            format!("SELECT ST_AsText({SHAPE}), ST_AsEWKT({SHAPE}, 2) FROM sites"),
            "spatial:as_text|spatial:as_ewkt",
        ),
        (
            format!("SELECT ST_AsText({SHAPE}) FROM sites WHERE ST_Area({SHAPE}) > 1"),
            "spatial:area|spatial:as_text",
        ),
    ] {
        assert_eq!(decode(&sql), (Some(consumers.to_owned()), true), "{sql}");
    }
}

/// ST_Within over a computed operand plans through the stage program, fused
/// and forced-generic: one undeclared WKB column against its own Buffer, and
/// a Buffer CTE shared by an EXISTS consumer and a projecting consumer. The
/// decoded-column and converse ST_Contains forms plan alike.
#[test]
fn within_over_a_computed_operand_plans() {
    let catchments = "WITH catchments AS (SELECT area_id, ST_Buffer(ST_GeomFromWKB(bounds), 1.0) AS geom FROM areas), \
         served AS (SELECT s.site_id FROM sites s WHERE EXISTS (SELECT 1 FROM catchments c WHERE PREDICATE))";
    let mut queries = Vec::new();
    for predicate in [
        "ST_Contains(c.geom, ST_GeomFromWKB(s.loc))",
        "ST_Within(ST_GeomFromWKB(s.loc), c.geom)",
    ] {
        let ctes = catchments.replace("PREDICATE", predicate);
        queries.push(format!(
            "{ctes} SELECT area_id, (SELECT count(*) FROM served) AS served FROM catchments"
        ));
        queries.push(format!("{ctes} SELECT count(*) FROM served"));
    }
    for operands in [
        "ST_GeomFromWKB(shape, 0), ST_Buffer(ST_GeomFromWKB(shape, 0), 1)",
        "ST_GeomFromWKB(shape, 0), ST_GeomFromWKB(shape, 0)",
    ] {
        queries.push(format!("SELECT ST_Within({operands}) AS inside FROM sites"));
    }
    queries.push(
        "SELECT ST_Contains(ST_Buffer(ST_GeomFromWKB(shape, 0), 1), ST_GeomFromWKB(shape, 0)) AS inside FROM sites"
            .to_owned(),
    );
    for sql in queries {
        for fusion in [Fusion::Enabled, Fusion::Disabled] {
            let selection = select_hints(&sql, fusion, declared())
                .unwrap_or_else(|error| panic!("{sql} {fusion:?}: {error}"));
            assert!(selection.stage_plan().is_some(), "{sql} {fusion:?}");
        }
    }
}

/// Output errors below LIMIT are carried until row demand is known.
#[test]
fn buffer_carries_output_errors_below_a_limit() {
    for sql in [
        format!("SELECT ST_NPoints(ST_Buffer({SHAPE}, 'NaN'::float8)) FROM sites LIMIT 1"),
        format!("SELECT site_id, ST_NPoints(ST_Buffer({SHAPE}, 'Infinity'::float8)) FROM sites ORDER BY site_id LIMIT 2"),
        format!("SELECT site_id FROM sites WHERE ST_IsEmpty(ST_Buffer({SHAPE}, '-Infinity'::float8)) LIMIT 3"),
        format!("SELECT site_id, ST_NPoints(ST_Buffer({SHAPE}, (SELECT MAX(weight) FROM sites))) FROM sites LIMIT 1"),
    ] {
        staged(&sql);
    }
    for sql in [
        format!("SELECT ST_NPoints(ST_Buffer({SHAPE}, 'NaN'::float8)) FROM sites"),
        format!("SELECT site_id, ST_NPoints(ST_Buffer({SHAPE}, 1.5)) FROM sites ORDER BY site_id LIMIT 2"),
        format!("SELECT ST_NPoints(ST_Buffer({SHAPE}, NULL::float8)) FROM sites LIMIT 1"),
        format!("SELECT ST_NPoints(ST_Buffer({SHAPE}, 0.5 + 1.0)) FROM sites LIMIT 1"),
        format!("SELECT SUM(ST_NPoints(ST_Buffer({SHAPE}, 'NaN'::float8))) FROM sites LIMIT 1"),
        "SELECT s.site_id, ST_NPoints(ST_Buffer(ST_GeomFromWKB(s.shape), 0.25 + 0.25)) FROM sites s JOIN areas a ON s.site_id = a.area_id LIMIT 1".to_string(),
        format!("SELECT site_id FROM sites WHERE ST_IsEmpty(ST_Buffer({SHAPE}, 'NaN'::float8)) ORDER BY site_id LIMIT 3"),
    ] {
        staged(&sql);
    }
}

fn plan_error(sql: &str) -> FileQueryError {
    let mut config = FileQueryConfig::new(catalog());
    config.geometry_hints = declared();
    match plan_file_query(
        sql,
        &config,
        &AnySource,
        CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] },
    ) {
        Err(error) => error,
        Ok(_) => panic!("{sql}: planned"),
    }
}

/// `sql` planned on `fusion`'s route through the stage program, with the
/// CPU native admission agreeing.
fn staged_on(sql: &str, fusion: Fusion) {
    let mut config = FileQueryConfig::new(catalog());
    config.geometry_hints = declared();
    config.select = SelectOptions::stage_route(fusion);
    let planned = plan_file_query(
        sql,
        &config,
        &AnySource,
        CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] },
    )
    .unwrap_or_else(|error| panic!("{sql} {fusion:?}: {error}"));
    cugeo_geometry_cases::assert_native_admits(sql, &planned);
    assert!(
        planned.selection().stage_plan().is_some(),
        "{sql} {fusion:?}: {}",
        planned.selection().summary()
    );
}

/// PostgreSQL answers a searched CASE over geometry arms (geometry-typed; a
/// NULL arm takes the other arm's type): it plans through the stage program
/// on the fused and forced-generic routes, in every relational position, over
/// same-family and mixed Point/Polygon arms in both orders, NULL arms, a
/// missing ELSE, a constant arm, two calls, nesting, and an overlay arm,
/// which can raise a row error, below a LIMIT.
#[test]
fn searched_geometry_case_plans_through_the_stage_program() {
    let centroid = format!("ST_Centroid({SHAPE})");
    let envelope = format!("ST_Envelope({SHAPE})");
    let point = "ST_GeomFromText('POINT(1 2)')";
    for sql in [
        format!("SELECT site_id, CASE WHEN weight > 0 THEN {centroid} ELSE NULL::geometry END AS g FROM sites"),
        format!("SELECT site_id, CASE WHEN weight > 0 THEN {centroid} END AS g FROM sites"),
        format!("SELECT site_id, CASE WHEN weight > 0 THEN NULL ELSE {centroid} END AS g FROM sites"),
        format!("SELECT site_id, ST_X(CASE WHEN weight > 0 THEN {centroid} ELSE NULL END) AS x FROM sites"),
        format!("SELECT site_id, ST_GeometryType(CASE WHEN weight > 0 THEN {centroid} ELSE {envelope} END) AS t FROM sites"),
        format!("SELECT site_id, CASE WHEN weight > 0 THEN {LOC} ELSE {OUTLINE} END AS g FROM sites"),
        format!("SELECT site_id, CASE WHEN weight > 0 THEN {OUTLINE} ELSE {LOC} END AS g FROM sites"),
        format!("SELECT site_id, CASE WHEN weight > 0 THEN {point} ELSE {SHAPE} END AS g FROM sites"),
        format!("SELECT site_id, CASE WHEN weight > 0 THEN CASE WHEN weight > 1 THEN {LOC} ELSE {centroid} END ELSE {OUTLINE} END AS g FROM sites"),
        "SELECT site_id, ST_IsEmpty(CASE WHEN weight > 0 THEN NULL::geometry ELSE NULL END) AS e FROM sites".to_owned(),
        format!("SELECT site_id FROM sites WHERE ST_IsEmpty(CASE WHEN weight > 0 THEN {centroid} END)"),
        format!("SELECT site_id, ST_NPoints(CASE WHEN weight > 0 THEN {LOC} ELSE {OUTLINE} END) AS n FROM sites ORDER BY site_id LIMIT 3"),
        format!("SELECT site_id, ST_Area(CASE WHEN weight > 0 THEN ST_Intersection(ST_Buffer({LOC}, 1), ST_Buffer({OUTLINE}, 1)) ELSE ST_Buffer({LOC}, 1) END) AS a FROM sites LIMIT 2"),
        "SELECT s.site_id, a.area_id, CASE WHEN s.weight > 0 THEN ST_Centroid(ST_GeomFromWKB(a.bounds)) ELSE ST_GeomFromWKB(s.outline) END AS g FROM sites s JOIN areas a ON s.site_id = a.area_id".to_owned(),
        format!("SELECT site_id, g FROM (SELECT site_id, weight, CASE WHEN weight > 0 THEN {centroid} ELSE {OUTLINE} END AS g FROM sites) q WHERE weight < 5 ORDER BY site_id"),
    ] {
        for fusion in [Fusion::Enabled, Fusion::Disabled] {
            staged_on(&sql, fusion);
        }
    }
}

/// A decoded column a geometry CASE arm or an ST_SetSRID operand reads is
/// consumed by the operations reading the CASE's or the label's rows, through
/// projected fields and nesting, not by the CASE or label: its decode admits a MultiPoint or MultiLineString row exactly where
/// a direct read by those operations would, and GeometryType still sees it.
#[test]
fn geometry_case_arms_take_the_consumers_of_the_case() {
    let consumers = |sql: &str| {
        let selection = select(sql).unwrap_or_else(|error| panic!("{sql}: {error}"));
        let tables = selection.stage_plan().expect(sql).tables();
        let [table] = &tables[..] else {
            panic!("{sql}: {} tables", tables.len());
        };
        table.consumers("shape")
    };
    for (sql, expected) in [
        (
            format!("SELECT site_id, CASE WHEN weight > 0 THEN ST_Centroid({SHAPE}) ELSE {SHAPE} END AS g FROM sites"),
            "spatial:centroid|spatial:publish",
        ),
        (
            format!("SELECT site_id, ST_X(CASE WHEN weight > 0 THEN {SHAPE} END) AS x FROM sites"),
            "spatial:x",
        ),
        (
            format!("SELECT site_id, GeometryType(CASE WHEN weight > 0 THEN CASE WHEN weight > 1 THEN {SHAPE} END ELSE {LOC} END) AS t FROM sites"),
            "spatial:geometry_type",
        ),
        (
            format!("SELECT site_id, g FROM (SELECT site_id, CASE WHEN weight > 0 THEN {SHAPE} END AS g FROM sites) q ORDER BY g"),
            "spatial:publish|spatial:order_key",
        ),
        (
            format!("SELECT site_id, ST_SetSRID({SHAPE}, 4326) AS g FROM sites"),
            "spatial:publish",
        ),
        (
            format!("SELECT site_id, ST_X(ST_SetSRID(ST_SetSRID({SHAPE}, 4326), 3857)) AS x FROM sites"),
            "spatial:x",
        ),
        (
            format!("SELECT site_id, ST_SetSRID(CASE WHEN weight > 0 THEN ST_SetSRID({SHAPE}, 4326) END, 3857) AS g FROM sites ORDER BY g"),
            "spatial:publish|spatial:order_key",
        ),
    ] {
        assert_eq!(consumers(&sql).as_deref(), Some(expected), "{sql}");
    }
}

/// COALESCE over geometry values is the searched CASE `CASE WHEN a IS NOT
/// NULL THEN a ELSE b END`: it plans as that CASE does.
#[test]
fn geometry_coalesce_plans_as_its_searched_case() {
    let centroid = format!("ST_Centroid({SHAPE})");
    let envelope = format!("ST_Envelope({SHAPE})");
    for sql in [
        format!("SELECT site_id, ST_NPoints(COALESCE({centroid}, {envelope})) AS n FROM sites"),
        format!("SELECT site_id, COALESCE({LOC}, {OUTLINE}, {centroid}) AS g FROM sites"),
    ] {
        for fusion in [Fusion::Enabled, Fusion::Disabled] {
            staged_on(&sql, fusion);
        }
    }
}

/// PostgreSQL rejects these (the `geometry-case-beside-integer` fixture case
/// records its error): invalid meaning, refused by the frontend with no
/// refusal class.
#[test]
fn geometry_beside_another_type_is_invalid() {
    let centroid = format!("ST_Centroid({SHAPE})");
    for sql in [
        format!("SELECT CASE WHEN weight > 0 THEN {centroid} ELSE 1 END AS g FROM sites"),
        format!("SELECT CASE WHEN weight > 0 THEN {centroid} ELSE weight END AS g FROM sites"),
        format!("SELECT CASE WHEN weight > 0 THEN 1 ELSE {centroid} END AS g FROM sites"),
    ] {
        let error = plan_error(&sql);
        assert_eq!(
            (error.layer(), error.refusal_class(), error.sql_code()),
            (RejectionLayer::Frontend, None, Some(SqlCode::TypeMismatch)),
            "{sql}: {error}"
        );
    }
}

#[test]
fn zero_or_one_pair_join_fields_are_not_broadcast_constants() {
    for (fixture_name, table, columns, prefix, operation) in [
        (
            "geometry-functions",
            "legs",
            vec![
                SqlColumnSchema::new("id", ValueType::int64(false)),
                SqlColumnSchema::new("a", ValueType::binary(true)),
                SqlColumnSchema::new("w", ValueType::float64(true)),
            ],
            "pair-buffer-",
            "spatial:buffer",
        ),
        (
            "geometry-text",
            "points",
            vec![
                SqlColumnSchema::new("id", ValueType::int64(true)),
                SqlColumnSchema::new("d", ValueType::int32(true)),
                SqlColumnSchema::new("geom", ValueType::binary(true)),
            ],
            "pair-text-",
            "spatial:as_text",
        ),
    ] {
        let fixture = std::path::Path::new(cugeo_geometry_cases::MANIFEST_DIR)
            .join("../execution/tests/fixtures")
            .join(fixture_name);
        let manifest: serde_json::Value =
            serde_json::from_slice(&std::fs::read(fixture.join("manifest.json")).unwrap()).unwrap();
        let types = cugeo_geometry_sql::SqlSourceProfile {
            text: cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "text"),
            geometry: cugeo_geometry_sql::SqlTypeKey::new("public", "geometry"),
        }
        .columns(&columns);
        let mut catalog = SqlCatalog::default();
        catalog
            .register_relations([SqlRelationSchema::new(
                "public",
                table,
                table,
                format!("{table}-rows"),
                columns,
                types,
            )])
            .unwrap();
        let cases: Vec<_> = manifest["cases"]
            .as_array()
            .unwrap()
            .iter()
            .chain(manifest["refusals"].as_array().into_iter().flatten())
            .filter(|case| case["name"].as_str().unwrap().starts_with(prefix))
            .collect();
        assert!(!cases.is_empty(), "missing {fixture_name} pair-join cases");
        for case in cases {
            let expected_refusal = case["refusal"].is_object()
                || manifest["refusals"]
                    .as_array()
                    .is_some_and(|cases| cases.contains(case));
            let name = case["name"].as_str().unwrap();
            let sql = std::fs::read_to_string(fixture.join(format!("{name}.sql"))).unwrap();
            for fusion in [Fusion::Enabled, Fusion::Disabled] {
                let mut config = FileQueryConfig::new(catalog.clone());
                config.select = SelectOptions::stage_route(fusion);
                match plan_file_query(
                    &sql,
                    &config,
                    &AnySource,
                    CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] },
                ) {
                    Ok(planned) => {
                        cugeo_geometry_cases::assert_native_admits(&sql, &planned);
                        assert!(!expected_refusal, "{name}: expected Select refusal");
                    }
                    Err(error) => {
                        let refusal = cugeo_geometry_cases::select_refusal(&sql, &error);
                        assert!(expected_refusal, "{name}: {error}");
                        assert_eq!(refusal.subject, operation, "{name}: {error}");
                        assert_eq!(
                            (error.layer(), error.refusal_class()),
                            (
                                RejectionLayer::Planner,
                                Some(RefusalClass::MissingCapability)
                            )
                        );
                    }
                }
            }
        }
    }
}

/// The ST_Union(geometry) aggregate runs in the generic AGGREGATE over any
/// operand, keyless and grouped, beside other aggregates, in HAVING, under a
/// projection of its result and over join pairs; Rust and native admission
/// agree on each (assert_native_admits).
#[test]
fn union_aggregate_stages_in_the_generic_aggregate() {
    for operand in [SHAPE, LOC, OUTLINE] {
        for sql in [
            format!("SELECT ST_Union({operand}) AS u FROM sites"),
            format!("SELECT FLOOR(weight) AS w, ST_Union({operand}) FROM sites GROUP BY w"),
            format!(
                "SELECT ST_GeometryType({SHAPE}) AS t, COUNT(*), ST_Area(ST_Union({operand})) \
                 FROM sites GROUP BY t"
            ),
            format!(
                "SELECT EXTRACT(HOUR FROM seen) AS h FROM sites GROUP BY h \
                 HAVING ST_IsEmpty(ST_Union({operand}))"
            ),
            format!(
                "SELECT a.label, ST_NPoints(ST_Union({operand})) AS n FROM sites s \
                 JOIN areas a ON s.site_id = a.area_id GROUP BY a.label ORDER BY n DESC LIMIT 3"
            ),
        ] {
            staged(&sql);
        }
        refused(
            &format!("SELECT ST_Union({operand}) FILTER (WHERE weight > 1) FROM sites"),
            "AGGREGATE",
            "ST_Union",
        );
    }
}

#[test]
fn polygon_extraction_composes_with_filters_cases_and_breakers() {
    let g = "ST_CollectionExtract(ST_GeomFromWKB(s.shape), 3)";
    for sql in [
        format!("SELECT s.site_id, {g} FROM sites s"),
        format!("SELECT s.site_id, ST_UnaryUnion({g}), ST_Area(ST_UnaryUnion({g})) FROM sites s"),
        format!("SELECT s.site_id, CASE WHEN ST_GeometryType(ST_GeomFromWKB(s.shape)) = 'ST_GeometryCollection' THEN ST_UnaryUnion({g}) ELSE ST_GeomFromWKB(s.shape) END FROM sites s"),
        format!("SELECT s.site_id, ST_CollectionExtract({g}, 3) FROM sites s WHERE NOT ST_IsEmpty({g})"),
        format!("SELECT s.site_id, CASE WHEN GeometryType(ST_GeomFromWKB(s.shape)) = 'GEOMETRYCOLLECTION' THEN {g} ELSE ST_GeomFromWKB(s.shape) END FROM sites s"),
        format!("WITH x AS (SELECT s.site_id, {g} AS g FROM sites s ORDER BY s.site_id DESC LIMIT 3) SELECT ST_CollectionExtract(g, 3) FROM x"),
        "SELECT ST_CollectionExtract(ST_GeomFromWKB(s.shape), NULL::int4) FROM sites s".into(),
    ] {
        for fusion in [Fusion::default(), Fusion::Disabled] {
            planned_hints(&sql, fusion, declared()).unwrap_or_else(|error| panic!("{sql}: {error}"));
        }
    }
}

/// ST_Equals plans per row, and native admission agrees, over source
/// columns of every declaration, computed operands (a buffer, an
/// intersection clip), a constant in either position, join pairs and a join
/// condition, in a projection, filter, group key and CASE arm, fused and
/// generic; two constant operands are refused.
#[test]
fn equals_plans_over_every_operand_shape() {
    let clip =
        format!("ST_Intersection({OUTLINE}, ST_GeomFromText('POLYGON((0 0,4 0,4 4,0 4,0 0))'))");
    let computed = format!("ST_Buffer({SHAPE}, 0.5)");
    let pairs = [
        (LOC.to_owned(), OUTLINE.to_owned()),
        (SHAPE.to_owned(), OUTLINE.to_owned()),
        (SHAPE.to_owned(), SHAPE.to_owned()),
        (clip.clone(), SHAPE.to_owned()),
        (OUTLINE.to_owned(), computed),
        (
            SHAPE.to_owned(),
            "ST_GeomFromText('POLYGON((0 0,4 0,4 4,0 4,0 0))')".to_owned(),
        ),
        ("ST_GeomFromText('POINT(1 2)')".to_owned(), LOC.to_owned()),
    ];
    for (a, b) in pairs {
        let equals = format!("ST_Equals({a}, {b})");
        for sql in [
            format!("SELECT site_id, {equals} AS e FROM sites"),
            format!("SELECT site_id FROM sites WHERE NOT {equals}"),
            format!("SELECT {equals} AS e, COUNT(*) FROM sites GROUP BY 1"),
            format!("SELECT site_id, CASE WHEN site_id > 2 THEN {equals} END FROM sites"),
        ] {
            for fusion in [Fusion::Enabled, Fusion::Disabled] {
                staged_on(&sql, fusion);
            }
        }
    }
    for sql in [
        "SELECT a.area_id, s.site_id, ST_Equals(ST_GeomFromWKB(a.bounds), ST_GeomFromWKB(s.outline)) \
         FROM areas a JOIN sites s ON a.area_id = s.site_id",
        "SELECT a.area_id, s.site_id, ST_Equals(ST_Intersection(ST_GeomFromWKB(a.bounds), \
         ST_GeomFromWKB(s.outline)), ST_GeomFromWKB(s.shape)) FROM areas a CROSS JOIN sites s \
         WHERE ST_Intersects(ST_GeomFromWKB(a.bounds), ST_GeomFromWKB(s.outline))",
        "SELECT a.area_id, s.site_id FROM areas a JOIN sites s \
         ON ST_Equals(ST_GeomFromWKB(a.bounds), ST_GeomFromWKB(s.outline))",
    ] {
        for fusion in [Fusion::Enabled, Fusion::Disabled] {
            staged_on(sql, fusion);
        }
    }
    refused(
        "SELECT site_id, ST_Equals(ST_GeomFromText('POINT(1 2)'), ST_GeomFromText('POINT(1 2)')) FROM sites",
        "spatial:equals",
        "needs a per-row operand",
    );
}

/// A planned `spatial:equals` whose per-row operand is rewritten to read the
/// call's constant operand (two constant operands, which Select refuses
/// itself) is refused by native admission.
#[test]
fn equals_native_admission_refuses_two_constant_operands() {
    use cugeo_geometry_execution::data::c_abi::*;
    let planned = planned(&format!(
        "SELECT site_id, ST_Equals({OUTLINE}, ST_GeomFromText('POINT(1 2)')) FROM sites"
    ))
    .unwrap();
    let owned = planned.descriptor();
    let equals = owned
        .operation_name_bytes()
        .iter()
        .position(|name| *name == b"spatial:equals")
        .unwrap();
    let mut references = owned.references().to_vec();
    let first = owned.operations()[equals].reference_offset as usize;
    assert_eq!(references[first].kind, CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE);
    references[first].id = references[first + 1].id;
    // The input records follow the capability header, in operand order.
    let mut semantics = owned.semantics().to_vec();
    let inputs = owned.operations()[equals].semantic_offset as usize + 1;
    semantics[inputs] = semantics[inputs + 1];
    semantics[inputs].arguments[0] = 0;
    let mut descriptor = owned.descriptor();
    descriptor.references = references.as_ptr();
    descriptor.semantics = semantics.as_ptr();
    let refusal = cugeo_geometry_cases::native_admission(&descriptor, &[], &[]).unwrap_err();
    assert_eq!(
        refusal.status, CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE,
        "{}",
        refusal.message
    );
    assert!(
        refusal
            .message
            .contains("a spatial call needs one per-row and one constant operand"),
        "{}",
        refusal.message
    );
}

#[test]
fn boundary_projects_and_composes_with_selected_geometry() {
    for input in [
        "ST_GeomFromWKB(s.loc)",
        "ST_GeomFromWKB(s.outline)",
        "ST_GeomFromWKB(s.shape)",
    ] {
        for sql in [
            format!("SELECT s.site_id, ST_Boundary({input}) AS g FROM sites s"),
            format!("SELECT s.site_id, ST_AsEWKB(ST_Boundary({input})) FROM sites s WHERE s.site_id > 0 ORDER BY s.site_id DESC LIMIT 3"),
            format!("SELECT CASE WHEN s.site_id > 0 THEN ST_Boundary({input}) ELSE NULL::geometry END FROM sites s"),
            format!("SELECT ST_Boundary({input}) FROM sites s LIMIT 0"),
        ] {
            planned(&sql).unwrap_or_else(|error| panic!("{sql}: {error}"));
        }
    }
    planned("SELECT ST_Boundary(path) FROM areas").unwrap();
}
