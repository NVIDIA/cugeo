// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_geometry_execution::{
    data::{
        c_abi::{
            CugeoGeometryCudfDigest256, CUGEO_GEOMETRY_CUDF_FAMILY_POINT,
            CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON,
        },
        InputId,
    },
    failure::RefusalClass,
    file_query::{
        plan_file_query, FileQueryConfig, FileQueryError, FileQueryStage, PlannedFileQuery,
        RejectionLayer,
    },
    grouped_request::{GroupedInputRole, GroupedSourceCatalog},
    planning::physical::select::{
        FamilyRequirement::{self, Any, Point, Region},
        Fusion, GeometryHints, ObservedCoverage, ObservedFamilies, ObservedFamily, SelectOptions,
        StageImplementation as I, StagePlan,
    },
};
use cugeo_geometry_plan::{Family, ValueType};
use cugeo_geometry_sql::{
    compile, CompileOutcome, SqlCatalog, SqlColumnSchema, SqlLimits, SqlRelationSchema,
};
use std::collections::BTreeMap;

struct AnySource;

impl GroupedSourceCatalog for AnySource {
    type Source = ();

    fn resolve(&self, _relation: &InputId) -> Option<()> {
        Some(())
    }
}

fn catalog() -> SqlCatalog {
    catalog_typed(ValueType::geometry([Family::GeometryCollection], true))
}

/// The catalog, with `typed_shapes.shape` of type `shape`.
fn catalog_typed(shape: ValueType) -> SqlCatalog {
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
                "rides",
                vec![
                    SqlColumnSchema::new("ride_id", ValueType::int64(false)),
                    SqlColumnSchema::new("origin", ValueType::binary(true)),
                    SqlColumnSchema::new("dest", ValueType::binary(true)),
                    SqlColumnSchema::new("footprint", ValueType::binary(true)),
                ],
            ),
            // Two geometry columns whose names differ only in case.
            source(
                "parcels",
                vec![
                    SqlColumnSchema::new("parcel_id", ValueType::int64(false)),
                    SqlColumnSchema::new("Shape", ValueType::binary(true)),
                    SqlColumnSchema::new("shape", ValueType::binary(true)),
                ],
            ),
            source(
                "stations",
                vec![
                    SqlColumnSchema::new("station_id", ValueType::int64(false)),
                    SqlColumnSchema::new("location", ValueType::binary(true)),
                ],
            ),
            // A typed geometry column.
            source(
                "typed_shapes",
                vec![
                    SqlColumnSchema::new("shape_id", ValueType::int64(false)),
                    SqlColumnSchema::new("shape", shape),
                ],
            ),
        ])
        .unwrap();
    catalog
}

/// GeoParquet-declared families of every geometry column.
fn declared() -> GeometryHints {
    [
        ("rides", "origin", CUGEO_GEOMETRY_CUDF_FAMILY_POINT),
        ("rides", "dest", CUGEO_GEOMETRY_CUDF_FAMILY_POINT),
        ("rides", "footprint", CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON),
        ("stations", "location", CUGEO_GEOMETRY_CUDF_FAMILY_POINT),
    ]
    .into_iter()
    .map(|(input, column, mask)| ((input.to_owned(), column.to_owned()), mask))
    .collect()
}

fn planned(sql: &str, hints: &GeometryHints) -> Result<PlannedFileQuery<()>, String> {
    planned_with(sql, hints, SelectOptions::default())
}

fn planned_with(
    sql: &str,
    hints: &GeometryHints,
    select: SelectOptions,
) -> Result<PlannedFileQuery<()>, String> {
    planned_observing(sql, hints, &ObservedFamilies::new(), select)
}

fn planned_observing(
    sql: &str,
    hints: &GeometryHints,
    observed: &ObservedFamilies,
    select: SelectOptions,
) -> Result<PlannedFileQuery<()>, String> {
    plan(sql, hints, observed, select).map_err(|error| error.to_string())
}

fn plan(
    sql: &str,
    hints: &GeometryHints,
    observed: &ObservedFamilies,
    select: SelectOptions,
) -> Result<PlannedFileQuery<()>, FileQueryError> {
    let mut config = FileQueryConfig::new(catalog());
    config.geometry_hints = hints.clone();
    config.observed_families = observed.clone();
    config.select = select;
    plan_file_query(
        sql,
        &config,
        &AnySource,
        CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] },
    )
    .inspect(|planned| cugeo_geometry_cases::assert_native_admits(sql, planned))
}

fn stage_plan(planned: &PlannedFileQuery<()>) -> &StagePlan {
    planned
        .selection()
        .stage_plan()
        .unwrap_or_else(|| panic!("not a stage plan: {}", planned.selection().explain_json()))
}

fn families(entries: &[(&str, FamilyRequirement)]) -> BTreeMap<String, FamilyRequirement> {
    entries
        .iter()
        .map(|(column, family)| ((*column).to_owned(), *family))
        .collect()
}

/// The implementations of the plan's stages, in stage order.
fn implementations(plan: &StagePlan) -> Vec<I> {
    plan.stages
        .iter()
        .map(|stage| stage.implementation)
        .collect()
}

/// (column families, streamed, partitionable) of the loaded projection of
/// `input`.
fn decode(plan: &StagePlan, input: &str) -> (BTreeMap<String, FamilyRequirement>, bool, bool) {
    let decode = plan.input(input).unwrap();
    (decode.families, decode.streamed, plan.partitionable(input))
}

/// The bound decode role of every geometry column of `input` and whether it
/// streams.
fn roles(planned: &PlannedFileQuery<()>, input: &str) -> (Vec<(String, GroupedInputRole)>, bool) {
    let table = planned
        .input_roles()
        .into_iter()
        .find(|table| table.input == input)
        .unwrap();
    (table.roles, table.streamed)
}

fn role(column: &str, role: GroupedInputRole) -> (String, GroupedInputRole) {
    (column.to_owned(), role)
}

const POLYGON: &str = "ST_GeomFromText('POLYGON ((0 0, 10 0, 10 10, 0 10, 0 0))')";

/// The table's two Points feed a point-pair metric and its Polygon is the
/// region side of a point-in-region join against stations: one Read decodes
/// both Points as Points and the Polygon as a region. The table is resident
/// (its Polygon is a region side), and stations, whose one column is a
/// per-row Point operand, streams. Declared or not, the plan is the same.
pub const METRIC_AND_REGION: &str = "\
WITH r AS (
  SELECT ride_id,
         ST_Distance(ST_GeomFromWKB(origin), ST_GeomFromWKB(dest)) AS len,
         footprint
  FROM rides)
SELECT r.ride_id, MAX(r.len) AS len, COUNT(*) AS stations_inside
FROM stations s JOIN r
  ON ST_Within(ST_GeomFromWKB(s.location), ST_GeomFromWKB(r.footprint))
GROUP BY r.ride_id
ORDER BY r.ride_id";

#[test]
fn a_point_pair_metric_and_a_region_side_of_one_table_decode_per_column() {
    for hints in [GeometryHints::new(), declared()] {
        let planned = planned(METRIC_AND_REGION, &hints).unwrap();
        let plan = stage_plan(&planned);
        assert_eq!(
            planned.selection().summary(),
            "stage:READ,READ,PROJECT,SPATIAL_JOIN,AGGREGATE,PROJECT,SORT,RESULT",
            "{hints:?}"
        );
        let join = plan
            .stages
            .iter()
            .find(|stage| stage.implementation == I::SpatialJoin)
            .unwrap();
        assert_eq!(join.parameters["point"], "stations");
        assert_eq!(join.parameters["region"], "rides");
        assert_eq!(join.parameters["region_side"], "project>read");
        assert_eq!(
            decode(plan, "rides"),
            (
                families(&[("origin", Point), ("dest", Point), ("footprint", Region)]),
                false,
                false
            ),
            "{hints:?}"
        );
        assert_eq!(
            decode(plan, "stations"),
            (families(&[("location", Point)]), true, false),
            "{hints:?}"
        );
        assert_eq!(
            roles(&planned, "rides"),
            (
                vec![
                    role("origin", GroupedInputRole::Points),
                    role("dest", GroupedInputRole::Points),
                    role("footprint", GroupedInputRole::Regions),
                ],
                false
            )
        );
        assert_eq!(
            roles(&planned, "stations"),
            (vec![role("location", GroupedInputRole::Points)], true)
        );
        let explain: serde_json::Value =
            serde_json::from_str(&planned.selection().explain_json()).unwrap();
        assert_eq!(
            explain["inputs"][0]["families"],
            serde_json::json!({"origin": "point", "dest": "point", "footprint": "region"})
        );
    }
}

/// The Polygon of the same table as a constant (a scalar subquery): the
/// metric's Points are Points and the constant's Polygon is decoded with the
/// family-discovering decode. The input is read twice; the constant side's
/// `f.ride_id = 1` is pushed into its scan, which narrows that Read, so the
/// metric's Read streams beside it.
#[test]
fn a_constant_polygon_of_the_same_table_keeps_the_points_point() {
    let sql =
        "SELECT r.ride_id, ST_Distance(ST_GeomFromWKB(r.origin), ST_GeomFromWKB(r.dest)) AS len \
         FROM rides r \
         WHERE ST_Within(ST_GeomFromWKB(r.origin), \
               (SELECT ST_GeomFromWKB(f.footprint) FROM rides f WHERE f.ride_id = 1 LIMIT 1)) \
         ORDER BY len DESC, r.ride_id ASC LIMIT 5";
    for hints in [GeometryHints::new(), declared()] {
        let planned = planned(sql, &hints).unwrap();
        let plan = stage_plan(&planned);
        assert!(plan
            .stages
            .iter()
            .any(|stage| stage.implementation == I::Project));
        let reads: Vec<_> = plan
            .reads("rides")
            .map(|read| (read.families.clone(), read.streamed))
            .collect();
        assert_eq!(
            reads,
            [
                (families(&[("origin", Point), ("dest", Point)]), true),
                (families(&[("footprint", Any)]), false)
            ]
        );
        let mut tables: Vec<_> = planned
            .input_roles()
            .into_iter()
            .filter(|table| table.input == "rides")
            .map(|table| (table.roles, table.streamed))
            .collect();
        tables.sort_by_key(|table| !table.1);
        assert_eq!(
            tables,
            [
                (
                    vec![
                        role("origin", GroupedInputRole::Points),
                        role("dest", GroupedInputRole::Points),
                    ],
                    true
                ),
                (vec![role("footprint", GroupedInputRole::Any)], false),
            ]
        );
    }
}

/// The Points stream where the rule allows: the metric over the two Points
/// against a literal region decodes no Polygon, so the table streams.
#[test]
fn the_point_columns_stream_when_no_column_is_resident() {
    let sql = format!(
        "SELECT r.ride_id, ST_Distance(ST_GeomFromWKB(r.origin), ST_GeomFromWKB(r.dest)) AS len \
         FROM rides r WHERE ST_Within(ST_GeomFromWKB(r.origin), {POLYGON}) \
         ORDER BY len DESC, r.ride_id LIMIT 5"
    );
    let planned = planned(&sql, &declared()).unwrap();
    assert_eq!(
        decode(stage_plan(&planned), "rides"),
        (families(&[("origin", Point), ("dest", Point)]), true, false)
    );
    assert!(roles(&planned, "rides").1);
}

/// One Read whose Points are per-row Point operands and whose declared
/// Polygon is filtered by a literal region: every column keeps its own
/// family and the table streams, as every column is a per-row operand.
/// Undeclared, nothing says the filtered column is a region, so it stays a
/// Point decode.
#[test]
fn declared_point_and_polygon_columns_of_one_read_plan() {
    let sql = format!(
        "SELECT ride_id, ST_Distance(ST_GeomFromWKB(origin), ST_GeomFromWKB(dest)) AS len \
         FROM rides \
         WHERE ST_Intersects(ST_GeomFromWKB(footprint), {POLYGON}) \
           AND ST_Within(ST_GeomFromWKB(origin), {POLYGON}) \
         ORDER BY len DESC, ride_id LIMIT 5"
    );
    let planned_declared = planned(&sql, &declared()).unwrap();
    assert_eq!(
        implementations(stage_plan(&planned_declared)),
        [I::Read, I::Filter, I::Project, I::TopK, I::Result]
    );
    assert_eq!(
        decode(stage_plan(&planned_declared), "rides"),
        (
            families(&[("origin", Point), ("dest", Point), ("footprint", Region)]),
            true,
            false
        )
    );
    let undeclared = planned(&sql, &GeometryHints::new()).unwrap();
    assert_eq!(
        decode(stage_plan(&undeclared), "rides"),
        (
            families(&[("origin", Point), ("dest", Point), ("footprint", Point)]),
            true,
            false
        )
    );
}

/// A topology predicate of a per-row column against a constant plans when the
/// column's declaration holds a family the stage executes beside a
/// GeometryCollection: the column decodes with the family-discovering
/// decode, declared or observed. A declaration of GeometryCollections alone
/// holds no such family and refuses.
#[test]
fn a_declared_collection_column_plans_a_constant_topology_filter() {
    use cugeo_geometry_execution::data::c_abi::{
        CUGEO_GEOMETRY_CUDF_FAMILY_GEOMETRYCOLLECTION, CUGEO_GEOMETRY_CUDF_FAMILY_LINESTRING,
    };
    let mixed = CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON | CUGEO_GEOMETRY_CUDF_FAMILY_GEOMETRYCOLLECTION;
    let observed_mixed: ObservedFamilies = [(
        ("rides".to_owned(), "footprint".to_owned()),
        ObservedFamily {
            axes_mask: 0,
            mask: mixed,
            coverage: ObservedCoverage::Partial,
            refuted: true,
        },
    )]
    .into_iter()
    .collect();
    let hints = |mask: u32| -> GeometryHints {
        [(("rides".to_owned(), "footprint".to_owned()), mask)]
            .into_iter()
            .collect()
    };
    for predicate in [
        "ST_Intersects",
        "ST_Contains",
        "ST_Within",
        "ST_Covers",
        "ST_CoveredBy",
        "ST_Touches",
    ] {
        for (column, constant) in [
            (
                format!("ST_GeomFromWKB(footprint), {POLYGON}"),
                "constant second",
            ),
            (
                format!("{POLYGON}, ST_GeomFromWKB(footprint)"),
                "constant first",
            ),
        ] {
            let sql =
                format!("SELECT ride_id FROM rides WHERE {predicate}({column}) ORDER BY ride_id");
            for select in [
                SelectOptions::stage_route(Fusion::Enabled),
                SelectOptions::stage_route(Fusion::Disabled),
            ] {
                for mask in [
                    mixed,
                    mixed | CUGEO_GEOMETRY_CUDF_FAMILY_LINESTRING,
                    CUGEO_GEOMETRY_CUDF_FAMILY_LINESTRING
                        | CUGEO_GEOMETRY_CUDF_FAMILY_GEOMETRYCOLLECTION,
                ] {
                    let planned = planned_with(&sql, &hints(mask), select)
                        .unwrap_or_else(|error| panic!("{mask:#x} {constant}: {sql}: {error}"));
                    assert_eq!(
                        decode(stage_plan(&planned), "rides").0,
                        families(&[("footprint", Any)]),
                        "{mask:#x} {constant}: {sql}"
                    );
                }
                let planned =
                    planned_observing(&sql, &GeometryHints::new(), &observed_mixed, select)
                        .unwrap_or_else(|error| panic!("observed {constant}: {sql}: {error}"));
                assert_eq!(
                    decode(stage_plan(&planned), "rides").0,
                    families(&[("footprint", Any)]),
                    "observed {constant}: {sql}"
                );
            }
        }
        let sql = format!(
            "SELECT ride_id FROM rides WHERE {predicate}(ST_GeomFromWKB(footprint), {POLYGON})"
        );
        let Err(error) = plan(
            &sql,
            &hints(CUGEO_GEOMETRY_CUDF_FAMILY_GEOMETRYCOLLECTION),
            &ObservedFamilies::new(),
            SelectOptions::default(),
        ) else {
            panic!("{predicate}: a GeometryCollection-only declaration plans");
        };
        assert_eq!(
            (error.stage(), error.layer(), error.refusal_class()),
            (
                FileQueryStage::PhysicalLowering,
                RejectionLayer::Planner,
                Some(RefusalClass::MissingCapability)
            ),
            "{predicate}"
        );
    }
}

/// A table that is the region side of a join and whose Point column is
/// filtered per row against a literal: the Point column is a Point, the
/// region column a region, and the other table's Points stream.
#[test]
fn a_region_side_with_a_filtered_point_column_lets_the_other_side_stream() {
    let sql = format!(
        "SELECT r.ride_id, COUNT(*) AS n \
         FROM stations s JOIN rides r \
           ON ST_Within(ST_GeomFromWKB(s.location), ST_GeomFromWKB(r.footprint)) \
         WHERE ST_Within(ST_GeomFromWKB(r.origin), {POLYGON}) \
         GROUP BY r.ride_id ORDER BY r.ride_id"
    );
    for hints in [GeometryHints::new(), declared()] {
        let planned = planned(&sql, &hints).unwrap();
        let plan = stage_plan(&planned);
        assert_eq!(
            decode(plan, "rides"),
            (
                families(&[("origin", Point), ("footprint", Region)]),
                false,
                false
            ),
            "{hints:?}"
        );
        assert_eq!(
            decode(plan, "stations"),
            (families(&[("location", Point)]), true, false),
            "{hints:?}"
        );
    }
}

/// A region side whose every decoded column is a region stays
/// partitionable; one more Point column of the same table makes it
/// resident-only.
#[test]
fn only_an_all_region_input_is_partitionable() {
    let only_region = "SELECT r.ride_id, COUNT(*) AS n \
         FROM stations s JOIN rides r \
           ON ST_Within(ST_GeomFromWKB(s.location), ST_GeomFromWKB(r.footprint)) \
         GROUP BY r.ride_id ORDER BY r.ride_id";
    let planned_region = planned(only_region, &declared()).unwrap();
    assert_eq!(
        decode(stage_plan(&planned_region), "rides"),
        (families(&[("footprint", Region)]), false, true)
    );
    let planned_mixed = planned(METRIC_AND_REGION, &declared()).unwrap();
    assert!(!stage_plan(&planned_mixed).partitionable("rides"));
}

/// Two Reads of one source column pair rows of one family, so a topology
/// predicate over them never makes one a Point side and the other a region
/// side: undeclared, the SPATIAL_JOIN observes both (family-discovering
/// decodes, resident). One source column used both as a Point (a KNN query
/// operand) and as a region operand (its target) is refused, naming the
/// column; declared a region, it joins itself as two region sides.
#[test]
fn one_column_used_as_point_and_region_is_refused_naming_it() {
    let sql = "SELECT q.ride_id, COUNT(*) AS n \
         FROM rides p JOIN rides q \
           ON ST_Within(ST_GeomFromWKB(p.footprint), ST_GeomFromWKB(q.footprint)) \
         GROUP BY q.ride_id";
    let observed = planned(sql, &GeometryHints::new()).unwrap();
    assert!(
        stage_plan(&observed).stages.iter().any(|stage| {
            stage.implementation == I::SpatialJoin && stage.parameters["orientation"] == "observed"
        }),
        "{sql}"
    );
    assert_eq!(
        decode(stage_plan(&observed), "rides"),
        (families(&[("footprint", Any)]), false, false)
    );
    let knn = "SELECT p.ride_id, q.ride_id FROM rides p JOIN rides q \
           ON ST_KNN(ST_GeomFromWKB(p.footprint), ST_GeomFromWKB(q.footprint), 2, FALSE)";
    // A KNN join of the column with itself pairs any two families: both
    // decodes use the family-discovering decode.
    let knn_plan = planned(knn, &GeometryHints::new()).unwrap();
    assert!(
        stage_plan(&knn_plan)
            .stages
            .iter()
            .any(|stage| stage.implementation == I::KnnJoin),
        "{knn}"
    );
    assert_eq!(
        decode(stage_plan(&knn_plan), "rides"),
        (families(&[("footprint", Any)]), false, false)
    );
    // Declared a Polygon, the column is a region on both sides: a region x
    // region SPATIAL_JOIN of the two Reads.
    let region = planned(sql, &declared()).unwrap();
    assert!(
        stage_plan(&region).stages.iter().any(|stage| {
            stage.implementation == I::SpatialJoin
                && stage.parameters["orientation"] == "region_region"
        }),
        "{sql}"
    );
    // Different columns of the two Reads plan, each with its own family.
    let distinct = "SELECT q.ride_id, COUNT(*) AS n \
         FROM rides p JOIN rides q \
           ON ST_Within(ST_GeomFromWKB(p.origin), ST_GeomFromWKB(q.footprint)) \
         GROUP BY q.ride_id ORDER BY q.ride_id";
    let planned = planned(distinct, &GeometryHints::new()).unwrap();
    assert_eq!(
        decode(stage_plan(&planned), "rides"),
        (
            families(&[("origin", Point), ("footprint", Region)]),
            false,
            false
        )
    );
}

/// Decoded columns whose raw WKB the result publishes or a MIN takes: only the
/// self-join that publishes or aggregates one Read's `footprint` while the
/// other decodes it keeps that column's WKB beside its geometry; forwarding
/// it unread or testing it for NULL does not.
#[test]
fn a_decoded_column_published_raw_keeps_its_wkb() {
    let raw_wkb = |sql: &str| {
        let CompileOutcome::Compiled(compiled) = compile(sql, &catalog(), &SqlLimits::default())
        else {
            panic!("{sql} did not compile");
        };
        let compiled_requirements = cugeo_geometry_plan::derive_input_requirements(
            &compiled.plan,
            &compiled.declarations,
            &cugeo_geometry_plan::SemanticEnvironment::default(),
        )
        .unwrap();
        let projection = &compiled_requirements[0];
        projection
            .raw_wkb
            .iter()
            .map(|id| {
                let field = projection.fields.iter().find(|field| field.id == *id);
                field.unwrap().name.clone()
            })
            .collect::<Vec<_>>()
    };
    let raw = "SELECT p.ride_id AS origin_ride, p.footprint, q.ride_id \
         FROM rides p JOIN rides q \
           ON ST_Within(ST_GeomFromWKB(p.origin), ST_GeomFromWKB(q.footprint)) \
         ORDER BY p.ride_id, q.ride_id";
    assert_eq!(raw_wkb(raw), ["footprint"]);
    let min_raw = "SELECT MIN(p.footprint) AS first_footprint \
         FROM rides p JOIN rides q \
           ON ST_Within(ST_GeomFromWKB(p.origin), ST_GeomFromWKB(q.footprint))";
    assert_eq!(raw_wkb(min_raw), ["footprint"]);
    let decoded_only = "SELECT q.ride_id, COUNT(*) AS n \
         FROM rides p JOIN rides q \
           ON ST_Within(ST_GeomFromWKB(p.origin), ST_GeomFromWKB(q.footprint)) \
         GROUP BY q.ride_id";
    assert!(raw_wkb(decoded_only).is_empty());
    let raw_never_decoded = "SELECT ride_id, footprint FROM rides WHERE ride_id < 3";
    assert!(raw_wkb(raw_never_decoded).is_empty());
    // Forwarded through an alias nothing reads, or only tested for NULL,
    // the footprint the other Read decodes needs no WKB: the native binder
    // leaves the first unread and binds the second to the decoded geometry.
    let unused_alias = "SELECT x.rid, q.ride_id \
         FROM (SELECT ride_id AS rid, footprint AS fp, origin FROM rides) x \
         JOIN rides q ON ST_Within(ST_GeomFromWKB(x.origin), ST_GeomFromWKB(q.footprint)) \
         ORDER BY x.rid, q.ride_id";
    assert!(raw_wkb(unused_alias).is_empty());
    let null_tested = "SELECT p.ride_id, q.ride_id AS region_ride \
         FROM rides p JOIN rides q \
           ON ST_Within(ST_GeomFromWKB(p.origin), ST_GeomFromWKB(q.footprint)) \
         WHERE p.footprint IS NULL ORDER BY p.ride_id, q.ride_id";
    assert!(raw_wkb(null_tested).is_empty());
    for sql in [unused_alias, null_tested] {
        let planned = planned(sql, &GeometryHints::new()).unwrap();
        assert_eq!(
            decode(stage_plan(&planned), "rides"),
            (
                families(&[("origin", Point), ("footprint", Region)]),
                false,
                false
            ),
            "{sql}"
        );
    }
    for hints in [GeometryHints::new(), declared()] {
        let planned = planned(raw, &hints).unwrap();
        assert_eq!(
            decode(stage_plan(&planned), "rides"),
            (
                families(&[("origin", Point), ("footprint", Region)]),
                false,
                false
            )
        );
    }
}

/// Columns are told apart by field, not by a case-folded name: `Shape` (the
/// region side of the join) and `shape` (a Point read by `ST_X`) keep their
/// own families, undeclared and with exactly-keyed declarations.
/// A decode under a LIMIT admits malformed rows only of a column every read
/// of which, over every Read of its input, is ST_GeomFromWKB
/// (`InputTable::geom_from_wkb_only`; `backends/cudf/contracts/limit.md`,
/// "Decode"): a NULL test, a result column and an aggregate argument each
/// read it otherwise.
#[test]
fn only_a_column_read_only_through_geom_from_wkb_admits_malformed_rows() {
    let admitted = |sql: &str, column: &str| {
        let planned = planned(sql, &GeometryHints::new()).unwrap();
        stage_plan(&planned)
            .tables()
            .iter()
            .any(|table| table.input == "rides" && table.geom_from_wkb_only(column))
    };
    let decoded = "SELECT ride_id FROM rides WHERE ST_X(ST_GeomFromWKB(origin)) > 0 LIMIT 2";
    assert!(admitted(decoded, "origin"));
    let not_null_tested = "SELECT ride_id FROM rides \
         WHERE origin IS NOT NULL AND ST_X(ST_GeomFromWKB(origin)) > 0 LIMIT 2";
    assert!(!admitted(not_null_tested, "origin"));
    let published = "SELECT p.ride_id AS origin_ride, p.footprint, q.ride_id \
         FROM rides p JOIN rides q \
           ON ST_Within(ST_GeomFromWKB(p.origin), ST_GeomFromWKB(q.footprint)) LIMIT 2";
    assert!(!admitted(published, "footprint"));
    assert!(admitted(published, "origin"));
    let counted = "SELECT COUNT(s.origin) AS n \
         FROM (SELECT origin FROM rides WHERE ST_X(ST_GeomFromWKB(origin)) > 0 LIMIT 2) s";
    assert!(!admitted(counted, "origin"));
}

#[test]
fn columns_differing_only_in_case_keep_their_own_families() {
    let sql = "SELECT p.parcel_id, COUNT(*) AS n \
         FROM stations s JOIN parcels p \
           ON ST_Within(ST_GeomFromWKB(s.location), ST_GeomFromWKB(p.\"Shape\")) \
         WHERE ST_X(ST_GeomFromWKB(p.shape)) > 1 \
         GROUP BY p.parcel_id ORDER BY p.parcel_id";
    let exact: GeometryHints = [
        (
            ("parcels".to_owned(), "Shape".to_owned()),
            CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON,
        ),
        (
            ("parcels".to_owned(), "shape".to_owned()),
            CUGEO_GEOMETRY_CUDF_FAMILY_POINT,
        ),
    ]
    .into();
    for hints in [GeometryHints::new(), exact] {
        let planned = planned(sql, &hints).unwrap();
        let plan = stage_plan(&planned);
        assert_eq!(
            decode(plan, "parcels"),
            (
                families(&[("Shape", Region), ("shape", Point)]),
                false,
                false
            ),
            "{hints:?}"
        );
        assert_eq!(
            roles(&planned, "parcels").0,
            [
                role("Shape", GroupedInputRole::Regions),
                role("shape", GroupedInputRole::Points),
            ],
            "{hints:?}"
        );
    }
    // A declaration names one column: `Shape` declared Point wins over the
    // predicate direction, so the stations become the region side, and
    // nothing about `shape` changes.
    let shape_point: GeometryHints = [(
        ("parcels".to_owned(), "Shape".to_owned()),
        CUGEO_GEOMETRY_CUDF_FAMILY_POINT,
    )]
    .into();
    let planned = planned(sql, &shape_point).unwrap();
    let plan = stage_plan(&planned);
    assert_eq!(
        decode(plan, "parcels"),
        (families(&[("Shape", Point), ("shape", Point)]), true, false)
    );
    assert_eq!(
        decode(plan, "stations"),
        (families(&[("location", Region)]), false, true)
    );
}

/// An Intersects against a literal on a Point column of the join's region
/// side may be a region prefilter: undeclared, the column decodes with the
/// family-discovering decode instead of taking its Read's region family
/// (whose decode would refuse its Points); declared, it is a Point.
#[test]
fn an_undeclared_prefilter_column_of_a_join_operand_read_decodes_any() {
    let sql = format!(
        "SELECT r.ride_id, COUNT(*) AS n \
         FROM stations s JOIN rides r \
           ON ST_Within(ST_GeomFromWKB(s.location), ST_GeomFromWKB(r.footprint)) \
         WHERE ST_Intersects(ST_GeomFromWKB(r.origin), {POLYGON}) \
         GROUP BY r.ride_id ORDER BY r.ride_id"
    );
    let undeclared = planned(&sql, &GeometryHints::new()).unwrap();
    assert_eq!(
        decode(stage_plan(&undeclared), "rides"),
        (
            families(&[("footprint", Region), ("origin", Any)]),
            false,
            false
        )
    );
    assert_eq!(
        decode(stage_plan(&undeclared), "stations"),
        (families(&[("location", Point)]), true, false)
    );
    let declared = planned(&sql, &declared()).unwrap();
    assert_eq!(
        decode(stage_plan(&declared), "rides"),
        (
            families(&[("footprint", Region), ("origin", Point)]),
            false,
            false
        )
    );
    // The same Intersects on the join's own region column decides nothing
    // new: that column is the region side.
    let on_region = sql.replace("r.origin", "r.footprint");
    let planned = planned(&on_region, &GeometryHints::new()).unwrap();
    assert_eq!(
        decode(stage_plan(&planned), "rides"),
        (families(&[("footprint", Region)]), false, true)
    );
}

/// A symmetric Intersects whose output is grouped by the stations' key: the
/// keys make the stations the region side and the rides' footprint (a
/// sibling of a Point column read by `ST_X`) the Point side, which undeclared
/// Polygon footprints refuse at decode. The retry, where only declared
/// families decide join sides, leaves the footprint undecided rather than
/// inheriting the Point family of its Read's other column, so the stage
/// observes both sides. Declared, the families decide it on the first try.
#[test]
fn a_join_operand_takes_no_sibling_family_when_only_declarations_decide() {
    let sql = "SELECT s.station_id, COUNT(*) AS n \
         FROM stations s JOIN rides r \
           ON ST_Intersects(ST_GeomFromWKB(r.footprint), ST_GeomFromWKB(s.location)) \
         WHERE ST_X(ST_GeomFromWKB(r.origin)) > 3 \
         GROUP BY s.station_id ORDER BY s.station_id";
    let first = planned(sql, &GeometryHints::new()).unwrap();
    assert_eq!(
        decode(stage_plan(&first), "stations"),
        (families(&[("location", Region)]), false, true)
    );
    let retry = planned_with(
        sql,
        &GeometryHints::new(),
        SelectOptions::default().observing_join_sides(),
    )
    .unwrap();
    let plan = stage_plan(&retry);
    let join = plan
        .stages
        .iter()
        .find(|stage| stage.implementation == I::SpatialJoin)
        .unwrap();
    assert_eq!(join.parameters["orientation"], "observed");
    assert_eq!(
        decode(plan, "rides"),
        (
            families(&[("footprint", Any), ("origin", Point)]),
            false,
            false
        )
    );
    assert_eq!(
        decode(plan, "stations"),
        (families(&[("location", Any)]), false, false)
    );
    let declared = planned(sql, &declared()).unwrap();
    let plan = stage_plan(&declared);
    assert_eq!(
        decode(plan, "rides"),
        (
            families(&[("footprint", Region), ("origin", Point)]),
            false,
            false
        )
    );
    assert_eq!(
        decode(plan, "stations"),
        (families(&[("location", Point)]), true, false)
    );
}

const TOPOLOGY: [&str; 6] = [
    "ST_Intersects",
    "ST_Contains",
    "ST_Within",
    "ST_Covers",
    "ST_CoveredBy",
    "ST_Touches",
];

fn spatial_join(
    plan: &StagePlan,
) -> &cugeo_geometry_execution::planning::physical::select::SelectedStage {
    plan.stages
        .iter()
        .find(|stage| stage.implementation == I::SpatialJoin)
        .unwrap_or_else(|| panic!("no SPATIAL_JOIN: {plan:?}"))
}

/// Two declared Point columns of different tables joined by a topology
/// predicate, in either operand order, INNER or LEFT, counted or paired: a
/// SPATIAL_JOIN whose region-pair cursor indexes the right side's Points
/// and probes them with the left side's, which stream. Neither side is
/// partitionable (only an ST_DWithin grid is). Under every Select option,
/// fused and forced generic, declared-only join sides included.
#[test]
fn declared_point_columns_join_under_every_topology_predicate() {
    for predicate in TOPOLOGY {
        for (first, second) in [("s.location", "r.origin"), ("r.origin", "s.location")] {
            let on = format!("{predicate}(ST_GeomFromWKB({first}), ST_GeomFromWKB({second}))");
            for sql in [
                format!("SELECT s.station_id, r.ride_id FROM stations s JOIN rides r ON {on}"),
                format!(
                    "SELECT s.station_id, COUNT(r.ride_id) AS n FROM stations s \
                     LEFT JOIN rides r ON {on} GROUP BY s.station_id ORDER BY s.station_id"
                ),
            ] {
                for select in [
                    SelectOptions::stage_route(Fusion::Enabled),
                    SelectOptions::stage_route(Fusion::Disabled),
                    SelectOptions::stage_route(Fusion::Enabled).observing_join_sides(),
                    SelectOptions::stage_route(Fusion::Disabled).observing_join_sides(),
                ] {
                    let planned = planned_with(&sql, &declared(), select)
                        .unwrap_or_else(|error| panic!("{sql}: {error}"));
                    let plan = stage_plan(&planned);
                    assert_eq!(
                        spatial_join(plan).parameters["orientation"],
                        "observed",
                        "{sql}"
                    );
                    assert_eq!(
                        decode(plan, "stations"),
                        (families(&[("location", Point)]), true, false),
                        "{sql}"
                    );
                    assert_eq!(
                        decode(plan, "rides"),
                        (families(&[("origin", Point)]), false, false),
                        "{sql}"
                    );
                }
            }
        }
    }
}

/// A declared Point side decides nothing about the other side of an
/// ST_DWithin join before the other side's own facts apply. Declared or
/// observed to hold Points beside Polygons, that side decodes with the
/// family-discovering decode (resident, its Points in the region layout)
/// and the stage pairs the Points with both; undeclared and unobserved, it
/// is assumed the region side (`region`), which a refused decode refutes.
#[test]
fn a_declared_point_side_leaves_a_mixed_dwithin_side_to_its_own_facts() {
    let mixed = CUGEO_GEOMETRY_CUDF_FAMILY_POINT | CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON;
    let sql = "SELECT s.station_id, r.ride_id FROM stations s JOIN rides r \
         ON ST_DWithin(ST_GeomFromWKB(s.location), ST_GeomFromWKB(r.footprint), 0.05) \
         ORDER BY s.station_id, r.ride_id";
    let points: GeometryHints = [(
        ("stations".to_owned(), "location".to_owned()),
        CUGEO_GEOMETRY_CUDF_FAMILY_POINT,
    )]
    .into_iter()
    .collect();
    let mut declared_mixed = points.clone();
    declared_mixed.insert(("rides".to_owned(), "footprint".to_owned()), mixed);
    let observed_mixed: ObservedFamilies = [(
        ("rides".to_owned(), "footprint".to_owned()),
        ObservedFamily {
            axes_mask: 0,
            mask: mixed,
            coverage: ObservedCoverage::Partial,
            refuted: true,
        },
    )]
    .into_iter()
    .collect();
    for select in [
        SelectOptions::stage_route(Fusion::Enabled),
        SelectOptions::stage_route(Fusion::Disabled),
        SelectOptions::stage_route(Fusion::Enabled).observing_join_sides(),
        SelectOptions::stage_route(Fusion::Disabled).observing_join_sides(),
    ] {
        for (observed, label) in [
            (&ObservedFamilies::new(), "declared mixed"),
            (&observed_mixed, "declared mixed, observed mixed"),
        ] {
            let planned = planned_observing(sql, &declared_mixed, observed, select)
                .unwrap_or_else(|error| panic!("{label}: {error}"));
            let plan = stage_plan(&planned);
            assert_eq!(
                spatial_join(plan).parameters["orientation"],
                "observed",
                "{label}"
            );
            assert_eq!(
                decode(plan, "rides"),
                (families(&[("footprint", Any)]), false, false),
                "{label}"
            );
            assert_eq!(
                decode(plan, "stations"),
                (families(&[("location", Point)]), true, false),
                "{label}"
            );
        }
        let planned = planned_observing(sql, &points, &observed_mixed, select).unwrap();
        assert_eq!(
            decode(stage_plan(&planned), "rides"),
            (families(&[("footprint", Any)]), false, false),
            "observed mixed"
        );
    }
    let planned = planned(sql, &points).unwrap();
    assert_eq!(
        decode(stage_plan(&planned), "rides"),
        (families(&[("footprint", Region)]), false, true),
        "undeclared"
    );
}

/// Non-Point typed columns use the region layout unless a GeometryCollection
/// needs WKB storage (SDK `cugeo_geometry_cuda_geometry_decode_wkb_device`, CUGEO_GEOMETRY_CUDA_ANY).
/// Each consumer is admitted with that decode under every Select option.
#[test]
fn typed_columns_decode_in_the_layout_their_families_need() {
    for families in [
        vec![Family::LineString],
        vec![Family::Polygon],
        vec![Family::MultiPoint],
        vec![Family::MultiLineString],
        vec![Family::MultiPolygon],
        vec![Family::GeometryCollection],
        vec![Family::Polygon, Family::GeometryCollection],
    ] {
        let required = if families.contains(&Family::GeometryCollection) {
            Any
        } else {
            Region
        };
        for sql in [
            "SELECT shape FROM typed_shapes",
            "SELECT shape_id, shape FROM typed_shapes ORDER BY shape_id",
            "SELECT ST_Area(shape) FROM typed_shapes",
            "SELECT ST_IsEmpty(shape) FROM typed_shapes",
            "SELECT ST_AsText(shape) FROM typed_shapes",
            "SELECT ST_AsEWKT(shape, 2) FROM typed_shapes",
        ] {
            for select in [
                SelectOptions::stage_route(Fusion::Enabled),
                SelectOptions::stage_route(Fusion::Disabled),
                SelectOptions::stage_route(Fusion::Enabled).observing_join_sides(),
                SelectOptions::stage_route(Fusion::Disabled).observing_join_sides(),
            ] {
                let mut config = FileQueryConfig::new(catalog_typed(ValueType::geometry(
                    families.clone(),
                    true,
                )));
                config.geometry_hints = declared();
                config.select = select;
                let planned = plan_file_query(
                    sql,
                    &config,
                    &AnySource,
                    CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] },
                )
                .unwrap_or_else(|error| panic!("{families:?}: {sql} ({select:?}): {error}"));
                cugeo_geometry_cases::assert_native_admits(sql, &planned);
                assert_eq!(
                    decode(stage_plan(&planned), "typed_shapes").0,
                    self::families(&[("shape", required)]),
                    "{families:?}: {sql} ({select:?})"
                );
            }
        }
    }
}
