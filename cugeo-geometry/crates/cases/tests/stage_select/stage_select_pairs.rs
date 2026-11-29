// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tier-0 explain test for the pair stages of the default vocabulary:
//! point-pair metrics, region self-joins with their keyed self-pairs and
//! measured overlap areas (native admission's strategies), Float64
//! arithmetic overloads and the NULL DWithin radius. Select and native
//! admission claim them by operation and join-condition facts, never by
//! query shape: renamed columns, other LIMITs, directions, filters and a
//! non-SpatialBench catalog take the same implementations and strategies, and
//! each refusal names the stage and the reason. CPU only.

use cugeo_geometry_execution::failure::RefusalClass;
use cugeo_geometry_execution::{
    data::{c_abi::CugeoGeometryCudfDigest256, InputId},
    file_query::{
        plan_file_query, FileQueryConfig, FileQueryError, FileQueryStage, RejectionLayer,
    },
    grouped_request::GroupedSourceCatalog,
    planning::physical::select::{
        FamilyRequirement, Fusion, ObservedCoverage, ObservedFamily, SelectOptions, Selection,
        StageImplementation as I, StageOutputKind,
    },
};
use cugeo_geometry_plan::ValueType;
use cugeo_geometry_sql::{SqlCatalog, SqlColumnSchema, SqlRelationSchema};
use std::path::PathBuf;

const SCHEMA: &str = include_str!("../../../../tools/spatialbench_generalization/schema.json");

struct AnySource;

impl GroupedSourceCatalog for AnySource {
    type Source = ();

    fn resolve(&self, _relation: &InputId) -> Option<()> {
        Some(())
    }
}

fn spatialbench() -> SqlCatalog {
    let relations: Vec<SqlRelationSchema> = serde_json::from_str(SCHEMA).unwrap();
    let mut catalog = SqlCatalog::default();
    catalog.register_relations(relations).unwrap();
    catalog
}

/// A catalog unrelated to SpatialBench: rides with two WKB points, and
/// parcels with an Int32 key, a WKB boundary and a Float64 value.
fn other() -> SqlCatalog {
    let source = |name: &str, columns: Vec<SqlColumnSchema>| {
        let source_types = cugeo_geometry_sql::SqlSourceProfile {
            text: cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "text"),
            geometry: cugeo_geometry_sql::SqlTypeKey::new("public", "geometry"),
        }
        .columns(&columns);
        SqlRelationSchema::new(
            "public",
            name,
            format!("local:{name}"),
            format!("local:{name}:rows"),
            columns,
            source_types,
        )
    };
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([
            source(
                "ride",
                vec![
                    SqlColumnSchema::new("ride_id", ValueType::int64(false)),
                    SqlColumnSchema::new("meter", ValueType::float64(true)),
                    SqlColumnSchema::new("origin", ValueType::binary(true)),
                    SqlColumnSchema::new("destination", ValueType::binary(true)),
                ],
            ),
            source(
                "parcel",
                vec![
                    SqlColumnSchema::new("parcel_no", ValueType::int32(false)),
                    SqlColumnSchema::new("shape", ValueType::binary(true)),
                    SqlColumnSchema::new("assessed", ValueType::float64(true)),
                ],
            ),
        ])
        .unwrap();
    catalog
}

fn select_with(
    sql: &str,
    catalog: SqlCatalog,
    select: SelectOptions,
) -> Result<Selection, FileQueryError> {
    let mut config = FileQueryConfig::new(catalog);
    config.select = select;
    plan_file_query(
        sql,
        &config,
        &AnySource,
        CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] },
    )
    .inspect(|planned| cugeo_geometry_cases::assert_native_admits(sql, planned))
    .map(|planned| planned.selection().clone())
}

fn select(sql: &str) -> Result<Selection, FileQueryError> {
    select_with(sql, spatialbench(), SelectOptions::default())
}

fn implementations(selection: &Selection) -> Vec<I> {
    selection
        .stage_plan()
        .map(|plan| plan.stages.iter().map(|s| s.implementation).collect())
        .unwrap_or_default()
}

/// The parameters of the one stage of `implementation`.
fn parameters(selection: &Selection, implementation: I) -> Vec<(String, String)> {
    let plan = selection
        .stage_plan()
        .unwrap_or_else(|| panic!("not a stage program: {}", selection.explain_json()));
    let [stage] = plan
        .stages
        .iter()
        .filter(|stage| stage.implementation == implementation)
        .collect::<Vec<_>>()[..]
    else {
        panic!(
            "expected one {implementation:?}: {}",
            selection.explain_json()
        )
    };
    stage
        .parameters
        .iter()
        .map(|(k, v)| ((*k).to_owned(), v.clone()))
        .collect()
}

fn parameter(selection: &Selection, implementation: I, key: &str) -> String {
    parameters(selection, implementation)
        .into_iter()
        .find(|(k, _)| k == key)
        .unwrap_or_else(|| panic!("no {key}: {}", selection.explain_json()))
        .1
}

fn case_sql(id: &str) -> String {
    let root = PathBuf::from(cugeo_geometry_cases::MANIFEST_DIR)
        .join("../../tools/spatialbench_generalization/cases");
    for family in std::fs::read_dir(root).unwrap() {
        let dir = family.unwrap().path().join(id);
        if dir.is_dir() {
            return std::fs::read_to_string(dir.join("query.sql")).unwrap();
        }
    }
    panic!("no case {id}")
}

/// Asserts that physical lowering refuses `sql` as a missing capability.
/// The refusal carries no reason code, so `needle` checks the reason its
/// message names.
fn assert_lowering_refusal(error: &FileQueryError) {
    assert_eq!(
        (error.stage(), error.layer(), error.refusal_class()),
        (
            FileQueryStage::PhysicalLowering,
            RejectionLayer::Planner,
            Some(RefusalClass::MissingCapability)
        ),
        "{error}"
    );
}

// ---------------------------------------------------------------- Q7 family

const TRIP_METRIC: &str = "SELECT t_tripkey, \
     ST_Length(ST_MakeLine(ST_GeomFromWKB(t_pickuploc), ST_GeomFromWKB(t_dropoffloc))) AS len \
     FROM trip ORDER BY len DESC, t_tripkey LIMIT 10";

/// The Read of `relation` decodes every geometry column as Points.
fn assert_point_reads(selection: &Selection, relation: &str, sql: &str) {
    let plan = selection.stage_plan().unwrap();
    let reads: Vec<_> = plan.reads(relation).map(|read| read.uniform()).collect();
    assert!(
        !reads.is_empty()
            && reads
                .iter()
                .all(|family| *family == Some(FamilyRequirement::Point)),
        "{sql}: {reads:?}"
    );
}

/// Canonical Q7 runs its metric in a generic Project (ROWS) over Point reads.
#[test]
fn q7_runs_its_metric_in_a_project() {
    let sql = case_sql("q7");
    let selection = select(&sql).unwrap();
    assert_eq!(
        implementations(&selection),
        [I::Read, I::Project, I::Project, I::TopK, I::Result],
        "{}",
        selection.explain_json()
    );
    assert_point_reads(&selection, "trip", &sql);
}

/// Every point-pair metric runs on the generic evaluator, which measures
/// each pair with the SDK metric: in a Project over rows (another LIMIT,
/// either direction, a filter, swapped operands, equal calls), over an
/// equality join's PAIRS (operands of one side or of both), in a Filter and
/// in an aggregate argument, on SpatialBench and on renamed
/// non-SpatialBench columns. No fused stage is selected for it, and the
/// operand columns of `Length(MakeLine)` decode as Points.
#[test]
fn point_pair_metrics_run_on_the_generic_evaluator() {
    let line = |a: &str, b: &str| {
        format!("ST_Length(ST_MakeLine(ST_GeomFromWKB({a}), ST_GeomFromWKB({b})))")
    };
    let cases = [
        (TRIP_METRIC.to_owned(), spatialbench(), "trip"),
        (TRIP_METRIC.replace("LIMIT 10", "LIMIT 3"), spatialbench(), "trip"),
        (TRIP_METRIC.replace("len DESC", "len ASC"), spatialbench(), "trip"),
        (
            TRIP_METRIC.replace("FROM trip", "FROM trip WHERE t_tripkey > 100"),
            spatialbench(),
            "trip",
        ),
        (
            TRIP_METRIC.replace(
                "ST_GeomFromWKB(t_pickuploc), ST_GeomFromWKB(t_dropoffloc)",
                "ST_GeomFromWKB(t_dropoffloc), ST_GeomFromWKB(t_pickuploc)",
            ),
            spatialbench(),
            "trip",
        ),
        (
            "WITH m AS (SELECT ride_id, meter, \
             ST_Length(ST_MakeLine(ST_GeomFromWKB(origin), ST_GeomFromWKB(destination))) / 0.000009 \
             AS direct FROM ride) \
             SELECT ride_id, meter / NULLIF(direct, 0) AS stretch FROM m \
             ORDER BY stretch ASC NULLS FIRST, ride_id LIMIT 5"
                .to_owned(),
            other(),
            "local:ride",
        ),
        (
            format!(
                "SELECT ride_id, {0} AS a, {0} + 1.0 AS b FROM ride",
                line("origin", "destination")
            ),
            other(),
            "local:ride",
        ),
        (
            format!(
                "SELECT v.v_type, AVG({}) AS mean_len, COUNT(*) AS trips \
                 FROM trip t JOIN vehicle v ON t.t_vehiclekey = v.v_vehiclekey \
                 GROUP BY v.v_type ORDER BY mean_len DESC, v.v_type LIMIT 20",
                line("t.t_pickuploc", "t.t_dropoffloc")
            ),
            spatialbench(),
            "trip",
        ),
        (
            format!(
                "SELECT d.d_name, SUM({}) AS total FROM trip t \
                 JOIN driver d ON t.t_driverkey = d.d_driverkey GROUP BY d.d_name",
                line("t.t_dropoffloc", "t.t_pickuploc")
            ),
            spatialbench(),
            "trip",
        ),
        (
            format!(
                "SELECT a.ride_id, {} AS len FROM ride a JOIN ride b ON a.ride_id = b.ride_id",
                line("a.origin", "b.destination")
            ),
            other(),
            "local:ride",
        ),
        (
            format!(
                "SELECT ride_id FROM ride WHERE {} > 0.5",
                line("origin", "destination")
            ),
            other(),
            "local:ride",
        ),
        (
            format!(
                "SELECT MAX({}) AS longest FROM ride",
                line("origin", "destination")
            ),
            other(),
            "local:ride",
        ),
    ];
    for (sql, catalog, points) in cases {
        let selection = select_with(&sql, catalog, SelectOptions::default())
            .unwrap_or_else(|e| panic!("{sql}: {e}"));
        assert!(
            implementations(&selection).iter().all(|i| !i.is_fused()),
            "{sql}: {}",
            selection.explain_json()
        );
        assert_point_reads(&selection, points, &sql);
    }
    // A per-row Distance runs in the generic Project too.
    let distance = TRIP_METRIC.replace(
        "ST_Length(ST_MakeLine(ST_GeomFromWKB(t_pickuploc), ST_GeomFromWKB(t_dropoffloc)))",
        "ST_Distance(ST_GeomFromWKB(t_pickuploc), ST_GeomFromWKB(t_dropoffloc))",
    );
    let selection = select(&distance).unwrap_or_else(|e| panic!("{distance}: {e}"));
    assert!(
        implementations(&selection).contains(&I::Project),
        "{}",
        selection.explain_json()
    );
}

/// Ordinary Point/Point MakeLine values compose through the stage route.
#[test]
fn make_line_values_plan_with_native_admission() {
    for fusion in [Fusion::Enabled, Fusion::Disabled] {
        for sql in [
            "SELECT ride_id, ST_MakeLine(ST_GeomFromWKB(origin), ST_GeomFromWKB(destination)) FROM ride",
            "SELECT ST_AsText(ST_MakeLine(ST_GeomFromWKB(destination), ST_GeomFromWKB(origin))) FROM ride ORDER BY ride_id DESC LIMIT 3",
            "SELECT ST_NPoints(ST_MakeLine(ST_GeomFromWKB(origin), ST_GeomFromText('POINT (9 8)'))) FROM ride",
            "SELECT ST_MakeLine(ST_GeomFromText('POINT (9 8)'), ST_GeomFromWKB(destination)) FROM ride WHERE ride_id > 1",
            "SELECT ride_id FROM ride WHERE ST_Intersects(ST_MakeLine(ST_GeomFromWKB(origin), ST_GeomFromWKB(destination)), ST_GeomFromText('POLYGON ((0 0, 1 0, 1 1, 0 0))'))",
            "SELECT ST_MakeLine(ST_GeomFromWKB(x.origin), ST_GeomFromWKB(y.destination)) FROM ride x JOIN ride y ON x.ride_id = y.ride_id",
            "SELECT ST_MakeLine(ST_GeomFromWKB(origin), ST_GeomFromWKB(destination)), ST_Length(ST_MakeLine(ST_GeomFromWKB(origin), ST_GeomFromWKB(destination))) FROM ride",
        ] {
            select_with(sql, other(), SelectOptions::stage_route(fusion))
                .unwrap_or_else(|error| panic!("{sql} {fusion:?}: {error}"));
        }
    }
}

#[test]
fn make_line_family_refusal_names_its_operation() {
    let sql =
        "SELECT ST_MakeLine(ST_GeomFromWKB(shape), ST_GeomFromText('POINT (0 0)')) FROM parcel";
    for fusion in [Fusion::Enabled, Fusion::Disabled] {
        let mut config = FileQueryConfig::new(other());
        config.select = SelectOptions::stage_route(fusion);
        config.geometry_hints.insert(
            ("local:parcel".into(), "shape".into()),
            cugeo_geometry_execution::data::c_abi::CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON,
        );
        let error = plan_file_query(
            sql,
            &config,
            &AnySource,
            CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] },
        )
        .err()
        .expect("a Polygon is not a MakeLine Point operand");
        let refusal = cugeo_geometry_cases::select_refusal(sql, &error);
        assert_eq!(refusal.subject, "spatial:make_line");
        assert!(refusal.reason.contains("MakeLine"), "{refusal}");
        assert!(refusal.reason.contains("local:parcel.shape"), "{refusal}");
    }
}

// ---------------------------------------------------------------- Q9 family

const PARCEL_PAIRS: &str =
    "WITH p AS (SELECT parcel_no AS id, assessed AS v, ST_GeomFromWKB(shape) AS g FROM parcel) \
     SELECT a.id, b.id, ST_Area(ST_Intersection(a.g, b.g)) AS overlap, ST_Area(a.g) AS area_a \
     FROM p a JOIN p b ON a.id < b.id AND ST_Intersects(a.g, b.g) \
     ORDER BY overlap DESC, a.id, b.id LIMIT 20";

/// [`PARCEL_PAIRS`] without its LIMIT: every pair is output.
const EVERY_PARCEL_PAIR: &str =
    "WITH p AS (SELECT parcel_no AS id, assessed AS v, ST_GeomFromWKB(shape) AS g FROM parcel) \
     SELECT a.id, b.id, ST_Area(ST_Intersection(a.g, b.g)) AS overlap, ST_Area(a.g) AS area_a \
     FROM p a JOIN p b ON a.id < b.id AND ST_Intersects(a.g, b.g) \
     ORDER BY overlap DESC, a.id, b.id";

/// How native admission planned a program's stages: each stage's strategy
/// and the facts StagePlan recorded.
#[derive(Debug)]
struct Admission {
    stages: Vec<cugeo_geometry_cases::NativeStageStrategy>,
    facts: Vec<cugeo_geometry_cases::NativeStageFact>,
}

/// The region columns of [`spatialbench`] and [`other`] declared Polygon or
/// MultiPolygon, as their GeoParquet `geometry_types` would: Select plans
/// region-layout decodes for them.
fn declared_regions() -> cugeo_geometry_execution::planning::physical::select::GeometryHints {
    use cugeo_geometry_execution::data::c_abi::{
        CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOLYGON, CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON,
    };
    [
        ("local:parcel", "shape", CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON),
        ("building", "b_boundary", CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON),
        (
            "zone",
            "z_boundary",
            CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON | CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOLYGON,
        ),
    ]
    .into_iter()
    .map(|(input, column, mask)| ((input.to_owned(), column.to_owned()), mask))
    .collect()
}

/// Plans `sql` over `catalog` with `select` and [`declared_regions`], native
/// admission agreeing, and returns the selection with native admission's
/// strategies and facts.
fn strategies_with(
    sql: &str,
    catalog: SqlCatalog,
    select: SelectOptions,
) -> (Selection, Admission) {
    let mut config = FileQueryConfig::new(catalog);
    config.select = select;
    config.geometry_hints = declared_regions();
    let planned = plan_file_query(
        sql,
        &config,
        &AnySource,
        CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] },
    )
    .unwrap_or_else(|error| panic!("{sql}: {error}"));
    cugeo_geometry_cases::assert_native_admits(sql, &planned);
    let descriptor = planned.descriptor().descriptor();
    let admission = Admission {
        stages: cugeo_geometry_cases::native_stage_strategies(&descriptor)
            .unwrap_or_else(|refusal| panic!("{sql}: {refusal}")),
        facts: cugeo_geometry_cases::native_stage_facts(&descriptor)
            .unwrap_or_else(|refusal| panic!("{sql}: {refusal}")),
    };
    (planned.selection().clone(), admission)
}

/// The keyed self-pairs choice of the one SPATIAL_JOIN: its orientation when
/// the rule table chose KEYED_SELF_PAIRS, else why that row declined.
fn keyed(admission: &Admission) -> Result<String, String> {
    let [(stage, join)] = admission
        .stages
        .iter()
        .enumerate()
        .filter(|(_, stage)| stage.implementation == "SPATIAL_JOIN")
        .collect::<Vec<_>>()[..]
    else {
        panic!("expected one SPATIAL_JOIN: {admission:?}");
    };
    if join.strategy == "KEYED_SELF_PAIRS" {
        let [fact] = admission
            .facts
            .iter()
            .filter(|fact| fact.stage == stage && fact.fact == "keyed")
            .collect::<Vec<_>>()[..]
        else {
            panic!("KEYED_SELF_PAIRS without its keyed fact: {admission:?}");
        };
        return Ok(fact.detail.clone());
    }
    join.declined
        .iter()
        .find_map(|row| row.strip_prefix("KEYED_SELF_PAIRS:"))
        .map(|reason| Err(reason.to_owned()))
        .unwrap_or_else(|| panic!("KEYED_SELF_PAIRS neither chosen nor declined: {admission:?}"))
}

/// The overlap areas native admission measures without the overlay.
fn overlap_areas(admission: &Admission) -> usize {
    admission
        .facts
        .iter()
        .filter(|fact| fact.fact == "overlap_areas")
        .map(|fact| fact.detail.parse::<usize>().unwrap())
        .sum()
}

/// Canonical Q9 is a SPATIAL_JOIN (PAIRS) with keyed self-pairs, ascending,
/// and its overlap area measured without the overlay, on both routes.
#[test]
fn q9_plans_a_keyed_spatial_join() {
    for options in [
        SelectOptions::default(),
        SelectOptions::stage_route(Fusion::Disabled),
    ] {
        let (selection, strategies) = strategies_with(&case_sql("q9"), spatialbench(), options);
        let plan = selection.stage_plan().unwrap();
        let joins: Vec<_> = plan
            .stages
            .iter()
            .filter(|stage| stage.output_kind == StageOutputKind::Pairs)
            .collect();
        assert!(
            joins.len() == 1 && joins[0].implementation == I::SpatialJoin,
            "{}",
            selection.explain_json()
        );
        assert_eq!(keyed(&strategies), Ok("ascending".to_owned()));
        assert_eq!(overlap_areas(&strategies), 1, "{strategies:?}");
    }
}

/// Keyed self-pairs follow the join condition, not a query: `<`, `>` and
/// `<>` keys, other LIMITs and orders, another residual, an inline decode,
/// an Int32 key, and every predicate the keyed cursor implements (`<>` under
/// a symmetric one only).
#[test]
fn keyed_self_pairs_generalize() {
    let inline = |predicate: &str, key: &str| {
        format!(
            "SELECT a.parcel_no, b.parcel_no FROM parcel a JOIN parcel b ON a.parcel_no {key} \
             b.parcel_no AND {predicate}(ST_GeomFromWKB(a.shape), ST_GeomFromWKB(b.shape))"
        )
    };
    for (sql, orientation) in [
        (PARCEL_PAIRS.to_owned(), "ascending"),
        (
            PARCEL_PAIRS.replace("a.id < b.id", "a.id > b.id"),
            "descending",
        ),
        (
            PARCEL_PAIRS.replace("a.id < b.id", "b.id < a.id"),
            "descending",
        ),
        (
            PARCEL_PAIRS.replace("a.id < b.id", "a.id <> b.id"),
            "unequal",
        ),
        (PARCEL_PAIRS.replace("LIMIT 20", "LIMIT 1000"), "ascending"),
        (
            PARCEL_PAIRS.replace("ORDER BY overlap DESC", "ORDER BY overlap ASC"),
            "ascending",
        ),
        (
            PARCEL_PAIRS.replace("AND ST_Intersects", "AND a.v < b.v AND ST_Intersects"),
            "ascending",
        ),
        (inline("ST_Intersects", "<"), "ascending"),
        (inline("ST_Touches", "<"), "ascending"),
        (inline("ST_Touches", "<>"), "unequal"),
        (inline("ST_Contains", "<"), "ascending"),
        (inline("ST_CoveredBy", ">"), "descending"),
    ] {
        for options in [
            SelectOptions::default(),
            SelectOptions::stage_route(Fusion::Disabled),
        ] {
            let (_, strategies) = strategies_with(&sql, other(), options);
            assert_eq!(keyed(&strategies), Ok(orientation.to_owned()), "{sql}");
        }
    }
}

/// A join outside the keyed facts takes its default pairs, with the reason
/// in the admission record: a LEFT join, an equality or a non-key
/// comparison, `<>` under an asymmetric predicate, and two relations.
#[test]
fn keyed_self_pairs_decline_with_their_reason() {
    for (sql, reason) in [
        (
            "SELECT a.parcel_no, b.parcel_no FROM parcel a LEFT JOIN parcel b \
             ON a.parcel_no < b.parcel_no \
             AND ST_Intersects(ST_GeomFromWKB(a.shape), ST_GeomFromWKB(b.shape))"
                .to_owned(),
            "not an INNER join",
        ),
        (
            PARCEL_PAIRS.replace("a.id < b.id", "a.id = b.id"),
            "no strict <, > or <> comparison of one integer key column of both inputs",
        ),
        (
            PARCEL_PAIRS.replace("a.id < b.id", "a.id < b.v"),
            "no strict <, > or <> comparison of one integer key column of both inputs",
        ),
        (
            "SELECT a.parcel_no, b.parcel_no FROM parcel a JOIN parcel b \
             ON a.parcel_no <> b.parcel_no \
             AND ST_Contains(ST_GeomFromWKB(a.shape), ST_GeomFromWKB(b.shape))"
                .to_owned(),
            "no strict < or > comparison of one integer key column of both inputs",
        ),
    ] {
        let (_, strategies) = strategies_with(&sql, other(), SelectOptions::default());
        assert_eq!(keyed(&strategies), Err(reason.to_owned()), "{sql}");
    }
    let (_, strategies) = strategies_with(
        &case_sql("nv-pp-building-zone-overlap-area"),
        spatialbench(),
        SelectOptions::default(),
    );
    assert_eq!(
        keyed(&strategies),
        Err("the predicate's operands are not one geometry column of both inputs".to_owned())
    );
}

/// `ST_Area(ST_Intersection(a, b))` is measured without the overlay
/// wherever it is evaluated: over a keyed self-join's pairs, two relations'
/// pairs, a LEFT join, an equality key and one row's geometry twice. An
/// intersection read otherwise is the per-row overlay.
#[test]
fn overlap_areas_are_measured_without_the_overlay() {
    for (sql, catalog, measured) in [
        (PARCEL_PAIRS.to_owned(), other(), 1),
        (
            "SELECT b.b_buildingkey, z.z_zonekey, \
             ST_Area(ST_Intersection(ST_GeomFromWKB(b.b_boundary), ST_GeomFromWKB(z.z_boundary))) \
             FROM building b JOIN zone z \
             ON ST_Intersects(ST_GeomFromWKB(b.b_boundary), ST_GeomFromWKB(z.z_boundary))"
                .to_owned(),
            spatialbench(),
            1,
        ),
        (
            "SELECT a.parcel_no, b.parcel_no, \
             ST_Area(ST_Intersection(ST_GeomFromWKB(a.shape), ST_GeomFromWKB(b.shape))) \
             FROM parcel a LEFT JOIN parcel b ON a.parcel_no < b.parcel_no \
             AND ST_Intersects(ST_GeomFromWKB(a.shape), ST_GeomFromWKB(b.shape))"
                .to_owned(),
            other(),
            1,
        ),
        (
            PARCEL_PAIRS.replace("a.id < b.id", "a.id = b.id"),
            other(),
            1,
        ),
        (
            "SELECT a.parcel_no, ST_Area(ST_Intersection(ST_GeomFromWKB(a.shape), \
             ST_GeomFromWKB(a.shape))) FROM parcel a"
                .to_owned(),
            other(),
            1,
        ),
        (
            "SELECT a.parcel_no, ST_NPoints(ST_Intersection(ST_GeomFromWKB(a.shape), \
             ST_GeomFromWKB(a.shape))) FROM parcel a"
                .to_owned(),
            other(),
            0,
        ),
    ] {
        for options in [
            SelectOptions::default(),
            SelectOptions::stage_route(Fusion::Disabled),
        ] {
            let (_, strategies) = strategies_with(&sql, catalog.clone(), options);
            assert_eq!(
                overlap_areas(&strategies),
                measured,
                "{sql}: {strategies:?}"
            );
        }
    }
}

/// A region self-join decodes as any spatial join of its declared families:
/// declared region-only (LineStrings included, whose overlap area is 0) or
/// Point, undeclared, and a declared Point beside regions all plan.
#[test]
fn region_self_join_decode_follows_declared_families() {
    use cugeo_geometry_execution::data::c_abi::{
        CUGEO_GEOMETRY_CUDF_FAMILY_LINESTRING, CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOLYGON,
        CUGEO_GEOMETRY_CUDF_FAMILY_POINT, CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON,
    };
    let declared = |sql: &str, mask: u32| {
        let mut config = FileQueryConfig::new(other());
        config.geometry_hints = [(("local:parcel".to_owned(), "shape".to_owned()), mask)].into();
        plan_file_query(
            sql,
            &config,
            &AnySource,
            CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] },
        )
        .inspect(|planned| cugeo_geometry_cases::assert_native_admits(sql, planned))
        .map(|planned| planned.selection().clone())
    };
    for mask in [
        CUGEO_GEOMETRY_CUDF_FAMILY_LINESTRING,
        CUGEO_GEOMETRY_CUDF_FAMILY_LINESTRING
            | CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON
            | CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOLYGON,
        CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON,
        CUGEO_GEOMETRY_CUDF_FAMILY_POINT,
        CUGEO_GEOMETRY_CUDF_FAMILY_POINT | CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON,
        0,
    ] {
        let selection =
            declared(EVERY_PARCEL_PAIR, mask).unwrap_or_else(|error| panic!("{mask:#x}: {error}"));
        assert!(
            implementations(&selection).contains(&I::SpatialJoin),
            "{mask:#x}: {}",
            selection.explain_json()
        );
    }
}

/// The overlays are per-row geometry calls of any consumer: a projected
/// overlay, its emptiness, point count and area, filters on them, and the
/// difference, union and symmetric difference beside the intersection.
#[test]
fn overlays_compose_with_their_consumers() {
    for sql in [
        "SELECT a.parcel_no, ST_Intersection(ST_GeomFromWKB(a.shape), ST_GeomFromWKB(b.shape)) \
         FROM parcel a JOIN parcel b ON ST_Intersects(ST_GeomFromWKB(a.shape), ST_GeomFromWKB(b.shape))",
        "SELECT a.parcel_no, ST_Difference(ST_GeomFromWKB(a.shape), ST_GeomFromWKB(b.shape)) AS d \
         FROM parcel a JOIN parcel b ON a.parcel_no < b.parcel_no \
         AND ST_Intersects(ST_GeomFromWKB(a.shape), ST_GeomFromWKB(b.shape)) ORDER BY a.parcel_no",
        "SELECT a.parcel_no, ST_Area(ST_Union(ST_GeomFromWKB(a.shape), ST_GeomFromWKB(b.shape))) \
         FROM parcel a JOIN parcel b ON ST_Intersects(ST_GeomFromWKB(a.shape), ST_GeomFromWKB(b.shape))",
        "SELECT a.parcel_no, ST_NPoints(ST_SymDifference(ST_GeomFromWKB(a.shape), \
         ST_GeomFromWKB(b.shape))) FROM parcel a JOIN parcel b \
         ON ST_Intersects(ST_GeomFromWKB(a.shape), ST_GeomFromWKB(b.shape))",
        "SELECT a.parcel_no FROM parcel a JOIN parcel b \
         ON ST_Intersects(ST_GeomFromWKB(a.shape), ST_GeomFromWKB(b.shape)) \
         WHERE NOT ST_IsEmpty(ST_Intersection(ST_GeomFromWKB(a.shape), ST_GeomFromWKB(b.shape)))",
        "SELECT parcel_no, ST_Area(ST_Difference(ST_GeomFromWKB(shape), \
         ST_GeomFromText('POLYGON((0 0,1 0,1 1,0 1,0 0))'))) AS rest FROM parcel ORDER BY rest DESC",
    ] {
        for options in [SelectOptions::default(), SelectOptions::stage_route(Fusion::Disabled)] {
            let selection = select_with(sql, other(), options).unwrap_or_else(|e| panic!("{sql}: {e}"));
            assert!(selection.stage_plan().is_some(), "{sql}");
        }
    }
}

/// Plans `sql` over [`other`] with `parcel.shape`'s declared families and
/// Parquet statistics, under fused and forced-generic selection.
fn overlay_plans(
    sql: &str,
    declared: Option<u32>,
    statistics: Option<ObservedFamily>,
) -> Vec<Result<Selection, FileQueryError>> {
    let key = ("local:parcel".to_owned(), "shape".to_owned());
    [Fusion::Enabled, Fusion::Disabled]
        .into_iter()
        .map(|fusion| {
            let mut config = FileQueryConfig::new(other());
            config.select = SelectOptions::stage_route(fusion);
            config.geometry_hints = declared
                .map(|mask| (key.clone(), mask))
                .into_iter()
                .collect();
            config.observed_families = statistics.map(|f| (key.clone(), f)).into_iter().collect();
            plan_file_query(
                sql,
                &config,
                &AnySource,
                CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] },
            )
            .inspect(|planned| cugeo_geometry_cases::assert_native_admits(sql, planned))
            .map(|planned| planned.selection().clone())
        })
        .collect()
}

/// Overlays evaluated on every row of the Read their operand decodes: as a
/// projected value (also under a later Sort and in an aggregate argument)
/// and as a Filter's whole condition.
const OVERLAY_OPERANDS: [&str; 6] = [
    "SELECT parcel_no, ST_NPoints(ST_Intersection(ST_GeomFromWKB(shape), \
     ST_GeomFromText('POLYGON((0 0,1 0,1 1,0 1,0 0))'))) FROM parcel",
    "SELECT parcel_no, ST_Difference(ST_GeomFromText('POLYGON((0 0,1 0,1 1,0 1,0 0))'), \
     ST_GeomFromWKB(shape)) FROM parcel ORDER BY parcel_no",
    "SELECT SUM(ST_Area(ST_Union(ST_GeomFromWKB(shape), \
     ST_GeomFromText('POLYGON((0 0,1 0,1 1,0 1,0 0))')))) FROM parcel",
    "SELECT parcel_no FROM parcel WHERE NOT ST_IsEmpty(ST_SymDifference(ST_GeomFromWKB(shape), \
     ST_GeomFromText('POLYGON((0 0,1 0,1 1,0 1,0 0))')))",
    "SELECT t.a FROM (SELECT ST_NPoints(ST_Intersection(ST_GeomFromWKB(shape), \
     ST_GeomFromText('POLYGON((0 0,1 0,1 1,0 1,0 0))'))) AS a FROM parcel) t ORDER BY t.a",
    "SELECT parcel_no, LAG(assessed) OVER (ORDER BY ST_NPoints(ST_Intersection(\
     ST_GeomFromWKB(shape), ST_GeomFromText('POLYGON((0 0,1 0,1 1,0 1,0 0))'))), parcel_no) \
     FROM parcel",
];

/// The overlap area of every row, in the three positions
/// [`OVERLAY_OPERANDS`] puts an overlay: projected, in a subquery under an
/// ORDER BY, and a window's order key.
const OVERLAP_AREAS: [&str; 3] = [
    "SELECT parcel_no, ST_Area(ST_Intersection(ST_GeomFromWKB(shape), \
     ST_GeomFromText('POLYGON((0 0,1 0,1 1,0 1,0 0))'))) FROM parcel",
    "SELECT t.a FROM (SELECT ST_Area(ST_Intersection(ST_GeomFromWKB(shape), \
     ST_GeomFromText('POLYGON((0 0,1 0,1 1,0 1,0 0))'))) AS a FROM parcel) t ORDER BY t.a",
    "SELECT parcel_no, LAG(assessed) OVER (ORDER BY ST_Area(ST_Intersection(\
     ST_GeomFromWKB(shape), ST_GeomFromText('POLYGON((0 0,1 0,1 1,0 1,0 0))'))), parcel_no) \
     FROM parcel",
];

/// An overlap area is measured over every family a decode holds (+0 for a
/// Point or a LineString), so only an operand declared, or bound by the
/// statistics of every row group, to hold none of Point, LineString, Polygon
/// and MultiPolygon refuses, naming the column and its evidence.
#[test]
fn overlap_areas_refuse_only_operands_no_decode_holds() {
    use cugeo_geometry_execution::data::c_abi::{
        CUGEO_GEOMETRY_CUDF_FAMILY_GEOMETRYCOLLECTION as GC,
        CUGEO_GEOMETRY_CUDF_FAMILY_LINESTRING as LINE,
        CUGEO_GEOMETRY_CUDF_FAMILY_MULTILINESTRING as MLINE,
        CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOINT as MPOINT, CUGEO_GEOMETRY_CUDF_FAMILY_POINT as POINT,
        CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON as POLY,
    };
    let complete = |mask| ObservedFamily {
        mask,
        axes_mask: 0,
        coverage: ObservedCoverage::Complete,
        refuted: false,
    };
    let refusal = |plan: Result<Selection, FileQueryError>, sql: &str, needle: &str| {
        let error = plan.err().unwrap_or_else(|| panic!("planned: {sql}"));
        assert_lowering_refusal(&error);
        let refusal = cugeo_geometry_cases::select_refusal(sql, &error);
        assert!(refusal.to_string().contains(needle), "{sql}: {refusal}");
    };
    for sql in OVERLAP_AREAS {
        for mask in [POINT, LINE, POLY, POINT | LINE | MLINE] {
            for (declared, statistics) in [(Some(mask), None), (None, Some(complete(mask)))] {
                for plan in overlay_plans(sql, declared, statistics) {
                    let selection = plan.unwrap_or_else(|e| panic!("{sql} ({mask:#x}): {e}"));
                    assert!(selection.stage_plan().is_some(), "{sql}");
                }
            }
        }
        for (mask, names) in [
            (MPOINT, "0x8 (MultiPoint)"),
            (MLINE, "0x10 (MultiLineString)"),
            (GC, "0x40 (GeometryCollection)"),
        ] {
            for plan in overlay_plans(sql, Some(mask), None) {
                refusal(
                    plan,
                    sql,
                    &format!(
                        "measures the overlap area of Point, LineString, Polygon and \
                         MultiPolygon operands, but local:parcel.shape is declared {names}"
                    ),
                );
            }
        }
    }
    // Two Point operands: every overlap area is +0 (or NULL).
    let points = "SELECT a.parcel_no, ST_Area(ST_Intersection(ST_GeomFromWKB(a.shape), \
                  ST_GeomFromWKB(b.shape))) FROM parcel a JOIN parcel b ON a.parcel_no = b.parcel_no";
    for plan in overlay_plans(points, Some(POINT), None) {
        let selection = plan.unwrap_or_else(|e| panic!("{points}: {e}"));
        assert!(selection.stage_plan().is_some(), "{points}");
    }
}

/// Overlays a guard or a relation can keep off rows of the Read: a CASE arm,
/// a contradictory WHERE below the projection, an AND right operand, an OR
/// operand, the pairs of a join, a LIMIT 0 above the projection, a LAG
/// default (offset 0 never reads it), and a COALESCE operand after a
/// non-NULL one.
const GUARDED_OVERLAYS: [&str; 8] = [
    "SELECT parcel_no, CASE WHEN parcel_no < 0 THEN ST_Area(ST_Intersection(\
     ST_GeomFromWKB(shape), ST_GeomFromText('POLYGON((0 0,1 0,1 1,0 1,0 0))'))) END FROM parcel",
    "SELECT parcel_no, ST_Area(ST_Intersection(ST_GeomFromWKB(shape), \
     ST_GeomFromText('POLYGON((0 0,1 0,1 1,0 1,0 0))'))) FROM parcel \
     WHERE parcel_no < 0 AND parcel_no > 0",
    "SELECT parcel_no FROM parcel WHERE parcel_no < 0 AND NOT ST_IsEmpty(ST_Intersection(\
     ST_GeomFromWKB(shape), ST_GeomFromText('POLYGON((0 0,1 0,1 1,0 1,0 0))')))",
    "SELECT parcel_no FROM parcel WHERE parcel_no < 0 OR NOT ST_IsEmpty(ST_Intersection(\
     ST_GeomFromWKB(shape), ST_GeomFromText('POLYGON((0 0,1 0,1 1,0 1,0 0))')))",
    "SELECT a.parcel_no, ST_Area(ST_Union(ST_GeomFromWKB(a.shape), ST_GeomFromWKB(b.shape))) \
     FROM parcel a JOIN parcel b ON a.parcel_no = b.parcel_no",
    "SELECT parcel_no, ST_Area(ST_Intersection(ST_GeomFromWKB(shape), \
     ST_GeomFromText('POLYGON((0 0,1 0,1 1,0 1,0 0))'))) FROM parcel LIMIT 0",
    "SELECT parcel_no, LAG(assessed, 0, ST_Area(ST_Intersection(ST_GeomFromWKB(shape), \
     ST_GeomFromText('POLYGON((0 0,1 0,1 1,0 1,0 0))')))) OVER (ORDER BY parcel_no) FROM parcel",
    "SELECT parcel_no, COALESCE(assessed, ST_Area(ST_Intersection(ST_GeomFromWKB(shape), \
     ST_GeomFromText('POLYGON((0 0,1 0,1 1,0 1,0 0))')))) FROM parcel",
];

/// cugeo-geometry-cuda overlays Polygon and MultiPolygon rows only and reports any
/// other operand row as CUGEO_GEOMETRY_CUDA_UNSUPPORTED, so an overlay the plan provably
/// evaluates on every row of an operand declared, or bound by the statistics
/// of every row group, to hold no Polygon or MultiPolygon is a missing
/// capability planning refuses, naming the column and its evidence. An
/// overlay in any shape that proof does not recognize plans (PostgreSQL may
/// never evaluate it), as do a declaration or partial statistics that admit a
/// polygonal family: their rows decide.
#[test]
fn overlays_refuse_operands_without_polygonal_families() {
    use cugeo_geometry_execution::data::c_abi::{
        CUGEO_GEOMETRY_CUDF_FAMILY_GEOMETRYCOLLECTION as GC,
        CUGEO_GEOMETRY_CUDF_FAMILY_LINESTRING as LINE,
        CUGEO_GEOMETRY_CUDF_FAMILY_MULTILINESTRING as MLINE,
        CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOINT as MPOINT,
        CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOLYGON as MPOLY,
        CUGEO_GEOMETRY_CUDF_FAMILY_POINT as POINT, CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON as POLY,
    };
    let refused_masks = [
        (POINT, "0x1 (Point)"),
        (LINE, "0x2 (LineString)"),
        (MPOINT, "0x8 (MultiPoint)"),
        (MLINE, "0x10 (MultiLineString)"),
        (GC, "0x40 (GeometryCollection)"),
        (
            POINT | LINE | MLINE,
            "0x13 (Point|LineString|MultiLineString)",
        ),
    ];
    let complete = |mask| ObservedFamily {
        axes_mask: 0,
        mask,
        coverage: ObservedCoverage::Complete,
        refuted: false,
    };
    for sql in OVERLAY_OPERANDS {
        for (mask, names) in refused_masks {
            for (declared, statistics, evidence) in [
                (Some(mask), None, format!("local:parcel.shape is declared {names}")),
                (
                    None,
                    Some(complete(mask)),
                    format!(
                        "local:parcel.shape holds only {names} by the Parquet statistics of every row group"
                    ),
                ),
            ] {
                for plan in overlay_plans(sql, declared, statistics) {
                    let error = plan.err().unwrap_or_else(|| panic!("planned: {sql}"));
                    assert_lowering_refusal(&error);
                    let refusal = cugeo_geometry_cases::select_refusal(sql, &error);
                    assert!(
                        refusal.to_string().contains(&format!(
                            "overlays Polygon and MultiPolygon operands, but {evidence}"
                        )),
                        "{sql}: {refusal}"
                    );
                }
            }
        }
        for mask in [POLY, MPOLY, POLY | MPOLY, POLY | LINE, MPOLY | MPOINT | GC] {
            for (declared, statistics) in [(Some(mask), None), (None, Some(complete(mask)))] {
                for plan in overlay_plans(sql, declared, statistics) {
                    let selection = plan.unwrap_or_else(|e| panic!("{sql} ({mask:#x}): {e}"));
                    assert!(selection.stage_plan().is_some(), "{sql}");
                }
            }
        }
        // Statistics that do not cover every row group bound nothing.
        let partial = ObservedFamily {
            axes_mask: 0,
            mask: LINE,
            coverage: ObservedCoverage::Partial,
            refuted: false,
        };
        for plan in overlay_plans(sql, None, Some(partial)) {
            assert!(plan.is_ok_and(|s| s.stage_plan().is_some()), "{sql}");
        }
    }
    for sql in GUARDED_OVERLAYS {
        for (mask, _) in refused_masks {
            for (declared, statistics) in [(Some(mask), None), (None, Some(complete(mask)))] {
                for plan in overlay_plans(sql, declared, statistics) {
                    let selection = plan.unwrap_or_else(|e| panic!("{sql} ({mask:#x}): {e}"));
                    assert!(selection.stage_plan().is_some(), "{sql}");
                }
            }
        }
    }
}

// --------------------------------------------------------------- arithmetic

/// Float64 `+`, `-`, `/` (guarded or checked), floor and a searched CASE
/// evaluate in the stage program.
#[test]
fn float64_arithmetic_overloads() {
    let sql = |item: &str| format!("SELECT ride_id, {item} AS v FROM ride");
    for item in [
        "meter + 1.5",
        "meter - meter",
        "meter / 2",
        "meter / NULLIF(meter, 0)",
        "NULLIF(meter, 0)",
        "CASE WHEN meter = 0 THEN 0.0 ELSE meter END",
        "CASE WHEN meter IS NULL THEN 1.0 WHEN meter = 0 THEN 0.0 ELSE meter / NULLIF(meter, 0) END",
        // Any other divisor binds the checked overload, which raises
        // division by zero for a present zero divisor at run time.
        "meter / meter",
        "meter / 0.0",
        "FLOOR(meter / 0.25)",
    ] {
        let selection = select_with(&sql(item), other(), SelectOptions::default())
            .unwrap_or_else(|error| panic!("{item}: {error}"));
        assert!(selection.stage_plan().is_some(), "{item}");
    }
}

// ------------------------------------------------------------- NULL radius

const GROUPED: &str = "SELECT b.b_buildingkey, COUNT(*) AS n FROM trip t JOIN building b \
     ON ST_DWithin(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(b.b_boundary), RADIUS) \
     GROUP BY b.b_buildingkey";

/// A NULL radius keeps its SQL meaning (the predicate is NULL, so nothing
/// matches): the join stage plans with radius NULL, never a refusal.
#[test]
fn null_radius_plans_with_its_sql_meaning() {
    for radius in ["NULL", "NULL::float8"] {
        let selection = select(&GROUPED.replace("RADIUS", radius))
            .unwrap_or_else(|error| panic!("{radius}: {error}"));
        assert_eq!(
            parameter(&selection, I::SpatialJoin, "radius"),
            "NULL",
            "{radius}"
        );
    }
    let inner = "SELECT t.t_tripkey, b.b_buildingkey FROM trip t JOIN building b \
         ON ST_DWithin(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(b.b_boundary), NULL)";
    select(inner).unwrap_or_else(|error| panic!("{error}"));
}

/// A NULL radius plans the filter as a generic stage, never a refusal.
#[test]
fn null_radius_plans_a_generic_filter() {
    let sql = |radius: &str| {
        format!(
            "SELECT t_tripkey FROM trip WHERE ST_DWithin(ST_GeomFromWKB(t_pickuploc), \
             ST_GeomFromText('POINT (-73.98 40.75)'), {radius}) ORDER BY t_tripkey LIMIT 5"
        )
    };
    let null = select(&sql("NULL")).unwrap_or_else(|error| panic!("{error}"));
    assert!(null.stage_plan().is_some(), "{}", null.explain_json());
    assert!(
        !implementations(&null).iter().any(|i| i.is_fused()),
        "{:?}",
        implementations(&null)
    );
}
