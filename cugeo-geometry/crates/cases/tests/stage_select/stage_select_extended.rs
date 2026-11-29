// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tier-0 explain and descriptor test for KNN joins (KNN_JOIN), equality
//! joins (EQUI_JOIN) and point-hull aggregates (generic AGGREGATE), with the
//! ordered Float8 AVERAGE contract. Select claims them by
//! operation, never by query shape, so the structural variants below
//! (renamed columns, other k, LIMIT, directions, keys, non-SpatialBench
//! shapes) select the same implementations. CPU only.

use cugeo_geometry_execution::{
    data::{
        c_abi::{
            CugeoGeometryCudfDigest256, CUGEO_GEOMETRY_CUDF_AVERAGE_ORDERED_FLOAT8,
            CUGEO_GEOMETRY_CUDF_AVERAGE_POSTGRES_NUMERIC_DIVISION,
            CUGEO_GEOMETRY_CUDF_AVERAGE_TOLERANCE_FLOAT8, CUGEO_GEOMETRY_CUDF_FAMILY_LINESTRING,
            CUGEO_GEOMETRY_CUDF_FAMILY_POINT, CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON,
            CUGEO_GEOMETRY_CUDF_IMPL_KNN_JOIN, CUGEO_GEOMETRY_CUDF_RECORD_AVERAGE,
            CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS,
        },
        InputId,
    },
    file_query::{plan_file_query, FileQueryConfig, FileQueryError, PlannedFileQuery},
    grouped_request::GroupedSourceCatalog,
    planning::physical::select::{
        FamilyRequirement, Fusion, GeometryHints, SelectOptions, Selection,
        StageImplementation as I, StageOutputKind, UniqueKeys,
    },
};
use cugeo_geometry_sql::{SqlCatalog, SqlRelationSchema};
use std::path::PathBuf;

const SCHEMA: &str = include_str!("../../../../tools/spatialbench_generalization/schema.json");

struct AnySource;

impl GroupedSourceCatalog for AnySource {
    type Source = ();

    fn resolve(&self, _relation: &InputId) -> Option<()> {
        Some(())
    }
}

fn catalog() -> SqlCatalog {
    let relations: Vec<SqlRelationSchema> = serde_json::from_str(SCHEMA).unwrap();
    let mut catalog = SqlCatalog::default();
    catalog.register_relations(relations).unwrap();
    catalog
}

const EXTENDED: SelectOptions = SelectOptions::stage_route(Fusion::Enabled);
const EXTENDED_GENERIC: SelectOptions = SelectOptions::stage_route(Fusion::Disabled);

fn planned(sql: &str, select: SelectOptions) -> Result<PlannedFileQuery<()>, FileQueryError> {
    planned_with_keys(sql, select, &[])
}

/// The trip key column: SpatialBench's `t_tripkey` is unique per trip row.
const TRIP_KEY: &[(&str, &str)] = &[("trip", "t_tripkey")];

fn planned_with_keys(
    sql: &str,
    select: SelectOptions,
    keys: &[(&str, &str)],
) -> Result<PlannedFileQuery<()>, FileQueryError> {
    let catalog = catalog();
    let mut config = FileQueryConfig::new(catalog);
    config.select = select;
    config.unique_keys = keys
        .iter()
        .map(|(input, column)| ((*input).to_owned(), (*column).to_owned()))
        .collect::<UniqueKeys>();
    plan_file_query(
        sql,
        &config,
        &AnySource,
        CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] },
    )
    .inspect(|planned| cugeo_geometry_cases::assert_native_admits(sql, planned))
}

fn planned_with_hints(
    sql: &str,
    select: SelectOptions,
    hints: &[(&str, &str, u32)],
) -> Result<PlannedFileQuery<()>, FileQueryError> {
    let catalog = catalog();
    let mut config = FileQueryConfig::new(catalog);
    config.select = select;
    config.unique_keys = TRIP_KEY
        .iter()
        .map(|(input, column)| ((*input).to_owned(), (*column).to_owned()))
        .collect::<UniqueKeys>();
    config.geometry_hints = hints
        .iter()
        .map(|(input, column, mask)| (((*input).to_owned(), (*column).to_owned()), *mask))
        .collect::<GeometryHints>();
    plan_file_query(
        sql,
        &config,
        &AnySource,
        CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] },
    )
    .inspect(|planned| cugeo_geometry_cases::assert_native_admits(sql, planned))
}

fn selection(sql: &str, select: SelectOptions) -> Result<Selection, FileQueryError> {
    planned(sql, select).map(|planned| planned.selection().clone())
}

fn implementations(selection: &Selection) -> Vec<I> {
    selection
        .stage_plan()
        .map(|plan| plan.stages.iter().map(|s| s.implementation).collect())
        .unwrap_or_default()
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

/// The rounding argument of every AVERAGE record of a planned descriptor.
fn average_modes(planned: &PlannedFileQuery<()>) -> Vec<u64> {
    planned
        .descriptor()
        .semantics()
        .iter()
        .filter(|record| record.kind == CUGEO_GEOMETRY_CUDF_RECORD_AVERAGE)
        .map(|record| record.arguments[3])
        .collect()
}

const KNN_AVG: &str = "SELECT t.t_tripkey, AVG(ST_Distance(ST_GeomFromWKB(t.t_pickuploc), \
    ST_GeomFromWKB(b.b_boundary))) AS d FROM trip t JOIN building b \
    ON ST_KNN(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(b.b_boundary), 5, FALSE) \
    GROUP BY t.t_tripkey ORDER BY d DESC, t.t_tripkey ASC LIMIT 100";

#[test]
fn canonical_q12_selects_a_knn_join_with_an_ordered_average() {
    // Without the trip key declared, a group is not known to be one trip
    // row's pairs: the tolerance contract.
    assert_eq!(
        average_modes(&planned(&case_sql("q12"), EXTENDED).unwrap()),
        vec![CUGEO_GEOMETRY_CUDF_AVERAGE_TOLERANCE_FLOAT8]
    );
    // Forced generic; with fusion the same stages carry demand terms
    // (stage_select_knn_group_bound.rs).
    {
        let planned = planned_with_keys(&case_sql("q12"), EXTENDED_GENERIC, TRIP_KEY).unwrap();
        let plan = planned.selection().stage_plan().expect("a stage plan");
        let knn = plan
            .stages
            .iter()
            .find(|s| s.implementation == I::KnnJoin)
            .expect("a KNN_JOIN stage");
        assert_eq!(knn.output_kind, StageOutputKind::Pairs);
        assert_eq!(knn.parameters["k"], "5");
        assert_eq!(knn.parameters["query"], "trip");
        assert_eq!(knn.parameters["target"], "building");
        let aggregate = plan
            .stages
            .iter()
            .find(|s| s.implementation == I::Aggregate)
            .unwrap();
        assert_eq!(aggregate.parameters["ordered_averages"], "0");
        assert_eq!(
            plan.input("trip").map(|d| (d.uniform(), d.streamed)),
            Some((Some(FamilyRequirement::Point), true))
        );
        assert_eq!(
            plan.input("building").map(|d| (d.uniform(), d.streamed)),
            Some((Some(FamilyRequirement::Region), false))
        );
        // The descriptor carries the choice: one ordered AVERAGE record,
        // and a KNN_JOIN stage publishing PAIRS.
        assert_eq!(
            average_modes(&planned),
            vec![CUGEO_GEOMETRY_CUDF_AVERAGE_ORDERED_FLOAT8]
        );
        assert!(planned.descriptor().stages().iter().any(|stage| {
            stage.implementation == CUGEO_GEOMETRY_CUDF_IMPL_KNN_JOIN
                && stage.output_kind == CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS
        }));
    }
}

#[test]
fn typed_all_minimum_average_keeps_tolerance() {
    use cugeo_geometry_execution::file_query::{
        prepare_bound_query, BoundQuery, BoundQueryOptions,
    };
    use cugeo_geometry_plan::*;

    let schema = SchemaSnapshot {
        inputs: [
            (
                "queries",
                vec![
                    (0, "key", ValueType::int64(false)),
                    (1, "g", ValueType::geometry([Family::Point], true)),
                ],
            ),
            (
                "targets",
                vec![
                    (0, "g", ValueType::geometry([Family::Point], true)),
                    (1, "weight", ValueType::float64(true)),
                ],
            ),
        ]
        .into_iter()
        .map(|(name, fields)| InputSchema {
            name: name.into(),
            shape: Shape::Relation,
            row_domain: format!("{name}-rows"),
            active_geometry: None,
            host: None,
            fields: fields
                .into_iter()
                .map(|(id, name, value_type)| Field {
                    id: FieldId(id),
                    name: name.into(),
                    value_type,
                })
                .collect(),
        })
        .collect(),
        ..SchemaSnapshot::default()
    };
    let relation = |id, kind| Relation {
        id: RelationId(id),
        kind,
        literal_boundary: false,
        presentation: Default::default(),
    };
    for (selection, expected) in [
        (
            KnnSelection::FixedK(2),
            CUGEO_GEOMETRY_CUDF_AVERAGE_ORDERED_FLOAT8,
        ),
        (
            KnnSelection::AllMinimum { max_distance: None },
            CUGEO_GEOMETRY_CUDF_AVERAGE_TOLERANCE_FLOAT8,
        ),
        (
            KnnSelection::AllMinimum {
                max_distance: Some(3.0_f64.to_bits()),
            },
            CUGEO_GEOMETRY_CUDF_AVERAGE_TOLERANCE_FLOAT8,
        ),
    ] {
        let intent = NormalizedPlan {
            schema_digest: plan_schema_digest(),
            relations: vec![
                relation(
                    0,
                    RelationKind::Read {
                        input: "queries".into(),
                        fields: vec![
                            ReadField {
                                source: FieldId(0),
                                output: FieldId(10),
                            },
                            ReadField {
                                source: FieldId(1),
                                output: FieldId(11),
                            },
                        ],
                    },
                ),
                relation(
                    1,
                    RelationKind::Read {
                        input: "targets".into(),
                        fields: vec![
                            ReadField {
                                source: FieldId(0),
                                output: FieldId(20),
                            },
                            ReadField {
                                source: FieldId(1),
                                output: FieldId(21),
                            },
                        ],
                    },
                ),
                relation(
                    2,
                    RelationKind::KnnJoin {
                        left: RelationId(0),
                        right: RelationId(1),
                        query: ExprId(1),
                        target: ExprId(2),
                        selection,
                        distance: KnnDistanceMode::Planar,
                        absent: KnnAbsent::Skip,
                    },
                ),
                relation(
                    3,
                    RelationKind::Aggregate {
                        input: RelationId(2),
                        keys: vec![NamedExpr {
                            output: FieldId(30),
                            name: "key".into(),
                            expression: ExprId(0),
                        }],
                        aggregates: vec![AggregateExpr {
                            output: FieldId(31),
                            name: "mean_weight".into(),
                            aggregate: AggregateKind::Average {
                                expression: ExprId(3),
                            },
                            distinct: false,
                            filter: None,
                            order: vec![],
                        }],
                    },
                ),
            ],
            expressions: [10, 11, 20, 21]
                .into_iter()
                .enumerate()
                .map(|(id, field)| Expression {
                    id: ExprId(id as u32),
                    kind: ExprKind::Field {
                        reference: FieldRef::Id {
                            field: FieldId(field),
                        },
                    },
                    presentation: Default::default(),
                })
                .collect(),
            root: Root::Relation {
                relation: RelationId(3),
            },
        };
        let semantics = SemanticEnvironment::default();
        let outcome = bind(&intent, &schema, &semantics, &CompilerLimits::default());
        let BindingOutcome::Bound { plan, .. } = outcome else {
            panic!("{outcome:?}")
        };
        for select in [EXTENDED, EXTENDED_GENERIC] {
            let request = BoundQuery {
                plan: plan.clone(),
                declarations: schema.clone(),
                semantics: semantics.clone(),
                parameters: vec![],
                options: BoundQueryOptions {
                    select,
                    unique_keys: [("queries".into(), "key".into())].into(),
                    ..BoundQueryOptions::default()
                },
            };
            let planned = prepare_bound_query(
                &request,
                &AnySource,
                CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] },
            )
            .unwrap();
            cugeo_geometry_cases::assert_native_admits(
                "typed query-keyed nearest average",
                &planned,
            );
            assert_eq!(
                average_modes(&planned),
                vec![expected],
                "{selection:?}, {select:?}"
            );
        }
    }
}

/// Only a Float8 AVG whose rows come from fixed-k KNN pairs, grouped by a declared
/// key column of the join's own query-side Read (both sides reach their Read
/// through Filters, Projects, Sorts and Limits), is ordered: each group is
/// then one query row's pairs. Keyless, non-unique-keyed (PostgreSQL's
/// Sort + GroupAggregate fixes no fold order within such a group),
/// undeclared, target-keyed, through-another-join, point-hull and non-KNN
/// averages keep the tolerance contract.
#[test]
fn only_query_keyed_averages_over_knn_pairs_are_ordered() {
    let ordered = CUGEO_GEOMETRY_CUDF_AVERAGE_ORDERED_FLOAT8;
    let tolerance = CUGEO_GEOMETRY_CUDF_AVERAGE_TOLERANCE_FLOAT8;
    let numeric = CUGEO_GEOMETRY_CUDF_AVERAGE_POSTGRES_NUMERIC_DIVISION;
    let knn = "FROM trip t JOIN building b ON ST_KNN(ST_GeomFromWKB(t.t_dropoffloc), \
               ST_GeomFromWKB(b.b_boundary), 3, FALSE)";
    let distance = "ST_Distance(ST_GeomFromWKB(b.b_boundary), ST_GeomFromWKB(t.t_dropoffloc))";
    for (sql, expected) in [
        // Renamed, swapped distance operands, another k and a declared
        // query-side key: ordered.
        (
            format!("SELECT t.t_tripkey AS who, AVG({distance}) AS m {knn} GROUP BY t.t_tripkey ORDER BY m ASC, who LIMIT 7"),
            vec![ordered],
        ),
        // A non-unique query-side key: tolerance.
        (
            format!("SELECT t.t_custkey AS who, AVG({distance}) AS m {knn} GROUP BY t.t_custkey ORDER BY m ASC, who LIMIT 7"),
            vec![tolerance],
        ),
        // The declared key plus another query-side key: still one query row
        // per group.
        (
            format!("SELECT t.t_tripkey, t.t_custkey, AVG({distance}) AS m {knn} GROUP BY t.t_tripkey, t.t_custkey ORDER BY m DESC, t.t_tripkey LIMIT 5"),
            vec![ordered],
        ),
        // A sorted, limited query side keeps one row per trip.
        (
            format!("SELECT t.t_tripkey, AVG({distance}) AS m FROM (SELECT * FROM trip ORDER BY t_tripkey LIMIT 1000) t \
                     JOIN building b ON ST_KNN(ST_GeomFromWKB(t.t_dropoffloc), ST_GeomFromWKB(b.b_boundary), 3, FALSE) \
                     GROUP BY t.t_tripkey ORDER BY m DESC, t.t_tripkey LIMIT 5"),
            vec![ordered],
        ),
        // A Float8 query-side value averaged per query row is ordered too;
        // a Decimal average keeps its exact numeric contract.
        (
            format!("SELECT t.t_tripkey, AVG(t.t_fare) AS f, AVG(ST_X(ST_GeomFromWKB(t.t_dropoffloc))) AS x, AVG({distance}) AS m {knn} GROUP BY t.t_tripkey ORDER BY m DESC, t.t_tripkey LIMIT 5"),
            vec![numeric, ordered, ordered],
        ),
        // A query-side WHERE (a Filter below the join) keeps the order.
        (
            format!("SELECT t.t_tripkey, AVG({distance}) AS m {knn} WHERE t.t_fare > 10 GROUP BY t.t_tripkey ORDER BY m DESC, t.t_tripkey LIMIT 5"),
            vec![ordered],
        ),
        // Keyless: one sequential chain buys nothing checked.
        (format!("SELECT AVG({distance}) AS m {knn}"), vec![tolerance]),
        // The query side is an equality join's pairs, whose order no stage
        // defines, even though the key is a query-side column.
        (
            format!("SELECT c.c_name, AVG({distance}) AS m FROM (trip t JOIN customer c ON t.t_custkey = c.c_custkey) \
                     JOIN building b ON ST_KNN(ST_GeomFromWKB(t.t_dropoffloc), ST_GeomFromWKB(b.b_boundary), 3, FALSE) \
                     GROUP BY c.c_name ORDER BY m DESC, c.c_name LIMIT 5"),
            vec![tolerance],
        ),
        (
            format!("SELECT t.t_tripkey, AVG({distance}) AS m FROM (trip t JOIN customer c ON t.t_custkey = c.c_custkey) \
                     JOIN building b ON ST_KNN(ST_GeomFromWKB(t.t_dropoffloc), ST_GeomFromWKB(b.b_boundary), 3, FALSE) \
                     GROUP BY t.t_tripkey ORDER BY m DESC, t.t_tripkey LIMIT 5"),
            vec![tolerance],
        ),
        // A target-side WHERE (a Filter below the join) keeps the order.
        (
            format!("SELECT t.t_tripkey, AVG({distance}) AS m {knn} WHERE b.b_buildingkey > 10 GROUP BY t.t_tripkey ORDER BY m DESC, t.t_tripkey LIMIT 5"),
            vec![ordered],
        ),
        // The target side is a top-k: its ties break by target geometry
        // row, which native defines for a TOP_K over a Read.
        (
            format!("SELECT t.t_tripkey, AVG({distance}) AS m FROM trip t \
                     JOIN (SELECT * FROM building ORDER BY b_buildingkey LIMIT 100) b \
                     ON ST_KNN(ST_GeomFromWKB(t.t_dropoffloc), ST_GeomFromWKB(b.b_boundary), 3, FALSE) \
                     GROUP BY t.t_tripkey ORDER BY m DESC, t.t_tripkey LIMIT 5"),
            vec![ordered],
        ),
        // An average inside a point-hull compound over KNN pairs.
        (
            format!("SELECT t.t_tripkey, ST_Area(ST_ConvexHull(ST_Collect(ARRAY_AGG(ST_GeomFromWKB(t.t_dropoffloc))))) AS a, \
                     AVG({distance}) AS m {knn} GROUP BY t.t_tripkey"),
            vec![tolerance],
        ),
        // Grouped by a target key.
        (
            format!("SELECT b.b_buildingkey, AVG({distance}) AS m {knn} GROUP BY b.b_buildingkey ORDER BY m DESC, b.b_buildingkey LIMIT 5"),
            vec![tolerance],
        ),
        // Not over KNN pairs.
        (
            "SELECT t.t_custkey, AVG(ST_X(ST_GeomFromWKB(t.t_pickuploc))) AS x FROM trip t GROUP BY t.t_custkey ORDER BY x DESC, t.t_custkey LIMIT 5".to_owned(),
            vec![tolerance],
        ),
    ] {
        let planned =
            planned_with_keys(&sql, EXTENDED, TRIP_KEY).unwrap_or_else(|e| panic!("{sql}: {e}"));
        assert!(
            matches!(planned.selection(), Selection::Stage(_)),
            "{sql}: {:?}",
            planned.selection()
        );
        assert_eq!(average_modes(&planned), expected, "{sql}");
    }
}

/// `ST_Distance(query, target)` over KNN pairs binds to the join's distance
/// column; a distance between other per-row operands of the pairs (here a
/// Point and the region target) is measured pair by pair.
#[test]
fn every_distance_executes_over_knn_pairs() {
    assert!(matches!(
        selection(KNN_AVG, EXTENDED),
        Ok(Selection::Stage(_))
    ));
    let other = KNN_AVG.replace(
        "AVG(ST_Distance(ST_GeomFromWKB(t.t_pickuploc)",
        "AVG(ST_Distance(ST_GeomFromWKB(t.t_dropoffloc)",
    );
    assert!(
        matches!(selection(&other, EXTENDED), Ok(Selection::Stage(_))),
        "{other}"
    );
}

/// Structural variants of Q12 select the same generic region under forced
/// generic (with fusion its KNN_JOIN carries demand terms:
/// `stage_select_knn_group_bound.rs`); a two-input WHERE conjunct stays a
/// FILTER over the pairs; a query-side one moves below the join.
#[test]
fn knn_variants_select_the_same_generic_region() {
    let region = [I::KnnJoin, I::Aggregate, I::TopK];
    let within = |selection: &Selection| {
        let observed = implementations(selection);
        let mut at = observed.iter();
        region.iter().all(|want| at.any(|got| got == want))
    };
    for sql in [
        KNN_AVG.to_owned(),
        KNN_AVG.replace(", 5, FALSE", ", 40, FALSE"),
        KNN_AVG.replace("LIMIT 100", "LIMIT 1000"),
        KNN_AVG.replace("d DESC", "d ASC"),
        KNN_AVG.replace("AVG(", "MAX("),
        KNN_AVG.replace("t_pickuploc", "t_dropoffloc"),
        KNN_AVG.replace(
            "GROUP BY",
            "WHERE t.t_fare > 10 AND t.t_custkey <> b.b_buildingkey GROUP BY",
        ),
    ] {
        let selected = selection(&sql, EXTENDED_GENERIC).unwrap_or_else(|e| panic!("{sql}: {e}"));
        assert!(within(&selected), "{sql}: {}", selected.summary());
    }
    let filtered = KNN_AVG.replace(
        "GROUP BY",
        "WHERE t.t_fare > 10 AND t.t_custkey <> b.b_buildingkey GROUP BY",
    );
    let plan = selection(&filtered, EXTENDED).unwrap();
    let observed = implementations(&plan);
    let knn = observed.iter().position(|i| *i == I::KnnJoin).unwrap();
    assert_eq!(observed[knn - 1], I::Filter, "{}", plan.summary());
    assert_eq!(observed[knn + 1], I::Filter, "{}", plan.summary());
}

/// Canonical Q5, with fusion and forced generic, selects the generic stages.
#[test]
fn canonical_q5_selects_an_equality_join_and_generic_geometry_operations() {
    for select in [EXTENDED, EXTENDED_GENERIC] {
        let selected = selection(&case_sql("q5"), select).unwrap();
        assert_eq!(
            implementations(&selected),
            [
                I::Read,
                I::Read,
                I::EquiJoin,
                I::Aggregate,
                I::Filter,
                I::Project,
                I::TopK,
                I::Result
            ]
        );
        let plan = selected.stage_plan().unwrap();
        let equi = &plan.stages[2];
        assert_eq!(equi.output_kind, StageOutputKind::Pairs);
        assert_eq!(equi.parameters["keys"], "int64");
        let hull = &plan.stages[3];
        assert_eq!(hull.output_kind, StageOutputKind::Groups);
        assert_eq!(hull.relations.len(), 1);
        assert_eq!(
            plan.input("trip").map(|d| (d.uniform(), d.streamed)),
            Some((Some(FamilyRequirement::Any), true))
        );
        assert_eq!(
            plan.input("customer").map(|d| (d.uniform(), d.streamed)),
            Some((None, false))
        );
    }
}

#[test]
fn hull_and_equality_variants_are_claimed_by_operation() {
    let hull = "ST_Area(ST_ConvexHull(ST_Collect(ARRAY_AGG(ST_GeomFromWKB(t.t_pickuploc)))))";
    for sql in [
        // No join, no HAVING, ascending.
        format!("SELECT t.t_vehiclekey, {hull} AS a FROM trip t GROUP BY t.t_vehiclekey ORDER BY a ASC, t.t_vehiclekey LIMIT 5"),
        // Keyless: a scalar hull.
        format!("SELECT {hull} AS a FROM trip t"),
        // One hull area read twice, and read by a HAVING written out or
        // through the output alias.
        format!("SELECT t.t_vehiclekey, {hull} AS a, {hull} AS b FROM trip t GROUP BY t.t_vehiclekey"),
        format!("SELECT t.t_vehiclekey, {hull} AS a FROM trip t GROUP BY t.t_vehiclekey HAVING {hull} > 0"),
        format!("SELECT t.t_vehiclekey, {hull} AS a FROM trip t GROUP BY t.t_vehiclekey HAVING a > 0 ORDER BY a DESC, t.t_vehiclekey LIMIT 5"),
        // A residual, another aggregate and a HAVING over it.
        format!("SELECT d.d_name, {hull} AS a, AVG(t.t_fare) AS f FROM trip t JOIN driver d \
                     ON t.t_driverkey = d.d_driverkey AND t.t_tripkey > d.d_driverkey \
                     GROUP BY d.d_name HAVING COUNT(*) > 2 ORDER BY a DESC, d.d_name LIMIT 9"),
    ] {
        for select in [EXTENDED, EXTENDED_GENERIC] {
            let selected = selection(&sql, select).unwrap_or_else(|e| panic!("{sql}: {e}"));
            assert!(implementations(&selected).contains(&I::Aggregate), "{sql}");
            assert!(implementations(&selected).iter().all(|i| !i.is_fused()), "{sql}");
        }
    }
    // A Text key between two non-trip tables.
    let text = selection(
        "SELECT c.c_region, COUNT(*) AS n FROM customer c JOIN driver d ON c.c_name = d.d_name \
         GROUP BY c.c_region ORDER BY c.c_region",
        EXTENDED,
    )
    .unwrap();
    let equi = text
        .stage_plan()
        .unwrap()
        .stages
        .iter()
        .find(|s| s.implementation == I::EquiJoin)
        .unwrap_or_else(|| panic!("{}", text.summary()));
    assert_eq!(equi.parameters["keys"], "text");
    // A keyless AGGREGATE is exactly one row (SCALAR); its HAVING is a FILTER
    // of ROWS, which may drop that row.
    for (sql, having) in [
        (format!("SELECT {hull} AS a FROM trip t"), None),
        (
            format!("SELECT {hull} AS a FROM trip t WHERE t.t_tripkey < 0"),
            None,
        ),
        (
            format!("SELECT {hull} AS a FROM trip t HAVING COUNT(*) > 3"),
            Some(StageOutputKind::Rows),
        ),
    ] {
        let selected = selection(&sql, EXTENDED).unwrap();
        let stages = &selected.stage_plan().unwrap().stages;
        let kind_of = |implementation: I| {
            stages
                .iter()
                .find(|s| s.implementation == implementation)
                .map(|s| s.output_kind)
        };
        assert_eq!(
            kind_of(I::Aggregate),
            Some(StageOutputKind::Scalar),
            "{sql}: {}",
            selected.summary()
        );
        if having.is_some() {
            assert_eq!(kind_of(I::Filter), having, "{sql}: {}", selected.summary());
        }
    }
    // Other collection consumers and hull demand confined to HAVING remain admitted.
    let collected = "ST_Collect(ARRAY_AGG(ST_GeomFromWKB(t.t_pickuploc)))";
    for sql in [
        format!("SELECT t.t_vehiclekey FROM trip t GROUP BY t.t_vehiclekey HAVING {hull} > 0"),
        format!("SELECT t.t_vehiclekey, {hull} AS a FROM trip t GROUP BY t.t_vehiclekey HAVING ST_Area({collected}) > 0"),
        format!("SELECT t.t_vehiclekey, ST_Area({collected}) AS a FROM trip t GROUP BY t.t_vehiclekey"),
        format!("SELECT t.t_vehiclekey, {hull} AS a, ST_ConvexHull({collected}) AS h FROM trip t GROUP BY t.t_vehiclekey"),
    ] {
        for options in [EXTENDED, EXTENDED_GENERIC] {
            selection(&sql, options).unwrap_or_else(|e| panic!("{sql}: {e}"));
        }
    }
    // A LEFT equality join is the EQUI_JOIN that null-extends its unmatched
    // left rows.
    let left = "SELECT c.c_name, COUNT(*) AS n FROM customer c LEFT JOIN trip t \
                ON t.t_custkey = c.c_custkey GROUP BY c.c_name";
    match selection(left, EXTENDED) {
        Ok(Selection::Stage(plan)) => assert!(
            plan.stages.iter().any(|stage| {
                stage.implementation == I::EquiJoin
                    && stage.parameters.get("join").map(String::as_str) == Some("left")
            }),
            "{left}: {plan:?}"
        ),
        other => panic!("{left}: {other:?}"),
    }
    // A nullable IS NOT DISTINCT FROM key is a null-safe EQUI_JOIN key and
    // mixes with ordinary `=` keys, in INNER and LEFT joins.
    for (join, expected) in [("JOIN", "inner"), ("LEFT JOIN", "left")] {
        let sql = format!(
            "SELECT c.c_name, COUNT(*) AS n \
             FROM (SELECT c_name, c_custkey, \
                          CASE WHEN c_custkey > 9 THEN c_custkey END AS k FROM customer) c \
             {join} (SELECT t_custkey, \
                            CASE WHEN t_custkey > 9 THEN t_custkey END AS k FROM trip) t \
             ON t.k IS NOT DISTINCT FROM c.k \
             AND t.t_custkey = c.c_custkey GROUP BY c.c_name"
        );
        match selection(&sql, EXTENDED) {
            Ok(Selection::Stage(plan)) => assert!(
                plan.stages.iter().any(|stage| {
                    stage.implementation == I::EquiJoin
                        && stage.parameters.get("join").map(String::as_str) == Some(expected)
                        && stage.parameters.get("null_safe_keys").map(String::as_str) == Some("1")
                }),
                "{sql}: {plan:?}"
            ),
            other => panic!("{sql}: {other:?}"),
        }
    }
    // A join without a key is an EQUI_JOIN of every pair, kept where its
    // residual holds.
    let keyless = "SELECT c.c_name, COUNT(*) AS n FROM customer c JOIN trip t \
                   ON t.t_custkey < c.c_custkey GROUP BY c.c_name";
    match selection(keyless, EXTENDED) {
        Ok(Selection::Stage(plan)) => assert!(
            plan.stages.iter().any(|stage| {
                stage.implementation == I::EquiJoin
                    && stage.parameters.get("keys").map(String::as_str) == Some("none")
                    && stage.parameters.get("residuals").map(String::as_str) == Some("1")
            }),
            "{keyless}: {plan:?}"
        ),
        other => panic!("{keyless}: {other:?}"),
    }
}

/// The case-table forecast: which rejected
/// and routed cases the new vocabulary plans as stage programs, and which
/// still stop in the planner (with why).
#[test]
fn extended_vocabulary_case_forecast() {
    let staged = [
        "q12",
        "q12-p-k1",
        "q12-p-k10",
        "q12-p-limit10",
        "q12-p-limit1000",
        "q12-s-alias",
        "q12-s-inline",
        "q12-x-asc",
        "q12-x-dropoff",
        "q12-x-max",
        "q12-x-zone-target",
        "nv-idiom-dropoff-knn",
        "nv-empty-knn-no-probes",
        "nv-knn-dropoff-k3-avg",
        "nv-knn-k1-pickup-knn-count",
        "nv-knn-nearest-building-popularity",
        "nv-knn-trip-1nn-building-filtered",
        "nv-multi-pickup-zone-dropoff-knn",
        "nv-shape-knn-large-k",
        // Region-query KNN: planned; the query family is checked per chunk.
        "nv-knn-building-to-pickups-k10",
        "nv-knn-zone-to-building-k1",
        // A KNN self-join of one building column: both decodes discover.
        "nv-knn-building-self-k2",
        "q5",
        "q5-p-having-huge",
        "q5-p-having0",
        "q5-p-having10",
        "q5-p-limit10",
        "q5-s-comma-join",
        "q5-s-having-count",
        "q5-s-join-swap",
        "q5-x-asc",
        "q5-x-no-month",
        "q5-x-pickup",
        "nv-idiom-driver-monthly-hull",
        "nv-fn-driver-hull-area",
        "nv-fn-customer-region-extent",
        "nv-mix-customer-filter-pip",
        "nv-mix-customer-region-in-county",
        "nv-mix-vehicle-type-near-sedona",
        "nv-multi-cross-zone-by-driver-region",
        "nv-multi-customer-driver-zone",
    ];
    let mut failures = Vec::new();
    for id in staged {
        match selection(&case_sql(id), EXTENDED) {
            Ok(Selection::Stage(_)) => {}
            other => failures.push(format!("{id}: {other:?}")),
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A KNN join's roles are assumed evidence: the query is a Point side and
/// the target a region side only where nothing else decides them. A target
/// collected into a hull keeps its KNN role; declared Polygon queries or
/// Point targets plan the families they declare.
#[test]
fn knn_roles_yield_to_other_evidence() {
    let q12_pairs = "FROM trip t JOIN building b ON ST_KNN(ST_GeomFromWKB(t.t_pickuploc), \
                     ST_GeomFromWKB(b.b_boundary), 5, FALSE)";
    let sql = format!(
        "SELECT t.t_tripkey, ST_Area(ST_ConvexHull(ST_Collect(ARRAY_AGG(ST_GeomFromWKB(b.b_boundary))))) AS a \
         {q12_pairs} GROUP BY t.t_tripkey"
    );
    for select in [EXTENDED, EXTENDED_GENERIC] {
        let selected = selection(&sql, select).unwrap();
        let plan = selected.stage_plan().expect("a stage plan");
        assert_eq!(
            plan.input("building").map(|d| (d.uniform(), d.streamed)),
            Some((Some(FamilyRequirement::Region), false))
        );
    }
    let polygon = CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON;
    let point = CUGEO_GEOMETRY_CUDF_FAMILY_POINT;
    let selected = planned_with_hints(
        &case_sql("nv-knn-zone-to-building-k1"),
        EXTENDED,
        &[("zone", "z_boundary", polygon)],
    )
    .unwrap();
    assert_eq!(
        selected
            .selection()
            .stage_plan()
            .and_then(|plan| plan.input("zone"))
            .map(|d| d.uniform()),
        Some(Some(FamilyRequirement::Region))
    );
    let selected = planned_with_hints(
        &case_sql("nv-knn-building-to-pickups-k10"),
        EXTENDED,
        &[
            ("building", "b_boundary", polygon),
            ("trip", "t_pickuploc", point),
        ],
    )
    .unwrap();
    let plan = selected.selection().stage_plan().expect("a stage plan");
    assert_eq!(
        plan.input("trip").map(|d| (d.uniform(), d.streamed)),
        Some((Some(FamilyRequirement::Point), false))
    );
    assert_eq!(
        plan.input("building").map(|d| d.uniform()),
        Some(Some(FamilyRequirement::Region))
    );
    // Undeclared, the same query plans with the assumed roles: building is
    // the Point query and trip the resident region target, never streamed
    // (data that refutes a role replans the column with its family).
    let selected = selection(&case_sql("nv-knn-building-to-pickups-k10"), EXTENDED).unwrap();
    let plan = selected.stage_plan().expect("a stage plan");
    assert_eq!(
        plan.input("trip").map(|d| (d.uniform(), d.streamed)),
        Some((Some(FamilyRequirement::Region), false))
    );
    assert_eq!(
        plan.input("building").map(|d| (d.uniform(), d.streamed)),
        Some((Some(FamilyRequirement::Point), true))
    );
}

/// Declared families that agree with the KNN roles plan exactly as the
/// undeclared query does.
#[test]
fn declared_knn_families_that_agree_keep_the_roles() {
    let polygon = CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON;
    let point = CUGEO_GEOMETRY_CUDF_FAMILY_POINT;
    for hints in [
        vec![
            ("building", "b_boundary", polygon),
            ("trip", "t_pickuploc", point),
        ],
        vec![("building", "b_boundary", polygon)],
        vec![("trip", "t_pickuploc", point)],
    ] {
        let planned = planned_with_hints(&case_sql("q12"), EXTENDED, &hints).unwrap();
        let plan = planned.selection().stage_plan().expect("a stage plan");
        assert!(plan.stages.iter().any(|s| s.implementation == I::KnnJoin));
        assert_eq!(
            plan.input("trip").map(|d| (d.uniform(), d.streamed)),
            Some((Some(FamilyRequirement::Point), true)),
            "{hints:?}"
        );
        assert_eq!(
            plan.input("building").map(|d| (d.uniform(), d.streamed)),
            Some((Some(FamilyRequirement::Region), false)),
            "{hints:?}"
        );
        assert_eq!(
            average_modes(&planned),
            vec![CUGEO_GEOMETRY_CUDF_AVERAGE_ORDERED_FLOAT8]
        );
    }
}

/// A collected hull selects a plan for every declared member family.
/// Point evidence enables an optional strategy, never admission.
#[test]
fn collected_hulls_admit_non_point_declarations() {
    let sql = "SELECT z.z_region, ST_Area(ST_ConvexHull(ST_Collect(ARRAY_AGG(ST_GeomFromWKB(z.z_boundary))))) AS a \
               FROM zone z GROUP BY z.z_region";
    for select in [EXTENDED, EXTENDED_GENERIC] {
        for mask in [
            0,
            CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON,
            CUGEO_GEOMETRY_CUDF_FAMILY_LINESTRING,
            CUGEO_GEOMETRY_CUDF_FAMILY_POINT,
            CUGEO_GEOMETRY_CUDF_FAMILY_POINT | CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON,
        ] {
            let planned = planned_with_hints(sql, select, &[("zone", "z_boundary", mask)]).unwrap();
            let plan = planned.selection().stage_plan().unwrap();
            if select.fusion == Fusion::Disabled
                || mask & CUGEO_GEOMETRY_CUDF_FAMILY_POINT == 0 && mask != 0
            {
                assert!(
                    plan.stages.iter().any(|s| s.implementation == I::Aggregate),
                    "{plan:?}"
                );
            }
        }
    }
}

/// A KNN operand that is a per-row geometry expression over its own input
/// (a constructor, a centroid, through a projection or a WHERE) runs on
/// KNN_JOIN on either side, in the LATERAL and ST_KNN spellings, whichever
/// function computes it (a transform too: planning reads no cugeo-proj
/// build). The target's Read stays resident.
#[test]
fn knn_joins_claim_computed_per_row_operands() {
    let pickup = "ST_GeomFromWKB(t.t_pickuploc)";
    let boundary = "ST_GeomFromWKB(b.b_boundary)";
    let lateral = |query: &str, target: &str| {
        format!(
            "SELECT t.t_tripkey, n.b_buildingkey FROM trip t CROSS JOIN LATERAL \
             (SELECT b.b_buildingkey FROM building b ORDER BY {query} <-> {target} LIMIT 3) n"
        )
    };
    let knn = |query: &str, target: &str| {
        format!(
            "SELECT t.t_tripkey, b.b_buildingkey FROM trip t JOIN building b \
             ON ST_KNN({query}, {target}, 3, FALSE)"
        )
    };
    let centroid = "ST_Centroid(ST_GeomFromWKB(b.b_boundary))";
    let point = "ST_Point(t.t_fare, t.t_tip)";
    let mut sql = Vec::new();
    for (query, target) in [
        (pickup, centroid),
        (point, boundary),
        (point, centroid),
        ("ST_SetSRID(ST_Point(t.t_fare, t.t_tip), 4326)", boundary),
        (
            "ST_Transform(ST_GeomFromWKB(t.t_pickuploc, 4326), 32618)",
            "ST_Transform(ST_GeomFromWKB(b.b_boundary, 4326), 32618)",
        ),
    ] {
        sql.push(lateral(query, target));
        sql.push(knn(query, target));
    }
    // The distance from a computed query, or to a projected computed target,
    // is the pair distance.
    let swapped = format!("ST_Point(ST_Y({pickup}), ST_X({pickup}))");
    sql.push(format!(
        "SELECT t.t_tripkey, ST_Distance({swapped}, n.g) AS d FROM trip t CROSS JOIN LATERAL \
         (SELECT {boundary} AS g FROM building b ORDER BY {swapped} <-> {boundary} LIMIT 3) n"
    ));
    sql.push(format!(
        "SELECT t.t_tripkey, ST_Distance({pickup}, n.g) AS d FROM trip t CROSS JOIN LATERAL \
         (SELECT {centroid} AS g FROM building b ORDER BY {pickup} <-> {centroid} LIMIT 3) n"
    ));
    sql.push(
        "SELECT t.t_tripkey, n.b_buildingkey FROM trip t CROSS JOIN LATERAL \
         (SELECT c.b_buildingkey FROM (SELECT b_buildingkey, \
         ST_Centroid(ST_GeomFromWKB(b_boundary)) AS g FROM building WHERE b_buildingkey > 10) c \
         ORDER BY ST_GeomFromWKB(t.t_pickuploc) <-> c.g LIMIT 3) n"
            .to_owned(),
    );
    for sql in &sql {
        for select in [EXTENDED, EXTENDED_GENERIC] {
            let selected = selection(sql, select).unwrap_or_else(|e| panic!("{sql}: {e}"));
            assert!(
                implementations(&selected).contains(&I::KnnJoin),
                "{sql}: {}",
                selected.summary()
            );
            let plan = selected.stage_plan().expect("a stage plan");
            assert_eq!(
                plan.input("building").map(|d| d.streamed),
                Some(false),
                "{sql}"
            );
        }
    }
}

/// A KNN operand that is no per-row geometry of its input's Reads stays
/// refused as NotExecutable{KNN_JOIN}: a Point built from an Aggregate's
/// output, from a GROUP BY key or from a window function's output.
#[test]
fn knn_operands_over_aggregates_are_refused() {
    let lateral = |source: &str, point: &str| {
        format!(
            "SELECT n.b_buildingkey FROM ({source}) c CROSS JOIN LATERAL \
             (SELECT b.b_buildingkey FROM building b \
             ORDER BY {point} <-> ST_GeomFromWKB(b.b_boundary) LIMIT 3) n"
        )
    };
    for sql in [
        lateral(
            "SELECT t_custkey, AVG(t_fare) AS x, AVG(t_tip) AS y FROM trip GROUP BY t_custkey",
            "ST_Point(c.x, c.y)",
        ),
        lateral(
            "SELECT t_custkey FROM trip GROUP BY t_custkey",
            "ST_Point(c.t_custkey, c.t_custkey)",
        ),
        lateral(
            "SELECT t_custkey + 1 AS k FROM trip GROUP BY t_custkey + 1",
            "ST_Point(c.k, c.k)",
        ),
        lateral(
            "SELECT DISTINCT t_custkey FROM trip",
            "ST_Point(c.t_custkey, c.t_custkey)",
        ),
        lateral(
            "SELECT t_tripkey, SUM(t_fare) OVER (PARTITION BY t_custkey) AS x FROM trip",
            "ST_Point(c.x, c.x)",
        ),
    ] {
        for select in [EXTENDED, EXTENDED_GENERIC] {
            let error = planned(&sql, select).err().expect("refused");
            let refusal = cugeo_geometry_cases::select_refusal(&sql, &error);
            assert_eq!(
                (refusal.subject.as_str(), refusal.reason.as_str()),
                (
                    "KNN_JOIN",
                    "a KNN operand is not a per-row geometry of its input"
                ),
                "{sql}: {error}"
            );
        }
    }
}

/// One parameter read in the KNN operand and again in its projected
/// distance is one operand: the distance is the pair distance.
#[test]
fn knn_distance_over_a_parameterized_operand() {
    let point = "ST_Point(t.t_fare + $1, t.t_tip)";
    let sql = format!(
        "SELECT t.t_tripkey, ST_Distance({point}, n.g) AS d FROM trip t CROSS JOIN LATERAL \
         (SELECT ST_GeomFromWKB(b.b_boundary) AS g FROM building b \
         ORDER BY {point} <-> ST_GeomFromWKB(b.b_boundary) LIMIT 3) n"
    );
    for select in [EXTENDED, EXTENDED_GENERIC] {
        let mut catalog = catalog();
        catalog
            .parameters
            .insert(1, cugeo_geometry_plan::ValueType::float64(true));
        catalog.parameter_types.insert(
            1,
            cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "float8"),
        );
        let mut config = FileQueryConfig::new(catalog);
        config.select = select;
        let planned = plan_file_query(
            &sql,
            &config,
            &AnySource,
            CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] },
        )
        .unwrap_or_else(|error| panic!("{sql}: {error}"));
        cugeo_geometry_cases::assert_native_admits(&sql, &planned);
        assert!(
            implementations(planned.selection()).contains(&I::KnnJoin),
            "{sql}: {}",
            planned.selection().summary()
        );
    }
}
