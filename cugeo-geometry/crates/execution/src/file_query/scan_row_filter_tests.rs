// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::scan_filter::{scan_bbox_prunes_for_graph, scan_row_filters_for_graph};
use super::*;
use crate::grouped_request::{GroupedSourceCatalog, ProjectionRowFilter};
use crate::planning::physical::select::Selection;
use cugeo_geometry_plan::{
    BoundRelationKind, EvaluationDomain, FieldId, InputSchema, NullConversion, PairPolicy,
    RelationId, Shape, ValueType,
};
use cugeo_geometry_sql::{CompileOutcome, SqlCatalog, SqlTable};

pub(super) fn q2_catalog() -> SqlCatalog {
    let trip = InputSchema {
        name: "trip".into(),
        fields: vec![cugeo_geometry_plan::Field {
            id: FieldId(1),
            name: "t_pickuploc".into(),
            value_type: ValueType::binary(false),
        }],
        shape: Shape::Relation,
        row_domain: "trip-rows".into(),
        active_geometry: None,
        host: None,
    };
    let zone = InputSchema {
        name: "zone".into(),
        fields: vec![
            cugeo_geometry_plan::Field {
                id: FieldId(2),
                name: "z_name".into(),
                value_type: ValueType::text(false),
            },
            cugeo_geometry_plan::Field {
                id: FieldId(3),
                name: "z_boundary".into(),
                value_type: ValueType::binary(true),
            },
        ],
        shape: Shape::Relation,
        row_domain: "zone-rows".into(),
        active_geometry: None,
        host: None,
    };
    SqlCatalog {
        tables: [trip, zone]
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
                geometry_typmods: Default::default(),
            })
            .collect(),
        ..SqlCatalog::default()
    }
}

fn q2_graph() -> cugeo_geometry_plan::PlanGraph {
    let catalog = q2_catalog();
    let sql = "SELECT COUNT(*) AS n FROM trip t WHERE ST_Intersects(ST_GeomFromWKB(t.t_pickuploc), (SELECT ST_GeomFromWKB(z.z_boundary) FROM zone z WHERE z.z_name = 'Coconino County' LIMIT 1))";
    match cugeo_geometry_sql::compile(sql, &catalog, &SqlLimits::default()) {
        CompileOutcome::Compiled(compiled) => compiled.plan.graph().clone(),
        other => panic!("Q2 shape did not compile: {other:?}"),
    }
}

fn zone_read_and_filter(graph: &cugeo_geometry_plan::PlanGraph) -> (RelationId, RelationId) {
    let read = graph
            .relations
            .iter()
            .find(|relation| {
                matches!(&relation.kind, BoundRelationKind::Read { input, .. } if input == "zone")
            })
            .unwrap()
            .id;
    let filter = graph
            .relations
            .iter()
            .find(|relation| {
                matches!(relation.kind, BoundRelationKind::Filter { input, .. } if input == read)
            })
            .unwrap()
            .id;
    (read, filter)
}

pub(super) struct AnySource;

impl GroupedSourceCatalog for AnySource {
    type Source = ();

    fn resolve(&self, _relation: &crate::data::InputId) -> Option<()> {
        Some(())
    }
}

#[test]
fn shared_relations_plan_as_stage_programs() {
    // A stage program evaluates a shared stage once for every consumer.
    let config = FileQueryConfig::new(q2_catalog());
    let digest = CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] };
    let plan = |sql: &str| plan_file_query(sql, &config, &AnySource, digest);
    // A CTE referenced twice is one shared relation with two consumers.
    let staged = "WITH r AS (SELECT ST_GeomFromWKB(z.z_boundary) AS g FROM zone z LIMIT 1) \
                      SELECT COUNT(*) AS n FROM trip t, r \
                      WHERE ST_Intersects(ST_GeomFromWKB(t.t_pickuploc), (SELECT g FROM r))";
    let planned = plan(staged).expect("the stage route admits a shared relation");
    assert!(matches!(planned.selection(), Selection::Stage(_)));
    // An equality self-join of a CTE is an EQUI_JOIN stage program.
    let equi = "WITH r AS (SELECT z.z_name AS k FROM zone z) \
                    SELECT COUNT(*) AS n FROM r a JOIN r b ON a.k = b.k";
    let planned = plan(equi).expect("the stage route admits a shared relation");
    assert!(matches!(planned.selection(), Selection::Stage(_)));
    // A join with no equality key pairs every row with every row.
    for keyless in [
        "SELECT COUNT(*) AS n FROM zone a JOIN zone b ON a.z_name <> b.z_name",
        "SELECT a.z_name, b.z_name FROM zone a CROSS JOIN zone b",
        "SELECT a.z_name, b.z_name FROM zone a, zone b",
    ] {
        let planned = plan(keyless).expect("a keyless join is an EQUI_JOIN stage program");
        assert!(
            matches!(planned.selection(), Selection::Stage(_)),
            "{keyless}"
        );
    }
}

/// Plans no stage implementation executes are refused at physical
/// lowering with the operation that refused and why; there is no other
/// route to fall through to.
#[test]
fn plans_outside_the_stage_vocabulary_name_the_refusing_operation() {
    let config = FileQueryConfig::new(q2_catalog());
    let digest = CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] };
    for (sql, subject, reason) in [
        (
            "SELECT ST_Contains(ST_GeomFromText('POLYGON((0 0,10 0,10 10,0 10,0 0))'), \
                 ST_MakeLine(ST_GeomFromText('POINT(3 4)'), \
                 ST_GeomFromText('POINT(3 4)'))) AS hit FROM zone",
            "spatial:contains",
            "needs one per-row operand and one constant operand, or two per-row operands",
        ),
        (
            "SELECT 12345678901234567890.5 AS v FROM zone",
            "LITERAL",
            "a Decimal constant whose unscaled coefficient is outside \
                 signed 64 bits has no stage encoding",
        ),
    ] {
        let error = plan_file_query(sql, &config, &AnySource, digest)
            .err()
            .unwrap_or_else(|| panic!("{sql} planned"));
        assert_eq!(error.stage(), FileQueryStage::PhysicalLowering, "{sql}");
        assert_eq!(error.layer(), RejectionLayer::Planner, "{sql}");
        let refusal = error.select_refusal().expect("a Select refusal");
        assert_eq!(refusal.subject, subject, "{sql}");
        assert_eq!(refusal.reason, reason, "{sql}");
    }
}

/// The entry of `map` for the one Read of `input` in `graph`.
fn of_input<'a, T>(
    graph: &cugeo_geometry_plan::PlanGraph,
    map: &'a std::collections::BTreeMap<RelationId, T>,
    input: &str,
) -> Option<&'a T> {
    let mut reads = graph.relations.iter().filter(
        |relation| matches!(&relation.kind, BoundRelationKind::Read { input: name, .. } if name == input),
    );
    let read = reads.next().expect("a Read of the input");
    assert!(reads.next().is_none(), "one Read of {input}");
    map.get(&read.id)
}

fn compile_graph(sql: &str) -> cugeo_geometry_plan::PlanGraph {
    match cugeo_geometry_sql::compile(sql, &q2_catalog(), &SqlLimits::default()) {
        CompileOutcome::Compiled(compiled) => compiled.plan.graph().clone(),
        other => panic!("{sql} did not compile: {other:?}"),
    }
}

/// Exercise envelope and demand proofs under the declared ISO WKB assurance.
fn bbox_prunes_with_known_crs(
    graph: &cugeo_geometry_plan::PlanGraph,
) -> std::collections::BTreeMap<RelationId, crate::grouped_request::ProjectionBboxPrune> {
    scan_bbox_prunes_for_graph(graph, |_, _| Some(0))
}

#[test]
fn an_unknown_crs_bbox_implication_does_not_authorize_skipping_rows() {
    for condition in [
        "ST_Intersects(ST_GeomFromWKB(z_boundary), ST_GeomFromText('POINT(0 0)'))",
        "ST_DWithin(ST_GeomFromWKB(z_boundary), ST_GeomFromText('POINT(0 0)'), 1.0)",
        "z_name = 'keep' AND ST_DWithin(ST_GeomFromWKB(z_boundary), ST_GeomFromText('POINT(0 0)'), 1.0)",
    ] {
        let graph = compile_graph(&format!("SELECT z_name FROM zone WHERE {condition}"));
        assert!(of_input(&graph, &bbox_prunes_with_known_crs(&graph), "zone").is_some());
        assert!(scan_bbox_prunes_for_graph(&graph, |_, _| None).is_empty(), "{condition}");
        assert!(scan_bbox_prunes_for_graph(&graph, |_, _| Some(4326)).is_empty(), "{condition}");
    }
}

fn assert_envelope_near(actual: [f64; 4], expected: [f64; 4]) {
    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        // Never narrower than the exact envelope, and only a relative
        // rounding margin wider.
        if index < 2 {
            assert!(*actual <= expected, "{actual} > {expected}");
        } else {
            assert!(*actual >= expected, "{actual} < {expected}");
        }
        assert!((actual - expected).abs() <= 1e-9, "{actual} vs {expected}");
    }
}

#[test]
fn dwithin_a_literal_point_prunes_by_the_expanded_point() {
    let graph = compile_graph(
        "SELECT t.t_pickuploc FROM trip t WHERE ST_DWithin(ST_GeomFromWKB(t.t_pickuploc), \
             ST_GeomFromText('POINT (-111.7610 34.8697)'), 0.45)",
    );
    let prunes = bbox_prunes_with_known_crs(&graph);
    let prune = of_input(&graph, &prunes, "trip").expect("Q1-shaped DWithin plans a prune");
    assert_eq!(prune.field(), FieldId(1));
    assert_envelope_near(
        prune.envelope(),
        [
            -111.7610 - 0.45,
            34.8697 - 0.45,
            -111.7610 + 0.45,
            34.8697 + 0.45,
        ],
    );
    // The prune is never a scan filter: the exact predicate still runs.
    assert!(of_input(&graph, &scan_row_filters_for_graph(&graph), "trip").is_none());
}

#[test]
fn topological_predicates_prune_by_the_literal_box_in_either_order() {
    let polygon = "POLYGON((-112.2110 34.4197, -111.3110 34.4197, -111.3110 35.3197, \
                       -112.2110 35.3197, -112.2110 34.4197))";
    let expected = [-112.2110, 34.4197, -111.3110, 35.3197];
    for predicate in [
        format!("ST_Intersects(ST_GeomFromText('{polygon}'), ST_GeomFromWKB(z.z_boundary))"),
        format!("ST_Intersects(ST_GeomFromWKB(z.z_boundary), ST_GeomFromText('{polygon}'))"),
        format!("ST_Within(ST_GeomFromWKB(z.z_boundary), ST_GeomFromText('{polygon}'))"),
        format!("ST_Within(ST_GeomFromText('{polygon}'), ST_GeomFromWKB(z.z_boundary))"),
        format!("ST_Contains(ST_GeomFromText('{polygon}'), ST_GeomFromWKB(z.z_boundary))"),
        format!("ST_Contains(ST_GeomFromWKB(z.z_boundary), ST_GeomFromText('{polygon}'))"),
        format!("ST_Covers(ST_GeomFromText('{polygon}'), ST_GeomFromWKB(z.z_boundary))"),
        format!("ST_Covers(ST_GeomFromWKB(z.z_boundary), ST_GeomFromText('{polygon}'))"),
        format!("ST_CoveredBy(ST_GeomFromWKB(z.z_boundary), ST_GeomFromText('{polygon}'))"),
        format!("ST_CoveredBy(ST_GeomFromText('{polygon}'), ST_GeomFromWKB(z.z_boundary))"),
        format!("ST_Touches(ST_GeomFromWKB(z.z_boundary), ST_GeomFromText('{polygon}'))"),
        format!("ST_Touches(ST_GeomFromText('{polygon}'), ST_GeomFromWKB(z.z_boundary))"),
        // A conjunct of an AND prunes; the text equality is then not an
        // exact scan filter.
        format!(
            "z.z_name = 'Coconino County' AND \
                 ST_Intersects(ST_GeomFromWKB(z.z_boundary), ST_GeomFromText('{polygon}'))"
        ),
    ] {
        let graph = compile_graph(&format!("SELECT z.z_name FROM zone z WHERE {predicate}"));
        let prunes = bbox_prunes_with_known_crs(&graph);
        let prune = of_input(&graph, &prunes, "zone")
            .unwrap_or_else(|| panic!("{predicate} plans a prune"));
        assert_eq!(prune.field(), FieldId(3), "{predicate}");
        assert_envelope_near(prune.envelope(), expected);
    }
}

#[test]
fn additional_spatial_conjuncts_keep_the_complete_bbox_read() {
    // scan-pruning-demand.md: a second spatial conjunct needs its own
    // demanded-error application proof, even with a nonraising equality guard.
    let intersects = "ST_Intersects(ST_GeomFromWKB(z.z_boundary), \
        ST_GeomFromText('POLYGON((0 0, 10 0, 10 10, 0 10, 0 0))'))";
    let dwithin = "ST_DWithin(ST_GeomFromWKB(z.z_boundary), ST_GeomFromText('POINT (8 8)'), 1)";
    let guard = "z.z_name = 'keep'";
    for (predicate, expected) in [
        (intersects, [0.0, 0.0, 10.0, 10.0]),
        (dwithin, [7.0, 7.0, 9.0, 9.0]),
    ] {
        for condition in [
            predicate.to_owned(),
            format!("{guard} AND {predicate}"),
            format!("{predicate} AND {guard}"),
        ] {
            let graph = compile_graph(&format!("SELECT z.z_name FROM zone z WHERE {condition}"));
            let prunes = bbox_prunes_with_known_crs(&graph);
            assert_envelope_near(
                of_input(&graph, &prunes, "zone")
                    .expect(&condition)
                    .envelope(),
                expected,
            );
        }
    }
    let mut unsafe_conditions = Vec::new();
    for (first, second) in [(intersects, dwithin), (dwithin, intersects)] {
        for (condition, guarded) in [
            (format!("{first} AND {second}"), false),
            (format!("{guard} AND {first} AND {second}"), true),
            (format!("{first} AND {guard} AND {second}"), true),
            (format!("{first} AND {second} AND {guard}"), true),
        ] {
            let graph = compile_graph(&format!("SELECT z.z_name FROM zone z WHERE {condition}"));
            if !bbox_prunes_with_known_crs(&graph).is_empty() {
                unsafe_conditions.push(condition.clone());
            }
            let filters = scan_row_filters_for_graph(&graph);
            assert_eq!(
                of_input(&graph, &filters, "zone").is_some(),
                guarded,
                "{condition}"
            );
        }
    }
    assert!(
        unsafe_conditions.is_empty(),
        "unproved spatial siblings were pruned: {unsafe_conditions:?}"
    );
}

#[test]
fn predicates_that_do_not_imply_intersection_do_not_prune() {
    let point = "ST_GeomFromText('POINT (1 2)')";
    let mut compiled_count = 0;
    for predicate in [
        // Disjunction and negation can be TRUE for a disjoint geometry.
        format!("ST_Intersects(ST_GeomFromWKB(z.z_boundary), {point}) OR z.z_name = 'x'"),
        format!("NOT ST_Intersects(ST_GeomFromWKB(z.z_boundary), {point})"),
        // A non-literal distance or operand.
        format!("ST_DWithin(ST_GeomFromWKB(z.z_boundary), {point}, $1::float8)"),
        "ST_Intersects(ST_GeomFromWKB(z.z_boundary), ST_GeomFromWKB(z.z_boundary))".into(),
        // Distance is not a predicate.
        format!("ST_Distance(ST_GeomFromWKB(z.z_boundary), {point}) < 1"),
    ] {
        let sql = format!("SELECT z.z_name FROM zone z WHERE {predicate}");
        let graph = match cugeo_geometry_sql::compile(&sql, &q2_catalog(), &SqlLimits::default()) {
            CompileOutcome::Compiled(compiled) => compiled.plan.graph().clone(),
            _ => continue,
        };
        compiled_count += 1;
        assert!(
            of_input(&graph, &bbox_prunes_with_known_crs(&graph), "zone").is_none(),
            "{predicate} must not prune"
        );
    }
    // Every shape above is admitted by the SQL frontend; none is vacuous.
    assert_eq!(compiled_count, 5);
}

#[test]
fn a_read_observed_outside_its_filter_is_not_pruned() {
    // Q2's trip read feeds the spatial count directly, not a Filter over
    // a literal, and its zone read is filtered by text only.
    let graph = q2_graph();
    assert!(bbox_prunes_with_known_crs(&graph).is_empty());
    // A read consumed by a Filter and an Evaluate root is observed
    // unfiltered.
    let mut graph = compile_graph(
        "SELECT z.z_name FROM zone z WHERE \
             ST_Intersects(ST_GeomFromWKB(z.z_boundary), ST_GeomFromText('POINT (1 2)'))",
    );
    assert!(of_input(&graph, &bbox_prunes_with_known_crs(&graph), "zone").is_some());
    let read = graph
        .relations
        .iter()
        .find(|relation| matches!(relation.kind, BoundRelationKind::Read { .. }))
        .unwrap()
        .id;
    let expression = graph.expressions[0].id;
    graph.root = cugeo_geometry_plan::BoundRoot::Evaluate {
        expression,
        domain: EvaluationDomain::Rows { relation: read },
        nulls: NullConversion::Preserve,
    };
    assert!(of_input(&graph, &bbox_prunes_with_known_crs(&graph), "zone").is_none());
}

#[test]
fn relation_root_pushes_the_sole_text_equality_filter() {
    let graph = q2_graph();
    let filters = scan_row_filters_for_graph(&graph);
    assert_eq!(
        of_input(&graph, &filters, "zone"),
        Some(&ProjectionRowFilter::text_equal(
            FieldId(2),
            "Coconino County".into()
        ))
    );
    assert!(of_input(&graph, &filters, "trip").is_none());
}

#[test]
fn a_text_equality_conjunct_pushes_beside_other_conjuncts() {
    // The first text equality of the AND chain, wherever it is written;
    // the Filter still evaluates every conjunct over the rows read.
    for sql in [
        "SELECT z_name FROM zone WHERE ST_IsEmpty(ST_GeomFromWKB(z_boundary)) \
             AND z_name = 'Coconino County' AND z_name <> 'x'",
        "SELECT z_name FROM zone WHERE 'Coconino County' = z_name \
             AND (z_name = 'y' OR z_name = 'z')",
        "SELECT z_name FROM zone WHERE z_name = 'Coconino County' \
             AND z_name = 'later'",
        "SELECT z_name FROM zone WHERE ST_IsEmpty(ST_GeomFromWKB(z_boundary)) \
             AND (z_name = 'Coconino County' AND z_name = 'later')",
    ] {
        let graph = compile_graph(sql);
        let filters = scan_row_filters_for_graph(&graph);
        assert_eq!(
            of_input(&graph, &filters, "zone"),
            Some(&ProjectionRowFilter::text_equal(
                FieldId(2),
                "Coconino County".into()
            )),
            "{sql}"
        );
    }
    // An equality under OR does not imply the condition.
    let graph = compile_graph("SELECT z_name FROM zone WHERE z_name = 'a' OR z_name = 'b'");
    assert!(scan_row_filters_for_graph(&graph).is_empty());

    let graph = compile_graph(
        "SELECT z_name FROM zone WHERE z_name = 'discarded' \
         AND ST_Intersects(ST_GeomFromWKB(z_boundary), ST_GeomFromText('POINT(0 0)')) \
         AND z_name = 'Coconino County'",
    );
    assert!(of_input(&graph, &bbox_prunes_with_known_crs(&graph), "zone").is_some());
    let discarded = graph
        .expressions
        .iter()
        .find(|value| {
            matches!(&value.kind, cugeo_geometry_plan::BoundExprKind::Literal {
                value: cugeo_geometry_plan::Literal::Text(text)
            } if text == "discarded")
        })
        .unwrap()
        .id;
    let equality = graph
        .expressions
        .iter()
        .find(|value| {
            matches!(&value.kind, cugeo_geometry_plan::BoundExprKind::Call {
                operation: cugeo_geometry_plan::catalog::Operation::Equal, arguments, ..
            } if arguments.contains(&discarded))
        })
        .unwrap()
        .id;
    for domain in [
        None,
        Some(EvaluationDomain::Scalar),
        Some(EvaluationDomain::Rows {
            relation: RelationId(u32::MAX),
        }),
    ] {
        let mut invalid = graph.clone();
        if let Some(domain) = domain {
            invalid
                .expressions
                .iter_mut()
                .find(|value| value.id == equality)
                .unwrap()
                .domain = domain;
        } else {
            invalid.expressions.retain(|value| value.id != equality);
        }
        assert_eq!(
            of_input(&invalid, &scan_row_filters_for_graph(&invalid), "zone"),
            Some(&ProjectionRowFilter::text_equal(
                FieldId(2),
                "Coconino County".into()
            ))
        );
        assert!(of_input(&invalid, &bbox_prunes_with_known_crs(&invalid), "zone").is_none());
    }
}

#[test]
fn evaluate_root_observing_the_read_fails_closed() {
    let mut graph = q2_graph();
    let (read, filter) = zone_read_and_filter(&graph);
    let expression = graph.expressions[0].id;
    // A Pair-domain Evaluate root reads the unfiltered zone rows directly
    // while Filter(read) feeds the other side: pushdown would change it.
    graph.root = cugeo_geometry_plan::BoundRoot::Evaluate {
        expression,
        domain: EvaluationDomain::Pair {
            left: Some(read),
            right: Some(filter),
            policy: PairPolicy::Positional,
        },
        nulls: NullConversion::Preserve,
    };
    assert!(of_input(&graph, &scan_row_filters_for_graph(&graph), "zone").is_none());

    // An Evaluate root that only observes the filtered side does not
    // observe the unfiltered read domain.
    graph.root = cugeo_geometry_plan::BoundRoot::Evaluate {
        expression,
        domain: EvaluationDomain::Rows { relation: filter },
        nulls: NullConversion::Preserve,
    };
    assert!(of_input(&graph, &scan_row_filters_for_graph(&graph), "zone").is_some());
}

/// A table with a nullable Int32 key `k32` (field 11), a nullable Int64 key
/// `k64` (field 12), a Float64 `f` (field 13) and a WKB column `pt` (field 14).
fn keyed_graph(sql: &str) -> Option<cugeo_geometry_plan::PlanGraph> {
    let fields = [
        ("k32", ValueType::int32(true)),
        ("k64", ValueType::int64(true)),
        ("f", ValueType::float64(true)),
        ("pt", ValueType::binary(true)),
    ];
    let declaration = InputSchema {
        name: "keyed".into(),
        fields: fields
            .into_iter()
            .zip(11..)
            .map(|((name, value_type), id)| cugeo_geometry_plan::Field {
                id: FieldId(id),
                name: name.into(),
                value_type,
            })
            .collect(),
        shape: Shape::Relation,
        row_domain: "keyed-rows".into(),
        active_geometry: None,
        host: None,
    };
    let catalog = SqlCatalog {
        tables: vec![SqlTable {
            schema: "public".into(),
            name: "keyed".into(),
            source_types: cugeo_geometry_sql::SqlSourceProfile {
                text: cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "text"),
                geometry: cugeo_geometry_sql::SqlTypeKey::new("public", "geometry"),
            }
            .fields(&declaration.fields),
            declaration,
            plain_relation: true,
            geometry_typmods: Default::default(),
        }],
        ..SqlCatalog::default()
    };
    match cugeo_geometry_sql::compile(sql, &catalog, &SqlLimits::default()) {
        CompileOutcome::Compiled(compiled) => Some(compiled.plan.graph().clone()),
        _ => None,
    }
}

#[test]
fn an_integer_equality_pushes_for_each_width_and_operand_order() {
    for (predicate, field, literal) in [
        ("k64 = 7", 12, 7),
        ("7 = k64", 12, 7),
        ("k32 = 7", 11, 7),
        ("-3 = k32", 11, -3),
        ("k64 = 5000000000", 12, 5_000_000_000),
        ("5000000000 = k64", 12, 5_000_000_000),
        // An Int32 key widened to int64: no Int32 row equals the literal,
        // and the scan reads none.
        ("k32 = 5000000000", 11, 5_000_000_000),
        ("k64 = -9223372036854775808", 12, i64::MIN),
        ("9223372036854775807 = k64", 12, i64::MAX),
        // The first literal equality of an AND chain, wherever it is
        // written; the Filter still evaluates every conjunct.
        (
            "ST_IsEmpty(ST_GeomFromWKB(pt)) AND k32 = 4 AND k64 = 9",
            11,
            4,
        ),
    ] {
        let sql = format!("SELECT k64 FROM keyed WHERE {predicate}");
        let graph = keyed_graph(&sql).unwrap_or_else(|| panic!("{sql} compiles"));
        assert_eq!(
            of_input(&graph, &scan_row_filters_for_graph(&graph), "keyed"),
            Some(&ProjectionRowFilter::integer_equal(FieldId(field), literal)),
            "{sql}"
        );
    }
}

#[test]
fn integer_comparisons_other_than_literal_equality_are_not_pushed() {
    let mut compiled_count = 0;
    for predicate in [
        // Another comparison.
        "k64 < 7",
        "k64 <> 7",
        "k64 >= 7",
        "NOT (k64 = 7)",
        // An equality under OR does not imply the condition.
        "k64 = 7 OR k64 = 8",
        // A non-literal operand.
        "k64 = k32",
        "k64 + 1 = 8",
        // A conversion that changes the comparison's meaning.
        "CAST(k64 AS float8) = 7",
        "f = 7",
        // NULL equals nothing; the Filter alone rejects every row.
        "k64 = NULL",
    ] {
        let sql = format!("SELECT k64 FROM keyed WHERE {predicate}");
        let Some(graph) = keyed_graph(&sql) else {
            continue;
        };
        compiled_count += 1;
        assert!(
            scan_row_filters_for_graph(&graph).is_empty(),
            "{predicate} must not push"
        );
    }
    // Every shape above is admitted by the SQL frontend; none is vacuous.
    assert_eq!(compiled_count, 10);
}

#[test]
fn integer_literals_reach_the_scan_unchanged_with_the_unsigned_flag_clear() {
    // The planner's integer literals are signed 64-bit values: each reaches
    // the native read as written, on either side and against either width,
    // with the unsigned flag clear. A literal outside an Int32 key's range is
    // not narrowed; the read keeps no row for it.
    for (predicate, literal) in [
        ("k64 = 9223372036854775807", i64::MAX),
        ("-9223372036854775808 = k64", i64::MIN),
        ("k64 = -1", -1),
        ("-1 = k32", -1),
        ("k32 = 2147483648", 2_147_483_648),
        ("-2147483649 = k32", -2_147_483_649),
        ("k32 = 4294967295", 4_294_967_295),
    ] {
        let sql = format!("SELECT k64 FROM keyed WHERE {predicate}");
        let graph = keyed_graph(&sql).unwrap_or_else(|| panic!("{sql} compiles"));
        let filters = scan_row_filters_for_graph(&graph);
        let filter = of_input(&graph, &filters, "keyed");
        assert_eq!(
            crate::native_grouped_request::row_filter_operands(filter),
            crate::native_grouped_request::RowFilterOperands {
                kind: crate::data::c_abi::CUGEO_GEOMETRY_CUDF_PARQUET_ROW_FILTER_INTEGER_EQUAL,
                text: &[],
                integer_literal: literal,
                integer_literal_unsigned: 0,
            },
            "{sql}"
        );
    }
    let text = ProjectionRowFilter::text_equal(FieldId(2), "Manhattan".into());
    assert_eq!(
        crate::native_grouped_request::row_filter_operands(Some(&text)),
        crate::native_grouped_request::RowFilterOperands {
            kind: crate::data::c_abi::CUGEO_GEOMETRY_CUDF_PARQUET_ROW_FILTER_TEXT_EQUAL,
            text: b"Manhattan",
            integer_literal: 0,
            integer_literal_unsigned: 0,
        }
    );
    assert_eq!(
        crate::native_grouped_request::row_filter_operands(None),
        crate::native_grouped_request::RowFilterOperands {
            kind: crate::data::c_abi::CUGEO_GEOMETRY_CUDF_PARQUET_ROW_FILTER_NONE,
            text: &[],
            integer_literal: 0,
            integer_literal_unsigned: 0,
        }
    );
}

#[test]
fn integer_literals_beyond_int64_are_numeric_and_not_pushed() {
    // SQL types an integer constant outside int64 as NUMERIC, so the
    // comparison is a numeric one and the Filter alone evaluates it.
    let mut compiled_count = 0;
    for predicate in [
        "k64 = 9223372036854775808",
        "9223372036854775808 = k64",
        "k64 = 18446744073709551615",
        "-9223372036854775809 = k64",
        "k32 = 9223372036854775808",
    ] {
        let sql = format!("SELECT k64 FROM keyed WHERE {predicate}");
        let Some(graph) = keyed_graph(&sql) else {
            continue;
        };
        compiled_count += 1;
        assert!(
            scan_row_filters_for_graph(&graph).is_empty(),
            "{predicate} must not push"
        );
    }
    assert_eq!(compiled_count, 5);
}

#[test]
fn equality_scan_preserves_guarded_integer_results_and_demanded_errors() {
    // scan-pruning-demand.md: a nonraising equality qual rejects NULL before
    // any raising residual, independent of written conjunct order.
    type Row = (Option<i64>, i64);
    let evaluate = |rows: Vec<Row>, guard: i64| -> Result<Vec<(i64, i64, i64)>, ()> {
        rows.into_iter()
            .filter(|(key, ..)| *key == Some(guard))
            .map(|(key, divisor)| {
                1_i64
                    .checked_div(divisor)
                    .map(|value| (key.unwrap(), divisor, value))
                    .ok_or(())
            })
            .collect()
    };
    for (guard, condition) in [7_i64, 5_000_000_000].into_iter().flat_map(|guard| {
        [
            (guard, format!("k64 = {guard} AND 1 / k32 > 0")),
            (guard, format!("1 / k32 > 0 AND {guard} = k64")),
        ]
    }) {
        let graph = keyed_graph(&format!(
            "SELECT k64, k32, 1 / k32 AS q FROM keyed WHERE {condition}"
        ))
        .unwrap();
        let filters = scan_row_filters_for_graph(&graph);
        let filter = of_input(&graph, &filters, "keyed").expect("equality guard is pushable");
        assert_eq!(filter.field(), FieldId(12));
        let crate::grouped_request::RowFilterLiteral::Integer(literal) = filter.literal() else {
            panic!("integer source needs an integer comparison");
        };
        for kept_divisor in [1, 0] {
            let rows = vec![
                (None, 0),
                (Some(guard - 1), 0),
                (Some(guard), kept_divisor),
                (Some(guard), kept_divisor),
            ];
            let scanned = rows
                .iter()
                .copied()
                .filter(|(key, ..)| *key == Some(*literal))
                .collect();
            let expected = evaluate(rows, guard);
            assert_eq!(
                evaluate(scanned, guard),
                expected,
                "{condition}, divisor {kept_divisor}"
            );
            assert_eq!(expected.is_err(), kept_divisor == 0);
        }
    }
}

#[test]
fn invalid_or_overflowing_radius_envelopes_keep_the_complete_read() {
    for (point, radius) in [
        ("POINT(0 0)", "-1.0"),
        ("POINT(0 0)", "'NaN'::float8"),
        ("POINT(0 0)", "'Infinity'::float8"),
        ("POINT(0 0)", "'-Infinity'::float8"),
        ("POINT(1e308 1e308)", "1e308"),
    ] {
        let graph = compile_graph(&format!(
            "SELECT t_pickuploc FROM trip WHERE ST_DWithin(\
             ST_GeomFromWKB(t_pickuploc), ST_GeomFromText('{point}'), {radius})"
        ));
        assert!(
            bbox_prunes_with_known_crs(&graph).is_empty(),
            "{point}, {radius}"
        );
    }
}

#[test]
fn dwithin_envelope_keeps_every_matching_point_occurrence() {
    // The independent model is Euclidean Point distance; it proves the
    // necessary box condition only, not permission to omit demanded checks.
    for radius in [0.0_f64, 1.0, 3.0] {
        for reversed in [false, true] {
            let operands = if reversed {
                "ST_GeomFromText('POINT(1 2)'), ST_GeomFromWKB(t_pickuploc)"
            } else {
                "ST_GeomFromWKB(t_pickuploc), ST_GeomFromText('POINT(1 2)')"
            };
            let graph = compile_graph(&format!(
                "SELECT t_pickuploc FROM trip WHERE ST_DWithin({operands}, {radius:.1})"
            ));
            let prunes = bbox_prunes_with_known_crs(&graph);
            let envelope = of_input(&graph, &prunes, "trip").unwrap().envelope();
            let rows = [
                (1, Some((1.0_f64, 2.0_f64))),
                (1, Some((1.0, 2.0))),
                (2, Some((1.0 + radius, 2.0))),
                (3, Some((1.0, 2.0 - radius))),
                (4, Some((1.0 + radius, 2.0 + radius))),
                (5, Some((100.0, 100.0))),
                (6, None),
            ];
            let exact = |row: &&(i32, Option<(f64, f64)>)| {
                row.1
                    .is_some_and(|(x, y)| (x - 1.0).hypot(y - 2.0) <= radius)
            };
            let expected: Vec<_> = rows.iter().filter(exact).copied().collect();
            let retained: Vec<_> = rows
                .iter()
                .filter(|row| {
                    row.1.is_some_and(|(x, y)| {
                        envelope[0] <= x && x <= envelope[2] && envelope[1] <= y && y <= envelope[3]
                    })
                })
                .filter(exact)
                .copied()
                .collect();
            assert_eq!(retained, expected, "radius {radius}, reversed {reversed}");
        }
    }
}

#[test]
fn shared_and_outer_preserved_reads_keep_their_unfiltered_domains() {
    // scan-pruning-demand.md: an ON predicate cannot remove unmatched rows
    // of the preserved side, and every consumer of a shared Read must agree.
    let outer = compile_graph(
        "SELECT t.t_pickuploc, z.z_name FROM trip t LEFT JOIN zone z ON \
         ST_DWithin(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromText('POINT(0 0)'), 1.0) \
         AND ST_Intersects(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary))",
    );
    assert!(of_input(&outer, &bbox_prunes_with_known_crs(&outer), "trip").is_none());
    let shared = compile_graph(
        "WITH r AS (SELECT * FROM zone) SELECT a.z_name, b.z_name FROM r a JOIN r b \
         ON a.z_name = b.z_name WHERE a.z_name = 'keep' AND \
         ST_Intersects(ST_GeomFromWKB(a.z_boundary), ST_GeomFromText('POINT(0 0)'))",
    );
    assert!(bbox_prunes_with_known_crs(&shared).is_empty());
    assert!(scan_row_filters_for_graph(&shared).is_empty());
}

#[test]
fn a_bbox_implication_does_not_discharge_raising_sibling_demand() {
    // The independent scan-pruning-demand capture raises 22012 for both
    // written orders of a division and either of these spatial predicates.
    for predicate in [
        "ST_DWithin(ST_GeomFromWKB(pt), ST_GeomFromText('POINT(0 0)'), 1.0)",
        "ST_Intersects(ST_GeomFromWKB(pt), ST_GeomFromText('POINT(0 0)'))",
    ] {
        for condition in [
            format!("1 / k64 > 0 AND {predicate}"),
            format!("{predicate} AND 1 / k64 > 0"),
        ] {
            let graph =
                keyed_graph(&format!("SELECT k32, k64 FROM keyed WHERE {condition}")).unwrap();
            assert!(bbox_prunes_with_known_crs(&graph).is_empty(), "{condition}");
        }
    }

    // The pinned stage oracle's dwithin_value_errors and topology_value_errors
    // retain radius and mixed-SRID errors for present operands, including EMPTY.
    let prunable = "ST_Intersects(ST_GeomFromWKB(z_boundary), ST_GeomFromText('POINT(5 5)'))";
    let mut unsafe_conditions = Vec::new();
    for sibling in [
        "ST_DWithin(ST_GeomFromWKB(z_boundary), ST_GeomFromText('POINT(0 0)'), -1.0)",
        "ST_Intersects(ST_GeomFromWKB(z_boundary), \
         ST_SetSRID(ST_GeomFromText('POINT(0 0)'), 4326))",
    ] {
        for condition in [
            format!("{sibling} AND {prunable}"),
            format!("{prunable} AND {sibling}"),
        ] {
            let graph = compile_graph(&format!("SELECT z_name FROM zone WHERE {condition}"));
            if !bbox_prunes_with_known_crs(&graph).is_empty() {
                unsafe_conditions.push(condition);
            }
        }
    }
    assert!(
        unsafe_conditions.is_empty(),
        "demanded radius or CRS checks were pruned: {unsafe_conditions:?}"
    );
}

#[test]
fn typed_geometry_does_not_supply_the_binary_decode_pruning_proof() {
    for srid in [None, Some("4326")] {
        let mut catalog = q2_catalog();
        let zone = &mut catalog.tables[1];
        let mut value_type =
            cugeo_geometry_plan::ValueType::geometry(cugeo_geometry_plan::Family::all(), true);
        if let (Some(srid), cugeo_geometry_plan::DataType::Geometry(geometry)) =
            (srid, &mut value_type.data)
        {
            let crs = geometry
                .properties
                .iter_mut()
                .find(|value| value.id == "spatial:crs")
                .unwrap();
            crs.value = cugeo_geometry_plan::PropertyState::Uniform(Some(
                cugeo_geometry_plan::PropertyValue::Crs(cugeo_geometry_plan::Crs::Opaque {
                    producer: "postgis:srid".into(),
                    identity: srid.into(),
                }),
            ));
        }
        zone.declaration.fields[1].value_type = value_type;
        zone.source_types = cugeo_geometry_sql::SqlSourceProfile {
            text: cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "text"),
            geometry: cugeo_geometry_sql::SqlTypeKey::new("public", "geometry"),
        }
        .fields(&zone.declaration.fields);
        let sql = "SELECT z_name FROM zone WHERE ST_Intersects(\
            ST_GeomFromWKB(z_boundary), ST_GeomFromText('POINT(0 0)'))";
        let graph = match cugeo_geometry_sql::compile(sql, &catalog, &SqlLimits::default()) {
            CompileOutcome::Compiled(compiled) => compiled.plan.graph().clone(),
            other => panic!("{sql}: {other:?}"),
        };
        // Geometry identity normalizes to a field, outside this Binary decode
        // proof. The pinned stage oracle retains mixed-SRID errors for
        // present operands, including EMPTY under Intersects.
        assert!(bbox_prunes_with_known_crs(&graph).is_empty());
    }
}
