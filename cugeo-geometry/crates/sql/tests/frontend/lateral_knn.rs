// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! PostgreSQL's LATERAL nearest-neighbor join: the admitted shape lowers to
//! the canonical `knn_join` that `ST_KNN` produces, with NULL and EMPTY
//! operands ranked last; other nearest-neighbor shapes are refused with their codes.

use cugeo_geometry_plan::catalog::Operation;
use cugeo_geometry_plan::{
    BoundExprKind, BoundRelationKind, CanonicalPlan, DataType, EvaluationDomain, Family,
    GeometryType, KnnAbsent, KnnDistanceMode, RelationId, ValueType,
};
use cugeo_geometry_sql::{
    compile, CompileOutcome, SqlCatalog, SqlCode, SqlColumnSchema, SqlLimits, SqlRelationSchema,
};

fn relation(name: &str, columns: impl IntoIterator<Item = SqlColumnSchema>) -> SqlRelationSchema {
    let columns: Vec<_> = columns.into_iter().collect();
    let mut source_types = cugeo_geometry_sql::SqlSourceProfile {
        text: cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "text"),
        geometry: cugeo_geometry_sql::SqlTypeKey::new("public", "geometry"),
    }
    .columns(&columns);
    for column in &columns {
        if matches!(column.value_type.data, DataType::Geography(_)) {
            source_types.insert(
                column.name.clone(),
                cugeo_geometry_sql::SqlTypeKey::new("public", "geography"),
            );
        }
    }
    SqlRelationSchema::new(
        "public",
        name,
        format!("local:{name}"),
        format!("local:{name}:rows"),
        columns,
        source_types,
    )
}

fn geometry(family: Family, absent: bool) -> ValueType {
    let mut value = ValueType::geometry([family], absent);
    if let DataType::Geometry(geometry) = &mut value.data {
        geometry.may_be_empty = absent;
    }
    value
}

/// `a(id, geom Point)`, `b(id, name, geom Polygon)`, `c(id, bid)`,
/// `r(id, geom Polygon)` and `g(id, geog)`; the geometry columns may hold
/// NULL and EMPTY values when `absent`.
fn catalog(absent: bool) -> SqlCatalog {
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([
            relation(
                "a",
                [
                    SqlColumnSchema::new("id", ValueType::int64(false)),
                    SqlColumnSchema::new("geom", geometry(Family::Point, absent)),
                ],
            ),
            relation(
                "b",
                [
                    SqlColumnSchema::new("id", ValueType::int64(false)),
                    SqlColumnSchema::new("name", ValueType::text(true)),
                    SqlColumnSchema::new("geom", geometry(Family::Polygon, absent)),
                ],
            ),
            relation(
                "c",
                [
                    SqlColumnSchema::new("id", ValueType::int64(false)),
                    SqlColumnSchema::new("bid", ValueType::int64(false)),
                ],
            ),
            relation(
                "r",
                [
                    SqlColumnSchema::new("id", ValueType::int64(false)),
                    SqlColumnSchema::new("geom", geometry(Family::Polygon, absent)),
                ],
            ),
            relation(
                "g",
                [
                    SqlColumnSchema::new("id", ValueType::int64(false)),
                    SqlColumnSchema::new(
                        "geog",
                        ValueType {
                            data: DataType::Geography(GeometryType::planar([Family::Point])),
                            nullable: true,
                        },
                    ),
                ],
            ),
        ])
        .unwrap();
    catalog
}

fn plan(sql: &str, catalog: &SqlCatalog) -> CanonicalPlan {
    match compile(sql, catalog, &SqlLimits::default()) {
        CompileOutcome::Compiled(compiled) => compiled.plan,
        other => panic!("must compile: {sql}\n{other:?}"),
    }
}

fn refused(sql: &str, catalog: &SqlCatalog) -> SqlCode {
    match compile(sql, catalog, &SqlLimits::default()) {
        CompileOutcome::Invalid(diagnostic) | CompileOutcome::NeedsBindings(diagnostic) => {
            diagnostic.code
        }
        CompileOutcome::Compiled(_) => panic!("must not compile: {sql}"),
    }
}

/// The plan's one KNN join: (k, absent).
fn knn(plan: &CanonicalPlan) -> (i64, KnnAbsent) {
    let joins: Vec<_> = plan
        .graph()
        .relations
        .iter()
        .filter_map(|relation| match relation.kind {
            BoundRelationKind::KnnJoin {
                selection: cugeo_geometry_plan::KnnSelection::FixedK(k),
                distance,
                absent,
                ..
            } => {
                assert_eq!(distance, KnnDistanceMode::Planar);
                Some((k, absent))
            }
            _ => None,
        })
        .collect();
    assert_eq!(joins.len(), 1, "one KNN join");
    joins[0]
}

const LATERAL: &str = "SELECT a.id, n.id FROM a CROSS JOIN LATERAL \
     (SELECT b.id FROM b ORDER BY a.geom <-> b.geom LIMIT 2) n";
const ST_KNN: &str = "SELECT a.id, b.id FROM a JOIN b ON ST_KNN(a.geom, b.geom, 2, FALSE)";

#[test]
fn lateral_form_is_the_st_knn_plan_but_ranks_null_distances_last() {
    // A declared non-NULL, non-EMPTY operand still has a NULL distance when
    // it reaches the binary32 maximum (`POINT(1e39 0)`), so the LATERAL form
    // keeps RankLast whatever the operand types.
    for absent in [false, true] {
        let catalog = catalog(absent);
        let lateral = plan(LATERAL, &catalog);
        let st_knn = plan(ST_KNN, &catalog);
        assert_eq!(knn(&lateral), (2, KnnAbsent::RankLast));
        assert_eq!(knn(&st_knn), (2, KnnAbsent::Skip));
        assert_ne!(lateral.plan_fingerprint(), st_knn.plan_fingerprint());
        // The plans differ by the absent policy alone (and by source
        // locations and intent ids).
        let mut graph = meaning(&lateral);
        let skip = serde_json::to_value(KnnAbsent::Skip).unwrap();
        let rank_last = serde_json::to_value(KnnAbsent::RankLast).unwrap();
        assert_eq!(swap_absent(&mut graph, &rank_last, &skip), 1);
        assert_eq!(graph, meaning(&st_knn));
    }
}

/// The plan's graph without its source presentation and intent origins, with
/// relation and field ids renumbered densely in ascending order (a frontend
/// allocates ids for relations Normalize merges away).
fn meaning(plan: &CanonicalPlan) -> serde_json::Value {
    use serde_json::Value;
    use std::collections::BTreeMap;
    const RELATION_KEYS: [&str; 5] = ["left", "right", "input", "relation", "join"];
    fn strip(value: &mut Value) {
        match value {
            Value::Object(map) => {
                map.remove("presentation");
                map.remove("origin");
                map.values_mut().for_each(strip);
            }
            Value::Array(items) => items.iter_mut().for_each(strip),
            _ => {}
        }
    }
    fn fields(value: &Value, out: &mut Vec<u64>) {
        match value {
            Value::Object(map) => {
                match map.get("field") {
                    Some(Value::Object(field)) => {
                        out.extend(field.get("id").and_then(Value::as_u64))
                    }
                    Some(Value::Number(n)) => out.extend(n.as_u64()),
                    _ => {}
                }
                map.values().for_each(|v| fields(v, out));
            }
            Value::Array(items) => items.iter().for_each(|v| fields(v, out)),
            _ => {}
        }
    }
    fn dense(ids: Vec<u64>) -> BTreeMap<u64, u64> {
        let mut ids = ids;
        ids.sort_unstable();
        ids.dedup();
        ids.into_iter().zip(0..).collect()
    }
    fn renumber(value: &mut Value, relations: &BTreeMap<u64, u64>, fields: &BTreeMap<u64, u64>) {
        match value {
            Value::Object(map) => {
                for (key, item) in map.iter_mut() {
                    match (key.as_str(), item) {
                        (key, Value::Number(n)) if RELATION_KEYS.contains(&key) => {
                            *n = relations[&n.as_u64().unwrap()].into();
                        }
                        ("field", Value::Number(n)) => *n = fields[&n.as_u64().unwrap()].into(),
                        ("field", Value::Object(field)) => {
                            if let Some(Value::Number(n)) = field.get_mut("id") {
                                *n = fields[&n.as_u64().unwrap()].into();
                            }
                            for nested in field.values_mut() {
                                renumber(nested, relations, fields);
                            }
                        }
                        ("result", Value::Object(result)) => {
                            for field in result["fields"].as_array_mut().unwrap() {
                                let id = field["id"].as_u64().unwrap();
                                field["id"] = fields[&id].into();
                            }
                        }
                        (_, item) => renumber(item, relations, fields),
                    }
                }
            }
            Value::Array(items) => items
                .iter_mut()
                .for_each(|item| renumber(item, relations, fields)),
            _ => {}
        }
    }
    let mut graph = serde_json::to_value(plan.graph()).unwrap();
    strip(&mut graph);
    let relation_ids = graph["relations"]
        .as_array()
        .unwrap()
        .iter()
        .map(|relation| relation["id"].as_u64().unwrap())
        .collect();
    let relations = dense(relation_ids);
    let mut field_ids = Vec::new();
    fields(&graph, &mut field_ids);
    let fields = dense(field_ids);
    for relation in graph["relations"].as_array_mut().unwrap() {
        let id = relation["id"].as_u64().unwrap();
        relation["id"] = relations[&id].into();
    }
    renumber(&mut graph, &relations, &fields);
    graph
}

fn swap_absent(
    value: &mut serde_json::Value,
    from: &serde_json::Value,
    to: &serde_json::Value,
) -> usize {
    match value {
        serde_json::Value::Object(map) => {
            let mut count = 0;
            if map.get("absent") == Some(from) {
                map.insert("absent".into(), to.clone());
                count += 1;
            }
            count
                + map
                    .values_mut()
                    .map(|v| swap_absent(v, from, to))
                    .sum::<usize>()
        }
        serde_json::Value::Array(items) => items.iter_mut().map(|v| swap_absent(v, from, to)).sum(),
        _ => 0,
    }
}

#[test]
fn equivalent_spellings_bind_the_same_plan() {
    let catalog = catalog(true);
    let base = plan(LATERAL, &catalog);
    for sql in [
        "SELECT a.id, n.id FROM a, LATERAL (SELECT b.id FROM b ORDER BY a.geom <-> b.geom LIMIT 2) n",
        "SELECT a.id, n.id FROM a INNER JOIN LATERAL \
         (SELECT b.id FROM b ORDER BY a.geom <-> b.geom LIMIT 2) n ON TRUE",
        "SELECT a.id, n.id FROM a CROSS JOIN LATERAL \
         (SELECT b.id FROM b ORDER BY b.geom <-> a.geom ASC NULLS LAST LIMIT 2) n",
        "SELECT a.id, n.id FROM a CROSS JOIN LATERAL \
         (SELECT b.id FROM b ORDER BY ST_Distance(a.geom, b.geom) LIMIT 2) n",
        "SELECT a.id, n.id FROM a CROSS JOIN LATERAL \
         (SELECT b.id FROM b ORDER BY a.geom OPERATOR(public.<->) b.geom LIMIT 2) n",
        "SELECT x.id, n.id FROM a AS x CROSS JOIN LATERAL \
         (SELECT y.id FROM b y ORDER BY x.geom <-> y.geom LIMIT 2) AS n",
    ] {
        let other = plan(sql, &catalog);
        assert_eq!(knn(&other), (2, KnnAbsent::RankLast), "{sql}");
        assert_eq!(
            other.plan_fingerprint(),
            base.plan_fingerprint(),
            "{sql}"
        );
    }
}

#[test]
fn admitted_compositions() {
    let catalog = catalog(true);
    for (sql, k) in [
        // A filtered inner relation, a star target and column aliases.
        (
            "SELECT * FROM a CROSS JOIN LATERAL \
             (SELECT * FROM b WHERE b.name <> 'x' ORDER BY a.geom <-> b.geom LIMIT 3) n(bid)",
            3,
        ),
        // An outer filter, an ON condition over both sides and an outer join.
        (
            "SELECT a.id, n.id FROM a JOIN LATERAL \
             (SELECT b.id, b.name FROM b ORDER BY a.geom <-> b.geom LIMIT 5) n ON n.id <> a.id \
             WHERE a.id > 3",
            5,
        ),
        (
            "SELECT a.id, n.id, b2.name FROM a CROSS JOIN LATERAL \
             (SELECT b.id FROM b ORDER BY a.geom <-> b.geom LIMIT 1) n JOIN b b2 ON b2.id = n.id",
            1,
        ),
        // A distance over the pairs and an aggregate above the join.
        (
            "SELECT a.id, AVG(ST_Distance(a.geom, n.geom)) FROM a CROSS JOIN LATERAL \
             (SELECT b.geom FROM b ORDER BY a.geom <-> b.geom LIMIT 4) n GROUP BY a.id",
            4,
        ),
        // k above any table size, as a bigint literal.
        (
            "SELECT a.id, n.id FROM a CROSS JOIN LATERAL \
             (SELECT b.id FROM b ORDER BY a.geom <-> b.geom LIMIT 2147483647) n",
            2_147_483_647,
        ),
    ] {
        assert_eq!(knn(&plan(sql, &catalog)), (k, KnnAbsent::RankLast), "{sql}");
    }
}

#[test]
fn other_lateral_shapes_are_refused_with_their_codes() {
    let catalog = catalog(true);
    let lateral = |inner: &str| format!("SELECT a.id, n.id FROM a CROSS JOIN LATERAL ({inner}) n");
    let unsupported = [
        "SELECT a.id, n.id FROM a LEFT JOIN LATERAL \
         (SELECT b.id FROM b ORDER BY a.geom <-> b.geom LIMIT 2) n ON TRUE"
            .to_owned(),
        "SELECT n.id FROM LATERAL (SELECT b.id FROM b ORDER BY b.geom <-> b.geom LIMIT 2) n"
            .to_owned(),
        lateral("SELECT b.id FROM b ORDER BY a.geom <-> b.geom DESC LIMIT 2"),
        lateral("SELECT b.id FROM b ORDER BY a.geom <-> b.geom NULLS FIRST LIMIT 2"),
        lateral("SELECT b.id FROM b ORDER BY a.geom <-> b.geom, b.id LIMIT 2"),
        lateral("SELECT b.id FROM b ORDER BY b.id LIMIT 2"),
        lateral("SELECT b.id FROM b ORDER BY ST_Distance(a.geom, b.geom) + 1 LIMIT 2"),
        lateral("SELECT b.id FROM b ORDER BY a.geom <-> b.geom LIMIT 2 OFFSET 1"),
        lateral("SELECT b.id FROM b ORDER BY a.geom <-> b.geom LIMIT a.id"),
        lateral("SELECT b.id FROM b ORDER BY a.geom <-> b.geom LIMIT 0"),
        lateral("SELECT b.id FROM b ORDER BY a.geom <-> b.geom LIMIT ALL"),
        lateral("SELECT b.id FROM b ORDER BY a.geom <-> b.geom LIMIT 2147483648"),
        lateral("SELECT b.id FROM b ORDER BY a.geom <-> b.geom"),
        lateral("SELECT b.id FROM b ORDER BY a.geom <-> b.geom FETCH FIRST 2 ROWS WITH TIES"),
        lateral("SELECT b.id FROM b WHERE b.id <> a.id ORDER BY a.geom <-> b.geom LIMIT 2"),
        lateral("SELECT b.id, a.id AS outer_id FROM b ORDER BY a.geom <-> b.geom LIMIT 2"),
        lateral("SELECT b.id, a.* FROM b ORDER BY a.geom <-> b.geom LIMIT 2"),
        lateral(
            "SELECT b.id, ST_Distance(a.geom, b.geom) AS d FROM b \
             ORDER BY a.geom <-> b.geom LIMIT 2",
        ),
        lateral("SELECT b.id FROM b ORDER BY b.geom <-> b.geom LIMIT 2"),
        lateral("SELECT b.id FROM b ORDER BY a.geom <-> a.geom LIMIT 2"),
        lateral("SELECT DISTINCT b.id FROM b ORDER BY a.geom <-> b.geom LIMIT 2"),
        lateral("SELECT count(*) FROM b ORDER BY a.geom <-> b.geom LIMIT 2"),
        lateral("SELECT b.id FROM b GROUP BY b.id, b.geom ORDER BY a.geom <-> b.geom LIMIT 2"),
        lateral(
            "WITH c AS (SELECT * FROM b) SELECT c.id FROM c ORDER BY a.geom <-> c.geom LIMIT 2",
        ),
        lateral("SELECT 1 AS id ORDER BY a.geom <-> a.geom LIMIT 2"),
        // PostgreSQL accepts a scalar subquery in each clause (PostgreSQL
        // 18.6, PostGIS 3.6.4).
        lateral("SELECT (SELECT 1) AS id FROM b ORDER BY b.id LIMIT 2"),
        lateral("SELECT b.id FROM b WHERE b.id = (SELECT 1) ORDER BY b.id LIMIT 2"),
        lateral("SELECT b.id FROM b ORDER BY (SELECT 1) LIMIT 2"),
        "SELECT a.id, n.id FROM a CROSS JOIN LATERAL \
         (SELECT g.id FROM g ORDER BY a.geom <-> g.geog LIMIT 2) n"
            .to_owned(),
    ];
    for sql in unsupported {
        assert_eq!(refused(&sql, &catalog), SqlCode::Unsupported, "{sql}");
    }
    // SQL PostgreSQL itself rejects keeps its own code, also where the
    // ORDER BY is not a nearest-neighbor key: the reference analyzes the
    // LATERAL SELECT's targets, WHERE and ORDER BY in that order (42704,
    // 42703, 42883; PostgreSQL 18.6, PostGIS 3.6.4).
    for (inner, expected) in [
        (
            "SELECT b.id FROM b ORDER BY a.geom <-> b.missing LIMIT 2",
            SqlCode::InvalidName,
        ),
        (
            "SELECT b.id FROM b ORDER BY a.id <-> b.id LIMIT 2",
            SqlCode::TypeMismatch,
        ),
        (
            "SELECT b.id FROM b ORDER BY concat(b.name, NULL::nosuchtype) LIMIT 2",
            SqlCode::Namespace,
        ),
        (
            "SELECT b.id FROM b ORDER BY a.geom <-> b.geom DESC, NULL::nosuchtype LIMIT 2",
            SqlCode::Namespace,
        ),
        (
            "SELECT b.missing FROM b ORDER BY b.name = NULL::nosuchtype LIMIT 2",
            SqlCode::InvalidName,
        ),
        (
            "SELECT b.id FROM b WHERE b.name = 1 ORDER BY b.missing LIMIT 2",
            SqlCode::TypeMismatch,
        ),
    ] {
        let sql = lateral(inner);
        assert_eq!(refused(&sql, &catalog), expected, "{sql}");
    }
}

/// The plan's one KNN join relation.
fn knn_join(plan: &CanonicalPlan) -> &cugeo_geometry_plan::BoundRelation {
    let mut joins = plan
        .graph()
        .relations
        .iter()
        .filter(|relation| matches!(relation.kind, BoundRelationKind::KnnJoin { .. }));
    let join = joins.next().expect("a KNN join");
    assert!(joins.next().is_none(), "one KNN join");
    join
}

/// Whether `relation` reads `ancestor`'s rows through its first input chain.
fn reads(plan: &CanonicalPlan, mut relation: RelationId, ancestor: RelationId) -> bool {
    let graph = plan.graph();
    loop {
        if relation == ancestor {
            return true;
        }
        let Some(found) = graph.relations.iter().find(|r| r.id == relation) else {
            return false;
        };
        relation = match &found.kind {
            BoundRelationKind::Project { input, .. }
            | BoundRelationKind::Filter { input, .. }
            | BoundRelationKind::Aggregate { input, .. } => *input,
            BoundRelationKind::Join { left, .. } => *left,
            _ => return false,
        };
    }
}

#[test]
fn lateral_targets_are_evaluated_only_on_the_joined_pairs() {
    // PostgreSQL's index plan evaluates the targets of the k rows LIMIT
    // keeps, so a target that raises on another row raises nothing (here
    // the second target's id - 2 is zero).
    let catalog = catalog(true);
    let plan = plan(
        "SELECT a.id, n.v FROM a CROSS JOIN LATERAL \
         (SELECT ST_Distance(b.geom, ST_GeomFromText('POINT(0 0)')) / (b.id - 2)::float8 AS v \
         FROM b ORDER BY a.geom <-> b.geom LIMIT 1) n",
        &catalog,
    );
    let join = knn_join(&plan).id;
    let divisions: Vec<_> = plan
        .graph()
        .expressions
        .iter()
        .filter(|expression| {
            matches!(
                &expression.kind,
                BoundExprKind::Call {
                    operation: Operation::Divide,
                    ..
                }
            )
        })
        .collect();
    assert_eq!(divisions.len(), 1);
    match &divisions[0].domain {
        EvaluationDomain::Rows { relation } => assert!(
            reads(&plan, *relation, join),
            "the division is evaluated below the KNN join"
        ),
        other => panic!("unexpected domain {other:?}"),
    }
}

#[test]
fn where_over_the_query_filters_below_a_lateral_join() {
    // PostgreSQL restricts the outer relation before it runs the LATERAL
    // subquery, so its target list never sees an outer row the WHERE drops;
    // a conjunct that reads a LATERAL column stays above.
    let catalog = catalog(true);
    let plan = plan(
        "SELECT a.id, n.v FROM a CROSS JOIN LATERAL \
         (SELECT 1::float8 / (b.id - 2)::float8 AS v FROM b ORDER BY a.geom <-> b.geom LIMIT 1) n \
         WHERE a.id = 1 AND n.v > 0",
        &catalog,
    );
    let join = knn_join(&plan);
    let BoundRelationKind::KnnJoin { left, .. } = &join.kind else {
        unreachable!()
    };
    let filters: Vec<_> = plan
        .graph()
        .relations
        .iter()
        .filter(|relation| matches!(relation.kind, BoundRelationKind::Filter { .. }))
        .collect();
    assert_eq!(filters.len(), 2, "{filters:#?}");
    assert!(
        filters.iter().any(|filter| filter.id == *left),
        "the query input is filtered below the KNN join"
    );
    assert!(
        filters
            .iter()
            .any(|filter| filter.id != *left && reads(&plan, filter.id, join.id)),
        "the conjunct over the LATERAL column stays above"
    );
}

#[test]
fn lateral_scopes_follow_postgresql() {
    let catalog = catalog(true);
    // A LATERAL after comma items may read every earlier one; the kNN then
    // runs once per row of their product.
    let after_comma = plan(
        "SELECT a.id, c.id, n.id FROM a, c CROSS JOIN LATERAL \
         (SELECT b.id FROM b ORDER BY a.geom <-> b.geom LIMIT 1) n",
        &catalog,
    );
    assert_eq!(knn(&after_comma), (1, KnnAbsent::RankLast));
    let BoundRelationKind::KnnJoin { left, .. } = knn_join(&after_comma).kind else {
        unreachable!()
    };
    let left = after_comma
        .graph()
        .relations
        .iter()
        .find(|r| r.id == left)
        .unwrap();
    assert!(
        matches!(left.kind, BoundRelationKind::Join { .. }),
        "{:?}",
        left.kind
    );
    // An omitted derived-table alias (PostgreSQL 16 and later): its columns
    // resolve only unqualified.
    let unnamed = "SELECT a.id, id2 FROM a CROSS JOIN LATERAL \
         (SELECT b.id AS id2 FROM b ORDER BY a.geom <-> b.geom LIMIT 1)";
    assert_eq!(knn(&plan(unnamed, &catalog)), (1, KnnAbsent::RankLast));
    let lateral = |inner: &str| format!("SELECT a.id, n.id FROM a CROSS JOIN LATERAL ({inner}) n");
    // Valid PostgreSQL this dialect does not admit.
    for sql in [
        lateral("SELECT b.id FROM b JOIN c ON c.bid = a.id ORDER BY a.geom <-> b.geom LIMIT 2"),
        lateral(
            "SELECT s.id FROM (SELECT b.id, b.geom FROM b WHERE b.id = a.id) s \
             ORDER BY a.geom <-> s.geom LIMIT 2",
        ),
        lateral(
            "SELECT s.id FROM (SELECT b.id, b.geom FROM b WHERE a IS NOT NULL) s \
             ORDER BY a.geom <-> s.geom LIMIT 2",
        ),
        lateral(
            "SELECT b.id, (SELECT max(c.id) FROM c WHERE c.bid = a.id) AS m FROM b \
             ORDER BY a.geom <-> b.geom LIMIT 2",
        ),
        lateral("SELECT a.* FROM b ORDER BY a.geom <-> b.geom LIMIT 1"),
        lateral(
            "SELECT s.id FROM (SELECT b.id, b.geom FROM b, (SELECT a.*) x) s \
             ORDER BY a.geom <-> s.geom LIMIT 2",
        ),
        "SELECT a.id, n.id FROM a, (c CROSS JOIN LATERAL \
         (SELECT b.id FROM b ORDER BY a.geom <-> b.geom LIMIT 1) n) JOIN b x ON x.id = c.bid"
            .to_owned(),
        "SELECT a.id, j.id FROM a, (c CROSS JOIN LATERAL \
         (SELECT b.id FROM b ORDER BY a.geom <-> b.geom LIMIT 1) n) AS j"
            .to_owned(),
    ] {
        assert_eq!(refused(&sql, &catalog), SqlCode::Unsupported, "{sql}");
    }
    // SQL PostgreSQL rejects: an ON clause sees only its join's inputs, and
    // an unnamed derived table has no name to qualify with.
    for sql in [
        "SELECT a.id, n.id FROM a, c JOIN LATERAL \
         (SELECT b.id FROM b ORDER BY a.geom <-> b.geom LIMIT 1) n ON n.id = a.id",
        "SELECT a.id, unnamed_subquery.id2 FROM a CROSS JOIN LATERAL \
         (SELECT b.id AS id2 FROM b ORDER BY a.geom <-> b.geom LIMIT 1)",
        "SELECT a.id, n.id FROM a CROSS JOIN LATERAL \
         (SELECT nosuch.* FROM b ORDER BY a.geom <-> b.geom LIMIT 1) n",
    ] {
        assert_eq!(refused(sql, &catalog), SqlCode::InvalidName, "{sql}");
    }
}

#[test]
fn any_geometry_family_ranks_against_any_other() {
    // PostgreSQL's <-> takes any two geometries: a Polygon query, a Point
    // target; ST_KNN takes them too.
    let catalog = catalog(true);
    for sql in [
        "SELECT r.id, n.id FROM r CROSS JOIN LATERAL \
         (SELECT a.id FROM a ORDER BY r.geom <-> a.geom LIMIT 1) n",
        "SELECT r.id, n.id FROM r CROSS JOIN LATERAL \
         (SELECT x.id FROM r x ORDER BY r.geom <-> x.geom LIMIT 2) n",
    ] {
        assert_eq!(knn(&plan(sql, &catalog)).1, KnnAbsent::RankLast, "{sql}");
    }
    let st_knn = "SELECT r.id, a.id FROM r JOIN a ON ST_KNN(r.geom, a.geom, 1, FALSE)";
    assert_eq!(knn(&plan(st_knn, &catalog)), (1, KnnAbsent::Skip));
}
