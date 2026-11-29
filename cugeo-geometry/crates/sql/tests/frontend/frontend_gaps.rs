// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! SQL lowering of RIGHT JOIN, IN lists, shared CTE references, geometry
//! constructors, Decimal NULLIF in float8 context, ordered comparisons over
//! every total-order type, exact decimal/timestamp/interval constants,
//! SUM/MIN/MAX, and the aggregate ORDER BY refusal. RIGHT JOIN and
//! constructor folding are Normalize rewrites (cugeo-geometry-plan
//! `tests/plan/normalize.rs`); these tests check the SQL spellings.
use cugeo_geometry_plan::catalog::Operation;
use cugeo_geometry_plan::*;
use cugeo_geometry_sql::*;

fn source(name: &str, columns: Vec<SqlColumnSchema>) -> SqlRelationSchema {
    let source_types = cugeo_geometry_sql::SqlSourceProfile {
        text: cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "text"),
        geometry: cugeo_geometry_sql::SqlTypeKey::new("public", "geometry"),
    }
    .columns(&columns);
    SqlRelationSchema::new(
        "public",
        name,
        name,
        format!("{name}:rows"),
        columns,
        source_types,
    )
}

/// The SpatialBench v0.1.0 relations with their GeoParquet column types.
fn catalog() -> SqlCatalog {
    let int8 = |n: &str| SqlColumnSchema::new(n, ValueType::int64(false));
    let text = |n: &str| SqlColumnSchema::new(n, ValueType::text(false));
    let timestamp =
        |n: &str| SqlColumnSchema::new(n, ValueType::timestamp(TimeUnit::Millisecond, false));
    let decimal = |n: &str| SqlColumnSchema::new(n, ValueType::decimal(15, 5, false));
    let bytes = |n: &str, nullable| SqlColumnSchema::new(n, ValueType::binary(nullable));
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([
            source(
                "trip",
                vec![
                    int8("t_tripkey"),
                    int8("t_custkey"),
                    timestamp("t_pickuptime"),
                    timestamp("t_dropofftime"),
                    decimal("t_fare"),
                    decimal("t_distance"),
                    bytes("t_pickuploc", false),
                    bytes("t_dropoffloc", false),
                ],
            ),
            source(
                "zone",
                vec![int8("z_zonekey"), text("z_name"), bytes("z_boundary", true)],
            ),
            source(
                "building",
                vec![int8("b_buildingkey"), bytes("b_boundary", false)],
            ),
            source(
                "points",
                vec![
                    SqlColumnSchema::new("f8", ValueType::float64(true)),
                    SqlColumnSchema::new("g8", ValueType::float64(true)),
                    SqlColumnSchema::new("label", ValueType::text(true)),
                ],
            ),
            source(
                "numbers",
                vec![
                    SqlColumnSchema::new("i4", ValueType::int32(true)),
                    SqlColumnSchema::new("i8", ValueType::int64(true)),
                    SqlColumnSchema::new("f8", ValueType::float64(true)),
                    SqlColumnSchema::new("name", ValueType::text(true)),
                ],
            ),
        ])
        .unwrap();
    catalog
}

fn points_catalog() -> SqlCatalog {
    let mut catalog = SqlCatalog::default();
    let columns = || {
        vec![
            SqlColumnSchema::new("id", ValueType::int64(true)),
            SqlColumnSchema::new("n", ValueType::int32(true)),
            SqlColumnSchema::new("flag", ValueType::boolean(true)),
            SqlColumnSchema::new("label", ValueType::text(true)),
            SqlColumnSchema::new("geom", ValueType::geometry(Family::all(), true)),
        ]
    };
    catalog
        .register_relations(["points", "zones"].map(|name| {
            let columns = columns();
            let source_types = SqlSourceProfile {
                text: SqlTypeKey::new("pg_catalog", "text"),
                geometry: SqlTypeKey::new("public", "geometry"),
            }
            .columns(&columns);
            SqlRelationSchema::new(
                "sql_v1",
                name,
                format!("sql_v1:{name}"),
                format!("sql_v1:{name}:rows"),
                columns,
                source_types,
            )
        }))
        .unwrap();
    catalog.search_path = vec!["pg_catalog".into(), "sql_v1".into(), "public".into()];
    catalog
}

fn bad_with(sql: &str, catalog: &SqlCatalog) -> SqlDiagnostic {
    match compile(sql, catalog, &SqlLimits::default()) {
        CompileOutcome::Invalid(d) | CompileOutcome::NeedsBindings(d) => d,
        CompileOutcome::Compiled(_) => panic!("expected rejection: {sql}"),
    }
}

fn ok(sql: &str) -> CompiledSql {
    match compile(sql, &catalog(), &SqlLimits::default()) {
        CompileOutcome::Compiled(compiled) => compiled,
        other => panic!("{sql}: {other:#?}"),
    }
}

fn bad(sql: &str) -> SqlDiagnostic {
    match compile(sql, &catalog(), &SqlLimits::default()) {
        CompileOutcome::Invalid(d) | CompileOutcome::NeedsBindings(d) => d,
        CompileOutcome::Compiled(_) => panic!("expected rejection: {sql}"),
    }
}

fn same(left: &str, right: &str) {
    assert!(
        ok(left).plan.semantically_equivalent(&ok(right).plan),
        "{left}\n  is not bound like\n{right}"
    );
}

fn result_types(sql: &str) -> Vec<ValueType> {
    ok(sql)
        .plan
        .graph()
        .result
        .fields
        .iter()
        .map(|field| field.value_type.clone())
        .collect()
}

fn calls(compiled: &CompiledSql, operation: Operation) -> Vec<&BoundExpression> {
    compiled
        .plan
        .graph()
        .expressions
        .iter()
        .filter(
            |e| matches!(&e.kind, BoundExprKind::Call { operation: op, .. } if *op == operation),
        )
        .collect()
}

fn reads(compiled: &CompiledSql, input: &str) -> usize {
    compiled
        .plan
        .graph()
        .relations
        .iter()
        .filter(|r| matches!(&r.kind, BoundRelationKind::Read { input: i, .. } if i == input))
        .count()
}

fn geometry_literals(compiled: &CompiledSql) -> Vec<(Literal, ValueType)> {
    compiled
        .plan
        .graph()
        .expressions
        .iter()
        .filter_map(|e| match &e.kind {
            BoundExprKind::Literal { value }
                if matches!(e.value_type.data, DataType::Geometry(_)) =>
            {
                Some((value.clone(), e.value_type.clone()))
            }
            _ => None,
        })
        .collect()
}

const Q10: &str = "SELECT z.z_zonekey, z.z_name AS pickup_zone, \
    AVG(t.t_dropofftime - t.t_pickuptime) AS avg_duration, AVG(t.t_distance) AS avg_distance, \
    COUNT(t.t_tripkey) AS num_trips \
    FROM zone z LEFT JOIN trip t \
    ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary)) \
    GROUP BY z.z_zonekey, z.z_name ORDER BY avg_duration DESC NULLS LAST, z.z_zonekey ASC LIMIT 100";

#[test]
fn right_join_is_left_join_with_swapped_inputs() {
    same(
        &Q10.replace(
            "FROM zone z LEFT JOIN trip t",
            "FROM trip t RIGHT JOIN zone z",
        ),
        Q10,
    );
    same(
        "SELECT t.t_tripkey, z.z_zonekey FROM trip t RIGHT OUTER JOIN zone z ON t.t_custkey = z.z_zonekey",
        "SELECT t.t_tripkey, z.z_zonekey FROM zone z LEFT JOIN trip t ON t.t_custkey = z.z_zonekey",
    );

    // Star expansion keeps the written order; only the left input is
    // NULL-extended.
    let compiled =
        ok("SELECT * FROM building b RIGHT JOIN zone z ON b.b_buildingkey = z.z_zonekey");
    let fields = &compiled.plan.graph().result.fields;
    let names: Vec<_> = fields.iter().map(|f| f.name.as_str()).collect();
    assert_eq!(
        names,
        [
            "b_buildingkey",
            "b_boundary",
            "z_zonekey",
            "z_name",
            "z_boundary"
        ]
    );
    let nullable: Vec<_> = fields.iter().map(|f| f.value_type.nullable).collect();
    assert_eq!(nullable, [true, true, false, false, true]);
    let join = compiled
        .plan
        .graph()
        .relations
        .iter()
        .find_map(|r| match &r.kind {
            BoundRelationKind::Join {
                left, right, join, ..
            } => Some((*left, *right, *join)),
            _ => None,
        })
        .unwrap();
    assert_eq!(join.2, JoinKind::Left);
    let input = |id: RelationId| {
        compiled
            .plan
            .graph()
            .relations
            .iter()
            .find(|r| r.id == id)
            .map(|r| match &r.kind {
                BoundRelationKind::Read { input, .. } => input.clone(),
                _ => panic!("join input is not a Read"),
            })
            .unwrap()
    };
    assert_eq!(
        (input(join.0), input(join.1)),
        ("zone".into(), "building".into())
    );

    // A join alias renames columns in written order.
    let compiled =
        ok("SELECT j.a, j.d FROM (building b RIGHT JOIN zone z ON true) AS j(a, b, c, d)");
    let types: Vec<_> = compiled
        .plan
        .graph()
        .result
        .fields
        .iter()
        .map(|f| f.value_type.clone())
        .collect();
    assert_eq!(types, [ValueType::int64(true), ValueType::text(false)]);

    // Nested RIGHT JOINs NULL-extend exactly the non-preserved side.
    let nullable =
        |sql: &str| -> Vec<bool> { result_types(sql).iter().map(|ty| ty.nullable).collect() };
    assert_eq!(
        nullable(
            "SELECT b.b_buildingkey, t.t_tripkey, z.z_zonekey FROM (building b JOIN trip t \
             ON b.b_buildingkey = t.t_tripkey) RIGHT JOIN zone z ON z.z_zonekey = t.t_custkey"
        ),
        [true, true, false]
    );
    assert_eq!(
        nullable(
            "SELECT b.b_buildingkey, t.t_tripkey, z.z_zonekey FROM building b RIGHT JOIN \
             (trip t JOIN zone z ON z.z_zonekey = t.t_custkey) ON b.b_buildingkey = t.t_tripkey"
        ),
        [true, false, false]
    );
    assert_eq!(
        nullable(
            "SELECT b.b_buildingkey, z.z_zonekey, t.t_tripkey FROM building b \
             RIGHT JOIN zone z ON b.b_buildingkey = z.z_zonekey \
             RIGHT JOIN trip t ON t.t_tripkey = b.b_buildingkey"
        ),
        [true, true, false]
    );

    for sql in [
        "SELECT * FROM building b FULL JOIN zone z ON true",
        "SELECT * FROM building b RIGHT JOIN zone z USING (b_buildingkey)",
        "SELECT * FROM building b NATURAL RIGHT JOIN zone z",
        "SELECT t.t_tripkey FROM trip t RIGHT JOIN zone z \
         ON ST_KNN(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary), 1, false)",
    ] {
        assert_eq!(bad(sql).code, SqlCode::Unsupported, "{sql}");
    }
}

fn in_list(compiled: &CompiledSql) -> (String, usize) {
    let calls = calls(compiled, Operation::InList);
    let [call] = calls.as_slice() else {
        panic!("one in_list: {calls:?}")
    };
    let BoundExprKind::Call {
        overload,
        arguments,
        ..
    } = &call.kind
    else {
        unreachable!()
    };
    (overload.clone(), arguments.len())
}

#[test]
fn in_lists_are_canonical_value_lists() {
    // The left operand is one occurrence; items take the common type.
    for (sql, overload, operands) in [
        (
            "SELECT count(*) FROM zone z WHERE z.z_name IN ('Coconino County', 'Yavapai County')",
            "text_binary",
            3,
        ),
        ("SELECT i8 IN (1, 3000000000) FROM numbers", "int64", 3),
        ("SELECT i4 IN (7) FROM numbers", "int32", 2),
        ("SELECT i4 IN (7, 3000000000) FROM numbers", "int64", 3),
        ("SELECT f8 IN (1, 2.5) FROM numbers", "float64", 3),
        ("SELECT t_distance IN (1, 2.5) FROM trip", "decimal", 3),
        (
            "SELECT t_pickuptime IN ('1995-01-01', TIMESTAMP '1995-01-02 10:00:00') FROM trip",
            "timestamp",
            3,
        ),
    ] {
        let compiled = ok(sql);
        assert_eq!(in_list(&compiled), (overload.into(), operands), "{sql}");
        assert!(calls(&compiled, Operation::Or).is_empty(), "{sql}");
    }
    // NOT IN negates the value list.
    same(
        "SELECT count(*) FROM zone z WHERE z.z_name NOT IN ('a', 'b', 'c')",
        "SELECT count(*) FROM zone z WHERE NOT (z.z_name IN ('a', 'b', 'c'))",
    );
    // A literal NULL item follows three-valued logic: `x IN (1, NULL)` is
    // TRUE or NULL.
    assert_eq!(
        result_types("SELECT z_zonekey IN (1, 2), z_zonekey IN (1, NULL) FROM zone"),
        [ValueType::boolean(false), ValueType::boolean(true)]
    );
    // Items with column references are lowered as PostgreSQL's parser
    // (transformAExprIn) lowers them: two or more items without column
    // references stay one value list, every other item is its own `x =
    // item`, ORed in written order, so an item is evaluated only on the rows
    // no earlier one matched (`a IN (0, c / b)` raises only where a <> 0).
    for (sql, lowered) in [
        (
            "SELECT i4 IN (1, i8) FROM numbers",
            "SELECT i4 = 1 OR i4 = i8 FROM numbers",
        ),
        (
            "SELECT i4 IN (i8, 1, 2) FROM numbers",
            "SELECT i4 IN (1, 2) OR i4 = i8 FROM numbers",
        ),
        (
            "SELECT i4 IN (f8, i8, 7) FROM numbers",
            "SELECT i4 = f8 OR i4 = i8 OR i4 = 7 FROM numbers",
        ),
        (
            "SELECT i4 NOT IN (1, i8 + 1) FROM numbers",
            "SELECT NOT (i4 = 1 OR i4 = i8 + 1) FROM numbers",
        ),
        (
            "SELECT i4 IN (i8) FROM numbers",
            "SELECT i4 = i8 FROM numbers",
        ),
    ] {
        same(sql, lowered);
    }
    // HAVING and ORDER BY see the same lowering, including grouped keys.
    ok("SELECT z_name, count(*) FROM zone GROUP BY z_name HAVING z_name IN ('a', 'b')");
    ok("SELECT z_name, count(*) FROM zone GROUP BY z_name HAVING count(*) NOT IN (1, 2)");
    // An untyped parameter takes the IN list's type.
    ok("SELECT count(*) FROM numbers WHERE i4 IN ($1, 2)");

    // PostgreSQL has no text = integer operator (invalid SQL); a subquery
    // list is valid SQL cuGeo does not run.
    for (sql, code) in [
        ("SELECT z_name IN (1, 2) FROM zone", SqlCode::TypeMismatch),
        (
            "SELECT z_zonekey IN (SELECT b_buildingkey FROM building) FROM zone",
            SqlCode::Unsupported,
        ),
        ("SELECT z_name IN ('a', 1) FROM zone", SqlCode::TypeMismatch),
    ] {
        assert_eq!(bad(sql).code, code, "{sql}");
    }

    // NOT IN resolves `<>`, so an uncontracted visible `<>` shadow rejects it
    // exactly as it rejects binary `<>`; IN resolves only `=`.
    let mut shadowed = catalog();
    shadowed.symbols.push(SqlSymbol {
        schema: "public".into(),
        name: "<>".into(),
        operator: true,
        meaning: SqlMeaning::Unsupported,
    });
    for (sql, admitted) in [
        ("SELECT i4 <> 1 FROM numbers", false),
        ("SELECT i4 NOT IN (1, 2) FROM numbers", false),
        ("SELECT i4 IN (1, 2) FROM numbers", true),
    ] {
        let outcome = compile(sql, &shadowed, &SqlLimits::default());
        assert_eq!(
            matches!(outcome, CompileOutcome::Compiled(_)),
            admitted,
            "{sql}: {outcome:?}"
        );
    }
}

#[test]
fn ctes_are_shared_by_every_reference() {
    let compiled = ok(
        "WITH b AS (SELECT b_buildingkey AS id, ST_GeomFromWKB(b_boundary) AS geom \
                       FROM building) \
         SELECT b1.id, b2.id FROM b b1 JOIN b b2 \
         ON b1.id < b2.id AND ST_Intersects(b1.geom, b2.geom)",
    );
    assert_eq!(reads(&compiled, "building"), 1);
    assert_eq!(calls(&compiled, Operation::GeomFromWkb).len(), 1);
    let names: Vec<_> = compiled
        .plan
        .graph()
        .result
        .fields
        .iter()
        .map(|f| f.name.as_str())
        .collect();
    assert_eq!(names, ["id", "id"]);

    // A CTE referenced from a later CTE and from the main query.
    let compiled = ok("WITH a AS (SELECT z_zonekey, z_name FROM zone), \
              c AS (SELECT z_zonekey FROM a WHERE z_name = 'x') \
         SELECT a.z_name FROM a JOIN c ON a.z_zonekey = c.z_zonekey");
    assert_eq!(reads(&compiled, "zone"), 1);
    assert_eq!(
        result_types(
            "WITH a AS (SELECT z_zonekey FROM zone) \
             SELECT x.z_zonekey, y.z_zonekey, w.z_zonekey \
             FROM a x JOIN a y ON true LEFT JOIN a w ON false"
        ),
        [
            ValueType::int64(false),
            ValueType::int64(false),
            ValueType::int64(true)
        ]
    );

    // The shared CTE binds like the same query over duplicated scans.
    let shared = ok("WITH a AS (SELECT z_zonekey FROM zone) \
         SELECT count(*) FROM a x JOIN a y ON x.z_zonekey = y.z_zonekey");
    assert_eq!(reads(&shared, "zone"), 1);

    let shared = ok(
        "WITH coconino AS (SELECT ST_GeomFromWKB(z.z_boundary) AS geom FROM zone z \
                        WHERE z.z_name = 'Coconino County' LIMIT 1) \
         SELECT COUNT(*) FROM trip t, coconino p, coconino d \
         WHERE ST_Intersects(ST_GeomFromWKB(t.t_pickuploc), p.geom) \
           AND ST_Intersects(ST_GeomFromWKB(t.t_dropoffloc), d.geom)",
    );
    assert_eq!(reads(&shared, "zone"), 1);
    let limits = shared
        .plan
        .graph()
        .relations
        .iter()
        .filter(|r| matches!(r.kind, BoundRelationKind::Limit { count: 1, .. }))
        .count();
    assert_eq!(limits, 1);

    let unreferenced = bad("WITH a AS (SELECT z_zonekey FROM zone) SELECT 1");
    assert!(
        unreferenced.detail.contains("at least once"),
        "{unreferenced:?}"
    );
}

#[test]
fn literal_geometry_constructors_fold_to_wkt_literals() {
    let wkt = |sql: &str| match geometry_literals(&ok(sql)).as_slice() {
        [(Literal::GeometryWkt { text }, ty)] => {
            assert!(!ty.nullable, "{sql}");
            text.clone()
        }
        other => panic!("{sql}: {other:?}"),
    };
    let dwithin = |geometry: &str| {
        format!(
            "SELECT count(*) FROM trip t WHERE ST_DWithin(ST_GeomFromWKB(t.t_pickuploc), {geometry}, 0.45)"
        )
    };
    for constructor in [
        "ST_MakePoint(-111.7610, 34.8697)",
        "ST_Point(-111.7610, 34.8697)",
        "ST_Point(-111.7610, 34.8697, 0)",
        "ST_SetSRID(ST_MakePoint(-111.7610, 34.8697), 0)",
        "ST_GeomFromText('POINT (-111.761 34.8697)', 0)",
    ] {
        same(
            &dwithin(constructor),
            &dwithin("ST_GeomFromText('POINT (-111.761 34.8697)')"),
        );
        assert_eq!(wkt(&dwithin(constructor)), "POINT (-111.761 34.8697)");
    }
    assert_eq!(wkt(&dwithin("ST_MakePoint(1, -2)")), "POINT (1 -2)");
    assert_eq!(
        wkt(&dwithin("ST_MakePoint(-0.0, 1e-7)")),
        "POINT (0 0.0000001)"
    );
    assert_eq!(
        wkt(&dwithin("ST_MakePoint(3000000000, 0.1)")),
        "POINT (3000000000 0.1)"
    );

    // ST_MakeEnvelope ring order, arguments not reordered.
    let intersects = |geometry: &str| {
        format!(
            "SELECT count(*) FROM trip t WHERE ST_Intersects(ST_GeomFromWKB(t.t_pickuploc), {geometry})"
        )
    };
    assert_eq!(
        wkt(&intersects("ST_MakeEnvelope(-114.8, 31.3, -109.0, 37.0)")),
        "POLYGON ((-114.8 31.3, -114.8 37, -109 37, -109 31.3, -114.8 31.3))"
    );
    assert_eq!(
        wkt(&intersects("ST_MakeEnvelope(2, 1, 0, -1, 0)")),
        "POLYGON ((2 1, 2 -1, 0 -1, 0 1, 2 1))"
    );
    same(
        &intersects("ST_SetSRID(ST_MakeEnvelope(0, 0, 1, 1), 0)"),
        &intersects("ST_GeomFromText('POLYGON ((0 0, 0 1, 1 1, 1 0, 0 0))')"),
    );

    for constructor in [
        "ST_MakePoint(NULL, 1)",
        "ST_Point(1, 2, NULL)",
        "ST_MakeEnvelope(0, 0, 1, NULL)",
        "ST_MakeEnvelope(0, 0, 1, 1, NULL)",
        "ST_SetSRID(ST_MakePoint(1, 2), NULL)",
        "ST_SetSRID(ST_MakePoint(NULL, 2), 0)",
        "ST_GeomFromText(NULL)",
        "ST_GeomFromText('POINT (1 2)', NULL)",
    ] {
        let sql = intersects(constructor);
        let compiled = ok(&sql);
        match geometry_literals(&compiled).as_slice() {
            [(Literal::Null, ty)] => assert!(ty.nullable, "{sql}"),
            other => panic!("{sql}: {other:?}"),
        }
        assert!(compiled.plan.graph().result.fields[0].value_type == ValueType::int64(false));
        let predicate = calls(&compiled, Operation::Intersects);
        assert!(predicate[0].value_type.nullable, "{sql}");
    }

    // An unknown string is float8 input, as PostgreSQL resolves it.
    assert_eq!(wkt(&dwithin("ST_MakePoint('1', 2)")), "POINT (1 2)");

    // Constructors over row values or computed geometry bind as catalog
    // calls; the planner, not the frontend, decides executability. A literal
    // label over a source decode binds as that decode's explicit SRID.
    for (constructor, operation) in [
        ("ST_MakePoint(t.t_tripkey, 2)", Operation::MakePoint),
        (
            "ST_SetSRID(ST_GeomFromWKB(t.t_dropoffloc), 0)",
            Operation::GeomFromWkb,
        ),
        (
            "ST_SetSRID(ST_Centroid(ST_GeomFromWKB(t.t_dropoffloc)), 0)",
            Operation::SetSrid,
        ),
    ] {
        let compiled = ok(&intersects(constructor));
        assert!(geometry_literals(&compiled).is_empty(), "{constructor}");
        let binary = calls(&compiled, operation)
            .into_iter()
            .filter(|e| matches!(&e.kind, BoundExprKind::Call { arguments, .. } if arguments.len() == 2))
            .count();
        assert_eq!(binary, 1, "{constructor}");
    }

    for (constructor, detail) in [
        ("ST_MakePoint(1, 2, 3)", "planar XY"),
        ("ST_Point(1, 2, 4326)", "SRID 0"),
        ("ST_MakeEnvelope(0, 0, 1, 1, 4326)", "SRID 0"),
        ("ST_GeomFromText('POINT (1 2)', 4326)", "SRID 0"),
        ("ST_MakePoint(1e400, 2)", "overflow"),
        // WKT rejections name the reason.
        (
            "ST_GeomFromText('POLYGON ((0 0, 1 1, 0 0))')",
            "at least four points",
        ),
        (
            "ST_GeomFromText('POLYGON ((0 0, 0 1, 1 1, 1 0))', 0)",
            "must be closed",
        ),
        (
            "ST_GeomFromText('LINESTRING (0 0, 1 1)')",
            "POINT and POLYGON",
        ),
        ("ST_GeomFromText('POINT (1e999 0)')", "finite"),
        ("ST_GeomFromText('POINT (1 2) x')", "after the geometry"),
    ] {
        let d = bad(&intersects(constructor));
        assert_eq!(d.code, SqlCode::Unsupported, "{constructor}: {d:?}");
        assert!(d.detail.contains(detail), "{constructor}: {d:?}");
    }
    assert_eq!(
        bad("SELECT ST_GeomFromText(z.z_name) FROM zone z").code,
        SqlCode::Unsupported,
    );
    assert_eq!(wkt(&dwithin("ST_MakePoint(1, 2 + 0)")), "POINT (1 2)");
    // The numeric-to-integer assignment cast does not bind function arguments.
    for constructor in ["ST_MakeEnvelope(0, 0, 1)", "ST_Point(1, 2, 0.5)"] {
        assert_eq!(
            bad(&intersects(constructor)).code,
            SqlCode::UndefinedFunction,
            "{constructor}"
        );
    }
}

fn srid_crs(label: i64) -> PropertyState {
    if label == 0 {
        PropertyState::Absent
    } else {
        PropertyState::Uniform(Some(PropertyValue::Crs(Crs::Opaque {
            producer: "postgis:srid".into(),
            identity: label.to_string(),
        })))
    }
}

fn with_srid(mut ty: ValueType, label: i64) -> ValueType {
    let DataType::Geometry(geometry) = &mut ty.data else {
        panic!("geometry type")
    };
    geometry
        .properties
        .iter_mut()
        .find(|p| p.id == "spatial:crs")
        .unwrap()
        .value = srid_crs(label);
    ty
}

#[test]
fn set_srid_sql_matches_captured_int4_types_and_normalization() {
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../tests/fixtures/srid-label/manifest.json"
    ))
    .unwrap();
    let cases: Vec<_> = fixture["cases"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|case| case["sql"].as_str().unwrap().starts_with("ST_SetSRID("))
        .collect();
    assert!(!cases.is_empty());
    for (case, nullable) in cases
        .iter()
        .flat_map(|case| [(*case, false), (*case, true)])
    {
        let sql = case["sql"].as_str().unwrap();
        let label = sql
            .rsplit_once(", ")
            .unwrap()
            .1
            .trim_end_matches(')')
            .replace("::int4", "");
        let expected_srid = case["answer"]["srid"].as_i64().unwrap_or_else(|| {
            if label == "NULL" {
                0
            } else {
                label.parse().unwrap()
            }
        });
        let mut source_type = ValueType::geometry([Family::Point], nullable);
        let DataType::Geometry(g) = &mut source_type.data else {
            unreachable!()
        };
        g.axes = [if sql.contains("POINT Z") {
            Axes::XYZ
        } else if sql.contains("POINT M") {
            Axes::XYM
        } else {
            Axes::XY
        }]
        .into();
        g.may_be_empty = sql.contains("EMPTY");
        source_type = with_srid(source_type, 3857);
        let mut catalog = catalog();
        catalog
            .register_relations([source(
                "labels",
                vec![
                    SqlColumnSchema::new("unused", ValueType::int32(false)),
                    SqlColumnSchema::new("geom", source_type.clone()),
                    SqlColumnSchema::new("x", ValueType::float64(nullable)),
                ],
            )])
            .unwrap();
        let mut operands = vec![
            ("l.geom".to_owned(), source_type, vec!["geom"]),
            (
                "ST_MakePoint(l.x, 2)".to_owned(),
                ValueType::geometry([Family::Point], nullable),
                vec!["x"],
            ),
        ];
        if !sql.contains("EMPTY") && !sql.contains("POINT Z") && !sql.contains("POINT M") {
            let operand = sql
                .strip_prefix("ST_SetSRID(")
                .unwrap()
                .rsplit_once(", ")
                .unwrap()
                .0;
            let ty = if operand == "NULL::geometry" {
                let mut ty = ValueType::geometry(Family::all(), true);
                let DataType::Geometry(g) = &mut ty.data else {
                    unreachable!()
                };
                g.axes = Axes::all();
                ty
            } else {
                geometry_wkt_literal_type("POINT(1 2)").unwrap()
            };
            operands.push((operand.to_owned(), ty, vec![]));
        }
        for (operand, ty, fields) in operands {
            let query =
                format!("SELECT public.ST_SetSRID({operand}, {label}) AS labeled FROM labels l");
            let CompileOutcome::Compiled(compiled) =
                compile(&query, &catalog, &SqlLimits::default())
            else {
                panic!(
                    "{query}: {:?}",
                    compile(&query, &catalog, &SqlLimits::default())
                )
            };
            let mut expected = with_srid(ty, expected_srid);
            expected.nullable |= label == "NULL";
            assert_eq!(
                compiled.plan.graph().result.fields[0].value_type,
                expected,
                "{query}"
            );
            let compiled_requirements = cugeo_geometry_plan::derive_input_requirements(
                &compiled.plan,
                &compiled.declarations,
                &cugeo_geometry_plan::SemanticEnvironment::default(),
            )
            .unwrap();
            let projected: Vec<_> = compiled_requirements
                .iter()
                .flat_map(|p| &p.fields)
                .map(|f| f.name.as_str())
                .collect();
            assert_eq!(projected, fields, "{query}");
            let labels = calls(&compiled, Operation::SetSrid);
            if !fields.is_empty()
                || expected_srid != 0 && operand != "NULL::geometry" && label != "NULL"
            {
                assert!(!labels.is_empty(), "retained label: {query}");
            } else {
                assert!(labels.is_empty(), "literal fold: {query}");
            }
            let graph = compiled.plan.graph().clone();
            let BindingOutcome::Bound { plan, .. } = restore(
                &compiled.plan.to_wire(),
                &compiled.declarations,
                &catalog.semantics,
                &CompilerLimits::default(),
            ) else {
                panic!("verified normalized graph must restore: {query}")
            };
            assert_eq!(plan.graph(), &graph);
            #[cfg(feature = "reference")]
            {
                let emitted =
                    reference::emit(&plan, &catalog, &compiled.declarations, 100_000).unwrap();
                pg_query::parse(&emitted).unwrap();
                if !labels.is_empty() {
                    assert!(
                        emitted.contains(&format!(", ({label})::pg_catalog.int4)")),
                        "{emitted}"
                    );
                    assert!(emitted.contains("\"public\".\"st_setsrid\"("), "{emitted}");
                } else if label == "NULL" || operand == "NULL::geometry" {
                    assert!(emitted.contains("NULL"), "{emitted}");
                } else {
                    assert!(emitted.contains("st_geomfromtext"), "{emitted}");
                }
                assert_eq!(compiled.plan.graph(), &graph);
            }
        }
    }
}

#[test]
fn set_srid_nested_consumers_clear_crs_and_preserve_guards() {
    let mut catalog = catalog();
    catalog
        .register_relations([source(
            "renamed",
            vec![SqlColumnSchema::new(
                "shape",
                with_srid(ValueType::geometry([Family::Point], true), 3857),
            )],
        )])
        .unwrap();
    for symbol in &mut catalog.symbols {
        if symbol.schema == "public" {
            symbol.schema = "geo".into();
        }
    }
    catalog.search_path = vec!["pg_catalog".into(), "geo".into(), "public".into()];
    for label in [0, 4326, 123456] {
        for expression in [
            format!("geo.ST_SetSRID(geo.ST_SetSRID(r.shape, 4326), {label})"),
            format!("CASE WHEN r.shape IS NULL THEN geo.ST_SetSRID(r.shape, {label}) ELSE geo.ST_SetSRID(geo.ST_MakePoint(1,2), {label}) END"),
            format!("COALESCE(geo.ST_SetSRID(r.shape, {label}), geo.ST_SetSRID(geo.ST_MakePoint(1,2), {label}))"),
            format!("CASE WHEN r.shape IS NULL THEN geo.ST_SetSRID(r.shape, {label}) ELSE $1 END"),
            format!("COALESCE(geo.ST_SetSRID(r.shape, {label}), $1)"),
        ] {
            let query = format!("SELECT {expression} AS output FROM public.renamed r");
            let compiled = match compile(&query, &catalog, &SqlLimits::default()) {
                CompileOutcome::Compiled(compiled) => compiled,
                other => panic!("{query}: {other:?}"),
            };
            assert_eq!(
                compiled.plan.graph().result.fields[0].value_type.data,
                with_srid(ValueType::geometry([Family::Point], true), label).data,
                "{query}"
            );
            #[cfg(feature = "reference")]
            {
                let emitted = reference::emit_compiled(&compiled, &catalog, 100_000).unwrap();
                pg_query::parse(&emitted).unwrap();
                assert!(emitted.contains("\"geo\".\"st_setsrid\"("), "{emitted}");
            }
        }
    }
    for label in [0, 4326] {
        let query = format!("SELECT false AND geo.ST_Intersects(geo.ST_SetSRID(r.shape, 4326), geo.ST_SetSRID(r.shape, {label})) FROM renamed r");
        let CompileOutcome::Compiled(compiled) = compile(&query, &catalog, &SqlLimits::default())
        else {
            panic!("{query}")
        };
        assert!(!calls(&compiled, Operation::And).is_empty());
        let predicate = calls(&compiled, Operation::Intersects)[0];
        let BoundExprKind::Call { arguments, .. } = &predicate.kind else {
            unreachable!()
        };
        let requirements = &compiled.plan.graph().requirements;
        assert!(requirements
            .iter()
            .any(|r| r.kind == RequirementKind::ProfileEvaluation));
        assert_eq!(
            requirements
                .iter()
                .any(|r| r.kind == RequirementKind::CompatibleCrs),
            label == 0
        );
        for requirement in requirements {
            assert_eq!(requirement.error_phase, ErrorPhase::OperationBody);
            assert_eq!(requirement.occurrence, Some(predicate.id));
            assert_eq!(requirement.domain, predicate.domain);
            assert_eq!(
                requirement.guard,
                Guard::OperandsNonNull {
                    operands: arguments.clone()
                }
            );
        }
    }
}

#[test]
fn set_srid_untyped_null_geometry_is_ambiguous() {
    for label in [
        "0",
        "4326",
        "NULL",
        "0::int4",
        "i4",
        "'4326'",
        "CASE WHEN true THEN $1 ELSE 0 END",
        "NULLIF(0, $1)",
        "COALESCE($1, 0)",
    ] {
        let expression = format!("public.ST_SetSRID(NULL, {label})");
        for query in [
            format!("SELECT {expression} FROM numbers"),
            format!("SELECT i4 FROM numbers WHERE {expression} IS NULL"),
            format!("SELECT CASE WHEN true THEN {expression} ELSE $2 END FROM numbers"),
        ] {
            let diagnostic = bad(&query);
            assert_eq!(diagnostic.code, SqlCode::AmbiguousFunction, "{query}");
            assert_eq!(
                diagnostic.subject,
                SqlSubject::Symbol(vec!["public".into(), "st_setsrid".into()])
            );
        }
    }
    for label in ["0", "4326", "NULL"] {
        let compiled = ok(&format!("SELECT ST_SetSRID(NULL::geometry, {label})"));
        assert!(compiled.plan.graph().result.fields[0].value_type.nullable);
        assert!(calls(&compiled, Operation::SetSrid).is_empty());
    }
}

#[test]
fn set_srid_invalid_label_errors_precede_null_ambiguity() {
    let cases = [
        ("missing_name::int4", SqlCode::InvalidName),
        (
            "CASE WHEN missing_name THEN 0 ELSE 0 END",
            SqlCode::InvalidName,
        ),
        ("NULLIF(0, missing_name)", SqlCode::InvalidName),
        ("CASE WHEN 1 THEN 0 ELSE 0 END", SqlCode::TypeMismatch),
        (
            "(CASE WHEN missing_name THEN 0 ELSE 0 END)::int4",
            SqlCode::InvalidName,
        ),
        ("NULLIF(0, missing_name::int4)", SqlCode::InvalidName),
        (
            "CASE WHEN true THEN missing_name::int4 ELSE 0 END",
            SqlCode::InvalidName,
        ),
    ];
    let mut failures = Vec::new();
    for (label, expected) in cases {
        for geometry in ["NULL", "NULL::geometry"] {
            let expression = format!("ST_SetSRID({geometry}, {label})");
            for expression in [
                expression.clone(),
                format!("CASE WHEN true THEN {expression} ELSE $1 END"),
            ] {
                let query = format!("SELECT {expression} FROM numbers");
                let diagnostic = bad(&query);
                if diagnostic.code != expected
                    || (expected == SqlCode::InvalidName
                        && diagnostic.subject != SqlSubject::Name(vec!["missing_name".into()]))
                {
                    failures.push((query, diagnostic));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

#[test]
fn set_srid_null_ambiguity_matches_captured_errors() {
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../tests/fixtures/srid-label/manifest.json"
    ))
    .unwrap();
    let controls: Vec<_> = fixture["invalid"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|case| {
            case["name"]
                .as_str()
                .unwrap()
                .starts_with("ambiguous_set_srid_null_")
        })
        .collect();
    assert!(
        !controls.is_empty(),
        "captured bare-NULL SetSRID controls are required"
    );
    for control in controls {
        assert_eq!(control["answer"]["sqlstate"], "42725");
        assert_eq!(
            bad(&format!("SELECT {}", control["sql"].as_str().unwrap())).code,
            SqlCode::AmbiguousFunction
        );
    }
}

#[test]
fn set_srid_minimum_int4_lexical_forms_use_captured_answer() {
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../tests/fixtures/srid-label/manifest.json"
    ))
    .unwrap();
    let control = fixture["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|case| case["name"] == "set_point_minimum_int4")
        .unwrap();
    let expected = with_srid(
        geometry_wkt_literal_type("POINT(1 2)").unwrap(),
        control["answer"]["srid"].as_i64().unwrap(),
    );
    for label in [
        "-2147483648",
        "-2_147_483_648",
        "-0x80000000",
        "-0o20000000000",
        "-0b10000000000000000000000000000000",
    ] {
        let compiled = ok(&format!(
            "SELECT ST_SetSRID(ST_GeomFromText('POINT(1 2)'), {label})"
        ));
        assert_eq!(compiled.plan.graph().result.fields[0].value_type, expected);
        let compiled = ok(&format!("SELECT CASE WHEN true THEN ST_SetSRID(ST_GeomFromText('POINT(1 2)'), {label}) ELSE $1 END"));
        assert_eq!(compiled.declarations.parameters["1"].data, expected.data);
    }
    for label in [
        "2147483648",
        "-2147483649",
        "0x80000000",
        "-0x80000001",
        "0.0",
        "1e0",
    ] {
        assert_eq!(
            bad(&format!("SELECT ST_SetSRID(ST_MakePoint(1,2), {label})")).code,
            SqlCode::UndefinedFunction,
            "{label}"
        );
    }
}

#[test]
fn set_srid_valid_nonliteral_forms_are_capability_gaps() {
    for label in [
        "i4",
        "0::int4",
        "NULL::int4",
        "$1",
        "1 + 1",
        "'4326'",
        "CASE WHEN true THEN $1 ELSE 0 END",
        "NULLIF(0, $1)",
        "COALESCE($1, 0)",
    ] {
        for expression in [
            format!("ST_SetSRID(ST_MakePoint(1,2), {label})"),
            format!("CASE WHEN true THEN ST_SetSRID(ST_MakePoint(1,2), {label}) ELSE $2 END"),
        ] {
            let query = format!("SELECT {expression} FROM numbers");
            assert_eq!(bad(&query).code, SqlCode::Unsupported, "{query}");
        }
    }
}

#[test]
fn set_srid_invalid_signatures_are_typed_sql_errors() {
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../tests/fixtures/srid-label/manifest.json"
    ))
    .unwrap();
    let control = fixture["invalid"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == "invalid_set_srid_signature")
        .unwrap();
    assert_eq!(control["answer"]["sqlstate"], "42883");
    assert_eq!(
        bad(&format!("SELECT {}", control["sql"].as_str().unwrap())).code,
        SqlCode::UndefinedFunction
    );
    for arguments in [
        "",
        "NULL",
        "NULL,0,1",
        "42,4326",
        "NULL,true",
        "NULL,2147483648",
        "NULL,0.5",
        "NULL,i8",
        "NULL,f8",
    ] {
        assert_eq!(
            bad(&format!("SELECT ST_SetSRID({arguments}) FROM numbers")).code,
            SqlCode::UndefinedFunction,
            "{arguments}"
        );
    }
}

#[cfg(feature = "reference")]
fn constructor_catalog() -> SqlCatalog {
    let mut catalog = catalog();
    catalog
        .register_relations([source(
            "coords",
            ["xmin", "ymin", "xmax", "ymax"]
                .map(|name| SqlColumnSchema::new(name, ValueType::float64(true)))
                .into(),
        )])
        .unwrap();
    catalog
}

#[cfg(feature = "reference")]
fn constructor_field(compiled: &CompiledSql, catalog: &SqlCatalog, name: &str) -> String {
    let source = catalog
        .tables
        .iter()
        .find(|table| table.declaration.name == "coords")
        .unwrap()
        .declaration
        .fields
        .iter()
        .find(|field| field.name == name)
        .unwrap()
        .id;
    let field = compiled
        .plan
        .graph()
        .relations
        .iter()
        .flat_map(|relation| &relation.fields)
        .find(
            |field| matches!(field.lineage, FieldLineage::Input { field: id, .. } if id == source),
        )
        .unwrap();
    format!("\"f{}\"", field.field.id.0)
}

#[cfg(feature = "reference")]
#[test]
fn nonfolded_constructors_emit_declared_calls_in_argument_order() {
    let catalog = constructor_catalog();
    let query = "SELECT ST_SetSRID(ST_MakePoint(c.xmin, c.ymin), 0), \
        ST_MakeEnvelope(c.xmin, c.ymin, c.xmax, c.ymax) FROM coords c";
    let compiled = match compile(query, &catalog, &SqlLimits::default()) {
        CompileOutcome::Compiled(compiled) => compiled,
        other => panic!("{other:?}"),
    };
    for operation in [
        Operation::SetSrid,
        Operation::MakePoint,
        Operation::MakeEnvelope,
    ] {
        assert_eq!(calls(&compiled, operation).len(), 1);
        assert!(calls(&compiled, operation)[0].value_type.nullable);
    }
    let [xmin, ymin, xmax, ymax] =
        ["xmin", "ymin", "xmax", "ymax"].map(|name| constructor_field(&compiled, &catalog, name));
    let sql = reference::emit_compiled(&compiled, &catalog, 100_000).unwrap();
    assert!(
        sql.contains(&format!(
            "\"public\".\"st_setsrid\"(\"public\".\"st_makepoint\"({xmin}, {ymin}), (0)::pg_catalog.int4)"
        )),
        "{sql}"
    );
    assert!(
        sql.contains(&format!(
            "\"public\".\"st_makeenvelope\"({xmin}, {ymin}, {xmax}, {ymax})"
        )),
        "{sql}"
    );

    for (query, operation) in [
        (
            "SELECT ST_MakePoint(c.xmin, NULL) FROM coords c",
            Operation::MakePoint,
        ),
        (
            "SELECT ST_MakeEnvelope(c.xmin, c.ymin, c.xmax, NULL) FROM coords c",
            Operation::MakeEnvelope,
        ),
        (
            "SELECT ST_SetSRID(ST_MakePoint(c.xmin, c.ymin), NULL) FROM coords c",
            Operation::SetSrid,
        ),
    ] {
        let CompileOutcome::Compiled(compiled) = compile(query, &catalog, &SqlLimits::default())
        else {
            panic!("failed to bind {query}")
        };
        let constructor_calls = calls(&compiled, operation);
        let [call] = constructor_calls.as_slice() else {
            panic!("constructor folded: {query}")
        };
        let BoundExprKind::Call { arguments, .. } = &call.kind else {
            unreachable!()
        };
        let null_argument = compiled
            .plan
            .graph()
            .expressions
            .iter()
            .find(|expression| expression.id == *arguments.last().unwrap())
            .unwrap();
        assert!(matches!(
            null_argument.kind,
            BoundExprKind::Literal {
                value: Literal::Null
            }
        ));
        let xmin = constructor_field(&compiled, &catalog, "xmin");
        let (null_type, expected) = match operation {
            Operation::MakePoint => (
                DataType::Float64,
                format!("\"public\".\"st_makepoint\"({xmin}, (NULL)::pg_catalog.float8)"),
            ),
            Operation::MakeEnvelope => (
                DataType::Float64,
                format!(
                    "\"public\".\"st_makeenvelope\"({xmin}, {}, {}, (NULL)::pg_catalog.float8)",
                    constructor_field(&compiled, &catalog, "ymin"),
                    constructor_field(&compiled, &catalog, "xmax")
                ),
            ),
            Operation::SetSrid => (
                DataType::Int32,
                format!(
                    "\"public\".\"st_setsrid\"(\"public\".\"st_makepoint\"({xmin}, {}), (NULL)::pg_catalog.int4)",
                    constructor_field(&compiled, &catalog, "ymin")
                ),
            ),
            _ => unreachable!(),
        };
        assert_eq!(null_argument.value_type.data, null_type, "{query}");
        let sql = reference::emit_compiled(&compiled, &catalog, 100_000).unwrap();
        assert!(sql.contains(&expected), "{query}: {sql}");
    }
}

#[cfg(feature = "reference")]
#[test]
fn constructor_reference_uses_catalog_symbol_and_folded_wkt() {
    let catalog = constructor_catalog();
    let compile_with =
        |query: &str, catalog: &SqlCatalog| match compile(query, catalog, &SqlLimits::default()) {
            CompileOutcome::Compiled(compiled) => compiled,
            other => panic!("{query}: {other:?}"),
        };
    let source_point = compile_with("SELECT ST_Point(xmin, ymin) FROM coords", &catalog);
    let canonical_point = compile_with("SELECT ST_MakePoint(xmin, ymin) FROM coords", &catalog);
    let point_sql = reference::emit_compiled(&source_point, &catalog, 100_000).unwrap();
    let [xmin, ymin] =
        ["xmin", "ymin"].map(|name| constructor_field(&source_point, &catalog, name));
    let expected = format!("\"public\".\"st_makepoint\"({xmin}, {ymin})");
    for sql in [
        point_sql,
        reference::emit_compiled(&canonical_point, &catalog, 100_000).unwrap(),
    ] {
        assert!(sql.contains(&expected), "{sql}");
    }

    let mut renamed = catalog.clone();
    renamed
        .symbols
        .retain(|symbol| symbol.meaning != SqlMeaning::MakePoint || symbol.name == "st_point");
    for symbol in &mut renamed.symbols {
        if matches!(
            symbol.meaning,
            SqlMeaning::MakePoint | SqlMeaning::MakeEnvelope | SqlMeaning::SetSrid
        ) {
            symbol.schema = "spatial_ext".into();
        }
    }
    renamed.search_path.insert(1, "spatial_ext".into());
    let point = compile_with(
        "SELECT spatial_ext.ST_SetSRID(spatial_ext.ST_Point(xmin, ymin), 0), \
         spatial_ext.ST_MakeEnvelope(xmin, ymin, xmax, ymax) FROM coords",
        &renamed,
    );
    let [xmin, ymin, xmax, ymax] =
        ["xmin", "ymin", "xmax", "ymax"].map(|name| constructor_field(&point, &renamed, name));
    let sql = reference::emit_compiled(&point, &renamed, 100_000).unwrap();
    assert!(
        sql.contains(&format!(
            "\"spatial_ext\".\"st_setsrid\"(\"spatial_ext\".\"st_point\"({xmin}, {ymin}), (0)::pg_catalog.int4)"
        )),
        "{sql}"
    );
    assert!(
        sql.contains(&format!(
            "\"spatial_ext\".\"st_makeenvelope\"({xmin}, {ymin}, {xmax}, {ymax})"
        )),
        "{sql}"
    );

    let folded = compile_with("SELECT ST_MakePoint(1, 2)", &catalog);
    assert!(calls(&folded, Operation::MakePoint).is_empty());
    let sql = reference::emit_compiled(&folded, &catalog, 100_000).unwrap();
    assert!(
        sql.contains("\"public\".\"st_geomfromtext\"(E'POINT (1 2)')"),
        "{sql}"
    );
}

#[cfg(feature = "reference")]
#[test]
fn constructor_reference_requires_declared_source_symbol() {
    let catalog = constructor_catalog();
    for (query, missing) in [
        (
            "SELECT ST_MakePoint(xmin, ymin) FROM coords",
            SqlMeaning::MakePoint,
        ),
        (
            "SELECT ST_MakeEnvelope(xmin, ymin, xmax, ymax) FROM coords",
            SqlMeaning::MakeEnvelope,
        ),
        (
            "SELECT ST_SetSRID(ST_MakePoint(xmin, ymin), 0) FROM coords",
            SqlMeaning::SetSrid,
        ),
    ] {
        let CompileOutcome::Compiled(compiled) = compile(query, &catalog, &SqlLimits::default())
        else {
            panic!("failed to bind {query}")
        };
        let mut missing_symbol = catalog.clone();
        missing_symbol
            .symbols
            .retain(|symbol| symbol.meaning != missing);
        assert_eq!(
            reference::emit(
                &compiled.plan,
                &missing_symbol,
                &compiled.declarations,
                100_000
            )
            .unwrap_err()
            .code,
            SqlCode::Unsupported,
            "{query}"
        );
    }
}

#[test]
fn decimal_nullif_is_admitted_where_float8_consumes_it() {
    let compiled = ok("SELECT t.t_tripkey, \
         ST_Length(ST_MakeLine(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(t.t_dropoffloc))) \
         / NULLIF(t.t_distance, 0) AS efficiency FROM trip t");
    let null_if = calls(&compiled, Operation::NullIf);
    let [null_if] = null_if.as_slice() else {
        panic!("{null_if:?}")
    };
    assert_eq!(null_if.value_type, ValueType::float64(true));
    let BoundExprKind::Call { arguments, .. } = &null_if.kind else {
        unreachable!()
    };
    let argument = |index: usize| {
        compiled
            .plan
            .graph()
            .expressions
            .iter()
            .find(|e| e.id == arguments[index])
            .unwrap()
    };
    // The Decimal operand converts per row; the constant zero comparand is
    // the folded float8 +0.
    assert!(
        matches!(
            &argument(0).kind,
            BoundExprKind::Call {
                operation: Operation::ToFloat64,
                ..
            }
        ),
        "{:?}",
        argument(0)
    );
    assert_eq!(
        argument(1).kind,
        BoundExprKind::Literal {
            value: Literal::Float64(0.0_f64.to_bits())
        },
    );
    assert_eq!(argument(1).value_type, ValueType::float64(false));
    assert_eq!(
        result_types("SELECT t_tripkey, 1.5::float8 / NULLIF(t_distance, 0) FROM trip")[1],
        ValueType::float64(true)
    );

    // Comparands whose numeric equality float8 conversion preserves.
    for comparand in [
        "NULL",
        "0.5",
        "-12.34567",
        "1234567890",
        "t_fare",
        "t_tripkey",
    ] {
        ok(&format!(
            "SELECT NULLIF(t_distance, {comparand})::float8 FROM trip"
        ));
    }
    // Without a zero guard the division binds the checked overload: a
    // present zero divisor raises division by zero, as PostgreSQL float8div.
    assert_eq!(
        result_types("SELECT 1.5::float8 / NULLIF(t_distance, 1) FROM trip")[0],
        ValueType::float64(true)
    );
    // A comparand outside the Decimal(15,5) domain could compare equal only
    // after float8 rounding, and a numeric-typed NULLIF stays numeric: these
    // are PostgreSQL's CASE WHEN a = b THEN NULL ELSE a END, compared
    // exactly over the operands' common type.
    for sql in [
        "SELECT NULLIF(t_distance, 0.000001)::float8 FROM trip",
        "SELECT NULLIF(t_distance, 12345678901)::float8 FROM trip",
        "SELECT NULLIF(t_distance, 0) FROM trip",
        "SELECT t_fare / NULLIF(t_distance, 0) FROM trip",
        // numeric / numeric stays numeric division in PostgreSQL.
        "SELECT 1.5 / NULLIF(t_distance, 0) FROM trip",
    ] {
        let compiled = ok(sql);
        assert!(calls(&compiled, Operation::NullIf).is_empty(), "{sql}");
        assert_eq!(calls(&compiled, Operation::CaseWhen).len(), 1, "{sql}");
    }
    assert_eq!(
        result_types("SELECT NULLIF(t_distance, 0) FROM trip")[0].data,
        result_types("SELECT t_distance FROM trip")[0].data
    );
    assert!(result_types("SELECT NULLIF(t_distance, 0) FROM trip")[0].nullable);
    let invalid = bad("SELECT 1.5::float8 / NULLIF(t_distance, 'x') FROM trip");
    assert!(invalid.detail.contains("numeric"), "{invalid:?}");
}

#[test]
fn nullif_over_other_types_is_postgresql_case() {
    for (sql, case) in [
        ("SELECT NULLIF(i4, 0), 7 / NULLIF(i4, 0) FROM numbers", "SELECT CASE WHEN i4 = 0 THEN NULL ELSE i4 END, 7 / CASE WHEN i4 = 0 THEN NULL ELSE i4 END FROM numbers"),
        ("SELECT NULLIF(i4, i8) FROM numbers", "SELECT CASE WHEN i4 = i8 THEN NULL ELSE i4 END FROM numbers"),
        ("SELECT NULLIF(name, 'x') FROM numbers", "SELECT CASE WHEN name = 'x' THEN NULL ELSE name END FROM numbers"),
    ] {
        same(sql, case);
    }
    assert_eq!(
        result_types("SELECT NULLIF(i4, i8) FROM numbers")[0],
        ValueType::int32(true)
    );
}

#[test]
fn nullif_returns_comparison_coerced_first_type() {
    for expression in [
        "NULLIF(1, first_value(2::float8) OVER ())",
        "NULLIF(2::int8, last_value(2::float8) OVER ())",
        "NULLIF(NULL::int4, lag(2::float8) OVER ())",
        "NULLIF(1, lead(NULL::float8, 1, 2::float8) OVER ())",
        "NULLIF(1::numeric, first_value(2::float8) OVER ())",
        "NULLIF(1, CASE WHEN true THEN first_value(2::float8) OVER () END)",
        "NULLIF(1, COALESCE(last_value(NULL::float8) OVER (), 2::float8))",
        "NULLIF(1, lag(2::int4, 1, 3::float8) OVER ())",
        "NULLIF(1, percent_rank() OVER ())",
        "NULLIF(1, cume_dist() OVER ())",
        "NULLIF(1, first_value(2::float8) OVER () + 0::float8)",
        "NULLIF(1, first_value($2::float8) OVER ())",
        "NULLIF(9007199254740993::int8, first_value(9007199254740992::float8) OVER ())",
        "NULLIF(9007199254740993::int8, first_value(0::float8) OVER ())",
    ] {
        let sql = format!("SELECT {expression} AS r");
        let compiled = ok(&sql);
        assert_eq!(
            compiled.plan.graph().result.fields[0].value_type,
            ValueType::float64(true),
            "{sql}"
        );
        assert_eq!(
            compiled.result_columns()[0].sql_type,
            Some(SqlTypeKey::new("pg_catalog", "float8")),
            "{sql}"
        );
        assert_eq!(compiled.result_typmods().collect::<Vec<_>>(), [-1]);
        #[cfg(feature = "reference")]
        assert!(reference::emit_compiled(&compiled, &catalog(), 100_000).is_ok());
        for sql in [
            format!("SELECT {expression} + $1, $1::float8"),
            format!("SELECT {expression} = $1, $1::float8"),
            format!("SELECT x + $1, $1::float8 FROM (SELECT {expression} AS x) s"),
        ] {
            assert_eq!(
                ok(&sql).declarations.parameters["1"],
                ValueType::float64(true),
                "{sql}"
            );
        }
    }
    for (sql, expected) in [
        (
            "SELECT NULLIF(1, first_value(2::int8) OVER ())",
            ValueType::int32(true),
        ),
        (
            "SELECT NULLIF(1::int8, first_value(2::int4) OVER ())",
            ValueType::int64(true),
        ),
        (
            "SELECT NULLIF(1, first_value(2::numeric) OVER ())",
            ValueType::numeric(true),
        ),
        (
            "SELECT NULLIF(1, row_number() OVER ())",
            ValueType::int32(true),
        ),
        ("SELECT NULLIF(1, rank() OVER ())", ValueType::int32(true)),
        (
            "SELECT NULLIF(1, dense_rank() OVER ())",
            ValueType::int32(true),
        ),
        ("SELECT NULLIF(1, ntile(1) OVER ())", ValueType::int32(true)),
        (
            "SELECT NULLIF(i4, first_value(f8) OVER ()) + $1 FROM numbers",
            ValueType::float64(true),
        ),
        (
            "SELECT NULLIF(i8, last_value(f8) OVER ()) + $1 FROM numbers",
            ValueType::float64(true),
        ),
    ] {
        assert_eq!(result_types(sql), vec![expected], "{sql}");
    }
    for sql in [
        "SELECT NULLIF(1::int4, 2::numeric)",
        "SELECT NULLIF(1::int8, 2::numeric)",
        "SELECT NULLIF(1::int4, 2.5) + 1",
        "SELECT NULLIF(1::int8, 2.5) + 1",
        "SELECT NULLIF(i4, 2::numeric) FROM numbers",
        "SELECT NULLIF(i8, 2::numeric) FROM numbers",
        "SELECT NULLIF(NULL::int4, 2::numeric)",
        "SELECT NULLIF(2::int4, 2::numeric)",
        "SELECT NULLIF(NULL::int8, 2::numeric)",
        "SELECT NULLIF(2::int8, 2::numeric)",
        "SELECT NULLIF(2147483647::int4, 0::numeric) + 1",
        "SELECT x FROM (SELECT NULLIF(i4, 0::numeric) AS x FROM numbers) AS derived",
        "SELECT NULLIF($1, 0::numeric)",
    ] {
        assert_eq!(result_types(sql), vec![ValueType::numeric(true)], "{sql}");
    }
    // A non-null last argument makes the COALESCE non-null.
    let sql = "SELECT COALESCE(NULLIF(i4, 0::numeric), 1::numeric) FROM numbers";
    assert_eq!(result_types(sql), vec![ValueType::numeric(false)], "{sql}");
    for (sql_type, field, present) in [
        ("int4", "i4", ValueType::int32(false)),
        ("int8", "i8", ValueType::int64(false)),
    ] {
        let sql = format!("SELECT NULLIF(2::{sql_type}, 0::{sql_type})");
        assert_eq!(result_types(&sql), vec![present.clone()], "{sql}");
        same(&sql, &format!("SELECT '2'::{sql_type}"));
        let nullable = ValueType {
            nullable: true,
            ..present
        };
        for first in ["2", "NULL"] {
            let sql = format!("SELECT NULLIF({first}::{sql_type}, 2::{sql_type})");
            assert_eq!(result_types(&sql), vec![nullable.clone()], "{sql}");
            same(&sql, &format!("SELECT NULL::{sql_type}"));
        }
        for (first, second) in [("2", field), (field, "2")] {
            let sql =
                format!("SELECT NULLIF({first}::{sql_type}, {second}::{sql_type}) FROM numbers");
            assert_eq!(result_types(&sql), vec![nullable.clone()], "{sql}");
        }
        for (first, second) in [("2", "$1"), ("$1", "2")] {
            let sql = format!("SELECT NULLIF({first}::{sql_type}, {second}::{sql_type})");
            let compiled = ok(&sql);
            assert_eq!(
                compiled.plan.graph().result.fields[0].value_type,
                nullable,
                "{sql}"
            );
            assert_eq!(compiled.declarations.parameters["1"], nullable, "{sql}");
        }
    }
    assert_eq!(
        ok("SELECT NULLIF(1::int4, 2.5) + $1")
            .declarations
            .parameters["1"],
        ValueType::numeric(true)
    );
    assert_eq!(
        ok("SELECT NULLIF(1::int4, -2.5) + $1")
            .declarations
            .parameters["1"],
        ValueType::numeric(true)
    );
}

#[test]
fn nullif_composed_operands_infer_parameters() {
    for integer in ["i4", "i8"] {
        for expression in [
            format!("NULLIF(2.5, {integer})"),
            format!("NULLIF({integer}, 2.5)"),
            format!("NULLIF({integer}, 2.5 * 2)"),
            format!("NULLIF({integer}, 2.5 + 0.5)"),
            format!("NULLIF({integer}, CASE WHEN {integer} > 0 THEN 2.5 END)"),
            format!("NULLIF({integer}, COALESCE(2.5, 1.5))"),
            format!("NULLIF({integer}, CASE WHEN {integer} > 0 THEN 2 ELSE 2.5 END)"),
            format!("NULLIF({integer}, COALESCE({integer}, 2.5))"),
            format!("COALESCE(NULLIF({integer}, 2.5 * 2), 0::numeric)"),
            format!("CASE WHEN {integer} > 0 THEN NULLIF({integer}, 2.5) ELSE 0::numeric END"),
        ] {
            for sql in [
                format!("SELECT {expression} + $1, $1::numeric FROM numbers"),
                format!("SELECT {expression} = $1, $1::numeric FROM numbers"),
                format!(
                    "SELECT x + $1, $1::numeric FROM (SELECT {expression} AS x FROM numbers) s"
                ),
            ] {
                assert_eq!(
                    ok(&sql).declarations.parameters["1"],
                    ValueType::numeric(true),
                    "{sql}"
                );
            }
        }
    }
    assert_eq!(
        ok("SELECT NULLIF(i4, 2.5 * $2) + $1, $1::numeric, $2::numeric FROM numbers")
            .declarations
            .parameters,
        [
            ("1".into(), ValueType::numeric(true)),
            ("2".into(), ValueType::numeric(true))
        ]
        .into()
    );
    for expression in ["NULLIF(NULL, i4)", "NULLIF('1', i4)", "NULLIF($2, i4)"] {
        let sql = format!("SELECT {expression} + $1 FROM numbers");
        assert_eq!(
            ok(&sql).declarations.parameters["1"],
            ValueType::int32(true),
            "{sql}"
        );
    }
    for (expression, expected) in [
        ("NULLIF(i4, i8)", ValueType::int32(true)),
        ("NULLIF(i8, i4)", ValueType::int64(true)),
        ("NULLIF(NULL, i8)", ValueType::int64(true)),
    ] {
        assert_eq!(
            ok(&format!("SELECT {expression} + $1 FROM numbers"))
                .declarations
                .parameters["1"],
            expected,
            "{expression}"
        );
    }
    assert!(matches!(
        compile("SELECT NULLIF($1, $2) + $3", &catalog(), &SqlLimits::default()),
        CompileOutcome::NeedsBindings(d) if d.code == SqlCode::MissingDeclaration
    ));
    for sql in [
        "SELECT NULLIF((SELECT MIN(t_fare) FROM trip), 0::numeric) + $1, $1::numeric",
        "SELECT NULLIF(t_fare, (SELECT MIN(t_fare) FROM trip)) + $1, $1::numeric FROM trip",
    ] {
        assert_eq!(
            ok(sql).declarations.parameters["1"],
            ValueType::numeric(true),
            "{sql}"
        );
    }
    let mut declared = catalog();
    let parameter = ValueType::decimal(15, 5, true);
    declared.parameters.insert(1, parameter.clone());
    declared
        .parameter_types
        .insert(1, SqlTypeKey::new("pg_catalog", "numeric"));
    let CompileOutcome::Compiled(compiled) = compile(
        "SELECT NULLIF(t_fare, 0::numeric) = $1 FROM trip",
        &declared,
        &SqlLimits::default(),
    ) else {
        panic!("declared numeric parameter must retain its precision")
    };
    assert_eq!(compiled.declarations.parameters["1"], parameter);
}

fn ordering(compiled: &CompiledSql) -> Vec<(Operation, String)> {
    compiled
        .plan
        .graph()
        .expressions
        .iter()
        .filter_map(|e| match &e.kind {
            BoundExprKind::Call {
                operation: operation @ (Operation::LessThan | Operation::LessEqual),
                overload,
                ..
            } => Some((*operation, overload.clone())),
            _ => None,
        })
        .collect()
}

#[test]
fn ordering_operators_are_canonical_over_every_total_order() {
    // `a > b` is `b < a` and `a >= b` is `b <= a`: one occurrence per operand.
    same(
        "SELECT count(*) FROM trip WHERE t_tripkey >= 5",
        "SELECT count(*) FROM trip WHERE 5 <= t_tripkey",
    );
    same(
        "SELECT count(*) FROM trip WHERE t_tripkey > 5",
        "SELECT count(*) FROM trip WHERE 5 < t_tripkey",
    );
    same(
        "SELECT count(*) FROM trip WHERE t_tripkey <= t_custkey",
        "SELECT count(*) FROM trip WHERE t_custkey >= t_tripkey",
    );
    same(
        "SELECT count(*) FROM trip WHERE 3000000000 >= t_custkey",
        "SELECT count(*) FROM trip WHERE t_custkey <= 3000000000",
    );
    assert_eq!(
        ordering(&ok("SELECT count(*) FROM trip WHERE t_tripkey >= 5")),
        [(Operation::LessEqual, "int64".into())]
    );
    assert!(calls(
        &ok("SELECT count(*) FROM trip WHERE t_tripkey >= 5"),
        Operation::Not
    )
    .is_empty());
    // NULL operands propagate.
    assert_eq!(
        result_types("SELECT i8 >= 1, 1 <= i8, t_tripkey >= 1, i4 < 2 FROM numbers, trip"),
        [
            ValueType::boolean(true),
            ValueType::boolean(true),
            ValueType::boolean(false),
            ValueType::boolean(true),
        ]
    );
    same(
        "SELECT i8 >= NULL FROM numbers",
        "SELECT NULL <= i8 FROM numbers",
    );

    // Float64, Decimal, Timestamp and Duration orders with exact constants.
    for (sql, overload) in [
        ("SELECT f8 <= 1.5, f8 < 2 FROM numbers", "float64"),
        ("SELECT t_distance > 0, t_distance >= 0.0001 FROM trip", "decimal"),
        (
            "SELECT t_pickuptime >= TIMESTAMP '1995-01-01', t_pickuptime < '1996-01-01' FROM trip",
            "timestamp",
        ),
        (
            "SELECT t_dropofftime - t_pickuptime > INTERVAL '2 hours',              t_dropofftime - t_pickuptime <= '1 day 02:00:00' FROM trip",
            "duration",
        ),
    ] {
        let found = ordering(&ok(sql));
        assert_eq!(found.len(), 2, "{sql}");
        assert!(found.iter().all(|(_, o)| o == overload), "{sql}: {found:?}");
    }
    same(
        "SELECT count(*) FROM trip WHERE t_pickuptime >= TIMESTAMP '1995-01-01'",
        "SELECT count(*) FROM trip WHERE t_pickuptime >= '1995-01-01 00:00:00'",
    );
    same(
        "SELECT count(*) FROM trip WHERE t_distance > 0.50",
        "SELECT count(*) FROM trip WHERE t_distance > '0.50'::numeric",
    );
    // A float8 context converts a numeric constant exactly as float8 input.
    same(
        "SELECT f8 < 0.5::numeric FROM numbers",
        "SELECT f8 < 0.5 FROM numbers",
    );

    for sql in [
        "SELECT z_name >= 'a' FROM zone",
        "SELECT t_pickuptime < 1 FROM trip",
        "SELECT t_pickuptime < '1995-02-30' FROM trip",
        "SELECT t_dropofftime - t_pickuptime > INTERVAL '1 month' FROM trip",
    ] {
        bad(sql);
    }
}

#[test]
fn exact_constants_take_postgresql_types() {
    assert_eq!(
        result_types(
            "SELECT 1.20, 9223372036854775808, -0.5, 1e3::numeric, TIMESTAMP '2000-02-29 12:00:00',              INTERVAL '90 minutes', t_distance::numeric, t_pickuptime::timestamp FROM trip"
        ),
        [
            ValueType::decimal(3, 2, false),
            ValueType::decimal(19, 0, false),
            ValueType::decimal(1, 1, false),
            ValueType::decimal(4, 0, false),
            ValueType::timestamp(TimeUnit::Microsecond, false),
            ValueType::duration(TimeUnit::Microsecond, false),
            ValueType::decimal(15, 5, false),
            ValueType::timestamp(TimeUnit::Millisecond, false),
        ]
    );
    // A zone on a timestamp without time zone is checked and ignored, and
    // `epoch` is 1970-01-01 00:00:00, as PostgreSQL reads them.
    same(
        "SELECT TIMESTAMP '1999-01-01 10:00:00+02', TIMESTAMP 'epoch'",
        "SELECT TIMESTAMP '1999-01-01 10:00:00', TIMESTAMP '1970-01-01'",
    );
    for sql in [
        "SELECT TIMESTAMP 'infinity'",
        "SELECT TIMESTAMP 'now'",
        "SELECT '1.5x'::numeric",
        "SELECT t_tripkey::numeric FROM trip",
    ] {
        bad(sql);
    }
}

#[test]
fn sum_min_and_max_are_aggregates() {
    assert_eq!(
        result_types(
            "SELECT SUM(t_fare), SUM(t_tripkey), MIN(t_distance), MAX(t_pickuptime),              SUM(t_dropofftime - t_pickuptime) FROM trip"
        ),
        [
            ValueType::decimal(38, 5, true),
            ValueType::decimal(38, 0, true),
            ValueType::decimal(15, 5, true),
            ValueType::timestamp(TimeUnit::Millisecond, true),
            ValueType::duration(TimeUnit::Microsecond, true),
        ]
    );
    assert_eq!(
        result_types("SELECT SUM(i4), SUM(f8), MIN(name), MAX(i8) FROM numbers"),
        [
            ValueType::int64(true),
            ValueType::float64(true),
            ValueType::text(true),
            ValueType::int64(true),
        ]
    );
    // bytea orders by unsigned bytes, a proper prefix first (byteacmp).
    assert_eq!(
        result_types("SELECT MIN(z_boundary), MAX(t_pickuploc) FROM zone, trip"),
        [ValueType::binary(true), ValueType::binary(true)]
    );
    // One aggregate per distinct argument; usable in HAVING.
    ok("SELECT z_zonekey, MAX(z_name) FROM zone GROUP BY z_zonekey HAVING MAX(z_name) = 'x'");
    for sql in [
        "SELECT SUM(z_name) FROM zone",
        "SELECT SUM(z_boundary) FROM zone",
        "SELECT t_tripkey FROM trip WHERE SUM(t_fare) > 0",
        "SELECT SUM(t_fare) FILTER (WHERE t_fare) FROM trip",
        "SELECT abs(DISTINCT t_fare) FROM trip",
    ] {
        bad(sql);
    }
    // DISTINCT and FILTER are aggregate meaning, bound for the planner.
    ok("SELECT SUM(DISTINCT t_fare), MAX(t_fare) FILTER (WHERE t_fare > 1) FROM trip");
}

#[test]
fn sum_min_and_max_take_exactly_one_argument() {
    // PostgreSQL: "function sum() does not exist" for `sum(*)` and `sum()`,
    // and no two-argument MIN/MAX. None of these may panic or drop arguments.
    for sql in [
        "SELECT SUM(*) FROM numbers",
        "SELECT MIN(*) FROM numbers",
        "SELECT MAX(*) FROM numbers",
        "SELECT SUM() FROM numbers",
        "SELECT MIN() FROM numbers",
        "SELECT MAX() FROM numbers",
        "SELECT MIN(i8, f8) FROM numbers",
        "SELECT MAX(i8, 1) FROM numbers",
        "SELECT SUM(i8, i8) FROM numbers",
    ] {
        let diagnostic = bad(sql);
        assert_eq!(diagnostic.code, SqlCode::UndefinedFunction, "{sql}");
    }
}

/// Aggregate ORDER BY is valid PostgreSQL whose order decides an ordered
/// aggregate's result (`ST_Collect(g ORDER BY k)` lists its members in `k`
/// order). The canonical aggregate contract has no ordered form, so the
/// frontend refuses it as unsupported meaning at the aggregate call.
#[test]
fn aggregate_order_by_is_unsupported_meaning() {
    for (sql, call) in [
        ("SELECT count(i8 ORDER BY f8) FROM numbers", "count"),
        (
            "SELECT array_agg(i8 ORDER BY f8 DESC) FROM numbers",
            "array_agg",
        ),
        (
            "SELECT ST_Collect(ST_GeomFromWKB(z_boundary) ORDER BY z_zonekey) FROM zone",
            "ST_Collect",
        ),
        (
            "SELECT z_name, ST_Collect(ST_GeomFromWKB(z_boundary) ORDER BY z_zonekey DESC) \
             FROM zone GROUP BY z_name",
            "ST_Collect",
        ),
        (
            "SELECT ST_Collect(array_agg(ST_GeomFromWKB(z_boundary) ORDER BY z_zonekey)) FROM zone",
            "array_agg",
        ),
    ] {
        let diagnostic = bad(sql);
        assert_eq!(
            diagnostic.code,
            SqlCode::Unsupported,
            "{sql}: {diagnostic:?}"
        );
        assert_eq!(
            diagnostic.binder.as_ref().map(|d| d.code),
            None,
            "{sql}: {diagnostic:?}"
        );
        assert_eq!(
            diagnostic.offset,
            sql.find(&format!("{call}(")),
            "{sql}: {diagnostic:?}"
        );
    }
}

/// The value types of every Sort key, in relation then key order.
fn sort_key_types(compiled: &CompiledSql) -> Vec<DataType> {
    let graph = compiled.plan.graph();
    graph
        .relations
        .iter()
        .filter_map(|r| match &r.kind {
            BoundRelationKind::Sort { keys, .. } => Some(keys),
            _ => None,
        })
        .flatten()
        .map(|key| {
            graph.expressions[key.expression.0 as usize]
                .value_type
                .data
                .clone()
        })
        .collect()
}

#[test]
fn text_and_numeric_sort_keys_bind() {
    // Text keys order by their UTF-8 bytes (PostgreSQL C collation); AVG over
    // Decimal is Numeric and orders by its rounded numeric_div value.
    let text = DataType::Text {
        encoding: TextEncoding::Utf8,
        comparison: TextComparison::Binary,
    };
    assert_eq!(
        sort_key_types(&ok(
            "SELECT z_name, z_zonekey FROM zone ORDER BY z_name DESC, z_zonekey LIMIT 5"
        )),
        [text.clone(), DataType::Int64]
    );
    assert_eq!(
        sort_key_types(&ok("SELECT name FROM numbers ORDER BY name NULLS FIRST")),
        [text.clone()]
    );
    assert_eq!(
        sort_key_types(&ok(
            "SELECT z.z_name, AVG(t.t_fare) AS avg_fare FROM trip t, zone z \
             WHERE ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary)) \
             GROUP BY z.z_name ORDER BY avg_fare DESC, z.z_name"
        )),
        [DataType::Numeric, text]
    );
    // Boolean keys order FALSE before TRUE.
    assert_eq!(
        sort_key_types(&ok(
            "SELECT i8, i8 > 1 AS big FROM numbers ORDER BY big DESC NULLS LAST, i8"
        )),
        [DataType::Boolean, DataType::Int64]
    );
}

#[test]
fn bool_and_and_bool_or_are_boolean_min_and_max() {
    assert_eq!(
        result_types("SELECT bool_and(i8 > 1), every(i8 > 1), bool_or(name IS NULL) FROM numbers"),
        [
            ValueType::boolean(true),
            ValueType::boolean(true),
            ValueType::boolean(true),
        ]
    );
    let compiled = ok(
        "SELECT i4, bool_and(i8 > 1), every(i8 > 1), bool_or(i8 > 1) \
         FROM numbers GROUP BY i4 HAVING bool_or(name = 'x')",
    );
    let aggregates: Vec<_> = compiled
        .plan
        .graph()
        .relations
        .iter()
        .find_map(|r| match &r.kind {
            BoundRelationKind::Aggregate { aggregates, .. } => Some(aggregates.clone()),
            _ => None,
        })
        .unwrap()
        .into_iter()
        .map(|aggregate| aggregate.function)
        .collect();
    // every() and bool_and() over one argument are one MIN.
    assert_eq!(
        aggregates,
        [
            BoundAggregateFunction::Min,
            BoundAggregateFunction::Max,
            BoundAggregateFunction::Max,
        ]
    );
    for sql in [
        "SELECT bool_and(i8) FROM numbers",
        "SELECT bool_or(*) FROM numbers",
        "SELECT i8 FROM numbers WHERE bool_or(i8 > 1)",
        // PostgreSQL has no MIN/MAX over Boolean.
        "SELECT min(i8 > 1) FROM numbers",
    ] {
        bad(sql);
    }
}

#[test]
fn select_distinct_groups_every_selected_output() {
    let compiled = ok("SELECT DISTINCT i8 > 1 AS big, name FROM numbers ORDER BY big, name");
    let relations = &compiled.plan.graph().relations;
    assert!(
        relations.iter().any(|r| matches!(
            &r.kind,
            BoundRelationKind::Aggregate { keys, aggregates, .. }
                if keys.len() == 2 && aggregates.is_empty()
        )),
        "{relations:?}"
    );
    let diagnostic = bad("SELECT DISTINCT name FROM numbers ORDER BY i8 LIMIT 3");
    assert!(
        diagnostic.detail.contains("must appear in select list"),
        "{diagnostic:?}"
    );
    // float8 outputs group under PostgreSQL's float8 equality.
    assert_eq!(
        result_types("SELECT DISTINCT f8 FROM numbers"),
        [ValueType::float64(true)]
    );
    // Geometry and bytea outputs are valid DISTINCT keys in SQL that the
    // grouping contract does not define yet: a capability refusal naming
    // SELECT DISTINCT, not an invalid-aggregate diagnostic.
    for sql in [
        "SELECT DISTINCT ST_GeomFromWKB(t_pickuploc) AS g FROM trip",
        "SELECT DISTINCT t_pickuploc FROM trip",
    ] {
        let diagnostic = bad(sql);
        assert_eq!(
            diagnostic.code,
            SqlCode::Unsupported,
            "{sql}: {diagnostic:?}"
        );
        assert_eq!(
            diagnostic.subject,
            SqlSubject::Text("SELECT DISTINCT".into()),
            "{sql}: {diagnostic:?}"
        );
    }
}

#[test]
fn distinct_ordering_resolves_selected_expressions() {
    for (sql, ordinal) in [
        (
            "SELECT DISTINCT i4 FROM numbers ORDER BY numbers.i4",
            "SELECT DISTINCT i4 FROM numbers ORDER BY 1",
        ),
        (
            "SELECT DISTINCT numbers.i4 FROM numbers ORDER BY i4 DESC NULLS FIRST",
            "SELECT DISTINCT numbers.i4 FROM numbers ORDER BY 1 DESC NULLS FIRST",
        ),
        (
            "SELECT DISTINCT i4 + 1 AS shifted FROM numbers ORDER BY numbers.i4 + 1",
            "SELECT DISTINCT i4 + 1 AS shifted FROM numbers ORDER BY 1",
        ),
        (
            "SELECT DISTINCT numbers.i4 + 1 AS shifted FROM numbers ORDER BY i4 + 1",
            "SELECT DISTINCT numbers.i4 + 1 AS shifted FROM numbers ORDER BY 1",
        ),
        (
            "SELECT DISTINCT i4 AS left_key, i4 AS right_key FROM numbers ORDER BY numbers.i4 DESC NULLS FIRST, right_key ASC NULLS LAST",
            "SELECT DISTINCT i4 AS left_key, i4 AS right_key FROM numbers ORDER BY 1 DESC NULLS FIRST, 2 ASC NULLS LAST",
        ),
        (
            "SELECT DISTINCT i4 AS left_key, i4 AS right_key FROM numbers ORDER BY numbers.i4 DESC NULLS FIRST, 1 ASC NULLS LAST",
            "SELECT DISTINCT i4 AS left_key, i4 AS right_key FROM numbers ORDER BY 1 DESC NULLS FIRST",
        ),
        (
            "SELECT DISTINCT i4 AS i8 FROM numbers ORDER BY i8",
            "SELECT DISTINCT i4 AS i8 FROM numbers ORDER BY 1",
        ),
        (
            "SELECT DISTINCT i4 AS x, i4 AS x FROM numbers ORDER BY x",
            "SELECT DISTINCT i4 AS x, i4 AS x FROM numbers ORDER BY 1",
        ),
    ] {
        same(sql, ordinal);
    }
    for sql in [
        "SELECT DISTINCT i4 FROM numbers ORDER BY numbers.i8",
        "SELECT DISTINCT i4 AS i8 FROM numbers ORDER BY numbers.i8",
    ] {
        assert_eq!(bad(sql).code, SqlCode::InvalidName, "{sql}");
    }
    assert_eq!(
        bad("SELECT DISTINCT i4 AS x, i8 AS x FROM numbers ORDER BY x").code,
        SqlCode::AmbiguousName
    );
    assert_eq!(
        bad("SELECT DISTINCT i4 FROM numbers n ORDER BY numbers.i4").code,
        SqlCode::InvalidName
    );
}

#[test]
fn distinct_ordering_matches_selected_parameters_and_identity_casts() {
    for (sql, ordinal) in [
        (
            "SELECT DISTINCT i4 + $1 AS x FROM numbers ORDER BY numbers.i4 + $1",
            "SELECT DISTINCT i4 + $1 AS x FROM numbers ORDER BY 1",
        ),
        (
            "SELECT DISTINCT i4 + $1 AS x FROM numbers ORDER BY numbers.i4 + $1::int4",
            "SELECT DISTINCT i4 + $1 AS x FROM numbers ORDER BY 1",
        ),
        (
            "SELECT DISTINCT i4 FROM numbers ORDER BY numbers.i4::int4",
            "SELECT DISTINCT i4 FROM numbers ORDER BY 1",
        ),
        (
            "SELECT DISTINCT i4 + 1 FROM numbers ORDER BY numbers.i4 + 1::int4",
            "SELECT DISTINCT i4 + 1 FROM numbers ORDER BY 1",
        ),
        (
            "SELECT DISTINCT i4::int4 FROM numbers ORDER BY numbers.i4",
            "SELECT DISTINCT i4::int4 FROM numbers ORDER BY 1",
        ),
        (
            "SELECT DISTINCT (i4 + 1)::int4 FROM numbers ORDER BY numbers.i4 + 1",
            "SELECT DISTINCT (i4 + 1)::int4 FROM numbers ORDER BY 1",
        ),
        (
            "SELECT DISTINCT 1 FROM numbers ORDER BY 1::int4",
            "SELECT DISTINCT 1 FROM numbers ORDER BY 1",
        ),
    ] {
        same(sql, ordinal);
    }
    for sql in [
        "SELECT DISTINCT i4 FROM numbers ORDER BY numbers.i4::int8",
        "SELECT DISTINCT i4 + 1 FROM numbers ORDER BY numbers.i4 + 1::int8",
    ] {
        assert_eq!(bad(sql).code, SqlCode::InvalidName, "{sql}");
    }
    let sql = "SELECT DISTINCT i4 + $1 FROM numbers ORDER BY numbers.i4 + $2";
    let mut declared = catalog();
    declared.parameters.insert(2, ValueType::int32(true));
    declared
        .parameter_types
        .insert(2, SqlTypeKey::new("pg_catalog", "int4"));
    let CompileOutcome::Invalid(diagnostic) = compile(sql, &declared, &SqlLimits::default()) else {
        panic!("expected an unselected ordering key: {sql}");
    };
    assert_eq!(diagnostic.code, SqlCode::InvalidName);
}

#[test]
fn ordering_identity_defers_source_errors_to_the_owning_clause() {
    for sql in [
        "SELECT DISTINCT i4 FROM numbers ORDER BY numbers",
        "SELECT DISTINCT i4 FROM numbers ORDER BY numbers IS NULL",
    ] {
        assert_eq!(bad(sql).code, SqlCode::InvalidName, "{sql}");
    }
    for (sql, name) in [
        (
            "SELECT i4 FROM numbers GROUP BY nosuch ORDER BY numbers IS NULL",
            "nosuch",
        ),
        ("SELECT i4 FROM numbers ORDER BY nosuch, numbers", "nosuch"),
        (
            "SELECT i4 AS x, i8 AS x FROM numbers ORDER BY nosuch, x",
            "nosuch",
        ),
        (
            "SELECT a.i4 FROM numbers a, numbers b ORDER BY nosuch, i4 + 1",
            "nosuch",
        ),
    ] {
        let diagnostic = bad(sql);
        assert_eq!(
            diagnostic.code,
            SqlCode::InvalidName,
            "{sql}: {diagnostic:?}"
        );
        assert_eq!(diagnostic.subject, SqlSubject::Name(vec![name.into()]));
        assert_eq!(diagnostic.offset, sql.find(name), "{sql}: {diagnostic:?}");
    }
    let sql = "SELECT a.i4 FROM numbers a, numbers b ORDER BY i4 + 1";
    let diagnostic = bad(sql);
    assert_eq!(diagnostic.code, SqlCode::AmbiguousName);
    assert_eq!(diagnostic.subject, SqlSubject::Name(vec!["i4".into()]));
    assert_eq!(diagnostic.offset, sql.rfind("i4"));
}

#[test]
fn distinct_ordering_validates_legal_aggregate_before_selected_key() {
    let sql = "SELECT DISTINCT count(*) FROM numbers ORDER BY sum(i4)";
    let diagnostic = bad(sql);
    assert_eq!(diagnostic.code, SqlCode::InvalidName, "{diagnostic:?}");
    assert_eq!(diagnostic.subject, SqlSubject::Text("ORDER BY".into()));
    assert_eq!(diagnostic.offset, Some(47));
}

#[test]
fn distinct_ordering_preserves_aggregate_and_source_errors() {
    for (sql, code, subject, name) in [
        (
            "SELECT DISTINCT count(*) FROM numbers ORDER BY sum(count(*))",
            SqlCode::InvalidAggregate,
            SqlSubject::Text("count".into()),
            "count",
        ),
        (
            "SELECT DISTINCT count(*) FROM numbers ORDER BY sum(nosuch)",
            SqlCode::InvalidName,
            SqlSubject::Name(vec!["nosuch".into()]),
            "nosuch",
        ),
        (
            "SELECT DISTINCT i4 FROM numbers ORDER BY i4 + nosuch",
            SqlCode::InvalidName,
            SqlSubject::Name(vec!["nosuch".into()]),
            "nosuch",
        ),
    ] {
        let diagnostic = bad(sql);
        assert_eq!(diagnostic.code, code, "{sql}: {diagnostic:?}");
        assert_eq!(diagnostic.subject, subject, "{sql}: {diagnostic:?}");
        assert_eq!(diagnostic.offset, sql.rfind(name), "{sql}: {diagnostic:?}");
    }
}

#[test]
fn selected_identity_preserves_aggregate_and_ordinary_sort_resolution() {
    same(
        "SELECT i4, count(*) FROM numbers GROUP BY i4 ORDER BY numbers.i4",
        "SELECT i4, count(*) FROM numbers GROUP BY i4 ORDER BY 1",
    );
    same(
        "SELECT i4 FROM numbers ORDER BY numbers.i4 DESC LIMIT 2",
        "SELECT i4 FROM numbers ORDER BY 1 DESC LIMIT 2",
    );
}

/// A scalar subquery HAVING reads is a constant over the aggregate's
/// output: it is joined after the Aggregate, so the filter's field is in
/// scope there. A target outside every aggregate argument binds the same way.
#[test]
fn scalar_subquery_after_aggregation_joins_the_aggregate_output() {
    for sql in [
        "SELECT t.t_custkey, COUNT(*) AS n FROM trip t GROUP BY t.t_custkey \
         HAVING AVG(t.t_fare) > (SELECT AVG(u.t_fare) FROM trip u)",
        "SELECT COUNT(*) AS n, (SELECT MAX(z.z_zonekey) FROM zone z) AS k FROM trip t",
    ] {
        let compiled = ok(sql);
        let relations = &compiled.plan.graph().relations;
        let aggregates: Vec<_> = relations
            .iter()
            .filter(|r| matches!(r.kind, BoundRelationKind::Aggregate { .. }))
            .map(|r| r.id)
            .collect();
        assert!(
            relations.iter().any(|r| matches!(
                r.kind,
                BoundRelationKind::Join { left, .. } if aggregates.contains(&left)
            )),
            "{sql}"
        );
    }
}

#[test]
fn derived_tables_need_no_alias() {
    // PostgreSQL 16 and later: an unaliased derived table's columns resolve
    // unqualified, and no name qualifies them.
    same(
        "SELECT k FROM (SELECT z_zonekey AS k FROM zone)",
        "SELECT s.k FROM (SELECT z_zonekey AS k FROM zone) s",
    );
    ok("SELECT k, j FROM (SELECT z_zonekey AS k FROM zone), (SELECT z_zonekey AS j FROM zone)");
    for sql in [
        "SELECT unnamed_subquery.k FROM (SELECT z_zonekey AS k FROM zone)",
        "SELECT zone.k FROM (SELECT z_zonekey AS k FROM zone)",
    ] {
        assert_eq!(bad(sql).code, SqlCode::InvalidName, "{sql}");
    }
}

#[test]
fn ordering_reuses_selected_targets_and_keeps_first_specification() {
    for limit in ["", " LIMIT 3"] {
        for selected in ["rn", "2"] {
            let compiled = ok(&format!(
                "SELECT name, row_number() OVER (ORDER BY i8) AS rn FROM numbers \
                 ORDER BY i4 ASC NULLS LAST, {selected} DESC NULLS FIRST, \
                 numbers.i4 DESC NULLS FIRST, {selected} ASC NULLS LAST{limit}"
            ));
            let graph = compiled.plan.graph();
            let keys = graph
                .relations
                .iter()
                .find_map(|r| match &r.kind {
                    BoundRelationKind::Sort { keys, .. } => Some(keys),
                    _ => None,
                })
                .unwrap();
            assert_eq!(keys.len(), 2);
            assert_eq!(
                (keys[0].direction, keys[0].nulls),
                (SortDirection::Ascending, NullPlacement::Last)
            );
            assert_eq!(
                (keys[1].direction, keys[1].nulls),
                (SortDirection::Descending, NullPlacement::First)
            );
            let window = graph
                .relations
                .iter()
                .find_map(|r| match &r.kind {
                    BoundRelationKind::Window { functions, .. } => Some(functions),
                    _ => None,
                })
                .unwrap();
            assert_eq!(window.len(), 1);
            assert!(
                matches!(graph.expressions[keys[1].expression.0 as usize].kind,
                BoundExprKind::Field { field } if field == window[0].output)
            );
            #[cfg(feature = "reference")]
            assert!(reference::emit_compiled(&compiled, &catalog(), 1_000_000).is_ok());
        }
        for hidden in ["", "i4, "] {
            let compiled = ok(&format!("SELECT i8 AS a, i8 AS b FROM numbers ORDER BY {hidden}a DESC NULLS LAST, 1 ASC NULLS FIRST, b, 2 DESC{limit}"));
            let graph = compiled.plan.graph();
            let keys = graph
                .relations
                .iter()
                .find_map(|r| match &r.kind {
                    BoundRelationKind::Sort { keys, .. } => Some(keys),
                    _ => None,
                })
                .unwrap();
            assert_eq!(keys.len(), if hidden.is_empty() { 2 } else { 3 });
            let offset = usize::from(!hidden.is_empty());
            assert_eq!(
                (keys[offset].direction, keys[offset].nulls),
                (SortDirection::Descending, NullPlacement::Last)
            );
            assert_eq!(
                (keys[offset + 1].direction, keys[offset + 1].nulls),
                (SortDirection::Ascending, NullPlacement::Last)
            );
            if hidden.is_empty() {
                assert_ne!(
                    graph.expressions[keys[0].expression.0 as usize].kind,
                    graph.expressions[keys[1].expression.0 as usize].kind
                );
            }
            #[cfg(feature = "reference")]
            assert!(reference::emit_compiled(&compiled, &catalog(), 1_000_000).is_ok());
        }
        assert_eq!(
            bad(&format!(
                "SELECT count(*) FROM numbers ORDER BY max(i8){limit}"
            ))
            .code,
            SqlCode::Unsupported
        );
        ok(&format!(
            "SELECT count(*) AS n FROM numbers ORDER BY n, 1 DESC{limit}"
        ));
        ok(&format!("SELECT row_number() OVER (ORDER BY i8) > 2 AS late FROM numbers ORDER BY i4, late{limit}"));
    }
}

#[test]
fn aggregate_only_ordering_is_unsupported() {
    for limit in ["", " LIMIT 3"] {
        for query in [
            "SELECT 1 FROM numbers ORDER BY max(i8)",
            "SELECT 1 AS one FROM numbers ORDER BY one, max(i8)",
            "SELECT 1 FROM numbers ORDER BY max(i8) IS NOT NULL",
        ] {
            let sql = format!("{query}{limit}");
            assert_eq!(bad(&sql).code, SqlCode::Unsupported, "{sql}");
        }
    }
}

#[test]
fn aggregate_only_ordering_keeps_valid_parameter_keys_unsupported() {
    for limit in ["", " LIMIT 3"] {
        let sql = format!("SELECT 1 FROM numbers ORDER BY max(i8) + $1{limit}");
        assert_eq!(bad(&sql).code, SqlCode::Unsupported, "{sql}");
    }
}

#[test]
fn aggregate_only_ordering_keeps_invalid_hidden_keys_typed() {
    let mut wrong = Vec::new();
    for limit in ["", " LIMIT 3"] {
        for (keys, code) in [
            ("max(i8), i4", SqlCode::InvalidAggregate),
            ("i4, max(i8)", SqlCode::InvalidAggregate),
            ("max(i8), row_number()", SqlCode::InvalidAggregate),
            ("row_number(), max(i8)", SqlCode::InvalidAggregate),
            ("nope, max(i8)", SqlCode::InvalidName),
            ("max(nope)", SqlCode::InvalidName),
            ("max(i8) + nope", SqlCode::InvalidName),
            ("max(i8), nope", SqlCode::InvalidName),
            ("sum(name)", SqlCode::UndefinedFunction),
            ("max(i8) AND true", SqlCode::TypeMismatch),
        ] {
            let sql = format!("SELECT 1 FROM numbers ORDER BY {keys}{limit}");
            let actual = bad(&sql).code;
            if actual != code {
                wrong.push(format!("{sql}: got {actual:?}, expected {code:?}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

#[test]
fn aggregate_only_ordering_keeps_ungrouped_error_before_capability_refusal() {
    let mut wrong = Vec::new();
    for limit in ["", " LIMIT 3"] {
        for order in [
            "i4, array_agg(i8)",
            "array_agg(i8), i4",
            "i4, max(i8 ORDER BY i4)",
            "max(i8 ORDER BY i4), i4",
        ] {
            let sql = format!("SELECT 1 FROM numbers ORDER BY {order}{limit}");
            let diagnostic = bad(&sql);
            let column_offset = if order.starts_with("i4, ") {
                sql.find("ORDER BY ").unwrap() + "ORDER BY ".len()
            } else {
                sql.rfind(", i4").unwrap() + 2
            };
            if diagnostic.code != SqlCode::InvalidAggregate
                || diagnostic.subject != SqlSubject::Name(vec!["i4".into()])
                || diagnostic.offset != Some(column_offset)
            {
                wrong.push(format!("{sql}: {diagnostic:?}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

#[test]
fn aggregate_only_ordering_keeps_later_semantic_errors_after_capability_refusal() {
    let mut wrong = Vec::new();
    for limit in ["", " LIMIT 3"] {
        for (order, code, subject) in [
            (
                "i4, array_agg(i8), max(nope)",
                SqlCode::InvalidName,
                SqlSubject::Name(vec!["nope".into()]),
            ),
            (
                "array_agg(i8), i4, max(nope)",
                SqlCode::InvalidName,
                SqlSubject::Name(vec!["nope".into()]),
            ),
            (
                "i4, array_agg(i8), sum(name)",
                SqlCode::UndefinedFunction,
                SqlSubject::Symbol(vec!["sum".into()]),
            ),
            (
                "array_agg(i8), i4, max(count(*))",
                SqlCode::InvalidAggregate,
                SqlSubject::Text("count".into()),
            ),
        ] {
            let sql = format!("SELECT 1 FROM numbers ORDER BY {order}{limit}");
            let diagnostic = bad(&sql);
            if diagnostic.code != code || diagnostic.subject != subject {
                wrong.push(format!(
                    "{sql}: {diagnostic:?}, expected {code:?} {subject:?}"
                ));
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

#[test]
fn aggregate_ordering_keeps_invalid_contexts_invalid() {
    for sql in [
        "SELECT i8 FROM numbers ORDER BY max(i8)",
        "SELECT i8, count(*) FROM numbers ORDER BY max(i8)",
        "SELECT 1 FROM numbers WHERE max(i8) > 0",
        "SELECT 1 FROM numbers GROUP BY max(i8)",
        "SELECT 1 FROM numbers ORDER BY max(count(*))",
        "SELECT 1 FROM numbers ORDER BY max(count(*)) LIMIT 3",
    ] {
        assert_eq!(bad(sql).code, SqlCode::InvalidAggregate, "{sql}");
    }
}

#[test]
fn invalid_hidden_aggregate_order_keys_keep_typed_errors() {
    for limit in ["", " LIMIT 2"] {
        for (hidden, expected) in [
            ("max(count(*))", SqlCode::InvalidAggregate),
            ("i4", SqlCode::InvalidAggregate),
            ("max(nope)", SqlCode::InvalidName),
            ("max(name) + 1", SqlCode::TypeMismatch),
        ] {
            for order in [format!("{hidden}, n"), format!("n, {hidden}")] {
                let sql = format!("SELECT count(*) AS n FROM numbers ORDER BY {order}{limit}");
                assert_eq!(bad(&sql).code, expected, "{sql}");
            }
        }
        for (order, expected) in [
            ("max(nope), i4, n", SqlCode::InvalidName),
            ("i4, max(nope), n", SqlCode::InvalidName),
            ("nope, i4, n", SqlCode::InvalidName),
            ("i4, nope, n", SqlCode::InvalidName),
            ("max(name) + 1, i4, n", SqlCode::TypeMismatch),
            ("i4, max(name) + 1, n", SqlCode::TypeMismatch),
        ] {
            let sql = format!("SELECT count(*) AS n FROM numbers ORDER BY {order}{limit}");
            assert_eq!(bad(&sql).code, expected, "{sql}");
        }
        for order in ["max(count(*)), i4, n", "i4, max(count(*)), n"] {
            let sql = format!("SELECT count(*) AS n FROM numbers ORDER BY {order}{limit}");
            let diagnostic = bad(&sql);
            assert_eq!(diagnostic.code, SqlCode::InvalidAggregate, "{sql}");
            assert_eq!(
                diagnostic.subject,
                SqlSubject::Text("count".into()),
                "{sql}"
            );
        }
        let sql = format!("SELECT count(*) AS n FROM numbers ORDER BY max($1){limit}");
        assert_eq!(bad(&sql).code, SqlCode::MissingDeclaration, "{sql}");
        let sql = format!("SELECT count(*) AS n FROM numbers ORDER BY i4, max($1){limit}");
        assert_eq!(bad(&sql).code, SqlCode::MissingDeclaration, "{sql}");
        let sql = format!("SELECT count(*) AS n FROM numbers ORDER BY i4, max($1::int8){limit}");
        assert_eq!(bad(&sql).code, SqlCode::InvalidAggregate, "{sql}");
    }
}

#[test]
fn aggregate_ordering_keeps_selected_keys_admitted() {
    for limit in ["", " LIMIT 3"] {
        ok(&format!(
            "SELECT count(*) AS n FROM numbers ORDER BY n, 1 DESC{limit}"
        ));
        ok(&format!(
            "SELECT i8, count(*) AS n FROM numbers GROUP BY i8 ORDER BY n DESC, i8{limit}"
        ));
    }
}

#[test]
fn valid_hidden_aggregate_order_keys_remain_unsupported() {
    for limit in ["", " LIMIT 2"] {
        for order in ["max(i8), n", "n, max(i8)"] {
            let sql = format!("SELECT count(*) AS n FROM numbers ORDER BY {order}{limit}");
            assert_eq!(bad(&sql).code, SqlCode::Unsupported, "{sql}");
        }
        let sql = format!("SELECT count(*) AS n FROM numbers ORDER BY max($1::int8){limit}");
        assert_eq!(bad(&sql).code, SqlCode::Unsupported, "{sql}");
        ok(&format!(
            "SELECT count(*) AS n FROM numbers ORDER BY n, 1 DESC{limit}"
        ));
    }
}

#[test]
fn selected_and_having_aggregate_errors_follow_pinned_postgresql() {
    let fixture: serde_json::Value =
        serde_json::from_str(include_str!("../fixtures/aggregate-precedence/cases.json")).unwrap();
    let mut mismatches = Vec::new();
    let cases = fixture["cases"].as_array().unwrap();
    let points = points_catalog();
    assert!(!cases.is_empty());
    for case in cases.iter().filter(|case| !case["sqlstate"].is_null()) {
        let id = case["id"].as_str().unwrap();
        let expected = match case["sqlstate"].as_str().unwrap() {
            "42703" | "42P01" | "42P10" => SqlCode::InvalidName,
            "42702" => SqlCode::AmbiguousName,
            // An operator no overload accepts carries no SQLSTATE here.
            "42883" if case["routine"] == "op_error" => SqlCode::TypeMismatch,
            "42883" => SqlCode::UndefinedFunction,
            "42804" => SqlCode::TypeMismatch,
            "42803" => SqlCode::InvalidAggregate,
            other => panic!("unmapped pinned reference SQLSTATE {other}"),
        };
        for suffix in ["", " LIMIT 2"] {
            let sql = format!("{}{}", case["sql"].as_str().unwrap(), suffix);
            let diagnostic = if id.starts_with('K') || id.starts_with('L') {
                bad_with(&sql, &points)
            } else {
                bad(&sql)
            };
            if diagnostic.code != expected {
                mismatches.push(format!(
                    "{id}: {:?} != {expected:?}: {sql}",
                    diagnostic.code
                ));
            }
            // PostgreSQL positions are 1-based; SqlDiagnostic offsets are 0-based.
            let position = case["position"].as_str().unwrap().parse::<usize>().unwrap();
            if diagnostic.offset != Some(position - 1) {
                mismatches.push(format!(
                    "{id}: offset {:?} != {}: {sql}",
                    diagnostic.offset,
                    position - 1
                ));
            }
            match id {
                "D13" => {
                    if diagnostic.subject != SqlSubject::Name(vec!["nope".into()]) {
                        mismatches.push(format!(
                            "{id}: subject {:?} != nope: {sql}",
                            diagnostic.subject
                        ));
                    }
                }
                "H2" | "H5" => {
                    if diagnostic.subject != SqlSubject::Text("i4".into()) {
                        mismatches.push(format!(
                            "{id}: subject {:?} != i4: {sql}",
                            diagnostic.subject
                        ));
                    }
                }
                "I3" => {
                    if diagnostic.subject != SqlSubject::Text("bool_or".into()) {
                        mismatches.push(format!(
                            "{id}: subject {:?} != bool_or: {sql}",
                            diagnostic.subject
                        ));
                    }
                }
                "I4" => {
                    if diagnostic.subject != SqlSubject::Text("bool_and".into()) {
                        mismatches.push(format!(
                            "{id}: subject {:?} != bool_and: {sql}",
                            diagnostic.subject
                        ));
                    }
                }
                "K1" | "K8" | "L3" => {
                    if diagnostic.subject != SqlSubject::Name(vec!["nope".into()]) {
                        mismatches.push(format!(
                            "{id}: subject {:?} != nope: {sql}",
                            diagnostic.subject
                        ));
                    }
                }
                "K3" => {
                    if diagnostic.subject != SqlSubject::Name(vec!["p".into(), "nope".into()]) {
                        mismatches.push(format!(
                            "{id}: subject {:?} != p.nope: {sql}",
                            diagnostic.subject
                        ));
                    }
                }
                "K2" | "K4" | "K7" | "L5" => {
                    if diagnostic.subject != SqlSubject::Name(vec!["id".into()]) {
                        mismatches.push(format!(
                            "{id}: subject {:?} != id: {sql}",
                            diagnostic.subject
                        ));
                    }
                }
                "K5" | "L4" | "L7" => {
                    if diagnostic.subject != SqlSubject::Text("ORDER BY".into()) {
                        mismatches.push(format!(
                            "{id}: subject {:?} != ORDER BY: {sql}",
                            diagnostic.subject
                        ));
                    }
                }
                _ => {}
            }
            if ["D10", "D11", "D20", "E1", "E2", "J1", "J5"].contains(&id)
                && diagnostic.subject != SqlSubject::Text("count".into())
            {
                mismatches.push(format!(
                    "{id}: subject {:?} != count: {sql}",
                    diagnostic.subject
                ));
            }
        }
    }
    assert!(mismatches.is_empty(), "{}", mismatches.join("\n"));
}

#[test]
fn selected_grouping_controls_compile_from_pinned_postgresql_capture() {
    let fixture: serde_json::Value =
        serde_json::from_str(include_str!("../fixtures/aggregate-precedence/cases.json")).unwrap();
    let cases = fixture["cases"].as_array().unwrap();
    let points = points_catalog();
    assert!(cases.iter().any(|case| case["sqlstate"].is_null()));
    for case in cases.iter().filter(|case| case["sqlstate"].is_null()) {
        let id = case["id"].as_str().unwrap();
        for suffix in ["", " LIMIT 2"] {
            let sql = format!("{}{}", case["sql"].as_str().unwrap(), suffix);
            if ["F6", "F7", "G12", "I5", "I6"].contains(&id) {
                assert_eq!(bad(&sql).code, SqlCode::Unsupported, "{id}: {sql}");
            } else if id.starts_with('K') {
                assert!(
                    matches!(
                        compile(&sql, &points, &SqlLimits::default()),
                        CompileOutcome::Compiled(_)
                    ),
                    "{id}: {sql}"
                );
            } else {
                ok(&sql);
            }
        }
    }
}

#[test]
fn nullif_numeric_source_profile_keeps_base_and_physical_precision() {
    let value = ok("SELECT NULLIF(t_fare, 0::numeric) FROM trip");
    assert_eq!(value.result_typmods().collect::<Vec<_>>(), [-1]);
    assert_eq!(
        value.plan.graph().result.fields[0].value_type,
        ValueType::decimal(15, 5, true)
    );
    assert_eq!(
        value.result_columns()[0].sql_type,
        Some(cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "numeric"))
    );
    let value = ok("SELECT NULLIF(t_fare, 0::numeric) + $1, $1::numeric FROM trip");
    assert_eq!(value.result_typmods().collect::<Vec<_>>(), [-1, -1]);
    assert_eq!(
        value.parameter_types()["1"],
        cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "numeric")
    );
}

/// Evaluation domains follow REL_18_6 make_sort_input_target; hidden keys
/// remain internal, and unproved targets keep the post-Limit row domain.
#[test]
fn cheap_sort_input_targets_preserve_deferred_domains() {
    for tail in ["", " LIMIT 1"] {
        let compiled = ok(&format!("SELECT i8, f8 / f8 AS r, ST_Buffer(ST_GeomFromText('POINT (0 0)'), 1) AS expensive FROM numbers WHERE i8 > 0 ORDER BY name{tail}"));
        let graph = compiled.plan.graph();
        let domain = &calls(&compiled, Operation::Divide)[0].domain;
        let filter = graph
            .relations
            .iter()
            .find(|r| matches!(r.kind, BoundRelationKind::Filter { .. }))
            .unwrap();
        assert_eq!(
            *domain,
            EvaluationDomain::Rows {
                relation: filter.id
            }
        );
        let project = graph.relations.iter().find(|r| matches!(r.kind, BoundRelationKind::Project { input, .. } if input == filter.id)).unwrap();
        assert!(graph.relations.iter().any(
            |r| matches!(r.kind, BoundRelationKind::Sort { input, .. } if input == project.id)
        ));
        assert_ne!(calls(&compiled, Operation::Buffer)[0].domain, *domain);
        #[cfg(feature = "reference")]
        assert!(reference::emit_compiled(&compiled, &catalog(), 1_000_000).is_ok());
    }
    let sql = "SELECT f8 / f8 AS r, row_number() OVER (ORDER BY i8) AS rn FROM numbers ORDER BY name LIMIT 1";
    let compiled = ok(sql);
    let graph = compiled.plan.graph();
    for divide in calls(&compiled, Operation::Divide) {
        assert!(graph
            .relations
            .iter()
            .any(|r| matches!(r.kind, BoundRelationKind::Window { .. })
                && divide.domain == EvaluationDomain::Rows { relation: r.id }));
    }
    let compiled = ok("SELECT f8 / f8 AS r FROM numbers LIMIT 1");
    let graph = compiled.plan.graph();
    let limit_input = graph
        .relations
        .iter()
        .find(|r| matches!(r.kind, BoundRelationKind::Limit { .. }))
        .unwrap()
        .kind
        .inputs()[0];
    assert!(graph
        .relations
        .iter()
        .any(|r| r.id == limit_input && matches!(r.kind, BoundRelationKind::Project { .. })));
    for target in ["random()", "generate_series(1,3)"] {
        assert_eq!(
            bad(&format!(
                "SELECT {target} FROM numbers ORDER BY name LIMIT 1"
            ))
            .code,
            SqlCode::UnadmittedFunction
        );
    }
}

#[test]
fn outer_target_retains_derived_limit_domain() {
    let compiled =
        ok("SELECT s.f8/s.g8 AS r FROM (SELECT f8,g8,label FROM points ORDER BY label LIMIT 1) s");
    let graph = compiled.plan.graph();
    let limit = graph
        .relations
        .iter()
        .find(|r| matches!(r.kind, BoundRelationKind::Limit { .. }))
        .unwrap();
    assert_eq!(
        calls(&compiled, Operation::Divide)[0].domain,
        EvaluationDomain::Rows { relation: limit.id }
    );
    assert_eq!(graph.result.fields[0].value_type, ValueType::float64(true));
    assert_eq!(graph.result.fields[0].name, "r");
}

#[test]
fn demanded_sort_target_survives_a_pruned_sibling() {
    let compiled = ok("SELECT r FROM (SELECT f8/f8 AS r, i8 FROM numbers ORDER BY name LIMIT 1) s");
    let graph = compiled.plan.graph();
    let read = graph
        .relations
        .iter()
        .find(|r| matches!(r.kind, BoundRelationKind::Read { .. }))
        .unwrap();
    assert_eq!(
        calls(&compiled, Operation::Divide)[0].domain,
        EvaluationDomain::Rows { relation: read.id }
    );
    assert_eq!(graph.result.fields.len(), 1);
    assert_eq!(graph.result.fields[0].name, "r");
    assert_eq!(graph.result.fields[0].value_type, ValueType::float64(true));
    let unread =
        ok("SELECT i8 FROM (SELECT f8/f8 AS unused, i8 FROM numbers ORDER BY name LIMIT 1) s");
    assert!(calls(&unread, Operation::Divide).is_empty());
}

fn aggregate_functions(compiled: &CompiledSql) -> Vec<BoundAggregateFunction> {
    compiled
        .plan
        .graph()
        .relations
        .iter()
        .filter_map(|r| match &r.kind {
            BoundRelationKind::Aggregate { aggregates, .. } => Some(aggregates.clone()),
            _ => None,
        })
        .flatten()
        .map(|aggregate| aggregate.function)
        .collect()
}

#[test]
fn one_argument_st_union_binds_the_union_aggregate() {
    let union = |sql: &str| {
        let compiled = ok(sql);
        assert_eq!(
            aggregate_functions(&compiled)
                .into_iter()
                .filter(|f| *f == BoundAggregateFunction::UnionGeometry)
                .count(),
            1,
            "{sql}"
        );
        compiled
    };
    let compiled = union("SELECT ST_Union(ST_GeomFromWKB(z_boundary)) FROM zone");
    let ty = &compiled.plan.graph().result.fields[0].value_type;
    let DataType::Geometry(geometry) = &ty.data else {
        panic!("ST_Union returns Geometry: {ty:?}")
    };
    assert!(ty.nullable);
    assert!(geometry.may_be_empty);
    assert_eq!(geometry.axes, [Axes::XY].into());
    assert_eq!(geometry.families, Family::all());
    // A polygonal argument unions into a Polygon or MultiPolygon, as the
    // binder types its field (cugeo_geometry_plan::functions::union_result_type).
    let polygons = "ST_Union(ST_GeomFromText('POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))'))";
    let compiled = union(&format!("SELECT {polygons} FROM zone"));
    let DataType::Geometry(geometry) = &compiled.plan.graph().result.fields[0].value_type.data
    else {
        panic!("ST_Union returns Geometry")
    };
    assert_eq!(
        geometry.families,
        [Family::Polygon, Family::MultiPolygon].into()
    );
    let compiled = union(&format!(
        "SELECT CASE WHEN count(*) > 0 THEN {polygons} END FROM zone"
    ));
    let DataType::Geometry(geometry) = &compiled.plan.graph().result.fields[0].value_type.data
    else {
        panic!("the CASE over ST_Union returns Geometry")
    };
    assert_eq!(
        geometry.families,
        [Family::Polygon, Family::MultiPolygon].into()
    );
    // The frontend types the aggregate by the same owner where an enclosing
    // expression reads it: LineString members union to any family, so ST_X
    // admits the union, and a CASE's untyped NULL arm takes the union's type.
    let lines = "ST_Union(ST_MakeLine(ST_MakePoint(0, 0), ST_MakePoint(1, 1)))";
    union(&format!("SELECT ST_X({lines}) FROM zone"));
    let compiled = union(&format!(
        "SELECT CASE WHEN count(*) > 0 THEN {lines} ELSE NULL END FROM zone"
    ));
    let nulls: Vec<_> = geometry_literals(&compiled)
        .into_iter()
        .filter(|(value, _)| *value == Literal::Null)
        .collect();
    let [(_, null_type)] = nulls.as_slice() else {
        panic!("one typed NULL arm: {nulls:?}")
    };
    let DataType::Geometry(geometry) = &null_type.data else {
        panic!("the NULL arm is a Geometry: {null_type:?}")
    };
    assert_eq!(geometry.families, Family::all());
    // An untyped parameter arm is inferred from the same type.
    let compiled = union(&format!(
        "SELECT CASE WHEN count(*) > 0 THEN {lines} ELSE $1 END FROM zone"
    ));
    let parameter = &compiled.declarations.parameters["1"];
    let DataType::Geometry(geometry) = &parameter.data else {
        panic!("$1 is inferred as a Geometry: {parameter:?}")
    };
    assert_eq!(geometry.families, Family::all());
    union(
        "SELECT z_name, count(*), ST_Union(ST_GeomFromWKB(z_boundary)) \
         FROM zone GROUP BY z_name",
    );
    union(
        "SELECT z_name FROM zone GROUP BY z_name \
         HAVING ST_Area(ST_Union(ST_GeomFromWKB(z_boundary))) > 1",
    );
    let overlay = ok(
        "SELECT ST_Union(ST_GeomFromWKB(a.z_boundary), ST_GeomFromWKB(b.z_boundary)) \
         FROM zone a JOIN zone b ON a.z_zonekey = b.z_zonekey",
    );
    assert!(aggregate_functions(&overlay).is_empty());
    assert_eq!(calls(&overlay, Operation::Union).len(), 1);
}

/// The canonical plan has no window form of ST_Union and no ordered
/// aggregate: both are refused as unsupported meaning at the call. PostgreSQL
/// runs any aggregate over a window, so the window refusal names the
/// aggregate, not a function that has no window form.
#[test]
fn st_union_aggregate_window_and_order_are_unsupported_meaning() {
    for sql in [
        "SELECT ST_Union(ST_GeomFromWKB(z_boundary)) OVER () FROM zone",
        "SELECT ST_Union(ST_GeomFromWKB(z_boundary) ORDER BY z_zonekey) FROM zone",
    ] {
        let diagnostic = bad(sql);
        assert_eq!(
            diagnostic.code,
            SqlCode::Unsupported,
            "{sql}: {diagnostic:?}"
        );
        assert_eq!(
            diagnostic.offset,
            sql.find("ST_Union("),
            "{sql}: {diagnostic:?}"
        );
    }
    let sql = "SELECT ST_Union(ST_GeomFromWKB(z_boundary)) OVER () FROM zone";
    let diagnostic = bad(sql);
    assert_eq!(
        diagnostic.subject,
        SqlSubject::Text("st_union".into()),
        "{sql}: {diagnostic:?}"
    );
}
