// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::common;
use cugeo_geometry_plan::*;
use cugeo_geometry_sql::*;
fn ok(sql: &str) -> CompiledSql {
    ok_catalog(sql, &common::catalog())
}
fn ok_catalog(sql: &str, c: &SqlCatalog) -> CompiledSql {
    match compile(sql, c, &SqlLimits::default()) {
        CompileOutcome::Compiled(v) => v,
        o => panic!("{sql}: {o:#?}"),
    }
}
fn bad(sql: &str) -> SqlDiagnostic {
    match compile(sql, &common::catalog(), &SqlLimits::default()) {
        CompileOutcome::Invalid(d) | CompileOutcome::NeedsBindings(d) => d,
        o => panic!("expected rejection {sql}: {o:#?}"),
    }
}
#[test]
fn s01_grouped_variants() {
    let a=ok("SELECT z.id, count(*) FROM points p JOIN zones z ON st_intersects(p.geom,z.geom) GROUP BY z.id");
    for q in ["SELECT z.id, COUNT(*) FROM points AS p INNER JOIN zones AS z ON public.ST_Intersects(p.geom,z.geom) GROUP BY 1;", "/* select */ SELECT z.id, count(*) FROM points p JOIN zones z ON st_intersects(p.geom,z.geom) GROUP BY id", "select z.id, count(*) from points p join zones z on st_intersects(p.geom,z.geom) group by z.id"] {
  if q.contains("GROUP BY id") {assert_eq!(bad(q).code,SqlCode::AmbiguousName);} else {assert!(a.plan.semantically_equivalent(&ok(q).plan),"{q}");}
 }
}
#[test]
fn s02_scopes_and_stars() {
    for q in [
        "SELECT * FROM points",
        "SELECT p.*, z.* FROM points p JOIN zones z ON p.id=z.id",
        "SELECT j.* FROM (points p JOIN points q ON p.id=q.id) j",
        "SELECT * FROM points p(a,b,c,d,e)",
        "SELECT sql_v1.points.id FROM sql_v1.points",
        "SELECT a.id, b.id FROM points a LEFT JOIN points b ON a.id=b.id",
        "SELECT p.n FROM (SELECT n FROM points) p",
    ] {
        ok(q);
    }
    for q in [
        "SELECT id FROM points p, zones z",
        "SELECT points.id FROM points p",
        "SELECT p.id FROM (points p JOIN zones z ON true) j",
        "SELECT * FROM points p, zones p",
        "SELECT P.id FROM points \"P\"",
    ] {
        bad(q);
    }
    ok("SELECT \"P\".id AS \"My ID\" FROM points \"P\"");
}
#[test]
fn s03_predicate_composition() {
    for q in ["SELECT p.n=1, 1=p.n, p.id=p.n, p.n<>p.id FROM points p", "SELECT NOT st_intersects(p.geom,z.geom) OR p.flag AND z.id IS NOT NULL FROM points p, zones z", "SELECT * FROM points WHERE flag AND NULL", "SELECT st_intersects(NULL,geom) FROM points"] {ok(q);}
    bad("SELECT 1 AND true");
    bad("SELECT st_intersects(n,n) FROM points");
}
#[test]
fn s04_left_join_domains() {
    let v=ok("SELECT p.id, z.id FROM points p LEFT JOIN zones z ON st_intersects(p.geom,z.geom) WHERE z.id IS NULL");
    assert!(v
        .plan
        .graph()
        .expressions
        .iter()
        .any(|e| matches!(e.domain, EvaluationDomain::JoinPairs { .. })));
    assert!(v.plan.graph().result.fields[1].value_type.nullable);
}
#[test]
fn s05_s06_aggregate_composition() {
    for q in [
        "SELECT count(*), count(id), count(NULL), count(label) FROM points",
        "SELECT id AS key, count(*) AS n FROM points GROUP BY key HAVING count(*)<>0",
        "SELECT id::bigint, count(*) FROM points GROUP BY id",
        "SELECT id=1, count(*) FROM points GROUP BY id",
        "SELECT count(*)=count(id), count(*) IS NULL FROM points",
        "SELECT 1 FROM points HAVING true",
        "SELECT count(*) WHERE false",
        "SELECT n::bigint, count(*) FROM points GROUP BY n::bigint",
        "SELECT n, n FROM points GROUP BY 1, 2",
    ] {
        ok(q);
    }
    for q in [
        "SELECT id,count(*) FROM points",
        "SELECT count(count(*)) FROM points",
        "SELECT id FROM points WHERE count(*)=1",
        "SELECT count(*) FROM points GROUP BY 1",
        "SELECT id AS n,count(*) FROM points GROUP BY n",
        "SELECT n AS a,id AS a FROM points GROUP BY a",
        "SELECT count(*) FROM points HAVING n=1",
        "SELECT count(*) FROM points GROUP BY true",
        "SELECT n FROM points GROUP BY 0",
    ] {
        bad(q);
    }
}
#[test]
fn s07_types_and_constants() {
    let v = ok(
        "SELECT 1, 2147483648, true, 'hi', NULL, NULL::integer, 1::bigint, 't'::boolean, '-2'::int",
    );
    let t: Vec<_> = v
        .plan
        .graph()
        .result
        .fields
        .iter()
        .map(|f| f.value_type.data.clone())
        .collect();
    assert_eq!(
        t,
        vec![
            DataType::Int32,
            DataType::Int64,
            DataType::Boolean,
            ValueType::text(false).data,
            ValueType::text(false).data,
            DataType::Int32,
            DataType::Int64,
            DataType::Boolean,
            DataType::Int32
        ]
    );
    assert_eq!(v.plan.graph().result.fields[5].name, "int4");
    ok("SELECT n=NULL, NULL=flag, n='2', id='2', flag='true' FROM points");
    // Non-integer and beyond-int8 constants are exact numeric.
    let numeric = ok("SELECT 1.2, 9223372036854775808");
    let t: Vec<_> = numeric
        .plan
        .graph()
        .result
        .fields
        .iter()
        .map(|f| f.value_type.clone())
        .collect();
    assert_eq!(
        t,
        [
            ValueType::decimal(2, 1, false),
            ValueType::decimal(19, 0, false)
        ]
    );
    for q in [
        "SELECT id::int FROM points",
        "SELECT flag::text FROM points",
        "SELECT 'POINT(1 2)'::geometry",
        "SELECT n=n::float4 FROM points",
    ] {
        bad(q);
    }
}
#[test]
fn s08_parameters() {
    let v = ok("SELECT n=$1, $1 FROM points");
    assert_eq!(
        bad("SELECT $1, n=$1 FROM points").code,
        SqlCode::MissingDeclaration
    );
    assert_eq!(v.declarations.parameters["1"], ValueType::int32(true));
    ok("SELECT count(*) FROM points WHERE $1=flag");
    ok("SELECT st_intersects($1,geom) FROM points");
    assert_eq!(bad("SELECT $1").code, SqlCode::MissingDeclaration);
    bad("SELECT $1=flag, $1=n FROM points");
    bad("SELECT $0");
    let mut c = common::catalog();
    c.parameters.insert(1, ValueType::int64(true));
    c.parameter_types
        .insert(1, SqlTypeKey::new("pg_catalog", "int8"));
    ok_catalog("SELECT n=$1 FROM points", &c);
}
#[test]
fn s09_namespace() {
    let mut c = common::catalog();
    c.symbols.push(SqlSymbol {
        schema: "sql_v1".into(),
        name: "st_intersects".into(),
        operator: false,
        meaning: SqlMeaning::Unsupported,
    });
    assert!(matches!(
        compile(
            "SELECT st_intersects(p.geom,z.geom) FROM points p,zones z",
            &c,
            &SqlLimits::default()
        ),
        CompileOutcome::Invalid(_)
    ));
    ok_catalog(
        "SELECT public.st_intersects(p.geom,z.geom) FROM points p,zones z",
        &c,
    );
    c.symbols.push(SqlSymbol {
        schema: "sql_v1".into(),
        name: "=".into(),
        operator: true,
        meaning: SqlMeaning::Unsupported,
    });
    ok_catalog("SELECT n OPERATOR(pg_catalog.=) 1 FROM points", &c);
    assert!(matches!(
        compile("SELECT n=1 FROM points", &c, &SqlLimits::default()),
        CompileOutcome::Invalid(_)
    ));
}
#[test]
fn s10_fail_closed() {
    ok("SELECT n FROM points ORDER BY n");
    for q in [
        "SELECT DISTINCT n FROM points",
        "SELECT CASE WHEN flag THEN n ELSE 1 END FROM points",
        "SELECT CASE WHEN flag THEN label END FROM points",
        "SELECT CASE WHEN flag THEN geom END FROM points",
        "SELECT coalesce(n,1) FROM points",
        "SELECT coalesce(flag, n > 1) FROM points",
        "SELECT coalesce(n + 0.5, 0) FROM points",
        "SELECT n IS DISTINCT FROM 1 FROM points",
        "SELECT flag IS NOT DISTINCT FROM (n > id) FROM points",
        "SELECT label IS DISTINCT FROM NULL FROM points",
        "SELECT count(*) FILTER(WHERE flag) FROM points",
        "SELECT count(DISTINCT n) FROM points",
        "SELECT count(*) OVER () FROM points",
        "SELECT EXISTS(SELECT 1)",
        "SELECT n FROM points p WHERE NOT EXISTS (SELECT 1 FROM zones z WHERE z.n = p.n)",
    ] {
        ok(q);
    }
    for q in [
        "SELECT n FROM points OFFSET 1",
        "SELECT DISTINCT n FROM points ORDER BY id",
        "SELECT coalesce(label, n) FROM points",
        "SELECT CASE WHEN flag THEN n ELSE true END FROM points",
        "SELECT geom IS DISTINCT FROM geom FROM points",
        "SELECT bool_and(n) FROM points",
        "SELECT * FROM LATERAL (SELECT n FROM points) p",
        "SELECT count(n ORDER BY id) FROM points",
        "SELECT * FROM points NATURAL JOIN zones",
        "SELECT * FROM points JOIN zones USING(id)",
        "SELECT * FROM points FULL JOIN zones ON true",
        "SELECT n FROM points UNION SELECT n FROM zones",
        "SELECT * FROM generate_series(1,2)",
        "SELECT * INTO foo FROM points",
        "SELECT n FROM points FOR UPDATE",
        "SELECT n IN (SELECT n FROM zones) FROM points",
        "SELECT * FROM ONLY points",
        "SELECT n COLLATE \"C\" FROM points",
        "VALUES(1)",
        "DELETE FROM points",
        "SELECT 1; SELECT 2",
    ] {
        bad(q);
    }
}
#[test]
fn s11_resource_bounds() {
    for q in [
        "",
        "SELECT (",
        "SELECT '\0'",
        "SELECT $x$unterminated",
        "SELECT /* unterminated",
    ] {
        bad(q);
    }
    for q in [
        format!("SELECT {}1{}", "(".repeat(1000), ")".repeat(1000)),
        format!("SELECT {}true", "NOT ".repeat(1000)),
        format!(
            "SELECT {}",
            (0..1000).map(|_| "true").collect::<Vec<_>>().join(" AND ")
        ),
    ] {
        assert_eq!(bad(&q).code, SqlCode::LimitExceeded);
    }
    // A large literal is ordinary SQL: the byte budget only applies when a
    // caller configures one.
    let large_literal = format!("SELECT {}", "'".repeat(100000));
    assert!(matches!(
        compile(&large_literal, &common::catalog(), &SqlLimits::default()),
        CompileOutcome::Compiled(_)
    ));
    let small = SqlLimits {
        sql_bytes: 65536,
        ..SqlLimits::default()
    };
    assert!(matches!(
        compile(&large_literal, &common::catalog(), &small),
        CompileOutcome::Invalid(diagnostic) if diagnostic.code == SqlCode::LimitExceeded
    ));
    ok("SELECT E'quote\\\'x', '/*', $tag$; SELECT x$tag$ /* nested /* hi */ */");
    let mut limits = SqlLimits::default();
    limits.compiler.nodes = 4;
    assert!(matches!(
        compile("SELECT n FROM points", &common::catalog(), &limits),
        CompileOutcome::Invalid(_)
    ));
}
#[test]
fn s17_bounded_nonrecursive_ctes_lower_as_derived_relations() {
    let compiled = ok(
        "WITH picked(source_id, source_n) AS (SELECT id, n FROM points) \
         SELECT p.output_id, p.source_n FROM picked AS p(output_id)",
    );
    assert_eq!(
        compiled
            .plan
            .graph()
            .result
            .fields
            .iter()
            .map(|field| field.name.as_str())
            .collect::<Vec<_>>(),
        ["output_id", "source_n"]
    );
    let compiled_requirements = cugeo_geometry_plan::derive_input_requirements(
        &compiled.plan,
        &compiled.declarations,
        &cugeo_geometry_plan::SemanticEnvironment::default(),
    )
    .unwrap();
    assert_eq!(compiled_requirements.len(), 1);
    assert_eq!(compiled_requirements[0].input, "points");
    assert_eq!(
        compiled_requirements[0]
            .fields
            .iter()
            .map(|field| field.id)
            .collect::<Vec<_>>(),
        [FieldId(0), FieldId(1)]
    );

    let graph = compiled.plan.graph();
    fn source_of(graph: &PlanGraph, field: FieldId) -> Option<(String, FieldId)> {
        let lineage = graph
            .relations
            .iter()
            .flat_map(|relation| &relation.fields)
            .find(|candidate| candidate.field.id == field)
            .map(|candidate| &candidate.lineage)?;
        match lineage {
            FieldLineage::Input { input, field } => Some((input.clone(), *field)),
            FieldLineage::Expression { occurrence } => graph
                .expressions
                .iter()
                .find(|expression| expression.id == *occurrence)
                .and_then(|expression| match expression.kind {
                    BoundExprKind::Field { field } => source_of(graph, field),
                    _ => None,
                }),
            _ => None,
        }
    }
    assert_eq!(
        graph
            .result
            .fields
            .iter()
            .map(|field| source_of(graph, field.id).unwrap())
            .collect::<Vec<_>>(),
        [("points".into(), FieldId(0)), ("points".into(), FieldId(1))]
    );

    ok("WITH first AS (SELECT id FROM points), \
         second AS (SELECT id FROM first) SELECT id FROM second");
    ok("WITH outer_cte AS \
           (WITH inner_cte AS (SELECT id FROM points) SELECT id FROM inner_cte) \
         SELECT id FROM outer_cte");
    // The local CTE name shadows an unqualified table, while a qualified base
    // relation remains available to the CTE definition.
    ok("WITH points AS (SELECT id FROM sql_v1.points) SELECT id FROM points");
    // A nonrecursive CTE is not visible in its own definition, so the same
    // unqualified name still resolves the base relation there.
    ok("WITH points AS (SELECT id FROM points) SELECT id FROM points");
    // A later sibling is likewise invisible to an earlier definition and does
    // not shadow an existing base relation.
    ok("WITH p AS (SELECT id FROM zones), \
         zones AS (SELECT id FROM points) \
         SELECT p.id FROM p JOIN zones ON p.id=zones.id");
    // Every reference shares one CTE relation, including a self-join.
    ok("WITH p AS (SELECT id FROM points) SELECT a.id FROM p a JOIN p b ON a.id=b.id");
    // An inner CTE's own pending name does not hide a visible outer CTE.
    ok("WITH x AS (SELECT id FROM points), \
         y AS (WITH x AS (SELECT id FROM x) SELECT id FROM x) \
         SELECT id FROM y");
}

#[test]
fn s17_ctes_fail_closed_outside_the_bounded_contract() {
    for (sql, detail) in [
        (
            "WITH absent AS (SELECT * FROM absent) SELECT * FROM absent",
            "forward, cyclic, and recursive",
        ),
        (
            "WITH first AS (SELECT id FROM unavailable), \
             unavailable AS (SELECT id FROM points) SELECT id FROM first",
            "forward, cyclic, and recursive",
        ),
        (
            "WITH p AS (SELECT id FROM points) SELECT 1",
            "at least once",
        ),
        (
            "WITH RECURSIVE p AS (SELECT id FROM points) SELECT id FROM p",
            "recursive CTEs",
        ),
        (
            "WITH p AS MATERIALIZED (SELECT id FROM points) SELECT id FROM p",
            "MATERIALIZED/NOT MATERIALIZED",
        ),
        (
            "WITH p AS NOT MATERIALIZED (SELECT id FROM points) SELECT id FROM p",
            "MATERIALIZED/NOT MATERIALIZED",
        ),
        (
            "WITH p AS (DELETE FROM points RETURNING id) SELECT id FROM p",
            "data-modifying and non-SELECT",
        ),
    ] {
        let diagnostic = bad(sql);
        assert_eq!(diagnostic.code, SqlCode::Unsupported, "{sql}");
        assert!(diagnostic.detail.contains(detail), "{sql}: {diagnostic:?}");
    }
    assert_eq!(
        bad("WITH p AS (SELECT id FROM points), p AS (SELECT n FROM points) SELECT * FROM p").code,
        SqlCode::AmbiguousName
    );
    let too_many_aliases = bad("WITH p(a,b) AS (SELECT id FROM points) SELECT * FROM p");
    assert_eq!(too_many_aliases.code, SqlCode::InvalidName);
    assert!(too_many_aliases
        .detail
        .contains("too many CTE column aliases"));

    let sql = format!(
        "WITH {} SELECT 1",
        (0..=SqlLimits::default().nesting)
            .map(|index| format!("c{index} AS (SELECT {index})"))
            .collect::<Vec<_>>()
            .join(",")
    );
    assert_eq!(bad(&sql).code, SqlCode::LimitExceeded);
}
#[test]
fn s11_concurrent_parser_calls() {
    let threads: Vec<_> = (0..4)
        .map(|_| {
            std::thread::spawn(|| {
                for _ in 0..25 {
                    ok("SELECT count(*) FROM points WHERE n=1");
                    bad("SELECT ???");
                }
            })
        })
        .collect();
    for t in threads {
        t.join().unwrap();
    }
}
#[cfg(feature = "reference")]
#[test]
fn s12_reference_uses_verified_meaning() {
    let c = common::catalog();
    let a = ok("SELECT count(*) FROM points");
    let b = ok("SELECT count(n) FROM points");
    let ea = reference::emit(&a.plan, &c, &a.declarations, 100000).unwrap();
    let eb = reference::emit(&b.plan, &c, &b.declarations, 100000).unwrap();
    assert_ne!(ea, eb);
    let mut declarations = a.declarations.clone();
    declarations.version.push('x');
    assert!(reference::emit(&a.plan, &c, &declarations, 100000).is_err());
    assert!(reference::emit(&a.plan, &c, &a.declarations, 16).is_err());
}
#[test]
fn s07_integer_boundary_and_singleton_relation() {
    let v = ok("SELECT -2147483648, -2147483649, -9223372036854775808 WHERE false");
    assert_eq!(v.plan.graph().result.shape, Shape::Relation);
    assert_eq!(
        v.plan.graph().result.fields[0].value_type,
        ValueType::int32(false)
    );
    assert_eq!(
        v.plan.graph().result.fields[1].value_type,
        ValueType::int64(false)
    );
}
#[test]
fn s09_type_namespaces_and_unknown_spatial_overload() {
    let mut c = common::catalog();
    c.search_path = vec!["sql_v1".into(), "pg_catalog".into(), "public".into()];
    c.types.push(SqlTypeSymbol {
        schema: "sql_v1".into(),
        name: "text".into(),
        meaning: SqlTypeMeaning::Unsupported,
    });
    assert!(matches!(
        compile("SELECT NULL::text", &c, &SqlLimits::default()),
        CompileOutcome::Invalid(_)
    ));
    ok_catalog("SELECT NULL::pg_catalog.text", &c);
    for q in [
        "SELECT st_intersects($1,$2)",
        "SELECT st_intersects(NULL,NULL)",
    ] {
        bad(q);
    }
    ok("SELECT st_intersects(NULL::geometry,NULL)");
    c.symbols.push(c.symbols[0].clone());
    assert!(matches!(
        compile("SELECT 1", &c, &SqlLimits::default()),
        CompileOutcome::Invalid(_)
    ));
}
#[test]
fn s07_postgres_labels_and_literal_whitespace() {
    let v = ok("SELECT (1::int)::bigint, NULL::int::bigint, n::bigint FROM points");
    assert_eq!(
        v.plan
            .graph()
            .result
            .fields
            .iter()
            .map(|f| f.name.as_str())
            .collect::<Vec<_>>(),
        vec!["int8", "int8", "n"]
    );
    ok("SELECT E'\\t1\\n'::int, E'\\013true\\r'::bool");
    bad("SELECT E'\\u00A01'::int");
    bad("SELECT E'\\u00A0true'::bool");
}

#[test]
fn s07_to_int64_widens_int32_and_erases_int64_identity() {
    let v = ok("SELECT id::bigint, n::bigint, NULL::int::bigint, \
         n::bigint IS NULL, n::bigint = id FROM points");
    let calls = v
        .plan
        .graph()
        .expressions
        .iter()
        .filter_map(|expression| match &expression.kind {
            BoundExprKind::Call {
                operation: catalog::Operation::ToInt64,
                arguments,
                ..
            } => Some((expression, arguments)),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(calls.len(), 4);
    assert!(calls.iter().all(|(expression, arguments)| {
        expression.value_type == ValueType::int64(true)
            && arguments.len() == 1
            && v.plan.graph().expressions[arguments[0].0 as usize]
                .value_type
                .data
                == DataType::Int32
    }));
    let project_expressions = v
        .plan
        .graph()
        .relations
        .iter()
        .find_map(|relation| match &relation.kind {
            BoundRelationKind::Project { expressions, .. } => Some(expressions),
            _ => None,
        })
        .unwrap();
    assert!(matches!(
        v.plan.graph().expressions[project_expressions[0].0 as usize].kind,
        BoundExprKind::Field { .. }
    ));
}

fn to_text_operands(v: &CompiledSql) -> Vec<(ValueType, DataType)> {
    let expressions = &v.plan.graph().expressions;
    expressions
        .iter()
        .filter_map(|expression| match &expression.kind {
            BoundExprKind::Call {
                operation: catalog::Operation::ToText,
                arguments,
                ..
            } => {
                assert_eq!(arguments.len(), 1);
                let operand = &expressions[arguments[0].0 as usize].value_type.data;
                Some((expression.value_type.clone(), operand.clone()))
            }
            _ => None,
        })
        .collect()
}

#[test]
fn s07_integer_to_text_casts_bind_as_to_text() {
    let v = ok(
        "SELECT id::text, CAST(n AS text), (id % 7)::text, NULL::int::text, \
         5::bigint::text, n::varchar FROM points",
    );
    let mut operands = to_text_operands(&v);
    operands.sort_by_key(|(_, operand)| format!("{operand:?}"));
    assert_eq!(
        operands,
        [
            (ValueType::text(true), DataType::Int32),
            (ValueType::text(true), DataType::Int32),
            (ValueType::text(true), DataType::Int32),
            (ValueType::text(true), DataType::Int64),
            (ValueType::text(true), DataType::Int64),
            (ValueType::text(false), DataType::Int64),
        ]
    );
    let names: Vec<_> = v
        .result_columns()
        .iter()
        .map(|column| column.sql_type.clone())
        .collect();
    let text = Some(SqlTypeKey::new("pg_catalog", "text"));
    assert_eq!(
        names,
        [
            text.clone(),
            text.clone(),
            text.clone(),
            text.clone(),
            text,
            Some(SqlTypeKey::new("pg_catalog", "varchar"))
        ]
    );
    for sql in [
        "SELECT (id % 7)::text, count(*) FROM points GROUP BY (id % 7)::text",
        "SELECT id FROM points WHERE n::text = label",
        "SELECT CASE WHEN flag THEN n::text ELSE label END FROM points",
        "SELECT COALESCE(id::text, label) FROM points",
    ] {
        assert!(!to_text_operands(&ok(sql)).is_empty(), "{sql}");
    }
}

#[test]
fn s07_to_text_refuses_non_integer_operands_as_unsupported() {
    for sql in [
        "SELECT flag::text FROM points",
        "SELECT geom::text FROM points",
        "SELECT 1.5::text",
        "SELECT 1.5::float8::text",
    ] {
        assert_eq!(bad(sql).code, SqlCode::Unsupported, "{sql}");
    }
}

#[cfg(feature = "reference")]
#[test]
fn s07_to_text_reference_casts_to_text() {
    let catalog = common::catalog();
    let compiled = ok_catalog("SELECT n::text, id::text FROM points", &catalog);
    let sql = reference::emit_compiled(&compiled, &catalog, 100_000).unwrap();
    assert_eq!(sql.matches("::pg_catalog.text COLLATE").count(), 2, "{sql}");
}

#[cfg(feature = "reference")]
#[test]
fn s07_to_int64_reference_uses_only_canonical_widening_calls() {
    let catalog = common::catalog();
    let compiled = ok_catalog(
        "SELECT id::bigint, n::bigint, n::bigint IS NULL, n::bigint = id FROM points",
        &catalog,
    );
    let sql = reference::emit_compiled(&compiled, &catalog, 100_000).unwrap();
    assert!(sql.contains("::pg_catalog.int8"));
    assert!(!sql.contains("(\"f0\")::pg_catalog.int8"));
}

#[cfg(feature = "reference")]
#[test]
fn text_reference_pins_c_binary_collation() {
    let catalog = common::catalog();
    let compiled = ok_catalog(
        "SELECT label, count(*) FROM points GROUP BY label",
        &catalog,
    );
    let sql = reference::emit_compiled(&compiled, &catalog, 100_000).unwrap();
    assert!(sql.contains("COLLATE pg_catalog.\"C\""));
}
#[test]
fn s11_deterministic_hostile_mutations_and_unary_chains() {
    for q in [
        format!("SELECT true{}", " IS NULL".repeat(2000)),
        format!("SELECT 1{}", "::int".repeat(2000)),
    ] {
        assert_eq!(bad(&q).code, SqlCode::LimitExceeded);
    }
    let seeds = [
        "SELECT count(*) FROM points WHERE n=1",
        "SELECT st_intersects(p.geom,z.geom) FROM points p JOIN zones z ON p.id=z.id",
        "SELECT E'quote\\\'x', $$text$$",
        "SELECT n, count(*) FROM points GROUP BY n",
    ];
    let inserts = [
        "'", "\"", "/*", "*/", "--\n", "(", ")", "$1", "\\", ";SELECT", "NULL", "::", "\u{a0}",
        "\u{0}",
    ];
    let c = common::catalog();
    let limits = SqlLimits::default();
    let mut state = 17053502_u64;
    for i in 0..1000 {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        let source = seeds[i % seeds.len()];
        let pos = state as usize % (source.len() + 1);
        let q = format!(
            "{}{}{}",
            &source[..pos],
            inserts[i % inserts.len()],
            &source[pos..]
        );
        assert!(
            std::panic::catch_unwind(|| compile(&q, &c, &limits)).is_ok(),
            "{q:?}"
        );
    }
}
#[test]
fn published_support_matches_authority() {
    let mut published: serde_json::Value =
        serde_json::from_str(include_str!("../fixtures/spatial-sql-support.json")).unwrap();
    published["canonical_catalog_digest"] =
        serde_json::to_value(cugeo_geometry_plan::catalog::catalog_digest()).unwrap();
    assert_eq!(published, support_matrix());
}
