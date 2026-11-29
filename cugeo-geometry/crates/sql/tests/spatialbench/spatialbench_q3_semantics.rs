// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_geometry_plan::{
    catalog::Operation, restore_json, BindingOutcome, BoundAggregateFunction, BoundExprKind,
    BoundRelation, BoundRelationKind, FieldId, Literal, NullPlacement, RelationId, SortDirection,
    TimeUnit, ValueType,
};
use cugeo_geometry_sql::{
    compile, CompileOutcome, CompiledSql, SqlCatalog, SqlCode, SqlColumnSchema, SqlLimits,
    SqlRelationSchema, SqlSubject,
};

// Exact SpatialBench Q3 SQL from the pinned suite source. This slice adds only
// generic DATE_TRUNC semantics; query identity never participates in binding.
const Q3: &str = r#"-- Q3: Monthly trip statistics for a buffered box around Sedona city center
SELECT
   DATE_TRUNC('month', t.t_pickuptime) AS pickup_month, COUNT(t.t_tripkey) AS total_trips,
   AVG(t.t_distance) AS avg_distance, AVG(t.t_dropofftime - t.t_pickuptime) AS avg_duration,
   AVG(t.t_fare) AS avg_fare
FROM trip t
WHERE ST_DWithin(
             ST_GeomFromWKB(t.t_pickuploc),
             ST_GeomFromText('POLYGON((-111.9060 34.7347, -111.6160 34.7347, -111.6160 35.0047, -111.9060 35.0047, -111.9060 34.7347))'), -- ~26.5 km E-W by ~30 km N-S box around Sedona; corners ~20 km out
             0.045 -- Additional 5km buffer
     )
GROUP BY pickup_month
ORDER BY pickup_month
"#;

fn source(name: &str, columns: impl IntoIterator<Item = SqlColumnSchema>) -> SqlRelationSchema {
    let columns: Vec<_> = columns.into_iter().collect();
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
}

fn trip_columns() -> Vec<SqlColumnSchema> {
    vec![
        SqlColumnSchema::new("t_tripkey", ValueType::int64(false)),
        SqlColumnSchema::new("t_pickuploc", ValueType::binary(false)),
        SqlColumnSchema::new(
            "t_pickuptime",
            ValueType::timestamp(TimeUnit::Millisecond, false),
        ),
        SqlColumnSchema::new(
            "t_dropofftime",
            ValueType::timestamp(TimeUnit::Millisecond, false),
        ),
        SqlColumnSchema::new("t_distance", ValueType::decimal(15, 5, false)),
        SqlColumnSchema::new("t_fare", ValueType::decimal(15, 5, false)),
        // Present only to prove that DATE_TRUNC does not accept a column in its
        // unit position and that unused fields remain absent from projection.
        SqlColumnSchema::new("bucket_unit", ValueType::text(false)),
    ]
}

fn catalog() -> SqlCatalog {
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([source("trip", trip_columns())])
        .unwrap();
    catalog
}

fn compiled(sql: &str, catalog: &SqlCatalog) -> CompiledSql {
    match compile(sql, catalog, &SqlLimits::default()) {
        CompileOutcome::Compiled(compiled) => compiled,
        other => panic!("Q3 semantics did not compile: {other:?}"),
    }
}

fn bound_relation(relations: &[BoundRelation], id: RelationId) -> &BoundRelation {
    relations.iter().find(|relation| relation.id == id).unwrap()
}

#[test]
fn canonical_q3_compiles_to_month_grouped_exact_averages() {
    const WKT: &str = "POLYGON((-111.9060 34.7347, -111.6160 34.7347, -111.6160 35.0047, -111.9060 35.0047, -111.9060 34.7347))";
    let catalog = catalog();
    let compiled = compiled(Q3, &catalog);
    let graph = compiled.plan.graph();

    let aggregate = graph
        .relations
        .iter()
        .find(|relation| matches!(relation.kind, BoundRelationKind::Aggregate { .. }))
        .expect("Q3 grouped aggregate");
    let BoundRelationKind::Aggregate {
        input: filter,
        ref keys,
        ref aggregates,
    } = aggregate.kind
    else {
        unreachable!()
    };
    assert_eq!(keys.len(), 1);
    assert_eq!(
        aggregates
            .iter()
            .map(|aggregate| aggregate.function)
            .collect::<Vec<_>>(),
        [
            BoundAggregateFunction::Count,
            BoundAggregateFunction::Average,
            BoundAggregateFunction::Average,
            BoundAggregateFunction::Average,
        ]
    );
    assert!(aggregates
        .iter()
        .all(|aggregate| aggregate.argument.is_some()));

    let month = &graph.expressions[keys[0].0 as usize];
    assert_eq!(
        month.value_type,
        ValueType::timestamp(TimeUnit::Microsecond, false)
    );
    let BoundExprKind::Call {
        operation: Operation::DateTrunc,
        ref arguments,
        ..
    } = month.kind
    else {
        panic!("Q3 grouping key must be canonical DATE_TRUNC")
    };
    assert_eq!(arguments.len(), 2);
    assert_eq!(
        graph.expressions[arguments[0].0 as usize].kind,
        BoundExprKind::Literal {
            value: Literal::Text("month".into())
        }
    );
    assert_eq!(
        graph.expressions[arguments[1].0 as usize].value_type,
        ValueType::timestamp(TimeUnit::Millisecond, false)
    );

    let BoundRelationKind::Filter { condition, .. } = bound_relation(&graph.relations, filter).kind
    else {
        panic!("Q3 aggregate must consume its spatial filter")
    };
    let predicate = &graph.expressions[condition.0 as usize];
    let BoundExprKind::Call {
        operation: Operation::DWithin,
        ref arguments,
        ..
    } = predicate.kind
    else {
        panic!("Q3 filter must retain scalar DWithin")
    };
    assert!(matches!(
        graph.expressions[arguments[0].0 as usize].kind,
        BoundExprKind::Call {
            operation: Operation::GeomFromWkb,
            ..
        }
    ));
    assert_eq!(
        graph.expressions[arguments[1].0 as usize].kind,
        BoundExprKind::Literal {
            value: Literal::GeometryWkt { text: WKT.into() }
        }
    );
    assert_eq!(
        graph.expressions[arguments[2].0 as usize].value_type,
        ValueType::float64(false)
    );

    assert_eq!(
        graph
            .result
            .fields
            .iter()
            .map(|field| field.value_type.clone())
            .collect::<Vec<_>>(),
        [
            ValueType::timestamp(TimeUnit::Microsecond, false),
            ValueType::int64(false),
            ValueType::numeric(true),
            ValueType::duration(TimeUnit::Microsecond, true),
            ValueType::numeric(true),
        ]
    );

    let cugeo_geometry_plan::BoundRoot::Relation { relation: root } = graph.root else {
        panic!("Q3 must return a relation")
    };
    let BoundRelationKind::Sort { ref keys, .. } = bound_relation(&graph.relations, root).kind
    else {
        panic!("Q3 must retain terminal month ordering")
    };
    assert_eq!(keys.len(), 1);
    assert_eq!(keys[0].direction, SortDirection::Ascending);
    assert_eq!(keys[0].nulls, NullPlacement::Last);
    assert_eq!(
        graph.expressions[keys[0].expression.0 as usize].value_type,
        ValueType::timestamp(TimeUnit::Microsecond, false)
    );

    let projections = cugeo_geometry_plan::derive_input_requirements(
        &compiled.plan,
        &compiled.declarations,
        &cugeo_geometry_plan::SemanticEnvironment::default(),
    )
    .unwrap();
    assert_eq!(projections.len(), 1);
    assert_eq!(projections[0].input, "local:trip");
    assert_eq!(
        projections[0]
            .fields
            .iter()
            .map(|field| (field.id, field.name.as_str()))
            .collect::<Vec<_>>(),
        [
            (FieldId(0), "t_tripkey"),
            (FieldId(1), "t_pickuploc"),
            (FieldId(2), "t_pickuptime"),
            (FieldId(3), "t_dropofftime"),
            (FieldId(4), "t_distance"),
            (FieldId(5), "t_fare"),
        ]
    );

    let wire = serde_json::to_vec(&compiled.plan.to_wire()).unwrap();
    let BindingOutcome::Bound { plan: restored, .. } = restore_json(
        &wire,
        &compiled.declarations,
        &catalog.semantics,
        &SqlLimits::default().compiler,
    ) else {
        panic!("Q3 canonical wire form must restore")
    };
    assert!(compiled.plan.semantically_equivalent(&restored));
    assert_eq!(compiled.plan.graph(), restored.graph());

    #[cfg(feature = "reference")]
    {
        let sql = cugeo_geometry_sql::reference::emit_compiled(&compiled, &catalog, 1 << 20)
            .expect("Q3 DATE_TRUNC must remain reference-emittable");
        assert!(sql.contains("pg_catalog.date_trunc("));
        assert!(sql.contains("E'month'"));
    }
}

#[test]
fn renamed_q3_shape_uses_the_same_structural_meanings() {
    const RENAMED: &str = r#"
SELECT DATE_TRUNC('month', j.started_at) AS month_bucket,
       COUNT(j.journey_id) AS journeys,
       AVG(j.length_exact) AS mean_length,
       AVG(j.ended_at - j.started_at) AS mean_elapsed,
       AVG(j.cost_exact) AS mean_cost
FROM journey j
WHERE ST_DWithin(
    ST_GeomFromWKB(j.origin_wkb),
    ST_GeomFromText('POLYGON((-111.9060 34.7347, -111.6160 34.7347, -111.6160 35.0047, -111.9060 35.0047, -111.9060 34.7347))'),
    0.045)
GROUP BY month_bucket
ORDER BY month_bucket
"#;
    let mut renamed = SqlCatalog::default();
    renamed
        .register_relations([source(
            "journey",
            [
                SqlColumnSchema::new("journey_id", ValueType::int64(false)),
                SqlColumnSchema::new("origin_wkb", ValueType::binary(false)),
                SqlColumnSchema::new(
                    "started_at",
                    ValueType::timestamp(TimeUnit::Microsecond, false),
                ),
                SqlColumnSchema::new(
                    "ended_at",
                    ValueType::timestamp(TimeUnit::Microsecond, false),
                ),
                SqlColumnSchema::new("length_exact", ValueType::decimal(15, 5, false)),
                SqlColumnSchema::new("cost_exact", ValueType::decimal(15, 5, false)),
            ],
        )])
        .unwrap();

    let signature = |compiled: &CompiledSql| {
        let graph = compiled.plan.graph();
        (
            graph
                .relations
                .iter()
                .map(|relation| match relation.kind {
                    BoundRelationKind::Read { .. } => "read",
                    BoundRelationKind::Filter { .. } => "filter",
                    BoundRelationKind::Aggregate { .. } => "aggregate",
                    BoundRelationKind::Project { .. } => "project",
                    BoundRelationKind::Sort { .. } => "sort",
                    _ => "other",
                })
                .collect::<Vec<_>>(),
            graph
                .relations
                .iter()
                .flat_map(|relation| match &relation.kind {
                    BoundRelationKind::Aggregate { aggregates, .. } => aggregates
                        .iter()
                        .map(|aggregate| aggregate.function)
                        .collect(),
                    _ => Vec::new(),
                })
                .collect::<Vec<_>>(),
            graph
                .expressions
                .iter()
                .filter_map(|expression| match expression.kind {
                    BoundExprKind::Call { operation, .. } => Some(operation),
                    _ => None,
                })
                .collect::<Vec<_>>(),
            graph
                .result
                .fields
                .iter()
                .map(|field| field.value_type.data.clone())
                .collect::<Vec<_>>(),
        )
    };
    assert_eq!(
        signature(&compiled(Q3, &catalog())),
        signature(&compiled(RENAMED, &renamed))
    );
}

#[test]
fn date_trunc_contract_preserves_timestamp_nullability_and_fails_closed() {
    let mut microseconds = catalog();
    let pickup = microseconds.tables[0]
        .declaration
        .fields
        .iter_mut()
        .find(|field| field.name == "t_pickuptime")
        .unwrap();
    pickup.value_type = ValueType::timestamp(TimeUnit::Microsecond, true);
    let nullable = compiled(
        "SELECT DATE_TRUNC('month', t.t_pickuptime) FROM trip t",
        &microseconds,
    );
    assert_eq!(
        nullable.plan.graph().result.fields[0].value_type,
        ValueType::timestamp(TimeUnit::Microsecond, true)
    );

    for (sql, code) in [
        (
            "SELECT DATE_TRUNC('fortnight', t.t_pickuptime) FROM trip t",
            SqlCode::Unsupported,
        ),
        (
            "SELECT DATE_TRUNC('timezone', t.t_pickuptime) FROM trip t",
            SqlCode::Unsupported,
        ),
        (
            "SELECT DATE_TRUNC(NULL, t.t_pickuptime) FROM trip t",
            SqlCode::Unsupported,
        ),
        (
            "SELECT DATE_TRUNC(t.bucket_unit, t.t_pickuptime) FROM trip t",
            SqlCode::Unsupported,
        ),
        (
            "SELECT DATE_TRUNC(CAST('month' AS text), t.t_pickuptime) FROM trip t",
            SqlCode::Unsupported,
        ),
    ] {
        let CompileOutcome::Invalid(diagnostic) = compile(sql, &catalog(), &SqlLimits::default())
        else {
            panic!("unsupported DATE_TRUNC form compiled: {sql}")
        };
        assert_eq!(diagnostic.code, code, "{sql}");
        assert_eq!(
            diagnostic.subject,
            SqlSubject::Text("date_trunc".into()),
            "{sql}"
        );
    }
    // date_trunc(unknown, bigint) does not exist in PostgreSQL (42883).
    let CompileOutcome::Invalid(diagnostic) = compile(
        "SELECT DATE_TRUNC('month', t.t_tripkey) FROM trip t",
        &catalog(),
        &SqlLimits::default(),
    ) else {
        panic!("DATE_TRUNC over bigint compiled")
    };
    assert_eq!(diagnostic.code, SqlCode::UndefinedFunction);
    assert_eq!(
        diagnostic.subject,
        SqlSubject::Symbol(vec!["date_trunc".into()])
    );

    let mut shadowed = catalog();
    shadowed.symbols.push(cugeo_geometry_sql::SqlSymbol {
        schema: "public".into(),
        name: "date_trunc".into(),
        operator: false,
        meaning: cugeo_geometry_sql::SqlMeaning::Unsupported,
    });
    let CompileOutcome::Invalid(diagnostic) = compile(
        "SELECT DATE_TRUNC('month', t.t_pickuptime) FROM trip t",
        &shadowed,
        &SqlLimits::default(),
    ) else {
        panic!("unknown same-name overload must fail closed")
    };
    assert_eq!(diagnostic.code, SqlCode::Namespace);
}

#[test]
fn date_trunc_wire_cannot_smuggle_a_noncanonical_unit() {
    let catalog = catalog();
    let compiled = compiled(
        "SELECT DATE_TRUNC('month', t.t_pickuptime) FROM trip t",
        &catalog,
    );
    let mut wire = serde_json::to_value(compiled.plan.to_wire()).unwrap();
    let expressions = wire["graph"]["expressions"].as_array_mut().unwrap();
    let unit = expressions
        .iter_mut()
        .find(|expression| expression["kind"]["value"]["kind"] == "Text")
        .expect("month literal in wire graph");
    // A PostgreSQL spelling is resolved by the frontend, never by the binder.
    unit["kind"]["value"]["value"] = serde_json::Value::String("MONTH".into());
    assert!(matches!(
        restore_json(
            &serde_json::to_vec(&wire).unwrap(),
            &compiled.declarations,
            &catalog.semantics,
            &SqlLimits::default().compiler,
        ),
        BindingOutcome::Invalid { .. }
    ));
}

/// Every PostgreSQL spelling verified against PostgreSQL 17.5 resolves to its
/// canonical unit literal, and every spelling of one unit binds to the same
/// plan as its canonical name.
#[test]
fn date_trunc_resolves_every_postgresql_unit_spelling() {
    let catalog = catalog();
    let spellings: [(&str, &[&str]); 13] = [
        (
            "microseconds",
            &[
                "microseconds",
                "microsecond",
                "us",
                "usec",
                "usecs",
                "useconds",
                "usecond",
                "MicroSecondsXYZ",
                "microsecon",
            ],
        ),
        (
            "milliseconds",
            &[
                "milliseconds",
                "millisecond",
                "ms",
                "msec",
                "msecs",
                "mseconds",
                "msecond",
                "millisecon",
                "millisecondzzz",
            ],
        ),
        ("second", &["second", "seconds", "s", "sec", "secs"]),
        ("minute", &["minute", "minutes", "m", "min", "mins"]),
        ("hour", &["hour", "hours", "h", "hr", "hrs"]),
        ("day", &["day", "days", "d"]),
        ("week", &["week", "weeks", "w"]),
        (
            "month",
            &["month", "months", "mon", "mons", "MONTH", "Month"],
        ),
        ("quarter", &["quarter", "qtr"]),
        ("year", &["year", "years", "y", "yr", "yrs"]),
        ("decade", &["decade", "decades", "dec", "decs"]),
        ("century", &["century", "centuries", "c", "cent"]),
        (
            "millennium",
            &["millennium", "millennia", "mil", "mils", "MiLlEnNiUm"],
        ),
    ];
    for (canonical, spellings) in spellings {
        let expected = compiled(
            &format!("SELECT DATE_TRUNC('{canonical}', t.t_pickuptime) FROM trip t"),
            &catalog,
        );
        for spelling in spellings {
            let sql = format!("SELECT DATE_TRUNC('{spelling}', t.t_pickuptime) FROM trip t");
            let actual = compiled(&sql, &catalog);
            assert!(
                actual
                    .plan
                    .graph()
                    .expressions
                    .iter()
                    .any(|expression| matches!(
                        &expression.kind,
                        BoundExprKind::Literal { value: Literal::Text(unit) } if unit == canonical
                    )),
                "{sql}"
            );
            assert!(actual.plan.semantically_equivalent(&expected.plan), "{sql}");
        }
    }
    // PostgreSQL rejects each of these for timestamp without time zone.
    for spelling in [
        "",
        " ",
        "mon ",
        " month",
        "minutesx",
        "millennias",
        "ago",
        "@",
        "epoch",
        "isoyear",
        "dow",
        "doy",
        "timezone",
        "timezone_h",
        "timezone_m",
        "fortnight",
        "\u{dc}",
    ] {
        let sql = format!("SELECT DATE_TRUNC('{spelling}', t.t_pickuptime) FROM trip t");
        let CompileOutcome::Invalid(diagnostic) = compile(&sql, &catalog, &SqlLimits::default())
        else {
            panic!("PostgreSQL rejects {spelling:?}; it compiled")
        };
        assert_eq!(diagnostic.code, SqlCode::Unsupported, "{sql}");
        assert_eq!(
            diagnostic.subject,
            SqlSubject::Text("date_trunc".into()),
            "{sql}"
        );
    }
}
