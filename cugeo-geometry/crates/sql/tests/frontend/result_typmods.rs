// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_geometry_plan::{DataType, TimeUnit, ValueType};
use cugeo_geometry_sql::{compile, CompileOutcome, CompiledSql, SqlLimits};
#[cfg(feature = "reference")]
use pg_query::protobuf::{a_const::Val, node::Node as N};

fn compiled(sql: &str) -> CompiledSql {
    let catalog = super::temporal_types::catalog();
    match compile(sql, &catalog, &SqlLimits::default()) {
        CompileOutcome::Compiled(value) => value,
        other => panic!("{sql}: {other:?}"),
    }
}

#[test]
fn distinct_identity_and_describe_preserve_the_same_resolved_types() {
    for (expression, ordered, from, name, typmod) in [
        (
            "'xy'::varchar(5)",
            "('xy'::varchar(5))::varchar(5)",
            "",
            "varchar",
            9,
        ),
        ("NULLIF(1,1.0)", "NULLIF(1,1.0)::numeric", "", "numeric", -1),
        (
            "NULLIF(1,2.5 * 2)",
            "NULLIF(1,2.5 * 2)::numeric",
            "",
            "numeric",
            -1,
        ),
        (
            "v",
            "d.v::float8",
            "FROM (SELECT NULLIF(1, first_value(2::float8) OVER ()) AS v) d",
            "float8",
            -1,
        ),
        (
            "v",
            "d.v::varchar",
            "FROM (SELECT first_value('xy'::varchar(5)) OVER () AS v) d",
            "varchar",
            -1,
        ),
    ] {
        let sql = format!("SELECT DISTINCT {expression} AS v {from} ORDER BY {ordered}");
        let value = compiled(&sql);
        assert_eq!(
            value.result_columns()[0].sql_type,
            Some(cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", name)),
            "{sql}"
        );
        assert_eq!(value.result_columns()[0].typmod, typmod, "{sql}");
        let catalog = super::temporal_types::catalog();
        assert!(value.metadata_is_current(&catalog), "{sql}");
        #[cfg(feature = "reference")]
        assert!(
            cugeo_geometry_sql::reference::emit_compiled(&value, &catalog, 1024 * 1024).is_ok(),
            "{sql}"
        );
        let mut replacement = value.clone();
        replacement.plan = compiled("SELECT 1").plan;
        assert!(!replacement.metadata_is_current(&catalog), "{sql}");
    }
}

#[test]
fn paired_identity_follows_explicit_and_common_string_types() {
    for (sql, name, typmod) in [
        ("SELECT d.v FROM (SELECT 'xy' AS v) d", "text", Some(-1)),
        ("SELECT d.v FROM (SELECT NULL AS v) d", "text", Some(-1)),
        ("SELECT 'xy'::varchar AS v", "varchar", Some(-1)),
        ("SELECT 'xy'::text AS v", "text", Some(-1)),
        ("SELECT NULL::varchar(5) AS v", "varchar", Some(9)),
        (
            "SELECT COALESCE(NULL::varchar(5),'xy') AS v",
            "varchar",
            Some(-1),
        ),
        (
            "SELECT COALESCE('xy',NULL::varchar(5)) AS v",
            "varchar",
            Some(-1),
        ),
        (
            "SELECT COALESCE(NULL::text,'xy'::varchar(5)) AS v",
            "text",
            Some(-1),
        ),
        (
            "SELECT COALESCE(NULL::varchar(5),'xy'::text) AS v",
            "varchar",
            Some(-1),
        ),
        (
            "SELECT CASE WHEN true THEN NULL::varchar(5) ELSE 'xy' END AS v",
            "varchar",
            Some(-1),
        ),
        (
            "SELECT CASE WHEN false THEN NULL::varchar(5) ELSE 'xy' END AS v",
            "varchar",
            Some(-1),
        ),
        (
            "SELECT CASE WHEN true THEN 'xy'::varchar(5) ELSE 'z'::text END AS v",
            "text",
            Some(-1),
        ),
        ("SELECT COALESCE(NULL,NULL) AS v", "text", Some(-1)),
        (
            "SELECT COALESCE(NULL::varchar(5),NULL::varchar(5)) AS v",
            "varchar",
            Some(9),
        ),
    ] {
        let value = compiled(sql);
        let column = &value.result_columns()[0];
        assert_eq!(
            column.sql_type,
            Some(cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", name)),
            "{sql}"
        );
        if let Some(expected) = typmod {
            assert_eq!(column.typmod, expected, "{sql}");
        }
    }
}

#[test]
fn first_use_parameters_keep_resolved_sql_identity() {
    for (sql, parameter, result) in [
        (
            "SELECT COALESCE($1,NULL::varchar(5)) AS v",
            "varchar",
            "varchar",
        ),
        ("SELECT $1 = 'xy'::varchar AS v", "text", "bool"),
        (
            "SELECT COALESCE(first_value($1::varchar) OVER (),NULL) AS v",
            "varchar",
            "varchar",
        ),
        (
            "SELECT CASE WHEN true THEN first_value($1::varchar) OVER () ELSE 'z' END AS v",
            "varchar",
            "varchar",
        ),
        (
            "SELECT CASE WHEN $1 THEN 'xy'::varchar(5) ELSE 'z' END AS v",
            "bool",
            "varchar",
        ),
    ] {
        let value = compiled(sql);
        assert_eq!(
            value.parameter_types()["1"],
            cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", parameter),
            "{sql}"
        );
        assert_eq!(
            value.result_columns()[0].sql_type,
            Some(cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", result)),
            "{sql}"
        );
    }
    assert!(matches!(
        compile("SELECT $1::varchar(5) AS v", &super::temporal_types::catalog(), &SqlLimits::default()),
        CompileOutcome::Invalid(diagnostic) if diagnostic.code == cugeo_geometry_sql::SqlCode::Unsupported
    ));
}

fn check(sql: &str, typmods: &[i32], types: &[DataType]) {
    let value = compiled(sql);
    assert_eq!(value.result_typmods().collect::<Vec<_>>(), typmods, "{sql}");
    let fields = &value.plan.graph().result.fields;
    assert_eq!(fields.len(), types.len(), "{sql}");
    for (field, data) in fields.iter().zip(types) {
        assert_eq!(&field.value_type.data, data, "{sql}: {}", field.name);
    }
    #[cfg(feature = "reference")]
    {
        let emitted = cugeo_geometry_sql::reference::emit_compiled(
            &value,
            &super::temporal_types::catalog(),
            1024 * 1024,
        )
        .unwrap();
        pg_query::parse(&emitted).unwrap();
        assert!(!emitted.is_empty(), "{sql}");
    }
}

#[test]
fn modified_casts_and_typed_nulls_report_reference_typmods() {
    let timestamp = DataType::Timestamp {
        unit: TimeUnit::Microsecond,
    };
    let interval = DataType::Duration {
        unit: TimeUnit::Microsecond,
    };
    check(
        "SELECT ts, tms::timestamp(3), ts::timestamp(6), ts::timestamp, NULL::timestamp(3) FROM tt",
        &[-1, 3, 6, -1, 3],
        &[
            timestamp.clone(),
            DataType::Timestamp {
                unit: TimeUnit::Millisecond,
            },
            timestamp.clone(),
            timestamp.clone(),
            timestamp.clone(),
        ],
    );
    check(
        "SELECT NULL::interval(3), NULL::interval(6), NULL::numeric(10,2), NULL::varchar(5), 15::numeric(15,5), 'xy'::varchar(5)",
        &[2147418115, 2147418118, 655366, 9, 983049, 9],
        &[
            interval.clone(),
            interval,
            DataType::Decimal {
                precision: 10,
                scale: 2,
            },
            ValueType::text(true).data.clone(),
            DataType::Decimal {
                precision: 15,
                scale: 5,
            },
            ValueType::text(true).data,
        ],
    );
}

#[test]
fn modifiers_follow_derived_tables_joins_and_common_arms() {
    let timestamp = DataType::Timestamp {
        unit: TimeUnit::Microsecond,
    };
    check(
        "SELECT a.ts3, b.ts6, CASE WHEN true THEN a.ts3 ELSE a.ts3 END AS same, COALESCE(a.ts3, a.ts3) AS shared, COALESCE(a.ts3, b.ts6) AS mixed FROM (SELECT TIMESTAMP '2024-01-01 00:00:01.5'::timestamp(3) AS ts3) a JOIN (SELECT TIMESTAMP '2024-01-01 00:00:01.5'::timestamp(6) AS ts6) b ON true",
        &[3, 6, 3, 3, -1],
        &[
            timestamp.clone(),
            timestamp.clone(),
            timestamp.clone(),
            timestamp.clone(),
            timestamp,
        ],
    );
}

#[test]
fn every_admitted_modifier_survives_relational_composition() {
    let cases = [
        (
            "TIMESTAMP '2024-01-01 00:00:01.5'::timestamp(3)",
            3,
            DataType::Timestamp {
                unit: TimeUnit::Microsecond,
            },
        ),
        (
            "INTERVAL '1.5 seconds'::interval(3)",
            2147418115,
            DataType::Duration {
                unit: TimeUnit::Microsecond,
            },
        ),
        (
            "15::numeric(15,5)",
            983049,
            DataType::Decimal {
                precision: 15,
                scale: 5,
            },
        ),
        ("'xy'::varchar(5)", 9, ValueType::text(true).data),
    ];
    for (expression, typmod, data) in cases {
        for value in [
            expression.to_owned(),
            format!("NULL::{}", expression.split("::").last().unwrap()),
        ] {
            for sql in [
                format!("SELECT {value} AS v"),
                format!("SELECT d.v FROM (SELECT {value} AS v) d"),
                format!("SELECT d.v FROM (SELECT {value} AS v) d JOIN (SELECT 1 AS id) r ON true"),
                format!("SELECT CASE WHEN true THEN d.v ELSE d.v END FROM (SELECT {value} AS v) d"),
                format!("SELECT COALESCE(d.v, d.v) FROM (SELECT {value} AS v) d"),
            ] {
                check(&sql, &[typmod], &[data.clone()]);
            }
        }
    }
}

#[cfg(feature = "reference")]
#[test]
fn interval_field_masks_emit_parseable_result_types() {
    let interval = DataType::Duration {
        unit: TimeUnit::Microsecond,
    };
    for (fields, mask) in [
        ("year", 4),
        ("month", 2),
        ("day", 8),
        ("hour", 1024),
        ("minute", 2048),
        ("second", 4096),
        ("year to month", 6),
        ("day to hour", 1032),
        ("day to minute", 3080),
        ("day to second", 7176),
        ("hour to minute", 3072),
        ("hour to second", 7168),
        ("minute to second", 6144),
    ] {
        let sql = format!("SELECT NULL::interval {fields}");
        let parsed = pg_query::parse(&sql).unwrap();
        let N::SelectStmt(select) = parsed.protobuf.stmts[0]
            .stmt
            .as_ref()
            .unwrap()
            .node
            .as_ref()
            .unwrap()
        else {
            panic!("{sql}");
        };
        let N::ResTarget(target) = select.target_list[0].node.as_ref().unwrap() else {
            panic!("{sql}");
        };
        let N::TypeCast(cast) = target.val.as_ref().unwrap().node.as_ref().unwrap() else {
            panic!("{sql}");
        };
        let N::AConst(first) = cast.type_name.as_ref().unwrap().typmods[0]
            .node
            .as_ref()
            .unwrap()
        else {
            panic!("{sql}");
        };
        let Some(Val::Ival(parsed_mask)) = &first.val else {
            panic!("{sql}");
        };
        assert_eq!(parsed_mask.ival, mask, "{sql}");
        check(&sql, &[(mask << 16) | 0xFFFF], &[interval.clone()]);
        let emitted = cugeo_geometry_sql::reference::emit_compiled(
            &compiled(&sql),
            &super::temporal_types::catalog(),
            1024 * 1024,
        )
        .unwrap();
        assert!(
            emitted
                .rsplit(" SELECT ")
                .next()
                .unwrap()
                .contains(&format!("interval {fields}")),
            "{sql}: {emitted}"
        );
    }
    check(
        "SELECT NULL::interval second(3)",
        &[(4096 << 16) | 3],
        &[interval],
    );
}

#[cfg(feature = "reference")]
#[test]
fn emitted_interval_precision_keeps_full_range_and_precision() {
    fn result_types(sql: &str) -> Vec<(Vec<String>, Vec<i32>)> {
        let parsed = pg_query::parse(sql).unwrap();
        let N::SelectStmt(select) = parsed.protobuf.stmts[0]
            .stmt
            .as_ref()
            .unwrap()
            .node
            .as_ref()
            .unwrap()
        else {
            panic!("{sql}");
        };
        select
            .target_list
            .iter()
            .map(|node| {
                let N::ResTarget(target) = node.node.as_ref().unwrap() else {
                    panic!("{sql}");
                };
                let N::TypeCast(cast) = target.val.as_ref().unwrap().node.as_ref().unwrap() else {
                    panic!("{sql}");
                };
                let ty = cast.type_name.as_ref().unwrap();
                let names = ty
                    .names
                    .iter()
                    .map(|node| match node.node.as_ref().unwrap() {
                        N::String(name) => name.sval.clone(),
                        _ => panic!("{sql}"),
                    })
                    .collect();
                let modifiers = ty
                    .typmods
                    .iter()
                    .map(|node| match node.node.as_ref().unwrap() {
                        N::AConst(value) => match value.val.as_ref().unwrap() {
                            Val::Ival(value) => value.ival,
                            _ => panic!("{sql}"),
                        },
                        _ => panic!("{sql}"),
                    })
                    .collect();
                (names, modifiers)
            })
            .collect()
    }

    let expected = (
        vec!["pg_catalog".into(), "interval".into()],
        vec![0x7FFF, 3],
    );
    assert_eq!(
        result_types("SELECT NULL::interval(3)"),
        vec![expected.clone()]
    );
    for expression in ["INTERVAL '1.5 seconds'::interval(3)", "NULL::interval(3)"] {
        for sql in [
            format!("SELECT {expression} AS v"),
            format!("SELECT d.v FROM (SELECT {expression} AS v) d"),
            format!("SELECT a.v FROM (SELECT {expression} AS v) a JOIN (SELECT 1 AS id) b ON true"),
            format!("SELECT CASE WHEN true THEN a.v ELSE b.v END AS v, COALESCE(a.v,b.v) AS c FROM (SELECT {expression} AS v) a JOIN (SELECT {expression} AS v) b ON true"),
        ] {
            let value = compiled(&sql);
            let columns = value.result_columns();
            for column in columns {
                assert_eq!(column.sql_type, Some(cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "interval")));
                assert_eq!(column.typmod, (0x7FFF << 16) | 3);
            }
            let emitted = cugeo_geometry_sql::reference::emit_compiled(
                &value, &super::temporal_types::catalog(), 1024 * 1024,
            ).unwrap();
            assert_eq!(result_types(&emitted), vec![expected.clone(); columns.len()], "{sql}: {emitted}");
        }
    }
}

#[cfg(feature = "reference")]
#[test]
fn emitted_results_keep_modifier_casts() {
    let sql = "SELECT NULL::timestamp(3), NULL::interval(3), NULL::interval hour to minute, NULL::numeric(10,2), NULL::varchar(5)";
    let value = compiled(sql);
    assert_eq!(
        value.result_typmods().collect::<Vec<_>>(),
        &[3, 2147418115, 201392127, 655366, 9]
    );
    let emitted = cugeo_geometry_sql::reference::emit_compiled(
        &value,
        &super::temporal_types::catalog(),
        1024 * 1024,
    )
    .unwrap();
    pg_query::parse(&emitted).unwrap();
    let result = emitted.rsplit(" SELECT ").next().unwrap();
    for cast in [
        "pg_catalog.timestamp(3)",
        "interval(3)",
        "interval hour to minute",
        "pg_catalog.numeric(10,2)",
        "pg_catalog.varchar(5)",
    ] {
        assert!(result.contains(cast), "{cast}: {result}");
    }
}

#[test]
fn conditional_window_identity_is_independent_of_placement() {
    for function in ["first_value", "last_value", "lag", "lead"] {
        let window = format!("{function}('xy'::varchar(5)) OVER ()");
        for expression in [
            format!("COALESCE({window},{window})"),
            format!("CASE WHEN true THEN {window} ELSE {window} END"),
            format!("COALESCE({window},NULL)"),
            format!("COALESCE('z',{window})"),
            format!("COALESCE(v,v) FROM (SELECT {window} AS v) d"),
        ] {
            let sql = format!("SELECT {expression}");
            let value = compiled(&sql);
            assert_eq!(
                value.result_columns()[0].sql_type,
                Some(cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "varchar")),
                "{sql}"
            );
            assert_eq!(value.result_typmods().collect::<Vec<_>>(), [-1], "{sql}");
        }
    }
}

#[test]
fn nullif_preserves_only_the_equality_selected_base_modifier() {
    for (expression, base, modifier) in [
        ("NULLIF(15::numeric(15,5),i4)", "numeric", 983049),
        ("NULLIF(i4,15::numeric(15,5))", "numeric", -1),
        ("NULLIF(id,15::numeric(15,5))", "numeric", -1),
        ("NULLIF(1::int4,2::numeric)", "numeric", -1),
        ("NULLIF(2::int4,2::numeric)", "numeric", -1),
        ("NULLIF(NULL::int8,2::numeric)", "numeric", -1),
        ("NULLIF(i4,id)", "int4", -1),
        ("NULLIF(id,i4)", "int8", -1),
        (
            "NULLIF(NULL::interval(3),NULL::interval)",
            "interval",
            2147418115,
        ),
        ("NULLIF(NULL::timestamp(3),ts)", "timestamp", 3),
        ("NULLIF(tms::timestamp(3),tms)", "timestamp", 3),
        ("NULLIF('xy'::varchar(5),t)", "text", -1),
        ("NULLIF(15::numeric(15,5),i4)::float8", "float8", -1),
        ("NULLIF(1::float8,0::float8)", "float8", -1),
    ] {
        let sql = format!("SELECT {expression} FROM tt");
        let value = compiled(&sql);
        assert_eq!(
            value.result_columns()[0].sql_type,
            Some(cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", base)),
            "{sql}"
        );
        assert_eq!(
            value.result_typmods().collect::<Vec<_>>(),
            [modifier],
            "{sql}"
        );
    }
}

#[test]
fn in_parameters_follow_array_common_identity_and_single_equality() {
    for (predicate, base) in [
        ("'xy'::varchar IN ($1,'a')", "varchar"),
        ("'xy'::varchar NOT IN ($1,'a')", "varchar"),
        ("'xy'::varchar IN ($1,$2)", "varchar"),
        ("'xy'::varchar IN ($1)", "text"),
        ("'xy'::varchar IN ($1,t)", "text"),
        ("'xy'::varchar IN ($1,'a',t)", "varchar"),
    ] {
        let sql = format!("SELECT i4 FROM tt WHERE {predicate}");
        let value = compiled(&sql);
        for key in value.parameter_types().values() {
            assert_eq!(
                *key,
                cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", base),
                "{sql}"
            );
        }
        assert!(!value.parameter_types().is_empty(), "{sql}");
    }
}

#[test]
fn opaque_and_geography_projections_keep_their_declared_identity_contract() {
    for geography in [false, true] {
        let mut catalog = super::temporal_types::catalog();
        if geography {
            let DataType::Geometry(geometry) =
                ValueType::geometry([cugeo_geometry_plan::Family::Point], true).data
            else {
                unreachable!()
            };
            catalog.tables[0].declaration.fields[7].value_type.data = DataType::Geography(geometry);
            catalog.tables[0].source_types.insert(
                cugeo_geometry_plan::FieldId(7),
                cugeo_geometry_sql::SqlTypeKey::new("public", "geography"),
            );
        }
        let source = catalog.tables[0].declaration.fields[7]
            .value_type
            .data
            .clone();
        for sql in [
            "SELECT id,tz FROM tt",
            "SELECT d.id,d.tz FROM (SELECT id,tz FROM tt) d",
        ] {
            let CompileOutcome::Compiled(value) = compile(sql, &catalog, &SqlLimits::default())
            else {
                panic!("{sql}")
            };
            assert_eq!(value.plan.graph().result.fields[1].name, "tz");
            assert_eq!(value.plan.graph().result.fields[1].value_type.data, source);
            assert_eq!(
                value.result_columns()[1].sql_type,
                geography.then(|| cugeo_geometry_sql::SqlTypeKey::new("public", "geography"))
            );
            assert_eq!(value.result_columns()[1].typmod, -1);
            #[cfg(feature = "reference")]
            assert_eq!(
                cugeo_geometry_sql::reference::emit_compiled(&value, &catalog, 1024 * 1024).is_ok(),
                geography
            );
        }
    }
}
