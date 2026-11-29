// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! SQL binding of the unary geometry functions (ST_Centroid, ST_Envelope,
//! ST_Buffer, ST_NPoints, GeometryType/ST_GeometryType, ST_AsText/ST_AsEWKT,
//! ST_XMin..ST_YMax), ST_Touches, ST_DistanceSphere, floor and
//! EXTRACT/date_part: every
//! geometry-valued call types
//! its consumer's operand, so nested calls select geometry overloads, an
//! unresolvable inner call is reported by name, and an integer ST_Area or
//! ST_ConvexHull operand is invalid apart from the overloads the dialect does
//! not admit.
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

fn catalog() -> SqlCatalog {
    let int8 = |n: &str| SqlColumnSchema::new(n, ValueType::int64(false));
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([
            source(
                "trip",
                vec![
                    int8("t_tripkey"),
                    SqlColumnSchema::new(
                        "t_pickuptime",
                        ValueType::timestamp(TimeUnit::Millisecond, true),
                    ),
                    SqlColumnSchema::new("t_pickupday", ValueType::date(true)),
                    SqlColumnSchema::new("t_pickuploc", ValueType::binary(false)),
                    SqlColumnSchema::new("t_dropoffloc", ValueType::binary(false)),
                ],
            ),
            source(
                "zone",
                vec![
                    int8("z_zonekey"),
                    SqlColumnSchema::new("z_name", ValueType::text(false)),
                    SqlColumnSchema::new("z_boundary", ValueType::binary(true)),
                ],
            ),
            source(
                "parcel",
                vec![
                    SqlColumnSchema::new("p_rank", ValueType::int32(true)),
                    int8("p_key"),
                    SqlColumnSchema::new("p_label", ValueType::text(true)),
                    SqlColumnSchema::new("p_wkb", ValueType::binary(true)),
                    SqlColumnSchema::new("p_outline", polygon([Axes::XY])),
                    SqlColumnSchema::new("p_solid", polygon([Axes::XYZ])),
                    SqlColumnSchema::new("p_measured", polygon([Axes::XYM])),
                    SqlColumnSchema::new("p_full", polygon([Axes::XYZM])),
                ],
            ),
        ])
        .unwrap();
    catalog
}

fn polygon(axes: impl IntoIterator<Item = Axes>) -> ValueType {
    let mut value_type = ValueType::geometry([Family::Polygon], true);
    let DataType::Geometry(geometry) = &mut value_type.data else {
        unreachable!()
    };
    geometry.axes = axes.into_iter().collect();
    value_type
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

fn call(compiled: &CompiledSql, operation: Operation) -> &BoundExpression {
    let found: Vec<_> = compiled
        .plan
        .graph()
        .expressions
        .iter()
        .filter(
            |e| matches!(&e.kind, BoundExprKind::Call { operation: op, .. } if *op == operation),
        )
        .collect();
    assert_eq!(found.len(), 1, "{operation:?}");
    found[0]
}

const Z: &str = "ST_GeomFromWKB(z.z_boundary)";

#[test]
fn area_and_convex_hull_classify_declared_geometry_axes() {
    for axes in [Axes::XYZ, Axes::XYM, Axes::XYZM, Axes::XY] {
        let mut geometry = ValueType::geometry([Family::Polygon], true);
        let DataType::Geometry(value) = &mut geometry.data else {
            unreachable!()
        };
        value.axes = [axes].into();
        let mut catalog = SqlCatalog::default();
        catalog
            .register_relations([source("shape", vec![SqlColumnSchema::new("g", geometry)])])
            .unwrap();
        for function in ["ST_Area", "ST_ConvexHull"] {
            let sql = format!("SELECT {function}(g) FROM shape");
            match compile(&sql, &catalog, &SqlLimits::default()) {
                CompileOutcome::Compiled(_) if axes == Axes::XY => {}
                CompileOutcome::Invalid(diagnostic) if axes != Axes::XY => {
                    assert_eq!(diagnostic.code, SqlCode::Unsupported, "{sql} {axes:?}");
                    assert_eq!(
                        diagnostic.binder.as_ref().map(|d| d.code),
                        Some(DiagnosticCode::UnsupportedSemanticProperty),
                        "{sql} {axes:?}"
                    );
                }
                other => panic!("{sql} {axes:?}: {other:?}"),
            }
        }
    }
}

#[test]
fn geometry_valued_calls_type_their_consumers() {
    let sql =
        format!("SELECT ST_X(ST_Centroid({Z})) AS cx, ST_Area(ST_Envelope({Z})) AS a FROM zone z");
    assert_eq!(
        result_types(&sql),
        vec![ValueType::float64(true), ValueType::float64(true)]
    );
    let compiled = ok(&format!("SELECT ST_Y(ST_Centroid({Z})) FROM zone z"));
    let centroid = call(&compiled, Operation::Centroid);
    let DataType::Geometry(geometry) = &centroid.value_type.data else {
        panic!("{centroid:?}")
    };
    assert_eq!(geometry.families, [Family::Point].into());
    assert!(geometry.may_be_empty);
    let compiled = ok(&format!("SELECT ST_Envelope({Z}) IS NULL FROM zone z"));
    let DataType::Geometry(envelope) = &call(&compiled, Operation::Envelope).value_type.data else {
        panic!()
    };
    assert!(envelope.families.contains(&Family::Point));
    assert!(envelope.families.contains(&Family::MultiPolygon));
}

#[test]
fn measures_and_names_have_postgresql_types() {
    let sql = format!(
        "SELECT ST_NPoints({Z}), ST_GeometryType({Z}), GeometryType({Z}), ST_XMin({Z}), \
         ST_YMin({Z}), ST_XMax({Z}), ST_YMax({Z}) FROM zone z"
    );
    assert_eq!(
        result_types(&sql),
        vec![
            ValueType::int32(true),
            ValueType::text(true),
            ValueType::text(true),
            ValueType::float64(true),
            ValueType::float64(true),
            ValueType::float64(true),
            ValueType::float64(true),
        ]
    );
    // A non-NULL operand keeps the point count and type name non-NULL; a
    // box ordinate is NULL for an EMPTY operand.
    let sql = "SELECT ST_NPoints(ST_GeomFromWKB(t_pickuploc)), \
               ST_GeometryType(ST_GeomFromWKB(t_pickuploc)), \
               ST_XMin(ST_GeomFromWKB(t_pickuploc)) FROM trip";
    assert_eq!(
        result_types(sql),
        vec![
            ValueType::int32(false),
            ValueType::text(false),
            ValueType::float64(true)
        ]
    );
    let compiled = ok(&format!(
        "SELECT ST_GeometryType({Z}) AS g, count(*) FROM zone z GROUP BY ST_GeometryType({Z}) ORDER BY g"
    ));
    call(&compiled, Operation::StGeometryType);
}

#[test]
fn buffer_binds_a_point_operand_and_a_float8_distance() {
    let sql = "SELECT ST_Area(ST_Buffer(ST_GeomFromWKB(t_pickuploc), 0.5)), \
               ST_Area(ST_Buffer(ST_GeomFromWKB(t_pickuploc), 2)) FROM trip";
    assert_eq!(
        result_types(sql),
        vec![ValueType::float64(false), ValueType::float64(false)]
    );
}

#[test]
fn buffer_default_style_literals_keep_the_two_argument_operation() {
    for style in [
        "quad_segs=8",
        "quad_segs=8x",
        "quad_segs=8.0",
        "mitre_limit=garbage",
        "miter_limit=garbage",
        "quad_segs=08",
        "quad_segs=+8",
        "  quad_segs=8  endcap=round join=round side=both  ",
        "endcap=round join=round",
        "quad_segs=2 quad_segs=8 mitre_limit=3",
        "join=mitre join=round",
        "",
    ] {
        let sql =
            format!("SELECT ST_Buffer(ST_GeomFromWKB(t_pickuploc), 0.5, '{style}') FROM trip");
        let compiled = ok(&sql);
        let buffer = call(&compiled, Operation::Buffer);
        assert!(
            matches!(&buffer.kind, BoundExprKind::Call { arguments, .. } if arguments.len() == 2)
        );
    }
    let retained_call = ok(
        "SELECT ST_Buffer(ST_Centroid(ST_GeomFromWKB(t_pickuploc)), 50.0, 'quad_segs=8') FROM trip",
    );
    assert!(matches!(
        &call(&retained_call, Operation::Buffer).kind,
        BoundExprKind::Call { arguments, .. } if arguments.len() == 2
    ));
    for sql in [
        "SELECT ST_Buffer(ST_GeomFromWKB(t_pickuploc), 0.5, NULL) FROM trip",
        "SELECT ST_Buffer(NULL::geometry, 0.5, 'quad_segs=2')",
        "SELECT ST_Buffer(NULL::geometry, 0.5, 'endcap=flat')",
        "SELECT ST_Buffer(ST_GeomFromWKB(t_pickuploc), NULL::float8, 'endcap=flat') FROM trip",
        "SELECT ST_Buffer(ST_GeomFromWKB(t_pickuploc), NULL::float8, 'quad_segs=2') FROM trip",
    ] {
        let compiled = ok(sql);
        assert!(compiled.plan.graph().result.fields[0].value_type.nullable);
        assert!(!compiled.plan.graph().expressions.iter().any(|expression| {
            matches!(
                &expression.kind,
                BoundExprKind::Call {
                    operation: Operation::Buffer,
                    ..
                }
            )
        }));
    }
}

#[test]
fn buffer_valid_nondefault_styles_are_unsupported() {
    for style in [
        "quad_segs=0",
        "quad_segs=-1",
        "quad_segs=65537",
        "endcap=flat",
        "join=bevel",
        "side=left",
        "side=right side=both",
    ] {
        let sql = format!("SELECT ST_Buffer(ST_GeomFromWKB(t_pickuploc), 1, '{style}') FROM trip");
        assert_eq!(bad(&sql).code, SqlCode::Unsupported, "{style}");
    }
    assert_eq!(
        bad("SELECT ST_Buffer(ST_GeomFromWKB(z_boundary), 1, z_name) FROM zone").code,
        SqlCode::Unsupported
    );
}

#[test]
fn touches_is_a_two_geometry_predicate() {
    let compiled = ok(&format!(
        "SELECT z.z_name FROM zone z JOIN zone c ON ST_Touches({Z}, ST_GeomFromWKB(c.z_boundary)) \
         WHERE c.z_name = 'x'"
    ));
    let touches = call(&compiled, Operation::Touches);
    assert_eq!(touches.value_type.data, DataType::Boolean);
}

fn overloads(compiled: &CompiledSql, operation: Operation) -> Vec<String> {
    compiled
        .plan
        .graph()
        .expressions
        .iter()
        .filter_map(|e| match &e.kind {
            BoundExprKind::Call {
                operation: op,
                overload,
                ..
            } if *op == operation => Some(overload.clone()),
            _ => None,
        })
        .collect()
}

#[test]
fn distance_sphere_binds_both_overloads_to_float8() {
    let a = "ST_GeomFromWKB(t_pickuploc, 4326)";
    let b = "ST_GeomFromWKB(t_dropoffloc, 4326)";
    let sql = format!(
        "SELECT ST_DistanceSphere({a}, {b}), ST_DistanceSphere({a}, {b}, 6371000.0) / 1000.0, \
         public.st_distancesphere({a}, {b}, t_tripkey) FROM trip"
    );
    let compiled = ok(&sql);
    // Two operands: an EMPTY operand is NULL. Three: -1 for EMPTY, so only
    // a NULL operand makes the result NULL.
    assert_eq!(
        result_types(&sql),
        vec![
            ValueType::float64(true),
            ValueType::float64(false),
            ValueType::float64(false)
        ]
    );
    let mut bound = overloads(&compiled, Operation::DistanceSphere);
    bound.sort();
    assert_eq!(
        bound,
        [
            "geometry_geometry",
            "geometry_geometry_radius",
            "geometry_geometry_radius"
        ]
    );
    let emitted = reference::emit_compiled(&compiled, &catalog(), 100_000).unwrap();
    assert_eq!(
        emitted.matches("\"public\".\"st_distancesphere\"(").count(),
        3
    );
    assert_eq!(
        result_types("SELECT ST_DistanceSphere(ST_GeomFromWKB(z_boundary), ST_GeomFromWKB(z_boundary), 1) FROM zone"),
        vec![ValueType::float64(true)]
    );
}

#[test]
fn distance_sphere_rejects_operands_postgis_resolves_no_overload_for() {
    for sql in [
        "SELECT ST_DistanceSphere(t_tripkey, ST_GeomFromWKB(t_pickuploc)) FROM trip",
        "SELECT ST_DistanceSphere(ST_GeomFromWKB(t_pickuploc), ST_GeomFromWKB(t_pickuploc), 'x'::text) FROM trip",
        "SELECT ST_DistanceSphere(ST_GeomFromWKB(t_pickuploc)) FROM trip",
    ] {
        assert_eq!(bad(sql).code, SqlCode::UndefinedFunction, "{sql}");
    }
}

#[test]
fn floor_binds_float8() {
    let sql = "SELECT floor(ST_Distance(ST_GeomFromWKB(t_pickuploc), ST_GeomFromWKB(t_dropoffloc)) / 0.01) AS b FROM trip";
    assert_eq!(result_types(sql), vec![ValueType::float64(true)]);
    // PostgreSQL resolves floor(int8) to floor(double precision).
    assert_eq!(
        result_types("SELECT floor(t_tripkey) FROM trip"),
        vec![ValueType::float64(false)]
    );
    bad("SELECT floor(1.5) FROM trip");
}

/// PostgreSQL resolves julian, `j` and `jd` to one field, in any case, and
/// nothing longer or shorter.
#[test]
fn extract_and_date_part_resolve_julian_spellings() {
    for spelling in ["julian", "JULIAN", "Julian", "j", "J", "jd", "JD"] {
        let compiled = ok(&format!(
            "SELECT date_part('{spelling}', t_pickuptime) FROM trip"
        ));
        let part = call(&compiled, Operation::DatePart);
        let BoundExprKind::Call { arguments, .. } = &part.kind else {
            unreachable!()
        };
        assert_eq!(
            compiled.plan.graph().expressions[arguments[0].0 as usize].kind,
            BoundExprKind::Literal {
                value: Literal::Text("julian".into())
            },
            "{spelling}"
        );
    }
    assert_eq!(
        result_types(
            "SELECT EXTRACT(julian FROM t_pickuptime), date_part('jd', t_pickuptime) FROM trip"
        ),
        vec![ValueType::numeric(true), ValueType::float64(true)]
    );
    for spelling in ["julia", "julians", "jds", "js", "julianxyz"] {
        bad(&format!(
            "SELECT date_part('{spelling}', t_pickuptime) FROM trip"
        ));
    }
}

#[test]
fn extract_and_date_part_resolve_postgresql_fields() {
    let sql = "SELECT EXTRACT(HOUR FROM t_pickuptime), date_part('Hours', t_pickuptime), \
               EXTRACT(epoch FROM t_pickuptime), extract('isodow' FROM t_pickuptime) FROM trip";
    assert_eq!(
        result_types(sql),
        vec![
            ValueType::numeric(true),
            ValueType::float64(true),
            ValueType::numeric(true),
            ValueType::numeric(true)
        ]
    );
    let compiled = ok("SELECT date_part('microseconds', t_pickuptime) FROM trip");
    let part = call(&compiled, Operation::DatePart);
    let BoundExprKind::Call { arguments, .. } = &part.kind else {
        unreachable!()
    };
    let field = &compiled.plan.graph().expressions[arguments[0].0 as usize];
    assert_eq!(
        field.kind,
        BoundExprKind::Literal {
            value: Literal::Text("microsecond".into())
        }
    );
    for sql in [
        "SELECT EXTRACT(timezone FROM t_pickuptime) FROM trip",
        "SELECT date_part(z_name, t_pickuptime) FROM trip, zone",
        "SELECT EXTRACT(hour FROM t_tripkey) FROM trip",
    ] {
        bad(sql);
    }
}

/// date_part(text, date) is PostgreSQL's SQL function over the date's
/// midnight timestamp; EXTRACT(field FROM date) is extract_date, whose epoch
/// is a whole number of seconds (scale 0, not the timestamp's scale 6) and
/// whose time-of-day fields raise for every present row.
#[test]
fn extract_and_date_part_of_a_date() {
    let sql = "SELECT EXTRACT(dow FROM t_pickupday), date_part('epoch', t_pickupday), \
               EXTRACT(epoch FROM t_pickupday) FROM trip";
    assert_eq!(
        result_types(sql),
        vec![
            ValueType::numeric(true),
            ValueType::float64(true),
            ValueType::numeric(true)
        ]
    );
    let compiled = ok("SELECT date_part('hour', t_pickupday) FROM trip");
    call(&compiled, Operation::ToTimestamp);
    let compiled = ok("SELECT EXTRACT(year FROM t_pickupday) FROM trip");
    call(&compiled, Operation::ToTimestamp);
    let compiled = ok("SELECT EXTRACT(epoch FROM t_pickupday) FROM trip");
    call(&compiled, Operation::SubtractDate);
    call(&compiled, Operation::Multiply);
    call(&compiled, Operation::ToNumeric);
    // The Julian day number of a date is a whole number, not the midnight
    // timestamp's julian at scale 20 to 28.
    let compiled = ok("SELECT EXTRACT(julian FROM t_pickupday) FROM trip");
    call(&compiled, Operation::SubtractDate);
    call(&compiled, Operation::Add);
    call(&compiled, Operation::ToNumeric);
    let compiled = ok("SELECT date_part('julian', t_pickupday) FROM trip");
    call(&compiled, Operation::ToTimestamp);
    for field in ["hour", "minute", "second", "milliseconds", "microseconds"] {
        let diagnostic = bad(&format!(
            "SELECT EXTRACT({field} FROM t_pickupday) FROM trip"
        ));
        let text = format!("{diagnostic:?}");
        assert!(text.contains("not supported for type date"), "{text}");
    }
}

#[test]
fn an_unresolvable_inner_call_is_reported_by_name() {
    let diagnostic = bad(&format!("SELECT ST_X(ST_PointOnSurface({Z})) FROM zone z"));
    let text = format!("{diagnostic:?}");
    assert!(
        text.contains("st_pointonsurface") && text.contains("no admitted function"),
        "{text}"
    );
}

#[test]
fn the_distance_operator_is_st_distance() {
    // The SQL oracle's geometry `<->` procedure is the ST_Distance C function, so
    // the operator spelling binds the same plan as the function spelling.
    const P: &str = "ST_GeomFromText('POINT (1 2)')";
    let pairs = [
        (
            format!("SELECT z.z_zonekey FROM zone z ORDER BY {Z} <-> {P}, z.z_zonekey LIMIT 3"),
            format!(
                "SELECT z.z_zonekey FROM zone z ORDER BY ST_Distance({Z}, {P}), z.z_zonekey LIMIT 3"
            ),
        ),
        (
            format!("SELECT z.z_name, {P} OPERATOR(public.<->) {Z} AS d FROM zone z"),
            format!("SELECT z.z_name, ST_Distance({P}, {Z}) AS d FROM zone z"),
        ),
        (
            format!(
                "SELECT t.t_tripkey FROM trip t JOIN zone z ON ST_KNN(ST_GeomFromWKB(t.t_pickuploc), {Z}, 2, FALSE) \
                 WHERE ST_GeomFromWKB(t.t_pickuploc) <-> {Z} < 0.5"
            ),
            format!(
                "SELECT t.t_tripkey FROM trip t JOIN zone z ON ST_KNN(ST_GeomFromWKB(t.t_pickuploc), {Z}, 2, FALSE) \
                 WHERE ST_Distance(ST_GeomFromWKB(t.t_pickuploc), {Z}) < 0.5"
            ),
        ),
    ];
    for (operator, function) in &pairs {
        let (operator, function) = (ok(operator), ok(function));
        assert_eq!(
            operator.plan.plan_fingerprint(),
            function.plan.plan_fingerprint()
        );
        let distance = call(&operator, Operation::Distance);
        assert_eq!(distance.value_type, ValueType::float64(true));
    }
    assert_eq!(
        result_types(&format!("SELECT {Z} <-> {P} AS d FROM zone z")),
        vec![ValueType::float64(true)]
    );
    // Only geometry operands select the operator's geometry overload.
    bad("SELECT z.z_zonekey <-> 2 FROM zone z");
}

fn invalid(sql: &str) -> SqlDiagnostic {
    match compile(sql, &catalog(), &SqlLimits::default()) {
        CompileOutcome::Invalid(d) => d,
        other => panic!("expected Invalid: {sql}: {other:#?}"),
    }
}

/// PostgreSQL 18.6 / SQL spatial extension 3.6.4 captures give 42883:
/// no implicit integer-to-geometry/geography/text cast.
#[test]
fn integer_area_and_convex_hull_operands_are_undefined_functions() {
    for function in ["ST_Area", "ST_ConvexHull"] {
        for operand in ["p.p_rank", "p.p_key", "1", "3000000000"] {
            let sql = format!("SELECT {function}({operand}) FROM parcel p");
            let diagnostic = invalid(&sql);
            assert_eq!(diagnostic.code, SqlCode::UndefinedFunction, "{sql}");
            assert_eq!(diagnostic.binder.as_ref().map(|d| d.code), None, "{sql}");
            assert_eq!(diagnostic.offset, sql.find(function), "{sql}");
        }
    }
    // The inner call is refused first, as PostgreSQL resolves it first.
    let sql = "SELECT ST_Area(ST_ConvexHull(p.p_rank)) FROM parcel p";
    let diagnostic = invalid(sql);
    assert_eq!(diagnostic.code, SqlCode::UndefinedFunction);
    assert_eq!(diagnostic.offset, sql.find("ST_ConvexHull"));
}

#[test]
fn area_and_convex_hull_capability_gaps_keep_their_codes() {
    for sql in [
        "SELECT ST_Area(p.p_label) FROM parcel p",
        "SELECT ST_ConvexHull(p.p_label) FROM parcel p",
        "SELECT ST_Area('POINT (0 0)') FROM parcel p",
        "SELECT ST_ConvexHull('POINT (0 0)') FROM parcel p",
        "SELECT ST_Area(NULL) FROM parcel p",
        "SELECT ST_ConvexHull(NULL) FROM parcel p",
        "SELECT ST_DWithin(p.p_label, p.p_label, p.p_rank) FROM parcel p",
    ] {
        let diagnostic = invalid(sql);
        assert_eq!(diagnostic.code, SqlCode::UnadmittedFunction, "{sql}");
        assert_eq!(diagnostic.binder.as_ref().map(|d| d.code), None, "{sql}");
    }
    for sql in [
        "SELECT ST_Area(p.p_solid) FROM parcel p",
        "SELECT ST_ConvexHull(p.p_solid) FROM parcel p",
    ] {
        let diagnostic = invalid(sql);
        assert_eq!(diagnostic.code, SqlCode::Unsupported, "{sql}");
        assert_eq!(
            diagnostic.binder.as_ref().map(|d| d.code),
            Some(DiagnosticCode::UnsupportedSemanticProperty),
            "{sql}"
        );
    }
    let diagnostic = invalid("SELECT ST_Area(ST_PointOnSurface(p.p_key)) FROM parcel p");
    assert_eq!(diagnostic.code, SqlCode::UndefinedFunction);
    assert_eq!(
        diagnostic.subject,
        SqlSubject::Symbol(vec!["st_pointonsurface".into()])
    );
}

/// The operand position, not the presence of an integer, decides: a declared
/// XY geometry binds, and an integer radius takes PostgreSQL's implicit cast
/// to float8.
#[test]
fn area_and_convex_hull_bind_declared_xy_geometry() {
    let compiled = ok("SELECT ST_Area(p.p_outline), ST_ConvexHull(p.p_outline) FROM parcel p");
    assert_eq!(
        call(&compiled, Operation::Area).value_type,
        ValueType::float64(true)
    );
    let DataType::Geometry(hull) = &call(&compiled, Operation::ConvexHull).value_type.data else {
        panic!()
    };
    assert_eq!(hull.families, Family::all());
    assert!(hull.may_be_empty);
    let compiled = ok("SELECT ST_DWithin(p.p_outline, p.p_outline, p.p_rank) FROM parcel p");
    call(&compiled, Operation::DWithin);
}

#[test]
fn buffer_round_resolutions_use_bounded_literal_overloads() {
    for q in [1, 2, 3, 4, 5, 16, 65536] {
        let compiled = ok(&format!(
            "SELECT ST_Buffer(ST_GeomFromWKB(t_pickuploc), 1, 'quad_segs={q}') FROM trip"
        ));
        let BoundExprKind::Call {
            overload,
            arguments,
            ..
        } = &call(&compiled, Operation::Buffer).kind
        else {
            unreachable!()
        };
        assert_eq!(overload, "geometry_float64_int32");
        assert_eq!(
            compiled.plan.graph().expressions[arguments[2].0 as usize].kind,
            BoundExprKind::Literal {
                value: Literal::Int32(q)
            }
        );
        #[cfg(feature = "reference")]
        reference::emit_compiled(&compiled, &catalog(), 1 << 20).unwrap();
    }
    let compiled =
        ok("SELECT ST_Buffer(ST_GeomFromWKB(t_pickuploc), 1, 'quad_segs=8 quad_segs=4') FROM trip");
    let BoundExprKind::Call { arguments, .. } = &call(&compiled, Operation::Buffer).kind else {
        unreachable!()
    };
    assert_eq!(
        compiled.plan.graph().expressions[arguments[2].0 as usize].kind,
        BoundExprKind::Literal {
            value: Literal::Int32(4)
        }
    );
}

#[test]
fn buffer_invalid_styles_keep_one_closed_demanded_error_literal() {
    for style in [
        "unknown=8",
        "QUAD_SEGS=8",
        "endcap=ROUND",
        "join=wrong",
        "quad_segs=",
        "quad_segs",
        "unknown=8 quad_segs=8",
        "endcap=wrong endcap=round",
    ] {
        let compiled = ok(&format!(
            "SELECT ST_Buffer(ST_GeomFromWKB(t_pickuploc), 'NaN'::float8, '{style}') FROM trip"
        ));
        let BoundExprKind::Call {
            overload,
            arguments,
            ..
        } = &call(&compiled, Operation::Buffer).kind
        else {
            unreachable!()
        };
        assert_eq!(overload, "geometry_float64_text");
        assert_eq!(
            compiled.plan.graph().expressions[arguments[2].0 as usize].kind,
            BoundExprKind::Literal {
                value: Literal::Text("invalid".into())
            }
        );
        #[cfg(feature = "reference")]
        reference::emit_compiled(&compiled, &catalog(), 1 << 20).unwrap();
    }
}

#[test]
fn buffer_null_folding_discards_constant_arithmetic_faults() {
    let compiled = ok("SELECT ST_Buffer(NULL::geometry, (1 / 0)::float8, 'endcap=flat')");
    assert!(compiled.plan.graph().result.fields[0].value_type.nullable);
    for suffix in [
        "NULL::text",
        "CAST(NULL AS text)",
        "NULL",
        "NULL::integer",
        "CAST(NULL AS integer)",
    ] {
        let sql = format!("SELECT ST_Buffer(ST_GeomFromWKB(t_pickuploc), (t_tripkey / 0)::float8, {suffix}) FROM trip");
        let compiled = ok(&sql);
        assert!(!compiled.plan.graph().expressions.iter().any(|e| matches!(
            e.kind,
            BoundExprKind::Call {
                operation: Operation::Buffer | Operation::Divide,
                ..
            }
        )));
        assert!(compiled.plan.graph().result.fields[0].value_type.nullable);
        for domain in ["FROM trip", "FROM trip WHERE false"] {
            let sql = format!(
                "SELECT ST_Buffer(ST_GeomFromWKB(t_pickuploc), (1 / 0)::float8, {suffix}) {domain}"
            );
            let compiled = ok(&sql);
            assert!(
                !compiled.plan.graph().expressions.iter().any(|e| matches!(
                    e.kind,
                    BoundExprKind::Call {
                        operation: Operation::Buffer | Operation::Divide,
                        ..
                    }
                )),
                "{sql}: PostgreSQL raises 22012 while folding the discarded argument"
            );
        }
    }
    let sql = "SELECT ST_Buffer(ST_GeomFromWKB(t_pickuploc), NULL::float8) FROM trip";
    let compiled = ok(sql);
    assert!(!compiled.plan.graph().expressions.iter().any(|e| matches!(
        e.kind,
        BoundExprKind::Call {
            operation: Operation::Buffer,
            ..
        }
    )));
}

#[test]
fn buffer_registered_default_variants_preserve_parent_canonical_plans() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let schema =
        std::fs::read_to_string(root.join("tools/spatialbench_generalization/schema.json"))
            .unwrap();
    let relations: Vec<SqlRelationSchema> = serde_json::from_str(&schema).unwrap();
    let mut catalog = SqlCatalog::default();
    catalog.register_relations(relations).unwrap();
    let directory = root.join("tools/spatialbench_generalization/cases/novel-geomfn");
    let mut variants = Vec::new();
    for entry in std::fs::read_dir(&directory).unwrap() {
        let path = entry.unwrap().path();
        let name = path.file_name().unwrap().to_str().unwrap();
        for table in ["building", "trip"] {
            let prefix = format!("nv-fn-buffer-{table}-");
            let Some(variant) = name.strip_prefix(&prefix) else {
                continue;
            };
            let Some(shape) = ["parent", "rows"]
                .into_iter()
                .find(|shape| variant.ends_with(&format!("-{shape}")))
            else {
                continue;
            };
            variants.push((path.clone(), directory.join(format!("{prefix}{shape}"))));
        }
    }
    assert!(!variants.is_empty());
    variants.sort();
    let compile_case = |path: &std::path::Path| {
        let sql = std::fs::read_to_string(path.join("query.sql")).unwrap();
        match compile(&sql, &catalog, &SqlLimits::default()) {
            CompileOutcome::Compiled(compiled) => compiled.plan,
            other => panic!("{}: {other:?}", path.display()),
        }
    };
    for (variant, parent) in variants {
        let variant_plan = compile_case(&variant);
        let parent_plan = compile_case(&parent);
        assert!(
            variant_plan.semantically_equivalent(&parent_plan),
            "{}",
            variant.display()
        );
        assert_eq!(
            variant_plan.plan_fingerprint(),
            parent_plan.plan_fingerprint(),
            "{}",
            variant.display()
        );
    }
}

#[test]
fn buffer_constant_body_errors_remain_executable_calls() {
    // The pinned reference folds these faults while planning. The calls retain
    // their runtime SQLSTATEs and are observable only on demanded rows.
    for point in ["ST_MakePoint(0, 0)", "ST_GeomFromText('POINT (0 0)')"] {
        for (distance, style, code, operation) in [
            (
                "1::float8",
                "'unknown=8'",
                SqlCode::InvalidBufferStyle,
                Operation::Buffer,
            ),
            (
                "'NaN'::float8",
                "'unknown=8'",
                SqlCode::InvalidBufferStyle,
                Operation::Buffer,
            ),
            (
                "'Infinity'::float8",
                "'quad_segs=4'",
                SqlCode::NonFiniteDistance,
                Operation::Buffer,
            ),
            (
                "'NaN'::float8",
                "'quad_segs=8'",
                SqlCode::NonFiniteDistance,
                Operation::Buffer,
            ),
            (
                "(1 / 0)::float8",
                "'unknown=8'",
                SqlCode::DivisionByZero,
                Operation::Divide,
            ),
        ] {
            let sql = format!("SELECT ST_Buffer({point}, {distance}, {style})");
            let compiled = ok(&sql);
            assert!(
                compiled.plan.graph().expressions.iter().any(|e| matches!(
                    e.kind, BoundExprKind::Call { operation: actual, .. } if actual == operation
                )),
                "{sql}"
            );
            assert_eq!(
                code.sqlstate(),
                Some(if code == SqlCode::DivisionByZero {
                    "22012"
                } else {
                    "XX000"
                })
            );
        }
        for distance in ["'NaN'::float8", "'Infinity'::float8", "'-Infinity'::float8"] {
            let compiled = ok(&format!("SELECT ST_Buffer({point}, {distance})"));
            assert!(compiled.plan.graph().expressions.iter().any(|e| matches!(
                e.kind,
                BoundExprKind::Call {
                    operation: Operation::Buffer,
                    ..
                }
            )));
        }
    }
}

#[test]
fn buffer_constant_body_folding_respects_null_and_unfolded_domains() {
    for sql in [
        "SELECT ST_Buffer(NULL::geometry, 'NaN'::float8, 'unknown=8')",
        "SELECT ST_Buffer(ST_MakePoint(0, 0), NULL::float8, 'unknown=8')",
        "SELECT ST_Buffer(ST_MakePoint(0, 0), 'NaN'::float8, NULL::text)",
    ] {
        let compiled = ok(sql);
        assert!(
            !compiled.plan.graph().expressions.iter().any(|e| matches!(
                e.kind,
                BoundExprKind::Call {
                    operation: Operation::Buffer,
                    ..
                }
            )),
            "{sql}"
        );
    }
    for sql in [
        "SELECT false AND ST_Buffer(ST_MakePoint(0, 0), 'NaN'::float8, 'unknown=8') IS NULL",
        "SELECT true OR ST_Buffer(ST_MakePoint(0, 0), 'NaN'::float8, 'unknown=8') IS NULL",
        "SELECT CASE WHEN true THEN true ELSE ST_Buffer(ST_MakePoint(0, 0), 'NaN'::float8, 'unknown=8') IS NULL END",
    ] {
        ok(sql);
    }
    for sql in [
        "SELECT ST_Buffer(ST_GeomFromWKB(t_pickuploc), 'NaN'::float8, 'unknown=8') FROM trip",
        "SELECT ST_Buffer(p_outline, 'NaN'::float8, 'unknown=8') FROM parcel",
        "SELECT ST_Buffer(ST_MakePoint(0, 0), t_tripkey::float8, 'unknown=8') FROM trip",
    ] {
        let compiled = ok(sql);
        assert!(
            matches!(&call(&compiled, Operation::Buffer).kind,
            BoundExprKind::Call { overload, .. } if overload == "geometry_float64_text"),
            "{sql}"
        );
    }
    for sql in [
        "SELECT ST_Buffer(ST_MakePoint(0, 0), (1 / 0)::float8, NULL::text)",
        "SELECT ST_Buffer(ST_MakePoint((1 / 0)::float8, 0), NULL::float8, 'unknown=8')",
    ] {
        let compiled = ok(sql);
        assert!(
            !compiled.plan.graph().expressions.iter().any(|e| matches!(
                e.kind,
                BoundExprKind::Call {
                    operation: Operation::Buffer | Operation::Divide,
                    ..
                }
            )),
            "{sql}: PostgreSQL raises 22012 while folding the discarded argument"
        );
    }
}

#[test]
fn buffer_integer_literals_use_the_reference_quadrant_overload() {
    for q in [1, 4, 8, 16, 65536] {
        let integer = ok(&format!(
            "SELECT ST_Buffer(ST_GeomFromWKB(t_pickuploc), 1, {q}) FROM trip"
        ));
        let text = ok(&format!(
            "SELECT ST_Buffer(ST_GeomFromWKB(t_pickuploc), 1, 'quad_segs={q}') FROM trip"
        ));
        assert!(integer.plan.semantically_equivalent(&text.plan), "q={q}");
        let BoundExprKind::Call { arguments, .. } = &call(&integer, Operation::Buffer).kind else {
            unreachable!()
        };
        assert_eq!(arguments.len(), if q == 8 { 2 } else { 3 });
        #[cfg(feature = "reference")]
        reference::emit_compiled(&integer, &catalog(), 1 << 20).unwrap();
    }
    for q in [0, -1, 65537] {
        assert_eq!(
            bad(&format!(
                "SELECT ST_Buffer(ST_GeomFromWKB(t_pickuploc), 1, {q}) FROM trip"
            ))
            .code,
            SqlCode::Unsupported
        );
    }
    for option in ["NULL::integer", "NULL::text"] {
        let compiled = ok(&format!(
            "SELECT ST_Buffer(ST_GeomFromWKB(t_pickuploc), 1, {option}) FROM trip"
        ));
        assert!(!compiled.plan.graph().expressions.iter().any(|e| matches!(
            e.kind,
            BoundExprKind::Call {
                operation: Operation::Buffer,
                ..
            }
        )));
        assert!(compiled.plan.graph().result.fields[0].value_type.nullable);
    }
}

#[test]
fn buffer_bigint_option_literals_are_type_errors() {
    for option in ["4::int8", "NULL::int8"] {
        let sql = format!("SELECT ST_Buffer(ST_GeomFromWKB(t_pickuploc), 1, {option}) FROM trip");
        assert_eq!(bad(&sql).code, SqlCode::UndefinedFunction, "{sql}");
    }
}

#[test]
fn buffer_numeric_option_literals_are_type_errors() {
    for option in ["4.0", "NULL::numeric", "4::float8", "NULL::float8"] {
        let sql = format!("SELECT ST_Buffer(ST_GeomFromWKB(t_pickuploc), 1, {option}) FROM trip");
        assert_eq!(bad(&sql).code, SqlCode::UndefinedFunction, "{sql}");
    }
}

#[test]
fn buffer_bigint_option_columns_are_type_errors() {
    let sql = "SELECT ST_Buffer(ST_GeomFromWKB(t_pickuploc), 1, t_tripkey) FROM trip";
    assert_eq!(bad(sql).code, SqlCode::UndefinedFunction);
}

#[test]
fn buffer_nonliteral_admitted_option_types_remain_unsupported() {
    for option in ["p_rank", "p_label"] {
        let sql = format!("SELECT ST_Buffer(p_outline, 1, {option}) FROM parcel");
        assert_eq!(bad(&sql).code, SqlCode::Unsupported, "{sql}");
    }
}

#[test]
fn collection_extract_polygon_families_and_capability_scope() {
    for family in Family::all() {
        let mut catalog = SqlCatalog::default();
        catalog
            .register_relations([source(
                "shapes",
                vec![
                    SqlColumnSchema::new("g", ValueType::geometry([family], true)),
                    SqlColumnSchema::new("selector", ValueType::int32(false)),
                ],
            )])
            .unwrap();
        let sql = "SELECT ST_CollectionExtract(g, 3) FROM shapes";
        let CompileOutcome::Compiled(compiled) = compile(sql, &catalog, &SqlLimits::default())
        else {
            panic!("{sql}: {family:?}");
        };
        let result = &compiled.plan.graph().result.fields[0].value_type;
        let expected = if matches!(family, Family::Point | Family::LineString | Family::Polygon) {
            Family::Polygon
        } else {
            Family::MultiPolygon
        };
        assert_eq!(result, &ValueType::geometry([expected], true));
        for selector in ["1", "2", "selector"] {
            let sql = format!("SELECT ST_CollectionExtract(g, {selector}) FROM shapes");
            let CompileOutcome::Invalid(error) = compile(&sql, &catalog, &SqlLimits::default())
            else {
                panic!("{sql}");
            };
            assert_eq!(error.code, SqlCode::Unsupported);
        }
        for arguments in ["g", "g, 4"] {
            let sql = format!("SELECT ST_CollectionExtract({arguments}) FROM shapes");
            let CompileOutcome::Invalid(error) = compile(&sql, &catalog, &SqlLimits::default())
            else {
                panic!("{sql}");
            };
            assert_eq!(error.code, SqlCode::Unsupported);
        }
    }
}

#[test]
fn as_text_and_as_ewkt_bind_text_with_optional_int4_digits() {
    let sql = format!(
        "SELECT ST_AsText({Z}), ST_AsEWKT({Z}), ST_AsText(ST_GeomFromWKB(t_pickuploc), 3), \
         ST_AsEWKT(ST_GeomFromWKB(t_pickuploc), '2'), ST_AsText(ST_GeomFromWKB(t_pickuploc)) \
         FROM zone z, trip"
    );
    assert_eq!(
        result_types(&sql),
        vec![
            ValueType::text(true),
            ValueType::text(true),
            ValueType::text(false),
            ValueType::text(false),
            ValueType::text(false),
        ]
    );
    let compiled = ok("SELECT ST_AsText(p_solid, p_rank) FROM parcel");
    let BoundExprKind::Call { arguments, .. } = &call(&compiled, Operation::AsText).kind else {
        unreachable!()
    };
    assert_eq!(arguments.len(), 2);
    assert_eq!(
        compiled.plan.graph().result.fields[0].value_type,
        ValueType::text(true)
    );
    // STRICT: a NULL digits constant folds the call to a typed NULL.
    let compiled = ok("SELECT ST_AsEWKT(p_outline, NULL) FROM parcel");
    assert_eq!(
        compiled.plan.graph().result.fields[0].value_type.data,
        ValueType::text(true).data
    );
}

#[test]
fn as_text_digits_outside_int4_and_extra_operands_are_undefined_functions() {
    for sql in [
        "SELECT ST_AsText(p_outline, 5::int8) FROM parcel",
        "SELECT ST_AsText(p_outline, 2.5) FROM parcel",
        "SELECT ST_AsEWKT(p_outline, p_key) FROM parcel",
        "SELECT ST_AsText(p_outline, 1, 2) FROM parcel",
        "SELECT ST_AsEWKT() FROM parcel",
        "SELECT ST_AsText(p_rank) FROM parcel",
    ] {
        assert_eq!(bad(sql).code, SqlCode::UndefinedFunction, "{sql}");
    }
}

#[test]
fn as_text_of_text_is_unsupported() {
    for sql in [
        "SELECT ST_AsText(p_label) FROM parcel",
        "SELECT ST_AsEWKT(p_label, 3) FROM parcel",
    ] {
        assert_eq!(bad(sql).code, SqlCode::Unsupported, "{sql}");
    }
}
/// No ST_MakeValid overload takes an integer operand or parameter string,
/// whatever the string holds: the pinned reference raises 42883 for each
/// (the `integer-*` errors of `crates/execution/tests/fixtures/makevalid`).
#[test]
fn make_valid_integer_operands_are_undefined_functions() {
    for sql in [
        "SELECT ST_MakeValid(p.p_rank, 'method=linework') FROM parcel p",
        "SELECT ST_MakeValid(1, 'method=structure keepcollapsed=false') FROM parcel p",
        "SELECT ST_MakeValid(1, '') FROM parcel p",
        "SELECT ST_MakeValid(p.p_rank, 'method=unknown') FROM parcel p",
        "SELECT ST_MakeValid(ST_GeomFromWKB(p.p_wkb), 1) FROM parcel p",
    ] {
        let diagnostic = invalid(sql);
        assert_eq!(diagnostic.code, SqlCode::UndefinedFunction, "{sql}");
        assert_eq!(diagnostic.offset, sql.find("ST_MakeValid"), "{sql}");
    }
}

/// An argument outside (geometry [, text]) is an undefined function before
/// any capability refusal, whatever the operand's declared axes: each
/// `signatures` entry of the MakeValid fixture records the pinned
/// reference's error for a declared Z, M or ZM polygon column.
#[test]
fn make_valid_invalid_signatures_precede_dimension_refusals() {
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../../../execution/tests/fixtures/makevalid/manifest.json"
    ))
    .unwrap();
    let cases = fixture["signatures"].as_array().unwrap();
    assert!(!cases.is_empty());
    for case in cases {
        let column = match case["axes"].as_str().unwrap() {
            "xyz" => "p_solid",
            "xym" => "p_measured",
            "xyzm" => "p_full",
            other => panic!("no parcel column declares {other}"),
        };
        let expected = match case["postgresql"]["sqlstate"].as_str().unwrap() {
            "42883" => SqlCode::UndefinedFunction,
            other => panic!("unmapped pinned reference SQLSTATE {other}"),
        };
        let sql = format!(
            "SELECT ST_MakeValid({column}, {}) FROM parcel",
            case["parameters"].as_str().unwrap()
        );
        let diagnostic = invalid(&sql);
        assert_eq!(diagnostic.code, expected, "{sql}");
        assert_eq!(diagnostic.offset, sql.find("ST_MakeValid"), "{sql}");
    }
}

/// Invalid ST_MakeValid options must bind so row demand decides errors, even
/// while valid forms remain unadmitted; NULL suppresses the error. Captured
/// classifications are in crates/execution/tests/fixtures/makevalid.
#[test]
fn make_valid_binds_one_canonical_operation() {
    let repair = ok("SELECT ST_MakeValid(ST_GeomFromWKB(p_wkb)) FROM parcel");
    let result = &repair.plan.graph().result.fields[0].value_type;
    assert!(result.nullable);
    assert!(matches!(
        &result.data,
        DataType::Geometry(geometry) if geometry.families == Family::all()
    ));
    let canonical = |sql: &str| {
        let compiled = ok(sql);
        let BoundExprKind::Call { arguments, .. } = &call(&compiled, Operation::MakeValid).kind
        else {
            unreachable!()
        };
        assert_eq!(arguments.len(), 2, "{sql}");
        compiled.plan.graph().expressions[arguments[1].0 as usize]
            .kind
            .clone()
    };
    let rejected = [
        "method=unknown",
        "keepcollapsed=maybe",
        "method=linework foo",
        "METHOD=bogus method=linework",
        "method=",
    ];
    let first = canonical(&format!(
        "SELECT ST_MakeValid(ST_GeomFromWKB(p_wkb), '{}') FROM parcel",
        rejected[0]
    ));
    for parameters in rejected {
        let sql = format!("SELECT ST_MakeValid(ST_GeomFromWKB(p_wkb), '{parameters}') FROM parcel");
        assert_eq!(canonical(&sql), first, "{parameters}");
    }
    for parameters in [
        "method=linework",
        "method=structure keepcollapsed=false",
        "",
        "foo=bar",
        "Method=Structure",
    ] {
        let sql = format!("SELECT ST_MakeValid(ST_GeomFromWKB(p_wkb), '{parameters}') FROM parcel");
        assert_eq!(bad(&sql).code, SqlCode::UnadmittedForm, "{parameters}");
    }
    let null = ok("SELECT ST_MakeValid(ST_GeomFromWKB(p_wkb), NULL) FROM parcel");
    assert!(null.plan.graph().result.fields[0].value_type.nullable);
    assert!(!null
        .plan
        .graph()
        .expressions
        .iter()
        .any(|expression| matches!(
            &expression.kind,
            BoundExprKind::Call {
                operation: Operation::MakeValid,
                ..
            }
        )));
    assert_eq!(
        bad("SELECT ST_MakeValid(p_solid) FROM parcel").code,
        SqlCode::UnadmittedForm
    );
    let compiled = ok(
        "SELECT ST_MakeValid(ST_GeomFromText('POLYGON((0 0,1 1,1 0,0 1,0 0))'), 'method=unknown')",
    );
    assert!(compiled.plan.graph().expressions.iter().any(|e| matches!(
        e.kind,
        BoundExprKind::Call {
            operation: Operation::MakeValid,
            ..
        }
    )));
    assert_eq!(
        SqlCode::InvalidMakeValidParameters.sqlstate(),
        Some("XX000")
    );
}

#[test]
fn unary_union_binds_areal_results_and_strict_nulls() {
    let sql = "SELECT ST_UnaryUnion(p.p_outline), ST_Area(ST_UnaryUnion(p.p_outline)), ST_UnaryUnion(NULL::geometry) FROM parcel p";
    let types = result_types(sql);
    assert_eq!(
        types[0],
        ValueType::geometry([Family::Polygon, Family::MultiPolygon], true)
    );
    assert_eq!(types[1], ValueType::float64(true));
    assert!(types[2].nullable);
}

#[test]
fn boundary_may_be_empty_for_nonempty_input() {
    let mut point = ValueType::geometry([Family::Point], false);
    let DataType::Geometry(geometry) = &mut point.data else {
        unreachable!()
    };
    geometry.may_be_empty = false;
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([source(
            "nonempty_points",
            vec![SqlColumnSchema::new("g", point)],
        )])
        .unwrap();
    let CompileOutcome::Compiled(compiled) = compile(
        "SELECT ST_Boundary(g) FROM nonempty_points",
        &catalog,
        &SqlLimits::default(),
    ) else {
        panic!("Boundary must bind for a nonempty Point")
    };
    let boundary = call(&compiled, Operation::Boundary);
    let DataType::Geometry(output) = &boundary.value_type.data else {
        panic!("Boundary must return Geometry")
    };
    assert!(output.may_be_empty);
    assert!(!boundary.value_type.nullable);
}

#[test]
fn boundary_preserves_geometry_labels_axes_and_strict_nullability() {
    for column in ["p_outline", "p_solid", "p_measured", "p_full"] {
        let sql = format!("SELECT ST_Boundary({column}) FROM parcel");
        let compiled = ok(&sql);
        let boundary = call(&compiled, Operation::Boundary);
        let DataType::Geometry(output) = &boundary.value_type.data else {
            panic!()
        };
        let input = result_types(&format!("SELECT {column} FROM parcel"));
        let DataType::Geometry(input) = &input[0].data else {
            panic!()
        };
        assert_eq!(output.axes, input.axes);
        assert_eq!(output.properties, input.properties);
        assert!(output.may_be_empty);
        assert!(boundary.value_type.nullable);
        assert!(output.families.contains(&Family::LineString));
        assert!(output.families.contains(&Family::GeometryCollection));
        reference::emit_compiled(&compiled, &catalog(), 1 << 20).unwrap();
    }
    assert_eq!(
        bad("SELECT ST_Boundary(1)").code,
        SqlCode::UndefinedFunction
    );
    assert_eq!(
        bad("SELECT ST_Boundary(NULL::geometry, 1)").code,
        SqlCode::UndefinedFunction
    );
}
