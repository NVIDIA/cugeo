// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::common;
use cugeo_geometry_plan::{catalog::Operation, *};
use cugeo_geometry_sql::*;
fn compiled(sql: &str, catalog: &SqlCatalog) -> CompiledSql {
    match compile(sql, catalog, &SqlLimits::default()) {
        CompileOutcome::Compiled(v) => v,
        other => panic!("{sql}: {other:?}"),
    }
}
fn rejected(sql: &str, catalog: &SqlCatalog) -> SqlDiagnostic {
    match compile(sql, catalog, &SqlLimits::default()) {
        CompileOutcome::Invalid(d) | CompileOutcome::NeedsBindings(d) => d,
        other => panic!("accepted {sql}: {other:?}"),
    }
}
fn typed_catalog() -> SqlCatalog {
    let mut c = common::catalog();
    for (table, family) in c.tables.iter_mut().zip([Family::Point, Family::Polygon]) {
        let typmod = GeometryTypmod {
            family: Some(family),
            axes: Axes::XYZ,
            srid: 4326,
        };
        table.declaration.fields[4].value_type = typmod.value_type(true);
        table.geometry_typmods.insert(FieldId(4), typmod);
    }
    c
}

#[test]
fn overlay_invalid_operand_types_precede_axis_refusals() {
    for axes in [
        vec![Axes::XY],
        vec![Axes::XYZ],
        vec![Axes::XY, Axes::XYZ],
        vec![Axes::XYM],
        vec![Axes::XYZM],
    ] {
        let mut catalog = common::catalog();
        let DataType::Geometry(geometry) =
            &mut catalog.tables[0].declaration.fields[4].value_type.data
        else {
            unreachable!()
        };
        geometry.axes = axes.iter().copied().collect();
        for operation in ["ST_Difference", "ST_Union", "ST_SymDifference"] {
            for arguments in ["p.geom,p.id", "p.id,p.geom"] {
                let sql = format!("SELECT {operation}({arguments}) FROM points p");
                let expected = if operation == "ST_Union" && arguments == "p.geom,p.id" {
                    SqlCode::UnadmittedFunction
                } else {
                    SqlCode::UndefinedFunction
                };
                assert_eq!(rejected(&sql, &catalog).code, expected, "{axes:?} {sql}");
            }
        }
    }
}

#[test]
fn overlay_non_xy_geometry_pairs_are_capability_refusals() {
    for axes in [Axes::XYZ, Axes::XYM, Axes::XYZM] {
        let mut catalog = common::catalog();
        let DataType::Geometry(geometry) =
            &mut catalog.tables[0].declaration.fields[4].value_type.data
        else {
            unreachable!()
        };
        geometry.axes = [axes].into();
        for operation in ["ST_Difference", "ST_Union", "ST_SymDifference"] {
            let sql = format!("SELECT {operation}(p.geom,p.geom) FROM points p");
            assert_eq!(
                rejected(&sql, &catalog).code,
                SqlCode::Unsupported,
                "{axes:?} {sql}"
            );
        }
    }
}

#[test]
fn geometry_wkb_constructor_preserves_the_operand_type_and_domain() {
    let catalog = typed_catalog();
    for operand in [
        "p.geom",
        "ST_GeomFromWKB(p.geom)",
        "CASE WHEN p.flag THEN p.geom ELSE p.geom END",
    ] {
        let direct = compiled(&format!("SELECT {operand} AS g FROM points p"), &catalog);
        let wrapped = compiled(
            &format!("SELECT public.ST_GeomFromWKB({operand}) AS g FROM points p"),
            &catalog,
        );
        assert!(direct.plan.semantically_equivalent(&wrapped.plan));
    }
}
#[test]
fn predicates_have_distinct_directional_meanings_and_domains() {
    let catalog = typed_catalog();
    let mut plans = vec![];
    // ST_Within binds as the converse ST_Contains.
    for (name, op) in [
        ("st_contains", Operation::Contains),
        ("st_within", Operation::Contains),
        ("st_covers", Operation::Covers),
        ("st_coveredby", Operation::CoveredBy),
    ] {
        let v = compiled(
            &format!("SELECT {name}(p.geom,z.geom) FROM points p,zones z"),
            &catalog,
        );
        assert!(v
            .plan
            .graph()
            .expressions
            .iter()
            .any(|e| matches!(e.kind,BoundExprKind::Call {operation,..} if operation == op)));
        assert!(!v
            .plan
            .requirements()
            .iter()
            .any(|r| matches!(r.kind, RequirementKind::CompatibleCrs)));
        assert!(v.plan.graph().result.fields[0].value_type.nullable);
        let reverse = compiled(
            &format!("SELECT {name}(z.geom,p.geom) FROM points p,zones z"),
            &catalog,
        );
        assert!(!v.plan.semantically_equivalent(&reverse.plan));
        plans.push(v.plan);
    }
    for (index, a) in plans.iter().enumerate() {
        for b in &plans[index + 1..] {
            assert!(!a.semantically_equivalent(b));
        }
    }
    let converse = compiled(
        "SELECT st_contains(z.geom,p.geom) FROM points p,zones z",
        &catalog,
    );
    assert!(plans[1].semantically_equivalent(&converse.plan));
}
#[test]
fn dwithin_guards_all_operands_but_checks_only_geometry_crs() {
    let mut catalog = typed_catalog();
    let typmod = GeometryTypmod {
        family: Some(Family::Polygon),
        axes: Axes::XYZ,
        srid: 3857,
    };
    catalog.tables[1].declaration.fields[4].value_type = typmod.value_type(true);
    catalog.tables[1]
        .geometry_typmods
        .insert(FieldId(4), typmod);
    let v = compiled(
        "SELECT st_dwithin(p.geom,z.geom,$1) FROM points p,zones z",
        &catalog,
    );
    assert_eq!(v.declarations.parameters["1"], ValueType::float64(true));
    let e = v
        .plan
        .graph()
        .expressions
        .iter()
        .find(|e| {
            matches!(
                e.kind,
                BoundExprKind::Call {
                    operation: Operation::DWithin,
                    ..
                }
            )
        })
        .unwrap();
    let BoundExprKind::Call { arguments, .. } = &e.kind else {
        unreachable!()
    };
    assert_eq!(arguments.len(), 3);
    assert!(v
        .plan
        .requirements()
        .iter()
        .any(|r| matches!(r.kind, RequirementKind::CompatibleCrs)));
    for r in v.plan.requirements() {
        assert_eq!(
            r.guard,
            Guard::OperandsNonNull {
                operands: arguments.clone()
            }
        );
        assert_eq!(r.error_phase, ErrorPhase::OperationBody);
        assert!(matches!(r.domain, EvaluationDomain::Rows { .. }));
    }
    let null = compiled(
        "SELECT st_dwithin(p.geom,z.geom,NULL) FROM points p,zones z",
        &catalog,
    );
    assert!(null.plan.graph().result.fields[0].value_type.nullable);
}

#[test]
fn geom_from_wkb_retains_direct_binary_source_decode() {
    let mut catalog = typed_catalog();
    for table in &mut catalog.tables {
        table.declaration.fields[4].value_type = ValueType::binary(true);
        table.source_types.insert(
            FieldId(4),
            cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "bytea"),
        );
        table.declaration.active_geometry = None;
        table.geometry_typmods.clear();
    }
    let plan = compiled(
        "SELECT ST_DWithin(ST_GeomFromWKB(p.geom), ST_GeomFromWKB(z.geom), 0.0045) FROM points p, zones z",
        &catalog,
    );
    let calls = plan
        .plan
        .graph()
        .expressions
        .iter()
        .filter_map(|expression| match expression.kind {
            BoundExprKind::Call { operation, .. } => Some(operation),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(
        calls,
        vec![
            Operation::GeomFromWkb,
            Operation::GeomFromWkb,
            Operation::DWithin
        ]
    );
    let plan_requirements = cugeo_geometry_plan::derive_input_requirements(
        &plan.plan,
        &plan.declarations,
        &cugeo_geometry_plan::SemanticEnvironment::default(),
    )
    .unwrap();
    assert!(plan_requirements
        .iter()
        .all(|projection| projection.wkb_decodes.len() == 1));
    assert!(plan.plan.graph().expressions.iter().all(|expression| {
        !matches!(
            expression.kind,
            BoundExprKind::Call {
                operation: Operation::GeomFromWkb,
                ..
            }
        ) || expression.value_type
            == ValueType {
                data: DataType::Geometry(
                    GeometryType::planar(Family::all()).with_crs(PropertyState::Unknown),
                ),
                nullable: true,
            }
    }));

    for sql in [
        "SELECT ST_GeomFromWKB(p.geom, p.geom) FROM points p",
        "SELECT ST_GeomFromWKB(p.id) FROM points p",
    ] {
        rejected(sql, &catalog);
    }

    let nested = compiled(
        "SELECT ST_GeomFromWKB(ST_GeomFromWKB(p.geom)) FROM points p",
        &catalog,
    );
    let nested_requirements = cugeo_geometry_plan::derive_input_requirements(
        &nested.plan,
        &nested.declarations,
        &catalog.semantics,
    )
    .unwrap();
    assert!(nested_requirements.iter().all(|p| p.wkb_decodes.len() == 1));
    let typed = compiled(
        "SELECT ST_GeomFromWKB(p.geom) FROM points p",
        &typed_catalog(),
    );
    let typed_requirements = cugeo_geometry_plan::derive_input_requirements(
        &typed.plan,
        &typed.declarations,
        &typed_catalog().semantics,
    )
    .unwrap();
    assert!(typed_requirements.iter().all(|p| p.wkb_decodes.is_empty()));
}
#[test]
fn distance_coercions_and_ieee_literals_are_explicit() {
    let c = common::catalog();
    rejected(&format!("SELECT 0.{}::float8", "0".repeat(17000)), &c);
    for sql in [
        "SELECT st_dwithin(geom,geom,id) FROM points",
        "SELECT st_dwithin(geom,geom,n) FROM points",
    ] {
        let v = compiled(sql, &c);
        assert!(v.plan.graph().expressions.iter().any(|e| matches!(
            e.kind,
            BoundExprKind::Call {
                operation: Operation::ToFloat64,
                ..
            }
        )));
    }
    // A constant int8 radius converts like PostgreSQL's i8tod (nearest,
    // ties to even) and plans as that Float64 literal.
    let v = compiled(
        "SELECT st_dwithin(geom,geom,9223372036854775807) FROM points",
        &c,
    );
    assert!(v.plan.graph().expressions.iter().any(|e| matches!(
        e.kind,
        BoundExprKind::Literal { value: Literal::Float64(bits) }
            if bits == 9_223_372_036_854_775_808.0_f64.to_bits()
    )));
    assert!(!v.plan.graph().expressions.iter().any(|e| matches!(
        e.kind,
        BoundExprKind::Call {
            operation: Operation::ToFloat64,
            ..
        }
    )));
    for (text, bits) in [
        ("'-0'", (-0.0_f64).to_bits()),
        ("(-0.0)", 0.0_f64.to_bits()),
        ("-0.0", (-0.0_f64).to_bits()),
        ("'Infinity'", f64::INFINITY.to_bits()),
        ("0.1", 0.1_f64.to_bits()),
    ] {
        let v = compiled(&format!("SELECT {text}::float8"), &c);
        assert!(v.plan.graph().expressions.iter().any(
            |e| matches!(e.kind,BoundExprKind::Literal {value:Literal::Float64(b)} if b==bits)
        ));
        assert_eq!(
            v.plan.graph().result.fields[0].value_type,
            ValueType::float64(false)
        );
    }
    compiled("SELECT st_dwithin(geom,geom,1,true) FROM points", &c);
    for sql in [
        "SELECT 1e400::float8",
        "SELECT 0e2000::float8",
        "SELECT 1e-400::float8",
        "SELECT '1e-400'::float8",
        "SELECT st_dwithin(geom,geom,true) FROM points",
        "SELECT 1.5::int8",
        "SELECT geom::geometry(Point,4326) FROM points",
    ] {
        rejected(sql, &c);
    }
}

#[test]
fn int64_casts_lower_only_lossless_widening_and_preserve_identity() {
    let catalog = common::catalog();
    let widened = compiled(
        "SELECT n::pg_catalog.int8 AS widened, id::pg_catalog.int8 AS identity FROM points",
        &catalog,
    );
    let expressions = &widened.plan.graph().expressions;
    let casts = expressions
        .iter()
        .filter_map(|expression| match &expression.kind {
            BoundExprKind::Call {
                operation: Operation::ToInt64,
                arguments,
                ..
            } => Some((expression, arguments)),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(
        casts.len(),
        1,
        "Int64 identity casts must not invent a call"
    );
    assert_eq!(casts[0].0.value_type, ValueType::int64(true));
    assert_eq!(casts[0].1.len(), 1);
    assert_eq!(
        widened.plan.graph().expressions[casts[0].1[0].0 as usize].value_type,
        ValueType::int32(true)
    );
    assert_eq!(
        widened
            .plan
            .graph()
            .result
            .fields
            .iter()
            .map(|field| (&*field.name, field.value_type.clone()))
            .collect::<Vec<_>>(),
        vec![
            ("widened", ValueType::int64(true)),
            ("identity", ValueType::int64(true)),
        ]
    );

    let extrema = compiled(
        "SELECT '-2147483648'::pg_catalog.int4::pg_catalog.int8 AS lo, \
                '2147483647'::pg_catalog.int4::pg_catalog.int8 AS hi, \
                NULL::pg_catalog.int4::pg_catalog.int8 AS missing",
        &catalog,
    );
    assert_eq!(
        extrema
            .plan
            .graph()
            .result
            .fields
            .iter()
            .map(|field| field.value_type.clone())
            .collect::<Vec<_>>(),
        vec![
            ValueType::int64(false),
            ValueType::int64(false),
            ValueType::int64(true),
        ]
    );
    assert_eq!(
        extrema
            .plan
            .graph()
            .expressions
            .iter()
            .filter(|expression| matches!(
                expression.kind,
                BoundExprKind::Call {
                    operation: Operation::ToInt64,
                    ..
                }
            ))
            .count(),
        3
    );

    // PostgreSQL has no boolean to bigint cast (42846).
    assert_eq!(
        rejected("SELECT flag::pg_catalog.int8 FROM points", &catalog).code,
        SqlCode::TypeMismatch
    );
    for sql in [
        "SELECT label::pg_catalog.int8 FROM points",
        "SELECT 1.5::pg_catalog.int8",
        "SELECT id::pg_catalog.int4 FROM points",
    ] {
        assert_eq!(rejected(sql, &catalog).code, SqlCode::Unsupported, "{sql}");
    }
}
#[test]
fn geometry_modifier_lineage_and_identity_cast_are_sql_only() {
    let c = typed_catalog();
    let v = compiled("SELECT p.geom,p.geom::geometry,z.geom,z.geom::geometry FROM points p LEFT JOIN zones z ON st_covers(z.geom,p.geom)",&c);
    assert_eq!(
        v.result_typmods().collect::<Vec<_>>(),
        &[1107462, -1, 1107470, -1]
    );
    let raw = compiled("SELECT geom FROM points", &c);
    let cast = compiled("SELECT geom::geometry AS geom FROM points", &c);
    assert!(raw.plan.semantically_equivalent(&cast.plan));
    assert_ne!(raw.result_columns(), cast.result_columns());
    assert!(v.metadata_is_current(&c));
    let mut swapped = v.clone();
    swapped.plan = raw.plan;
    assert!(!swapped.metadata_is_current(&c));
    let mut stale = c.clone();
    stale.tables[0].name = "renamed".into();
    assert!(!v.metadata_is_current(&stale));
    #[cfg(feature = "reference")]
    {
        assert!(reference::emit_compiled(&v, &c, 1024 * 1024).is_ok());
        assert!(reference::emit_compiled(&swapped, &c, 1024 * 1024).is_err());
        assert!(reference::emit_compiled(&v, &stale, 1024 * 1024).is_err());
    }
}
#[test]
fn typmods_reject_partial_conflicting_or_non_geometry_declarations() {
    let c = typed_catalog();
    for mutation in 0..7 {
        let mut bad = c.clone();
        let table = &mut bad.tables[0];
        match mutation {
            0 => table.geometry_typmods.get_mut(&FieldId(4)).unwrap().srid = 3857,
            1 => table.geometry_typmods.get_mut(&FieldId(4)).unwrap().axes = Axes::XY,
            2 => {
                table.geometry_typmods.get_mut(&FieldId(4)).unwrap().family = Some(Family::Polygon)
            }
            3 => table.geometry_typmods.get_mut(&FieldId(4)).unwrap().srid = 999999,
            4 => {
                let typmod = table.geometry_typmods.remove(&FieldId(4)).unwrap();
                table.geometry_typmods.insert(FieldId(2), typmod);
            }
            5 => table.geometry_typmods.get_mut(&FieldId(4)).unwrap().srid = 0,
            _ => table.geometry_typmods.get_mut(&FieldId(4)).unwrap().family = None,
        }
        assert_eq!(
            rejected("SELECT geom FROM points", &bad).code,
            SqlCode::Namespace
        );
    }
    let zero = GeometryTypmod {
        family: Some(Family::Point),
        axes: Axes::XY,
        srid: 0,
    };
    let DataType::Geometry(g) = zero.value_type(true).data else {
        unreachable!()
    };
    assert_eq!(g.properties[0].value, PropertyState::Unknown);
}
#[test]
fn distance_overload_requires_a_geometry_declaration_and_respects_shadows() {
    let mut c = common::catalog();
    for q in [
        "SELECT st_dwithin(NULL,NULL,1)",
        "SELECT st_covers(NULL,NULL)",
        "SELECT st_contains(n,id) FROM points",
    ] {
        rejected(q, &c);
    }
    c.symbols.push(SqlSymbol {
        schema: "sql_v1".into(),
        name: "st_dwithin".into(),
        operator: false,
        meaning: SqlMeaning::Unsupported,
    });
    assert_eq!(
        rejected("SELECT st_dwithin(geom,geom,1) FROM points", &c).code,
        SqlCode::Namespace
    );
    compiled("SELECT public.st_dwithin(geom,geom,1) FROM points", &c);
}

#[test]
fn nested_calls_preserve_uncontracted_overload_refusals() {
    let mut catalog = common::catalog();
    catalog.symbols.push(SqlSymbol {
        schema: "public".into(),
        name: "st_buffer".into(),
        operator: false,
        meaning: SqlMeaning::Unsupported,
    });
    let sql = "SELECT ST_Area(ST_Buffer(geom, true)) FROM points";
    let diagnostic = rejected(sql, &catalog);
    assert_eq!(diagnostic.code, SqlCode::Namespace);
    assert_eq!(
        diagnostic.subject,
        SqlSubject::Symbol(vec!["st_buffer".into()])
    );
}
#[test]
fn new_vocabulary_respects_input_resource_budgets() {
    let c = typed_catalog();
    let mut limits = SqlLimits::default();
    limits.compiler.nodes = 12;
    assert!(
        matches!(compile("SELECT st_dwithin(geom,geom,1) FROM points",&c,&limits),CompileOutcome::Invalid(d) if d.code==SqlCode::LimitExceeded)
    );
    let wide = format!(
        "SELECT {} FROM points",
        (0..150)
            .map(|_| "st_dwithin(geom,geom,0.1)")
            .collect::<Vec<_>>()
            .join(",")
    );
    limits = SqlLimits::default();
    limits.ast_nodes = 100;
    assert!(
        matches!(compile(&wide,&c,&limits),CompileOutcome::Invalid(d) if d.code==SqlCode::LimitExceeded)
    );
}

/// The DWithin radius occurrence exactly as the plan carries it. Normalize
/// folds constant numeric casts, so a cast radius is the Float64 literal
/// PostgreSQL computes (and a NULL cast a typed NULL).
#[derive(Debug, PartialEq)]
enum Radius {
    Literal(Literal),
    Parameter(String),
}

fn dwithin_radius(plan: &CanonicalPlan) -> Radius {
    let g = plan.graph();
    let radius = g
        .expressions
        .iter()
        .find_map(|e| match &e.kind {
            BoundExprKind::Call {
                operation: Operation::DWithin,
                arguments,
                ..
            } => Some(arguments[2]),
            _ => None,
        })
        .expect("DWithin call");
    let occurrence = &g.expressions[radius.0 as usize];
    assert_eq!(occurrence.value_type.data, DataType::Float64, "radius type");
    match &occurrence.kind {
        BoundExprKind::Literal { value } => Radius::Literal(value.clone()),
        BoundExprKind::Parameter { name } => Radius::Parameter(name.clone()),
        other => panic!("radius is not a literal or parameter: {other:?}"),
    }
}

#[test]
fn dwithin_join_radius_keeps_exact_ieee_bits_and_null_in_both_operand_orders() {
    let c = common::catalog();
    let float = |value: f64| Radius::Literal(Literal::Float64(value.to_bits()));
    for (radius, expected) in [
        ("'-0'::float8", float(-0.0)),
        ("'NaN'::float8", float(f64::NAN)),
        ("'Infinity'::float8", float(f64::INFINITY)),
        ("'-Infinity'::float8", float(f64::NEG_INFINITY)),
        ("0.0045", float(0.0045)),
        ("NULL::float8", Radius::Literal(Literal::Null)),
        ("NULL", Radius::Literal(Literal::Null)),
        ("0::float8", float(0.0)),
        ("1::float8", float(1.0)),
        ("(-1)::float8", float(-1.0)),
        ("(-1)", float(-1.0)),
        ("1::bigint::float8", float(1.0)),
        // 2^53 + 1 ties between 2^53 and 2^53 + 2; i8tod rounds to even.
        (
            "9007199254740993::bigint::float8",
            float(9007199254740992.0),
        ),
        ("9007199254740993", float(9007199254740992.0)),
        ("NULL::integer::float8", Radius::Literal(Literal::Null)),
    ] {
        for operands in ["p.geom,z.geom", "z.geom,p.geom"] {
            let sql = format!(
                "SELECT z.id,count(*) FROM points p JOIN zones z \
                 ON ST_DWithin({operands},{radius}) GROUP BY z.id"
            );
            assert_eq!(dwithin_radius(&compiled(&sql, &c).plan), expected, "{sql}");
        }
    }
}

#[test]
fn dwithin_join_radius_may_be_a_declared_nullable_float8_parameter() {
    let mut c = common::catalog();
    c.parameter_types.insert(
        1,
        cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "float8"),
    );
    c.parameters.insert(
        1,
        ValueType {
            data: DataType::Float64,
            nullable: true,
        },
    );
    let v = compiled(
        "SELECT z.id,count(*) FROM points p JOIN zones z \
         ON ST_DWithin(p.geom,z.geom,$1) GROUP BY z.id",
        &c,
    );
    assert!(matches!(dwithin_radius(&v.plan), Radius::Parameter(_)));
}

fn case_result(sql: &str, catalog: &SqlCatalog) -> ValueType {
    compiled(sql, catalog).plan.graph().result.fields[0]
        .value_type
        .clone()
}

/// PostgreSQL types a CASE or COALESCE over geometry values as geometry,
/// whatever the typmods of the arms; a NULL arm selects no value.
#[test]
fn geometry_case_covers_the_families_of_its_arms() {
    let catalog = typed_catalog();
    let geometry = |value_type: &ValueType| match &value_type.data {
        DataType::Geometry(geometry) => geometry.clone(),
        other => panic!("not geometry: {other:?}"),
    };
    for (sql, families) in [
        (
            "SELECT CASE WHEN p.flag THEN p.geom ELSE z.geom END FROM points p, zones z",
            vec![Family::Point, Family::Polygon],
        ),
        (
            "SELECT COALESCE(p.geom, z.geom) FROM points p, zones z",
            vec![Family::Point, Family::Polygon],
        ),
        (
            "SELECT CASE WHEN p.flag THEN p.geom WHEN p.n > 1 THEN z.geom END FROM points p, zones z",
            vec![Family::Point, Family::Polygon],
        ),
        (
            "SELECT CASE WHEN p.flag THEN p.geom ELSE NULL::geometry END FROM points p",
            vec![Family::Point],
        ),
        (
            "SELECT CASE WHEN p.flag THEN p.geom END FROM points p",
            vec![Family::Point],
        ),
        (
            "SELECT CASE WHEN p.flag THEN NULL ELSE p.geom END FROM points p",
            vec![Family::Point],
        ),
    ] {
        let value_type = case_result(sql, &catalog);
        assert_eq!(
            geometry(&value_type).families,
            families.into_iter().collect(),
            "{sql}"
        );
        assert!(value_type.nullable, "{sql}");
    }
    let value_type = case_result(
        "SELECT CASE WHEN p.flag THEN NULL::geometry ELSE NULL END FROM points p",
        &catalog,
    );
    assert!(value_type.nullable && matches!(value_type.data, DataType::Geometry(_)));
}

/// A canonical geometry type holds one CRS, so arms of different SRIDs are
/// unsupported, not invalid; geometry beside another type is invalid. The
/// PostgreSQL verdicts for these shapes are recorded in the
/// `geometry-functions` fixture and compared in cugeo-geometry-cases
/// `case_reference_verdicts`.
#[test]
fn geometry_case_refusals_separate_unsupported_from_invalid() {
    let mut catalog = typed_catalog();
    let typmod = GeometryTypmod {
        family: Some(Family::Polygon),
        axes: Axes::XYZ,
        srid: 3857,
    };
    catalog.tables[1].declaration.fields[4].value_type = typmod.value_type(true);
    catalog.tables[1]
        .geometry_typmods
        .insert(FieldId(4), typmod);
    for sql in [
        "SELECT CASE WHEN p.flag THEN p.geom ELSE z.geom END FROM points p, zones z",
        "SELECT COALESCE(p.geom, z.geom) FROM points p, zones z",
    ] {
        assert_eq!(rejected(sql, &catalog).code, SqlCode::Unsupported, "{sql}");
    }
    for sql in [
        "SELECT CASE WHEN p.flag THEN p.geom ELSE p.n END FROM points p",
        "SELECT CASE WHEN p.flag THEN p.n ELSE p.geom END FROM points p",
        "SELECT CASE WHEN p.flag THEN p.geom ELSE p.label END FROM points p",
        "SELECT CASE WHEN p.flag THEN p.geom ELSE 1.5 END FROM points p",
    ] {
        assert_eq!(rejected(sql, &catalog).code, SqlCode::TypeMismatch, "{sql}");
    }
}
