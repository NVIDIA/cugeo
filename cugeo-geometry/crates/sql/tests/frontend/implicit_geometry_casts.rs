// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Implicit bytea-to-geometry casts use captured reference-catalog probes
//! (tests/fixtures/reference-catalog).
use cugeo_geometry_plan::*;
use cugeo_geometry_sql::*;

/// `probes(id, b, g)`: `b` is a nullable bytea column, `g` a nullable XY
/// geometry column with SRID 0.
fn catalog() -> SqlCatalog {
    with_probes(SqlCatalog::default(), "public")
}

fn with_probes(mut catalog: SqlCatalog, postgis: &str) -> SqlCatalog {
    let typmod = GeometryTypmod {
        family: None,
        axes: Axes::XY,
        srid: 0,
    };
    let columns = vec![
        SqlColumnSchema::new("id", ValueType::int64(false)),
        SqlColumnSchema::new("b", ValueType::binary(true)),
        SqlColumnSchema::new("g", typmod.value_type(true)).with_geometry_typmod(typmod),
    ];
    let source_types = SqlSourceProfile {
        text: SqlTypeKey::new("pg_catalog", "text"),
        geometry: SqlTypeKey::new(postgis, "geometry"),
    }
    .columns(&columns);
    catalog
        .register_relations([SqlRelationSchema::new(
            "public",
            "probes",
            "probes",
            "probes:rows",
            columns,
            source_types,
        )])
        .unwrap();
    catalog
}

fn outcome(sql: &str, catalog: &SqlCatalog) -> Result<CompiledSql, SqlDiagnostic> {
    match compile(sql, catalog, &SqlLimits::default()) {
        CompileOutcome::Compiled(compiled) => Ok(compiled),
        CompileOutcome::Invalid(d) | CompileOutcome::NeedsBindings(d) => Err(d),
    }
}

fn code(sql: &str, catalog: &SqlCatalog) -> Result<(), SqlCode> {
    outcome(sql, catalog).map(|_| ()).map_err(|d| d.code)
}

/// The number of WKB decodes in the compiled plan.
fn decodes_of_b(compiled: &CompiledSql) -> usize {
    compiled
        .plan
        .graph()
        .expressions
        .iter()
        .filter(|expression| {
            matches!(
                expression.kind,
                BoundExprKind::Call {
                    operation: catalog::Operation::GeomFromWkb,
                    ..
                }
            )
        })
        .count()
}

struct Probe {
    call: String,
    sqlstate: Option<String>,
    casts: bool,
}

/// Whether the probe passes the bytea column `b` as an argument or operand.
fn passes_bytea(call: &str) -> bool {
    call.contains("(b,")
        || call.contains("(b)")
        || call.contains(", b,")
        || call.contains(", b)")
        || call.starts_with("b OPERATOR")
        || call.ends_with(") b")
}

/// The reference probes that pass the bytea column `b`, in the plain call
/// form.
fn probes() -> Vec<Probe> {
    crate::reference_probes::reference_probes()
        .into_iter()
        .filter(|probe| {
            probe.get("form").is_none() && passes_bytea(probe["call"].as_str().unwrap())
        })
        .map(|probe| Probe {
            call: probe["call"].as_str().unwrap().to_owned(),
            sqlstate: probe["sqlstate"].as_str().map(str::to_owned),
            casts: probe["calls"]
                .as_array()
                .is_some_and(|calls| calls.iter().any(|call| call == "geometry(bytea)")),
        })
        .collect()
}

/// Whether the default catalog admits the probe's function or operator,
/// and represents every typed NULL argument it passes.
fn admitted(call: &str, catalog: &SqlCatalog) -> bool {
    let symbol = |name: &str, operator: bool| {
        catalog.symbols.iter().any(|symbol| {
            symbol.name == name
                && symbol.operator == operator
                && symbol.meaning != SqlMeaning::Unsupported
        })
    };
    let known = match call.split_once(" OPERATOR(") {
        Some((_, rest)) => {
            let operator = rest.split_once(')').unwrap().0;
            symbol(operator.rsplit_once('.').unwrap().1, true)
        }
        None => symbol(call.split_once('(').unwrap().0, false),
    };
    known
        && call.split("NULL::").skip(1).all(|rest| {
            let ty = rest.split([',', ')']).next().unwrap();
            code(&format!("SELECT NULL::{ty}"), catalog).is_ok()
        })
}

fn geometry_routines() -> std::collections::BTreeSet<String> {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/reference-catalog/catalog.json"
    );
    let catalog: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).expect("catalog fixture")).unwrap();
    let postgis = catalog["postgis_schema"].as_str().unwrap();
    let geometry = serde_json::json!("geometry");
    let functions = catalog["functions"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|entry| entry[0] == postgis && entry[5].as_array().unwrap().contains(&geometry));
    let operators = catalog["operators"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|entry| entry[0] == postgis && (entry[2] == geometry || entry[3] == geometry));
    functions
        .chain(operators)
        .map(|entry| entry[1].as_str().unwrap().to_owned())
        .collect()
}

#[test]
fn bytea_arguments_resolve_as_the_reference_resolves_them() {
    let catalog = catalog();
    let geometry_routines = geometry_routines();
    let (mut cast, mut rejected) = (0, 0);
    for probe in probes() {
        if !admitted(&probe.call, &catalog) {
            continue;
        }
        let sql = format!("SELECT {} FROM probes", probe.call);
        let routine = match probe.call.split_once(" OPERATOR(") {
            Some((_, rest)) => rest.split_once(')').unwrap().0.rsplit_once('.').unwrap().1,
            None => probe.call.split_once('(').unwrap().0,
        };
        match probe.sqlstate.as_deref() {
            Some(state @ ("42725" | "42883")) if geometry_routines.contains(routine) => {
                let diagnostic = outcome(&sql, &catalog).expect_err(&sql);
                assert_eq!(diagnostic.code.sqlstate(), Some(state), "{sql}");
                rejected += 1;
            }
            // A call the reference resolves without the cast keeps its bytea
            // argument (`array_agg(b)`).
            Some(_) => {}
            None if !probe.casts => {}
            None => {
                let explicit = sql
                    .replace("(b", "(b::geometry")
                    .replace("b,", "b::geometry,");
                let explicit = explicit
                    .replace(", b)", ", b::geometry)")
                    .replace("b OPERATOR", "b::geometry OPERATOR")
                    .replace(") b FROM", ") b::geometry FROM");
                assert_ne!(explicit, sql);
                let over_geometry = sql.replace("(b", "(g").replace(", b", ", g");
                let over_geometry = over_geometry
                    .replace("b OPERATOR", "g OPERATOR")
                    .replace(") b FROM", ") g FROM");
                // The explicit form can be a call the reference rejects
                // (`st_coveredby(NULL::text, b::geometry)` is ambiguous), so
                // the two compare by whether they bind.
                let implicit = code(&sql, &catalog);
                assert_eq!(implicit.is_ok(), code(&explicit, &catalog).is_ok(), "{sql}");
                if code(&over_geometry, &catalog).is_ok() {
                    assert_eq!(implicit, Ok(()), "{sql}");
                }
                cast += 1;
            }
        }
    }
    assert!(cast > 0 && rejected > 0, "cast {cast}, rejected {rejected}");
}

/// The cast binds bytea source and scalar-subquery values in spatial calls;
/// execution admission is left to Select.
#[test]
fn bytea_columns_bind_through_the_cast_in_every_clause() {
    let catalog = catalog();
    for sql in [
        "SELECT ST_GeometryType(b), ST_X(b), ST_Y(b) FROM probes",
        "SELECT id FROM probes WHERE ST_Intersects(b, g)",
        "SELECT l.id, r.id FROM probes l JOIN probes r ON ST_Intersects(l.b, r.g)",
        "SELECT l.id, r.id FROM probes l JOIN probes r ON ST_DWithin(l.b, r.g, 1.0)",
        "SELECT ST_DWithin(b, g, 1.0), b <-> g FROM probes",
        "SELECT ST_Contains(b, g), ST_Within(g, b), ST_Touches(b, g) FROM probes",
        "SELECT ST_Area(b::geometry), ST_Buffer(b::geometry, 1.0) FROM probes",
        "SELECT ST_Collect(b) FROM probes",
        "SELECT ST_X((SELECT b FROM probes LIMIT 1)) FROM probes",
        "SELECT ST_GeomFromWKB((SELECT b FROM probes LIMIT 1)) FROM probes",
        "SELECT (SELECT b FROM probes LIMIT 1)::geometry FROM probes",
    ] {
        let compiled = outcome(sql, &catalog).unwrap_or_else(|d| panic!("{sql}: {d:?}"));
        assert_ne!(decodes_of_b(&compiled), 0, "{sql}");
    }
}

/// The refusal class `crates/execution/contracts/refusal-classes.toml`
/// gives `code`.
fn refusal_class(code: SqlCode) -> Option<String> {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../execution/contracts/refusal-classes.toml"
    );
    let table = std::fs::read_to_string(path).expect("refusal class table");
    let section = format!("[sql_code.{code:?}]");
    let mut lines = table.lines().skip_while(|line| line.trim() != section);
    assert!(lines.next().is_some(), "{section} is not in the table");
    lines
        .take_while(|line| !line.starts_with('['))
        .find_map(|line| line.strip_prefix("refusal = "))
        .map(|class| class.trim_matches('"').to_owned())
}

/// A call PostgreSQL resolves whose operand uses an unadmitted bytea or
/// geography expression, or which the frontend cannot type for overload
/// selection, is a missing capability. `ST_Intersects(b, NULL::geography)`
/// resolves to the geography overload, whose bytea argument is cast to
/// geography; `ST_Intersects(b, NULL::text)` and `ST_Distance(NULL::text, b)`
/// resolve to the geometry overload through `geometry(bytea)` and
/// `geometry(text)` (tests/fixtures/reference-catalog),
/// though the same calls with `b::geometry` are ambiguous.
#[test]
fn computed_and_typed_null_operands_are_missing_capabilities() {
    let catalog = catalog();
    assert_eq!(
        code("SELECT ST_X(ST_GeomFromWKB(NULL)) FROM probes", &catalog),
        Ok(())
    );
    for (sql, expected) in [
        ("SELECT ST_X(NULL) FROM probes", SqlCode::UnadmittedFunction),
        (
            "SELECT ST_Area(NULL::geography) FROM probes",
            SqlCode::UnadmittedFunction,
        ),
        (
            "SELECT ST_X(NULL::bytea) FROM probes",
            SqlCode::UnadmittedType,
        ),
        ("SELECT ST_X(b::bytea) FROM probes", SqlCode::UnadmittedType),
        (
            "SELECT ST_Intersects(b, NULL::geography) FROM probes",
            SqlCode::UnadmittedType,
        ),
        (
            "SELECT ST_Intersects(b, NULL::text) FROM probes",
            SqlCode::UnadmittedFunction,
        ),
        (
            "SELECT ST_Distance(NULL::text, b) FROM probes",
            SqlCode::UnadmittedFunction,
        ),
        (
            "SELECT ST_GeometryType(COALESCE(b, b)) FROM probes",
            SqlCode::UnadmittedType,
        ),
        (
            "SELECT ST_X(CASE WHEN true THEN b END) FROM probes",
            SqlCode::UnadmittedType,
        ),
        (
            "SELECT ST_X(NULLIF(b, b)) FROM probes",
            SqlCode::UnadmittedType,
        ),
        (
            "SELECT NULLIF(b, NULL) FROM probes",
            SqlCode::UnadmittedType,
        ),
        (
            r"SELECT NULLIF(b, '\x00') FROM probes",
            SqlCode::UnadmittedType,
        ),
        (
            "SELECT ST_X(b || b) FROM probes",
            SqlCode::UnadmittedFunction,
        ),
        (
            "SELECT ST_Area(id::text || 'x') FROM probes",
            SqlCode::UnadmittedFunction,
        ),
        (
            "SELECT lower(id::text || 'x') FROM probes",
            SqlCode::UnadmittedFunction,
        ),
        (
            "SELECT md5(id::text || 'x') FROM probes",
            SqlCode::UnadmittedFunction,
        ),
        (
            "SELECT upper(NULL::text || NULL::text) FROM probes",
            SqlCode::UnadmittedFunction,
        ),
        (
            "SELECT length(b || b) FROM probes",
            SqlCode::UnadmittedFunction,
        ),
    ] {
        let refused = code(sql, &catalog).expect_err(sql);
        assert_eq!(refused, expected, "{sql}");
        assert_eq!(
            refusal_class(refused).as_deref(),
            Some("missing_capability"),
            "{sql}"
        );
    }
}

fn relocated_catalog() -> SqlCatalog {
    let mut catalog = SqlCatalog {
        search_path: vec!["pg_catalog".into(), "public".into(), "gis".into()],
        ..SqlCatalog::default()
    };
    for symbol in &mut catalog.symbols {
        if symbol.schema == "public" {
            symbol.schema = "gis".into();
        }
    }
    for ty in &mut catalog.types {
        if matches!(
            ty.meaning,
            SqlTypeMeaning::Geometry | SqlTypeMeaning::Geography
        ) {
            ty.schema = "gis".into();
        }
    }
    with_probes(catalog, "gis")
}

#[test]
fn the_cast_resolves_in_the_schema_the_adapter_declares_postgis_in() {
    let catalog = relocated_catalog();
    for sql in [
        "SELECT gis.ST_X(b), ST_Y(b) FROM probes",
        "SELECT id FROM probes WHERE gis.ST_Intersects(b, g)",
        "SELECT b OPERATOR(gis.<->) g FROM probes",
    ] {
        let compiled = outcome(sql, &catalog).unwrap_or_else(|d| panic!("{sql}: {d:?}"));
        assert_ne!(decodes_of_b(&compiled), 0, "{sql}");
    }
    for (sql, code_expected) in [
        (
            "SELECT gis.ST_Area(b) FROM probes",
            SqlCode::AmbiguousFunction,
        ),
        (
            "SELECT gis.ST_XMin(b) FROM probes",
            SqlCode::UndefinedFunction,
        ),
        (
            "SELECT gis.ST_CollectionExtract(g, 1) FROM probes",
            SqlCode::Unsupported,
        ),
        (
            "SELECT pg_catalog.ST_X(b) FROM probes",
            SqlCode::UndefinedFunction,
        ),
        ("SELECT public.ST_X(b) FROM probes", SqlCode::Unsupported),
    ] {
        assert_eq!(code(sql, &catalog), Err(code_expected), "{sql}");
    }
}

/// A cast's invalid schema (42704) must win before overload resolution.
#[test]
fn a_qualified_cast_names_the_type_in_its_own_schema() {
    for (catalog, declared, undeclared) in [
        (catalog(), "public", "pg_catalog"),
        (relocated_catalog(), "gis", "public"),
    ] {
        let missing = format!("NULL::{undeclared}.geography");
        let cast = code(&format!("SELECT {missing} FROM probes"), &catalog);
        assert_eq!(cast, Err(SqlCode::Namespace), "{missing}");
        for call in [
            format!("ST_Intersects(b, {missing})"),
            format!("ST_Area({missing})"),
            format!("lower({missing})"),
            format!("lower(id::text) || {missing}"),
            "lower(NULL::nosuchtype)".to_owned(),
        ] {
            assert_eq!(
                code(&format!("SELECT {call} FROM probes"), &catalog),
                cast,
                "{call}"
            );
        }
        let sql = format!("SELECT ST_Intersects(b, NULL::{declared}.geography) FROM probes");
        assert_eq!(code(&sql, &catalog), Err(SqlCode::UnadmittedType), "{sql}");
    }
}

/// Typing a call peeks each argument once: a chain of nested geometry calls
/// as deep as the default limits admit compiles in time linear in its depth
/// per level, with and without a bytea argument at each level.
#[test]
fn nested_geometry_calls_compile_within_a_small_budget() {
    let catalog = catalog();
    let depth = 40;
    let chains = [
        ("ST_SetSRID(", "g", ", 0)"),
        ("ST_Transform(", "g", ", 0)"),
        ("ST_Intersection(b, ", "g", ")"),
    ];
    for (open, inner, close) in chains {
        let sql = format!(
            "SELECT ST_Area({}{inner}{}) FROM probes",
            open.repeat(depth),
            close.repeat(depth)
        );
        let (sender, receiver) = std::sync::mpsc::channel();
        let compiling = catalog.clone();
        let query = sql.clone();
        // A debug build's frontend recursion takes roughly 100 KiB of stack
        // per nesting level, more than a test thread's default 2 MiB holds
        // at this depth.
        std::thread::Builder::new()
            .stack_size(64 << 20)
            .spawn(move || {
                let _ = sender.send(code(&query, &compiling));
            })
            .unwrap();
        let result = receiver
            .recv_timeout(std::time::Duration::from_secs(10))
            .unwrap_or_else(|_| panic!("{open}…: not compiled within 10 s at depth {depth}"));
        assert_eq!(result, Ok(()), "{open}…");
    }
}

/// An operator over an operand whose type the frontend cannot name (the
/// result of `lower`, which it does not admit) has the result type every
/// overload of the operator returns, and no type when they disagree. The
/// reference resolves `st_x(text)` through `geometry(text)`, so ST_X of a
/// concatenation is not refused as invalid; it rejects `st_x(boolean)`
/// (42883), the type of every `=`.
#[test]
fn operators_over_untyped_operands_take_their_common_result_type() {
    let catalog = catalog();
    let sql = "SELECT ST_X(lower(id::text) || 'x') FROM probes";
    let refused = code(sql, &catalog).expect_err(sql);
    assert!(refusal_class(refused).is_some(), "{sql}: {refused:?}");
    let sql = "SELECT ST_X(lower(id::text) = 'x') FROM probes";
    assert_eq!(
        code(sql, &catalog),
        Err(SqlCode::UndefinedFunction),
        "{sql}"
    );
}
